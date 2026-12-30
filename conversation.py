"""
Konuşma durumu: bir sohbetteki önceki turlar, yapılan işlemler ve kullanıcıdan
bilgi bekleyen işlemler.

Durum yalnızca bellekte tutulur. Planlayıcıya kısa bir bağlam metni olarak
verilir; planlayıcı yeni mesajı bu bağlamla yorumlar (ör. bekleyen bir sorunun
cevabıysa ilgili işlemi yeniden planlar). Bekleyen ve yapılmış işlemler kullanıcının
o işle ilgili sözlerini (alıntılarını) taşır; planlayıcı yeni planda bunları kopyalar.

Önceki turlardan ajana iki ayrı kanal gider:
- Kullanıcının sözleri: planlayıcının alıntıları yalnızca kullanıcının kendi sözlerine
  (önceki kullanıcı mesajları ve saklanan alıntılar) karşı doğrulanır. Asistanın yanıtları,
  planlayıcının talimat/koşul metinleri ve ajanın soruları alıntı kaynağı değildir.
- Yapılmış işlemlerin sonucu: her yapılmış işlemin bir kimliği vardır (Y1, Y2 ...).
  Planlayıcı çıktıyı kopyalamaz, yalnızca kimliği yazar (context_refs); kod o işlemin
  ham ve kesilmemiş çıktısını ajana ayrı bir bölümde verir.

Bekleyen işlemler (pending_mode="ledger") kodda kalıcıdır ve onların da kimliği vardır (B1, B2 ...):
planlayıcı yalnızca "bu mesaj B1'i cevaplıyor" (pending_ref) veya "kullanıcı B1'den vazgeçti"
(cancelled_pending) der. Ajanı, talimatı ve önceki alıntıları kod geri yükler; planda anılmayan
bekleyen açık kalır ve her turda hatırlatılır. MAX_CONTEXT_TURNS kez hatırlatılıp yine ele alınmazsa
bir sonraki turun sonunda, hatırlatılmadan düşer (expires): hatırlatılan işlem cevaplanabilir kalır.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Set, Tuple

if TYPE_CHECKING:  # döngüsel import olmasın
    from assistant import AgentTaskPlan, AssistantRun

logger = logging.getLogger(__name__)

# Bağlam bilinçli olarak kısa tutulur: uzun geçmiş planlayıcıyı yavaşlatır ve
# eski işlemleri yeniden planlama riskini artırır.
MAX_CONTEXT_TURNS = 4
MAX_REPLY_CHARS = 600
MAX_OUTPUT_CHARS = 240

# Kullanıcıdan bilgi bekleyen veya o yüzden henüz çalışmamış işlemler.
PENDING_CODES = {"NEEDS_USER_INPUT", "WAITING_FOR_DEPENDENCY_INPUT"}
# Cevaplanmış ama geçici bir nedenle (ör. model zaman aşımı) bitmemiş işlem ve onu bekleyen işlem.
RETRY = "RETRY"
WAITING_FOR_RETRY = "WAITING_FOR_RETRY"


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _quotes_text(quotes: List[str]) -> str:
    return " / ".join(f'"{_clip(q, MAX_OUTPUT_CHARS)}"' for q in quotes)


def _fold_for_quote(text: str) -> str:
    """Alıntı karşılaştırması için: Türkçe küçük harf, tırnaklar atılır, boşluklar tek."""
    text = text.replace("İ", "i").replace("I", "ı").casefold()
    text = re.sub(r"[\"'“”‘’`«»]", "", text)
    return " ".join(text.split())


def quote_found(quote: str, source: str) -> bool:
    """
    Alıntı kaynakta (kullanıcı mesajı + konuşma bağlamı) birebir geçiyor mu?
    Büyük/küçük harf, tırnak ve boşluk farkı yok sayılır; baştaki ve sondaki noktalama
    atılır. "..." ile bölünmüş alıntının her parçası ayrı aranır.
    """
    src = _fold_for_quote(source)
    pieces = [p.strip(" .,;:!?-") for p in re.split(r"\.\.\.|…", _fold_for_quote(quote))]
    pieces = [p for p in pieces if p]
    return bool(pieces) and all(p in src for p in pieces)


@dataclass
class DoneAction:
    instruction: str
    outputs: List[str]                                 # ham araç çıktıları (kesilmeden saklanır)
    quotes: List[str] = field(default_factory=list)   # kullanıcının bu işle ilgili sözleri
    ref: str = ""                                      # planlayıcının atıf kimliği (Y1, Y2 ...)
    failed: List[str] = field(default_factory=list)    # kısmen yapılmış işte yapılamayan çağrılar
    # Kısmen yapılmış işin kalanı sonraki turda kimliğiyle istenirse iş buradan sürdürülür.
    agent_id: str = ""
    search_queries: List[str] = field(default_factory=list)

    def failed_lines(self) -> List[str]:
        return [f"YAPILAMADI: {f}" for f in self.failed]

    def result_lines(self) -> List[str]:
        """Ajana verilen sonuç: ham çıktılar ve (varsa) yapılamayanlar."""
        return [*(self.outputs or ["-"]), *self.failed_lines()]


@dataclass
class PendingAction:
    instruction: str
    agent_id: str
    status: str                      # NEEDS_USER_INPUT | WAITING_FOR_DEPENDENCY_INPUT | RETRY | WAITING_FOR_RETRY
    condition: str = ""
    questions: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    waits_for: List[str] = field(default_factory=list)   # beklediği işlemlerin talimatları
    quotes: List[str] = field(default_factory=list)      # kullanıcının bu işle ilgili sözleri
    # Kalıcı kayıt (pending_mode="ledger"):
    ref: str = ""                                        # planlayıcının atıf kimliği (B1, B2 ...)
    search_queries: List[str] = field(default_factory=list)
    waits_for_refs: List[str] = field(default_factory=list)   # beklediği işlemlerin B kimlikleri
    done_refs: List[str] = field(default_factory=list)   # verisini kullandığı yapılmış işlemler (Y kimlikleri)
    last_turn: int = 0                                   # en son ele alındığı tur


@dataclass
class Turn:
    user: str
    assistant: str
    done: List[DoneAction] = field(default_factory=list)
    pending: List[PendingAction] = field(default_factory=list)


@dataclass
class ConversationState:
    turns: List[Turn] = field(default_factory=list)
    done_count: int = 0     # yapılmış işlem kimlikleri sohbet boyunca tekrar etmesin diye
    pending_count: int = 0  # bekleyen işlem kimlikleri için aynısı
    open_pending: List[PendingAction] = field(default_factory=list)   # record() günceller

    @property
    def recent(self) -> List[Turn]:
        """Planlayıcının gördüğü turlar."""
        return self.turns[-MAX_CONTEXT_TURNS:]

    @property
    def pending(self) -> List[PendingAction]:
        """Açık bekleyen işlemler. keep_pending=False ile kaydedilen turlarda yalnızca son
        turun bekleyenleri geçerlidir (planlayıcı yeniden planlamazsa bir sonraki turda düşerler)."""
        return self.open_pending

    def is_empty(self) -> bool:
        return not self.turns

    # ------------------------------------------------------------ kayıt

    def record(self, user_query: str, run: "AssistantRun", keep_pending: bool = True) -> Turn:
        """
        Turu kaydeder. keep_pending=True: bekleyen işlemler kalıcı kayda işlenir
        (_update_open_pending). False: eski davranış, yalnızca bu turun bekleyenleri kalır.
        """
        plan_tasks = {t.task_id: t for t in (run.plan.tasks if run.plan else [])}
        by_id = {r.task_id: r for r in run.results}
        done: List[DoneAction] = []
        pending: List[PendingAction] = []
        pending_by_task: Dict[str, PendingAction] = {}
        done_ref: Dict[str, str] = {}
        said = f"{user_query}\n{self.user_words()}"
        for res in run.results:
            task = plan_tasks.get(res.task_id)
            quotes = list(task.user_quotes) if task else []
            if res.success or res.partial:      # kısmen yapılan işin yapılmış kısmı da kaydedilir
                self.done_count += 1
                done.append(DoneAction(res.task_instruction, res.verified_outputs(), quotes,
                                       ref=f"Y{self.done_count}", failed=res.failed_lines() if res.partial else [],
                                       agent_id=res.agent_id,
                                       search_queries=list(task.search_queries) if task else []))
                done_ref[res.task_id] = done[-1].ref
            if res.error_code in PENDING_CODES or (res.partial and res.missing_info) or res.retryable:
                deps = task.depends_on if task else []
                if keep_pending:
                    # Saklanan alıntılar sonraki turda kullanıcının sözü sayılır; planlayıcının
                    # uydurduğu bir alıntı buradan aklanmasın.
                    quotes = [q for q in quotes if quote_found(q, said)] or [user_query]
                pending.append(PendingAction(
                    instruction=res.task_instruction,
                    agent_id=res.agent_id,
                    status="NEEDS_USER_INPUT" if res.missing_info else
                           RETRY if res.retryable and res.error_code != WAITING_FOR_RETRY else res.error_code or "",
                    condition=res.condition,
                    questions=[m.get("question", "") for m in res.missing_info],
                    missing=[x for m in res.missing_info for x in m.get("missing", [])],
                    waits_for=[by_id[d].task_instruction for d in deps if d in by_id],
                    quotes=quotes,
                    search_queries=list(task.search_queries) if task else [],
                ))
                pending_by_task[res.task_id] = pending[-1]
        turn = Turn(user=user_query, assistant=run.response, done=done, pending=pending)
        self.turns.append(turn)
        if keep_pending:
            self._update_open_pending(run, plan_tasks, pending_by_task, done_ref)
        else:
            self.open_pending = pending
        return turn

    def _update_open_pending(
        self, run: "AssistantRun", plan_tasks: Dict[str, "AgentTaskPlan"],
        pending_by_task: Dict[str, PendingAction], done_ref: Dict[str, str],
    ) -> None:
        """
        Kalıcı kaydı bu turun sonucuna göre günceller:
        - vazgeçilen veya bu tur çalışıp sonuçlanan (yapıldı, yapılamadı, koşulu sağlanmadı) kapanır;
        - yine bilgi bekleyen veya geçici bir nedenle bitmeyen (retryable) aynı kimlikle güncellenir;
        - planda anılmayan açık kalır, süresi dolduysa (expires) düşer. Plan yapılamadıysa hiçbiri
          düşmez: kullanıcı tam o mesajda cevaplamış olabilir;
        - yeni bekleyen yeni kimlik alır.
        """
        now = len(self.turns)
        closed = set(run.plan.cancelled_pending) if run.plan else set()
        updated: Dict[str, PendingAction] = {}
        added: List[PendingAction] = []
        for res in run.results:
            task = plan_tasks.get(res.task_id)
            ref = task.pending_ref if task else ""
            p = pending_by_task.get(res.task_id)
            if p is None:
                if ref:
                    closed.add(ref)
                continue
            if ref:
                p.ref = ref
                updated[ref] = p
            else:
                self.pending_count += 1
                p.ref = f"B{self.pending_count}"
                added.append(p)
            p.last_turn = now
        # Bağımlılıklar: beklenen işlem ya açık bir bekleyendir ya da bu tur yapılmıştır.
        for tid, p in pending_by_task.items():
            task = plan_tasks.get(tid)
            if task is None:
                continue
            p.waits_for_refs = [pending_by_task[d].ref for d in task.depends_on if d in pending_by_task]
            p.done_refs = list(dict.fromkeys(
                [*task.context_refs, *(done_ref[d] for d in task.depends_on if d in done_ref),
                 *([done_ref[tid]] if tid in done_ref else [])]))      # kısmen yapılan işin yapılmış kısmı

        kept: List[PendingAction] = []
        for old in self.open_pending:
            if old.ref in updated:
                kept.append(updated[old.ref])
            elif old.ref in closed:
                continue
            elif run.plan and self.expires(old, now):
                logger.info(f"[Sohbet] {old.ref} hatırlatmalara rağmen ele alınmadı, düştü: {old.instruction}")
            else:
                kept.append(old)
        self.open_pending = kept + added

    @staticmethod
    def expires(p: PendingAction, turn: int) -> bool:
        """Ele alınmayan bekleyen bu turun sonunda düşer mi? Düşecekse bu turda hatırlatılmaz."""
        return turn - p.last_turn > MAX_CONTEXT_TURNS

    def expand_refs(self, refs: List[str]) -> Set[str]:
        """Verilen bekleyenler ve (dolaylı olarak) onları bekleyen diğer bekleyenler."""
        found = set(refs)
        while True:
            more = {p.ref for p in self.open_pending if found & set(p.waits_for_refs)} - found
            if not more:
                return found
            found |= more

    # ------------------------------------------------------------ bağlam

    def planner_context(self, pending_refs: bool = True) -> str:
        """
        Planlayıcı promptuna eklenen bağlam. Boş sohbette boş döner.
        pending_refs: bekleyen işlemler kimlikleriyle (B1 ...) yazılsın mı.
        """
        if not self.turns:
            return ""
        recent = self.recent
        parts = ["<onceki_konusma>"]
        for t in recent:
            parts.append(f"Kullanıcı: {_clip(t.user, MAX_REPLY_CHARS)}")
            parts.append(f"Asistan: {_clip(t.assistant, MAX_REPLY_CHARS)}")
        parts.append("</onceki_konusma>")

        done = [d for t in recent for d in t.done]
        if done:
            parts.append("<yapilmis_islemler>")
            for d in done:
                outs = " | ".join(_clip(o, MAX_OUTPUT_CHARS) for o in d.outputs) or "-"
                said = f" (kullanıcının sözleri: {_quotes_text(d.quotes)})" if d.quotes else ""
                parts.append(f"- [{d.ref}] {d.instruction}{said} => {outs}"
                             + (f" | YAPILAMADI: {' | '.join(_clip(f, MAX_OUTPUT_CHARS) for f in d.failed)}"
                                if d.failed else ""))
            parts.append("</yapilmis_islemler>")

        if self.pending:
            parts.append("<bekleyen_islemler>")
            for p in self.pending:
                line = (f"- [{p.ref}] " if pending_refs else "- ") + f"[{p.agent_id}] {p.instruction}"
                if p.quotes:
                    line += f" | kullanıcının sözleri: {_quotes_text(p.quotes)}"
                if p.condition:
                    line += f" | koşul: {p.condition}"
                if p.status == "NEEDS_USER_INPUT":
                    line += f" | kullanıcıya sorulan: {' / '.join(p.questions) or '-'}"
                    if p.missing:
                        line += f" | eksik: {', '.join(p.missing)}"
                elif p.status == RETRY:
                    line += (" | bilgileri tamam, geçici bir sorun yüzünden bitmedi; kullanıcı yeniden denenmesini "
                             "isterse kimliğini `pending_ref`'e yaz")
                else:
                    line += f" | şu işlemin tamamlanmasını bekliyor: {' / '.join(p.waits_for) or '-'}"
                parts.append(line)
            parts.append("</bekleyen_islemler>")
        return "\n".join(parts)

    # ------------------------------------------------------------ ajan kanalları

    def user_words(self) -> str:
        """
        Alıntı doğrulama kaynağı: yalnızca kullanıcının kendi sözleri (planlayıcının gördüğü
        turlardaki kullanıcı mesajları ve yapılmış/bekleyen işlemlerin saklanan alıntıları).
        Asistan yanıtları, talimatlar, koşullar, sorular ve araç çıktıları dahil DEĞİLDİR.
        """
        parts: List[str] = []
        for t in self.recent:
            parts.append(t.user)
            for d in t.done:
                parts.extend(d.quotes)
        for p in self.pending:
            parts.extend(p.quotes)
        return "\n".join(parts)

    def previous_user_messages(self) -> List[str]:
        """Planlayıcının gördüğü turlardaki kullanıcı mesajları (eskiden yeniye)."""
        return [t.user for t in self.recent]

    def done_actions(self) -> List[DoneAction]:
        """Planlayıcının gördüğü (kimliği bağlamda yazan) yapılmış işlemler."""
        return [d for t in self.recent for d in t.done]

    def resolve_refs(self, refs: List[str]) -> Tuple[List[DoneAction], List[str]]:
        """
        Kimlikleri yapılmış işlemlere çevirir. Döner: (bulunanlar, bilinmeyen kimlikler).
        Bağlamdan çıkmış turlara da bakılır: uzun süre açık kalan bir bekleyen, verisini
        kullandığı eski işlemi kaybetmesin.
        """
        by_ref = {d.ref.upper(): d for t in self.turns for d in t.done}
        found: List[DoneAction] = []
        unknown: List[str] = []
        for r in refs:
            key = str(r).strip().strip("[]").upper()
            d = by_ref.get(key)
            if d is None:
                unknown.append(str(r))
            elif d not in found:
                found.append(d)
        return found, unknown

    def last_exchange(self) -> str:
        """Sentez ve sohbet yanıtı için yalnızca son tur (kısa bağlam)."""
        if not self.turns:
            return ""
        t = self.turns[-1]
        return (f"<onceki_tur>\nKullanıcı: {_clip(t.user, MAX_REPLY_CHARS)}\n"
                f"Asistan: {_clip(t.assistant, MAX_REPLY_CHARS)}\n</onceki_tur>")

    def to_dict(self) -> Dict:
        return {
            "turns": len(self.turns),
            "pending": [p.__dict__ for p in self.pending],
        }
