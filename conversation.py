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
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:  # döngüsel import olmasın
    from assistant import AssistantRun

# Bağlam bilinçli olarak kısa tutulur: uzun geçmiş planlayıcıyı yavaşlatır ve
# eski işlemleri yeniden planlama riskini artırır.
MAX_CONTEXT_TURNS = 4
MAX_REPLY_CHARS = 600
MAX_OUTPUT_CHARS = 240

# Kullanıcıdan bilgi bekleyen veya o yüzden henüz çalışmamış işlemler.
PENDING_CODES = {"NEEDS_USER_INPUT", "WAITING_FOR_DEPENDENCY_INPUT"}


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _quotes_text(quotes: List[str]) -> str:
    return " / ".join(f'"{_clip(q, MAX_OUTPUT_CHARS)}"' for q in quotes)


@dataclass
class DoneAction:
    instruction: str
    outputs: List[str]                                 # ham araç çıktıları (kesilmeden saklanır)
    quotes: List[str] = field(default_factory=list)   # kullanıcının bu işle ilgili sözleri
    ref: str = ""                                      # planlayıcının atıf kimliği (Y1, Y2 ...)


@dataclass
class PendingAction:
    instruction: str
    agent_id: str
    status: str                      # NEEDS_USER_INPUT | WAITING_FOR_DEPENDENCY_INPUT
    condition: str = ""
    questions: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    waits_for: List[str] = field(default_factory=list)   # beklediği işlemlerin talimatları
    quotes: List[str] = field(default_factory=list)      # kullanıcının bu işle ilgili sözleri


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

    @property
    def recent(self) -> List[Turn]:
        """Planlayıcının gördüğü turlar."""
        return self.turns[-MAX_CONTEXT_TURNS:]

    @property
    def pending(self) -> List[PendingAction]:
        """Yalnızca son turun bekleyen işlemleri geçerlidir; kullanıcı konuyu
        değiştirirse bir sonraki turda düşerler."""
        return self.turns[-1].pending if self.turns else []

    def is_empty(self) -> bool:
        return not self.turns

    # ------------------------------------------------------------ kayıt

    def record(self, user_query: str, run: "AssistantRun") -> Turn:
        plan_tasks = {t.task_id: t for t in (run.plan.tasks if run.plan else [])}
        by_id = {r.task_id: r for r in run.results}
        done: List[DoneAction] = []
        pending: List[PendingAction] = []
        for res in run.results:
            task = plan_tasks.get(res.task_id)
            quotes = list(task.user_quotes) if task else []
            if res.success:
                self.done_count += 1
                done.append(DoneAction(res.task_instruction, res.verified_outputs(), quotes,
                                       ref=f"Y{self.done_count}"))
            elif res.error_code in PENDING_CODES:
                deps = task.depends_on if task else []
                pending.append(PendingAction(
                    instruction=res.task_instruction,
                    agent_id=res.agent_id,
                    status=res.error_code or "",
                    condition=res.condition,
                    questions=[m.get("question", "") for m in res.missing_info],
                    missing=[x for m in res.missing_info for x in m.get("missing", [])],
                    waits_for=[by_id[d].task_instruction for d in deps if d in by_id],
                    quotes=quotes,
                ))
        turn = Turn(user=user_query, assistant=run.response, done=done, pending=pending)
        self.turns.append(turn)
        return turn

    # ------------------------------------------------------------ bağlam

    def planner_context(self) -> str:
        """Planlayıcı promptuna eklenen bağlam. Boş sohbette boş döner."""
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
                parts.append(f"- [{d.ref}] {d.instruction}{said} => {outs}")
            parts.append("</yapilmis_islemler>")

        if self.pending:
            parts.append("<bekleyen_islemler>")
            for p in self.pending:
                line = f"- [{p.agent_id}] {p.instruction}"
                if p.quotes:
                    line += f" | kullanıcının sözleri: {_quotes_text(p.quotes)}"
                if p.condition:
                    line += f" | koşul: {p.condition}"
                if p.status == "NEEDS_USER_INPUT":
                    line += f" | kullanıcıya sorulan: {' / '.join(p.questions) or '-'}"
                    if p.missing:
                        line += f" | eksik: {', '.join(p.missing)}"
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
        """Kimlikleri yapılmış işlemlere çevirir. Döner: (bulunanlar, bilinmeyen kimlikler)."""
        by_ref = {d.ref.upper(): d for d in self.done_actions()}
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
