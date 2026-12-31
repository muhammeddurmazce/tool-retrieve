import asyncio
import json
import logging
import re

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, tool

import llm_trace
from config import get_main_llm
from retriever import DomainToolRetriever, ToolRetrievalResult
from tools_pool import (
    ALL_TOOLS,
    READ_ONLY_TOOLS,
    TOOL_DOMAINS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Zaman: planlayıcı ve ajanlar aynı saat dilimini kullanmalı.
# ---------------------------------------------------------------------------

TIMEZONE_NAME = "Europe/Istanbul"

try:
    TIMEZONE = ZoneInfo(TIMEZONE_NAME)
except ZoneInfoNotFoundError:
    # Windows'ta sistem saat dilimi veritabanı yoktur; "pip install tzdata"
    # ile çözülür. Kurulu değilse sabit UTC+3 kullan (Türkiye 2016'dan beri
    # yaz saati uygulamıyor, bu yüzden sonuç aynıdır).
    TIMEZONE = timezone(timedelta(hours=3), TIMEZONE_NAME)


def now_local() -> datetime:
    return datetime.now(TIMEZONE)


WEEKDAYS_TR = ("Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar")


def today_text(now: Optional[datetime] = None) -> str:
    """LLM'lere verilen bugün bilgisi: '2026-12-23 Çarşamba'. Gün adını model hesaplamasın."""
    now = now or now_local()
    return f"{now.date().isoformat()} {WEEKDAYS_TR[now.weekday()]}"


# ---------------------------------------------------------------------------
# Yazma işlemleri için insan onayı kancası.
# (tool_name, tool_args) -> True: çalıştır, False: çalıştırma
# ---------------------------------------------------------------------------

ApprovalCallback = Callable[[str, Dict[str, Any]], Awaitable[bool]]

# E-posta adresi beklenen argümanlar. Model bazen kişi adını adres yerine
# yazıyor ("Mehmet ULAŞ"); adres tahmin edilemeyeceği için böyle bir çağrı
# çalıştırılmaz. Ajanın elindeki metinde bir adres varsa çağrı bir kez ajana geri
# verilir (adres söylenmiş ama ajan adı yazmış olabilir); yoksa veya ajan
# düzeltmezse kullanıcıya sorulur.
EMAIL_ARG_NAMES = {"recipient", "sender_email", "member_email", "cc", "bcc"}
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def invalid_email_arg(tool_args: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """E-posta alanlarından geçersiz olan ilkini (alan, değer) olarak döndürür."""
    for name, value in tool_args.items():
        if name not in EMAIL_ARG_NAMES or value in (None, "") and name in {"cc", "bcc"}:
            continue
        parts = [x.strip() for x in re.split(r"[,;]", str(value or "")) if x.strip()]
        bad = [x for x in parts if not _EMAIL_RE.match(x)]
        if not parts or bad:
            return name, (bad[0] if bad else "")
    return None


def mentions_email(text: str) -> bool:
    return bool(re.search(r"[^@\s]+@[^@\s]+\.[^@\s]+", text or ""))


def bad_address_note() -> str:
    """Geçersiz adresli çağrı ajana geri verilirken eklenen yönerge (kullanıcı yanıtına girmez)."""
    return (
        "Bu kişinin adresi kullanıcının sözlerinde veya elindeki veride açıkça yazıyorsa yalnızca bu çağrıyı "
        "o adresle yinele. Yazmıyorsa adresi tahmin etme, başka birinin adresini kullanma; "
        f"{NEEDS_INFO_TOOL_NAME} ile sor."
    )


def address_question(value: str) -> Dict[str, Any]:
    """Geçerli adres yazılmamış çağrı için kullanıcıya sorulacak soru."""
    return {
        "missing": [f"{value} e-posta adresi" if value else "e-posta adresi"],
        "question": f"{value} kişisinin e-posta adresi nedir?" if value else "Gönderilecek e-posta adresi nedir?",
    }


# ---------------------------------------------------------------------------
# Özel araçlar: gövdeleri çalıştırılmaz; çağrılar SpecializedAgent tarafından
# yakalanır ve alt isteğin sonucunu belirler.
# ---------------------------------------------------------------------------

META_TOOL_NAME = "search_additional_tools"
ABSTAIN_TOOL_NAME = "no_suitable_tool"
NEEDS_INFO_TOOL_NAME = "ask_user_for_missing_info"
CONDITION_TOOL_NAME = "condition_not_met"


@tool
def no_suitable_tool(reason: str) -> str:
    """Görevi gerçekten yapan bir araç bağlı değilse bunu çağır; 'reason' neden uygun araç olmadığını kısaca anlatır. Benzer görünen ama farklı iş yapan bir aracı çağırmak yerine bunu kullan. Uygun araç bağlıysa ama bir parametre (tarih, alıcı, tutar, oda adı vb.) eksikse bunu DEĞİL ask_user_for_missing_info aracını çağır. Görevdeki koşulun sağlanmaması da bu aracın kullanım sebebi değildir."""
    raise RuntimeError("Bu araç SpecializedAgent tarafından yönetilir.")


@tool
def ask_user_for_missing_info(missing: List[str], question: str) -> str:
    """İşi yapan araç bağlı ama çağırmak için gereken OLGUSAL bir değer (tarih, saat, alıcı, e-posta adresi veya kimliği, plaka, tutar, IBAN, oda adı, konum, kullanıcı adı, kayıt numarası vb.) görevde, kullanıcının mesajında veya önceki adımların verisinde yoksa bunu çağır. 'missing' eksik değerlerin kısa adlarıdır (ör. ["tarih", "oda adı"]); 'question' Asistan'ın kullanıcıya soracağı tek, kısa ve net Türkçe sorudur. Değeri tahmin edip aracı çağırmak yerine bunu kullan. Serbest metinler (e-posta gövdesi, ofis dışı mesajı, açıklama, gerekçe) için ÇAĞIRMA; onları kendin yaz. 'yarın', 'salı', 'bu ay' gibi çözebildiğin göreli tarihler ve yalnızca yılı söylenmemiş tarihler (ör. '7 Mart') için de çağırma. Birden fazla kayıt veya gönderim istendiyse yalnızca bilgisi eksik olan için sor ve ardından, AYNI yanıtta, bilgisi tam olanların araçlarını da çağır; yalnızca soru sorarsan onlar yapılmamış kalır."""
    raise RuntimeError("Bu araç SpecializedAgent tarafından yönetilir.")


@tool
def condition_not_met(reason: str) -> str:
    """Görevdeki KOŞUL sağlanmıyorsa (ör. kaydın açık kaldığı süre istenen eşikten kısa) işlemi YAPMADAN bunu çağır. 'reason' koşulun neden sağlanmadığını verilerle kısaca anlatır (ör. "Kayıt 2 iş günüdür açık, eşik 3 iş günü")."""
    raise RuntimeError("Bu araç SpecializedAgent tarafından yönetilir.")


@tool
def search_additional_tools(need: str, preliminary: bool) -> str:
    """Sana bağlanan araçlardan hiçbiri görevi karşılamıyorsa, işi kısa bir kurumsal ifadeyle tarif ederek (ör. 'kayıp eşya bildirimi') kendi alanında uygun aracı arar ve bağlar. Bulunan araçları bir sonraki turda çağırabilirsin. 'preliminary': aradığın araç GÖREV'in kendisini yapacaksa false; yalnızca görevden önce gereken bir bilgiyi getirecekse (ör. iptal edilecek kaydın numarasını bulmak) ve asıl işlemi ondan sonra başka bir araçla yapacaksan true."""
    raise RuntimeError("Bu araç SpecializedAgent tarafından yönetilir.")


SPECIAL_TOOL_NAMES = {META_TOOL_NAME, ABSTAIN_TOOL_NAME, NEEDS_INFO_TOOL_NAME, CONDITION_TOOL_NAME}
# Bu araçlardan biri çağrıldığında ajanın işi biter (ek tur gerekmez).
TERMINAL_SPECIAL_STATUSES = {"abstain", "needs_info", "condition_not_met"}


def _as_text_list(value: Any) -> List[str]:
    """Modelin 'missing' alanını liste ya da virgüllü metin olarak gönderebilmesine tolerans."""
    if isinstance(value, (list, tuple)):
        items = value
    else:
        items = re.split(r"[,;\n]", str(value or ""))
    return [str(v).strip() for v in items if str(v).strip()]


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------

def clean_thinking(content: Any) -> str:
    """
    Modelin iç muhakeme bloklarını temizler.

    - Tam <think>...</think> blokları
    - Açılış etiketi olmadan gelen "...</think>" (Qwen3 sohbet şablonu
<think> etiketini prompta koyduğunda çıktı böyle gelir)
    - Kapanmamış "<think>..." (çıktı kesildiyse)
    """
    if content is None:
        return ""

    if isinstance(content, list):
        text_parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(str(block.get("text", "")))
        text = "\n".join(text_parts)
    else:
        text = str(content)

    text = re.sub(r"<think\b[^>]*>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"^.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<think\b[^>]*>.*$", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def _interpret_tool_result(result: Any) -> Tuple[bool, str, Optional[str]]:
    """
    Araç çıktısını (başarı, metin, hata) üçlüsüne çevirir.

    Araçlar düz metin döndürürse başarılı sayılır (mevcut mock'lar).
    Gerçek sistemlerde iş hatalarını ("bakiye yetersiz") exception yerine
    {"status": "rejected", "message": "...", "data": {...}} biçiminde döndür;
    böylece "başarılı" sayılıp sonraki adıma veri olarak geçmez.
    İstisna fırlatan araçta tür önemlidir: ValueError/TypeError (geçersiz değer) "error",
    diğerleri (sunucu, bağlantı, zaman aşımı) "tool_failed" olur.
    """
    if isinstance(result, dict) and "status" in result:
        text = json.dumps(result, ensure_ascii=False)
        status = str(result.get("status", "")).lower()
        if status in {"ok", "success", "done"}:
            return True, text, None
        return False, text, str(result.get("message") or status)
    return True, str(result), None


# ---------------------------------------------------------------------------
# Kayıt yapıları
# ---------------------------------------------------------------------------

def call_key(tool_name: str, args: Dict[str, Any]) -> Tuple[str, str]:
    return tool_name, json.dumps(args or {}, sort_keys=True, ensure_ascii=False, default=str)


PARTIAL_CODE = "PARTIAL_SUCCESS"
# İşin kendisiyle ilgisi olmayan, geçici olabilecek nedenler (model yanıt vermedi, bağlantı koptu).
TRANSIENT_CODES = {"LLM_TIMEOUT", "AGENT_EXECUTION_ERROR", "TOOL_RETRIEVAL_ERROR"}
DEFERRED_CODE = "DEFERRED_NOT_DONE"     # ertelenen yazma sonra yapılmadı; işin asıl etkisi yok
# Ajan bunu yalnızca aynı yanıttaki BAŞKA bir çağrı için yeni tur aldıysa görür.
TOOL_FAILED_NOTE = (
    "Hata araçtan kaynaklandı. Bu kayıt yapılamadı olarak kaydedildi ve kullanıcıya bildirilecek; "
    "onu yeniden çağırma."
)


@dataclass
class ToolExecutionRecord:
    """Tek bir tool çağrısının yürütme kaydı."""

    tool_name: str
    # error: çağrı bu değerlerle kabul edilmedi (değer düzeltilebilir).
    # tool_failed: araç çalışmadı; ajanın düzeltebileceği bir şey yok, kayıt için iş biter.
    # invalid_address: adres alanında adres yok; çağrı çalıştırılmadan düzeltmesi için ajana geri verildi.
    # ok | error | tool_failed | invalid_address | rejected | deferred | denied | duplicate | meta | abstain | needs_info | condition_not_met
    status: str
    args: Dict[str, Any] = field(default_factory=dict)
    output: str = ""
    error: Optional[str] = None
    turn: int = 0       # ajanın kaçıncı yanıtında istendi

    @property
    def success(self) -> bool:
        return self.status == "ok"

    @property
    def key(self) -> Tuple[str, str]:
        """Aynı araç + aynı argümanlar = aynı kayıt."""
        return call_key(self.tool_name, self.args)

    def call_text(self) -> str:
        return f"{self.tool_name}({json.dumps(self.args, ensure_ascii=False, default=str)})"

    @property
    def is_real_call(self) -> bool:
        """Gerçek sisteme dokunmaya çalışan çağrı mı (meta/ertelenen/yetkisiz hariç)?"""
        return self.status in {"ok", "error", "tool_failed", "denied"}


@dataclass
class AgentExecutionResult:
    """
    Özelleşmiş ajanın tek bir alt istek için orchestrator'a döndürdüğü sonuç.
    Bir ajan çağrısı = bir alt istek; bu yüzden sonucun durumu doğrudan o
    isteğin durumudur.
    """

    task_id: str
    agent_id: str
    agent_title: str
    task_instruction: str
    success: bool
    output: str

    bound_tools: List[str] = field(default_factory=list)
    executed_tools: List[str] = field(default_factory=list)
    successful_tools: List[str] = field(default_factory=list)
    failed_tools: List[str] = field(default_factory=list)
    deferred_tools: List[str] = field(default_factory=list)   # ertelenip sonra yapılmamış yazmalar
    abstentions: List[str] = field(default_factory=list)   # no_suitable_tool nedenleri
    # Kullanıcıya sorulacak sorular (ask_user_for_missing_info). Her öğe:
    # {"missing": [...], "question": "..."}
    missing_info: List[Dict[str, Any]] = field(default_factory=list)
    # Alt isteğin koşulu (varsa) ve sağlanmadıysa nedeni (condition_not_met).
    condition: str = ""
    condition_not_met: Optional[str] = None
    selected_tool_domains: List[str] = field(default_factory=list)
    execution_records: List[ToolExecutionRecord] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    error_code: Optional[str] = None
    error: Optional[str] = None

    # partial_results=True iken: işin bir kısmı yapıldı, bir kısmı yapılamadı veya bilgi bekliyor
    # (error_code=PARTIAL_SUCCESS). success yine False'tur; yapılanlar verified_outputs()'tadır.
    partial: bool = False
    # Sonunda çözülmemiş başarısız çağrılar (yalnızca partial_results=True iken dolar).
    failed_calls: List[ToolExecutionRecord] = field(default_factory=list)
    interrupted_by: Optional[str] = None    # iş yarıda kesildiyse nedeni (ör. LLM_TIMEOUT)
    # Kullanıcının cevapladığı bekleyen iş geçici bir nedenle bitmedi: açık kalır, kullanıcı isterse
    # yeniden denenir. Orkestratör doldurur; onu bekleyen işlerde de True'dur.
    retryable: bool = False

    def failed_lines(self) -> List[str]:
        """Yapılamayan çağrılar: araç, argümanlar ve neden."""
        return [f"{r.call_text()}: {r.error or r.status}" for r in self.failed_calls]

    def verified_outputs(self) -> List[str]:
        """
        Başarılı gerçek araç çağrılarının HAM çıktıları.
        Ajanlar arası veri aktarımında LLM özeti yerine bunlar kullanılır;
        LLM özeti sayıları değiştirebilir (85.000 -> "85 bin" -> 8.500).
        """
        return [
            f"{r.tool_name}: {r.output}"
            for r in self.execution_records
            if r.success
        ]

    @property
    def needs_user_input(self) -> bool:
        return bool(self.missing_info)


# ---------------------------------------------------------------------------
# Ajan
# ---------------------------------------------------------------------------

class SpecializedAgent:
    """
    Kurumsal bir görevi, Tool RAG tarafından seçilmiş araçlarla gerçekleştiren
    ReAct ajanı.

    Güvenlik kuralları prompta bırakılmaz, kodda uygulanır:
    - Aynı turda okuma ve yazma araçları istenirse yalnızca okumalar çalışır,
      yazmalar ertelenir (model önce kontrol sonucunu görür).
    - Yazma araçları, approval_callback verilmişse kullanıcı onayı olmadan
      çalışmaz.
    - Bağlı olmayan araç çağrıları reddedilir.
    """

    def __init__(
        self,
        agent_id: str,
        domain: str,
        title: str,
        expertise_rules: str,
        max_iterations: int = 6,
        max_tool_searches: int = 2,
        llm: Any = None,
        llm_timeout: float = 90.0,
    ):
        self.agent_id = agent_id
        self.domain = domain
        self.title = title
        self.expertise_rules = expertise_rules
        self.max_iterations = max_iterations
        self.max_tool_searches = max_tool_searches
        self.llm_timeout = llm_timeout
        self.llm = llm or get_main_llm()

    @staticmethod
    def _is_read_only_tool(tool_name: str) -> bool:
        return tool_name in READ_ONLY_TOOLS

    # ------------------------------------------------------------- execution

    async def _execute_tool_call(
        self,
        tool_call: dict,
        allowed_tool_names: Set[str],
        approval_callback: Optional[ApprovalCallback],
        return_bad_address: bool = False,
    ) -> Tuple[ToolMessage, ToolExecutionRecord]:
        """
        Tek bir tool çağrısını allowlist ve onay kontrolüyle çalıştırır.
        return_bad_address: geçersiz e-posta adresi kullanıcıya sorulmadan önce ajana geri verilir.
        """

        tool_name = tool_call.get("name", "")
        tool_args = tool_call.get("args", {}) or {}
        tool_call_id = tool_call.get("id", "")

        logger.info(f" -> [{self.title} | Action] {tool_name}({tool_args})")

        def _fail(status: str, text: str, agent_note: str = "") -> Tuple[ToolMessage, ToolExecutionRecord]:
            # agent_note yalnızca ajana gider; kayda ve kullanıcı yanıtına girmez.
            logger.info(f" <- [{self.title} | {status}] {text}")
            return (
                ToolMessage(content=f"{text}\n{agent_note}" if agent_note else text, tool_call_id=tool_call_id),
                ToolExecutionRecord(tool_name=tool_name, status=status, args=tool_args, error=text),
            )

        if tool_name not in allowed_tool_names:
            return _fail("rejected", f"Yetkisiz araç çağrısı reddedildi: '{tool_name}'.")

        tool_fn = ALL_TOOLS.get(tool_name)
        if tool_fn is None:
            return _fail("error", f"'{tool_name}' aracı ALL_TOOLS kaydında bulunamadı.")

        bad_email = invalid_email_arg(tool_args)
        if bad_email:
            field_name, value = bad_email
            if return_bad_address:
                return _fail(
                    "invalid_address", f"'{field_name}' geçerli bir e-posta adresi değil ({value!r}); işlem YAPILMADI.",
                    bad_address_note(),
                )
            # Adres uydurulamaz: çağrı çalıştırılmaz, kullanıcıya sorulur
            # (ask_user_for_missing_info ile aynı sonuç, ek LLM turu olmadan).
            asked = address_question(value)
            logger.info(f" <- [{self.title} | Bilgi gerekli] '{field_name}' geçerli bir e-posta adresi "
                        f"değil ({value!r}); çağrı çalıştırılmadı. Soru: {asked['question']}")
            return (
                ToolMessage(content=f"'{field_name}' geçerli bir e-posta adresi değil; işlem yapılmadı, "
                                    "adres kullanıcıya sorulacak.", tool_call_id=tool_call_id),
                ToolExecutionRecord(
                    tool_name=NEEDS_INFO_TOOL_NAME, status="needs_info", args=asked, output=asked["question"],
                ),
            )

        if approval_callback and not self._is_read_only_tool(tool_name):
            try:
                approved = await approval_callback(tool_name, tool_args)
            except Exception as exc:
                approved = False
                logger.warning(f" [{self.title}] Onay kancası hata verdi: {exc}")
            if not approved:
                return _fail(
                    "denied",
                    f"Kullanıcı '{tool_name}' işlemini onaylamadı; işlem yapılmadı.",
                )

        try:
            result = await tool_fn.ainvoke(tool_args)
        except (ValueError, TypeError) as exc:  # şema doğrulama hatası da ValueError'dır
            return _fail("error", f"Araç çalıştırma hatası ({tool_name}): {exc}")
        except Exception as exc:
            return _fail("tool_failed", f"Araç çalıştırma hatası ({tool_name}): {exc}", TOOL_FAILED_NOTE)

        ok, text, err = _interpret_tool_result(result)
        logger.info(f" <- [{self.title} | Observation] {text}")
        return (
            ToolMessage(content=text, tool_call_id=tool_call_id),
            ToolExecutionRecord(
                tool_name=tool_name,
                status="ok" if ok else "error",
                args=tool_args,
                output=text,
                error=err,
            ),
        )

    async def _execute_tool_calls(
        self,
        tool_calls: List[dict],
        allowed_tool_names: Set[str],
        approval_callback: Optional[ApprovalCallback],
        handle_special: Callable[[dict], Awaitable[Tuple[ToolMessage, ToolExecutionRecord]]],
        done_writes: Optional[Set[Tuple[str, str]]] = None,
        return_bad_address: bool = False,
    ) -> List[Tuple[ToolMessage, ToolExecutionRecord]]:
        """
        - Meta araç ve salt-okuma araçları "okuma" sayılır.
        - Aynı turda okuma + yazma varsa: okumalar çalışır, yazmalar ERTELENİR.
          Böylece "bakiye yeterliyse izin gir" gibi şartlı işlerde model
          bakiyeyi görmeden izin oluşturamaz (prompt kuralı yerine kod kuralı).
        - Kullanıcıya soru (ask_user_for_missing_info) okuma değildir: yazmanın beklediği bir sonuç
          getirmez. Bilgisi tam olan kayıt yapılır, eksik olan sorulur; iş kısmen yapılmış olur ve
          açık kalır. Kısmi sonuç kapalıyken (done_writes=None) bu durum gösterilemediği, soru
          kaybolacağı için yazma yine ertelenir.
        - Yalnızca okuma varsa paralel, yalnızca yazma varsa sıralı çalışır.
        Her tool_call için mutlaka bir ToolMessage döner (API bunu şart koşar).
        done_writes verilirse: bu işte yapılmış yazmalar; aynısı tekrar istenirse çalıştırılmaz.
        """
        if not tool_calls:
            return []

        def is_read(call: dict) -> bool:
            name = call.get("name", "")
            return name in SPECIAL_TOOL_NAMES or self._is_read_only_tool(name)

        reads = [c for c in tool_calls if is_read(c)]
        writes = [c for c in tool_calls if not is_read(c)]
        asks = [c for c in reads if c.get("name") == NEEDS_INFO_TOOL_NAME]
        awaited = [c for c in reads if done_writes is None or c not in asks]    # yazmanın beklediği sonuçlar
        # Soru işi bitirir: geçersiz adresi düzeltecek bir tur gelmez, adres doğrudan sorulur.
        return_bad_address = return_bad_address and not asks

        async def run(call: dict):
            if call.get("name") in SPECIAL_TOOL_NAMES:
                return await handle_special(call)
            return await self._execute_tool_call(call, allowed_tool_names, approval_callback, return_bad_address)

        results_by_id: Dict[int, Tuple[ToolMessage, ToolExecutionRecord]] = {}

        # Okumalar: meta aramalar araç kümesini değiştirdiği için sıralı,
        # diğer okumalar paralel.
        meta_calls = [c for c in reads if c.get("name") in SPECIAL_TOOL_NAMES]
        plain_reads = [c for c in reads if c.get("name") not in SPECIAL_TOOL_NAMES]
        for c in meta_calls:
            results_by_id[id(c)] = await run(c)
        if plain_reads:
            outs = await asyncio.gather(*[run(c) for c in plain_reads])
            for c, out in zip(plain_reads, outs):
                results_by_id[id(c)] = out

        if awaited and writes:
            for c in writes:
                args_text = json.dumps(c.get("args", {}) or {}, ensure_ascii=False)
                text = (
                    f"ERTELENDİ - İŞLEM YAPILMADI: {c.get('name')}({args_text}) aynı turdaki "
                    "okuma sonuçları görülmeden çalıştırılmaz. Yukarıdaki okuma sonuçlarını "
                    "değerlendir. Koşul sağlanıyorsa (veya işlem koşulsuzsa) bu aracı ŞİMDİ, "
                    "bir sonraki yanıtında tekrar çağır. Koşul sağlanmıyorsa çağırma ve nedenini yaz."
                )
                logger.info(f" -- [{self.title} | Ertelendi] {c.get('name')}")
                results_by_id[id(c)] = (
                    ToolMessage(content=text, tool_call_id=c.get("id", "")),
                    ToolExecutionRecord(
                        tool_name=c.get("name", ""), status="deferred",
                        args=c.get("args", {}) or {}, output=text,
                    ),
                )
        else:
            for c in writes:
                key = call_key(c.get("name", ""), c.get("args", {}) or {})
                if done_writes is not None and key in done_writes:
                    text = (f"ZATEN YAPILDI: {c.get('name')} bu argümanlarla bu görevde başarıyla çalıştı; "
                            "tekrar çalıştırılmadı. Yalnızca kalan işlemleri yap.")
                    logger.info(f" -- [{self.title} | Tekrar engellendi] {c.get('name')}({c.get('args')})")
                    results_by_id[id(c)] = (
                        ToolMessage(content=text, tool_call_id=c.get("id", "")),
                        ToolExecutionRecord(tool_name=c.get("name", ""), status="duplicate",
                                            args=c.get("args", {}) or {}, output=text),
                    )
                    continue
                results_by_id[id(c)] = await run(c)
                if done_writes is not None and results_by_id[id(c)][1].success:
                    done_writes.add(key)

        # Modelin istediği sırayla döndür.
        return [results_by_id[id(c)] for c in tool_calls]

    # ------------------------------------------------------------------- run

    def _system_prompt(
        self, bound_tool_names: List[str], tool_search_enabled: bool, has_condition: bool = False
    ) -> str:
        now = now_local()
        condition_rule = (
            f"6. GÖREV bir KOŞUL içeriyor. Koşulu önceki adımların verisine (yoksa bağlı bir okuma\n"
            f"   aracının sonucuna) göre değerlendir. Sağlanıyorsa işlemi yap. Sağlanmıyorsa işlemi\n"
            f"   YAPMA ve {CONDITION_TOOL_NAME}(reason) çağır. Kontrol ve değişiklik araçlarını aynı\n"
            f"   turda çağırırsan değişiklik ertelenir."
            if has_condition else
            "6. Görevde koşul yoksa işlemi koşulsuz yap; kendiliğinden ek kontrol veya ek işlem ekleme."
        )
        meta_rule = (
            f"\n12. Bağlı araçlardan hiçbiri görevi karşılamıyorsa önce {META_TOOL_NAME} ile kendi "
            f"alanında araç ara. Yine bulunamazsa {ABSTAIN_TOOL_NAME} çağır."
            if tool_search_enabled else ""
        )
        return f"""
Sen '{self.title}' olarak çalışan özelleşmiş bir kurumsal işlem ajanısın.
Sana TEK bir işlem (GÖREV) verilir. Kullanıcıyla konuşmazsın: sonucu Asistan kullanıcıya
iletir. Bu yüzden kullanıcıya düz metinle soru sorma veya açıklama yazma; sonucu araç
çağrılarınla bildir.

GEÇERLİ ZAMAN:
- Saat dilimi: {TIMEZONE_NAME}
- Tarih: {today_text(now)}
- Tarih ve saat: {now.isoformat()}

UZMANLIK VE SINIRLAR:
{self.expertise_rules}

SANA BAĞLANAN ARAÇLAR:
{", ".join(bound_tool_names) if bound_tool_names else "Araç bağlanmadı"}

ZORUNLU YÜRÜTME KURALLARI:

1. Görev gerçek sistem verisi veya gerçek bir sistem işlemi istiyorsa uygun aracı
   çağırmadan işlemin yapıldığını söyleme.
2. Yalnızca sana bağlanan araçları çağır.
3. Bağlanan araçlar bu GÖREV için bulunmuş ADAYLARDIR; hepsini kullanma. Açıklamalarını
   (özellikle "Not:" satırlarını) oku ve görevi gerçekten yapan aracı seç. Hiçbiri uymuyorsa
   benzer görünen bir aracı ÇAĞIRMA; {ABSTAIN_TOOL_NAME}(reason) çağır. Ör. "halı saha
   kiralamak" için toplantı odası aracı, "araç muayenesi randevusu" için havuz aracı uygun DEĞİLDİR.
   İşi yapan araç bağlı ama bir parametresi eksikse bu {ABSTAIN_TOOL_NAME} durumu DEĞİLDİR;
   kural 8'i uygula.
4. Bir araç başarı sonucu döndürmedikçe işlem yapılmış sayılmaz. "ERTELENDİ" veya
   "onaylamadı" yanıtı alan işlem YAPILMAMIŞTIR.
5. Araç çıktısında bulunmayan bir sonucu, detayı, prosedürü veya sistem davranışını uydurma.
{condition_rule}
7. Önceki adımların verisine bağlı görevlerde yalnızca o veride açıkça bulunan değerleri
   kullan. Eksik değeri tahmin etme; eksikse o kaydı yapma ve {NEEDS_INFO_TOOL_NAME} çağır.
8. İki tür parametreyi ayır:
   - OLGUSAL değerler (tarih, saat, alıcı, e-posta adresi, plaka, kat, tutar, IBAN,
     kayıt/talep numarası, oda adı, konum, kullanıcı adı): asla tahmin etme ve uydurma.
     Kullanıcının sözlerinde (veya orijinal mesajında), önceki adımların verisinde veya senin
     çağırdığın bir okuma aracının çıktısında yoksa o kaydı yapma; {NEEDS_INFO_TOOL_NAME}(missing,
     question) çağır. "salı", "pazartesi" gibi gün adlarını en yakın gelecek gün olarak çöz;
     bunlar için soru sorma.
   - YILI SÖYLENMEMİŞ TARİH (gün ve ay var, ör. "7 Mart") eksik bilgi DEĞİLDİR, yazma
     araçlarında da: yılı bugünün tarihine göre kendin tamamla ve yılı SORMA. Yapılacak bir
     iş için o günün en yakın gelecek tarihini, olmuş bir olay için (ör. kesilmiş fiş,
     geçirilmiş hastalık) en yakın geçmiş tarihini al. Gün veya ay eksikse sor.
   - DÖNEM (ay, yıl, tarih) yalnızca bilgi GETİREN (okuma) araçlarda istisnadır: kullanıcı
     dönem belirtmediyse içinde bulunulan dönemi (bu ay, bu yıl, bugün) kullan ve son
     cevabında hangi dönemi varsaydığını açıkça yaz. Kayıt oluşturan, gönderen veya
     değiştiren (yazma) araçlarda eksik tarih/dönem dahil hiçbir olgusal değer varsayılmaz;
     her zaman sor.
   - SERBEST METİNLER yalnızca senin kendin yazabileceğin içeriklerdir (e-posta gövdesi, ofis
     dışı yanıt mesajı, açıklama/gerekçe): verilmediyse görevin amacına uygun, kısa ve
     profesyonel bir Türkçe metni kendin yaz ve işlemi yap. Bunun için soru sorma.
     Kullanıcıya ait değerler (ad-soyad, unvan, departman, adres, telefon, numara) serbest
     metin değildir; bunları içermesi gereken bir metin (ör. e-posta imzası) için kullanıcı bu
     değerleri vermediyse metni yer tutucularla uydurma, {NEEDS_INFO_TOOL_NAME} ile sor.
9. "Bugün", "yarın", "bu ay" gibi göreli tarihleri {TIMEZONE_NAME} saat dilimine göre çöz ve
   araçlara ISO biçiminde gönder.
10. Aynı aracı aynı argümanlarla tekrar çağırma. GÖREV birden fazla kayıt veya gönderim
    istiyorsa (ör. birkaç gün, birkaç alıcı) ve bunlar birbirinin sonucunu beklemiyorsa
    hepsini AYNI yanıtta ayrı araç çağrıları olarak yap: başarılı bir yazma işleminden veya
    çalışmayan bir araçtan sonra sana yeni bir yanıt hakkı verilmez, sonraya bıraktığın
    işlemler yapılmamış kalır. Bir kaydın bilgisi eksikse (kural 8) diğerlerini bekletme:
    önce eksik olanı {NEEDS_INFO_TOOL_NAME} ile sor, ardından AYNI yanıtta bilgisi tam olanları
    çağır. Sorduğun kayıt için işi yapan aracı çağırma; sormadığın eksik kayıt kaybolur.
11. Yalnızca GÖREV'deki işlemi yap. Kullanıcının mesajındaki diğer işler başka adımlara
    verildi; onları yapma ve onlar için araç arama.{meta_rule}
""".strip()

    @staticmethod
    def build_user_payload(
        task_instruction: str,
        condition: str = "",
        user_message: str = "",
        dependency_context: str = "",
        user_quotes: Optional[List[str]] = None,
        previous_results: str = "",
        previous_user_messages: Optional[List[str]] = None,
    ) -> str:
        """
        Ajana giden kullanıcı mesajı. Eval de aynı metni kullansın diye ayrı tutulur.
        previous_results / previous_user_messages yalnızca sohbetin devamında doludur:
        planlayıcının atıf yaptığı yapılmış işlemlerin ham çıktıları ve önceki kullanıcı mesajları.
        """
        user_payload = f"GÖREV:\n{task_instruction}"
        if condition:
            user_payload += (
                f"\n\nKOŞUL (işlemi yalnızca bu sağlanıyorsa yap; sağlanmıyorsa "
                f"{CONDITION_TOOL_NAME} çağır):\n{condition}"
            )
        if user_quotes:
            has_full = bool(user_message and user_message.strip())
            source = ("buradan (gerekirse aşağıdaki tüm mesajdan, yalnızca atıf için)"
                      if has_full else "yalnızca buradan")
            user_payload += (
                "\n\nKULLANICININ BU İŞLE İLGİLİ SÖZLERİ (mesajından birebir alıntı; ana kaynak). "
                "Olgusal değerleri (tarih, saat, alıcı, e-posta adresi, plaka, kat, tutar, numara, "
                f"ay/yıl) {source} ve önceki adımların/işlemlerin verisinden al; GÖREV metninde olup "
                "kullanıcının sözlerinde olmayan bir değeri kullanma:\n"
                + "\n".join(f"- \"{q}\"" for q in user_quotes)
            )
            if has_full:
                user_payload += (
                    "\n\nKULLANICININ TÜM MESAJI (yalnızca atıf çözmek için: alıntıda bir değer başka "
                    "bir yere gönderme yapıyorsa -ör. \"aynı günlere\", \"o adrese\"- ya da mesajda "
                    "açıkça bu işe ait söylenmiş ortak bir değer -ör. cümlenin başındaki tarih- alıntıda "
                    "kalmamışsa, değeri buradan al. Mesajdaki diğer işler başka adımlara verildi, "
                    "onları yapma; bu işe ait olmayan bir değeri bu işe taşıma):\n" + user_message.strip()
                )
        elif user_message and user_message.strip() != task_instruction.strip():
            user_payload += (
                "\n\nKULLANICININ ORİJİNAL MESAJI (yalnızca GÖREV'deki eksik ayrıntıları -tarih, "
                "plaka, kat, isim, adres, konu- tamamlamak için kullan; mesajdaki diğer işler "
                "başka adımlara verildi, onları yapma):\n" + user_message.strip()
            )
        if previous_user_messages:
            user_payload += (
                "\n\nKULLANICININ BU SOHBETTEKİ ÖNCEKİ MESAJLARI (eskiden yeniye; yalnızca atıf çözmek için: "
                "bu işteki bir atıf -ör. \"o adrese\", \"aynı günlere\"- önceki bir mesajdaki değeri "
                "gösteriyorsa değeri buradan al. Bu mesajlardaki işler önceki turlarda ele alındı; onları "
                "yapma):\n" + "\n".join(f"- \"{m.strip()}\"" for m in previous_user_messages if m.strip())
            )
        if dependency_context:
            user_payload += (
                "\n\nÖNCEKİ ADIMLARDAN GELEN VERİ (araçların ham çıktıları):\n" + dependency_context
            )
        if previous_results:
            user_payload += (
                "\n\nÖNCEKİ TURLARDA YAPILMIŞ İŞLEMLERİN SONUCU (araçların ham çıktıları; kullanıcı bu "
                "işte bunlara atıf yapıyor. Bu işin değerlerini -sonuç, alıcı, konu, içerik- gerekiyorsa "
                "buradan al; yalnızca GÖREV'i yap):\n" + previous_results
            )
        return user_payload

    async def run(
        self,
        task_id: str,
        task_instruction: str,
        search_queries: List[str],
        retriever: Optional[DomainToolRetriever] = None,
        dependency_context: str = "",
        requires_tool_execution: bool = True,
        tools: Optional[List[BaseTool]] = None,
        approval_callback: Optional[ApprovalCallback] = None,
        enable_tool_search: bool = True,
        notes: Optional[List[str]] = None,
        user_message: str = "",
        condition: str = "",
        primary_tools: Optional[Set[str]] = None,
        user_quotes: Optional[List[str]] = None,
        previous_results: str = "",
        previous_user_messages: Optional[List[str]] = None,
        cross_domain_fallback: bool = True,
        partial_results: bool = False,
    ) -> AgentExecutionResult:
        """
        Tek bir alt isteği yürütür.

        cross_domain_fallback=False: ajanın kendi araç aramaları, kendi alanında aday varken
        başka alanın daha yüksek skorlu adaylarına geçmez (DomainToolRetriever.retrieve).

        partial_results=True: sonuç araç adına göre değil çağrı başına değerlendirilir; bir kısmı
        yapılmış iş PARTIAL_SUCCESS ile biter ve bu işte başarıyla yapılmış bir yazma aynı
        argümanlarla ikinci kez çalıştırılmaz.

        tools verilirse (orchestrator retrieval'ı önceden yaptıysa) onları
        kullanır; verilmezse retriever ile kendi alanında arama yapar.

        primary_tools: alt isteğin arama ifadelerinde İLK sırada çıkan araçlar
        (isteğin kendisi). Ajanın kendi aramasıyla bulduğu araç da, ön adım için aranmadıysa,
        böyledir. Böyle bir okuma aracı başarıyla çalışınca iş biter;
        yazma araçlarında ise herhangi biri başarıyla çalışınca iş biter. Ajan
        kullanıcıyla konuşmadığı için ek bir "özet" turu yapılmaz.
        """
        logger.info(f"\n [{self.title}] Görev alındı ({task_id}): {task_instruction}"
                    + (f" | koşul: {condition}" if condition else ""))
        notes = list(notes or [])

        def _result(**kwargs) -> AgentExecutionResult:
            base = dict(
                task_id=task_id, agent_id=self.agent_id, agent_title=self.title,
                task_instruction=task_instruction, success=False, output="", notes=notes,
                condition=condition,
            )
            base.update(kwargs)
            return AgentExecutionResult(**base)

        if tools is None:
            if retriever is None:
                return _result(error_code="TOOL_RETRIEVAL_ERROR", error="Retriever verilmedi.")
            try:
                retrieval = await retriever.retrieve(
                    task_instruction, search_queries, domain=self.domain,
                    cross_domain_fallback=cross_domain_fallback,
                )
            except Exception as exc:
                return _result(error_code="TOOL_RETRIEVAL_ERROR", error=f"Tool retrieval hatası: {exc}")
            # Alan kilidi: yalnızca kendi alanının araçları.
            tools = [t for t in retrieval.tools if TOOL_DOMAINS.get(t.name) == self.domain]
            if primary_tools is None:
                primary_tools = primary_tools_of(retrieval, {t.name for t in tools})

        current_tools: List[BaseTool] = list(tools)
        primary: Set[str] = set(primary_tools) if primary_tools is not None else {t.name for t in current_tools}

        if requires_tool_execution and not current_tools:
            return _result(
                error_code="TOOL_NOT_AVAILABLE",
                error="Görevi gerçekleştirebilecek uygun bir araç bulunamadı.",
            )

        tool_search_enabled = bool(enable_tool_search and retriever and self.max_tool_searches > 0)
        tool_searches_used = 0

        def bind(current: List[BaseTool]):
            bound = list(current)
            if tool_search_enabled and tool_searches_used < self.max_tool_searches:
                bound.append(search_additional_tools)
            bound.append(no_suitable_tool)
            bound.append(ask_user_for_missing_info)
            if condition:
                bound.append(condition_not_met)
            return self.llm.bind_tools(bound)

        llm_with_tools = bind(current_tools)
        allowed_tool_names: Set[str] = {t.name for t in current_tools}

        foreign = [n for n in allowed_tool_names if TOOL_DOMAINS.get(n) != self.domain]
        if foreign:
            logger.info(f" [{self.title}] Domain dışı araçlar bağlandı: {foreign}")

        user_payload = self.build_user_payload(
            task_instruction, condition, user_message, dependency_context, user_quotes,
            previous_results, previous_user_messages,
        )

        messages = [
            SystemMessage(content=self._system_prompt(
                [t.name for t in current_tools], tool_search_enabled, bool(condition)
            )),
            HumanMessage(content=user_payload),
        ]

        records: List[ToolExecutionRecord] = []
        done_writes: Optional[Set[Tuple[str, str]]] = set() if partial_results else None
        preliminary_reads: Set[str] = set()   # ajanın ön adım için arayıp bulduğu okuma araçları
        nudged = False

        async def handle_special(call: dict) -> Tuple[ToolMessage, ToolExecutionRecord]:
            name = call.get("name")
            args = call.get("args") or {}
            call_id = call.get("id", "")
            if name == NEEDS_INFO_TOOL_NAME:
                missing = _as_text_list(args.get("missing"))
                question = str(args.get("question", "")).strip() or (
                    "Şu bilgileri paylaşır mısınız: " + ", ".join(missing) if missing
                    else "İşlemi tamamlamak için ek bilgi gerekiyor."
                )
                logger.info(f" <- [{self.title} | Bilgi gerekli] {missing}: {question}")
                text = "Kaydedildi: soru Asistan tarafından kullanıcıya iletilecek. İşlemi yapma."
                return (
                    ToolMessage(content=text, tool_call_id=call_id),
                    ToolExecutionRecord(
                        tool_name=NEEDS_INFO_TOOL_NAME, status="needs_info",
                        args={"missing": missing, "question": question}, output=question,
                    ),
                )
            if name == ABSTAIN_TOOL_NAME:
                reason = str(args.get("reason", "")).strip() or "(neden belirtilmedi)"
                logger.info(f" <- [{self.title} | Uygun araç yok] {reason}")
                text = "Kaydedildi: bu işlem yapılmayacak ve kullanıcıya bildirilecek."
                return (
                    ToolMessage(content=text, tool_call_id=call_id),
                    ToolExecutionRecord(tool_name=ABSTAIN_TOOL_NAME, status="abstain",
                                        args={"reason": reason}, output=reason),
                )
            if name == CONDITION_TOOL_NAME:
                reason = str(args.get("reason", "")).strip() or "(neden belirtilmedi)"
                logger.info(f" <- [{self.title} | Koşul sağlanmadı] {reason}")
                text = "Kaydedildi: koşul sağlanmadığı için işlem yapılmayacak."
                return (
                    ToolMessage(content=text, tool_call_id=call_id),
                    ToolExecutionRecord(tool_name=CONDITION_TOOL_NAME, status="condition_not_met",
                                        args={"reason": reason}, output=reason),
                )
            return await handle_meta(call)

        async def handle_meta(call: dict) -> Tuple[ToolMessage, ToolExecutionRecord]:
            nonlocal tool_searches_used, llm_with_tools
            call_args = call.get("args") or {}
            need = str(call_args.get("need", "")).strip()
            preliminary = str(call_args.get("preliminary", "")).strip().lower() == "true"
            call_id = call.get("id", "")

            def meta(text: str) -> Tuple[ToolMessage, ToolExecutionRecord]:
                return (ToolMessage(content=text, tool_call_id=call_id),
                        ToolExecutionRecord(tool_name=META_TOOL_NAME, status="meta",
                                            args={"need": need, **({"preliminary": True} if preliminary else {})},
                                            output=text))

            if tool_searches_used >= self.max_tool_searches or not need:
                return meta("Ek araç arama hakkı doldu veya arama ifadesi boş.")

            tool_searches_used += 1
            found = await retriever.retrieve(need, [need], domain=self.domain,
                                             cross_domain_fallback=cross_domain_fallback)
            # ALAN KİLİDİ: ek arama yalnızca ajanın kendi alanındaki araçları bağlar.
            # Retriever kendi alanında aday bulamazsa global aramaya düşer; o araçlar
            # başka bir ajanın işidir.
            own = [t for t in found.tools if TOOL_DOMAINS.get(t.name) == self.domain]
            foreign_found = sorted({TOOL_DOMAINS.get(t.name, "?") for t in found.tools} - {self.domain})
            if not own and foreign_found:
                logger.info(f" [{self.title}] Alan dışı ek arama engellendi: '{need}' -> {foreign_found}")
                notes.append(f"Ajan alan dışı araç aradı, bağlanmadı: '{need}' ({', '.join(foreign_found)})")
                return meta(
                    f"'{need}' senin alanının ({self.domain}) işi değil; ilgili araçlar "
                    f"{', '.join(foreign_found)} alanında ve sana bağlanmaz. Kullanıcının mesajındaki "
                    "diğer işler başka adımlara verildi: bu işi yapmaya çalışma. GÖREV'in kendisi "
                    f"bu işse {ABSTAIN_TOOL_NAME} ile bildir; değilse kendi görevine devam et."
                )
            new_tools = [t for t in own if t.name not in allowed_tool_names]
            for t in new_tools:
                current_tools.append(t)
                allowed_tool_names.add(t.name)
            llm_with_tools = bind(current_tools)
            if not new_tools:
                return meta(f"'{need}' için uygun yeni araç bulunamadı.")
            # Ajan bağlı araçların görevi karşılamadığını söyleyerek arar: yeni bağlananların ilki,
            # ilk aramadaki gibi, işin kendisidir. Ön adım için aradıysa iş onunla bitmez.
            if preliminary:
                preliminary_reads.update(t.name for t in new_tools if self._is_read_only_tool(t.name))
            else:
                primary.update(primary_tools_of(found, {t.name for t in new_tools}))
            notes.append(f"Ajan ek araç buldu: {[t.name for t in new_tools]} ('{need}')")
            return meta("Yeni bağlanan araçlar: " + "; ".join(f"{t.name}: {t.description}" for t in new_tools))

        def turn_finishes(turn: List[ToolExecutionRecord]) -> bool:
            """
            Ek LLM turu gerekmeden iş bitti mi?
            - Koşul sağlanmadı / bilgi istendi / uygun araç yok -> bitti.
            - Ertelenen veya kabul edilmeyen (error, invalid_address, denied) çağrı varsa -> bitmedi
              (model düzeltsin).
            - Araç çalışmadıysa (tool_failed) -> bitti: ajanın vereceği karar yok, sonuç kayıtta.
              Yeniden deneme kullanıcının kararıdır (sohbette "bir daha dene").
            - Başarılı bir YAZMA çağrısı -> bitti (alt isteğin etkisi gerçekleşti).
            - Başarılı OKUMA çağrısı, isteğin kendisiyse (primary) -> bitti.
              Yardımcı bir okumaysa (ör. önce kimlik bulmak) devam edilir.
            """
            if any(r.status in TERMINAL_SPECIAL_STATUSES for r in turn):
                return True
            if any(r.status in {"deferred", "error", "invalid_address", "denied"} for r in turn) or open_deferred(records):
                return False
            if any(r.status == "tool_failed" for r in turn):
                return True
            ok = [r for r in turn if r.success]
            if any(not self._is_read_only_tool(r.tool_name) for r in ok):
                return True
            return any(r.tool_name in primary for r in ok)

        def build(final_summary: str, forced_error: Optional[Tuple[str, str]] = None) -> AgentExecutionResult:
            open_addresses = unfixed_addresses(records)
            if open_addresses:
                # Ajan adresi düzeltmedi ve sormadı (ya da düzeltme turu yarıda kaldı): soru kaybolmaz.
                records.extend(ToolExecutionRecord(
                    tool_name=NEEDS_INFO_TOOL_NAME, status="needs_info", args=q, output=q["question"],
                    turn=records[-1].turn,
                ) for q in open_addresses)
                forced_error = None
            real = [r for r in records if r.is_real_call]
            cond_reasons = [r.output for r in records if r.status == "condition_not_met"]
            # Ertelenip yapılmamış yazmalar: iş yapılmış sayılmaz. Koşul sağlanmadıysa bilerek yapılmadılar.
            not_done = [] if cond_reasons else [
                replace(r, error="ertelendi ve sonra yapılmadı") for r in open_deferred(records)]
            if partial_results:
                open_failures = unresolved_calls(real)
                writes = [r for r in real if not self._is_read_only_tool(r.tool_name)]
                # Yazma denendiyse sonucu yazmalar belirler; yardımcı bir okuma tek başına "kısmi" yapmaz.
                failed_calls = [r for r in open_failures if r in writes] if writes else open_failures
                asked = [dict(r.args) for r in records if r.status == "needs_info"]
                wrote = any(r.success for r in writes)
                if wrote or not asked:      # hiç yazma yoksa ve soru sorulduysa işin tamamı cevabı bekliyor
                    failed_calls = failed_calls + not_done
                # Yazma yoksa: aynı okuma birkaç kayıt için istendi ve yalnızca bir kısmı geldi.
                read_some = not writes and bool(
                    {r.tool_name for r in failed_calls} & {r.tool_name for r in real if r.success})
                if (wrote and (failed_calls or asked or forced_error)) or read_some:
                    why = ([f"{len(failed_calls)} çağrı yapılamadı"] if failed_calls else []) \
                        + (["kullanıcıdan bilgi gerekiyor"] if asked else []) \
                        + ([forced_error[1]] if forced_error else [])
                    return _result(
                        success=False, partial=True, output=final_summary,
                        bound_tools=[t.name for t in current_tools],
                        executed_tools=[r.tool_name for r in records if r.tool_name not in SPECIAL_TOOL_NAMES],
                        successful_tools=[r.tool_name for r in real if r.success],
                        failed_tools=[r.tool_name for r in failed_calls],
                        deferred_tools=[r.tool_name for r in not_done],
                        missing_info=asked, failed_calls=failed_calls,
                        selected_tool_domains=sorted({TOOL_DOMAINS.get(t.name, "unknown") for t in current_tools}),
                        execution_records=list(records),
                        interrupted_by=forced_error[0] if forced_error else None,
                        error_code=PARTIAL_CODE, error="Kısmen yapıldı: " + "; ".join(why),
                    )

            # Son duruma göre değerlendir: bir araç önce hata verip sonra başarılı
            # olduysa çözülmüş sayılır. Yetkisiz (rejected) çağrılar sisteme
            # dokunmadığı için tek başına görevi başarısız yapmaz.
            last_status: Dict[str, str] = {}
            for r in real:
                last_status[r.tool_name] = r.status
            unresolved = [n for n, s in last_status.items() if s != "ok"]
            if partial_results:
                # Yazma yapıldıysa (ve kısmi değilse) kalan hatalar yardımcı okumalardandır.
                unresolved = [] if wrote else [r.tool_name for r in open_failures]

            # Ajanın kendisinin "ön adım" dediği bir okuma, görevin yapıldığı anlamına gelmez.
            job_calls = [r for r in real if r.tool_name not in preliminary_reads]
            successful = [r.tool_name for r in real if r.success]
            successful_write = any(not self._is_read_only_tool(n) for n in successful)
            failed = [r.tool_name for r in records if r.status in {"error", "tool_failed", "denied", "rejected"}]
            abstentions = [r.output for r in records if r.status == "abstain"]
            missing_info = [dict(r.args) for r in records if r.status == "needs_info"]

            code = err = None
            if forced_error:
                success, (code, err) = False, forced_error
            elif cond_reasons and not successful_write:
                # Koşul sağlanmadı: işlem bilerek yapılmadı. Hata değil, ayrı bir sonuç.
                success = False
                code, err = "CONDITION_NOT_MET", "Koşul sağlanmadı: " + " | ".join(cond_reasons)
            elif missing_info and not successful_write:
                success = False
                code, err = "NEEDS_USER_INPUT", "Kullanıcıdan bilgi gerekiyor: " + " | ".join(
                    m["question"] for m in missing_info
                )
            elif requires_tool_execution:
                success = any(r.success for r in job_calls) and not unresolved and not not_done
            else:
                success = not unresolved and bool(final_summary)

            if not success and code is None:
                if not job_calls and not unresolved and abstentions:
                    code, err = "NO_SUITABLE_TOOL", "Uygun araç yok: " + " | ".join(abstentions)
                elif not job_calls and not unresolved:
                    code, err = "NO_TOOL_EXECUTED", "Görev, başarılı bir araç çağrısı üretmeden sona erdi."
                elif any(last_status[n] == "denied" for n in unresolved):
                    code, err = "USER_DENIED", "Kullanıcı işlemi onaylamadı."
                elif not unresolved and not_done and abstentions:
                    code, err = "NO_SUITABLE_TOOL", "Uygun araç yok: " + " | ".join(abstentions)
                elif not unresolved and not_done:
                    code, err = DEFERRED_CODE, "Ertelenen işlem sonra yapılmadı."
                else:
                    code, err = "TOOL_EXECUTION_FAILED", "Bir veya daha fazla araç çağrısı başarısız oldu."

            return _result(
                success=success,
                output=final_summary,
                bound_tools=[t.name for t in current_tools],
                executed_tools=[r.tool_name for r in records if r.tool_name not in SPECIAL_TOOL_NAMES],
                successful_tools=successful,
                failed_tools=failed,
                deferred_tools=[r.tool_name for r in not_done],
                abstentions=abstentions,
                missing_info=missing_info,
                condition_not_met=" | ".join(cond_reasons) or None,
                selected_tool_domains=sorted({TOOL_DOMAINS.get(t.name, "unknown") for t in current_tools}),
                execution_records=list(records),
                error_code=code,
                error=err,
                failed_calls=failed_calls if partial_results else [],
            )

        try:
            for step in range(1, self.max_iterations + 1):
                ai_message = await llm_trace.call(
                    f"{self.agent_id} / {task_id} / tur {step}", llm_with_tools, messages, self.llm_timeout
                )
                messages.append(ai_message)

                if not ai_message.tool_calls:
                    # Bitirmeden önce bir kez hatırlat: ertelenip bir daha denenmemiş işlemler.
                    pending = [r.call_text() for r in open_deferred(records)]
                    if pending and not nudged and step < self.max_iterations:
                        nudged = True
                        logger.info(f" [{self.title}] Ertelenen işlemler hatırlatılıyor: {pending}")
                        messages.append(HumanMessage(content=(
                            f"Ertelenen ve henüz YAPILMAMIŞ işlemler var: {'; '.join(pending)}. "
                            "Gereken tüm bilgiler elindeyse ve koşul (varsa) sağlanıyorsa bu araçları "
                            "şimdi çağır. Koşul sağlanmıyorsa "
                            + (f"{CONDITION_TOOL_NAME} çağır." if condition else "nedenini yazarak bitir.")
                        )))
                        continue
                    return build(clean_thinking(ai_message.content))

                logger.info(f" [{self.title} | Tur {step}] {len(ai_message.tool_calls)} araç çağrısı istendi...")

                results = await self._execute_tool_calls(
                    ai_message.tool_calls, allowed_tool_names, approval_callback, handle_special,
                    done_writes=done_writes,
                    # Düzeltme hakkı bir turdur ve yalnızca ajanın gördüğü metinde bir adres varsa verilir.
                    return_bad_address=(
                        not any(r.status == "invalid_address" for r in records)
                        and any(mentions_email(str(m.content)) for m in messages[1:])
                    ),
                )
                turn: List[ToolExecutionRecord] = []
                for tool_message, record in results:
                    record.turn = step
                    messages.append(tool_message)
                    records.append(record)
                    turn.append(record)

                if turn_finishes(turn):
                    # Ajan kullanıcıyla konuşmadığı için özet turu yok; sonucu
                    # Asistan ham araç çıktılarından yazar.
                    return build("")

            return build("", ("MAX_ITERATIONS_REACHED", "Ajan maksimum ReAct adım sınırına ulaştı."))

        except (asyncio.TimeoutError, TimeoutError):
            logger.warning(f" [{self.title}] LLM {self.llm_timeout:.0f} sn içinde yanıt vermedi.")
            return build("", ("LLM_TIMEOUT", f"Model {self.llm_timeout:.0f} sn içinde yanıt vermedi."))

        except Exception as exc:
            logger.exception(f" [{self.title}] Ajan yürütme hatası")
            return build("", ("AGENT_EXECUTION_ERROR", f"Ajan yürütme hatası: {exc}"))


def unresolved_calls(real: List[ToolExecutionRecord]) -> List[ToolExecutionRecord]:
    """
    Çağrı başına değerlendirme: sonunda başarıya ulaşmamış çağrılar (her kayıt için son deneme).
    Başarısız bir çağrı şu durumlarda çözülmüştür:
    - aynı argümanlarla sonra başarılı olduysa;
    - model argümanı düzelttiyse: aynı aracın SONRAKİ bir yanıttaki, daha önce denenmemiş
      argümanlarla başarılı çağrısı. Bir düzeltme yalnızca bir başarısız çağrıyı çözer.
      tool_failed bu yolla çözülmez: değer yanlış değildi, farklı değerli çağrı başka bir kayıttır.
    """
    last = {r.key: r for r in real}
    first_turn: Dict[Tuple[str, str], int] = {}
    for r in real:
        first_turn.setdefault(r.key, r.turn)
    used: Set[Tuple[str, str]] = set()
    out: List[ToolExecutionRecord] = []
    for r in last.values():
        if r.success:
            continue
        if r.status == "tool_failed":
            out.append(r)
            continue
        fix = next((k for k, ok in last.items() if ok.success and k not in used and k[0] == r.tool_name
                    and first_turn[k] > r.turn), None)
        if fix is None:
            out.append(r)
        else:
            used.add(fix)
    return out


def open_deferred(records: List[ToolExecutionRecord]) -> List[ToolExecutionRecord]:
    """
    Ertelenip sonra yinelenmemiş yazma çağrıları (çağrı başına, araç adına göre değil).
    Ertelenen bir çağrı sonraki bir yanıtta şöyle çözülür:
    - aynı argümanlarla yeniden istendiyse (sonucu o çağrının kendi kaydındadır);
    - argümanı düzeltilerek istendiyse: aynı aracın, açık çağrılarla aynı olmayan yeni bir çağrısı
      argümanları kendisine en çok benzeyen TEK bir açık çağrının yerine geçer. Kabul edilmemiş
      (error, invalid_address) çağrı da açıktır: onun düzeltmesi başka bir ertelenenin yerine sayılmaz.
    """
    waiting = {"deferred", "error", "invalid_address"}
    open_calls: Dict[Tuple[str, str], ToolExecutionRecord] = {}
    seen: Set[Tuple[str, str]] = set()      # önceki yanıtlarda istenen çağrılar
    done: Set[Tuple[str, str]] = set()

    def likeness(old: ToolExecutionRecord, new: ToolExecutionRecord) -> Tuple[int, bool]:
        same = sum(1 for k, v in new.args.items() if k in old.args and old.args[k] == v)
        return same, old.status != "deferred"

    for turn in sorted({r.turn for r in records}):
        calls = {r.key: r for r in records if r.turn == turn and (r.is_real_call or r.status in waiting)}
        for key in calls:
            open_calls.pop(key, None)
        # Kalanlar önceki yanıtlardan açık; yeni argümanlı her çağrı bunlardan birini çözer.
        for key, r in calls.items():
            same_tool = [k for k, o in open_calls.items() if o.tool_name == r.tool_name]
            if key not in seen and same_tool:
                open_calls.pop(max(same_tool, key=lambda k: likeness(open_calls[k], r)))
        done.update(key for key, r in calls.items() if r.success)
        seen.update(calls)
        open_calls.update({key: r for key, r in calls.items() if r.status in waiting and key not in done})
    return [r for r in open_calls.values() if r.status == "deferred"]


def unfixed_addresses(records: List[ToolExecutionRecord]) -> List[Dict[str, Any]]:
    """
    Ajana geri verilip sonuçsuz kalan geçersiz adresler için kullanıcıya sorulacak sorular.
    Ajan sonra soru sorduysa, koşul sağlanmadıysa veya uygun araç yok dediyse soru eklenmez.
    Aynı aracın sonraki turdaki her yeni çağrısı (sonucu ne olursa olsun) bir adresi çözer.
    """
    returned = {r.key: r for r in records if r.status == "invalid_address"}
    if not returned or any(r.status in TERMINAL_SPECIAL_STATUSES for r in records):
        return []
    retries: Dict[str, Set[Tuple[str, str]]] = {}
    turn = max(r.turn for r in returned.values())
    for r in records:
        if r.is_real_call and r.turn > turn:
            retries.setdefault(r.tool_name, set()).add(r.key)
    out: List[Dict[str, Any]] = []
    for r in returned.values():
        if retries.get(r.tool_name):
            retries[r.tool_name].pop()
        else:
            out.append(address_question((invalid_email_arg(r.args) or ("", ""))[1]))
    return out


def primary_tools_of(retrieval: ToolRetrievalResult, allowed: Optional[Set[str]] = None) -> Set[str]:
    """
    Alt isteğin "kendisi" sayılan araçlar: her arama ifadesinde, bağlanan araçlar
    arasında en üst sırada çıkan aday.
    """
    allowed = set(allowed if allowed is not None else retrieval.tool_names)
    primary: Set[str] = set()
    for res in retrieval.resolutions:
        names = res.candidates or ([res.selected_tool] if res.selected_tool else [])
        first = next((n for n in names if n in allowed), None)
        if first:
            primary.add(first)
    return primary


# ---------------------------------------------------------------------------
# Kayıt
# ---------------------------------------------------------------------------

def build_agent_registry(llm: Any = None) -> Dict[str, SpecializedAgent]:
    """Sistemdeki özelleşmiş ajanların merkezi kaydı."""

    agents = [
        SpecializedAgent(
            agent_id="hr_agent",
            domain="hr",
            title="İK Ajanı",
            llm=llm,
            expertise_rules=(
                "Çalışan özlük ve insan kaynakları işlemlerini yürütür. "
                "Aylık maaş bordrosu, net maaş sorgulama, yıllık izin "
                "bakiyesi, izin talebi oluşturma, iptal ve onaylama, "
                "ekip izin takvimi, hastalık izni, fazla mesai, vardiya, "
                "performans, prim, eğitim, sağlık sigortası ve çalışma "
                "belgesi işlemleri bu alana aittir. "
                "Önemli ayrım: 'Bu ayki maaşım', 'net maaşım' ve "
                "'bordrom' İK alanıdır. Maaş avansı, maaş ödeme IBAN'ı, "
                "vergi belgesi ve banka gelir yazısı Finans alanıdır."
            ),
        ),
        SpecializedAgent(
            agent_id="mail_agent",
            domain="mail",
            title="Mail Ajanı",
            llm=llm,
            expertise_rules=(
                "Yeni e-posta gönderme, taslak hazırlama, yanıtlama, "
                "yönlendirme, zamanlanmış gönderim, ofis dışı otomatik "
                "yanıt, e-posta arama, silme, arşivleme, geri çekme, "
                "okundu durumu, klasör ve filtre kuralı, ek listeleme, "
                "gönderen engelleme, takip bayrağı, dağıtım listesi ve "
                "e-posta takvim daveti işlemlerini yürütür. Başka bir "
                "görevin sonucunu e-postada kullanması gerekiyorsa "
                "yalnızca doğrulanmış bağımlılık verisini kullanır."
            ),
        ),
        SpecializedAgent(
            agent_id="finance_agent",
            domain="finance",
            title="Finans Ajanı",
            llm=llm,
            expertise_rules=(
                "Masraf, harcırah, yemek kartı, maaş avansı, maaşın "
                "yatacağı IBAN değişikliği, vergi belgesi, bütçe, "
                "kurumsal kart, satın alma, tedarikçi, BES, banka için "
                "resmi maaş yazısı ve muhasebe döviz kuru işlemlerini "
                "yürütür. Önemli ayrım: Aylık maaş bordrosu ve net maaş "
                "sorgulaması Finans'a değil İK Ajanına aittir."
            ),
        ),
        SpecializedAgent(
            agent_id="it_agent",
            domain="it",
            title="IT Destek Ajanı",
            llm=llm,
            expertise_rules=(
                "VPN ve Active Directory erişimi, MFA sıfırlama, "
                "bilgisayar ve bilgisayar donanımı arıza kaydı (aydınlatma, "
                "elektrik ve mobilya arızaları ofis biriminindir), "
                "yazılım lisansı, misafir Wi-Fi, "
                "mailbox kotası, ortak klasör, veritabanı ve Git repo "
                "erişimi, phishing bildirimi, MDM, yazıcı, IT aksesuarı, "
                "bulut VM, firewall, video konferans lisansı, zimmetli "
                "cihazlar ve IT destek kaydı işlemlerini yürütür."
            ),
        ),
        SpecializedAgent(
            agent_id="office_agent",
            domain="office",
            title="Ofis & İdari İşler Ajanı",
            llm=llm,
            expertise_rules=(
                "Toplantı odası, yemekhane menüsü, kırtasiye, iş "
                "seyahati, personel servisi, ziyaretçi kartı, otopark, "
                "kurye, hot-desk, şirket aracı, toplantı ikramı, giriş "
                "kartı, tesis bakım (aydınlatma, elektrik ve mobilya "
                "arızaları dahil), klima, kayıp eşya, kişisel dolap, "
                "spor salonu, belge imhası ve şube iletişim işlemlerini "
                "yürütür."
            ),
        ),
    ]

    return {agent.agent_id: agent for agent in agents}
