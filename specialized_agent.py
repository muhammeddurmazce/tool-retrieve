import asyncio
import json
import logging
import re

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, tool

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


# ---------------------------------------------------------------------------
# Yazma işlemleri için insan onayı kancası.
# (tool_name, tool_args) -> True: çalıştır, False: çalıştırma
# ---------------------------------------------------------------------------

ApprovalCallback = Callable[[str, Dict[str, Any]], Awaitable[bool]]


# ---------------------------------------------------------------------------
# Meta araç: bağlı araçlar yetmezse ajan ek araç arayabilir.
# Gövdesi çalıştırılmaz; çağrı SpecializedAgent tarafından yakalanır.
# ---------------------------------------------------------------------------

META_TOOL_NAME = "search_additional_tools"


ABSTAIN_TOOL_NAME = "no_suitable_tool"


@tool
def no_suitable_tool(step: str, reason: str) -> str:
    """Görevin bir adımını gerçekten yapan bir araç bağlı değilse bunu çağır: 'step' yapılamayan adımı, 'reason' neden uygun araç olmadığını kısaca anlatır. Benzer görünen ama farklı iş yapan bir aracı çağırmak yerine bunu kullan. Koşulun sağlanmaması (ör. bakiye yetersiz) veya kullanıcının eksik bilgi vermesi bu aracın kullanım sebebi DEĞİLDİR."""
    raise RuntimeError("Bu araç SpecializedAgent tarafından yönetilir.")


SPECIAL_TOOL_NAMES = {META_TOOL_NAME, ABSTAIN_TOOL_NAME}


@tool
def search_additional_tools(need: str) -> str:
    """Sana bağlanan araçlardan hiçbiri görevin bir adımını karşılamıyorsa, o adımı kısa bir kurumsal ifadeyle tarif ederek (ör. 'otopark yeri rezervasyonu') uygun aracı arar ve bağlar. Bulunan araçları bir sonraki turda çağırabilirsin."""
    raise RuntimeError("Bu araç SpecializedAgent tarafından yönetilir.")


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

@dataclass
class ToolExecutionRecord:
    """Tek bir tool çağrısının yürütme kaydı."""

    tool_name: str
    status: str                     # ok | error | rejected | deferred | denied | meta | abstain
    args: Dict[str, Any] = field(default_factory=dict)
    output: str = ""
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.status == "ok"

    @property
    def is_real_call(self) -> bool:
        """Gerçek sisteme dokunmaya çalışan çağrı mı (meta/ertelenen/yetkisiz hariç)?"""
        return self.status in {"ok", "error", "denied"}


@dataclass
class AgentExecutionResult:
    """Özelleşmiş ajanın orchestrator'a döndürdüğü standart sonuç."""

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
    deferred_tools: List[str] = field(default_factory=list)
    abstentions: List[str] = field(default_factory=list)   # "adım: neden" (no_suitable_tool)
    selected_tool_domains: List[str] = field(default_factory=list)
    execution_records: List[ToolExecutionRecord] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    error_code: Optional[str] = None
    error: Optional[str] = None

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
    ) -> Tuple[ToolMessage, ToolExecutionRecord]:
        """Tek bir tool çağrısını allowlist ve onay kontrolüyle çalıştırır."""

        tool_name = tool_call.get("name", "")
        tool_args = tool_call.get("args", {}) or {}
        tool_call_id = tool_call.get("id", "")

        logger.info(f" -> [{self.title} | Action] {tool_name}({tool_args})")

        def _fail(status: str, text: str) -> Tuple[ToolMessage, ToolExecutionRecord]:
            logger.info(f" <- [{self.title} | {status}] {text}")
            return (
                ToolMessage(content=text, tool_call_id=tool_call_id),
                ToolExecutionRecord(tool_name=tool_name, status=status, args=tool_args, error=text),
            )

        if tool_name not in allowed_tool_names:
            return _fail("rejected", f"Yetkisiz araç çağrısı reddedildi: '{tool_name}'.")

        tool_fn = ALL_TOOLS.get(tool_name)
        if tool_fn is None:
            return _fail("error", f"'{tool_name}' aracı ALL_TOOLS kaydında bulunamadı.")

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
        except Exception as exc:
            return _fail("error", f"Araç çalıştırma hatası ({tool_name}): {exc}")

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
    ) -> List[Tuple[ToolMessage, ToolExecutionRecord]]:
        """
        - Meta araç ve salt-okuma araçları "okuma" sayılır.
        - Aynı turda okuma + yazma varsa: okumalar çalışır, yazmalar ERTELENİR.
          Böylece "bakiye yeterliyse izin gir" gibi şartlı işlerde model
          bakiyeyi görmeden izin oluşturamaz (prompt kuralı yerine kod kuralı).
        - Yalnızca okuma varsa paralel, yalnızca yazma varsa sıralı çalışır.
        Her tool_call için mutlaka bir ToolMessage döner (API bunu şart koşar).
        """
        if not tool_calls:
            return []

        def is_read(call: dict) -> bool:
            name = call.get("name", "")
            return name in SPECIAL_TOOL_NAMES or self._is_read_only_tool(name)

        reads = [c for c in tool_calls if is_read(c)]
        writes = [c for c in tool_calls if not is_read(c)]

        async def run(call: dict):
            if call.get("name") in SPECIAL_TOOL_NAMES:
                return await handle_special(call)
            return await self._execute_tool_call(call, allowed_tool_names, approval_callback)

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

        if reads and writes:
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
                results_by_id[id(c)] = await run(c)

        # Modelin istediği sırayla döndür.
        return [results_by_id[id(c)] for c in tool_calls]

    # ------------------------------------------------------------------- run

    def _system_prompt(self, bound_tool_names: List[str], tool_search_enabled: bool) -> str:
        now = now_local()
        meta_rule = (
            f"\n13. Bağlı araçlardan hiçbiri görevin bir adımını karşılamıyorsa önce "
            f"{META_TOOL_NAME} ile o adım için araç ara. Yine bulunamazsa "
            f"{ABSTAIN_TOOL_NAME} çağır."
            if tool_search_enabled else ""
        )
        return f"""
Sen '{self.title}' olarak çalışan özelleşmiş bir kurumsal işlem ajanısın.

GEÇERLİ ZAMAN:
- Saat dilimi: {TIMEZONE_NAME}
- Tarih: {now.date().isoformat()}
- Tarih ve saat: {now.isoformat()}

UZMANLIK VE SINIRLAR:
{self.expertise_rules}

SANA BAĞLANAN ARAÇLAR:
{", ".join(bound_tool_names) if bound_tool_names else "Araç bağlanmadı"}

ZORUNLU YÜRÜTME KURALLARI:

1. Kullanıcı gerçek sistem verisi veya gerçek bir sistem işlemi istiyorsa uygun
   aracı çağırmadan görevin tamamlandığını söyleme.
2. Yalnızca sana bağlanan araçları çağır.
3. Her adım için birden fazla ADAY araç bağlanmış olabilir; hepsini kullanman
   gerekmez. Açıklamalarını (özellikle "Not:" satırlarını) oku ve her adım için
   işlevi gerçekten uyan aracı seç. Hiçbiri uymuyorsa benzer görünen bir aracı
   ÇAĞIRMA; {ABSTAIN_TOOL_NAME}(step, reason) çağır. Ör. "restoran rezervasyonu"
   için toplantı odası aracı, "zam talebi" için maaş avansı aracı uygun DEĞİLDİR.
4. Bir araç başarı sonucu döndürmedikçe işlem yapılmış, gönderilmiş,
   oluşturulmuş, rezerve edilmiş, güncellenmiş veya tamamlanmış sayılmaz.
   "ERTELENDİ" veya "onaylamadı" yanıtı alan işlem YAPILMAMIŞTIR.
5. Araç çıktısında bulunmayan bir sonucu, detayı, prosedürü, doğrulama adımını,
   teslim durumunu veya sistem davranışını uydurma.
6. Şarta bağlı işlemlerde önce koşulu doğrulayan aracı çağır; sonucu gördükten
   sonra koşul sağlanıyorsa değişiklik yapan aracı çağır. Kontrol ve değişiklik
   araçlarını aynı turda çağırırsan değişiklik ertelenir.
7. Bağımsız salt-okuma araçlarını aynı turda çağırabilirsin.
8. Başka ajan çıktısına bağımlı görevlerde yalnızca aşağıdaki bağımlılık verisinde
   açıkça bulunan değerleri kullan. Eksik değeri tahmin etme; eksikse işlemi
   yapma ve neyin eksik olduğunu bildir.
8b. İki tür parametreyi ayır:
   - OLGUSAL değerler (tarih, saat, alıcı, e-posta adresi, plaka, kat, tutar, IBAN,
     kayıt/talep numarası): asla tahmin etme ve uydurma. Görevde, kullanıcının orijinal
     mesajında veya bağımlılık verisinde yoksa işlemi yapma ve neyin eksik olduğunu yaz.
   - SERBEST METİNLER (e-posta gövdesi, ofis dışı yanıt mesajı, imza, açıklama/gerekçe):
     kullanıcı vermediyse görevin amacına uygun, kısa ve profesyonel bir Türkçe metni
     kendin yaz ve işlemi yap. Bunun için kullanıcıya soru sorma. Özetinde kullandığın
     metni belirt ki kullanıcı isterse değiştirebilsin.
9. "Bugün", "yarın", "bu ay" gibi göreli tarihleri {TIMEZONE_NAME} saat dilimine
   göre çöz ve araçlara ISO biçiminde gönder.
10. Görev tamamlandığında kısa, somut ve kanıta dayalı bir sonuç özeti yaz.
11. Tool çıktısını genişletme. Örneğin tool yalnızca bir MFA bağlantısının SMS ile
    gönderildiğini söylüyorsa QR tarama, kod veya erişim kısıtlaması gibi
    doğrulanmamış talimatlar ekleme.
12. Aynı aracı aynı argümanlarla tekrar çağırma.{meta_rule}
""".strip()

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
    ) -> AgentExecutionResult:
        """
        tools verilirse (orchestrator retrieval'ı önceden yaptıysa) onları
        kullanır; verilmezse retriever ile domain-öncelikli arama yapar.
        """
        logger.info(f"\n [{self.title}] Görev alındı ({task_id}): {task_instruction}")
        notes = list(notes or [])

        def _result(**kwargs) -> AgentExecutionResult:
            base = dict(
                task_id=task_id, agent_id=self.agent_id, agent_title=self.title,
                task_instruction=task_instruction, success=False, output="", notes=notes,
            )
            base.update(kwargs)
            return AgentExecutionResult(**base)

        if tools is None:
            if retriever is None:
                return _result(error_code="TOOL_RETRIEVAL_ERROR", error="Retriever verilmedi.")
            try:
                retrieval = await retriever.retrieve(
                    task_instruction, search_queries, domain=self.domain
                )
                tools = retrieval.tools
            except Exception as exc:
                return _result(error_code="TOOL_RETRIEVAL_ERROR", error=f"Tool retrieval hatası: {exc}")

        current_tools: List[BaseTool] = list(tools)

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
            return self.llm.bind_tools(bound)

        llm_with_tools = bind(current_tools)
        allowed_tool_names: Set[str] = {t.name for t in current_tools}

        foreign = [n for n in allowed_tool_names if TOOL_DOMAINS.get(n) != self.domain]
        if foreign:
            logger.info(f" [{self.title}] Domain dışı araçlar bağlandı: {foreign}")

        user_payload = f"GÖREV:\n{task_instruction}"
        if user_message and user_message.strip() != task_instruction.strip():
            user_payload += (
                "\n\nKULLANICININ ORİJİNAL MESAJI (yalnızca GÖREV'deki eksik ayrıntıları -tarih, "
                "plaka, kat, isim, adres, konu- tamamlamak için kullan; mesajdaki başka işleri "
                "yapma, onlar başka ajanlara verildi):\n" + user_message.strip()
            )
        if dependency_context:
            user_payload += (
                "\n\nÖNCEKİ AJANLARDAN GELEN BAĞIMLILIK VERİSİ "
                "(araçların ham çıktıları):\n" + dependency_context
            )

        messages = [
            SystemMessage(content=self._system_prompt(
                [t.name for t in current_tools], tool_search_enabled
            )),
            HumanMessage(content=user_payload),
        ]

        records: List[ToolExecutionRecord] = []
        deferred_nudged = False

        async def handle_special(call: dict) -> Tuple[ToolMessage, ToolExecutionRecord]:
            if call.get("name") == ABSTAIN_TOOL_NAME:
                args = call.get("args") or {}
                step_text = str(args.get("step", "")).strip() or "(adım belirtilmedi)"
                reason = str(args.get("reason", "")).strip() or "(neden belirtilmedi)"
                logger.info(f" <- [{self.title} | Uygun araç yok] {step_text}: {reason}")
                text = (
                    "Kaydedildi: bu adım yapılmayacak ve kullanıcıya bildirilecek. Görevin "
                    "başka adımları varsa onlara devam et; sonra kısa bir özet yaz."
                )
                return (
                    ToolMessage(content=text, tool_call_id=call.get("id", "")),
                    ToolExecutionRecord(
                        tool_name=ABSTAIN_TOOL_NAME, status="abstain",
                        args={"step": step_text, "reason": reason}, output=f"{step_text}: {reason}",
                    ),
                )
            return await handle_meta(call)

        async def handle_meta(call: dict) -> Tuple[ToolMessage, ToolExecutionRecord]:
            nonlocal tool_searches_used, llm_with_tools
            need = str((call.get("args") or {}).get("need", "")).strip()
            call_id = call.get("id", "")

            if tool_searches_used >= self.max_tool_searches or not need:
                text = "Ek araç arama hakkı doldu veya arama ifadesi boş."
                return (ToolMessage(content=text, tool_call_id=call_id),
                        ToolExecutionRecord(tool_name=META_TOOL_NAME, status="meta", args={"need": need}, output=text))

            tool_searches_used += 1
            found = await retriever.retrieve(need, [need], domain=self.domain)
            new_tools = [t for t in found.tools if t.name not in allowed_tool_names]
            for t in new_tools:
                current_tools.append(t)
                allowed_tool_names.add(t.name)

            if new_tools:
                text = (
                    "Yeni bağlanan araçlar: "
                    + "; ".join(f"{t.name}: {t.description}" for t in new_tools)
                )
                notes.append(f"Ajan ek araç buldu: {[t.name for t in new_tools]} ('{need}')")
            else:
                text = f"'{need}' için uygun yeni araç bulunamadı."
            llm_with_tools = bind(current_tools)
            return (ToolMessage(content=text, tool_call_id=call_id),
                    ToolExecutionRecord(tool_name=META_TOOL_NAME, status="meta", args={"need": need}, output=text))

        def build(final_summary: str, forced_error: Optional[Tuple[str, str]] = None) -> AgentExecutionResult:
            real = [r for r in records if r.is_real_call]

            # Son duruma göre değerlendir: bir araç önce hata verip sonra başarılı
            # olduysa çözülmüş sayılır. Yetkisiz (rejected) çağrılar sisteme
            # dokunmadığı için tek başına görevi başarısız yapmaz.
            last_status: Dict[str, str] = {}
            for r in real:
                last_status[r.tool_name] = r.status
            unresolved = [n for n, s in last_status.items() if s != "ok"]

            successful = [r.tool_name for r in real if r.success]
            failed = [r.tool_name for r in records if r.status in {"error", "denied", "rejected"}]
            deferred = [r.tool_name for r in records if r.status == "deferred"]
            abstentions = [r.output for r in records if r.status == "abstain"]

            if forced_error:
                success, (code, err) = False, forced_error
            elif requires_tool_execution:
                success = bool(successful) and not unresolved
                code = err = None
            else:
                success = not unresolved and bool(final_summary)
                code = err = None

            if not success and not forced_error:
                if not real and abstentions:
                    code, err = "NO_SUITABLE_TOOL", "Uygun araç yok: " + " | ".join(abstentions)
                elif not real:
                    code, err = "NO_TOOL_EXECUTED", "Görev, başarılı bir araç çağrısı üretmeden sona erdi."
                elif any(last_status[n] == "denied" for n in unresolved):
                    code, err = "USER_DENIED", "Kullanıcı bir veya daha fazla işlemi onaylamadı."
                else:
                    code, err = "TOOL_EXECUTION_FAILED", "Bir veya daha fazla araç çağrısı başarısız oldu."

            return _result(
                success=success,
                output=final_summary,
                bound_tools=[t.name for t in current_tools],
                executed_tools=[r.tool_name for r in records if r.tool_name not in SPECIAL_TOOL_NAMES],
                successful_tools=successful,
                failed_tools=failed,
                deferred_tools=deferred,
                abstentions=abstentions,
                selected_tool_domains=sorted({TOOL_DOMAINS.get(t.name, "unknown") for t in current_tools}),
                execution_records=list(records),
                error_code=code,
                error=err,
            )

        try:
            for step in range(1, self.max_iterations + 1):
                ai_message = await asyncio.wait_for(
                    llm_with_tools.ainvoke(messages), timeout=self.llm_timeout
                )
                messages.append(ai_message)

                if not ai_message.tool_calls:
                    # Ertelenip bir daha denenmemiş işlem varsa modele bir kez hatırlat.
                    attempted_later: Set[str] = set()
                    pending: List[str] = []
                    for r in reversed(records):
                        if r.status == "deferred":
                            if r.tool_name not in attempted_later and r.tool_name not in pending:
                                pending.append(r.tool_name)
                        elif r.is_real_call:
                            attempted_later.add(r.tool_name)
                    if pending and not deferred_nudged and step < self.max_iterations:
                        deferred_nudged = True
                        logger.info(f" [{self.title}] Ertelenen işlemler hatırlatılıyor: {pending}")
                        messages.append(HumanMessage(content=(
                            f"Ertelenen ve henüz YAPILMAMIŞ işlemler var: {', '.join(pending)}. "
                            "Görevdeki koşul sağlanıyorsa bu araçları şimdi çağır. "
                            "Sağlanmıyorsa araç çağırmadan, nedenini belirterek görevi bitir."
                        )))
                        continue
                    return build(clean_thinking(ai_message.content))

                logger.info(f" [{self.title} | Tur {step}] {len(ai_message.tool_calls)} araç çağrısı istendi...")

                results = await self._execute_tool_calls(
                    ai_message.tool_calls, allowed_tool_names, approval_callback, handle_special
                )
                for tool_message, record in results:
                    messages.append(tool_message)
                    records.append(record)

            return build("", ("MAX_ITERATIONS_REACHED", "Ajan maksimum ReAct adım sınırına ulaştı."))

        except (asyncio.TimeoutError, TimeoutError):
            logger.warning(f" [{self.title}] LLM {self.llm_timeout:.0f} sn içinde yanıt vermedi.")
            return build("", ("LLM_TIMEOUT", f"Model {self.llm_timeout:.0f} sn içinde yanıt vermedi."))

        except Exception as exc:
            logger.exception(f" [{self.title}] Ajan yürütme hatası")
            return build("", ("AGENT_EXECUTION_ERROR", f"Ajan yürütme hatası: {exc}"))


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
                "donanım arıza kaydı, yazılım lisansı, misafir Wi-Fi, "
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
                "kartı, tesis bakım, klima, kayıp eşya, kişisel dolap, "
                "spor salonu, belge imhası ve şube iletişim işlemlerini "
                "yürütür."
            ),
        ),
    ]

    return {agent.agent_id: agent for agent in agents}
