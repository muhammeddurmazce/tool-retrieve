"""
Asistan: mesajdan arama ifadeleri çıkarır, yalnızca bulunan araçları bağlar ve işi tek döngüde yapar.

1. _queries: mesajın gerektirdiği işlem ve bilgiler için kısa arama ifadeleri yazılır. İfadeler yalnızca araç
   bulmak içindir; işi bölmez, sıralamaz, bağımlılık kurmaz.
2. _find: her ifade için araç araması yapılır (retriever.py).
3. handle: bütün mesajı, geçmişi ve araç sonuçlarını gören tek döngü çalışır. Araç çağırmayan yanıt döngüyü bitirir.

Sohbetin durumu mesaj geçmişidir (Conversation.turns): eksik bilgi, yarım kalan iş ve yapılmış işlemler ayrı
bir kayıtta tutulmaz.
"""
import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

import llm_trace
from config import get_main_llm, get_router_llm
from retriever import DomainToolRetriever
from tools_pool import ALL_TOOLS, TOOL_DOMAINS

logger = logging.getLogger(__name__)

MAX_ROUNDS = 8          # bir mesajda en fazla model yanıtı
MAX_HISTORY = 5         # modele verilen önceki tur sayısı
MAX_TOOLS = 40          # aramanın bağlayabileceği araç; ifade başına 4 araç gelir, sınır çok istekli mesajı kesmemeli
SEARCH_TIMEOUT, AGENT_TIMEOUT, TOOL_TIMEOUT = 60.0, 90.0, 60.0
UNREADABLE = "(Sistem) Son yanıtın boş geldi ya da araç çağrın okunamadı; o çağrı çalışmadı. Çağrıyı yeniden yap ya da yanıtını yaz."

try:
    TIMEZONE = ZoneInfo("Europe/Istanbul")
except ZoneInfoNotFoundError:       # Windows'ta tzdata kurulu değilse
    TIMEZONE = timezone(timedelta(hours=3))
WEEKDAYS = ("Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar")

SEARCH_PROMPT = """Kurumsal bir asistanın araç arama adımısın. Araçlar İK, e-posta, finans, IT ve ofis işlerini kapsar.
Kullanıcının SON mesajını karşılamak için gereken her işlemi ve asistanın bir yerden bulup getirmesi gereken her
bilgiyi ayrı birer kısa arama ifadesi olarak yaz. Tarih, ad, adres gibi değerleri yazma. Aynı işlem birkaç kez
yapılacaksa bir kez yaz. Bir bilgi birine iletilecekse hem bilgiyi getirmeyi hem iletmeyi yaz. Son mesaj önceki bir
işin devamıysa o işi yaz. Yapılacak iş yoksa boş liste ver.
Yalnızca JSON yaz: {"queries": ["...", "..."]}"""

SYSTEM_PROMPT = """Kurumsal bir asistansın; kullanıcının işlerini sana bağlı araçlarla yaparsın. Yanıtın Türkçe, kısa ve düz metin olsun.
Zaman: {now}

- Mesajdaki her isteği ele al: yap, eksik bilgisini ask_user ile sor ya da yapılamadığını söyle.
- Olgusal değerleri (tarih, adres, tutar, ad, numara) yalnızca kullanıcının sözlerinden veya araç sonuçlarından al, uydurma.
  "yarın", "salı" gibi günleri kendin çöz; yılı söylenmemiş tarih için en yakın gelecek yılı al. Mail metni, konu,
  açıklama gibi serbest metinleri kendin yaz, sorma.
- Bir araçla getirebileceğin bilgiyi kullanıcıya sorma: önce getir. Uygun araç bağlı değilse find_tools ile ara; yine
  yoksa o işi yapamadığını söyle, benzer başka bir işlem yapma.
- Birbirini beklemeyen çağrıları aynı yanıtta yap. Bir iş başka bir sonuca veya koşula bağlıysa önce sonucu gör; koşul
  sağlanmıyorsa o işi yapma.
- Bir isteğin bilgisi eksikse yalnızca onu sor, diğerlerini yap.
- Hata veren aracı kendiliğinden yeniden deneme. Geçmişte yapılmış bir işi kullanıcı açıkça istemedikçe tekrarlama.
- Hepsi bitince son yanıtı yaz: ne yapıldı, ne yapılamadı, ne soruluyor. Yalnızca araç sonuçlarında gördüğünü yapıldı say."""


@tool
def find_tools(need: str) -> str:
    """Bağlı araçların hiçbiri gereken işi yapmıyorsa veya gereken bilgiyi getirmiyorsa yeni araç arar. 'need': tek bir işlem ya da bilgi, kısa bir ifade."""


@tool
def ask_user(tool_name: str, missing: List[str], question: str) -> str:
    """Bir aracı çağırmak için gereken olgusal bir değer (tarih, saat, e-posta adresi, plaka, tutar, ad, numara) mesajda, konuşmada ve araç sonuçlarında yoksa kullanıcıya sorar. 'tool_name': değer gelince çağıracağın araç."""


@dataclass
class ToolCall:
    """Bir araç çağrısı. status: ok | error | tool_failed | invalid_address | rejected | duplicate"""
    tool_name: str
    status: str
    args: Dict[str, Any]
    output: str


@dataclass
class Reply:
    text: str
    queries: List[str] = field(default_factory=list)
    bound_tools: List[str] = field(default_factory=list)
    calls: List[ToolCall] = field(default_factory=list)
    questions: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None         # model yanıt vermediyse neden
    jobs: List["Job"] = field(default_factory=list)     # ajanlı yapıda verilen işler, veriliş sırasıyla


@dataclass
class Job:
    """Bir ajana verilen iş; reply o ajanın kendi sonucudur."""
    agent: str
    work: str
    reply: Reply


@dataclass
class Conversation:
    turns: List[List[BaseMessage]] = field(default_factory=list)


# ---------------------------------------------------------------- yardımcılar

def now_text() -> str:
    now = datetime.now(TIMEZONE)
    return f"{now:%Y-%m-%d} {WEEKDAYS[now.weekday()]}"


def clean_thinking(content: Any) -> str:
    """Yanıt metni, modelin <think> bölümü olmadan (açılışı veya kapanışı eksik olsa da)."""
    if isinstance(content, list):
        content = "\n".join(b if isinstance(b, str) else str(b.get("text", "")) for b in content)
    text = re.sub(r"<think\b[^>]*>.*?</think>", "", content or "", flags=re.S | re.I)
    text = re.sub(r"^.*?</think>", "", text, flags=re.S | re.I)
    return re.sub(r"<think\b[^>]*>.*$", "", text, flags=re.S | re.I).strip()


_EMAIL_ARGS = {"recipient", "sender_email", "member_email", "cc", "bcc"}
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def invalid_email(args: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Adres alanında adres yerine ad yazılmışsa (alan, değer)."""
    for name, value in args.items():
        if name not in _EMAIL_ARGS or (name in {"cc", "bcc"} and not value):
            continue
        parts = [p.strip() for p in re.split(r"[,;]", str(value or ""))]
        bad = [p for p in parts if not _EMAIL.match(p)]
        if bad:
            return name, bad[0]
    return None


def unfinished_text(reply: "Reply") -> str:
    """Döngü son yanıtı yazamadan bittiyse kullanıcıya giden metin: ne yapıldığı çağrı kayıtlarından yazılır."""
    done = [f"- {c.output}" for c in reply.calls if c.status == "ok"]
    failed = [f"- {c.output}" for c in reply.calls if c.status in {"error", "tool_failed"}]
    asked = [f"- {q.get('question', '')}" for q in reply.questions]
    lines = ["İsteklerinin hepsini tamamlayamadım, işlem yarıda kesildi."]
    for title, items in (("Tamamlananlar:", done), ("Yapılamayan veya sonucu bilinmeyenler:", failed), ("Yanıtını beklediklerim:", asked)):
        lines += [title, *items] if items else []
    return "\n".join([*lines, "Burada yazmayan işler yapılmadı." if done or failed else "Hiçbir işlem yapılmadı."])


def unreadable(out: Any) -> List[BaseMessage]:
    """Yanıt boşsa ya da bir araç çağrısı okunamadıysa modele yalnızca sonraki turda gösterilecek uyarı; değilse boş liste."""
    empty = not out.tool_calls and not clean_thinking(out.content)
    return [HumanMessage(UNREADABLE)] if empty or getattr(out, "invalid_tool_calls", None) else []


def call_key(name: str, args: Dict[str, Any]) -> str:
    return name + json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)


# ---------------------------------------------------------------- döngü

async def run_tool(name: str, args: Dict[str, Any], bound: Dict[str, None], done: Set[str]) -> ToolCall:
    if name not in bound:
        return ToolCall(name, "rejected", args, f"'{name}' bağlı değil.")
    if call_key(name, args) in done:
        return ToolCall(name, "duplicate", args, "Bu işlem bu mesajda zaten yapıldı.")
    bad = invalid_email(args)
    if bad:
        return ToolCall(name, "invalid_address", args, f"Yapılmadı: {bad[0]} geçerli bir e-posta adresi değil "
                                                       f"({bad[1]!r}). Adres bilinmiyorsa ask_user ile sor.")
    try:
        result = await asyncio.wait_for(ALL_TOOLS[name].ainvoke(args), TOOL_TIMEOUT)
    except asyncio.TimeoutError:
        return ToolCall(name, "tool_failed", args, f"{name} {TOOL_TIMEOUT:g} saniyede yanıt vermedi; işlemin yapılıp "
                                                   "yapılmadığı bilinmiyor.")
    except Exception as exc:
        return ToolCall(name, "tool_failed", args, f"Yapılamadı: {exc}")
    # Gerçek sistemler iş hatasını {"status": "rejected", "message": ...} olarak döndürebilir.
    if isinstance(result, dict) and str(result.get("status", "ok")).lower() not in {"ok", "success", "done"}:
        return ToolCall(name, "error", args, json.dumps(result, ensure_ascii=False))
    done.add(call_key(name, args))
    return ToolCall(name, "ok", args, result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str))


async def run_loop(step: str, llm: Any, system: Callable[[Iterable[str]], str], history: List[BaseMessage],
                   new: List[BaseMessage], bound: Dict[str, None], done: Set[str], reply: Reply,
                   find: Callable[[List[str]], Awaitable[List[str]]]) -> None:
    """Model araç çağırmayan bir yanıt verene kadar sürer; mesajları new'e, çağrı ve soruları reply'a ekler."""
    warning: List[BaseMessage] = []
    for _ in range(MAX_ROUNDS):
        reply.bound_tools = list(dict.fromkeys([*reply.bound_tools, *bound]))
        tools = [*(ALL_TOOLS[n] for n in bound), find_tools, ask_user]
        out = await llm_trace.call(step, llm.bind_tools(tools), [SystemMessage(system(bound)), *history, *new, *warning], AGENT_TIMEOUT)
        calls, warning = out.tool_calls or [], unreadable(out)
        if not calls and warning:
            continue
        if not calls:
            new.append(AIMessage(clean_thinking(out.content)))
            return
        results = []
        for c in calls:
            name, args = c["name"], c["args"] or {}
            if name == "find_tools":
                found = await find([str(args.get("need", ""))])
                bound.update(dict.fromkeys(found))
                text = "Bağlandı: " + ", ".join(found) if found else "Uygun araç bulunamadı."
            elif name == "ask_user":
                reply.questions.append(args)
                text = "Soru not edildi. Bilgisi tam olan işleri bitir, soruyu son yanıtında yaz."
            else:
                call = await run_tool(name, args, bound, done)
                reply.calls.append(call)
                text = call.output
            logger.info(f"[{step}] {name}({args}) -> {text}")
            results.append(ToolMessage(text, tool_call_id=c["id"]))
        new += [AIMessage(clean_thinking(out.content), tool_calls=calls), *results]
    new.append(AIMessage(unfinished_text(reply)))


# ---------------------------------------------------------------- asistan

class Assistant:
    def __init__(self, retriever: Any = None, llm: Any = None, search_llm: Any = None,
                 domain_prompts: Optional[Dict[str, str]] = None):
        # domain_prompts: aracı bağlanan alanın kılavuzu sistem promptuna eklenir.
        self.domain_prompts = domain_prompts or {}
        self.retriever = retriever or DomainToolRetriever(max_selected_tools=MAX_TOOLS)
        self.llm = llm or get_main_llm()
        self.search_llm = search_llm or get_router_llm()

    async def _queries(self, message: str, turns: List[List[BaseMessage]]) -> List[str]:
        past = "\n".join(f"{'Kullanıcı' if isinstance(m, HumanMessage) else 'Asistan'}: {m.content}"
                         for t in turns for m in (t[0], t[-1]))
        out = await llm_trace.call("arama ifadeleri", self.search_llm, [
            SystemMessage(SEARCH_PROMPT),
            HumanMessage(f"Önceki konuşma:\n{past or '-'}\n\nSon mesaj:\n{message}")], SEARCH_TIMEOUT)
        text = clean_thinking(out.content)
        try:
            return [str(q) for q in json.JSONDecoder().raw_decode(text[text.index("{"):])[0]["queries"]]
        except (ValueError, KeyError, TypeError):
            return [message]        # bozuk yanıt: mesajın kendisiyle ara

    async def _find(self, queries: List[str]) -> List[str]:
        return (await self.retriever.retrieve(queries[0], queries)).tool_names if queries else []

    async def handle(self, message: str, conversation: Optional[Conversation] = None) -> Reply:
        conversation = conversation or Conversation()
        turns = conversation.turns[-MAX_HISTORY:]
        reply = Reply("")
        new: List[BaseMessage] = [HumanMessage(message)]
        try:
            await self._loop(message, turns, new, reply)
        except Exception as exc:
            # Yapılmış işlemler geçmişte kalmalı; yoksa kullanıcı yeniden isteyince ikinci kez yapılırlar.
            logger.warning(f"[Hata] {type(exc).__name__}: {exc}")
            reply.error = f"{type(exc).__name__}: {exc}"
            new.append(AIMessage(unfinished_text(reply)))
        reply.text = new[-1].content
        conversation.turns.append(new)
        return reply

    async def _loop(self, message: str, turns: List[List[BaseMessage]], new: List[BaseMessage], reply: Reply) -> None:
        reply.queries = await self._queries(message, turns)
        logger.info(f"[Arama] {reply.queries}")
        # Geçmişte çağrılan araçlar da bağlanır: devam eden iş aynı araca ihtiyaç duyar.
        used = [c["name"] for t in turns for m in t if isinstance(m, AIMessage) for c in m.tool_calls]
        bound = dict.fromkeys([*await self._find(reply.queries), *(n for n in used if n in ALL_TOOLS)])
        await run_loop("asistan", self.llm, self._system, [m for t in turns for m in t], new, bound, set(), reply, self._find)

    def _system(self, bound: Iterable[str]) -> str:
        text = SYSTEM_PROMPT.format(now=now_text())
        domains = dict.fromkeys(TOOL_DOMAINS[n] for n in bound)
        guides = [self.domain_prompts[d] for d in domains if d in self.domain_prompts]
        return "\n\n".join([text, *guides])
