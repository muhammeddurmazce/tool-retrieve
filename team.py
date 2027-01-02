"""
Ajanlı asistan: işi alan ajanlarına verir, sonuçlarını görür, kalan işe ondan sonra karar verir.

- Asistan bütün mesajı ve geçmişi görür; alan kılavuzlarını görmez, yalnızca ajanların kısa tanıtımını bilir.
  Baştan plan yapmaz: her yanıtında o an yapılabilecek işleri verir (delegate).
- Ajan kendi uzun kılavuzuyla (prompts/<alan>.md) çalışır, araçlarını yalnızca kendi alanında retrieval ile bulur.
- Rapor koddan üretilir: çağrılar ve ham çıktıları, sorular, ajanın notu.
"""
import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Set

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

import flow_trace
import llm_trace
from agent import (AGENT_TIMEOUT, MAX_HISTORY, MAX_ROUNDS, MAX_TOOLS, Conversation, Reply, clean_thinking, now_text, run_loop,
                   unfinished_text, unreadable)
from config import get_main_llm
from retriever import DomainToolRetriever
from tools_pool import TOOL_DOMAINS

logger = logging.getLogger(__name__)

DOMAINS = ("hr", "mail", "finance", "it", "office")
PROMPT_DIR = Path(__file__).with_name("prompts")


def load_domain_prompts() -> Dict[str, str]:
    return {d: (PROMPT_DIR / f"{d}.md").read_text(encoding="utf-8") for d in DOMAINS}


ASSISTANT_PROMPT = """Kurumsal bir asistansın. İşleri kendin yapmazsın: alan ajanlarına verir (delegate), raporlarını görür, kalan işe ondan
sonra karar verirsin. Yanıtın Türkçe, kısa ve düz metin olsun.
Zaman: {now}

Ajanlar:
- hr: bordro ve net maaş, prim, performans, izinler, evden çalışma, fazla mesai, vardiya, eğitim, referans, kişisel
  bilgiler, sağlık sigortası, çalışma belgesi, İK politikaları.
- mail: e-posta gönderme, zamanlama, taslak, yanıt, iletme, arama, düzenleme, ofis dışı yanıt, imza, dağıtım listesi.
- finance: masraf, maaş avansı, IBAN, vergi belgesi, kurumsal kart, harcırah, tedarikçi ve fatura, satın alma, bütçe
  raporu, kurlar, yemek kartı, BES, kasa, banka maaş yazısı.
- it: VPN, hesap kilidi, MFA, bilgisayar ve yazıcı arızası, lisans, aksesuar, misafir Wi-Fi, posta kotası, klasör,
  veritabanı ve Git erişimi, sanal sunucu, güvenlik duvarı, zimmet, destek kaydı.
- office: toplantı odası, menü, kırtasiye, seyahat, servis, ziyaretçi kartı, otopark, kurye, ortak masa, havuz aracı,
  ikram, giriş kartı, tesis bakımı, klima, kayıp eşya, dolap, spor salonu, evrak imhası, şube adresleri.

- Mesajdaki her isteği izle: sonunda her biri yapılmış, yapılamamış ya da kullanıcıya sorulmuş olmalı.
- Bir ajana, şimdi yapılabilecek bütün işlerini tek çağrıda ver. Birbirini beklemeyen ajanları aynı yanıtta çağır.
- Bir iş başka bir işin sonucuna dayanıyorsa (onun getireceği bilgiyi kullanıyor, onu koşul alıyor ya da yapıldığını
  birine bildiriyorsa) önce ötekini ver, raporunu gördükten sonra bunu ver.
- İşi kullanıcının sözleriyle ve verdiği bütün değerlerle yaz. Nasıl yapılacağını ajan bilir: kullanıcının istemediği
  içerik, ayrıntı, zaman veya koşul ekleme, metni ajan yerine yazma. Bilgisi eksik görünen işi de ver; gerekeni ajan sorar.
- Bu mesajda bir ajanın kural nedeniyle yapmadığı ya da hata alan işi kendiliğinden yeniden verme, başka yoldan deneme.
  Önceki mesajlarda yapılamamış bir işi kullanıcı yeniden isterse ver. Yapılmış bir işi kullanıcı açıkça istemedikçe
  tekrarlatma.
- Hiçbir ajanın alanına girmeyen işin yapılamadığını söyle, benzer başka bir işlem yaptırma.
- Hepsi bitince son yanıtı yaz: ne yapıldı, ne yapılamadı ve neden, ne soruluyor. Yalnızca raporlardaki çağrılarda
  gördüğünü yapıldı say."""

AGENT_PROMPT = """{guide}

# Çalışma biçimi
Zaman: {now}
- Sana verilen iş, mesajdaki hangi isteklerin sende olduğunu söyler; diğerleri başka ajanlardadır, onları yapma. Ne
  istendiğini kullanıcının sözleri belirler: işte kullanıcının istemediği bir ayrıntı geçiyorsa onu yapma ve sorma.
- Olgusal değerleri (tarih, adres, tutar, ad, numara) yalnızca kullanıcının sözlerinden veya sonuçlardan al, uydurma.
  "yarın", "salı" gibi günleri kendin çöz; yılı söylenmemiş tarih için en yakın gelecek yılı al.
- Uygun araç bağlı değilse find_tools ile ara. Bilgisi eksik işi ask_user ile sor, diğerlerini yap.
- Birbirini beklemeyen çağrıları aynı yanıtta yap. Hata veren aracı yeniden deneme.
- Bitince araç çağırmadan asistana kısa bir not yaz: sana verilen işin sonucu; yapılmayan kısmı varsa hangisi ve neden."""


@tool
def delegate(agent: Literal["hr", "mail", "finance", "it", "office"],
             waits_for: List[Literal["hr", "mail", "finance", "it", "office"]], work: str, tool_searches: List[str]) -> str:
    """Bir alan ajanına iş verir ve raporunu döndürür. 'waits_for': bu iş, henüz raporu gelmemiş başka bir ajanın işine dayanıyorsa (sonucunu kullanıyor, koşul alıyor ya da yapıldığını bildiriyorsa) o ajan; dayanmıyorsa boş liste. 'work': ajanın yapacağı istekler, kullanıcının sözleri ve verdiği değerlerle; ek ayrıntı veya hazır metin olmadan. 'tool_searches': ajanın araçlarını bulmak için, her işlem veya bilgi için değer içermeyen kısa bir arama ifadesi."""


def waiting_calls(calls: List[dict]) -> Dict[str, str]:
    """Bu yanıttaki başka bir ajanın sonucunu bekleyen çağrılar: kimlik -> asistana dönen metin."""
    agents = {str((c["args"] or {}).get("agent")) for c in calls}
    waits = {c["id"]: [a for a in (c["args"] or {}).get("waits_for") or [] if a in agents and a != c["args"].get("agent")]
             for c in calls}
    if all(waits.values()):         # herkes birbirini bekliyorsa hiçbiri başlamazdı
        return {}
    return {i: f"Henüz verilmedi: {', '.join(w)} ajanının sonucunu bekliyor. Rapora göre hâlâ gerekiyorsa şimdi yeniden ver."
            for i, w in waits.items() if w}


def report_text(reply: Reply) -> str:
    lines = [f"- {c.tool_name}({c.args}) [{c.status}]: {c.output}" for c in reply.calls]
    lines += [f"- Kullanıcıya sorulacak: {q.get('question', '')}" for q in reply.questions]
    return "\n".join(["Çağrılar:" if reply.calls else "Hiç araç çalışmadı.", *lines, f"Ajanın notu: {reply.text}"])


def history_text(turns: List[List[BaseMessage]]) -> str:
    label = {HumanMessage: "Kullanıcı", ToolMessage: "Ajan raporu", AIMessage: "Asistan"}
    return "\n".join(f"{label[type(m)]}: {m.content}" for t in turns for m in t if m.content) or "-"


class TeamAssistant:
    def __init__(self, retriever: Any = None, llm: Any = None, domain_prompts: Optional[Dict[str, str]] = None):
        self.retriever = retriever or DomainToolRetriever(max_selected_tools=MAX_TOOLS)
        self.llm = llm or get_main_llm()
        self.search_llm = self.llm
        self.domain_prompts = domain_prompts or load_domain_prompts()

    async def handle(self, message: str, conversation: Optional[Conversation] = None) -> Reply:
        conversation = conversation or Conversation()
        turns = conversation.turns[-MAX_HISTORY:]
        reply = Reply("")
        new: List[BaseMessage] = [HumanMessage(message)]
        try:
            await self._loop(message, turns, new, reply)
        except Exception as exc:
            logger.warning(f"[Hata] {type(exc).__name__}: {exc}")
            reply.error = f"{type(exc).__name__}: {exc}"
            new.append(AIMessage(unfinished_text(reply)))
        reply.text = new[-1].content
        conversation.turns.append(new)
        return reply

    async def _loop(self, message: str, turns: List[List[BaseMessage]], new: List[BaseMessage], reply: Reply) -> None:
        llm, history, done = self.llm.bind_tools([delegate]), [m for t in turns for m in t], set()
        warning: List[BaseMessage] = []
        reports: List[str] = []         # bu mesajda şimdiye kadarki raporlar; sonraki ajanlar da görür
        for _ in range(MAX_ROUNDS):
            out = await llm_trace.call("asistan", llm, [
                SystemMessage(ASSISTANT_PROMPT.format(now=now_text())), *history, *new, *warning], AGENT_TIMEOUT, [delegate])
            calls, warning = out.tool_calls or [], unreadable(out)
            if not calls and warning:
                continue
            if not calls:
                new.append(AIMessage(clean_thinking(out.content)))
                return
            # Aynı yanıtta verilen başka bir ajanı bekleyen iş çalışmaz: asistan o raporu görüp yeniden karar verir.
            texts = waiting_calls(calls)
            ready = [c for c in calls if c["id"] not in texts]
            for c in calls:
                if c["id"] in texts:
                    with flow_trace.span("hold", str(c["args"].get("agent")), **c["args"]) as got:
                        got["report"] = texts[c["id"]]
            # Farklı ajanlar aynı anda, aynı ajanın çağrıları sırayla çalışır.
            groups: Dict[str, List[dict]] = {}
            for c in ready:
                groups.setdefault(str((c["args"] or {}).get("agent")), []).append(c)

            async def run_group(domain: str, group: List[dict]) -> None:
                seen = list(reports)
                for c in group:
                    with flow_trace.span("agent", domain, **c["args"] or {}) as got:
                        texts[c["id"]] = got["report"] = await self._run_agent(domain, c["args"] or {}, message, turns, seen, done, reply)
                    seen.append(texts[c["id"]])

            await asyncio.gather(*(run_group(d, g) for d, g in groups.items()))
            reports += [texts[c["id"]] for c in ready]
            new += [AIMessage(clean_thinking(out.content), tool_calls=calls),
                    *(ToolMessage(texts[c["id"]], tool_call_id=c["id"]) for c in calls)]
        new.append(AIMessage(unfinished_text(reply)))

    async def _run_agent(self, domain: str, args: Dict[str, Any], message: str, turns: List[List[BaseMessage]],
                         reports: List[str], done: Set[str], reply: Reply) -> str:
        if domain not in self.domain_prompts:
            return f"'{domain}' adlı ajan yok."
        work, own = str(args.get("work", "")), Reply("Yarıda kesildim; yukarıda çağrısı görünmeyen işler yapılmadı.")

        async def find(queries: List[str]) -> List[str]:
            found = await self.retriever.retrieve(work, queries, domain=domain)
            return [n for n in found.tool_names if TOOL_DOMAINS[n] == domain]

        def system(_: Iterable[str]) -> str:
            return AGENT_PROMPT.format(guide=self.domain_prompts[domain], now=now_text())

        queries = [str(q) for q in args.get("tool_searches") or []] or [work]
        new: List[BaseMessage] = [HumanMessage(
            # Kılavuzlar "başka birimin işi sana geldiğinde belirt" der: diğer isteklerin gelmediği söylenmezse ajan onları da raporlar.
            f"Önceki konuşma:\n{history_text(turns)}\n\nKullanıcının asistana yazdığı son mesaj (bağlam için; içindeki diğer "
            f"istekler sana gelmedi, onları asistan takip ediyor):\n{message}\n\n"
            f"Bu mesajda ajanların şimdiye kadarki raporları:\n{chr(10).join(reports) or '-'}\n\n"
            f"SANA VERİLEN İŞ (yalnızca bunu yap ve yalnızca bunu raporla):\n{work}")]
        logger.info(f"[{domain}] {work} | arama: {queries}")
        try:
            await run_loop(f"ajan {domain}", self.llm, system, [], new, dict.fromkeys(await find(queries)), done, own, find)
            own.text = new[-1].content
        except Exception as exc:        # diğer ajanların sonucu kaybolmasın; yapılan çağrılar raporda kalır
            logger.warning(f"[{domain}] {type(exc).__name__}: {exc}")
            reply.error = own.error = f"{domain}: {type(exc).__name__}: {exc}"
        reply.queries += queries
        reply.calls += own.calls
        reply.questions += own.questions
        reply.bound_tools = list(dict.fromkeys([*reply.bound_tools, *own.bound_tools]))
        return f"[{domain} ajanı]\n{report_text(own)}"
