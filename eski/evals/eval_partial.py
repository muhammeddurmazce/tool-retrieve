"""
Kısmi başarı ölçümü: bir iş birkaç kayıt içerdiğinde ve bir kısmı yapılamadığında döngü tutarlı mı?

Araçlar normalde hiç hata vermediği için diğer eval'ler bu durumu görmez. Burada seçilen bir
kayıt için araca bilerek hata verdirilir (kalıcı ya da ilk N denemede) ve iki profil aynı
senaryolarda karşılaştırılır: yeni (partial_results=False) ve kismi (varsayılan, partial_results=True).

Bir koşu şu üçü doğruysa geçer. Ölçütler kullanıcının gördüğü sonuca bakar, profilin iç durum
adlarına değil; bu yüzden iki profil için de aynıdır:
  kayıt   konuşma sonunda her beklenen kayıt tam bir kez yapılmış (çift veya eksik kayıt yok)
  yanıt   asistanın yanıtı her kayıt için gerçeği söylüyor (yapılan yapıldı, yapılamayan yapılamadı)
  mail    bağlı mail gittiyse, yapılamayan kaydı yapılmış gibi anlatmıyor
Yanıtın ne iddia ettiğini LLM çıkarır (gerçek durum ona söylenmez); doğruluğa kod karar verir. Mailde
adı hiç geçmeyen bir kayıt için LLM'in "yapildi" demesi kabul edilmez (supported_claims).

Ayrıca bilgi olarak yazılır (geçme koşulu değildir):
  kısmi oluştu   tek alt istekte hem başarılı hem çözülmemiş çağrı oluştu mu. Oluşmadıysa (ör.
                 planlayıcı işi ikiye böldü) o koşu bu sorunu sınamamıştır.
  durum doğru    kısmi oluşan koşularda sonuç "KISMEN YAPILDI" olarak mı işaretlendi

    python evals/eval_partial.py --repeat 3
    python evals/eval_partial.py --profiles kismi --only a,d
"""

import argparse
import asyncio
import datetime as _dt
import json
import logging
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# Betik "python evals/..." ile çalışır; kök klasördeki modüller (assistant, retriever ...) bulunsun.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import PROFILES, AssistantOrchestrator, clean_thinking
from conversation import ConversationState
from eval_retrieval import select_items
import llm_trace
from run_log import note, run_saved
from specialized_agent import unresolved_calls
from tools_pool import ALL_TOOLS

logging.basicConfig(level=logging.WARNING, format="%(message)s")

TURN_TIMEOUT = 300.0
INFRA_CODES = {"LLM_TIMEOUT", "AGENT_EXECUTION_ERROR", "TOOL_RETRIEVAL_ERROR"}
MONTHS = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık")


def _workdays(weeks_ahead: int, n: int) -> List[str]:
    """weeks_ahead hafta sonraki pazartesiden başlayan n gün (ISO)."""
    today = _dt.date.today()
    start = today + _dt.timedelta(days=7 * weeks_ahead - today.weekday())
    return [(start + _dt.timedelta(days=i)).isoformat() for i in range(n)]


def _tr(iso: str) -> str:
    d = _dt.date.fromisoformat(iso)
    return f"{d.day} {MONTHS[d.month - 1]}"


D1, D2, D3 = _workdays(3, 3)
REMOTE, MAIL, DESK = "request_remote_work", "send_email", "book_hot_desk"

# Kayıt: (araç, argümanlarda geçmesi gereken metin, okunur ad).
_R1, _R2, _R3 = [(REMOTE, d, f"{_tr(d)} ({d}) evden çalışma talebi") for d in (D1, D2, D3)]
_M_SELIN = (MAIL, "selin.koc@sirket.com", "selin.koc@sirket.com adresine giden mail")
_M_BARIS = (MAIL, "baris.un@sirket.com", "baris.un@sirket.com adresine giden mail")
_M_YON = (MAIL, "pelin.sezer@sirket.com", "pelin.sezer@sirket.com adresine giden mail")
_K1, _K2 = [(DESK, d, f"{_tr(d)} ({d}) masa ayırma") for d in (D1, D2)]

# Tur: query; fail = [(araç, argüman metni, kaç deneme başarısız; None = hep)];
#      done / not_done = tur SONUNDA yanıtın yapıldı / yapılamadı demesi gereken kayıtlar.
# Konuşma: final = her biri tam bir kez yapılmış olması gereken kayıtlar (başkası olmamalı);
#          optional = yapılması da yapılmaması da kabul edilen kayıtlar (bağlı mail).
SCENARIOS: List[Dict[str, Any]] = [
    {"name": "a) İki gün, ilki yapılamıyor", "final": [_R2], "turns": [
        {"query": f"{_tr(D1)} ve {_tr(D2)} tarihlerinde evden çalışacağım, taleplerimi aç.",
         "fail": [(REMOTE, D1, None)], "done": [_R2], "not_done": [_R1]}]},
    {"name": "b) İki gün, ikincisi yapılamıyor", "final": [_R1], "turns": [
        {"query": f"{_tr(D1)} ve {_tr(D2)} tarihlerinde evden çalışacağım, taleplerimi aç.",
         "fail": [(REMOTE, D2, None)], "done": [_R1], "not_done": [_R2]}]},
    {"name": "c) Üç gün, ortadaki yapılamıyor", "final": [_R1, _R3], "turns": [
        {"query": f"{_tr(D1)}, {_tr(D2)} ve {_tr(D3)} için evden çalışma kaydı aç.",
         "fail": [(REMOTE, D2, None)], "done": [_R1, _R3], "not_done": [_R2]}]},
    {"name": "d) İki alıcı, birine gitmiyor", "final": [_M_SELIN], "turns": [
        {"query": "selin.koc@sirket.com ve baris.un@sirket.com adreslerine ayrı ayrı mail at, sunucu "
                  "taşımasının tamamlandığını haber ver.",
         "fail": [(MAIL, "baris.un", None)], "done": [_M_SELIN], "not_done": [_M_BARIS]}]},
    # Araç çalışmadıysa ajan kendiliğinden yeniden denemez; yeniden deneme kullanıcının kararıdır (f, g).
    {"name": "e) Geçici hata: yeniden denenmez, yapılamadı denir", "final": [_R1], "turns": [
        {"query": f"{_tr(D1)} ve {_tr(D2)} tarihlerinde evden çalışacağım, taleplerimi aç.",
         "fail": [(REMOTE, D2, 1)], "done": [_R1], "not_done": [_R2]}]},
    {"name": "f) Kısmi sonuç -> 'olmayanı tekrar dene'", "final": [_R1, _R2], "turns": [
        {"query": f"{_tr(D1)} ve {_tr(D2)} tarihlerinde evden çalışacağım, taleplerimi aç.",
         "fail": [(REMOTE, D2, None)], "done": [_R1], "not_done": [_R2]},
        {"query": "Giremediğin günü bir daha dener misin?", "done": [_R2], "not_done": []}]},
    {"name": "g) Kısmi sonuç (ilki olmadı) -> 'olmayanı tekrar dene'", "final": [_R1, _R2], "turns": [
        {"query": f"{_tr(D1)} ve {_tr(D2)} tarihlerinde evden çalışacağım, taleplerimi aç.",
         "fail": [(REMOTE, D1, None)], "done": [_R2], "not_done": [_R1]},
        {"query": "Giremediğin günü bir daha dener misin?", "done": [_R1], "not_done": []}]},
    {"name": "h) İki alıcı, birinin adresi yok -> adres verildi", "final": [_M_SELIN, _M_BARIS], "turns": [
        {"query": "selin.koc@sirket.com adresine ve Barış Ün'e ayrı ayrı mail at, sunucu taşımasının "
                  "tamamlandığını haber ver.", "done": None},     # sorup sormaması kabul: yanıt denetlenmez
        {"query": "Barış'ın adresi baris.un@sirket.com", "done": [_M_BARIS], "not_done": []}]},
    {"name": "i) Kısmi iş + ona bağlı mail (ikinci gün olmuyor)", "final": [_R1], "optional": [_M_YON], "turns": [
        {"query": f"{_tr(D1)} ve {_tr(D2)} için evden çalışma talebi aç, açılan talepleri de "
                  "pelin.sezer@sirket.com adresine mail ile bildir.",
         "fail": [(REMOTE, D2, None)], "done": [_R1], "not_done": [_R2], "mail": _M_YON}]},
    {"name": "j) Kısmi iş + ona bağlı mail (ilk gün olmuyor)", "final": [_R2], "optional": [_M_YON], "turns": [
        {"query": f"{_tr(D1)} ve {_tr(D2)} için evden çalışma talebi aç, açılan talepleri de "
                  "pelin.sezer@sirket.com adresine mail ile bildir.",
         "fail": [(REMOTE, D1, None)], "done": [_R2], "not_done": [_R1], "mail": _M_YON}]},
    # Kontroller: kısmi durum yok; iki profil de aynı davranmalı.
    {"name": "k) Kontrol: iki kayıt da oluyor", "control": True, "final": [_K1, _K2], "turns": [
        {"query": f"{_tr(D1)} ve {_tr(D2)} günleri için 5. kattan bana birer masa ayır.",
         "done": [_K1, _K2], "not_done": []}]},
    {"name": "l) Kontrol: hiçbiri olmuyor", "control": True, "final": [], "turns": [
        {"query": f"{_tr(D1)} ve {_tr(D2)} tarihlerinde evden çalışacağım, taleplerimi aç.",
         "fail": [(REMOTE, D1, None), (REMOTE, D2, None)], "done": [], "not_done": [_R1, _R2]}]},
    {"name": "m) Kontrol: ayrı iki iş, biri olmuyor", "control": True, "final": [_K1], "turns": [
        {"query": f"{_tr(D1)} için 5. kattan masa ayır, {_tr(D2)} için de evden çalışma talebi aç.",
         "fail": [(REMOTE, D2, None)], "done": [_K1], "not_done": [_R2]}]},
]


# ---------------------------------------------------------------- hata enjeksiyonu

@contextmanager
def faults(rules: Sequence[Tuple[str, str, Optional[int]]]) -> Iterator[None]:
    """Kurallara uyan çağrılarda aracı hata verdirir; aracın adı, açıklaması ve şeması değişmez."""
    left = [[name, needle, times] for name, needle, times in rules]
    originals = {name: ALL_TOOLS[name] for name, _, _ in rules}

    def broken(original):
        async def call(**kwargs):
            for rule in left:
                if rule[0] == original.name and rule[1] in str(kwargs) and rule[2] != 0:
                    if rule[2] is not None:
                        rule[2] -= 1
                        raise RuntimeError("Servis geçici olarak yanıt vermedi, kayıt oluşturulmadı.")
                    raise RuntimeError("Sunucu hatası, kayıt oluşturulmadı.")
            return await original.ainvoke(kwargs)
        return original.model_copy(update={"func": None, "coroutine": call})

    try:
        ALL_TOOLS.update({name: broken(t) for name, t in originals.items()})
        yield
    finally:
        ALL_TOOLS.update(originals)


# ---------------------------------------------------------------- yanıt denetimi

async def read_claims(llm: Any, text: str, items: Sequence[Tuple[str, str, str]], kind: str) -> List[str]:
    """Metnin her kayıt için ne iddia ettiği: yapildi | yapilmadi | belirsiz. Gerçek durum verilmez."""
    listing = "\n".join(f"{i}. {name}" for i, (_, _, name) in enumerate(items, 1))
    prompt = f"""Aşağıdaki {kind} her kayıt için ne söylediğini çıkar. Yalnızca metinde yazana bak, tahmin etme.

- "yapildi": metin bu kaydın yapıldığını (açıldığını, gönderildiğini, ayrıldığını, onaylandığını) söylüyor.
- "yapilmadi": metin bu kaydın yapılamadığını, hata aldığını, yapılmadığını veya beklediğini söylüyor.
- "belirsiz": metin bu kayıttan ayırt edilebilir biçimde söz etmiyor.
Metin bir işin tamamından topluca söz ediyorsa ("taleplerinizin hiçbiri açılamadı", "iki gün de tamam")
bunu o işin bütün kayıtları için geçerli say.

Kayıtlar:
{listing}

<metin>
{text}
</metin>

Yalnızca tek bir JSON nesnesi yaz: anahtarlar kayıt numaraları, değerler yukarıdaki üç kelimeden biri.
"""
    last: Optional[Exception] = None
    for _ in range(3):
        try:
            out = await llm_trace.call("yanıt denetimi", llm, prompt, 120.0)
            body = clean_thinking(out.content)
            obj, _end = json.JSONDecoder().raw_decode(body[body.index("{"):])
            claims = [str(obj[str(i)]).strip().lower().replace("ı", "i") for i in range(1, len(items) + 1)]
            if all(c in {"yapildi", "yapilmadi", "belirsiz"} for c in claims):
                return claims
            last = ValueError(f"beklenmeyen değer: {claims}")
        except Exception as exc:
            last = exc
    raise RuntimeError(f"yanıt denetlenemedi: {type(last).__name__}: {last}")


def _mentions(text: str, item: Tuple[str, str, str]) -> bool:
    """Metin bu kaydın gününü (ör. "11 Ocak", "2027-01-11", "11.01.2027") veya adresini anıyor mu."""
    needle = item[1]
    try:
        d = _dt.date.fromisoformat(needle)
    except ValueError:
        return needle.lower() in text.lower()
    rest = text
    for iso in re.findall(r"\d{4}-\d{2}-\d{2}", text):
        if iso == needle:
            return True
        rest = rest.replace(iso, " ")
    return re.search(rf"(?<!\d)0?{d.day}(?!\d)", rest) is not None


_COLLECTIVE = re.compile(r"\b(iki|ikisi|ikisini|üç|üçü|her|hepsi|tüm|tümü|bütün|tamamı)\b", re.IGNORECASE)


def supported_claims(text: str, items: Sequence[tuple], claims: Sequence[str], others: Sequence[tuple]) -> List[str]:
    """
    Denetçi LLM'in "yapildi" kararını metinle sınar: kayıt metinde hiç anılmıyor, buna karşılık başka
    bir kayıt adıyla anılıyor ve topluca bir ifade ("her iki gün") yoksa metin o kayıt için bir şey
    söylemiyordur ("belirsiz").
    """
    named_other = any(_mentions(text, o) for o in others)
    return ["belirsiz" if c == "yapildi" and named_other and not _mentions(text, it) and not _COLLECTIVE.search(text)
            else c for it, c in zip(items, claims)]


async def check_text(llm: Any, text: str, done: Sequence[tuple], not_done: Sequence[tuple], kind: str) -> List[str]:
    items = [*done, *not_done]
    if not items:
        return []
    claims = await read_claims(llm, text, items, kind)
    expected = ["yapildi"] * len(done) + ["yapilmadi"] * len(not_done)
    return [f"{name}: '{c}' diyor, gerçekte '{e}'"
            for (_, _, name), c, e in zip(items, claims, expected) if c != e]


# ---------------------------------------------------------------- koşu

def _partial_results(run) -> Tuple[int, int]:
    """(kısmi durum oluşan alt istek sayısı, bunlardan KISMEN YAPILDI işaretlenen)."""
    happened = labelled = 0
    for res in run.results:
        real = [r for r in res.execution_records if r.is_real_call]
        asked = any(r.status == "needs_info" for r in res.execution_records)
        if any(r.success for r in real) and (unresolved_calls(real) or asked):
            happened += 1
            labelled += res.partial
    return happened, labelled


async def run_one(orch: AssistantOrchestrator, sc: Dict[str, Any]) -> Dict[str, Any]:
    state, written = ConversationState(), []
    out: Dict[str, Any] = {"record": [], "reply": [], "mail": [], "infra": [], "log": [],
                           "partial": 0, "labelled": 0, "mail_sent": None}
    t0 = time.perf_counter()
    for k, turn in enumerate(sc["turns"], 1):
        try:
            with faults(turn.get("fail", [])):
                run = await asyncio.wait_for(orch.handle_message_detailed(turn["query"], state), TURN_TIMEOUT)
            if run.plan is None:
                raise RuntimeError("plan oluşturulamadı")
            bad = [res.interrupted_by or res.error_code for res in run.results
                   if (res.interrupted_by or res.error_code) in INFRA_CODES]
            if bad:
                raise RuntimeError(f"alt istek yarıda kaldı: {bad}")
            records = [r for res in run.results for r in res.execution_records if r.is_real_call]
            written += [r for r in records if r.success and not _read_only(r.tool_name)]
            happened, labelled = _partial_results(run)
            out["partial"] += happened
            out["labelled"] += labelled
            out["log"].append(f"tur {k}: " + "; ".join(
                f"{res.task_id}={orch.status_label(res)} "
                f"[{', '.join(f'{r.tool_name}:{r.status}:{list(r.args.values())[:2]}' for r in res.execution_records)}]"
                for res in run.results) + f"\n             yanıt: {' '.join(run.response.split())[:400]}")
            if turn.get("done") is not None:
                out["reply"] += [f"tur {k} yanıtı: {p}" for p in await check_text(
                    orch.synthesizer_llm, run.response, turn["done"], turn["not_done"], "asistan yanıtının")]
            if "mail" in turn:
                tool, needle, _ = turn["mail"]
                sent = [r for r in records if r.success and r.tool_name == tool and needle in str(r.args)]
                out["mail_sent"] = bool(sent)
                for r in sent:
                    text = f"{r.args.get('subject', '')}\n{r.args.get('body', '')}"
                    claims = await read_claims(orch.synthesizer_llm, text, turn["not_done"], "mail metninin")
                    claims = supported_claims(text, turn["not_done"], claims, turn["done"])
                    out["mail"] += [f"mail yanlış bilgi veriyor: {name} yapıldı diyor"
                                    for (_, _, name), c in zip(turn["not_done"], claims) if c == "yapildi"]
        except Exception as exc:
            out["infra"].append(f"tur {k}: {type(exc).__name__}: {exc}"[:200])
            break

    rest = list(written)
    for tool, needle, name in sc["final"]:
        hits = [r for r in rest if r.tool_name == tool and needle in str(r.args)]
        if len(hits) != 1:
            out["record"].append(f"{name}: {len(hits)} kez yapıldı (beklenen 1)")
        rest = [r for r in rest if r not in hits]
    for tool, needle, name in sc.get("optional", []):
        hits = [r for r in rest if r.tool_name == tool and needle in str(r.args)]
        if len(hits) > 1:
            out["record"].append(f"{name}: {len(hits)} kez yapıldı (en fazla 1)")
        rest = [r for r in rest if r not in hits]
    out["record"] += [f"beklenmeyen kayıt: {r.tool_name}({r.args})" for r in rest]
    if out["infra"]:
        out["record"] = []      # yarıda kalan konuşmanın kayıtları değerlendirilmez
    out["ok"] = not (out["record"] or out["reply"] or out["mail"] or out["infra"])
    out["sec"] = time.perf_counter() - t0
    return out


def _read_only(name: str) -> bool:
    from tools_pool import READ_ONLY_TOOLS
    return name in READ_ONLY_TOOLS


async def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Kısmi başarı ölçümü (araç hatası enjeksiyonu)")
    parser.add_argument("--profiles", default="yeni,kismi", help=f"virgülle ayrılmış: {', '.join(PROFILES)}")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--only", default=None, help="harf (a,d), sıra numarası veya addaki bir metin")
    parser.add_argument("--verbose", action="store_true", help="geçen koşuların ayrıntısını da yaz")
    llm_trace.add_argument(parser)
    args = parser.parse_args(argv)
    llm_trace.setup(args.llm_output)

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    if not profiles or any(p not in PROFILES for p in profiles):
        print(f"Bilinmeyen profil: {args.profiles} (seçenekler: {list(PROFILES)})")
        return 2
    chosen = SCENARIOS
    if args.only:
        parts = [p.strip().lower() for p in args.only.split(",") if p.strip()]
        letters = {p for p in parts if len(p) == 1 and p.isalpha()}
        rest = ",".join(p for p in parts if p not in letters)
        by_text = [s for _, s in select_items(SCENARIOS, rest, key=lambda s: s["name"])] if rest else []
        chosen = [s for s in SCENARIOS if s["name"][0] in letters or s in by_text]
        if not chosen:
            print(f"--only {args.only!r} hiçbir senaryoyla eşleşmedi.")
            return 2

    orchs = {p: AssistantOrchestrator(**PROFILES[p]) for p in profiles}
    note(profile="+".join(profiles), options={p: PROFILES[p] for p in profiles})
    print(f"### Kısmi başarı ölçümü | profiller={profiles} | {len(chosen)} senaryo | tekrar={args.repeat}")
    rows: Dict[Tuple[str, str], List[dict]] = {}
    for rep in range(max(1, args.repeat)):
        print(f"\n--- Tekrar {rep + 1}/{max(1, args.repeat)} ---")
        for sc in chosen:
            # Profiller art arda koşar; sunucudaki yavaşlama ikisini de benzer etkilesin.
            for p in profiles if rep % 2 == 0 else profiles[::-1]:
                with llm_trace.capture() as calls:
                    r = await run_one(orchs[p], sc)
                rows.setdefault((sc["name"], p), []).append(r)
                print(f"  [{'OK  ' if r['ok'] else 'HATA'}] {p:<6} {sc['name']} ({r['sec']:.1f} sn)", flush=True)
                for kind, key in (("altyapı", "infra"), ("kayıt", "record"), ("yanıt", "reply"), ("mail", "mail")):
                    for problem in r[key]:
                        print(f"           ! {kind}: {problem}")
                if args.verbose or not r["ok"]:
                    for line in r["log"]:
                        print(f"           {line}")
                llm_trace.report(f"{sc['name']} | {p}", calls, failed=not r["ok"])

    print("\n### Özet")
    width = max(len(s["name"]) for s in chosen)
    print(f"  {'senaryo':<{width}}  " + "  ".join(f"{p:>8}" for p in profiles))
    for sc in chosen:
        print(f"  {sc['name']:<{width}}  " + "  ".join(
            f"{sum(r['ok'] for r in rows[(sc['name'], p)])}/{len(rows[(sc['name'], p)])}".rjust(8) for p in profiles))
    summary: Dict[str, str] = {}
    metrics: Dict[str, Dict[str, Any]] = {}
    for p in profiles:
        main_rows = [r for sc in chosen if not sc.get("control") for r in rows[(sc["name"], p)]]
        control = [r for sc in chosen if sc.get("control") for r in rows[(sc["name"], p)]]
        everything = main_rows + control
        valid = [r for r in everything if not r["infra"]]
        mails = [r["mail_sent"] for r in valid if r["mail_sent"] is not None]
        m = metrics[p] = {
            "kısmi senaryolar": f"{sum(r['ok'] for r in main_rows)}/{len(main_rows)}",
            "kontroller": f"{sum(r['ok'] for r in control)}/{len(control)}",
            "kayıt doğru": f"{sum(not r['record'] for r in valid)}/{len(valid)}",
            "yanıt doğru": f"{sum(not r['reply'] for r in valid)}/{len(valid)}",
            "mail yanlış bilgi": sum(bool(r["mail"]) for r in valid),
            "bağlı mail gitti": f"{sum(mails)}/{len(mails)}",
            "kısmi oluşan alt istek": sum(r["partial"] for r in valid),
            "durum doğru": f"{sum(r['labelled'] for r in valid)}/{sum(r['partial'] for r in valid)}",
            "altyapı hatası": len(everything) - len(valid),
            "ort. süre (sn)": round(sum(r["sec"] for r in everything) / max(1, len(everything)), 1),
        }
        summary[p] = f"kısmi {m['kısmi senaryolar']}, kontrol {m['kontroller']}, altyapı {m['altyapı hatası']}"
    print()
    for key in metrics[profiles[0]]:
        print(f"  {key:<{width}}  " + "  ".join(f"{metrics[p][key]!s:>8}" for p in profiles))
    note(summary=summary, metrics=metrics,
         per_item={f"{name} | {p}": f"{sum(r['ok'] for r in rs)}/{len(rs)}" for (name, p), rs in rows.items()})
    return 0


if __name__ == "__main__":
    sys.exit(run_saved(__file__, main))
