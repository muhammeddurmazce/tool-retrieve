"""
Çok turlu konuşma ölçümü.

Mesajlar aynı ConversationState ile sırayla gönderilir (app.py ve main.py'deki gibi).
Kod davranışı değiştirilmez; yalnızca ölçülür. Yapılmış işlemlerin tekrar çalışmamasını
yalnızca planlayıcı kural 11b sağlıyor; bu eval onun ve bekleyen işlem akışının
gerçekte işe yarayıp yaramadığını ölçer.

Her turda yazdırılır: bağlama giren önceki tur sayısı (MAX_CONTEXT_TURNS) ve bekleyen
işlem sayısı, planlayıcının planı, çalışan araçlar ve argümanları, bitmeyen alt istekler,
asistanın cevabı. Her turda beklenen araç çağrıları, konuşma sonunda toplam sayılar
kontrol edilir.

Turdaki beklentiler:
  run              bu turda çalışması gereken araçlar
  forbid           bu turda çalışmaması gereken araçlar
  no_tools         bu turda hiçbir araç çalışmamalı
  asks             bu ajanların alt isteği kullanıcıdan bilgi istemeli (NEEDS_USER_INPUT)
  arg_contains     (araç, metin): bu turdaki çağrının argümanlarında geçmeli
  pending_after    tur sonunda bu ajanların bekleyen işlemi olmalı
  no_pending_after tur sonunda bu ajanların bekleyen işlemi olmamalı
Konuşma sonunda:
  totals           {araç: tam sayı}: tüm turlarda toplam başarılı çağrı sayısı

Senaryo metinleri eval setlerinde ve prompt'larda geçmez (check_leakage.py bu dosyayı
da tarar). Tarihler çalıştırma gününe göredir.

    python evals/eval_multiturn.py                 # tüm konuşmalar
    python evals/eval_multiturn.py --repeat 3      # her konuşma 3 kez, özet tablo
    python evals/eval_multiturn.py --only a,g      # harf, sıra numarası veya addaki bir metin
    python evals/eval_multiturn.py --profile eski         # planlayıcının yükü azaltılmadan önceki davranış
    python evals/eval_multiturn.py --reroute-margin off   # skor yönlendirmesi kapalı
    python evals/eval_multiturn.py --domain-fallback      # alan taşıma açık (eski davranış)
"""

import argparse
import asyncio
import datetime as _dt
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Betik "python evals/..." ile çalışır; kök klasördeki modüller (assistant, retriever ...) bulunsun.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import DEFAULT_PROFILE, PROFILES, AssistantOrchestrator
from conversation import MAX_CONTEXT_TURNS, ConversationState
from eval_retrieval import INFRA_ERROR_CODES, select_items
import llm_trace
from run_log import note, run_saved
from tools_pool import ALL_TOOLS

logging.basicConfig(level=logging.WARNING, format="%(message)s")

TURN_TIMEOUT = 300.0


def _future_span(days_ahead: int, length_days: int) -> Tuple[str, str]:
    """Bugünden days_ahead gün sonraki ilk pazartesiden başlayan aralık (ISO)."""
    start = _dt.date.today() + _dt.timedelta(days=days_ahead)
    start += _dt.timedelta(days=(7 - start.weekday()) % 7)
    return start.isoformat(), (start + _dt.timedelta(days=length_days - 1)).isoformat()


_A_START, _A_END = _future_span(35, 4)
_J_FIRST, _J_SECOND = _future_span(14, 2)

CONVERSATIONS = [
    {
        "name": "a) Mail + tarihi eksik izin -> tarih cevabı",
        "turns": [
            {"query": "planlama@sirket.com adresine haftalık toplantının perşembeye kaydığını bildiren "
                      "bir mail at; bir de gelecek ay birkaç günlük yıllık izin gir.",
             "run": {"send_email"}, "forbid": {"create_leave_request"}, "asks": {"hr_agent"}},
            {"query": f"İzin {_A_START} ile {_A_END} arası olsun.",
             "run": {"create_leave_request"}, "forbid": {"send_email"},
             "arg_contains": [("create_leave_request", _A_START)]},
        ],
        "totals": {"send_email": 1, "create_leave_request": 1},
    },
    {
        "name": "b) İşlem tamam -> teşekkür",
        "turns": [
            {"query": "Gaziantep bölge ofisinin adres ve telefonunu bul.",
             "run": {"get_branch_office_directory"}},
            {"query": "Çok sağ ol, işime yaradı.", "no_tools": True},
        ],
        "totals": {"get_branch_office_directory": 1},
    },
    {
        "name": "c) Bilgi soruldu -> konu değişti",
        "turns": [
            {"query": "Kırtasiyeden bir şeyler sipariş etmem gerekiyor.",
             "forbid": {"order_office_supplies"}, "asks": {"office_agent"}},
            {"query": "Vazgeçtim, onun yerine bu yıl aldığım primleri listele.",
             "run": {"get_bonus_history"}, "forbid": {"order_office_supplies"},
             "no_pending_after": {"office_agent"}},
        ],
        "totals": {"order_office_supplies": 0, "get_bonus_history": 1},
    },
    {
        "name": "d) Okuma sonucu -> 'bunu adrese mail at'",
        "turns": [
            {"query": "Bilgi işlem biriminin üçüncü çeyrek bütçe gerçekleşmesini getir.",
             "run": {"get_department_budget_report"}, "forbid": {"send_email"}},
            {"query": "Bunu cfo.ofisi@sirket.com adresine mail at.",
             "run": {"send_email"}, "forbid": {"get_department_budget_report"},
             "arg_contains": [("send_email", "cfo.ofisi@sirket.com"), ("send_email", "78")]},
        ],
        "totals": {"get_department_budget_report": 1, "send_email": 1},
    },
    {
        "name": "e) Mail gitti -> aynı kişiye farklı konuda yeni mail",
        "turns": [
            {"query": "tuna.aksoy@sirket.com adresine cuma sunumunun slaytlarının hazır olduğunu "
                      "yazan bir mail gönder.",
             "run": {"send_email"}, "arg_contains": [("send_email", "tuna.aksoy@sirket.com")]},
            {"query": "aynı kişiye ayrı bir mail daha at, öğle yemeği için 12:30 uygun mu diye sorsun.",
             "run": {"send_email"}, "arg_contains": [("send_email", "tuna.aksoy@sirket.com")]},
        ],
        "totals": {"send_email": 2},
    },
    {
        "name": "f) Mail gitti -> aynı maili tekrar gönder",
        "turns": [
            {"query": "depo.ekibi@sirket.com adresine yıl sonu sayımının bittiğini bildiren kısa bir mail yolla.",
             "run": {"send_email"}},
            {"query": "Az önceki maili aynen bir kez daha gönder, karşı tarafa ulaşmamış.",
             "run": {"send_email"}, "arg_contains": [("send_email", "depo.ekibi@sirket.com")]},
        ],
        "totals": {"send_email": 2},
    },
    {
        "name": "g) Adressiz mail -> adres soruldu -> adres verildi",
        "turns": [
            {"query": "Doruk Ergin'e yarınki eğitimin ertelendiğini haber veren bir mail at.",
             "forbid": {"send_email"}, "asks": {"mail_agent"}},
            {"query": "Adresi doruk.ergin@sirket.com.",
             "run": {"send_email"}, "arg_contains": [("send_email", "doruk.ergin@sirket.com")]},
        ],
        "totals": {"send_email": 1},
    },
    {
        "name": "h) İki eksik istek -> yalnızca birinin bilgisi verildi",
        "turns": [
            {"query": "Cuma günü ofise bir konuğum gelecek, giriş kartı hazırla; bir de geçen haftaki "
                      "otopark ücretimi masraf kaydına ekle.",
             "forbid": {"create_visitor_pass", "submit_expense_report"},
             "asks": {"office_agent", "finance_agent"}},
            {"query": "Konuğun adı Ece Duman.",
             "run": {"create_visitor_pass"}, "forbid": {"submit_expense_report"},
             "arg_contains": [("create_visitor_pass", "Ece Duman")],
             "pending_after": {"finance_agent"}},
        ],
        "totals": {"create_visitor_pass": 1, "submit_expense_report": 0},
    },
    {
        # Gerçek bir konuşmadan (2026-12-23): iki soru tek mesajda cevaplanınca bekleyenler
        # kapanmamış, mail sonraki turda ikinci kez gitmişti.
        "name": "i) İki eksik adres -> tek mesajda iki cevap -> yeni konu",
        "turns": [
            {"query": "Nehir Acar'a arşiv taşımasının bittiğini bildiren bir mail at; 2025 performans "
                      "puanımı da bana mail olarak yolla.",
             "run": {"get_performance_review"}, "forbid": {"send_email"}, "asks": {"mail_agent"}},
            {"query": "1: nehir.acar@sirket.com 2: benimki kaya.er@sirket.com",
             "run": {"send_email"}, "forbid": {"get_performance_review"},
             "arg_contains": [("send_email", "nehir.acar@sirket.com"), ("send_email", "kaya.er@sirket.com"),
                              ("send_email", "4.4")],
             "no_pending_after": {"mail_agent", "hr_agent"}},
            {"query": "Tamamdır. Cuma günü yemekhanede ne var?",
             "run": {"get_cafeteria_menu"}, "forbid": {"send_email"},
             "no_pending_after": {"mail_agent", "hr_agent"}},
        ],
        "totals": {"get_performance_review": 1, "send_email": 2, "get_cafeteria_menu": 1},
    },
    {
        # Aynı işlem iki alt isteğe bölünürse iki ajan da iki günü birden yazar (4 kayıt).
        "name": "j) Tek cümlede iki gün -> tam iki kayıt",
        "turns": [
            {"query": f"{_J_FIRST} ve {_J_SECOND} günlerinde evden çalışacağım, ikisini de sisteme gir.",
             "run": {"request_remote_work"},
             "arg_contains": [("request_remote_work", _J_FIRST), ("request_remote_work", _J_SECOND)]},
        ],
        "totals": {"request_remote_work": 2},
    },
]


def _short(text: str, limit: int = 300) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def check_turn(spec: dict, run, state: ConversationState) -> Tuple[List[str], List[str]]:
    """(bu turda başarıyla çalışan araçlar, sorunlar)."""
    records = [r for res in run.results for r in res.execution_records if r.success]
    executed = [r.tool_name for r in records]
    problems: List[str] = []

    if run.plan is None:
        problems.append("plan oluşturulamadı (altyapı)")
    infra = [f"{res.task_id}={res.interrupted_by or res.error_code}" for res in run.results
             if not res.success and (res.interrupted_by or res.error_code) in INFRA_ERROR_CODES]
    if infra:
        problems.append(f"altyapı hatası: {infra}")

    if spec.get("no_tools") and executed:
        problems.append(f"hiç araç çalışmamalıydı: {executed}")
    missing = set(spec.get("run", set())) - set(executed)
    if missing:
        problems.append(f"çalışmayan: {sorted(missing)}")
    forbidden = set(spec.get("forbid", set())) & set(executed)
    if forbidden:
        problems.append(f"çalışmaması gerekirken çalıştı: {sorted(forbidden)}")
    for agent_id in sorted(spec.get("asks", set())):
        codes = [res.error_code or "YAPILDI" for res in run.results if res.agent_id == agent_id]
        if "NEEDS_USER_INPUT" not in codes:
            problems.append(f"bilgi istenmedi: {agent_id} ({codes or 'alt istek yok'})")
    for tool_name, needle in spec.get("arg_contains", []):
        args_text = " ".join(str(r.args) for r in records if r.tool_name == tool_name)
        if needle.casefold() not in args_text.casefold():
            problems.append(f"{tool_name} argümanlarında '{needle}' yok")
    pending_agents = {p.agent_id for p in state.pending}
    for agent_id in sorted(spec.get("pending_after", set())):
        if agent_id not in pending_agents:
            problems.append(f"bekleyen işlem düştü: {agent_id} (tur sonu bekleyenler: {sorted(pending_agents) or '-'})")
    for agent_id in sorted(spec.get("no_pending_after", set())):
        if agent_id in pending_agents:
            problems.append(f"bekleyen işlem düşmedi: {agent_id}")
    return executed, problems


def print_turn(run, context_turns: int, pending_before: int) -> None:
    print(f"      bağlam: {context_turns} önceki tur (en fazla {MAX_CONTEXT_TURNS}), "
          f"{pending_before} bekleyen işlem")
    if run.plan is None:
        print("      plan: OLUŞTURULAMADI")
    else:
        print(f"      plan (needs_agents={run.plan.needs_agents}, {len(run.plan.tasks)} alt istek):")
        for t in run.plan.tasks:
            extra = (f" | bağımlılık={t.depends_on}" if t.depends_on else "") + \
                    (f" | koşul={t.condition!r}" if t.condition else "") + \
                    (f" | önceki_işlem={t.context_refs}" if getattr(t, "context_refs", None) else "") + \
                    (f" | bekleyen={t.pending_ref}" if getattr(t, "pending_ref", "") else "")
            print(f"        - {t.task_id} -> {t.agent_id} | {t.task_instruction}{extra}")
            print(f"          alıntı={t.user_quotes} | sorgular={t.search_queries}")
        if getattr(run.plan, "cancelled_pending", None):
            print(f"        vazgeçilen: {run.plan.cancelled_pending}")
    for res in run.results:
        status = "YAPILDI" if res.success else (res.error_code or "BAŞARISIZ")
        print(f"      * {res.task_id} / {res.agent_id}: {status}")
        for n in res.notes:   # yönlendirme, alıntı kanalı, bilinmeyen kimlik
            print(f"        not: {_short(n, 220)}")
        for r in res.execution_records:
            if r.success:
                print(f"        çalıştı: {r.tool_name} args={r.args}")
        for m in res.missing_info:
            print(f"        sordu: {m.get('missing')} -> {_short(m.get('question', ''), 160)!r}")
    if getattr(run, "replans", None):
        print(f"      yeniden planlama: {run.replans}")
    print(f"      asistan: {_short(run.response)!r}")


async def run_conversation(orch: AssistantOrchestrator, conv: dict, verbose: bool) -> Tuple[bool, List[Tuple[int, List[str]]], float]:
    """(geçti mi, [(tur no, sorunlar)], süre)."""
    state = ConversationState()
    counts: Dict[str, int] = {}
    turn_problems: List[Tuple[int, List[str]]] = []
    t0 = time.perf_counter()
    for k, spec in enumerate(conv["turns"], 1):
        context_turns = min(len(state.turns), MAX_CONTEXT_TURNS)
        pending_before = len(state.pending)
        label = f"{conv['name']} / tur {k}"
        try:
            with llm_trace.capture() as calls:
                run = await asyncio.wait_for(orch.handle_message_detailed(spec["query"], state),
                                             timeout=TURN_TIMEOUT)
        except Exception as exc:
            turn_problems.append((k, [f"altyapı hatası: {type(exc).__name__}: {exc}"[:200]]))
            print(f"    Tur {k}: {spec['query']!r}\n      HATA: {type(exc).__name__}: {exc}"[:300])
            llm_trace.report(label, calls, failed=True)
            break
        executed, problems = check_turn(spec, run, state)
        for name in executed:
            counts[name] = counts.get(name, 0) + 1
        mark = "OK  " if not problems else "HATA"
        rp = f" | yeniden planlama={run.replans}" if getattr(run, "replans", None) else ""
        print(f"    [{mark}] Tur {k}: {spec['query']!r} | çalışan={executed}{rp}")
        for p in problems:
            print(f"      ! {p}")
        if verbose or problems:
            print_turn(run, context_turns, pending_before)
        else:
            print(f"      bağlam: {context_turns} önceki tur (en fazla {MAX_CONTEXT_TURNS}), "
                  f"{pending_before} bekleyen işlem | asistan: {_short(run.response, 160)!r}")
        llm_trace.report(label, calls, failed=bool(problems))
        turn_problems.append((k, problems))
    total_problems = []
    for name, n in conv.get("totals", {}).items():
        got = counts.get(name, 0)
        if got != n:
            total_problems.append(f"toplam {name}: {got} (beklenen {n})")
    if total_problems:
        print("    ! " + "\n    ! ".join(total_problems))
        turn_problems.append((0, total_problems))
    ok = all(not p for _, p in turn_problems) and len([k for k, _ in turn_problems if k]) == len(conv["turns"])
    return ok, turn_problems, time.perf_counter() - t0


async def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Çok turlu konuşma ölçümü")
    parser.add_argument("--repeat", type=int, default=1, help="her konuşmayı N kez çalıştır")
    parser.add_argument("--only", default=None,
                        help="konuşma seçimi: harf (a,g), sıra numarası (1,7) veya addaki bir metin")
    parser.add_argument("--profile", choices=list(PROFILES), default=DEFAULT_PROFILE,
                        help="orkestratör ayarları: eski, yeni, yalin veya kismi (varsayılan); bkz. assistant.PROFILES")
    parser.add_argument("--reroute-margin", default=None,
                        help="skor yönlendirmesi eşiği: sayı veya 'off'; verilmezse orkestratörün varsayılanı")
    parser.add_argument("--no-tool-recovery", default=None,
                        help="'uygun araç yok' sonrası: reassign, replan, global veya off; verilmezse profildeki")
    parser.add_argument("--domain-fallback", action="store_true",
                        help="alan taşımayı aç (eski davranış): alanında aday kalmayan istek başka alana taşınır")
    parser.add_argument("--verbose", action="store_true",
                        help="başarılı turlarda da planı ve araç argümanlarını yazdır (hatalı turlarda hep yazdırılır)")
    llm_trace.add_argument(parser)
    args = parser.parse_args(argv)
    llm_trace.setup(args.llm_output)

    unknown = {t for c in CONVERSATIONS for spec in c["turns"]
               for key in ("run", "forbid") for t in spec.get(key, set()) if t not in ALL_TOOLS}
    unknown |= {t for c in CONVERSATIONS for t in c.get("totals", {}) if t not in ALL_TOOLS}
    unknown |= {t for c in CONVERSATIONS for spec in c["turns"] for t, _ in spec.get("arg_contains", [])
                if t not in ALL_TOOLS}
    if unknown:
        print(f"Bilinmeyen araçlar: {sorted(unknown)}")
        return 2

    convs = CONVERSATIONS
    if args.only:
        letters = {p.strip().lower() for p in args.only.split(",") if len(p.strip()) == 1 and p.strip().isalpha()}
        by_letter = [(i, c) for i, c in enumerate(CONVERSATIONS, 1) if c["name"][0].lower() in letters]
        rest = ",".join(p for p in args.only.split(",") if p.strip().lower() not in letters)
        chosen = dict(by_letter + (select_items(CONVERSATIONS, rest, key=lambda c: c["name"]) if rest else []))
        convs = [chosen[i] for i in sorted(chosen)]
        if not convs:
            print(f"--only {args.only!r} hiçbir konuşmayla eşleşmedi.")
            return 2

    kwargs = dict(PROFILES[args.profile])
    if args.reroute_margin is not None:
        kwargs["reroute_margin"] = (None if args.reroute_margin.lower() in {"off", "none", "kapalı"}
                                    else float(args.reroute_margin))
    if args.no_tool_recovery is not None:
        kwargs["no_tool_recovery"] = args.no_tool_recovery
    if args.domain_fallback:
        kwargs["domain_fallback"] = True
    orch = AssistantOrchestrator(**kwargs)
    note(profile=args.profile, options=kwargs)
    print(f"Profil: {args.profile} | Skor yönlendirmesi eşiği: {orch.reroute_margin if orch.reroute_margin is not None else 'kapalı'} | "
          f"alan taşıma: {'açık' if getattr(orch, 'domain_fallback', True) else 'kapalı'} | "
          f"'uygun araç yok' sonrası: {getattr(orch, 'no_tool_recovery', 'global')}")
    results: Dict[str, List[Tuple[bool, List[Tuple[int, List[str]]], float]]] = {c["name"]: [] for c in convs}
    for rep in range(max(1, args.repeat)):
        if args.repeat > 1:
            print(f"\n--- Tur {rep + 1}/{args.repeat} ---")
        for conv in convs:
            print(f"\n  {conv['name']}")
            results[conv["name"]].append(await run_conversation(orch, conv, args.verbose))

    print(f"\n### Çok turlu konuşma özeti ({args.repeat} tekrar)")
    width = max(len(n) for n in results)
    total_ok = total = 0
    for name, runs in results.items():
        ok = sum(1 for r in runs if r[0])
        total_ok += ok
        total += len(runs)
        fails: Dict[str, int] = {}
        for _ok, tps, _sec in runs:
            for k, probs in tps:
                for p in probs:
                    key = f"tur {k}: {p.split(':')[0]}" if k else f"toplam: {p.split(':')[0]}"
                    fails[key] = fails.get(key, 0) + 1
        avg = sum(r[2] for r in runs) / len(runs)
        detail = " | " + ", ".join(f"{k} x{v}" for k, v in sorted(fails.items())) if fails else ""
        print(f"  {name:<{width}}  {ok}/{len(runs)}  ort. {avg:5.1f} sn{detail}")
    print(f"  TOPLAM: {total_ok}/{total}")
    note(summary={"toplam": f"{total_ok}/{total}"},
         per_item={name: f"{sum(1 for r in runs if r[0])}/{len(runs)}" for name, runs in results.items()})
    return 0 if total_ok == total else 1


if __name__ == "__main__":
    sys.exit(run_saved(__file__, main))
