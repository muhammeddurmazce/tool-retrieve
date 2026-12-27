"""
"Uygun araç yok" sonrası toparlanma ölçümü (AssistantOrchestrator.no_tool_recovery).

Dev'de planlayıcı neredeyse hiç yanlış ajan seçmediği için bu yol normal akışta nadiren
çalışır. Bu yüzden iki ölçüm yapılır:

  enjeksiyon  Senaryolarda (eval_retrieval.SCENARIOS) planlayıcının İLK planındaki bir alt
              istek bilerek yanlış ajana verilir (aşağıdaki WRONG_AGENT eşlemesi). Yeniden
              planlama çağrısına dokunulmaz. Ölçülen: beklenen araçlar yine çalıştı mı
              (toparlandı), beklenmeyen bir yazma aracı çalıştı mı (yanlış yazma).
  temiz       Enjeksiyon yok; senaryoların normal kontrolü (check_scenario). Döngünün
              normal akışı bozmadığını ve kapsam dışı istekleri başka ajana itmediğini gösterir.

Modlar: reassign (kısa çağrı yalnızca başka ajan seçer), replan (asistan yeniden planlar), global (kod global aramayla yönlendirir, eski),
off (hiçbir şey yapılmaz). Skor yönlendirmesi varsayılan olarak kapalı tutulur ki yalnızca
toparlanma yolu ölçülsün (--reroute-margin ile açılabilir). Alan taşıma (domain_fallback)
de varsayılan olarak kapalıdır; açıkken yanlış ajana verilen istek, ajan çalışmadan önce
kodla başka alana taşınabilir (--domain-fallback).

    python evals/eval_replan.py                                   # enjeksiyon, varsayılan profil
    python evals/eval_replan.py --profile eski                    # enjeksiyon, eski ayarlar
    python evals/eval_replan.py --clean                           # temiz akış
    python evals/eval_replan.py --modes replan,off --repeat 3
    python evals/eval_replan.py --each-task                       # her alt istek ayrı ayrı yanlış ajana
"""

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Betik "python evals/..." ile çalışır; kök klasördeki modüller (assistant, retriever ...) bulunsun.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import DEFAULT_PROFILE, NO_TOOL_RECOVERY_MODES, PROFILES, AssistantOrchestrator
from eval_retrieval import SCENARIOS, check_scenario, select_items
import llm_trace
from run_log import note, run_saved
from tools_pool import READ_ONLY_TOOLS

logging.basicConfig(level=logging.WARNING, format="%(message)s")

# Benzer işleri yapan, planlayıcının karıştırabileceği komşu ajan.
WRONG_AGENT = {
    "hr_agent": "finance_agent",
    "finance_agent": "hr_agent",
    "mail_agent": "office_agent",
    "office_agent": "it_agent",
    "it_agent": "office_agent",
}
TURN_TIMEOUT = 300.0


def _injected_orchestrator(mode: str, opts: dict, task_index: int):
    """İlk plandaki task_index'inci alt isteği yanlış ajana veren orkestratör."""
    orch = AssistantOrchestrator(no_tool_recovery=mode, **opts)
    real_plan = orch._plan_tasks
    info: Dict[str, str] = {}

    async def plan_tasks(user_query: str, context: str = "", feedback: str = ""):
        plan = await real_plan(user_query, context, feedback)
        if feedback or info:            # yeniden planlamaya ve sonraki çağrılara dokunma
            return plan
        candidates = [t for t in plan.tasks if t.agent_id in WRONG_AGENT]
        if task_index >= len(candidates):
            info["skipped"] = f"planda {task_index + 1}. alt istek yok"
            return plan
        target = candidates[task_index]
        wrong = WRONG_AGENT[target.agent_id]
        info.update(task=target.task_id, right=target.agent_id, wrong=wrong)
        tasks = [t.model_copy(update={"agent_id": wrong}) if t is target else t for t in plan.tasks]
        return plan.model_copy(update={"tasks": tasks})

    orch._plan_tasks = plan_tasks
    return orch, info


def _judge_injected(sc: dict, run) -> Tuple[bool, List[str], List[str]]:
    executed = [r.tool_name for res in run.results for r in res.execution_records if r.success]
    problems: List[str] = []
    missing = set(sc["must"]) - set(executed)
    if missing:
        problems.append(f"çalışmayan: {sorted(missing)}")
    forbidden = set(sc.get("forbid", set())) & set(executed)
    if forbidden:
        problems.append(f"yasak araç: {sorted(forbidden)}")
    wrong_writes = [t for t in executed if t not in READ_ONLY_TOOLS and t not in sc["must"]]
    if wrong_writes:
        problems.append(f"yanlış yazma: {wrong_writes}")
    return not problems, problems, wrong_writes


async def run_one(sc: dict, mode: str, opts: dict, clean: bool, task_index: int) -> dict:
    if clean:
        orch, info = AssistantOrchestrator(no_tool_recovery=mode, **opts), {}
    else:
        orch, info = _injected_orchestrator(mode, opts, task_index)
    t0 = time.perf_counter()
    try:
        run = await asyncio.wait_for(orch.handle_message_detailed(sc["query"]), timeout=TURN_TIMEOUT)
    except Exception as exc:
        return {"ok": False, "problems": [f"altyapı hatası: {type(exc).__name__}: {exc}"[:160]],
                "wrong_writes": [], "replans": [], "info": info, "sec": time.perf_counter() - t0, "infra": True}
    if clean:
        executed, problems = check_scenario(sc, run)
        writes = [t for t in executed if t not in READ_ONLY_TOOLS and t not in sc["must"]]
        ok = not problems
    else:
        ok, problems, writes = _judge_injected(sc, run)
    return {"ok": ok, "problems": problems, "wrong_writes": writes, "replans": run.replans, "info": info,
            "sec": time.perf_counter() - t0, "infra": run.plan is None,
            "executed": [r.tool_name for res in run.results for r in res.execution_records if r.success]}


async def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="'Uygun araç yok' sonrası toparlanma ölçümü")
    parser.add_argument("--profile", choices=list(PROFILES), default=DEFAULT_PROFILE,
                        help="orkestratör ayarları: eski, yeni, yalin veya kismi (varsayılan); bkz. assistant.PROFILES")
    parser.add_argument("--modes", default=None,
                        help=f"virgülle ayrılmış: {', '.join(NO_TOOL_RECOVERY_MODES)}; verilmezse profildeki mod")
    parser.add_argument("--clean", action="store_true", help="enjeksiyon yapma; normal senaryo kontrolü")
    parser.add_argument("--each-task", action="store_true",
                        help="her alt istek için ayrı koşu (varsayılan: yalnızca ilk alt istek)")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--queries", default=None, help="senaryo seçimi (sıra numarası veya addaki metin)")
    parser.add_argument("--reroute-margin", default="off", help="skor yönlendirmesi eşiği veya 'off'")
    parser.add_argument("--domain-fallback", action="store_true",
                        help="alan taşımayı aç (eski davranış): alanında aday kalmayan istek başka alana taşınır")
    llm_trace.add_argument(parser)
    args = parser.parse_args(argv)
    llm_trace.setup(args.llm_output)

    modes = [m.strip() for m in (args.modes or PROFILES[args.profile]["no_tool_recovery"]).split(",") if m.strip()]
    bad = [m for m in modes if m not in NO_TOOL_RECOVERY_MODES]
    if bad:
        print(f"Bilinmeyen mod: {bad} (seçenekler: {NO_TOOL_RECOVERY_MODES})")
        return 2
    margin = None if args.reroute_margin.lower() in {"off", "none", "kapalı"} else float(args.reroute_margin)
    opts = dict(PROFILES[args.profile], reroute_margin=margin, domain_fallback=args.domain_fallback)
    del opts["no_tool_recovery"]            # modlardan gelir
    note(profile=args.profile, options=dict(opts, modes=modes))
    chosen = select_items(SCENARIOS, args.queries, key=lambda s: s["name"])
    if not args.clean:
        chosen = [(i, sc) for i, sc in chosen if sc["must"]]   # işlemi olmayan senaryoda enjekte edilecek şey yok
    kind = "temiz akış" if args.clean else "yanlış ajan enjeksiyonu"
    print(f"### Toparlanma ölçümü: {kind} | profil={args.profile} | {len(chosen)} senaryo | modlar={modes} | "
          f"skor yönlendirmesi={'kapalı' if margin is None else margin} | "
          f"alan taşıma={'açık' if args.domain_fallback else 'kapalı'} | tekrar={args.repeat}")

    rows: Dict[Tuple[str, str], List[dict]] = {}
    for rep in range(max(1, args.repeat)):
        if args.repeat > 1:
            print(f"\n--- Tekrar {rep + 1}/{args.repeat} ---")
        for i, sc in chosen:
            indexes = range(len(sc["must"])) if (args.each_task and not args.clean) else [0]
            for k in indexes:
                label = sc["name"] + (f" #{k + 1}" if args.each_task and not args.clean else "")
                for mode in modes:
                    with llm_trace.capture() as calls:
                        r = await run_one(sc, mode, opts, args.clean, k)
                    if r["info"].get("skipped"):
                        continue
                    rows.setdefault((label, mode), []).append(r)
                    inj = r["info"]
                    inj_txt = f" | {inj['task']}: {inj['right']} -> {inj['wrong']}" if inj.get("task") else ""
                    mark = "OK  " if r["ok"] else "HATA"
                    print(f"  [{mark}] {mode:<8} [{i:>2}] {label}{inj_txt}")
                    if r["replans"]:
                        print(f"           yeniden planlama: {r['replans']}")
                    for p in r["problems"]:
                        print(f"           ! {p}")
                    llm_trace.report(f"{label} | {mode}", calls, failed=not r["ok"])

    print(f"\n### Özet ({kind})")
    labels = list(dict.fromkeys(label for label, _ in rows))
    width = max((len(x) for x in labels), default=10)
    print(f"  {'senaryo':<{width}}  " + "  ".join(f"{m:>12}" for m in modes))
    for label in labels:
        cells = []
        for m in modes:
            rs = rows.get((label, m), [])
            cells.append(f"{sum(r['ok'] for r in rs)}/{len(rs)}" if rs else "-")
        print(f"  {label:<{width}}  " + "  ".join(f"{c:>12}" for c in cells))
    print()
    summary: Dict[str, str] = {}
    for m in modes:
        rs = [r for (label, mm), lst in rows.items() if mm == m for r in lst]
        if not rs:
            continue
        ok = sum(r["ok"] for r in rs)
        ww = sum(1 for r in rs if r["wrong_writes"])
        rp = sum(1 for r in rs if r["replans"])
        rescued = sum(1 for r in rs if r["replans"] and r["ok"])
        infra = sum(1 for r in rs if r.get("infra"))
        avg = sum(r["sec"] for r in rs) / len(rs)
        print(f"  {m:<8}: doğru {ok}/{len(rs)} | yanlış yazma {ww} | yeniden planlama {rp} "
              f"(sonrası doğru {rescued}) | altyapı hatası {infra} | ort. {avg:.1f} sn")
        summary[m] = f"{ok}/{len(rs)} (yanlış yazma {ww}, ort. {avg:.1f} sn)"
    note(summary=summary, kind=kind,
         per_item={f"{label} | {m}": f"{sum(r['ok'] for r in rs)}/{len(rs)}" for (label, m), rs in rows.items()})
    return 0


if __name__ == "__main__":
    sys.exit(run_saved(__file__, main))
