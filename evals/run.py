"""
eski/evals'teki uçtan uca senaryoları seçilen mimariyle koşar.

    --mimari tek        agent.py: ajansız tek döngü
    --mimari tek-uzun   agent.py + bağlanan alanların uzun kılavuzları (prompts/)
    --mimari ajanli     team.py: asistan + alan ajanları, her ajan kendi kılavuzuyla (varsayılan)
    --mimari eski       eski/: baştan plan yapan çok ajanlı yapı

    python evals/run.py partial  --only d,h --repeat 3
    python evals/run.py multi    --only i
    python evals/run.py scenario 5
    python evals/run.py partial --mimari tek

Senaryolar ve ölçütler aynıdır. Yeni asistanda karşılığı olmayan iç durum denetimleri (bekleyen iş kaydı,
CONDITION_NOT_MET kodu) atlanır; onların sonucu olan davranış (yanlış yazma, eksik yazma) denetlenmeye devam eder.
Her mesajın çağrı sayısı, token'ı, süresi ve bağlanan araç sayısı cost.jsonl'a yazılır (EVAL_RUNS_DIR).
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eski"), str(ROOT / "eski" / "evals")]

import agent                                   # noqa: E402  (ortak modüller kökten yüklensin)
import team                                    # noqa: E402
import llm_trace                               # noqa: E402
import run_log                                 # noqa: E402
# Eski mimari kendi retriever'ını kullanır: reranker ve alanlar arası yedek arama kökteki sürümde yok.
sys.modules.pop("retriever")
sys.path.insert(0, str(ROOT / "eski"))
import assistant as old                        # noqa: E402  (eski/assistant.py)
from specialized_agent import AgentExecutionResult, ToolExecutionRecord  # noqa: E402
from tools_pool import TOOL_DOMAINS            # noqa: E402

AGENT_OF = {domain: name for name, domain in old.AGENT_DOMAINS.items()}
COST = {"calls": 0, "in": 0, "out": 0}


class NewAssistant:
    """agent.Assistant'ı eval'lerin beklediği AssistantOrchestrator arayüzüyle sunar."""
    build = staticmethod(agent.Assistant)
    user_context = "mixed"
    reroute_margin = no_tool_recovery = domain_fallback = None

    def __init__(self, **_):
        self.assistant = self.build()
        self.synthesizer_llm = self.assistant.search_llm       # yanıt denetçisi

    @staticmethod
    def status_label(res):
        return "YAPILDI" if res.success else res.error_code

    async def handle_message_detailed(self, query, state=None):
        conversation = agent.Conversation() if state is None else state.__dict__.setdefault("conversation", agent.Conversation())
        reply = await self.assistant.handle(query, conversation)
        if reply.error:
            raise RuntimeError(reply.error)
        plan = SimpleNamespace(needs_agents=bool(reply.queries), tasks=[])
        run = old.AssistantRun(reply.text, plan, list(self._results(query, reply)))
        run.bound_tools = reply.bound_tools     # sonuçlar yalnızca kullanılan alanların araçlarını taşır
        return run

    @staticmethod
    def _results(query, reply):
        def result(domain, code, records, **kw):
            name = AGENT_OF.get(domain, "?")
            return AgentExecutionResult(
                f"{name}_{code or 'ok'}", name, name, query, code is None, "", error_code=code, execution_records=records,
                bound_tools=[n for n in reply.bound_tools if TOOL_DOMAINS[n] == domain], **kw)

        for domain in dict.fromkeys(TOOL_DOMAINS.get(c.tool_name) for c in reply.calls):
            records = [ToolExecutionRecord(c.tool_name, c.status, c.args, c.output, None if c.status == "ok" else c.output)
                       for c in reply.calls if TOOL_DOMAINS.get(c.tool_name) == domain]
            ok = any(r.success for r in records)
            bad = any(r.status in {"error", "tool_failed"} for r in records)
            code = None if ok and not bad else "PARTIAL_SUCCESS" if ok else "TOOL_EXECUTION_FAILED"
            yield result(domain, code, records, partial=ok and bad)
        for q in reply.questions:
            yield result(TOOL_DOMAINS.get(q.get("tool_name")), "NEEDS_USER_INPUT", [ToolExecutionRecord(
                "ask_user_for_missing_info", "needs_info", q, str(q.get("question")))], missing_info=[q])


class LongPromptAssistant(NewAssistant):
    build = staticmethod(lambda: agent.Assistant(domain_prompts=team.load_domain_prompts()))


class TeamAssistant(NewAssistant):
    build = staticmethod(team.TeamAssistant)


ARCHITECTURES = {"tek": NewAssistant, "tek-uzun": LongPromptAssistant, "ajanli": TeamAssistant,
                 "eski": old.AssistantOrchestrator}


def pick(args):
    """(mimari sınıfı, kalan argümanlar)"""
    args = list(args)
    name = "ajanli"
    if "--mimari" in args:
        i = args.index("--mimari")
        name = args[i + 1]
        del args[i:i + 2]
    return ARCHITECTURES[name], args


def create(cls):
    return cls(**old.PROFILES["kismi"]) if cls is ARCHITECTURES["eski"] else cls()


def measure(cls) -> None:
    """Mesaj başına maliyeti kaydeder; yanıt denetçisinin çağrıları sayılmaz."""
    llm_call, handle = llm_trace.call, cls.handle_message_detailed

    async def call(step, llm, payload, timeout, *args):
        out = await llm_call(step, llm, payload, timeout, *args)
        if step != "yanıt denetimi":
            usage = getattr(out, "usage_metadata", None) or {}
            COST["calls"] += 1
            COST["in"] += usage.get("input_tokens", 0)
            COST["out"] += usage.get("output_tokens", 0)
        return out

    async def timed(self, query, *args, **kw):
        COST.update({"calls": 0, "in": 0, "out": 0})
        t0 = time.perf_counter()
        run = await handle(self, query, *args, **kw)
        row = {**COST, "seconds": round(time.perf_counter() - t0, 1),
               "tools": len(getattr(run, "bound_tools", None) or {n for r in run.results for n in r.bound_tools}), "query": query}
        folder = Path(run_log.ROOT / os.getenv("EVAL_RUNS_DIR", run_log.DEFAULT_DIR))
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "cost.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"arch": cls.__name__, **row}, ensure_ascii=False) + "\n")
        return run

    llm_trace.call, cls.handle_message_detailed = call, timed


def main() -> int:
    cls, args = pick(sys.argv[1:])
    use_old = cls is ARCHITECTURES["eski"]
    if not args or args[0] not in {"partial", "multi", "scenario"}:
        print(__doc__)
        return 2
    old.AssistantOrchestrator = cls
    measure(cls)
    kind, rest = args[0], args[1:]
    if kind == "partial":
        import eval_partial as ev
        return run_log.run_saved(__file__, lambda: ev.main(["--profiles", "kismi", *rest]))
    if kind == "multi":
        import eval_multiturn as ev
        if not use_old:
            for turn in (t for c in ev.CONVERSATIONS for t in c["turns"]):
                turn.pop("pending_after", None)
                turn.pop("no_pending_after", None)
        return run_log.run_saved(__file__, lambda: ev.main(rest))
    import eval_retrieval as ev
    if not use_old:
        for scenario in ev.SCENARIOS:
            scenario.pop("condition_skip", None)

    async def scenarios() -> int:
        return 0 if await ev.run_scenarios(name_filter=rest[0] if rest else None) else 1
    return run_log.run_saved(__file__, scenarios)


if __name__ == "__main__":
    sys.exit(main())
