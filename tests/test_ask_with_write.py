"""
Aynı yanıtta soru ve yazma: bilgisi tam olan kayıt yapılır, eksik olan sorulur, iş açık kalır.
LLM, embedding veya gateway gerektirmez.

    python -m unittest tests.test_ask_with_write
"""
import asyncio
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:  # gerçek config varsa onu kullan; yoksa çağrılmayacak sahte fonksiyonlar
    import config  # noqa: F401
except ImportError:
    _cfg = types.ModuleType("config")

    def _unused(*_a, **_k):
        raise RuntimeError("Bu testte LLM/embedding çağrılmamalı")

    _cfg.get_router_llm = _cfg.get_main_llm = _cfg.get_embeddings = _unused
    sys.modules["config"] = _cfg

from langchain_core.messages import AIMessage  # noqa: E402

from assistant import AgentTaskPlan, AssistantOrchestrator, AssistantPlan, AssistantRun  # noqa: E402
from conversation import ConversationState  # noqa: E402
from retriever import QueryResolution, ToolRetrievalResult  # noqa: E402
from specialized_agent import ask_user_for_missing_info, build_agent_registry  # noqa: E402
from tools_pool import ALL_TOOLS  # noqa: E402

D1, D2 = "2031-03-03", "2031-03-04"
ASK = ("ask_user_for_missing_info", {"missing": ["gün"], "question": "Diğer gün hangisi?"})
BALANCE = ("get_leave_balance", {})


class _LLM:
    def __init__(self, *turns):
        self.turns, self.n = list(turns), 0

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, _messages):
        self.n += 1
        turn = self.turns.pop(0) if self.turns else []
        return AIMessage(content="" if turn else "bitti", tool_calls=[
            {"name": n, "args": a, "id": f"c{self.n}_{i}"} for i, (n, a) in enumerate(turn)])


class _Retriever:
    async def retrieve(self, need, _queries, **_kw):
        return ToolRetrievalResult(tools=[ALL_TOOLS["get_leave_balance"]],
                                   resolutions=[QueryResolution(query=need, candidates=["get_leave_balance"])])


def day(d):
    return "request_remote_work", {"date": d}


def mail(to):
    return "send_email", {"recipient": to, "subject": "s", "body": "b"}


def run(llm, agent="hr_agent", tools=("request_remote_work", "get_leave_balance"), partial=True, **kw):
    return asyncio.run(build_agent_registry(llm)[agent].run(
        task_id="t1", task_instruction="Talep gir.", search_queries=[], tools=[ALL_TOOLS[t] for t in tools],
        primary_tools={tools[0]}, partial_results=partial, **kw))


def written(res):
    return [r.args.get("date") or r.args.get("recipient") for r in res.execution_records
            if r.success and r.tool_name in {"request_remote_work", "send_email"}]


class AskWithWriteTests(unittest.TestCase):
    def test_complete_record_is_done_and_the_other_is_asked(self):
        for reply in ([day(D1), ASK], [ASK, day(D1)]):
            llm = _LLM(reply)
            res = run(llm)
            self.assertEqual((llm.n, written(res)), (1, [D1]))
            self.assertEqual((res.success, res.partial, res.error_code), (False, True, "PARTIAL_SUCCESS"))
            self.assertEqual([m["question"] for m in res.missing_info], ["Diğer gün hangisi?"])
            self.assertEqual((res.failed_calls, res.deferred_tools), ([], []))
            self.assertEqual(AssistantOrchestrator.status_label(res), "KISMEN YAPILDI")

    def test_job_stays_open_and_the_done_part_is_marked(self):
        res = run(_LLM([day(D1), ASK]))
        state = ConversationState()
        task = AgentTaskPlan(task_id="t1", agent_id="hr_agent", task_instruction="Talep gir.", user_quotes=["mesaj"])
        state.record("mesaj", AssistantRun("", AssistantPlan(needs_agents=True, tasks=[task]), [res]))
        self.assertEqual([(p.ref, p.status, p.done_refs) for p in state.pending], [("B1", "NEEDS_USER_INPUT", ["Y1"])])
        orch = AssistantOrchestrator.__new__(AssistantOrchestrator)
        orch.user_context, orch.partial_results = "mixed", True
        plan = orch.apply_pending(AssistantPlan(needs_agents=True, tasks=[
            AgentTaskPlan(task_id="t", pending_ref="B1", user_quotes=["ayın dördü"])]), state, "ayın dördü")
        previous = orch.user_context_for(plan.tasks[0], "ayın dördü", conversation=state).previous_results[0]
        self.assertIn("tekrar yapma", previous)
        self.assertIn(D1, previous)

    def test_bad_address_next_to_a_question_is_asked_too(self):
        # Soru işi bitirir: ajanın adresi düzeltecek turu yoktur, geçersiz adres sorusuz kalmamalı.
        ask = ("ask_user_for_missing_info", {"missing": ["adres"], "question": "Can'ın adresi nedir?"})
        res = run(_LLM([mail("a@ornek.com"), mail("Doruk"), ask]), "mail_agent", ("send_email",),
                  user_message="a@ornek.com, Doruk ve Can'a yaz")
        self.assertEqual((written(res), res.partial, res.failed_calls), (["a@ornek.com"], True, []))
        questions = " ".join(m["question"] for m in res.missing_info)
        self.assertIn("Can", questions)
        self.assertIn("Doruk", questions)

    def test_prompt_asks_for_both_in_one_reply(self):
        prompt = build_agent_registry(_LLM())["hr_agent"]._system_prompt(["request_remote_work"], False)
        self.assertIn("ardından AYNI yanıtta bilgisi tam olanları çağır", " ".join(prompt.split()))
        self.assertIn("AYNI yanıtta, bilgisi tam olanların araçlarını da çağır", ask_user_for_missing_info.description)


class UnchangedDeferralTests(unittest.TestCase):
    """Okuma, ek arama veya koşul sonucu görülmeden yazma yapılmaz; soru bunu değiştirmez."""

    def test_question_alone_waits_for_the_whole_job(self):
        res = run(_LLM([ASK]))
        self.assertEqual((res.partial, res.error_code), (False, "NEEDS_USER_INPUT"))

    def test_real_read_still_defers_the_write(self):
        res = run(_LLM([BALANCE, day(D1)], [day(D1)]))
        self.assertEqual((written(res), res.success), ([D1], True))
        res = run(_LLM([BALANCE, day(D1), ASK]))
        self.assertEqual((written(res), res.partial, res.error_code), ([], False, "NEEDS_USER_INPUT"))

    def test_extra_search_still_defers_the_write(self):
        res = run(_LLM([("search_additional_tools", {"need": "x", "preliminary": False}), day(D1), ASK]),
                  tools=("request_remote_work",), retriever=_Retriever())
        self.assertEqual((written(res), res.error_code), ([], "NEEDS_USER_INPUT"))

    def test_condition_not_met_still_defers_the_write(self):
        unmet = ("condition_not_met", {"reason": "bakiye az"})
        for reply in ([unmet, day(D1)], [unmet, day(D1), ASK]):
            res = run(_LLM(reply), condition="bakiye 20+")
            self.assertEqual((written(res), res.error_code), ([], "CONDITION_NOT_MET"))

    def test_profile_without_partial_results_does_not_lose_the_question(self):
        res = run(_LLM([day(D1), ASK]), partial=False)
        self.assertEqual((written(res), res.error_code), ([], "NEEDS_USER_INPUT"))


if __name__ == "__main__":
    unittest.main()
