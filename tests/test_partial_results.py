"""
Kısmi sonuç takibi (partial_results / --profile kismi): bir alt istek birkaç kayıt yapıp yalnızca
bir kısmını başardığında yapılanlar ve yapılamayanlar ayrı ayrı taşınır.
LLM, embedding veya gateway gerektirmez.

    python -m unittest tests.test_partial_results
"""
import asyncio
import os
import sys
import types
import unittest
from unittest import mock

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
from langchain_core.tools import tool  # noqa: E402

from assistant import AgentTaskPlan, AssistantOrchestrator, AssistantPlan, AssistantRun  # noqa: E402
from conversation import ConversationState  # noqa: E402
from specialized_agent import build_agent_registry  # noqa: E402
from tools_pool import ALL_TOOLS  # noqa: E402

D1, D2, D3 = "2031-03-03", "2031-03-04", "2031-03-05"


class _LLM:
    def __init__(self, *turns):
        self.turns, self.n = list(turns), 0

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, _messages):
        self.n += 1
        turn = self.turns.pop(0) if self.turns else []
        if isinstance(turn, Exception):
            raise turn
        return AIMessage(content="" if turn else "bitti", tool_calls=[
            {"name": n, "args": a, "id": f"c{self.n}_{i}"} for i, (n, a) in enumerate(turn)])


def day(d):
    return "request_remote_work", {"date": d}


def mail(to):
    return "send_email", {"recipient": to, "subject": "s", "body": "b"}


class PartialResultTests(unittest.TestCase):
    def run_agent(self, llm, fail=(), fail_times=99, tools=("request_remote_work",), partial=True, agent="hr_agent", primary=None):
        self.written, left = [], {d: fail_times for d in fail}

        @tool
        def request_remote_work(date: str) -> str:
            """x"""
            if left.get(date, 0) > 0:
                left[date] -= 1
                raise RuntimeError("servis yanıt vermedi")
            self.written.append(date)
            return f"{date} onaylandı"

        with mock.patch.dict(ALL_TOOLS, {"request_remote_work": request_remote_work}):
            return asyncio.run(build_agent_registry(llm)[agent].run(
                task_id="t1", task_instruction="Talep gir.", search_queries=[], tools=[ALL_TOOLS[t] for t in tools],
                primary_tools=set(primary or tools), partial_results=partial))

    def record(self, res, agent="hr_agent", state=None):
        state = state or ConversationState()
        task = AgentTaskPlan(task_id="t1", agent_id=agent, task_instruction="Talep gir.", user_quotes=["mesaj"])
        state.record("mesaj", AssistantRun("", AssistantPlan(needs_agents=True, tasks=[task]), [res]))
        return state

    def test_status_does_not_depend_on_order(self):
        for bad, good in ((D1, D2), (D2, D1)):
            res = self.run_agent(_LLM([day(D1), day(D2)]), fail=[bad])
            self.assertEqual((res.partial, res.success, res.error_code), (True, False, "PARTIAL_SUCCESS"))
            self.assertEqual([r.args["date"] for r in res.failed_calls], [bad])
            self.assertIn(good, res.verified_outputs()[0])

    def test_default_behaviour_unchanged(self):
        self.assertTrue(self.run_agent(_LLM([day(D1), day(D2)]), fail=[D1], partial=False).success)
        res = self.run_agent(_LLM([day(D1), day(D2)]), fail=[D2], partial=False)
        self.assertEqual((res.success, res.partial, res.error_code), (False, False, "TOOL_EXECUTION_FAILED"))

    def test_retry_of_same_call_resolves(self):
        res = self.run_agent(_LLM([day(D1), day(D2)], [day(D2)]), fail=[D2], fail_times=1)
        self.assertTrue(res.success)
        self.assertEqual(self.written, [D1, D2])

    def test_corrected_arguments_resolve_only_one_failure(self):
        res = self.run_agent(_LLM([day("yarın")], [day(D1)]), fail=["yarın"])
        self.assertTrue(res.success)
        res = self.run_agent(_LLM([day("a"), day("b")], [day(D1)]), fail=["a", "b"])
        self.assertTrue(res.partial)
        self.assertEqual(len(res.failed_calls), 1)

    def test_done_write_is_not_repeated(self):
        res = self.run_agent(_LLM([day(D1), day(D2)], [day(D1), day(D2)]), fail=[D2], fail_times=1)
        self.assertTrue(res.success)
        self.assertEqual(self.written, [D1, D2])

    def test_all_failed_is_not_partial(self):
        res = self.run_agent(_LLM([day(D1), day(D2)]), fail=[D1, D2])
        self.assertEqual((res.partial, res.error_code, len(res.failed_calls)), (False, "TOOL_EXECUTION_FAILED", 2))

    def test_timeout_after_write_keeps_done_part(self):
        res = self.run_agent(_LLM([day(D1), day(D2)], asyncio.TimeoutError()), fail=[D2])
        self.assertEqual((res.partial, res.interrupted_by), (True, "LLM_TIMEOUT"))

    def test_helper_read_then_question_is_not_partial(self):
        ask = ("ask_user_for_missing_info", {"missing": ["x"], "question": "?"})
        res = self.run_agent(_LLM([("get_leave_balance", {})], [ask]), tools=("request_remote_work", "get_leave_balance"),
                             primary=["request_remote_work"])
        self.assertEqual((res.partial, res.error_code), (False, "NEEDS_USER_INPUT"))

    def test_conversation_keeps_done_and_failed(self):
        state = self.record(self.run_agent(_LLM([day(D1), day(D2)]), fail=[D2]))
        self.assertEqual(len(state.done_actions()), 1)
        ctx = state.planner_context()
        self.assertIn(D1, ctx)
        self.assertIn("YAPILAMADI", ctx)
        self.assertEqual(state.pending, [])

    def test_partial_with_missing_address_stays_pending(self):
        res = self.run_agent(_LLM([mail("a@ornek.com"), mail("Can Er")]), tools=("send_email",), agent="mail_agent")
        self.assertTrue(res.partial)
        state = self.record(res, "mail_agent")
        self.assertEqual((state.pending[0].ref, state.pending[0].done_refs), ("B1", ["Y1"]))
        orch = AssistantOrchestrator.__new__(AssistantOrchestrator)
        orch.user_context, orch.partial_results = "mixed", True
        plan = orch.apply_pending(AssistantPlan(needs_agents=True, tasks=[
            AgentTaskPlan(task_id="t", pending_ref="B1", user_quotes=["can@ornek.com"])]), state, "can@ornek.com")
        ctx = orch.user_context_for(plan.tasks[0], "can@ornek.com", conversation=state)
        self.assertIn("tekrar yapma", ctx.previous_results[0])
        self.assertIn("a@ornek.com", ctx.previous_results[0])

    def test_dependents(self):
        dep = AgentTaskPlan(task_id="t2", agent_id="mail_agent", task_instruction="Mail at.", depends_on=["t1"])
        orch = AssistantOrchestrator.__new__(AssistantOrchestrator)
        orch.agents = {}
        half = self.run_agent(_LLM([day(D1), day(D2)]), fail=[D2])
        self.assertIsNone(orch._dependency_block(dep, {"t1": half}))
        waiting = self.run_agent(_LLM([mail("a@ornek.com"), mail("Can Er")]), tools=("send_email",), agent="mail_agent")
        self.assertEqual(orch._dependency_block(dep, {"t1": waiting}).error_code, "WAITING_FOR_DEPENDENCY_INPUT")

    def test_report_lists_failed_part(self):
        half = self.run_agent(_LLM([day(D1), day(D2)]), fail=[D2])
        text = AssistantOrchestrator._fallback_response([half])
        self.assertIn(D1, text)
        self.assertIn(D2, text)
        self.assertEqual(AssistantOrchestrator.status_label(half), "KISMEN YAPILDI")


if __name__ == "__main__":
    unittest.main()
