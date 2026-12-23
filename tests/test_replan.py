"""
Tur içi yeniden planlama (AssistantOrchestrator.no_tool_recovery="replan") birim testi.

LLM, embedding veya gateway gerektirmez: planlayıcı, retriever ve ajanlar sahtedir.
config.py yoksa sahte bir config modülü kullanılır.

    python -m unittest tests.test_replan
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

from assistant import AgentTaskPlan, AssistantOrchestrator, AssistantPlan, PlanningError  # noqa: E402
from specialized_agent import AgentExecutionResult, ToolExecutionRecord  # noqa: E402


def _task(tid, agent, deps=None):
    return AgentTaskPlan(task_id=tid, agent_id=agent, task_instruction=f"{tid} işi.",
                         user_quotes=[f"{tid} sözü"], search_queries=["iş"], depends_on=deps or [])


def _ok(tid, agent, tool="get_x", output="çıktı"):
    return AgentExecutionResult(task_id=tid, agent_id=agent, agent_title=agent, task_instruction=f"{tid} işi.",
                                success=True, output="",
                                execution_records=[ToolExecutionRecord(tool_name=tool, status="ok", output=output)])


def _no_tool(tid, agent):
    return AgentExecutionResult(task_id=tid, agent_id=agent, agent_title=agent, task_instruction=f"{tid} işi.",
                                success=False, output="", error_code="NO_SUITABLE_TOOL",
                                abstentions=["bu alanda araç yok"],
                                execution_records=[ToolExecutionRecord(tool_name="no_suitable_tool", status="abstain")])


def _dep_failed(tid, agent):
    return AgentExecutionResult(task_id=tid, agent_id=agent, agent_title=agent, task_instruction=f"{tid} işi.",
                                success=False, output="", error_code="DEPENDENCY_FAILED")


class _Agent:
    def __init__(self, agent_id, log):
        self.agent_id, self.domain, self.title, self.log = agent_id, agent_id, agent_id, log

    async def run(self, **kw):
        self.log.append((kw["task_id"], self.agent_id, kw["dependency_context"]))
        return _ok(kw["task_id"], self.agent_id, output=f"{self.agent_id} çıktısı")


def _orch(replan_tasks=None, planner_error=False):
    orch = AssistantOrchestrator(retriever=object(), agents={}, router_llm=object(), reroute_margin=None)
    orch.ran = []
    orch.feedbacks = []

    async def fake_route(task):
        return _Agent(task.agent_id, orch.ran), [], [], set()

    async def fake_plan(user_query, context="", feedback=""):
        orch.feedbacks.append(feedback)
        if planner_error:
            raise PlanningError("bağlantı")
        return AssistantPlan(needs_agents=True, tasks=list(replan_tasks or []))

    orch._route_and_retrieve = fake_route
    orch._plan_tasks = fake_plan
    return orch


def _replan(orch, plan, results):
    return asyncio.run(orch._replan_no_tool(plan, results, "mesaj", "", None))


class ReplanTests(unittest.TestCase):
    def setUp(self):
        self.plan = AssistantPlan(needs_agents=True, tasks=[_task("task_1", "hr_agent"), _task("task_2", "office_agent")])
        self.results = [_ok("task_1", "hr_agent"), _no_tool("task_2", "office_agent")]

    def test_failed_task_goes_to_other_agent(self):
        orch = _orch([_task("task_2", "finance_agent")])
        plan, results, replans = _replan(orch, self.plan, self.results)
        self.assertEqual(orch.ran, [("task_2", "finance_agent", "")])
        self.assertTrue(results[1].success)
        self.assertEqual(results[1].agent_id, "finance_agent")
        self.assertEqual(results[0], self.results[0])               # yapılan iş değişmedi
        self.assertEqual(plan.tasks[1].agent_id, "finance_agent")
        self.assertEqual(replans, ["task_2: office_agent -> finance_agent"])
        self.assertIn("task_2 [office_agent ajanında uygun araç yok]", orch.feedbacks[0])
        self.assertIn("task_1 [hr_agent]", orch.feedbacks[0])

    def test_same_agent_is_refused(self):
        orch = _orch([_task("task_2", "office_agent")])
        plan, results, replans = _replan(orch, self.plan, self.results)
        self.assertEqual(orch.ran, [])
        self.assertEqual(results, self.results)
        self.assertIn("öneri yok", replans[0])

    def test_planner_agent_allowed_if_request_was_moved(self):
        # Planlayıcı mail_agent'ı seçmişti; istek ona ulaşmadan hr_agent'a taşındı ve hr_agent
        # "uygun araç yok" dedi. mail_agent işi hiç denemediği için yeniden seçilebilir.
        plan = AssistantPlan(needs_agents=True, tasks=[_task("task_1", "mail_agent")])
        results = [_no_tool("task_1", "hr_agent")]
        orch = _orch([_task("task_1", "mail_agent")])
        _plan, new_results, replans = _replan(orch, plan, results)
        self.assertEqual(orch.ran, [("task_1", "mail_agent", "")])
        self.assertTrue(new_results[0].success)
        self.assertEqual(replans, ["task_1: hr_agent -> mail_agent"])

    def test_agent_that_tried_is_refused_after_move(self):
        plan = AssistantPlan(needs_agents=True, tasks=[_task("task_1", "mail_agent")])
        results = [_no_tool("task_1", "hr_agent")]
        orch = _orch([_task("task_1", "hr_agent")])
        _plan, new_results, replans = _replan(orch, plan, results)
        self.assertEqual(orch.ran, [])
        self.assertEqual(new_results, results)
        self.assertIn("öneri yok", replans[0])

    def test_done_or_new_tasks_are_not_rerun(self):
        orch = _orch([_task("task_1", "finance_agent"), _task("task_9", "it_agent")])
        _plan, results, _ = _replan(orch, self.plan, self.results)
        self.assertEqual(orch.ran, [])                              # çift yazma ve yeni iş yok
        self.assertEqual(results, self.results)

    def test_blocked_dependent_is_replanned_with_done_dependency(self):
        plan = AssistantPlan(needs_agents=True, tasks=[
            _task("task_1", "hr_agent"), _task("task_2", "office_agent", ["task_1"]),
            _task("task_3", "mail_agent", ["task_2"])])
        results = [_ok("task_1", "hr_agent"), _no_tool("task_2", "office_agent"), _dep_failed("task_3", "mail_agent")]
        orch = _orch([_task("task_2", "finance_agent", ["task_1"]), _task("task_3", "mail_agent", ["task_2"])])
        _plan, new, replans = _replan(orch, plan, results)
        self.assertEqual([r[0] for r in orch.ran], ["task_2", "task_3"])
        self.assertIn("çıktı", orch.ran[0][2])                      # bu turda yapılmış task_1'in verisi
        self.assertIn("finance_agent çıktısı", orch.ran[1][2])
        self.assertTrue(all(r.success for r in new))
        self.assertEqual(len(new), 3)
        self.assertIn("task_3: mail_agent -> mail_agent", replans)

    def test_planner_error_keeps_results(self):
        orch = _orch(planner_error=True)
        _plan, results, replans = _replan(orch, self.plan, self.results)
        self.assertEqual(results, self.results)
        self.assertEqual(replans, [])

    def test_no_failure_no_planner_call(self):
        orch = _orch([_task("task_2", "finance_agent")])
        _replan(orch, self.plan, [_ok("task_1", "hr_agent"), _ok("task_2", "office_agent")])
        self.assertEqual(orch.feedbacks, [])

    def test_validate_keeps_external_dependency(self):
        tasks, problems = AssistantOrchestrator._validate_plan(
            AssistantPlan(needs_agents=True, tasks=[_task("task_2", "it_agent", ["task_1", "task_7"])]),
            external={"task_1"})
        self.assertEqual(tasks[0].depends_on, ["task_1"])
        self.assertEqual(problems, {})

    def test_replan_mode_skips_global_second_chance(self):
        orch = AssistantOrchestrator(retriever=object(), agents={}, router_llm=object(), reroute_margin=None)
        called = []

        class _Fail(_Agent):
            async def run(self, **kw):
                return _no_tool(kw["task_id"], self.agent_id)

        async def fake_route(task):
            return _Fail(task.agent_id, []), [], [], set()

        async def fake_global(task, agent):
            called.append(task.task_id)
            return None

        orch._route_and_retrieve, orch._global_reroute = fake_route, fake_global
        asyncio.run(orch._run_single(_task("task_1", "hr_agent"), {}, "m"))
        self.assertEqual(called, [])
        orch.no_tool_recovery = "global"
        asyncio.run(orch._run_single(_task("task_1", "hr_agent"), {}, "m"))
        self.assertEqual(called, ["task_1"])


if __name__ == "__main__":
    unittest.main()
