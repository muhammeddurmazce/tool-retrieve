"""
Planlayıcının böldüğü aynı işlemin birleştirilmesi (AssistantOrchestrator._merge_split_tasks).
LLM, embedding veya gateway gerektirmez.

    python -m unittest tests.test_plan_merge
"""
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

from assistant import AgentTaskPlan, AssistantOrchestrator, AssistantPlan  # noqa: E402


def task(tid, instruction="Masa ayır.", agent="office_agent", **kw):
    return AgentTaskPlan(task_id=tid, agent_id=agent, task_instruction=instruction, **kw)


def merge(*tasks):
    return AssistantOrchestrator._merge_split_tasks(AssistantPlan(needs_agents=True, tasks=list(tasks))).tasks


class PlanMergeTests(unittest.TestCase):
    def test_split_operation_becomes_one_task(self):
        # Alıntılar ayrı olsa da ajanlar mesajın tamamını görüp kayıtların hepsini yapıyordu.
        out = merge(task("task_1", user_quotes=["3 Mart", "masa ayır"], search_queries=["masa rezervasyonu"]),
                    task("task_2", "masa  ayır", user_quotes=["4 Mart", "masa ayır"], search_queries=["ortak masa"]))
        self.assertEqual([t.task_id for t in out], ["task_1"])
        self.assertEqual(out[0].user_quotes, ["3 Mart", "masa ayır", "4 Mart"])
        self.assertEqual(out[0].search_queries, ["masa rezervasyonu", "ortak masa"])

    def test_repeated_task_id_is_merged_too(self):
        self.assertEqual(len(merge(task("task_1"), task("task_1"))), 1)

    def test_dependents_follow_the_merged_task(self):
        out = merge(task("task_1"), task("task_2"),
                    task("task_3", "Mail at.", "mail_agent", depends_on=["task_1", "task_2"]))
        self.assertEqual([(t.task_id, t.depends_on) for t in out], [("task_1", []), ("task_3", ["task_1"])])

    def test_different_operations_stay_separate(self):
        for other in (task("task_2", "Dolap ayır."), task("task_2", agent="it_agent"),
                      task("task_2", condition="yer varsa"), task("task_2", depends_on=["task_1"])):
            self.assertEqual(len(merge(task("task_1"), other)), 2)

    def test_continued_work_is_not_merged(self):
        self.assertEqual(len(merge(task("task_1", pending_ref="B1"), task("task_2", pending_ref="B2"), task("task_3"))), 3)
        resumed = task("task_2")
        resumed._resumes = "Y1"
        self.assertEqual(len(merge(task("task_1"), resumed)), 2)


if __name__ == "__main__":
    unittest.main()
