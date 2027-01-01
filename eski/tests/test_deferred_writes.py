"""
Okumayla aynı yanıtta istenip ertelenen yazmalar: çağrı başına izlenir, sonradan yapılmayan yazma
işi "yapıldı" saydırmaz. LLM, embedding veya gateway gerektirmez.

    python -m unittest tests.test_deferred_writes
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
from specialized_agent import build_agent_registry  # noqa: E402
from tools_pool import ALL_TOOLS  # noqa: E402

D1, D2, D3 = "2031-03-03", "2031-03-04", "2031-03-05"
BALANCE = ("get_leave_balance", {})
SEARCH = ("search_emails", {"query": "toplantı"})


class _LLM:
    def __init__(self, *turns):
        self.turns, self.n = list(turns), 0

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, messages):
        self.n += 1
        self.messages = list(messages)
        turn = self.turns.pop(0) if self.turns else []
        return AIMessage(content="" if turn else "bitti", tool_calls=[
            {"name": n, "args": a, "id": f"c{self.n}_{i}"} for i, (n, a) in enumerate(turn)])


def day(d):
    return "request_remote_work", {"date": d}


def mail(to, body="taslak"):
    return "send_email", {"recipient": to, "subject": "s", "body": body}


def run(llm, agent="hr_agent", write="request_remote_work", read="get_leave_balance", condition="", said=""):
    return asyncio.run(build_agent_registry(llm)[agent].run(
        task_id="t1", task_instruction="Talep gir.", search_queries=[], tools=[ALL_TOOLS[write], ALL_TOOLS[read]],
        primary_tools={write}, partial_results=True, condition=condition, user_message=said))


def written(res, arg="date"):
    return [r.args[arg] for r in res.execution_records if r.success and arg in r.args]


class PerCallTrackingTests(unittest.TestCase):
    def test_second_deferred_record_is_not_lost(self):
        llm = _LLM([BALANCE, day(D1), day(D2)], [day(D1)], [day(D2)])
        res = run(llm)
        self.assertEqual((llm.n, res.success, written(res)), (3, True, [D1, D2]))

    def test_reminder_names_the_open_call(self):
        llm = _LLM([BALANCE, day(D1), day(D2)], [day(D1)], [], [day(D2)])
        res = run(llm)
        self.assertEqual((res.success, written(res)), (True, [D1, D2]))
        reminder = next(m.content for m in llm.messages if "YAPILMAMIŞ işlemler var" in str(m.content))
        self.assertIn(D2, reminder)
        self.assertNotIn(D1, reminder)

    def test_corrected_repeat_resolves_the_deferred_call(self):
        # Okuma sonucunu gören ajan argümanı değiştirir: iş biter, ek tur ve hatırlatma yok.
        llm = _LLM([BALANCE, day(D1)], [day(D2)], [day(D1)])
        res = run(llm)
        self.assertEqual((llm.n, res.success, written(res)), (2, True, [D2]))

    def test_correction_resolves_only_the_call_it_replaces(self):
        # Yalnızca b'nin maili yeni gövdeyle yinelendi: açık kalan a'dır, b değil.
        llm = _LLM([SEARCH, mail("a@ornek.com"), mail("b@ornek.com")], [mail("b@ornek.com", "asıl metin")],
                   [mail("a@ornek.com", "asıl metin")], [mail("b@ornek.com")])
        res = run(llm, "mail_agent", "send_email", "search_emails")
        self.assertEqual((llm.n, res.success, written(res, "recipient")), (3, True, ["b@ornek.com", "a@ornek.com"]))

    def test_fixing_a_bad_address_does_not_hide_another_deferred_call(self):
        llm = _LLM([SEARCH, mail("Doruk"), mail("can@ornek.com")], [mail("Doruk")], [mail("doruk@ornek.com")],
                   [mail("can@ornek.com")])
        res = run(llm, "mail_agent", "send_email", "search_emails", said="doruk@ornek.com ve can@ornek.com")
        self.assertEqual((llm.n, res.success, written(res, "recipient")),
                         (4, True, ["doruk@ornek.com", "can@ornek.com"]))

    def test_repeating_a_done_write_leaves_nothing_open(self):
        llm = _LLM([BALANCE, day(D1)], [day(D1), day("bozuk")], [BALANCE, day(D1)])
        res = run(llm)
        self.assertEqual(res.deferred_tools, [])


class DeferredOutcomeTests(unittest.TestCase):
    def test_write_never_repeated_is_not_done(self):
        res = run(_LLM([BALANCE, day(D1)], [], []))
        self.assertEqual((res.success, res.partial, res.error_code), (False, False, "DEFERRED_NOT_DONE"))
        self.assertIn(D1, res.failed_lines()[0])
        self.assertIn("BAŞARISIZ", AssistantOrchestrator.status_label(res))

    def test_no_suitable_tool_after_deferral_is_not_done(self):
        res = run(_LLM([BALANCE, day(D1)], [("no_suitable_tool", {"reason": "uymuyor"})]))
        self.assertEqual((res.success, res.error_code), (False, "NO_SUITABLE_TOOL"))

    def test_one_of_two_is_partial_and_the_rest_is_remembered(self):
        res = run(_LLM([BALANCE, day(D1), day(D2)], [day(D1)], [], []))
        self.assertEqual((res.success, res.partial, res.error_code), (False, True, "PARTIAL_SUCCESS"))
        self.assertEqual([r.args["date"] for r in res.failed_calls], [D2])
        state = ConversationState()
        task = AgentTaskPlan(task_id="t1", agent_id="hr_agent", task_instruction="Talep gir.", user_quotes=["mesaj"])
        state.record("mesaj", AssistantRun("", AssistantPlan(needs_agents=True, tasks=[task]), [res]))
        self.assertIn(D2, state.done_actions()[0].failed[0])

    def test_dependent_does_not_run(self):
        res = run(_LLM([BALANCE, day(D1)], [], []))
        orch = AssistantOrchestrator.__new__(AssistantOrchestrator)
        orch.agents = {}
        dep = AgentTaskPlan(task_id="t2", agent_id="mail_agent", task_instruction="Mail at.", depends_on=["t1"])
        self.assertEqual(orch._dependency_block(dep, {"t1": res}).error_code, "DEPENDENCY_FAILED")

    def test_condition_and_question_outcomes_are_unchanged(self):
        res = run(_LLM([BALANCE, day(D1)], [("condition_not_met", {"reason": "bakiye az"})]), condition="bakiye 20+")
        self.assertEqual((res.error_code, res.failed_calls), ("CONDITION_NOT_MET", []))
        res = run(_LLM([BALANCE, day(D1), ("ask_user_for_missing_info", {"missing": ["gün"], "question": "Gün?"})]))
        self.assertEqual((res.partial, res.error_code, res.failed_calls), (False, "NEEDS_USER_INPUT", []))


if __name__ == "__main__":
    unittest.main()
