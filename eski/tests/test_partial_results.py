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
from specialized_agent import TOOL_FAILED_NOTE, build_agent_registry  # noqa: E402
from tools_pool import ALL_TOOLS  # noqa: E402

D1, D2, D3 = "2031-03-03", "2031-03-04", "2031-03-05"


class _LLM:
    def __init__(self, *turns):
        self.turns, self.n = list(turns), 0

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, messages):
        self.n += 1
        self.messages = list(messages)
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
    def run_agent(self, llm, fail=(), fail_times=99, exc=RuntimeError, mail_fail_once=False,
                  tools=("request_remote_work",), partial=True, agent="hr_agent", primary=None, said=""):
        self.written, left = [], {d: fail_times for d in fail}

        @tool
        def request_remote_work(date: str) -> str:
            """x"""
            if left.get(date, 0) > 0:
                left[date] -= 1
                raise exc("servis yanıt vermedi")
            self.written.append(date)
            return f"{date} onaylandı"

        pending = [mail_fail_once]

        @tool
        def send_email(recipient: str, subject: str, body: str) -> str:
            """x"""
            if pending[0]:
                pending[0] = False
                raise RuntimeError("servis yanıt vermedi")
            return f"{recipient} adresine gönderildi"

        with mock.patch.dict(ALL_TOOLS, {"request_remote_work": request_remote_work, "send_email": send_email}):
            return asyncio.run(build_agent_registry(llm)[agent].run(
                task_id="t1", task_instruction="Talep gir.", search_queries=[], tools=[ALL_TOOLS[t] for t in tools],
                primary_tools=set(primary or tools), partial_results=partial, user_message=said))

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
        res = self.run_agent(_LLM([day(D1), day(D2)], [day(D2)]), fail=[D2], fail_times=1, exc=ValueError)
        self.assertTrue(res.success)
        self.assertEqual(self.written, [D1, D2])

    def test_corrected_arguments_resolve_only_one_failure(self):
        res = self.run_agent(_LLM([day("yarın")], [day(D1)]), fail=["yarın"], exc=ValueError)
        self.assertTrue(res.success)
        res = self.run_agent(_LLM([day("a"), day("b")], [day(D1)]), fail=["a", "b"], exc=ValueError)
        self.assertTrue(res.partial)
        self.assertEqual(len(res.failed_calls), 1)

    def test_tool_failure_ends_the_loop(self):
        # Araç çalışmadıysa ajana yeni tur verilmez: ne tekrar dener ne tarihi değiştirir.
        for turn, written, code in (([day(D1), day(D2)], [D2], "PARTIAL_SUCCESS"), ([day(D1)], [], "TOOL_EXECUTION_FAILED")):
            llm = _LLM(turn, [day("2030-03-03")])
            res = self.run_agent(llm, fail=[D1])
            self.assertEqual((llm.n, self.written, res.error_code), (1, written, code))
            self.assertEqual([(r.args["date"], r.status) for r in res.failed_calls], [(D1, "tool_failed")])
            self.assertNotIn(TOOL_FAILED_NOTE, " ".join(res.failed_lines()))   # kullanıcı yanıtına sızmaz

    def test_correcting_another_call_does_not_hide_tool_failure(self):
        # Aynı yanıtta biri kabul edilmedi, biri çalışmadı: düzeltme turu yalnızca ilkini çözer.
        llm = _LLM([day("yarın"), mail("a@x.com")], [day(D1)])
        res = self.run_agent(llm, fail=["yarın"], exc=ValueError, mail_fail_once=True,
                             tools=("request_remote_work", "send_email"))
        self.assertEqual((llm.n, self.written, res.error_code), (2, [D1], "PARTIAL_SUCCESS"))
        self.assertEqual([r.tool_name for r in res.failed_calls], ["send_email"])
        self.assertEqual([TOOL_FAILED_NOTE in m.content for m in llm.messages if m.type == "tool"], [False, True])

    def test_done_write_is_not_repeated(self):
        res = self.run_agent(_LLM([day(D1), day(D2)], [day(D1), day(D2)]), fail=[D2], fail_times=1, exc=ValueError)
        self.assertTrue(res.success)
        self.assertEqual(self.written, [D1, D2])

    def test_all_failed_is_not_partial(self):
        res = self.run_agent(_LLM([day(D1), day(D2)]), fail=[D1, D2])
        self.assertEqual((res.partial, res.error_code, len(res.failed_calls)), (False, "TOOL_EXECUTION_FAILED", 2))

    def test_timeout_after_write_keeps_done_part(self):
        res = self.run_agent(_LLM([day(D1), day(D2)], asyncio.TimeoutError()), fail=[D2], exc=ValueError)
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

    def mail_run(self, *turns, said="Doruk'a yaz, adresi doruk@ornek.com", **kw):
        llm = _LLM(*turns)
        res = self.run_agent(llm, tools=("send_email",), agent="mail_agent", said=said, **kw)
        return llm, res, [r.args["recipient"] for r in res.execution_records if r.success]

    def test_bad_address_is_returned_to_the_agent_once(self):
        llm, res, sent = self.mail_run([mail("Doruk Ergin")], [mail("doruk@ornek.com")])
        self.assertEqual((llm.n, res.success, res.missing_info, sent), (2, True, [], ["doruk@ornek.com"]))
        # Düzeltilmezse eskisi gibi kullanıcıya sorulur; üçüncü tur verilmez.
        llm, res, sent = self.mail_run([mail("Doruk Ergin")], [mail("Doruk Bey")], [mail("doruk@ornek.com")])
        self.assertEqual((llm.n, res.error_code, sent), (2, "NEEDS_USER_INPUT", []))
        self.assertEqual(len(res.missing_info), 1)

    def test_no_extra_turn_when_no_address_was_given(self):
        llm, res, _ = self.mail_run([mail("Doruk Ergin")], [mail("uydurma@ornek.com")], said="Doruk'a yaz")
        self.assertEqual((llm.n, res.error_code), (1, "NEEDS_USER_INPUT"))
        self.assertIn("Doruk Ergin", res.missing_info[0]["question"])

    def test_question_is_not_lost_when_the_agent_does_not_fix_it(self):
        for second in ([], asyncio.TimeoutError()):     # düz metinle bitirdi / yanıt gelmedi
            _, res, _ = self.mail_run([mail("Doruk Ergin")], second)
            self.assertEqual((res.error_code, len(res.missing_info)), ("NEEDS_USER_INPUT", 1))
        # İki geçersiz adresten yalnızca biri düzeltildi: iş "yapıldı" sayılmaz, kalan sorulur.
        _, res, sent = self.mail_run([mail("Doruk"), mail("Can")], [mail("doruk@ornek.com")])
        self.assertEqual((res.partial, res.success, sent, len(res.missing_info)), (True, False, ["doruk@ornek.com"], 1))

    def test_one_good_one_bad_address_in_the_same_reply(self):
        _, res, sent = self.mail_run([mail("a@ornek.com"), mail("Doruk")], [mail("a@ornek.com"), mail("doruk@ornek.com")])
        self.assertEqual((res.success, sent), (True, ["a@ornek.com", "doruk@ornek.com"]))
        ask = ("ask_user_for_missing_info", {"missing": ["adres"], "question": "Can'ın adresi nedir?"})
        _, res, sent = self.mail_run([mail("a@ornek.com"), mail("Can")], [ask])
        self.assertEqual((res.partial, sent, [m["question"] for m in res.missing_info]),
                         (True, ["a@ornek.com"], ["Can'ın adresi nedir?"]))
        self.assertEqual(res.failed_calls, [])

    def test_failure_after_fixing_the_address_does_not_ask_again(self):
        _, res, _ = self.mail_run([mail("Doruk")], [mail("doruk@ornek.com")], mail_fail_once=True)
        self.assertEqual((res.error_code, res.missing_info), ("TOOL_EXECUTION_FAILED", []))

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

    def test_total_failure_reason_reaches_the_answer(self):
        # Araç hatasından sonra ajan not yazmaz; neden kayıttan okunmazsa yanıt "başarısız oldu"dan öteye geçmez.
        res = self.run_agent(_LLM([day(D1)]), fail=[D1])
        orch = AssistantOrchestrator.__new__(AssistantOrchestrator)
        orch.synthesizer_llm, orch.llm_timeout = _LLM(), 5
        with mock.patch("assistant.llm_trace.call", side_effect=asyncio.TimeoutError()) as call:
            fallback = asyncio.run(orch._synthesize_final_response("mesaj", [res]))
        for text in (call.call_args.args[2], fallback):
            self.assertIn("servis yanıt vermedi", text)
            self.assertIn(D1, text)

    # ---- planlayıcı kısmen yapılmış işin kimliğini (Y) pending_ref'e yazdığında

    def resolve(self, state, text, *tasks, cancelled=()):
        orch = AssistantOrchestrator.__new__(AssistantOrchestrator)
        orch.user_context, orch.partial_results = "mixed", True
        return orch, orch.apply_pending(AssistantPlan(
            needs_agents=True, tasks=list(tasks), cancelled_pending=list(cancelled)), state, text)

    def test_done_ref_in_pending_ref_resumes_partial_work(self):
        text = "Giremediğin günü bir daha dener misin?"
        state = self.record(self.run_agent(_LLM([day(D1), day(D2)]), fail=[D1]))
        orch, plan = self.resolve(state, text, AgentTaskPlan(task_id="t", pending_ref="Y1", user_quotes=[text]))
        t = plan.tasks[0]
        self.assertEqual((t.agent_id, t.task_instruction, t.pending_ref, t.context_refs, t.user_quotes),
                         ("hr_agent", "Talep gir.", "", ["Y1"], [text]))
        self.assertEqual(plan._unresolved, [])
        done, failed = orch.user_context_for(t, text, conversation=state).previous_results
        self.assertIn(D2, done)
        self.assertIn("tekrar yapma", done)
        self.assertIn("YAPILAMADI", failed)
        self.assertIn(D1, failed)
        self.assertNotIn("tekrar yapma", failed)

    def test_partial_work_is_resumed_once(self):
        state = self.record(self.run_agent(_LLM([day(D1), day(D2)]), fail=[D1]))
        _, plan = self.resolve(state, "a b", AgentTaskPlan(task_id="t1", pending_ref="Y1", user_quotes=["a"]),
                               AgentTaskPlan(task_id="t2", pending_ref="Y1", user_quotes=["b"]),
                               AgentTaskPlan(task_id="t3", agent_id="mail_agent", task_instruction="Mail at.",
                                             depends_on=["t2"]))
        self.assertEqual([t.task_id for t in plan.tasks], ["t1", "t3"])
        self.assertEqual(plan.tasks[0].user_quotes, ["a", "b"])
        self.assertEqual(plan.tasks[1].depends_on, ["t1"])

    def test_new_request_citing_partial_work_is_not_a_resume(self):
        text = "13'ünü de gir"
        state = self.record(self.run_agent(_LLM([day(D1), day(D2)]), fail=[D1]))
        orch, plan = self.resolve(state, text, AgentTaskPlan(
            task_id="t", agent_id="hr_agent", task_instruction="Talep gir.", user_quotes=[text], context_refs=["Y1"]))
        lines = orch.user_context_for(plan.tasks[0], text, conversation=state).previous_results
        self.assertFalse(any("tekrar yapma" in x for x in lines))

    def test_partial_work_waiting_for_info_uses_its_pending_record(self):
        res = self.run_agent(_LLM([mail("a@ornek.com"), mail("Can Er")]), tools=("send_email",), agent="mail_agent")
        state = self.record(res, "mail_agent")
        task = AgentTaskPlan(task_id="t", pending_ref="Y1", user_quotes=["can@ornek.com"])
        self.assertEqual(self.resolve(state, "can@ornek.com", task)[1].tasks[0].pending_ref, "B1")
        self.assertEqual(self.resolve(state, "vazgeçtim", task, cancelled=["B1"])[1].tasks, [])

    def test_completed_work_is_not_rerun(self):
        state = self.record(self.run_agent(_LLM([day(D1), day(D2)])))
        _, plan = self.resolve(state, "tekrar", AgentTaskPlan(task_id="t", pending_ref="Y1", user_quotes=["tekrar"]))
        self.assertEqual((plan.tasks, plan._unresolved), ([], ["tekrar"]))
        _, plan = self.resolve(state, "13", AgentTaskPlan(
            task_id="t", pending_ref="Y1", agent_id="hr_agent", task_instruction="Yeni talep gir.", user_quotes=["13"]))
        self.assertEqual((plan.tasks[0].task_instruction, plan.tasks[0].context_refs, plan._unresolved),
                         ("Yeni talep gir.", ["Y1"], []))

    def test_unresolved_request_is_reported_not_promised(self):
        state = self.record(self.run_agent(_LLM([day(D1)])))
        orch = AssistantOrchestrator.__new__(AssistantOrchestrator)
        orch.pending_mode, orch.partial_results = "ledger", True

        async def plan_tasks(*_a, **_k):
            return AssistantPlan(needs_agents=True, tasks=[
                AgentTaskPlan(task_id="t", pending_ref="B9", user_quotes=["şunu yap"])])

        orch._plan_tasks = plan_tasks
        orch.synthesizer_llm = None       # sohbet yanıtı LLM'i çağrılırsa test patlasın
        run = asyncio.run(orch._handle("şunu yap", state))
        self.assertIn("hiçbir işlem yapmadım", run.response)
        self.assertEqual(run.results, [])

    def test_unresolved_request_is_mentioned_next_to_done_work(self):
        state = self.record(self.run_agent(_LLM([day(D1)])))
        _, plan = self.resolve(state, "x", AgentTaskPlan(task_id="t", pending_ref="B9", user_quotes=["şunu yap"]),
                               AgentTaskPlan(task_id="t2", agent_id="mail_agent", task_instruction="Mail at."))
        self.assertEqual(len(plan.tasks), 1)
        block = AssistantOrchestrator._open_pending_block(plan, state)
        self.assertIn("şunu yap", block)
        self.assertIn("YAPILMADILAR", block)

    def test_plan_schema_has_no_internal_fields(self):
        self.assertNotIn("_unresolved", str(AssistantPlan.model_json_schema()))
        self.assertNotIn("_resumes", str(AssistantPlan.model_json_schema()))


if __name__ == "__main__":
    unittest.main()
