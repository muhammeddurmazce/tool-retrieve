"""
Planlayıcının yükünü azaltan parçalar: arama ifadesinin kaynağı, bekleyen işlem kaydı (B1, B2 ...)
ve dar yeniden atama çağrısı. LLM, embedding veya gateway gerektirmez.

    python -m unittest tests.test_planner_light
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

from assistant import (  # noqa: E402
    DEFAULT_PROFILE, PROFILES, AgentTaskPlan, AssistantOrchestrator, AssistantPlan, PlanningError)
from conversation import MAX_CONTEXT_TURNS, ConversationState  # noqa: E402
from specialized_agent import AgentExecutionResult, ToolExecutionRecord  # noqa: E402


class _PromptLLM:
    """Gelen prompt'ları saklar, sıradaki yanıtı döner."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)
        return types.SimpleNamespace(content=self.replies.pop(0))


def _orch(llm=None, **kw):
    return AssistantOrchestrator(retriever=object(), agents={}, router_llm=llm or _PromptLLM(), **kw)


class ProfileTests(unittest.TestCase):
    def test_default_profile_matches_constructor_defaults(self):
        default, named = _orch(), _orch(**PROFILES[DEFAULT_PROFILE])
        for key in PROFILES[DEFAULT_PROFILE]:
            self.assertEqual(getattr(default, key), getattr(named, key), key)

    def test_every_profile_states_every_setting(self):
        """Yazılmayan ayar kurucunun varsayılanını alır; varsayılan değişince o profil de sessizce değişir."""
        keys = set(PROFILES[DEFAULT_PROFILE])
        for name, options in PROFILES.items():
            self.assertEqual(set(options), keys, name)

    def test_partial_results_only_in_default_profile(self):
        on = [name for name, options in PROFILES.items() if _orch(**options).partial_results]
        self.assertEqual(on, [DEFAULT_PROFILE])


class TodayTests(unittest.TestCase):
    """Gün adı kodda hesaplanır; planlayıcı, yanıt sentezi ve sohbet yanıtı bugünü görür."""

    def test_weekday_name(self):
        from datetime import datetime
        from specialized_agent import TIMEZONE, today_text
        self.assertEqual(today_text(datetime(2026, 12, 23, 9, tzinfo=TIMEZONE)), "2026-12-23 Çarşamba")
        self.assertEqual(today_text(datetime(2027, 1, 3, 9, tzinfo=TIMEZONE)), "2027-01-03 Pazar")

    def test_prompts_carry_today(self):
        from specialized_agent import today_text
        today = today_text()
        planner = _PromptLLM(*['{"needs_agents": false, "tasks": []}'] * 2)
        orch = _orch(planner)
        orch.synthesizer_llm = synth = _PromptLLM("yanıt", "selam")
        asyncio.run(orch._plan_tasks("merhaba"))
        res = AgentExecutionResult(task_id="t", agent_id="hr_agent", agent_title="İK", task_instruction="x.",
                                   success=True, output="")
        asyncio.run(orch._synthesize_final_response("x", [res]))
        asyncio.run(orch.handle_message_detailed("selam", ConversationState()))
        prompts = planner.prompts + synth.prompts
        self.assertEqual(len(prompts), 4)
        for prompt in prompts:
            self.assertIn(f"Bugünün tarihi: {today}", prompt)


class SearchSourceTests(unittest.TestCase):
    TASK = AgentTaskPlan(task_id="t", agent_id="mail_agent", task_instruction="Yeni bir e-posta gönder.",
                         search_queries=["değişiklik bildirimi"])

    def test_queries(self):
        for source, want in (("both", ["Yeni bir e-posta gönder.", "değişiklik bildirimi"]),
                             ("instruction", ["Yeni bir e-posta gönder."]),
                             ("planner", ["değişiklik bildirimi"])):
            self.assertEqual(_orch(search_source=source).search_queries_for(self.TASK), want)

    def test_planner_is_not_asked_for_queries_in_instruction_mode(self):
        for source, asked in (("instruction", False), ("both", True)):
            llm = _PromptLLM('{"needs_agents": false, "tasks": []}')
            asyncio.run(_orch(llm, search_source=source)._plan_tasks("merhaba"))
            self.assertEqual("search_queries" in llm.prompts[0], asked)


FIRST = "Bana bir dolap ayır; bir de kargo gönderisi oluştur."
DOLAP, KARGO = "Bana bir dolap ayır", "bir de kargo gönderisi oluştur"


def _new(tid, agent, quote, deps=None, **kw):
    return AgentTaskPlan(task_id=tid, agent_id=agent, task_instruction=f"{quote}.", user_quotes=[quote],
                         search_queries=["iş"], depends_on=deps or [], **kw)


def _answer(ref, *quotes, tid="task_1"):
    return AgentTaskPlan(task_id=tid, pending_ref=ref, user_quotes=list(quotes))


class _Chat:
    """Sırayla verilen planları çalıştırır; ajan, sözlerinde needs[talimat] geçmiyorsa bilgi ister."""

    def __init__(self, needs, **kw):
        self.needs, self.ran, self.contexts, self.final = needs, [], [], []
        self.broken = {}      # talimat -> bir kez dönecek başarısız sonucun alanları
        self.state, self.orch = ConversationState(), _orch(**kw)
        chat = self

        class Agent:
            def __init__(self, agent_id):
                self.agent_id = self.domain = self.title = agent_id

            async def run(self, **k):
                text = k["task_instruction"]
                chat.ran.append(k)
                res = dict(task_id=k["task_id"], agent_id=self.agent_id, agent_title=self.title,
                           task_instruction=text, output="")
                if text in chat.broken:
                    return AgentExecutionResult(**{**res, "success": False, **chat.broken.pop(text)})
                need = chat.needs.get(text)
                if need and not any(need in q for q in k["user_quotes"]):
                    return AgentExecutionResult(success=False, error_code="NEEDS_USER_INPUT",
                                                missing_info=[{"question": f"{need}?", "missing": [need]}], **res)
                return AgentExecutionResult(success=True, execution_records=[
                    ToolExecutionRecord(tool_name="x", status="ok", output=f"{text} tamam")], **res)

        async def route(task):
            return Agent(task.agent_id), [], [], set()

        async def plan(_query, context="", feedback=""):
            chat.contexts.append(context)
            return self.next_plan

        async def synth(_query, _results, _context="", open_pending=""):
            chat.final.append(open_pending)
            return "yanıt"

        self.orch._route_and_retrieve, self.orch._plan_tasks = route, plan
        self.orch._synthesize_final_response = synth

    def say(self, text, *tasks, cancel=()):
        self.ran.clear()
        self.next_plan = AssistantPlan(needs_agents=bool(tasks), tasks=list(tasks), cancelled_pending=list(cancel))
        return asyncio.run(self.orch.handle_message_detailed(text, self.state))

    @property
    def open(self):
        return [p.ref for p in self.state.pending]


class PendingLedgerTests(unittest.TestCase):
    def _two_open(self, **kw):
        chat = _Chat({f"{DOLAP}.": "kat", f"{KARGO}.": "adres"}, **kw)
        chat.say(FIRST, _new("task_1", "office_agent", DOLAP), _new("task_2", "finance_agent", KARGO))
        return chat

    def test_unmentioned_pending_stays_open(self):
        chat = self._two_open()
        self.assertEqual(chat.open, ["B1", "B2"])
        chat.say("üçüncü kat olsun", _answer("B1", "üçüncü kat olsun"))
        self.assertIn("- [B1] [office_agent]", chat.contexts[1])
        self.assertEqual(len(chat.ran), 1)
        run = chat.ran[0]
        self.assertEqual(run["task_instruction"], f"{DOLAP}.")
        self.assertEqual(run["user_quotes"], [DOLAP, "üçüncü kat olsun"])      # eski sözü kod ekledi
        self.assertEqual(chat.open, ["B2"])
        self.assertIn(KARGO, chat.final[1])                                    # yanıtta hatırlatılır
        chat.say("adres: Bursa", _answer("B2", "adres: Bursa"))
        self.assertEqual(chat.ran[0]["user_quotes"], [KARGO, "adres: Bursa"])
        self.assertEqual(chat.open, [])

    def test_old_mode_loses_it(self):
        chat = self._two_open(pending_mode="planner")
        self.assertNotIn("[B1]", chat.contexts[0])
        chat.say("üçüncü kat olsun", _new("task_1", "office_agent", DOLAP))
        self.assertNotIn("finance_agent", [p.agent_id for p in chat.state.pending])

    def test_still_missing_keeps_same_ref(self):
        chat = self._two_open()
        chat.say("fark etmez", _answer("b1", "fark etmez"))
        self.assertEqual(chat.open, ["B1", "B2"])
        self.assertEqual(chat.state.pending[0].quotes, [DOLAP, "fark etmez"])

    def test_cancel_wins_over_answer(self):
        chat = self._two_open()
        chat.say("dolabı boş ver", _answer("B1", "dolabı boş ver"), cancel=["B1", "B9"])
        self.assertEqual(chat.ran, [])
        self.assertEqual(chat.open, ["B2"])

    def test_forgotten_ref_is_recognised_from_copied_quote(self):
        chat = self._two_open()
        task = _new("task_1", "office_agent", DOLAP)
        task.user_quotes.append("üçüncü kat")
        chat.say("üçüncü kat", task)
        self.assertEqual(chat.open, ["B2"])            # B1 kapandı, ikinci kez yapılmayacak

    def test_ref_in_wrong_field_counts_as_answer(self):
        """İki soru tek mesajda cevaplandı, planlayıcı B kimliklerini context_refs'e yazdı."""
        chat = self._two_open()
        chat.say("1: üçüncü kat 2: adres: Bursa",
                 _new("task_1", "office_agent", "üçüncü kat", context_refs=["B1"]),
                 _new("task_2", "mail_agent", "adres: Bursa", context_refs=["[b2]"]))
        self.assertEqual([(r["task_instruction"], r["user_quotes"]) for r in chat.ran],
                         [(f"{DOLAP}.", [DOLAP, "üçüncü kat"]), (f"{KARGO}.", [KARGO, "adres: Bursa"])])
        self.assertEqual(chat.state.turns[-1].done[1].instruction, f"{KARGO}.")
        self.assertEqual(chat.open, [])                 # ikisi de kapandı, tekrar yapılmaz

    def test_ref_in_wrong_field_does_not_swallow_new_task(self):
        # Vazgeçilen, planda zaten cevaplanan veya birden fazla kimlik: yeni işlem yeni kalır.
        chat = self._two_open()
        chat.say("dolabı boş ver, masa ayır", _new("task_1", "office_agent", "masa ayır", context_refs=["B1"]),
                 cancel=["B1"])
        self.assertEqual([r["task_instruction"] for r in chat.ran], ["masa ayır."])
        self.assertEqual(chat.open, ["B2"])
        chat = self._two_open()
        chat.say("üçüncü kat, bir de masa ayır", _answer("B1", "üçüncü kat"),
                 _new("task_2", "office_agent", "masa ayır", context_refs=["B1"]))
        self.assertEqual([r["task_instruction"] for r in chat.ran], [f"{DOLAP}.", "masa ayır."])
        chat = self._two_open()
        chat.say("masa ayır", _new("task_1", "office_agent", "masa ayır", context_refs=["B1", "B2"]))
        self.assertEqual([r["task_instruction"] for r in chat.ran], ["masa ayır."])
        self.assertEqual(chat.open, ["B1", "B2"])

    def test_cancelled_ref_on_other_agents_task_is_new_task(self):
        """'Vazgeçtim, onun yerine ...': planlayıcı yeni işe vazgeçilen kimliği de yazdı."""
        chat = self._two_open()
        chat.say("dolabı boş ver, onun yerine primlerimi listele",
                 _new("task_1", "hr_agent", "primlerimi listele", pending_ref="B1"), cancel=["B1"])
        self.assertEqual([r["task_instruction"] for r in chat.ran], ["primlerimi listele."])
        self.assertNotIn(DOLAP, chat.ran[0]["user_quotes"])       # eski işin sözleri karışmaz
        self.assertEqual(chat.open, ["B2"])

    def test_cancelled_ref_on_same_agent_or_bare_answer_runs_nothing(self):
        for task in (_new("task_1", "office_agent", "masa ayır", pending_ref="B1"),
                     _answer("B1", "dolabı boş ver")):
            chat = self._two_open()
            chat.say("dolabı boş ver", task, cancel=["B1"])
            self.assertEqual(chat.ran, [])
            self.assertEqual(chat.open, ["B2"])

    def test_same_ref_runs_once(self):
        chat = self._two_open()
        chat.say("üçüncü kat, köşede", _answer("B1", "üçüncü kat"), _answer("B1", "köşede", tid="task_2"))
        self.assertEqual([r["user_quotes"] for r in chat.ran], [[DOLAP, "üçüncü kat", "köşede"]])

    def test_unknown_ref_runs_nothing(self):
        chat = self._two_open()
        chat.say("tamam", _answer("B7", "tamam"))
        self.assertEqual(chat.ran, [])
        self.assertEqual(chat.open, ["B1", "B2"])

    def test_dependents_and_done_data_are_restored(self):
        chat = _Chat({"kaydet.": "tutar"})
        chat.say("oku, kaydet, bildir", _new("a", "it_agent", "oku"), _new("b", "finance_agent", "kaydet", ["a"]),
                 _new("c", "mail_agent", "bildir", ["b"]))
        self.assertEqual(chat.open, ["B1", "B2"])
        chat.say("tutar 5", _answer("B1", "tutar 5"))
        self.assertEqual([r["task_instruction"] for r in chat.ran], ["kaydet.", "bildir."])
        self.assertIn("oku. tamam", chat.ran[0]["previous_results"])           # ilk turda okunan veri
        self.assertIn("kaydet. tamam", chat.ran[1]["dependency_context"])
        self.assertEqual(chat.open, [])

    def test_cancel_also_drops_dependents(self):
        chat = _Chat({"kaydet.": "tutar"})
        chat.say("kaydet, bildir", _new("b", "finance_agent", "kaydet"), _new("c", "mail_agent", "bildir", ["b"]))
        chat.say("vazgeçtim", cancel=["B1"])
        self.assertEqual(chat.open, [])

    def test_ignored_pending_expires(self):
        chat = self._two_open()
        for i in range(MAX_CONTEXT_TURNS):
            chat.say(f"soru {i}", _new("task_1", "hr_agent", f"soru {i}"))
            self.assertIn(KARGO, chat.final[-1])
            self.assertEqual(chat.open, ["B1", "B2"])       # hatırlatıldıysa cevaplanabilir
        chat.say("son soru", _new("task_1", "hr_agent", "son soru"))
        self.assertIn("[B2]", chat.contexts[-1])
        self.assertNotIn(KARGO, chat.final[-1])             # düştüğü turda hatırlatılmaz
        self.assertEqual(chat.open, [])

    def test_last_reminder_can_be_answered(self):
        chat = self._two_open()
        for i in range(MAX_CONTEXT_TURNS):
            chat.say(f"soru {i}", _new("task_1", "hr_agent", f"soru {i}"))
        self.assertIn(KARGO, chat.final[-1])
        chat.say("adres: Bursa", _answer("B2", "adres: Bursa"))
        self.assertEqual(chat.ran[0]["user_quotes"], [KARGO, "adres: Bursa"])

    def test_pending_does_not_expire_when_planning_fails(self):
        chat = self._two_open()
        for i in range(MAX_CONTEXT_TURNS):
            chat.say(f"soru {i}", _new("task_1", "hr_agent", f"soru {i}"))
        works = chat.orch._plan_tasks

        async def fails(*_a, **_k):
            raise PlanningError("yanıt gelmedi")

        chat.orch._plan_tasks = fails
        chat.say("adres: Bursa")
        self.assertEqual(chat.open, ["B1", "B2"])
        chat.orch._plan_tasks = works
        chat.say("adres: Bursa", _answer("B2", "adres: Bursa"))
        self.assertEqual(chat.open, [])                     # B2 yapıldı, B1'in süresi doldu

    # ---- cevaplanan bekleyen iş geçici bir nedenle bitmezse

    def test_answered_pending_survives_a_timeout(self):
        for code in ("LLM_TIMEOUT", "AGENT_EXECUTION_ERROR", "TOOL_RETRIEVAL_ERROR"):
            chat = self._two_open()
            chat.broken[f"{KARGO}."] = dict(error_code=code)
            run = chat.say("adres: Bursa", _answer("B2", "adres: Bursa"))
            self.assertEqual(chat.open, ["B1", "B2"])
            self.assertIn("açık kaldı", AssistantOrchestrator._fallback_response(run.results))
            chat.say("tekrar dener misin", _answer("B2", "tekrar dener misin"))
            line = next(x for x in chat.contexts[-1].splitlines() if x.startswith("- [B2]"))
            self.assertIn("geçici bir sorun", line)
            self.assertNotIn("kullanıcıya sorulan", line)       # cevaplanmış soru yeniden sorulmaz
            self.assertEqual(chat.ran[0]["user_quotes"], [KARGO, "adres: Bursa", "tekrar dener misin"])
            self.assertEqual(chat.open, ["B1"])

    def test_unanswered_retry_is_reminded(self):
        chat = self._two_open()
        chat.broken[f"{KARGO}."] = dict(error_code="LLM_TIMEOUT")
        chat.say("adres: Bursa", _answer("B2", "adres: Bursa"))
        chat.say("soru", _new("task_1", "hr_agent", "soru"))
        self.assertIn("isterse yeniden denenecek", chat.final[-1])

    def test_lasting_failure_still_closes(self):
        for code in ("TOOL_EXECUTION_FAILED", "NO_SUITABLE_TOOL", "CONDITION_NOT_MET", "MAX_ITERATIONS_REACHED"):
            chat = self._two_open(no_tool_recovery="off")
            chat.broken[f"{KARGO}."] = dict(error_code=code)
            chat.say("adres: Bursa", _answer("B2", "adres: Bursa"))
            self.assertEqual(chat.open, ["B1"])

    def test_first_request_that_times_out_is_not_pending(self):
        chat = _Chat({})
        chat.broken["kaydet."] = dict(error_code="LLM_TIMEOUT")
        chat.say("kaydet", _new("a", "finance_agent", "kaydet"))
        self.assertEqual(chat.open, [])

    def test_dependents_wait_for_the_retry(self):
        chat = _Chat({"kaydet.": "tutar"})
        chat.say("kaydet, bildir", _new("b", "finance_agent", "kaydet"), _new("c", "mail_agent", "bildir", ["b"]))
        chat.broken["kaydet."] = dict(error_code="LLM_TIMEOUT")
        run = chat.say("tutar 5", _answer("B1", "tutar 5"))
        self.assertEqual([r.error_code for r in run.results], ["LLM_TIMEOUT", "WAITING_FOR_RETRY"])
        self.assertEqual(chat.open, ["B1", "B2"])
        chat.say("tekrar dene", _answer("B1", "tekrar dene"))
        self.assertEqual([r["task_instruction"] for r in chat.ran], ["kaydet.", "bildir."])
        self.assertEqual(chat.open, [])

    def test_done_part_is_marked_when_the_rest_is_retried(self):
        def record(date, status, **kw):
            return ToolExecutionRecord(tool_name="request_remote_work", status=status, args={"date": date}, **kw)

        done, left = record("D1", "ok", output="D1 onaylandı"), record("D2", "error", error="geçersiz")
        chat = _Chat({"kaydet.": "tutar"})
        chat.say("kaydet, bildir", _new("b", "finance_agent", "kaydet"), _new("c", "mail_agent", "bildir", ["b"]))
        chat.broken["kaydet."] = dict(partial=True, error_code="PARTIAL_SUCCESS", interrupted_by="LLM_TIMEOUT",
                                      execution_records=[done, left], failed_calls=[left])
        chat.say("tutar 5", _answer("B1", "tutar 5"))
        self.assertEqual([r["task_instruction"] for r in chat.ran], ["kaydet."])     # bağlı iş kalanı bekler
        self.assertEqual(chat.open, ["B1", "B2"])
        chat.say("tekrar dene", _answer("B1", "tekrar dene"))
        lines = chat.ran[0]["previous_results"].splitlines()
        self.assertTrue(any("tekrar yapma" in x and "D1 onaylandı" in x for x in lines))
        self.assertTrue(any("YAPILAMADI" in x and "D2" in x and "tekrar yapma" not in x for x in lines))

    def test_write_without_partial_results_is_not_reopened(self):
        # Kısmi sonuç kapalıyken yapılan yazma kayda geçmez; iş açık kalsa yazma tekrarlanırdı.
        chat = self._two_open(partial_results=False)
        chat.broken[f"{KARGO}."] = dict(error_code="LLM_TIMEOUT", execution_records=[
            ToolExecutionRecord(tool_name="request_remote_work", status="ok", output="oldu")])
        chat.say("adres: Bursa", _answer("B2", "adres: Bursa"))
        self.assertEqual(chat.open, ["B1"])

    def test_invented_quote_is_not_stored(self):
        chat = _Chat({"kaydet.": "tutar"})
        task = _new("a", "finance_agent", "kaydet")
        task.user_quotes.append("900 lira")
        chat.say("kaydet", task)
        self.assertEqual(chat.state.pending[0].quotes, ["kaydet"])

    def test_agent_and_instruction_required_without_ref(self):
        with self.assertRaises(ValueError):
            AgentTaskPlan(task_id="t", user_quotes=["x"])


class ReassignTests(unittest.TestCase):
    """no_tool_recovery="reassign": yalnızca ajan seçimi yenilenir."""

    def _result(self, tid, agent, code=None):
        return AgentExecutionResult(
            task_id=tid, agent_id=agent, agent_title=agent, task_instruction=tid, success=code is None,
            output="", error_code=code, abstentions=["araç yok"] if code == "NO_SUITABLE_TOOL" else [],
            execution_records=[] if code else [ToolExecutionRecord(tool_name="x", status="ok", output=f"{tid} verisi")])

    def _go(self, plan_tasks, results, *replies):
        llm = _PromptLLM(*replies)
        orch, ran = _orch(llm, planner_retries=1), []
        test = self

        class Agent:
            def __init__(self, agent_id):
                self.agent_id = self.domain = self.title = agent_id

            async def run(self, **k):
                ran.append((k["task_id"], self.agent_id, k["dependency_context"]))
                return test._result(k["task_id"], self.agent_id)

        async def route(task):
            return Agent(task.agent_id), [], [], set()

        orch._route_and_retrieve = route
        out = asyncio.run(orch._reassign_no_tool(
            AssistantPlan(needs_agents=True, tasks=plan_tasks), results, "mesaj", "", None))
        return (*out, ran, llm)

    def test_mixed_choices_keep_first_plan(self):
        plan = [_new("t1", "hr_agent", "oku"), _new("t2", "hr_agent", "yap", ["t1"]),
                _new("t3", "mail_agent", "bildir", ["t2"]), _new("t4", "hr_agent", "olmayan iş")]
        results = [self._result("t1", "hr_agent"), self._result("t2", "hr_agent", "NO_SUITABLE_TOOL"),
                   self._result("t3", "mail_agent", "DEPENDENCY_FAILED"),
                   self._result("t4", "hr_agent", "NO_SUITABLE_TOOL")]
        new_plan, new, replans, ran, llm = self._go(plan, results, 'İşte: {"t2": "finance_agent", "t4": null}')
        self.assertEqual([r[:2] for r in ran], [("t2", "finance_agent"), ("t3", "mail_agent")])  # t1 tekrar yok
        self.assertIn("t1 verisi", ran[0][2])
        self.assertEqual([r.success for r in new], [True, True, True, False])
        self.assertEqual(replans, ["t2: hr_agent -> finance_agent",
                                   "t4: hr_agent -> - (öneri yok: rehberde uygun ajan yok)"])
        self.assertEqual(new_plan.tasks[1].user_quotes, ["yap"])
        self.assertNotIn("bildir", llm.prompts[0].split("Yapılamayan işler:")[1])

    def test_reasons_when_nothing_is_moved(self):
        plan, results = [_new("t1", "hr_agent", "yap")], [self._result("t1", "hr_agent", "NO_SUITABLE_TOOL")]
        for replies, reason in ((['{"t1": "hr_agent"}'], "yeniden önerildi"),
                                (['{"t1": "legal_agent"}'], "bilinmeyen ajan"),
                                (["bilmiyorum", "{}"], "seçim çağrısı başarısız")):
            _plan, new, replans, ran, _llm = self._go(plan, results, *replies)
            self.assertEqual((new, ran), (results, []))
            self.assertIn(reason, replans[0])

    def test_no_failure_no_call(self):
        _plan, _new_results, replans, _ran, llm = self._go(
            [_new("t1", "hr_agent", "yap")], [self._result("t1", "hr_agent")])
        self.assertEqual((replans, llm.prompts), ([], []))


if __name__ == "__main__":
    unittest.main()
