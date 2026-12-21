"""
Çok turlu sohbette ajana giden iki kanalın birim testi:
- alıntılar yalnızca kullanıcının sözlerine karşı doğrulanır (asistan yanıtı, talimat, çıktı değil),
- yapılmış işlemlerin sonucu kimlikle (context_refs) ve ham haliyle ayrı bölümde gider.

LLM, embedding veya gateway gerektirmez. config.py yoksa sahte bir config modülü kullanılır.

    python -m unittest tests.test_context_channels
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

from assistant import AgentTaskPlan, AssistantOrchestrator, AssistantPlan, AssistantRun  # noqa: E402
from conversation import MAX_OUTPUT_CHARS, ConversationState  # noqa: E402
from specialized_agent import AgentExecutionResult, SpecializedAgent, ToolExecutionRecord  # noqa: E402

LONG_BODY = "Gövde " + "uzun metin " * 60          # bağlamda kesilecek kadar uzun
READ_OUT = "Depo sayım farkı: 17 kalem."
MAIL_OUT = f"E-posta başarıyla gönderildi -> Alıcı: kalite@ornek.com | Konu: 'Sayım' | İçerik: '{LONG_BODY}'"


def _task(tid="task_1", agent="mail_agent", quotes=None, refs=None):
    return AgentTaskPlan(task_id=tid, agent_id=agent, task_instruction="İşlemi yap.",
                         user_quotes=quotes or [], search_queries=["işlem"], context_refs=refs or [])


def _run(user_text, tool, output, quotes, reply):
    task = _task(quotes=quotes)
    res = AgentExecutionResult(
        task_id="task_1", agent_id="mail_agent", agent_title="Mail", task_instruction="İşlemi yap.",
        success=True, output="",
        execution_records=[ToolExecutionRecord(tool_name=tool, status="ok", output=output)])
    return AssistantRun(response=reply, plan=AssistantPlan(needs_agents=True, tasks=[task]), results=[res])


def _conversation():
    st = ConversationState()
    st.record("depo sayım farkını getir", _run("depo sayım farkını getir", "get_x", READ_OUT,
                                                ["depo sayım farkını getir"],
                                                "Sayım farkı 17 kalem, 22 Ocak itibarıyla."))
    st.record("sonucu kalite@ornek.com adresine yaz",
              _run("", "send_email", MAIL_OUT, ["sonucu kalite@ornek.com adresine yaz"], "Gönderildi."))
    return st


def _orch(mode="mixed"):
    return AssistantOrchestrator(retriever=object(), agents={}, router_llm=object(), user_context=mode)


class ConversationStateTests(unittest.TestCase):
    def test_refs_are_unique_and_shown(self):
        st = _conversation()
        self.assertEqual([d.ref for d in st.done_actions()], ["Y1", "Y2"])
        ctx = st.planner_context()
        self.assertIn("- [Y1] ", ctx)
        self.assertIn("- [Y2] ", ctx)

    def test_resolve_refs(self):
        st = _conversation()
        found, unknown = st.resolve_refs(["[y2]", "Y2", "Y9"])
        self.assertEqual([d.ref for d in found], ["Y2"])
        self.assertEqual(unknown, ["Y9"])

    def test_user_words_exclude_assistant_and_outputs(self):
        words = _conversation().user_words()
        self.assertIn("depo sayım farkını getir", words)
        self.assertIn("kalite@ornek.com", words)
        self.assertNotIn("22 Ocak", words)        # asistan yanıtı
        self.assertNotIn("17 kalem", words)       # araç çıktısı
        self.assertNotIn("İşlemi yap", words)     # planlayıcı talimatı


class UserContextTests(unittest.TestCase):
    def test_assistant_text_is_not_a_quote(self):
        st = _conversation()
        u = _orch().user_context_for(_task(quotes=["22 Ocak itibarıyla"]), "aynı tarih için yaz", conversation=st)
        self.assertEqual(u.quotes, [])
        self.assertTrue(u.fallback_reason)

    def test_old_context_string_still_works_without_conversation(self):
        u = _orch().user_context_for(_task(quotes=["eski metin"]), "yeni mesaj", context="eski metin")
        self.assertEqual(u.quotes, ["eski metin"])
        self.assertEqual(u.previous_messages, [])
        self.assertEqual(u.previous_results, [])

    def test_ref_gives_full_unclipped_output(self):
        st = _conversation()
        u = _orch().user_context_for(_task(quotes=["tekrar gönder"], refs=["Y2"]), "tekrar gönder", conversation=st)
        self.assertEqual(u.quotes, ["tekrar gönder"])
        self.assertEqual(len(u.previous_results), 1)
        self.assertIn(LONG_BODY.strip(), u.previous_results[0])
        self.assertGreater(len(MAIL_OUT), MAX_OUTPUT_CHARS)

    def test_quote_from_output_moves_to_results(self):
        st = _conversation()
        u = _orch().user_context_for(_task(quotes=["Depo sayım farkı: 17 kalem", "bunu ilet"]),
                                     "bunu ilet", conversation=st)
        self.assertEqual(u.quotes, ["bunu ilet"])
        self.assertTrue(any(READ_OUT in r for r in u.previous_results))
        self.assertTrue(any("Y1" in n for n in u.notes))

    def test_unknown_ref_is_noted(self):
        u = _orch().user_context_for(_task(quotes=["x"], refs=["Y7"]), "x", conversation=_conversation())
        self.assertEqual(u.previous_results, [])
        self.assertTrue(u.notes)

    def test_previous_messages_by_mode(self):
        st = _conversation()
        t = _task(quotes=["x"])
        self.assertEqual(len(_orch("mixed").user_context_for(t, "x", conversation=st).previous_messages), 2)
        self.assertEqual(len(_orch("full").user_context_for(t, "x", conversation=st).previous_messages), 2)
        self.assertEqual(_orch("quote").user_context_for(t, "x", conversation=st).previous_messages, [])

    def test_plan_field_coercion(self):
        self.assertEqual(AgentTaskPlan.model_validate(
            {"task_id": "t", "agent_id": "mail_agent", "task_instruction": "i", "search_queries": ["q"],
             "context_refs": None}).context_refs, [])
        self.assertEqual(AgentTaskPlan.model_validate(
            {"task_id": "t", "agent_id": "mail_agent", "task_instruction": "i", "search_queries": ["q"],
             "context_refs": "Y1"}).context_refs, ["Y1"])


class _CaptureAgent:
    agent_id, domain, title = "mail_agent", "mail", "Mail"

    def __init__(self):
        self.kwargs = None

    async def run(self, **kw):
        self.kwargs = kw
        return AgentExecutionResult(task_id=kw["task_id"], agent_id=self.agent_id, agent_title=self.title,
                                    task_instruction=kw["task_instruction"], success=True, output="")


class OrchestratorPlumbingTests(unittest.TestCase):
    def _run_single(self, conversation, task):
        orch = _orch()
        agent = _CaptureAgent()

        async def fake_route(_task):
            return agent, [], [], set()

        orch._route_and_retrieve = fake_route
        asyncio.run(orch._run_single(task, {}, "tekrar gönder", conversation.planner_context(), conversation))
        return agent.kwargs

    def test_refs_and_messages_reach_agent(self):
        kw = self._run_single(_conversation(), _task(quotes=["tekrar gönder"], refs=["Y2"]))
        self.assertIn("[Y2]", kw["previous_results"])
        self.assertIn(LONG_BODY.strip(), kw["previous_results"])
        self.assertEqual(len(kw["previous_user_messages"]), 2)
        self.assertEqual(kw["user_quotes"], ["tekrar gönder"])

    def test_first_turn_sends_nothing_extra(self):
        kw = self._run_single(ConversationState(), _task(quotes=["tekrar gönder"]))
        self.assertEqual(kw["previous_results"], "")
        self.assertEqual(kw["previous_user_messages"], [])


class PayloadTests(unittest.TestCase):
    def test_single_turn_payload_unchanged(self):
        a = SpecializedAgent.build_user_payload("Görev.", "", "mesaj", "", ["mesaj"])
        b = SpecializedAgent.build_user_payload("Görev.", "", "mesaj", "", ["mesaj"], "", None)
        self.assertEqual(a, b)
        self.assertNotIn("ÖNCEKİ TURLARDA", a)
        self.assertNotIn("ÖNCEKİ MESAJLARI", a)

    def test_sections_present(self):
        p = SpecializedAgent.build_user_payload("Görev.", "", "mesaj", "", ["mesaj"],
                                                "- [Y1] x => çıktı", ["ilk mesaj"])
        self.assertIn("ÖNCEKİ TURLARDA YAPILMIŞ İŞLEMLERİN SONUCU", p)
        self.assertIn("- [Y1] x => çıktı", p)
        self.assertIn("ÖNCEKİ MESAJLARI", p)
        self.assertIn('- "ilk mesaj"', p)


if __name__ == "__main__":
    unittest.main()
