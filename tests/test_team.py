"""Ajanlı döngü (team.py); model ve arama sahte:  python -m unittest discover -s tests"""
import unittest
from types import SimpleNamespace

from test_agent import MAIL, FakeLLM, ai, broken_call      # yolları ve sahte config'i de kurar

from agent import MAX_ROUNDS, UNREADABLE, Assistant, Conversation  # noqa: E402
from team import DOMAINS, TeamAssistant, load_domain_prompts  # noqa: E402

GUIDES = {d: f"KILAVUZ-{d}" for d in DOMAINS}


def job(agent, work="iş", *searches):
    return "delegate", {"agent": agent, "work": work, "tool_searches": list(searches or ("x",))}


class RoutedLLM(FakeLLM):
    """Yanıtı çağıranın sistem promptuna göre verir: ajan kılavuzu yoksa asistan."""
    def __init__(self, **scripts):
        super().__init__()
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.log = []

    async def ainvoke(self, messages):
        text = messages[0].content
        who = next((d for d in DOMAINS if f"KILAVUZ-{d}" in text), "asistan")
        self.log.append((who, list(messages)))
        out = self.scripts[who].pop(0)
        if isinstance(out, Exception):
            raise out
        return out


class DomainRetriever:
    tools = {"mail": ["send_email"], "hr": ["get_leave_balance", "send_email"], "office": ["get_cafeteria_menu"]}

    async def retrieve(self, _task, _queries, domain=None, **_):
        return SimpleNamespace(tool_names=self.tools[domain])


class TeamTests(unittest.IsolatedAsyncioTestCase):
    def build(self, **scripts):
        self.llm = RoutedLLM(**scripts)
        return TeamAssistant(DomainRetriever(), self.llm, GUIDES)

    def seen(self, who):
        return [m for w, m in self.llm.log if w == who]

    async def test_second_agent_sees_the_first_report(self):
        a = self.build(asistan=[ai(job("hr")), ai(job("mail")), ai(text="bitti")],
                       hr=[ai(("get_leave_balance", {})), ai(text="tamam")], mail=[ai(("send_email", MAIL)), ai(text="tamam")])
        r = await a.handle("bakiyemi mail at")
        self.assertEqual([c.tool_name for c in r.calls], ["get_leave_balance", "send_email"])
        self.assertIn("12 gün", self.seen("mail")[0][1].content)
        self.assertIn("bakiyemi mail at", self.seen("mail")[0][1].content)
        self.assertIn("diğer istekler sana gelmedi", self.seen("mail")[0][1].content)

    async def test_each_prompt_holds_only_its_own_guide(self):
        a = self.build(asistan=[ai(job("hr"), job("office")), ai(text="bitti")], hr=[ai(text="n")], office=[ai(text="n")])
        await a.handle("m")
        self.assertNotIn("KILAVUZ", self.seen("asistan")[0][0].content)
        self.assertNotIn("KILAVUZ-office", self.seen("hr")[0][0].content)

    async def test_agent_gets_only_tools_of_its_domain(self):
        a = self.build(asistan=[ai(job("hr")), ai(text="bitti")], hr=[ai(("send_email", MAIL)), ai(text="n")])
        r = await a.handle("m")
        self.assertEqual((r.bound_tools, r.calls[0].status), (["get_leave_balance"], "rejected"))

    async def test_job_waiting_for_another_agent_starts_only_after_its_report(self):
        name, args = job("mail", "girildiğini bildir")
        waiting = (name, {**args, "waits_for": ["hr"]})
        a = self.build(asistan=[ai(job("hr"), waiting), ai(waiting), ai(text="bitti")],
                       hr=[ai(("get_leave_balance", {})), ai(text="n")], mail=[ai(("send_email", MAIL)), ai(text="n")])
        r = await a.handle("m")
        self.assertEqual([c.tool_name for c in r.calls], ["get_leave_balance", "send_email"])
        self.assertIn("Henüz verilmedi", self.seen("asistan")[1][-1].content)
        self.assertIn("12 gün", self.seen("mail")[0][1].content)

    async def test_agents_waiting_for_each_other_still_run(self):
        calls = [(n, {**x, "waits_for": [w]}) for (n, x), w in ((job("hr"), "office"), (job("office"), "hr"))]
        a = self.build(asistan=[ai(*calls), ai(text="bitti")], hr=[ai(text="n")], office=[ai(text="n")])
        await a.handle("m")
        self.assertEqual((len(self.seen("hr")), len(self.seen("office"))), (1, 1))

    async def test_same_write_runs_once_even_if_delegated_twice(self):
        a = self.build(asistan=[ai(job("mail"), job("mail")), ai(text="bitti")],
                       mail=[ai(("send_email", MAIL)), ai(text="n"), ai(("send_email", MAIL)), ai(text="n")])
        self.assertEqual([c.status for c in (await a.handle("m")).calls], ["ok", "duplicate"])

    async def test_question_and_failure_reach_the_assistant(self):
        ask = ("ask_user", {"tool_name": "send_email", "missing": ["adres"], "question": "Adres nedir?"})
        a = self.build(asistan=[ai(job("mail"), job("hr")), ai(text="bitti")], mail=[ai(ask), ai(text="n")],
                       hr=[ai(("get_leave_balance", {})), TimeoutError()])
        r = await a.handle("m")
        report = "\n".join(m.content for m in self.seen("asistan")[1][-2:])
        self.assertIn("Adres nedir?", report)
        self.assertIn("12 gün", report)            # kesilen ajanın yaptığı iş raporda kalır
        self.assertTrue(r.error)
        self.assertEqual(len(r.questions), 1)

    async def test_unreadable_call_is_asked_again_in_both_loops(self):
        a = self.build(asistan=[broken_call("delegate"), ai(job("hr")), ai(text="bitti")],
                       hr=[broken_call("get_leave_balance"), ai(("get_leave_balance", {})), ai(text="n")])
        c = Conversation()
        r = await a.handle("m", c)
        self.assertEqual(([x.status for x in r.calls], r.text), (["ok"], "bitti"))
        for who in ("asistan", "hr"):
            self.assertEqual(self.seen(who)[1][-1].content, UNREADABLE)
            self.assertNotEqual(self.seen(who)[2][-1].content, UNREADABLE)      # uyarı tek tur görünür
        self.assertNotIn(UNREADABLE, [m.content for m in c.turns[0]])

    async def test_interrupted_reply_tells_the_user_what_was_done(self):
        a = self.build(asistan=[ai(job("hr")), TimeoutError()], hr=[ai(("get_leave_balance", {})), ai(text="n")])
        r = await a.handle("m")
        self.assertTrue(r.error)
        self.assertIn("12 gün", r.text)

    async def test_round_limit_tells_the_user_what_was_done(self):
        a = self.build(asistan=[ai(job("hr"))] * MAX_ROUNDS, hr=[ai(("get_leave_balance", {})), *[ai(text="n")] * MAX_ROUNDS])
        self.assertIn("12 gün", (await a.handle("m")).text)

    async def test_next_turn_agent_sees_old_reports(self):
        a = self.build(asistan=[ai(job("hr")), ai(text="12 gün"), ai(job("mail")), ai(text="gitti")],
                       hr=[ai(("get_leave_balance", {})), ai(text="n")], mail=[ai(text="n")])
        c = Conversation()
        await a.handle("bakiyem?", c)
        await a.handle("bunu mail at", c)
        self.assertIn("get_leave_balance", self.seen("mail")[0][1].content)

    async def test_single_loop_adds_guides_of_bound_domains(self):
        llm = FakeLLM(ai(text="ok"))

        class Any4:
            async def retrieve(self, *_):
                return SimpleNamespace(tool_names=["send_email"])
        await Assistant(Any4(), llm, FakeLLM(ai(text='{"queries": ["mail"]}')), GUIDES).handle("m")
        self.assertIn("KILAVUZ-mail", llm.seen[0][0].content)
        self.assertNotIn("KILAVUZ-hr", llm.seen[0][0].content)

    def test_every_domain_has_a_guide(self):
        self.assertEqual(set(load_domain_prompts()), set(DOMAINS))


if __name__ == "__main__":
    unittest.main()
