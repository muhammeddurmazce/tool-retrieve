"""Asistan döngüsü (agent.py); model ve arama sahte, sunucu gerekmez:  python -m unittest discover -s tests"""
import asyncio
import json
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    import config  # noqa: F401
except ImportError:
    sys.modules["config"] = types.SimpleNamespace(get_router_llm=None, get_main_llm=None, get_embeddings=None)

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402

from agent import MAX_HISTORY, MAX_TOOLS, UNREADABLE, Assistant, Conversation  # noqa: E402
from retriever import DEFAULT_AGENT_TOP_K  # noqa: E402
from tools_pool import ALL_TOOLS  # noqa: E402

MAIL = {"recipient": "a@sirket.com", "subject": "s", "body": "b"}


def ai(*calls, text=""):
    return AIMessage(text, tool_calls=[{"name": n, "args": a, "id": f"c{i}"} for i, (n, a) in enumerate(calls)])


def broken_call(name):
    """Argümanları geçerli JSON olmayan, bu yüzden çalıştırılamayan çağrı."""
    return AIMessage("", invalid_tool_calls=[{"name": name, "args": "{bozuk", "id": "b", "error": "json"}])


class FakeLLM:
    """Sıradaki yanıtı verir; istisna verilirse fırlatır. Bağlanan araçları ve gördüğü mesajları saklar."""
    def __init__(self, *replies):
        self.replies, self.bound, self.seen = list(replies), [], []

    def bind_tools(self, tools):
        self.bound.append([t.name for t in tools])
        return self

    async def ainvoke(self, messages):
        self.seen.append(list(messages))
        out = self.replies.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


class FakeRetriever:
    def __init__(self, tools):
        self.tools, self.asked = tools, []

    async def retrieve(self, _task, queries):
        self.asked.append(queries)
        return SimpleNamespace(tool_names=[n for q in queries for n in self.tools.get(q, [])])


class AgentTests(unittest.IsolatedAsyncioTestCase):
    def build(self, *replies, tools=None, queries=("mail",)):
        search = FakeLLM(*[AIMessage(json.dumps({"queries": list(queries)}))] * 9)
        self.llm = FakeLLM(*replies)
        self.retriever = FakeRetriever(tools or {"mail": ["send_email"]})
        return Assistant(self.retriever, self.llm, search)

    async def test_only_found_tools_are_bound(self):
        await self.build(ai(text="tamam")).handle("m")
        self.assertEqual(self.llm.bound, [["send_email", "find_tools", "ask_user"]])

    def test_tool_limit_fits_a_message_with_many_requests(self):
        # Sınır 10 iken altı istekli mesajda gereken araç dışarıda kalıyordu.
        self.assertGreaterEqual(MAX_TOOLS, 10 * DEFAULT_AGENT_TOP_K)

    async def test_write_and_question_in_one_reply(self):
        a = self.build(ai(("ask_user", {"tool_name": "send_email", "missing": ["adres"], "question": "?"}), ("send_email", MAIL)),
                       ai(text="biri gitti, diğerinin adresi?"))
        r = await a.handle("m")
        self.assertEqual([c.status for c in r.calls], ["ok"])
        self.assertEqual(len(r.questions), 1)

    async def test_independent_read_and_write_in_one_reply_both_run(self):
        # Yazma bekletilirse model onu yeniden çağırmayabiliyor ve iş sessizce kayboluyordu.
        a = self.build(ai(("get_leave_balance", {}), ("send_email", MAIL)), ai(text="ikisi de oldu"),
                       tools={"mail": ["send_email", "get_leave_balance"]})
        self.assertEqual([c.status for c in (await a.handle("m")).calls], ["ok", "ok"])

    async def test_same_write_runs_once_per_message(self):
        a = self.build(ai(("send_email", MAIL), ("send_email", MAIL)), ai(text="ok"), ai(("send_email", MAIL)), ai(text="ok"))
        c = Conversation()
        self.assertEqual([x.status for x in (await a.handle("m", c)).calls], ["ok", "duplicate"])
        self.assertEqual([x.status for x in (await a.handle("aynısını yine gönder", c)).calls], ["ok"])

    async def test_bad_address_and_unbound_tool_do_not_run(self):
        a = self.build(ai(("send_email", {**MAIL, "recipient": "Ad Soyad"}), ("create_leave_request", {})), ai(text="?"))
        self.assertEqual([c.status for c in (await a.handle("m")).calls], ["invalid_address", "rejected"])

    async def test_find_tools_binds_the_missing_tool(self):
        a = self.build(ai(("find_tools", {"need": "menü"})), ai(text="ok"),
                       tools={"mail": ["send_email"], "menü": ["get_cafeteria_menu"]})
        await a.handle("m")
        self.assertIn("get_cafeteria_menu", self.llm.bound[1])

    async def test_tool_error_is_returned_to_the_model(self):
        async def broken(**_):
            raise RuntimeError("sunucu")
        tool = ALL_TOOLS["send_email"].model_copy(update={"func": None, "coroutine": broken})
        with mock.patch.dict(ALL_TOOLS, {"send_email": tool}):
            r = await self.build(ai(("send_email", MAIL)), ai(text="gitmedi")).handle("m")
        self.assertEqual((r.calls[0].status, r.text), ("tool_failed", "gitmedi"))
        self.assertIn("sunucu", self.llm.seen[1][-1].content)

    async def test_tool_that_never_answers_does_not_lock_the_loop(self):
        async def stuck(**_):
            await asyncio.sleep(30)
        tool = ALL_TOOLS["send_email"].model_copy(update={"func": None, "coroutine": stuck})
        with mock.patch.dict(ALL_TOOLS, {"send_email": tool}), mock.patch("agent.TOOL_TIMEOUT", 0.05):
            r = await asyncio.wait_for(self.build(ai(("send_email", MAIL)), ai(text="belirsiz")).handle("m"), 5)
        self.assertEqual((r.calls[0].status, r.text), ("tool_failed", "belirsiz"))
        self.assertIn("bilinmiyor", self.llm.seen[1][-1].content)

    async def test_empty_reply_is_asked_again(self):
        self.assertEqual((await self.build(ai(text=""), ai(text="tamam")).handle("m")).text, "tamam")

    async def test_valid_call_beside_an_unreadable_one_still_runs(self):
        mixed = broken_call("get_leave_balance")
        mixed.tool_calls = ai(("send_email", MAIL)).tool_calls
        r = await self.build(mixed, ai(text="gitti")).handle("m")
        self.assertEqual([c.status for c in r.calls], ["ok"])
        self.assertEqual(self.llm.seen[1][-1].content, UNREADABLE)

    async def test_interrupted_reply_lists_done_failed_and_asked(self):
        ask = ("ask_user", {"tool_name": "x", "missing": ["saat"], "question": "Saat kaç?"})
        r = await self.build(ai(("send_email", MAIL), ask), TimeoutError()).handle("m")
        self.assertIn(r.calls[0].output, r.text)
        self.assertIn("Saat kaç?", r.text)
        r = await self.build(TimeoutError()).handle("m")
        self.assertIn("Hiçbir işlem yapılmadı", r.text)

    async def test_history_keeps_calls_and_their_tools(self):
        a = self.build(ai(("send_email", MAIL)), ai(text="gitti"), ai(text="rica ederim"), tools={"mail": ["send_email"]})
        c = Conversation()
        await a.handle("m", c)
        self.retriever.tools = {}
        await a.handle("sağ ol", c)
        self.assertIn("send_email", self.llm.bound[-1])
        self.assertTrue(any(isinstance(m, ToolMessage) for m in self.llm.seen[-1]))

    async def test_interrupted_turn_keeps_finished_writes(self):
        a = self.build(ai(("send_email", MAIL)), TimeoutError(), ai(text="zaten gitti"))
        c = Conversation()
        r = await a.handle("m", c)
        self.assertTrue(r.error)
        self.assertEqual(r.calls[0].status, "ok")
        await a.handle("oldu mu?", c)
        self.assertTrue(any(isinstance(m, ToolMessage) for m in self.llm.seen[-1]))

    async def test_history_is_limited(self):
        n = MAX_HISTORY + 2
        a, c = self.build(*[ai(text=f"y{i}") for i in range(n)]), Conversation()
        for i in range(n):
            await a.handle(f"m{i}", c)
        self.assertEqual(self.llm.seen[-1][1].content, "m1")


if __name__ == "__main__":
    unittest.main()
