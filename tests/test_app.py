"""Web arayüzü (app.py), gerçek HTTP ile; model ve arama sahte:  python -m unittest discover -s tests"""
import json
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from test_agent import MAIL, ai                            # yolları ve sahte config'i de kurar
from test_team import GUIDES, DomainRetriever, RoutedLLM, job

from app import App, make_server  # noqa: E402
from team import TeamAssistant  # noqa: E402


def trace(state):
    """İz olayları: adım kimliği -> açılışı ve kapanışı birleşmiş adım."""
    steps = {}
    for e in state["events"]:
        steps.setdefault(e["id"], {}).update({k: v for k, v in e.items() if k != "t"})
    return steps


class AppTests(unittest.TestCase):
    def start(self, **scripts):
        self.llm = RoutedLLM(**scripts)
        self.app = App(lambda: TeamAssistant(DomainRetriever(), self.llm, GUIDES))
        server = make_server(self.app, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.app.loop.call_soon_threadsafe, self.app.loop.stop)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"

    def call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        try:
            with urlopen(Request(self.url + path, data=data), timeout=5) as r:
                return r.status, json.loads(r.read())
        except HTTPError as exc:
            with exc:
                return exc.code, json.loads(exc.read())

    def say(self, chat, text):
        run = self.call(f"/api/chats/{chat}/messages", {"text": text})[1]["run_id"]
        for _ in range(200):
            state = self.call(f"/api/runs/{run}?since=0")[1]
            if state["done"]:
                return state
            time.sleep(0.01)
        self.fail("mesaj bitmedi")

    def test_trace_reply_and_history(self):
        ask = ("ask_user", {"tool_name": "send_email", "missing": ["adres"], "question": "Adres nedir?"})
        self.start(asistan=[ai(job("hr", "bakiyeyi getir"), job("mail", "mail at")), ai(text="12 gün; adres?"), ai(job("mail")), ai(text="gitti")],
                   hr=[ai(("get_leave_balance", {})), ai(text="tamam")],
                   mail=[ai(ask), ai(text="adres yok"), ai(("send_email", MAIL)), ai(text="tamam")])
        chat = self.call("/api/chats", {})[1]["id"]
        first = self.say(chat, "bakiyemi mail at")
        self.assertEqual((first["reply"], first["questions"]), ("12 gün; adres?", 1))
        steps = trace(first)
        self.assertEqual([s["title"] for s in steps.values() if s["parent"] is None and s["kind"] == "model"], ["asistan", "asistan"])
        agents = {s["title"]: s for s in steps.values() if s["kind"] == "agent"}
        self.assertEqual(agents["hr"]["sent"]["work"], "bakiyeyi getir")
        inside = {a: [(s["kind"], s["title"]) for s in steps.values() if s["parent"] == agents[a]["id"]] for a in agents}
        self.assertEqual(inside["hr"], [("model", "ajan hr"), ("tool", "get_leave_balance"), ("model", "ajan hr")])     # aynı anda çalışan ajanlar karışmaz
        self.assertEqual(inside["mail"], [("model", "ajan mail"), ("tool", "ask_user"), ("model", "ajan mail")])
        tool = next(s for s in steps.values() if s["title"] == "get_leave_balance")
        self.assertEqual((tool["received"]["status"], "12 gün" in tool["received"]["output"]), ("ok", True))
        self.assertIn("12 gün", agents["hr"]["received"]["report"])
        model = next(s for s in steps.values() if s["title"] == "ajan hr")
        self.assertIn("KILAVUZ-hr", model["sent"]["messages"][0]["content"])
        self.assertEqual([t["name"] for t in model["sent"]["tools"]], ["get_leave_balance", "find_tools", "ask_user"])
        self.assertEqual(model["received"]["tool_calls"], [{"name": "get_leave_balance", "args": {}}])
        second = trace(self.say(chat, "a@sirket.com"))
        self.assertIn("send_email", [s["title"] for s in second.values()])
        self.assertEqual(len(self.app.chats[chat].conversation.turns), 2)

    def test_model_error_is_shown(self):
        self.start(asistan=[TimeoutError("yanıt yok")])
        state = self.say(self.call("/api/chats", {})[1]["id"], "m")
        self.assertIn("TimeoutError", state["error"])
        self.assertIn("TimeoutError", next(iter(trace(state).values()))["received"]["error"])
        self.assertIn("yarıda kesildi", state["reply"])

    def test_bad_requests_and_new_chat(self):
        self.start()
        first = self.call("/api/chats", {})[1]["id"]
        second = self.call("/api/chats", {"previous": first})[1]["id"]
        self.assertEqual(list(self.app.chats), [second])
        self.app.chats[second].busy = True
        codes = [self.call(path, body)[0] for path, body in (
            (f"/api/chats/{second}/messages", {"text": "m"}), (f"/api/chats/{first}/messages", {"text": "m"}),
            (f"/api/chats/{second}/messages", {"text": " "}), ("/api/chats", []), ("/api/runs/yok", None))]
        self.assertEqual(codes, [409, 404, 400, 400, 404])


if __name__ == "__main__":
    unittest.main()
