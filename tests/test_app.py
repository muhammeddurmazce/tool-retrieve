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

    def test_reply_jobs_and_history(self):
        ask = ("ask_user", {"tool_name": "send_email", "missing": ["adres"], "question": "Adres nedir?"})
        self.start(asistan=[ai(job("hr", "bakiyeyi getir"), job("mail", "mail at")), ai(text="12 gün; adres?"), ai(job("mail")), ai(text="gitti")],
                   hr=[ai(("get_leave_balance", {})), ai(text="tamam")],
                   mail=[ai(ask), ai(text="adres yok"), ai(("send_email", MAIL)), ai(text="tamam")])
        chat = self.call("/api/chats", {})[1]["id"]
        first = self.say(chat, "bakiyemi mail at")
        jobs = {j["agent"]: j for j in first["details"]["jobs"]}
        self.assertEqual((first["reply"], first["details"]["questions"]), ("12 gün; adres?", 1))
        self.assertEqual((jobs["hr"]["work"], jobs["hr"]["queries"], jobs["hr"]["calls"][0]["status"]), ("bakiyeyi getir", ["x"], "ok"))
        self.assertEqual((jobs["mail"]["calls"], jobs["mail"]["questions"]), ([], ["Adres nedir?"]))
        self.assertEqual(self.say(chat, "a@sirket.com")["details"]["jobs"][0]["calls"][0]["tool"], "send_email")
        self.assertEqual(len(self.app.chats[chat].conversation.turns), 2)

    def test_model_error_is_shown(self):
        self.start(asistan=[TimeoutError("yanıt yok")])
        state = self.say(self.call("/api/chats", {})[1]["id"], "m")
        self.assertIn("TimeoutError", state["details"]["error"])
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
