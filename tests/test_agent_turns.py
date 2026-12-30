"""
Ajanın tur sonu kuralı: başarılı bir yazmadan sonra ajana yeni yanıt hakkı verilmez.
Aynı işin birden fazla kaydı bu yüzden aynı yanıtta istenmelidir (ajan promptu kural 10).
LLM, embedding veya gateway gerektirmez.

    python -m unittest tests.test_agent_turns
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

from specialized_agent import ask_user_for_missing_info, build_agent_registry  # noqa: E402
from retriever import QueryResolution, ToolRetrievalResult  # noqa: E402
from tools_pool import ALL_TOOLS  # noqa: E402


class _ToolLLM:
    """Sırayla verilen araç çağrısı listelerini döner; boş liste düz metin yanıtıdır."""

    def __init__(self, *turns):
        self.turns, self.calls = list(turns), 0

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, _messages):
        self.calls += 1
        calls = self.turns.pop(0) if self.turns else []
        return AIMessage(content="" if calls else "bitti", tool_calls=[
            {"name": n, "args": a, "id": f"c{self.calls}_{i}"} for i, (n, a) in enumerate(calls)])


DAY1, DAY2 = ("request_remote_work", {"date": "2027-01-04"}), ("request_remote_work", {"date": "2027-01-05"})


def _run(llm):
    agent = build_agent_registry(llm)["hr_agent"]
    return asyncio.run(agent.run(task_id="t", task_instruction="İki gün evden çalışma talebi gir.",
                                 search_queries=["evden çalışma"], tools=[ALL_TOOLS["request_remote_work"]],
                                 primary_tools={"request_remote_work"}))


class WriteTurnTests(unittest.TestCase):
    def test_writes_in_one_reply_all_run(self):
        res = _run(_ToolLLM([DAY1, DAY2]))
        self.assertTrue(res.success)
        self.assertEqual([r.args["date"] for r in res.execution_records if r.success], ["2027-01-04", "2027-01-05"])

    def test_second_reply_is_not_given_after_a_write(self):
        # Kodun bilinen davranışı: ikinci gün sonraki yanıtta istenirse yapılmaz.
        llm = _ToolLLM([DAY1], [DAY2])
        res = _run(llm)
        self.assertEqual(llm.calls, 1)
        self.assertEqual([r.args["date"] for r in res.execution_records if r.success], ["2027-01-04"])

    def test_prompt_tells_agent_to_batch(self):
        prompt = build_agent_registry(_ToolLLM())["hr_agent"]._system_prompt(["request_remote_work"], False)
        self.assertIn("hepsini AYNI yanıtta ayrı araç çağrıları olarak yap", prompt)

    def test_missing_year_is_not_missing_info(self):
        # Yılı söylenmemiş tarih yazma araçlarında da sorulmaz; gün veya ay eksikse sorulur.
        prompt = build_agent_registry(_ToolLLM())["hr_agent"]._system_prompt(["request_remote_work"], False)
        self.assertIn("eksik bilgi DEĞİLDİR", prompt)
        self.assertIn("Gün veya ay eksikse sor", prompt)
        self.assertIn("yalnızca yılı söylenmemiş tarihler", ask_user_for_missing_info.description)


class _FakeRetriever:
    """Ek aramaya verilen sırayla araç döner."""

    def __init__(self, *names):
        self.names = list(names)

    async def retrieve(self, need, queries, **_kwargs):
        return ToolRetrievalResult(tools=[ALL_TOOLS[n] for n in self.names],
                                   resolutions=[QueryResolution(query=need, candidates=self.names)])


POLICY = ("get_hr_policy_document", {"topic": "uzaktan çalışma"})
SEARCH = ("search_emails", {"query": "Mehmet"})
FORWARD = ("forward_email", {"email_id": "MSG-1", "recipient": "ahmet@sirket.com"})


def search(need, **kwargs):
    return "search_additional_tools", {"need": need, **kwargs}


class ExtraSearchTurnTests(unittest.TestCase):
    """Ajanın kendi aramasıyla bulduğu okuma aracı, işin kendisiyse işi bitirir; ön adımsa bitirmez."""

    def run_agent(self, llm, agent, bound, found):
        return asyncio.run(build_agent_registry(llm)[agent].run(
            task_id="t", task_instruction="Görev.", search_queries=[], retriever=_FakeRetriever(*found),
            tools=[ALL_TOOLS[n] for n in bound], primary_tools=set(bound[:1]), partial_results=True))

    def test_found_read_that_is_the_job_ends_it(self):
        llm = _ToolLLM([search("İK politikası sorgulama")], [POLICY], [("no_suitable_tool", {"reason": "bitti"})])
        res = self.run_agent(llm, "hr_agent", ["request_remote_work"], ["get_hr_policy_document"])
        self.assertEqual((llm.calls, res.success, res.abstentions), (2, True, []))

    def test_already_bound_tool_ranked_first_does_not_hide_the_found_one(self):
        # Ajan bağlı araçların işi yapmadığını söyleyerek arıyor: aranan, yeni bağlananların ilkidir.
        llm = _ToolLLM([search("uzaktan çalışma politikası")], [POLICY], [POLICY])
        res = self.run_agent(llm, "hr_agent", ["request_remote_work"],
                             ["request_remote_work", "get_hr_policy_document", "report_sick_leave"])
        self.assertEqual((llm.calls, res.success), (2, True))

    def test_found_read_that_is_a_preliminary_step_does_not_end_the_job(self):
        llm = _ToolLLM([search("e-posta arama", preliminary=True)], [SEARCH], [FORWARD])
        res = self.run_agent(llm, "mail_agent", ["forward_email"], ["search_emails"])
        self.assertEqual((llm.calls, res.successful_tools), (3, ["search_emails", "forward_email"]))

    def test_preliminary_read_alone_is_not_success(self):
        for last, code in (([("no_suitable_tool", {"reason": "yok"})], "NO_SUITABLE_TOOL"), ([], "NO_TOOL_EXECUTED")):
            llm = _ToolLLM([search("e-posta arama", preliminary=True)], [SEARCH], last)
            res = self.run_agent(llm, "mail_agent", ["forward_email"], ["search_emails"])
            self.assertEqual((res.success, res.error_code), (False, code))

    def test_lower_ranked_found_read_does_not_end_the_job(self):
        llm = _ToolLLM([search("e-posta iletme")], [SEARCH], [FORWARD])
        res = self.run_agent(llm, "mail_agent", ["send_email"], ["forward_email", "search_emails"])
        self.assertEqual((llm.calls, res.successful_tools), (3, ["search_emails", "forward_email"]))


if __name__ == "__main__":
    unittest.main()
