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


if __name__ == "__main__":
    unittest.main()
