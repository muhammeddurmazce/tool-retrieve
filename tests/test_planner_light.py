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

from assistant import AgentTaskPlan, AssistantOrchestrator  # noqa: E402


class _PromptLLM:
    """Gelen prompt'ları saklar, sıradaki yanıtı döner."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)
        return types.SimpleNamespace(content=self.replies.pop(0))


def _orch(llm=None, **kw):
    return AssistantOrchestrator(retriever=object(), agents={}, router_llm=llm or _PromptLLM(), **kw)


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


if __name__ == "__main__":
    unittest.main()
