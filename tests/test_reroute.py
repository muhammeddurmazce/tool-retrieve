"""
Alan dışı skor yönlendirmesi (AssistantOrchestrator.reroute_margin) birim testi.

LLM, embedding veya gateway gerektirmez: retriever ve ajanlar sahte nesnelerdir.
config.py yoksa sahte bir config modülü kullanılır.

    python -m unittest tests.test_reroute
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
from retriever import QueryResolution, ToolRetrievalResult, ToolSearchHit  # noqa: E402
from tools_pool import ALL_TOOLS, TOOL_DOMAINS  # noqa: E402

OWN_TOOL = "create_leave_request"          # hr
FOREIGN_TOOL = "get_annual_tax_certificate"  # finance


def _hit(tool: str, score: float) -> ToolSearchHit:
    return ToolSearchHit(tool_name=tool, domain=TOOL_DOMAINS[tool], score=score,
                         matched_text="", source="test")


class _Agent:
    def __init__(self, agent_id: str, domain: str):
        self.agent_id, self.domain, self.title = agent_id, domain, agent_id


class _Retriever:
    """Alan başına önceden belirlenmiş sonuç döndürür; çağrıları kaydeder."""

    def __init__(self, own_score: float, foreign_score: float, target_has_tool: bool = True):
        self.own_score, self.foreign_score = own_score, foreign_score
        self.target_has_tool = target_has_tool
        self.calls = []

    async def retrieve(self, instruction, queries=None, domain=None, cross_domain_fallback=True,
                       apply_min_score=True):
        self.calls.append(domain)
        if domain == "hr":
            own, foreign = _hit(OWN_TOOL, self.own_score), _hit(FOREIGN_TOOL, self.foreign_score)
            res = QueryResolution(query="q", hits=[own], searched_scope="hr",
                                  domain_top=own, global_top=foreign)
            return ToolRetrievalResult(tools=[ALL_TOOLS[OWN_TOOL]], hits=[own],
                                       resolutions=[res], requested_domain="hr")
        if domain == "finance" and self.target_has_tool:
            hit = _hit(FOREIGN_TOOL, self.foreign_score)
            res = QueryResolution(query="q", hits=[hit], searched_scope="finance",
                                  domain_top=hit, global_top=hit)
            return ToolRetrievalResult(tools=[ALL_TOOLS[FOREIGN_TOOL]], hits=[hit],
                                       resolutions=[res], requested_domain="finance")
        return ToolRetrievalResult(requested_domain=domain)


def _orch(retriever, margin=0.05):
    agents = {"hr_agent": _Agent("hr_agent", "hr"), "finance_agent": _Agent("finance_agent", "finance")}
    return AssistantOrchestrator(retriever=retriever, agents=agents, router_llm=object(),
                                 reroute_margin=margin)


def _task():
    return AgentTaskPlan(task_id="task_1", agent_id="hr_agent",
                         task_instruction="Bu yılki toplam vergi kesintisini göster.",
                         search_queries=["yıllık vergi kesintisi özeti"])


def _route(orch):
    return asyncio.run(orch._route_and_retrieve(_task()))


class RerouteTest(unittest.TestCase):
    def test_belirgin_farkla_alan_disi_one_gecerse_yonlendirir(self):
        agent, tools, notes, _ = _route(_orch(_Retriever(own_score=0.60, foreign_score=0.70)))
        self.assertEqual(agent.agent_id, "finance_agent")
        self.assertEqual([t.name for t in tools], [FOREIGN_TOOL])
        self.assertTrue(any("yönlendirildi" in n for n in notes))

    def test_esik_altindaki_farkta_kendi_alaninda_kalir(self):
        agent, tools, notes, _ = _route(_orch(_Retriever(own_score=0.60, foreign_score=0.63)))
        self.assertEqual(agent.agent_id, "hr_agent")
        self.assertEqual([t.name for t in tools], [OWN_TOOL])
        self.assertFalse(any("yönlendirildi" in n for n in notes))

    def test_tam_esikte_yonlendirir(self):
        agent, _tools, _notes, _ = _route(_orch(_Retriever(own_score=0.60, foreign_score=0.65)))
        self.assertEqual(agent.agent_id, "finance_agent")

    def test_kural_kapaliysa_kendi_alaninda_kalir(self):
        retriever = _Retriever(own_score=0.60, foreign_score=0.90)
        agent, tools, _notes, _ = _route(_orch(retriever, margin=None))
        self.assertEqual(agent.agent_id, "hr_agent")
        self.assertEqual([t.name for t in tools], [OWN_TOOL])
        self.assertEqual(retriever.calls, ["hr"])

    def test_hedef_alanda_arac_cikmazsa_kendi_alaninda_kalir(self):
        retriever = _Retriever(own_score=0.60, foreign_score=0.70, target_has_tool=False)
        agent, tools, _notes, _ = _route(_orch(retriever))
        self.assertEqual(agent.agent_id, "hr_agent")
        self.assertEqual([t.name for t in tools], [OWN_TOOL])
        self.assertEqual(retriever.calls, ["hr", "finance"])


if __name__ == "__main__":
    unittest.main()
