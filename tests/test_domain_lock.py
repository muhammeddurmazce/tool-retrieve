"""
Alan kilidi: planlayıcının seçtiği ajan kendi alanında aranır ve istek o ajanda kalır
(AssistantOrchestrator.domain_fallback=False, varsayılan). Eski davranış (domain_fallback=True)
seçenek olarak durur.

LLM, embedding veya gateway gerektirmez: retriever ve ajanlar sahte nesnelerdir.

    python -m unittest tests.test_domain_lock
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
from retriever import DomainToolRetriever, ToolRetrievalResult, ToolSearchHit  # noqa: E402
from tools_pool import ALL_TOOLS, TOOL_DOMAINS  # noqa: E402

MAIL_TOOL = next(n for n, d in TOOL_DOMAINS.items() if d == "mail")
HR_TOOL = "create_leave_request"   # hr


def _hit(tool: str, score: float) -> ToolSearchHit:
    return ToolSearchHit(tool_name=tool, domain=TOOL_DOMAINS[tool], score=score,
                         matched_text="", source="test")


class SearchOneTest(unittest.TestCase):
    """Retriever: alanında aday varken başka alanın daha yüksek skorlu adayına geçiş."""

    def _retriever(self, domain_hits, global_hits):
        r = object.__new__(DomainToolRetriever)   # embedding yüklemeden
        r.cross_domain_margin = 0.10
        r.score_tools = lambda _v, _q, domain=None: domain_hits if domain else global_hits
        r.select_candidates = lambda hits: list(hits)
        return r

    def test_varsayilan_eski_davranis_globale_gecer(self):
        r = self._retriever([_hit(MAIL_TOOL, 0.60)], [_hit(HR_TOOL, 0.75), _hit(MAIL_TOOL, 0.60)])
        res = r._search_one(None, "q", "mail")
        self.assertTrue(res.used_global_fallback)
        self.assertEqual(res.hits[0].tool_name, HR_TOOL)

    def test_kapaliyken_alan_adaylari_kalir(self):
        r = self._retriever([_hit(MAIL_TOOL, 0.60)], [_hit(HR_TOOL, 0.75), _hit(MAIL_TOOL, 0.60)])
        res = r._search_one(None, "q", "mail", cross_domain_fallback=False)
        self.assertFalse(res.used_global_fallback)
        self.assertEqual([h.tool_name for h in res.hits], [MAIL_TOOL])
        # skor yönlendirmesi için üst adaylar yine kaydedilir
        self.assertEqual(res.global_top.tool_name, HR_TOOL)

    def test_alaninda_hic_aday_yoksa_global_sonuc_doner(self):
        r = self._retriever([], [_hit(HR_TOOL, 0.75)])
        res = r._search_one(None, "q", "mail", cross_domain_fallback=False)
        self.assertTrue(res.used_global_fallback)
        self.assertEqual([h.tool_name for h in res.hits], [HR_TOOL])


class MinScoreTest(unittest.TestCase):
    """Alan verilince eşik uygulanmayabilir; kesme (agent_top_k) ve global eşik korunur."""

    def _retriever(self, mode="agent"):
        r = object.__new__(DomainToolRetriever)
        r.selection_mode, r.min_score, r.agent_top_k = mode, 0.55, 4
        r.use_hybrid, r.score_margin, r.k_per_subquery, r.cross_domain_margin = False, 0.10, 5, 0.10
        mail = [_hit(n, 0.50 - i / 100) for i, n in enumerate(
            [n for n, d in TOOL_DOMAINS.items() if d == "mail"][:6])]
        r.score_tools = lambda _v, _q, domain=None: mail if domain else [_hit(HR_TOOL, 0.75)] + mail
        return r

    def test_esik_kapaliyken_ilk_dort_aday(self):
        res = self._retriever()._search_one(None, "q", "mail", False, apply_min_score=False)
        self.assertEqual(len(res.hits), 4)
        self.assertEqual({h.domain for h in res.hits}, {"mail"})
        self.assertFalse(res.used_global_fallback)

    def test_esik_acikken_eski_davranis(self):
        res = self._retriever()._search_one(None, "q", "mail", False)
        self.assertEqual([h.tool_name for h in res.hits], [HR_TOOL])

    def test_global_aramada_ve_reranker_modunda_esik_kalir(self):
        res = self._retriever()._search_one(None, "q", None, False, apply_min_score=False)
        self.assertEqual([h.tool_name for h in res.hits], [HR_TOOL])
        res = self._retriever("reranker")._search_one(None, "q", "mail", False, apply_min_score=False)
        self.assertEqual([h.tool_name for h in res.hits], [HR_TOOL])


class _Agent:
    def __init__(self, agent_id: str, domain: str):
        self.agent_id, self.domain, self.title = agent_id, domain, agent_id


class _Retriever:
    """Mail alanında aday yok (global yedek İK aracı döner); çağrı seçeneklerini kaydeder."""

    def __init__(self):
        self.calls = []

    async def retrieve(self, instruction, queries=None, domain=None, cross_domain_fallback=True,
                       apply_min_score=True):
        self.calls.append((domain, cross_domain_fallback))
        if domain == "hr":
            return ToolRetrievalResult(tools=[ALL_TOOLS[HR_TOOL]], hits=[_hit(HR_TOOL, 0.75)],
                                       requested_domain="hr")
        return ToolRetrievalResult(tools=[ALL_TOOLS[HR_TOOL]], hits=[_hit(HR_TOOL, 0.75)],
                                   requested_domain=domain)


def _orch(retriever, **kw):
    agents = {"mail_agent": _Agent("mail_agent", "mail"), "hr_agent": _Agent("hr_agent", "hr")}
    return AssistantOrchestrator(retriever=retriever, agents=agents, router_llm=object(), **kw)


def _route(orch):
    task = AgentTaskPlan(task_id="task_1", agent_id="mail_agent",
                         task_instruction="Ekibe erteleme bildirimi gönder.",
                         search_queries=["ekibe bildirim e-postası gönder"])
    return asyncio.run(orch._route_and_retrieve(task))


class RouteTest(unittest.TestCase):
    def test_varsayilan_istek_ajanda_kalir_arac_baglanmaz(self):
        retriever = _Retriever()
        orch = _orch(retriever)
        self.assertFalse(orch.domain_fallback)
        agent, tools, notes, _ = _route(orch)
        self.assertEqual(agent.agent_id, "mail_agent")
        self.assertEqual(tools, [])
        self.assertFalse(any("yönlendirildi" in n for n in notes))
        self.assertTrue(any("alan dışı adaylar bağlanmadı" in n for n in notes))
        self.assertEqual(retriever.calls, [("mail", False)])

    def test_secenek_acikken_eski_tasima(self):
        retriever = _Retriever()
        agent, tools, notes, _ = _route(_orch(retriever, domain_fallback=True))
        self.assertEqual(agent.agent_id, "hr_agent")
        self.assertEqual([t.name for t in tools], [HR_TOOL])
        self.assertTrue(any("yönlendirildi" in n for n in notes))
        self.assertEqual(retriever.calls, [("mail", True)])


if __name__ == "__main__":
    unittest.main()
