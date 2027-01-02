"""Araç araması (retriever.py) sahte embedding'le:  python -m unittest discover -s tests"""
import re
import unittest
import zlib

from test_agent import MAX_TOOLS                           # yolları ve sahte config'i de kurar

import flow_trace  # noqa: E402
from retriever import DEFAULT_AGENT_TOP_K, DomainToolRetriever  # noqa: E402
from tools_pool import TOOL_DOMAINS  # noqa: E402


class WordEmbeddings:
    """Ortak kelime köklerini sayan embedding."""
    def vector(self, text):
        out = [1e-6] * 512
        for word in re.findall(r"\w+", text.casefold()):
            out[zlib.crc32(word[:5].encode()) % 512] += 1
        return out

    def embed_documents(self, texts):
        return [self.vector(t) for t in texts]

    async def aembed_query(self, text):
        return self.vector(text.split("Query: ")[-1])


class RetrieverTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.retriever = DomainToolRetriever(max_selected_tools=MAX_TOOLS, embeddings=WordEmbeddings(), cache_dir=None)

    async def test_domain_search_returns_top_tools_of_that_domain_only(self):
        found = await self.retriever.retrieve("iş", ["e-posta gönder"], domain="mail")
        self.assertEqual(len(found.tool_names), DEFAULT_AGENT_TOP_K)
        self.assertEqual({TOOL_DOMAINS[n] for n in found.tool_names}, {"mail"})

    async def test_global_search_drops_weak_matches(self):
        self.assertEqual((await self.retriever.retrieve("iş", ["zzzz qqqq"])).tool_names, [])

    async def test_empty_and_repeated_queries(self):
        found = await self.retriever.retrieve("yedek iş", ["Menü", " ", "menü"], domain="office")
        self.assertEqual(list(found.query_candidates), ["Menü"])
        self.assertEqual(list((await self.retriever.retrieve("yedek iş", ["", " "], domain="office")).query_candidates), ["yedek iş"])

    async def test_trace_shows_the_embedded_text_and_the_scores(self):
        events = []
        flow_trace.listen(events.append)
        found = await self.retriever.retrieve("iş", ["yemek menüsü"], domain="office")
        self.assertIn("Query: yemek menüsü", events[0]["sent"]["embedding_texts"][0])
        self.assertEqual(events[1]["received"]["bound"], found.tool_names)
        self.assertEqual([h["tool"] for h in events[1]["received"]["candidates"]["yemek menüsü"]], found.tool_names)


if __name__ == "__main__":
    unittest.main()
