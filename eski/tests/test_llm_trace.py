"""
LLM çıktı izi (llm_trace) birim testi. LLM veya ağ gerektirmez.

    python -m unittest tests.test_llm_trace
"""
import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:  # gerçek config varsa onu kullan; yoksa çağrılmayacak sahte fonksiyonlar
    import config  # noqa: F401
except ImportError:
    _cfg = types.ModuleType("config")

    def _unused(*_a, **_k):
        raise RuntimeError("Bu testte LLM/embedding çağrılmamalı")

    _cfg.get_router_llm = _cfg.get_main_llm = _cfg.get_embeddings = _unused
    sys.modules["config"] = _cfg

import llm_trace  # noqa: E402
import run_log  # noqa: E402
from assistant import AssistantOrchestrator, PlanningError  # noqa: E402

LONG = "<think>uzun düşünme</think>\n" + "x" * 5000 + " SON"


class _LLM:
    def __init__(self, reply="", delay=0.0, **attrs):
        self.reply, self.delay, self.attrs = reply, delay, attrs

    async def ainvoke(self, _payload):
        await asyncio.sleep(self.delay)
        return types.SimpleNamespace(content=self.reply, **self.attrs)


class TraceTests(unittest.TestCase):
    def tearDown(self):
        llm_trace.setup(None)

    def _report(self, calls, failed, **kw):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            llm_trace.report("öğe", calls, failed, **kw)
        return out.getvalue()

    def test_parallel_calls_are_captured_in_full(self):
        async def main():
            await asyncio.gather(llm_trace.call("a", _LLM(LONG), "p", 5), llm_trace.call("b", _LLM("kısa"), "p", 5))

        with llm_trace.capture() as calls:
            asyncio.run(main())
        self.assertEqual({c.step for c in calls}, {"a", "b"})
        text = self._report(calls, failed=True)
        self.assertIn("uzun düşünme", text)
        self.assertIn("x" * 5000 + " SON", text)
        self.assertEqual(self._report(calls, failed=False), "")
        llm_trace.setup("hepsi")
        self.assertIn("SON", self._report(calls, failed=False))
        llm_trace.setup(None, heldout=True)
        self.assertEqual(self._report(calls, failed=True), "")

    def test_timeout_tool_calls_and_cut_output_are_shown(self):
        with llm_trace.capture() as calls:
            with self.assertRaises(asyncio.TimeoutError):
                asyncio.run(llm_trace.call("a", _LLM(delay=1), "p", 0.01))
            asyncio.run(llm_trace.call("b", _LLM(
                "", tool_calls=[{"name": "send_email", "args": {"konu": "ç"}}],
                response_metadata={"finish_reason": "length"}), "p", 5))
        text = self._report(calls, failed=True)
        self.assertIn("yanıt alınamadı: TimeoutError", text)
        self.assertIn('araç çağrısı: send_email {"konu": "ç"}', text)
        self.assertIn("ÇIKTI KESİLMİŞ", text)

    def test_unparseable_planner_output_is_kept(self):
        orch = AssistantOrchestrator(retriever=object(), agents={}, router_llm=_LLM("bozuk { json"), planner_retries=1)
        with llm_trace.capture() as calls, self.assertRaises(PlanningError):
            asyncio.run(orch._plan_tasks("mesaj"))
        self.assertEqual([(c.step, c.output) for c in calls], [("planlayıcı", "bozuk { json")] * 2)
        self.assertIn("JSON ayrıştırılamadı", calls[0].problem)

    def test_file_has_all_calls_and_prompt_only_for_failures(self):
        async def main():
            for failed in (True, False):
                with llm_trace.capture() as calls:
                    await llm_trace.call("a", _LLM("çıktı http://10.0.0.5/v1"), "istem", 5)
                llm_trace.report("öğe", calls, failed)
            return 0

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"EVAL_RUNS_DIR": tmp}), \
                contextlib.redirect_stdout(io.StringIO()):
            run_log.run_saved("eval_x.py", main)
            text = next(Path(tmp).glob(f"*/{llm_trace.CALLS_FILE}")).read_text(encoding="utf-8")
        rows = [json.loads(line) for line in text.splitlines()]
        self.assertEqual([r.get("prompt") for r in rows], ["istem", None])
        self.assertNotIn("10.0.0.5", text)

    def test_live_mode_prints_without_capture(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"LLM_TRACE": "1"}), contextlib.redirect_stdout(out):
            asyncio.run(llm_trace.call("a", _LLM("canlı"), "p", 5))
        self.assertIn("canlı", out.getvalue())


if __name__ == "__main__":
    unittest.main()
