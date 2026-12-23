"""
Eval çalıştırma kaydı (run_log) birim testi. LLM veya ağ gerektirmez.

    python -m unittest tests.test_run_log
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_log  # noqa: E402


class RunLogTests(unittest.TestCase):
    def _run(self, main, folder):
        screen = io.StringIO()
        with mock.patch.dict(os.environ, {"EVAL_RUNS_DIR": folder}), \
                mock.patch.object(sys, "argv", ["eval_x.py", "--repeat", "3"]), \
                contextlib.redirect_stdout(screen):
            try:
                return run_log.run_saved("eval_x.py", main), screen.getvalue()
            finally:
                self.assertIs(sys.stdout, screen)      # akış geri verildi

    def test_output_meta_and_index_are_saved(self):
        async def main():
            print("sonuç satırı")
            print("hata: http://10.0.0.5:8000/v1 yanıt vermedi")
            run_log.note(profile="yeni", summary={"toplam": "3/3"})
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            code, screen = self._run(main, tmp)
            self.assertEqual(code, 0)
            self.assertIn("sonuç satırı", screen)
            folder = next(p for p in Path(tmp).iterdir() if p.is_dir())
            self.assertTrue(folder.name.endswith("_eval_x_yeni"))
            saved = (folder / "output.txt").read_text(encoding="utf-8")
            self.assertIn("sonuç satırı", saved)
            self.assertNotIn("10.0.0.5", saved)        # iç adres kayda girmez
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual((meta["command"], meta["status"]), ("python eval_x.py --repeat 3", "tamamlandı"))
            self.assertIn("toplam: 3/3", (Path(tmp) / "INDEX.md").read_text(encoding="utf-8"))

    def test_interrupted_run_is_kept(self):
        async def main():
            print("ilk satır")
            raise RuntimeError("koptu")

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                self._run(main, tmp)
            folder = next(p for p in Path(tmp).iterdir() if p.is_dir())
            self.assertIn("ilk satır", (folder / "output.txt").read_text(encoding="utf-8"))
            self.assertIn("RuntimeError", json.loads((folder / "meta.json").read_text(encoding="utf-8"))["status"])

    def test_rejected_arguments_leave_nothing(self):
        async def main():
            return 2

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._run(main, tmp)[0], 2)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_unencodable_character_does_not_crash(self):
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="cp1254")
        run_log.safe_write(stream, "ğ │ 🙂")
        stream.flush()
        self.assertEqual(raw.getvalue().decode("cp1254"), "ğ ? ?")

    def test_off_disables_saving(self):
        async def main():
            return 0

        self.assertEqual(self._run(main, "off")[0], 0)


if __name__ == "__main__":
    unittest.main()
