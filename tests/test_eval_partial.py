"""
eval_partial'ın mail denetimi: denetçi LLM'in "yapildi" kararı metinde dayanağı yoksa sayılmaz.
LLM, embedding veya gateway gerektirmez.

    python -m unittest tests.test_eval_partial
"""
import os
import sys
import types
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "evals")]

try:  # gerçek config varsa onu kullan; yoksa çağrılmayacak sahte fonksiyonlar
    import config  # noqa: F401
except ImportError:
    _cfg = types.ModuleType("config")

    def _unused(*_a, **_k):
        raise RuntimeError("Bu testte LLM/embedding çağrılmamalı")

    _cfg.get_router_llm = _cfg.get_main_llm = _cfg.get_embeddings = _unused
    sys.modules["config"] = _cfg

from eval_partial import supported_claims  # noqa: E402

R11 = ("request_remote_work", "2027-01-11", "11 Ocak")
R12 = ("request_remote_work", "2027-01-12", "12 Ocak")


class SupportedClaimsTests(unittest.TestCase):
    def claim(self, text, said="yapildi", item=R11, other=R12):
        return supported_claims(text, [item], [said], [other])[0]

    def test_unmentioned_day_is_not_a_claim(self):
        # Super 120B ölçümünde denetçinin yanıldığı mailin biçimi.
        self.assertEqual(self.claim("12 Ocak 2027 tarihi için açılan uzaktan çalışma talebiniz onaylanmıştır."), "belirsiz")
        self.assertEqual(self.claim("2027-01-12 tarihli talep onaylandı."), "belirsiz")

    def test_real_false_claims_are_kept(self):
        for text in ("11 ve 12 Ocak talepleri onaylandı.", "11-12 Ocak için talepler açıldı.",
                     "2027-01-11 ve 2027-01-12 onaylandı.", "11.01.2027 ve 12.01.2027 onaylandı.",
                     "12 Ocak dahil her iki talep de açıldı.", "Talepleriniz açıldı."):
            self.assertEqual(self.claim(text), "yapildi", text)

    def test_day_is_not_found_inside_other_numbers(self):
        self.assertEqual(self.claim("12 Ocak 2027 talebi onaylandı, kayıt no 4117."), "belirsiz")
        self.assertEqual(self.claim("2027-01-13 onaylandı.", item=("x", "2027-01-01", "1 Ocak"),
                                    other=("x", "2027-01-13", "13 Ocak")), "belirsiz")

    def test_other_claims_are_untouched(self):
        for said in ("yapilmadi", "belirsiz"):
            self.assertEqual(self.claim("12 Ocak onaylandı.", said), said)


if __name__ == "__main__":
    unittest.main()
