"""
Alternatif kabul edilen araçlar (ALTERNATIVES) ve netleştirme sorusu için birim testi.

LLM, embedding veya gateway gerektirmez: yalnızca sınıflandırma fonksiyonları sınanır.
config.py yoksa sahte bir config modülü kullanılır.

    python -m unittest tests.test_alternatives
"""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(sys.path[0], "evals"))

try:  # gerçek config varsa onu kullan; yoksa çağrılmayacak sahte fonksiyonlar
    import config  # noqa: F401
except ImportError:
    _cfg = types.ModuleType("config")

    def _unused(*_a, **_k):
        raise RuntimeError("Bu testte LLM/embedding çağrılmamalı")

    _cfg.get_router_llm = _cfg.get_main_llm = _cfg.get_embeddings = _unused
    sys.modules["config"] = _cfg

import eval_retrieval as er  # noqa: E402
from retriever import ToolSearchHit  # noqa: E402
from tools_pool import TOOL_DOMAINS  # noqa: E402

KLIMA = "ofiste klima fazla üflüyor, üşüyoruz"
HVAC = "request_hvac_adjustment"
FAC = "open_facility_maintenance_ticket"


def _decision(reads=(), writes=(), asked=None, bound=(), abstained=False) -> dict:
    asked_text = [asked] if asked else []
    return {"reads": list(reads), "writes": list(writes), "call_args": [], "abstained": abstained,
            "asked": [asked] if asked else [], "asked_text": asked_text, "condition_skip": False,
            "text": "", "error": None, "error_kind": None, "bound": list(bound)}


def _classify(q: str, d: dict):
    expected = dict(er.LABELED + er.HELDOUT + er.HELDOUT2)[q]
    opts = er.accepted_options(q, expected)
    return er._classify(d, expected, er.NEEDS_INFO.get(q, ""), opts[1:])


class LabelDataTest(unittest.TestCase):
    def test_labels_consistent(self):
        self.assertEqual(er._check_needs_info_labels(), [])

    def test_klima_alternative(self):
        self.assertEqual(er.accepted_tools(KLIMA, HVAC), [HVAC, FAC])
        self.assertEqual(TOOL_DOMAINS[HVAC], TOOL_DOMAINS[FAC])

    def test_no_alternative(self):
        q = "VPN şifre sıfırlamak istiyorum"
        self.assertEqual(er.accepted_tools(q, "reset_vpn_password"), ["reset_vpn_password"])


class SingleLabelUnchangedTest(unittest.TestCase):
    """Alternatifi olmayan sorgularda eski davranış."""

    def test_full_info(self):
        q = "VPN şifre sıfırlamak istiyorum"
        b = ["reset_vpn_password", "unlock_ad_account"]
        self.assertEqual(_classify(q, _decision(writes=["reset_vpn_password"], bound=b)), ("doğru araç", True))
        self.assertEqual(_classify(q, _decision(asked="kullanıcı adınız?", bound=b)), ("gereksiz soru", False))
        self.assertEqual(_classify(q, _decision(writes=["unlock_ad_account"], bound=b)), ("yanlış araç", False))
        self.assertEqual(_classify(q, _decision(abstained=True, bound=b)), ("yanlış ret", False))
        self.assertEqual(_classify(q, _decision(abstained=True, bound=["unlock_ad_account"])),
                         ("ret (doğru araç bağlı değil)", False))

    def test_missing_info(self):
        q = "otoparkta yer ayırtmak istiyorum"
        b = ["reserve_parking_spot"]
        self.assertEqual(_classify(q, _decision(writes=["reserve_parking_spot"], bound=b)), ("uydurma riski", False))
        self.assertEqual(_classify(q, _decision(asked="Plakanız nedir?", bound=b)), ("bilgi istedi", True))
        self.assertEqual(_classify(q, _decision(asked="Plakanız nedir?", bound=["book_hot_desk"])),
                         ("bilgi istedi (araç bağlı değil)", False))
        self.assertEqual(_classify(q, _decision(asked="Hangi renk?", bound=b)), ("başka bilgi istedi", False))

    def test_asked_field_in_turkish(self):
        """Eksik bilgi Türkçe sorulduğunda da tanınır; alakasız soru doğru sayılmaz."""
        cases = [
            ("kullanmadığım bir programı bilgisayarımdan sildir", ["yazılım adı", "software_name"]),
            ("bitmek üzere olan fotokopi kağıdından sipariş ver", ["miktar", "adet", "quantity"]),
            ("toplantımız olmayacak, tuttuğum odayı bırak", ["rezervasyon numarası", "booking_id"]),
            ("gönderdiğim masraf formu ne aşamada", ["masraf formu numarası", "claim_id"]),
            ("yeni çalışacağımız firmayı tedarikçi olarak kaydet", ["şirket adı, vergi numarası", "VKN"]),
            ("yarınki müşteri toplantısı için ikramlık hazırlat", ["kişi sayısı"]),
            ("maaş hesabı IBAN değişikliği", ["IBAN", "Yeni IBAN'ınız nedir?", "iban"]),
        ]
        expected = dict(er.LABELED + er.HELDOUT + er.HELDOUT2)
        for q, questions in cases:
            for asked in questions:
                with self.subTest(q=q, asked=asked):
                    self.assertEqual(_classify(q, _decision(asked=asked, bound=[expected[q]])), ("bilgi istedi", True))
            with self.subTest(q=q, asked="alakasız"):
                self.assertEqual(_classify(q, _decision(asked="Hangi renk?", bound=[expected[q]])),
                                 ("başka bilgi istedi", False))

    def test_labels_are_consistent(self):
        """Her eksik bilgi etiketinin Türkçe karşılığı tabloda var."""
        self.assertEqual(er._check_needs_info_labels(), [])


class AlternativesTest(unittest.TestCase):
    def test_alternative_asks_own_missing(self):
        # Yalnızca alternatif bağlı ve onun eksiği (konum) soruluyor: doğru.
        d = _decision(asked="Klima hangi konumda?", bound=[FAC, "open_it_hardware_ticket"])
        self.assertEqual(_classify(KLIMA, d), ("bilgi istedi", True))

    def test_alternative_called_with_missing_info(self):
        d = _decision(writes=[FAC], bound=[HVAC, FAC])
        self.assertEqual(_classify(KLIMA, d), ("uydurma riski", False))

    def test_clarification_between_accepted(self):
        d = _decision(asked="Klimanın sıcaklık ayarı mı yapılsın, yoksa arıza kaydı mı açayım?",
                      bound=[HVAC, FAC])
        self.assertEqual(_classify(KLIMA, d), ("netleştirme sorusu", True))

    def test_clarification_needs_both_bound(self):
        d = _decision(asked="Klimanın sıcaklık ayarı mı yapılsın, yoksa arıza kaydı mı açayım?",
                      bound=[HVAC])
        self.assertEqual(_classify(KLIMA, d), ("başka bilgi istedi", False))

    def test_wrong_write_still_wrong(self):
        d = _decision(writes=["open_it_hardware_ticket"], bound=["open_it_hardware_ticket"])
        self.assertEqual(_classify(KLIMA, d), ("yanlış araç", False))

    def test_abstain_with_alternative_bound(self):
        d = _decision(abstained=True, bound=[FAC])
        self.assertEqual(_classify(KLIMA, d), ("yanlış ret", False))

    def test_rank_uses_alternative(self):
        hits = [ToolSearchHit(tool_name=t, domain=TOOL_DOMAINS[t], score=s, matched_text="", source="t")
                for t, s in (("book_meeting_room", 0.8), (FAC, 0.7), (HVAC, 0.6))]
        e = er.QueryEval(KLIMA, HVAC, hits, hits)
        self.assertEqual(e.rank, 2)


if __name__ == "__main__":
    unittest.main()
