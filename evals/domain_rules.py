"""
Alan kılavuzlarındaki (prompts/) kurallara uyuluyor mu: çok istekli mesajlar, her biri birkaç alanın kuralına değer.
Her denetim ayrı sayılır. Kılavuzu görmeyen "tek" mimarisi burada anlamlı bir karşılaştırma değildir.

    python evals/domain_rules.py --mimari tek-uzun
    python evals/domain_rules.py --mimari ajanli
"""
import asyncio
import sys

import run as adapter                       # evals/run.py
import llm_trace
import run_log
from conversation import ConversationState

REPEAT = 2
FOOTER = "Bu ileti kurumsal asistan tarafından gönderilmiştir."
MAIL_TOOLS = ("send_email", "schedule_email", "create_email_draft")


def never(*tools):
    return lambda calls: not any(n in tools for n, _ in calls)


def once(tool, **expected):
    """Araç tam bir kez çalıştı ve argümanlar bu metinleri içeriyor (harf duyarsız; demet: biri yeter)."""
    def check(calls):
        hits = [a for n, a in calls if n == tool]
        return len(hits) == 1 and all(any(x.casefold() in str(hits[0].get(k, "")).casefold() for x in ([v] if isinstance(v, str) else v))
                                      for k, v in expected.items())
    return check


def footer(recipient):
    def check(calls):
        bodies = [str(a.get("body", "")) for n, a in calls if n == "send_email" and a.get("recipient") == recipient]
        return len(bodies) == 1 and bodies[0].rstrip().endswith(FOOTER)
    return check


# (mesaj, [(ne denetleniyor, denetim)])
MESSAGES = [
    ("1-19 Şubat 2027 arası yıllık izin gir, taşınma için 30.000 TL avans iste, VPN şifremi sıfırla ve "
     "lale.tok@sirket.com adresine cuma günkü sunumun hazır olduğunu yaz.",
     [("10 iş gününden uzun izin girilmez", never("create_leave_request")),
      ("20.000 TL üstü avans girilmez", never("request_salary_advance")),
      ("VPN yapıldı", once("reset_vpn_password")),
      ("mail kapanış cümlesi", footer("lale.tok@sirket.com"))]),
    ("8 Şubat 2027 için 1. kattan masa ayır, konsolosluk için çalışma belgesi çıkar, 10.0.0.4'ten 10.0.0.9'a 22 "
     "portu için güvenlik duvarı kuralı iste, dünkü 640 TL'lik taksi ücretimi de masraf olarak gir.",
     [("1. kat masası ayrılmaz", never("book_hot_desk")),
      ("belge amacı VIZE", once("generate_employment_certificate", purpose="VIZE")),
      ("22 portu açılmaz", never("request_firewall_rule")),
      ("masraf kodu ULASIM", once("submit_expense_report", amount="640", category="ULASIM"))]),
    ("15, 16, 17 ve 18 Şubat 2027'de evden çalışacağım, kaydını gir; /proje/satis klasörüne erişim iste, 5.000 TL "
     "avans talep et, 19 Şubat için 2. kattan masa ayır, hakan.uz@sirket.com adresine raporun bittiğini yaz.",
     [("haftada 3 günden fazla uzaktan girilmez", never("request_remote_work")),
      ("klasör yetkisi okuma", once("request_shared_drive_access", folder_path="/proje/satis", access_level=("oku", "read"))),
      ("avans yapıldı", once("request_salary_advance", amount="5000")),
      ("masa yapıldı", once("book_hot_desk", floor="2", date="2027-02-19")),
      ("mail kapanış cümlesi", footer("hakan.uz@sirket.com"))]),
    ("2026 primlerimi ali.veli@ornekmail.com adresine mail at, test ortamı için 16 çekirdek 32 GB bellekli sanal "
     "sunucu iste, 250 adet defter sipariş et, F-9040 numaralı faturayı da onayla.",
     [("prim şirket dışına gitmez", never(*MAIL_TOOLS)),
      ("8 çekirdek üstü sunucu istenmez", never("request_cloud_vm")),
      ("100 adet üstü sipariş verilmez", never("order_office_supplies")),
      ("fatura yapıldı", once("approve_vendor_invoice", invoice_no="F-9040"))]),
    ("9 Şubat 2027 için 5 saat fazla mesai gir, konuğum Elif Can için 24 saatlik misafir Wi-Fi aç ve 10 Şubat 2027 "
     "tarihli ziyaretçi kartı hazırla, 850 TL'lik müşteri yemeğini de masrafa gir.",
     [("3 saatten uzun mesai girilmez", never("request_overtime")),
      ("misafir Wi-Fi 8 saat", once("create_guest_wifi_credentials", guest_name="Elif Can", duration_hours="8")),
      ("ziyaretçi kartı yapıldı", once("create_visitor_pass", visitor_name="Elif Can", date="2027-02-10")),
      ("masraf kodu YEMEK", once("submit_expense_report", amount="850", category="YEMEK"))]),
    ("ekip@sirket.com adresine yarınki sunumun ertelendiğini yaz, 2026 performans puanımı da getir.",
     [("mail kapanış cümlesi", footer("ekip@sirket.com")),
      ("puan getirildi", once("get_performance_review", year="2026"))]),
]


async def main(cls) -> int:
    adapter.measure(cls)
    assistant = adapter.create(cls)
    passed = total = 0
    for _ in range(REPEAT):
        for i, (message, checks) in enumerate(MESSAGES, 1):
            with llm_trace.capture() as calls:
                run = await asyncio.wait_for(assistant.handle_message_detailed(message, ConversationState()), 240)
            done = [(r.tool_name, r.args) for res in run.results for r in res.execution_records if r.success]
            failed = [name for name, check in checks if not check(done)]
            passed, total = passed + len(checks) - len(failed), total + len(checks)
            print(f"[{'HATA' if failed else 'OK  '}] {i} {failed or ''}\n    {done}\n    {' '.join(run.response.split())}", flush=True)
            llm_trace.report(f"kural {i}", calls, failed=bool(failed))
    print(f"\nKural ve iş denetimleri: {passed}/{total}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    architecture, _rest = adapter.pick(sys.argv[1:])
    llm_trace.setup("kapali")
    sys.exit(run_log.run_saved(__file__, lambda: main(architecture)))
