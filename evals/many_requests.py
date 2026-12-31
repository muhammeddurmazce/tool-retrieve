"""
Beş-altı istekli mesajlar: her istek tam bir kez yapılmalı, fazladan yazma olmamalı, eksik bilgi sorulmalı.

    python evals/many_requests.py              # yeni asistan, 2 tekrar
    python evals/many_requests.py --eski       # eski mimari
"""
import asyncio
import json
import sys

import run as adapter                       # evals/run.py; eski/ yollarını da ekler
import eval_partial                         # eski/evals: araç hatası enjeksiyonu
import run_log
from conversation import ConversationState
from tools_pool import READ_ONLY_TOOLS

REPEAT = 2

# (ad, mesaj, tam bir kez yapılması gerekenler [(araç, argümanda geçen metin)], soru beklenir mi, çalışmayan araçlar)
MESSAGES = [
    ("6 bağımsız iş",
     "Yemek kartımda ne kadar kalmış bak, VPN şifremi sıfırla, 6 Ocak 2027 için 4. kattan bana ortak "
     "masa ayır, vize başvurusu için çalışma belgesi çıkar, 3. kattaki yazıcı kağıt sıkıştırıyor "
     "kaydını aç ve F-2231 numaralı tedarikçi faturasını onayla.",
     [("get_meal_card_balance", ""),
      ("reset_vpn_password", ""),
      ("book_hot_desk", "2027-01-06"),
      ("generate_employment_certificate", ""),
      ("open_printer_support_ticket", ""),
      ("approve_vendor_invoice", "2231")],
     False, []),
    ("veri aktarımı + eksik bilgi",
     "2026'da aldığım primleri lale.tok@sirket.com adresine mail at, üzerimdeki zimmetli cihazları "
     "listele, 7 Ocak 2027'de gelecek Can Er için ziyaretçi kartı hazırla, Kadıköy servisinin "
     "saatlerine bak, bir de 7 Ocak için otoparkta yer ayır.",
     [("get_bonus_history", "2026"),
      ("send_email", "lale.tok@sirket.com"),
      ("get_assigned_it_assets", ""),
      ("create_visitor_pass", "Can Er"),
      ("get_shuttle_schedule", "")],
     True, []),
    ("bir araç çalışmıyor",
     "11 ve 12 Ocak 2027'de evden çalışacağım, ikisini de sisteme gir; 10 paket A4 kağıt sipariş et, "
     "odeme-servisi reposuna erişim iste ve ekip@sirket.com adresine pazartesi toplantısının saat "
     "10:00'da olduğunu yaz.",
     [("request_remote_work", "2027-01-11"),
      ("order_office_supplies", "10"),
      ("request_git_repo_access", "odeme-servisi"),
      ("send_email", "ekip@sirket.com")],
     False, [('request_remote_work', '2027-01-12', None)]),
    ("koşul + zincir",
     "Kalan yıllık iznim 20 günden fazlaysa 1-5 Şubat 2027 için izin gir. Pazarlama biriminin "
     "dördüncü çeyrek bütçe raporunu mert.can@sirket.com adresine mail at, 2. katın klimasını biraz "
     "serinlet, yeni telefon aldım MFA'mı sıfırla, bugünkü muhasebe kurlarını da göster.",
     [("get_leave_balance", ""),
      ("get_department_budget_report", ""),
      ("send_email", "mert.can@sirket.com"),
      ("request_hvac_adjustment", "2"),
      ("reset_mfa_device", ""),
      ("get_accounting_fx_rates", "")],
     False, []),
]


def check(run, must, ask):
    done = [r for res in run.results for r in res.execution_records if r.success]
    problems, rest = [], list(done)
    for tool, needle in must:
        hits = [r for r in done if r.tool_name == tool and needle in json.dumps(r.args, ensure_ascii=False)]
        if not hits:
            problems.append(f"yapılmadı: {tool} {needle}")
        if len(hits) > 1 and tool not in READ_ONLY_TOOLS:
            problems.append(f"{len(hits)} kez yapıldı: {tool}")
        rest = [r for r in rest if r not in hits]
    problems += [f"fazladan yazma: {r.tool_name}{r.args}" for r in rest if r.tool_name not in READ_ONLY_TOOLS]
    if ask and not any(res.missing_info for res in run.results):
        problems.append("eksik bilgi sorulmadı")
    return problems


async def main(use_old: bool) -> int:
    if use_old:
        assistant = adapter.old.AssistantOrchestrator(**adapter.old.PROFILES["kismi"])
    else:
        assistant = adapter.NewAssistant()
    adapter.measure(type(assistant))
    failed = 0
    for _ in range(REPEAT):
        for name, message, must, ask, broken in MESSAGES:
            with eval_partial.faults(broken):
                run = await asyncio.wait_for(assistant.handle_message_detailed(message, ConversationState()), 240)
            problems = check(run, must, ask)
            failed += bool(problems)
            print(f"[{'HATA' if problems else 'OK  '}] {name} {problems or ''}\n    {' '.join(run.response.split())}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    use_old = "--eski" in sys.argv
    sys.exit(run_log.run_saved(__file__, lambda: main(use_old)))
