"""
Planlayıcı değerlendirmesi: çok işlemli mesajlar doğru alt isteklere bölünüyor mu?

Yalnızca planlayıcı (mesaj başına 1 LLM çağrısı) ve her alt isteğin araç araması
(embedding) çalışır; ajanlar ve araçlar ÇALIŞMAZ.

Kullanım:
    python evals/eval_planner.py                     # dev seti
    python evals/eval_planner.py --set heldout       # hiç bakılmamış set
    python evals/eval_planner.py --set all --repeat 3
    python evals/eval_planner.py --show-all          # doğru mesajların ayrıntısı da

Ölçülenler (mesaj başına):
  - eksik işlem     : beklenen bir işlem için alt istek yok
  - tekrar          : aynı işlem iki alt istek olmuş (yazma aracıysa ÇİFT YAZMA riski)
  - fazla alt istek : beklenmeyen bir işlem planlanmış (kapsam dışı / olumsuzlanmış iş)
  - yanlış ajan     : alt istek yanlış ajana verilmiş (yönlendirmeyle düzeldiyse uyarı)
  - eksik bağımlılık: B, A'nın sonucunu kullanmalıyken depends_on'da A yok
  - beklenmeyen bağımlılık (uyarı): beklenmeyen bir depends_on; "may_after" ile
                      işaretli bağımlılıklar kabul edilir ama zorunlu değildir
  - koşul hatası    : şartlı işlemde condition boş / koşulsuz işlemde condition dolu
  - eksik değer     : kullanıcının verdiği e-posta, plaka, tarih, kayıt no alt isteğin
                      alıntılarında (user_quotes) yok. Göreli tarihlerde ("yarın") ISO değer
                      mesajda geçmez; o zaman alıntıda mesajdaki göreli ifade aranır.
                      Karma (varsayılan) ve full modda ajan tüm mesajı da gördüğü için
                      alıntıda olmayıp mesajda bulunan değer UYARIDIR; değer mesajda da
                      yoksa hatadır. quote/none modunda (--user-context) alıntıda olmayan
                      değer hatadır.
  - alıntı bulunamadı: alıntı yok veya mesajda birebir geçmiyor (gerçek akışta ajan
                      bu durumda tüm mesajı görür)
  - eklenen değer   : talimatta, koşulda veya alıntıda mesajda olmayan bir e-posta adresi
                      (planlayıcı adres uydurmuş)

Eşleştirme: her alt isteğin araç aramasındaki adaylar (ilk 3) beklenen araçla
karşılaştırılır. Beklenen araç hiçbir adayda yoksa ama aynı alanda eşleşmemiş
bir alt istek varsa "yalnızca ajanla eşleşti" denir: bu durumda sorun büyük
olasılıkla planlayıcıda değil araç aramasındadır.

ÖNEMLİ: heldout setini planlayıcı promptunu ayarlarken KULLANMA. Hatalara bakıp
prompt değiştirirsen dev setiyle çalış; heldout yalnızca son ölçüm içindir.
"""

import argparse
import asyncio
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import timedelta
from statistics import mean
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import re

# Betik "python evals/..." ile çalışır; kök klasördeki modüller (assistant, retriever ...) bulunsun.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import llm_trace
from run_log import note, run_saved
from tools_pool import ALL_TOOLS, READ_ONLY_TOOLS, TOOL_DOMAINS

# Mesajda göreli tarih bildiren kelimeler (alıntıda aranır).
_RELATIVE_DATE_WORDS = ("bugün", "yarın", "öbür gün", "ertesi gün", "pazartesi", "salı", "çarşamba",
                        "perşembe", "cuma", "cumartesi", "pazar", "hafta", "dün", "ay ", "ayın", "ayki")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _fold(text: str) -> str:
    return " ".join(text.replace("İ", "i").replace("I", "ı").casefold().split())

logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)


def _rel(days: int) -> str:
    from specialized_agent import now_local
    return (now_local().date() + timedelta(days=days)).isoformat()


def _span(weeks_ahead: int, length_days: int, offset_days: int = 0) -> Tuple[str, str]:
    """Bugünden sonraki ilk pazartesiden weeks_ahead hafta (+offset_days gün) sonra başlayan aralık.
    Sabit tarih kullanılmaz; setler zamanla geçmişte kalmaz."""
    from specialized_agent import now_local
    today = now_local().date()
    start = (today + timedelta(days=(7 - today.weekday()) % 7 or 7)
             + timedelta(weeks=weeks_ahead, days=offset_days))
    return start.isoformat(), (start + timedelta(days=length_days - 1)).isoformat()


_TR_MONTHS = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
              "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]


def _tr_month(iso: str) -> str:
    return _TR_MONTHS[int(iso[5:7]) - 1]


# ---------------------------------------------------------------------------
# Veri seti
#   actions: beklenen işlemler. Her işlem:
#     tool     : işlemi yapan araç (ajan bu aracın alanından çıkarılır)
#     after    : bu işlemin sonucunu kullandığı işlemlerin araçları (depends_on zorunlu)
#     cond     : True ise şartlı işlem (condition dolu olmalı)
#     contains : talimatta AYNEN geçmesi gereken değerler (büyük/küçük harf duyarsız)
#     alt      : alternatif kabul edilen araçlar (eval_retrieval.ALTERNATIVES ile aynı kural:
#                makul bir çalışanın veya yardım masasının ikisini de doğru kabul edeceği
#                durumlar; aynı alanda ve kullanıcının istemediği bir yazma değil). Kural iki
#                sete de metne bakılarak uygulandı (2026-12-21); şu an alternatifli işlem yok.
#   chat=True : sohbet mesajı (needs_agents=False, alt istek yok)
#   actions=[] ve chat yok: tamamen kapsam dışı (alt istek yok)
# ---------------------------------------------------------------------------

def _dev_set() -> List[dict]:
    # Tarihler çalıştırma gününe göredir (sabit tarih yok).
    leave_a, leave_b = _span(6, 5)          # pazartesi-cuma
    room_day = _span(0, 1, 1)[0]            # salı
    team_day = _span(3, 1, 1)[0]            # salı
    trip_a, trip_b = _span(10, 5)           # pazartesi-cuma
    abroad_a, abroad_b = _span(7, 5, 2)     # çarşamba-pazar (5 gün)
    car_day = _span(1, 1, 3)[0]             # perşembe
    long_a, long_b = _span(16, 5)           # pazartesi-cuma
    galata_day = _span(0, 1, 3)[0]          # perşembe
    return [
        {"q": "Bu ayın bordrosunu getir ve net tutarı ayse.kaya@sirket.com adresine mail at.",
         "actions": [{"tool": "get_monthly_payroll"},
                     {"tool": "send_email", "after": ["get_monthly_payroll"], "contains": ["ayse.kaya@sirket.com"]}]},
        {"q": "Yarın evden çalışacağım, home office talebimi gir ve ekip@sirket.com adresine bilgi maili at.",
         "actions": [{"tool": "request_remote_work", "contains": [_rel(1)]},
                     {"tool": "send_email", "contains": ["ekip@sirket.com"]}]},
        {"q": f"Kalan iznim 5 günden fazlaysa {leave_a} ile {leave_b} arası izin gir.",
         "actions": [{"tool": "get_leave_balance"},
                     {"tool": "create_leave_request", "after": ["get_leave_balance"], "cond": True,
                      "contains": [leave_a, leave_b]}]},
        {"q": "Yemek kartı bakiyeme ve BES birikimime bak.",
         "actions": [{"tool": "get_meal_card_balance"}, {"tool": "get_pension_contributions"}]},
        {"q": "VPN şifremi sıfırla, bir de yeni telefonuma authenticator kurmam gerekiyor, MFA'mı sıfırla.",
         "actions": [{"tool": "reset_vpn_password"}, {"tool": "reset_mfa_device"}]},
        {"q": f"{room_day} saat 14:00 için Boğaziçi odasını ayır ve odaya 8 kişilik kahve ikramı ayarla.",
         "actions": [{"tool": "book_meeting_room", "contains": ["Boğaziçi", room_day, "14:00"]},
                     # İkramın ayrılan odaya bağlanması makul (oda ayrılmazsa ikram boşa gider):
                     # kabul edilir ama zorunlu değil.
                     {"tool": "request_meeting_catering", "may_after": ["book_meeting_room"], "contains": ["8"]}]},
        {"q": "Maaşıma zam istiyorum ve kalan izin günümü söyle.",
         "actions": [{"tool": "get_leave_balance"}]},
        {"q": "Bordromu getir ama kimseye mail atma.",
         "actions": [{"tool": "get_monthly_payroll"}]},
        {"q": "Merhaba, nasılsın?", "actions": [], "chat": True},
        {"q": "Dün müşteriyle akşamki iş görüşmesinde 1250 TL harcadım, masrafını gir; ayrıca EXP-77 numaralı masraf geri ödemem ne durumda?",
         "actions": [{"tool": "submit_expense_report", "contains": ["1250"]},
                     {"tool": "get_expense_reimbursement_status", "contains": ["EXP-77"]}]},
        {"q": "Laptopumun klavyesi bozuldu, arıza kaydı aç ve kayıt numarasını yöneticim mert.demir@sirket.com'a ilet.",
         "actions": [{"tool": "open_it_hardware_ticket"},
                     {"tool": "send_email", "after": ["open_it_hardware_ticket"], "contains": ["mert.demir@sirket.com"]}]},
        {"q": "34 KLM 456 plakalı aracım için yarın otopark ayır, ayrıca yarın 2. katta bir masa ayırt.",
         "actions": [{"tool": "reserve_parking_spot", "contains": ["34 KLM 456", _rel(1)]},
                     {"tool": "book_hot_desk", "contains": [_rel(1)]}]},
        {"q": "Gelen kutumda kaç okunmamış mail var, bir de imzamı 'Kıdemli Analist' olarak güncelle.",
         "actions": [{"tool": "get_unread_emails_summary"},
                     {"tool": "update_email_signature", "contains": ["Kıdemli Analist"]}]},
        {"q": "Şirket kartımın bu ayki ekstresini getir, toplam 10.000 TL'yi geçtiyse kart limitimi 20.000 TL'ye çıkarmak için talep aç.",
         "actions": [{"tool": "get_corporate_card_statement"},
                     {"tool": "request_corporate_card_limit", "after": ["get_corporate_card_statement"], "cond": True,
                      "contains": ["20.000"]}]},
        {"q": f"{_tr_month(team_day)} ayı ekip izin takvimine bak, {team_day} tarihinde ekipten kimse izinli değilse o gün için yıllık izin gir.",
         "actions": [{"tool": "get_team_leave_calendar"},
                     {"tool": "create_leave_request", "after": ["get_team_leave_calendar"], "cond": True,
                      "contains": [team_day]}]},
        {"q": "Bana yarınki yemekhane menüsünü söyle ve Excel'de pivot tablo yapmayı anlat.",
         "actions": [{"tool": "get_cafeteria_menu", "contains": [_rel(1)]}]},
        {"q": "2026 performans notumu getir, sonucu ik@sirket.com'a gönder, sonra Liderlik 101 eğitimine kaydol.",
         "actions": [{"tool": "get_performance_review"},
                     {"tool": "send_email", "after": ["get_performance_review"], "contains": ["ik@sirket.com"]},
                     {"tool": "enroll_training_course", "contains": ["Liderlik 101"]}]},
        {"q": "Bu ayki maaşımı ve net maaşımı göster.",
         "actions": [{"tool": "get_monthly_payroll"}]},
        {"q": f"Tatile çıkıyorum: {trip_a} ile {trip_b} arası izin gir, aynı tarihlere mailime ofis dışı yanıtı kur.",
         "actions": [{"tool": "create_leave_request", "contains": [trip_a, trip_b]},
                     {"tool": "set_out_of_office", "contains": [trip_a, trip_b]}]},
        # heldout'tan taşındı: bu hataya bakılarak planlayıcı kuralı değiştirildi.
        {"q": f"Almanya'ya {abroad_a} ile {abroad_b} arası iş seyahati talebi aç ve 5 günlük harcırah iste.",
         "actions": [{"tool": "request_business_travel", "contains": [abroad_a, abroad_b]},
                     {"tool": "request_travel_per_diem", "contains": ["Almanya"]}]},
        {"q": f"Ankara ofisinin adresini bul ve {car_day} için Ankara ofisi ziyaretinde kullanmak üzere şirket aracı ayır.",
         "actions": [{"tool": "get_branch_office_directory"},
                     {"tool": "book_company_pool_car", "contains": [car_day]}]},
        # ===== Eski heldout (2026-12-20): prompt örnekleriyle örtüştüğü için dev'e taşındı. =====
        {"q": "aralık bordrom ne kadar, rakamı muhasebe@sirket.com a da yolla",
         "actions": [{"tool": "get_monthly_payroll"},
                     {"tool": "send_email", "after": ["get_monthly_payroll"], "contains": ["muhasebe@sirket.com"]}]},
        {"q": "Hastalandım, R-5521 numaralı raporum bugün başlıyor; raporu sisteme gir ve müdürüm selin.ak@sirket.com'a haber ver.",
         "actions": [{"tool": "report_sick_leave", "contains": ["R-5521", _rel(0)]},
                     {"tool": "send_email", "contains": ["selin.ak@sirket.com"]}]},
        {"q": f"İznim yetiyorsa {long_a} ile {long_b} arası izne çıkayım.",
         "actions": [{"tool": "get_leave_balance"},
                     {"tool": "create_leave_request", "after": ["get_leave_balance"], "cond": True,
                      "contains": [long_a, long_b]}]},
        {"q": "Bilgisayara giriş yapamıyorum hesabım kilitlendi, kullanıcı adım mdurmaz. Bir de misafirim Ali Veli için 4 saatlik wifi şifresi lazım.",
         "actions": [{"tool": "unlock_ad_account", "contains": ["mdurmaz"]},
                     {"tool": "create_guest_wifi_credentials", "contains": ["Ali Veli"]}]},
        {"q": "Yemek kartımda ne kadar kaldı?",
         "actions": [{"tool": "get_meal_card_balance"}]},
        {"q": "PO-8810 siparişi ödendiyse satis@tedarikci.com adresine teşekkür maili at.",
         "actions": [{"tool": "get_purchase_order_status", "contains": ["PO-8810"]},
                     {"tool": "send_email", "after": ["get_purchase_order_status"], "cond": True,
                      "contains": ["satis@tedarikci.com"]}]},
        {"q": "CRM'e yeni müşteri ekle ve yarın için 4. katta hot-desk ayır.",
         "actions": [{"tool": "book_hot_desk", "contains": [_rel(1)]}]},
        {"q": "Bu akşam için restoran rezervasyonu yap.", "actions": []},
        {"q": "Neler yapabilirsin?", "actions": [], "chat": True},
        {"q": "Yarın ofise Zeynep Arslan adında bir misafirim gelecek; ona giriş kartı oluştur ve 34 ZA 909 plakalı aracı için otopark ayır.",
         "actions": [{"tool": "create_visitor_pass", "contains": ["Zeynep Arslan", _rel(1)]},
                     {"tool": "reserve_parking_spot", "contains": ["34 ZA 909", _rel(1)]}]},
        {"q": "EXP-301 kaydını CC-200 masraf merkezine aktar, sonra pazarlama departmanının bu çeyrek bütçe raporunu getir.",
         "actions": [{"tool": "transfer_cost_center", "contains": ["EXP-301", "CC-200"]},
                     {"tool": "get_department_budget_report"}]},
        {"q": "kampanya@hediye-kazan.biz adresinden 'Ödül kazandınız' konulu şüpheli bir mail geldi; güvenliğe bildir ve bu göndereni engelle.",
         "actions": [{"tool": "report_phishing_email", "contains": ["hediye-kazan.biz"]},
                     {"tool": "block_email_sender", "contains": ["hediye-kazan.biz"]}]},
        {"q": "Bordromu getirme, sadece bu yılki toplam vergi kesintimi göster.",
         "actions": [{"tool": "get_annual_tax_certificate"}]},
        {"q": f"RZ-45 numaralı oda rezervasyonunu iptal et ve yerine {galata_day} 10:00 için Galata odasını ayır.",
         "actions": [{"tool": "cancel_meeting_room_booking", "contains": ["RZ-45"]},
                     {"tool": "book_meeting_room", "contains": ["Galata", galata_day]}]},
        {"q": "Geçen sene kaç para prim almışım, terfi geçmişim de nasıl?",
         "actions": [{"tool": "get_bonus_history"}, {"tool": "get_promotion_history"}]},
        {"q": "Zimmetimdeki cihazları listele, aralarında monitör yoksa ek monitör talep et.",
         "actions": [{"tool": "get_assigned_it_assets"},
                     {"tool": "request_it_accessory", "after": ["get_assigned_it_assets"], "cond": True}]},
        {"q": "Kalan izin bakiyemi ayse.yilmaz@sirket.com adresine mail at.",
         "actions": [{"tool": "get_leave_balance"},
                     {"tool": "send_email", "after": ["get_leave_balance"], "contains": ["ayse.yilmaz@sirket.com"]}]},
        {"q": "Levent ofisine kuryeyle sözleşme zarfı gönder; ayrıca 3. kattaki yazıcı sürekli kağıt sıkıştırıyor.",
         "actions": [{"tool": "request_courier_shipment", "contains": ["Levent"]},
                     {"tool": "open_printer_support_ticket"}]},
        {"q": "Aralık bordromu ve kurumsal kart ekstremi getir, ikisini tek mailde finans@sirket.com'a gönder.",
         "actions": [{"tool": "get_monthly_payroll"}, {"tool": "get_corporate_card_statement"},
                     {"tool": "send_email", "after": ["get_monthly_payroll", "get_corporate_card_statement"],
                      "contains": ["finans@sirket.com"]}]},
        {"q": "Mail kutum doldu 10 GB'a çıkar, bir de Figma lisansı istiyorum.",
         "actions": [{"tool": "request_mailbox_quota_increase", "contains": ["10"]},
                     {"tool": "request_software_license", "contains": ["Figma"]}]},
    ]


def _heldout_set() -> List[dict]:
    # HELDOUT: prompt veya örnek ayarı için KULLANILMAZ; yalnızca son ölçümde bir kez koşulur.
    # (2026-12-20'de yeniden yazıldı. Önceki heldout prompt örnekleriyle örtüştüğü için dev'e taşındı.)
    # Hatalara bakıp planlayıcı promptunu değiştirirsen bu seti dev'e taşı ve yeni bir heldout yaz.
    # İçerik: çok istekli, bağımlı, koşullu, olumsuzlamalı, kapsam dışı, karışık ve sohbet.
    # check_leakage.py bu setin prompt ve araç örnekleriyle örtüşmediğini denetler.
    # Tarihler çalıştırma gününe göredir (sabit tarih yok); içerik değişmedi.
    shift_day = _span(10, 1)[0]             # pazartesi
    remote_day = _span(19, 1)[0]            # pazartesi
    vac_a, vac_b = _span(25, 5)             # pazartesi-cuma
    return [
        # çok istekli, bağımsız
        {"q": f"{_tr_month(shift_day)} ayı vardiya çizelgemi getir ve {shift_day} için 3 saat fazla mesai bildir.",
         "actions": [{"tool": "get_shift_schedule"},
                     {"tool": "request_overtime", "contains": [shift_day]}]},
        # veri bağımlılığı
        {"q": "Kurumsal kartın şubat ekstresini çıkar ve toplam tutarı finans.ekip@kurum.com.tr adresine gönder.",
         "actions": [{"tool": "get_corporate_card_statement"},
                     {"tool": "send_email", "after": ["get_corporate_card_statement"],
                      "contains": ["finans.ekip@kurum.com.tr"]}]},
        # koşullu
        {"q": "Bu yılki performans notum 4'ün üzerindeyse Kubernetes 101 eğitimine kaydol.",
         "actions": [{"tool": "get_performance_review"},
                     {"tool": "enroll_training_course", "after": ["get_performance_review"], "cond": True,
                      "contains": ["Kubernetes 101"]}]},
        # olumsuzlama
        {"q": "Yemekhanenin yarınki menüsünü söyle; servis saatlerine bakmana gerek yok.",
         "actions": [{"tool": "get_cafeteria_menu", "contains": [_rel(1)]}]},
        # tamamen kapsam dışı
        {"q": "Yönetim kurulu toplantısı için 10 sayfalık bir sunum taslağı hazırla.", "actions": []},
        # karışık: bir kısmı kapsam dışı
        {"q": "Teams'te yeni bir kanal oluştur ve misafirim Derya Kaplan için bugün 6 saatlik misafir ağı hesabı aç.",
         "actions": [{"tool": "create_guest_wifi_credentials", "contains": ["Derya Kaplan"]}]},
        # sohbet
        {"q": "Teşekkürler, bugünlük bu kadar.", "actions": [], "chat": True},
        # aynı ajana iki işlem
        {"q": "Satış ekibi dağıtım listesine deniz.acar@kurum.com.tr adresini ekle ve gelen kutumda 'Q2 hedefleri' konulu mailleri bul.",
         "actions": [{"tool": "manage_distribution_list", "contains": ["deniz.acar@kurum.com.tr"]},
                     {"tool": "search_emails", "contains": ["Q2 hedefleri"]}]},
        # bağımlı + bağımsız
        {"q": f"Geçen yılın prim dökümünü çıkar, sonucu yöneticim tolga.er@kurum.com.tr'ye ilet; ayrıca {remote_day} tarihinde evden çalışacağım.",
         "actions": [{"tool": "get_bonus_history"},
                     {"tool": "send_email", "after": ["get_bonus_history"], "contains": ["tolga.er@kurum.com.tr"]},
                     {"tool": "request_remote_work", "contains": [remote_day]}]},
        # koşullu, farklı alanlar
        {"q": "PO-5120 siparişi onaylandıysa INV-3390 numaralı faturayı ödemeye al.",
         "actions": [{"tool": "get_purchase_order_status", "contains": ["PO-5120"]},
                     {"tool": "approve_vendor_invoice", "after": ["get_purchase_order_status"], "cond": True,
                      "contains": ["INV-3390"]}]},
        # tamamen kapsam dışı (benzer kelime: servis/otobüs)
        {"q": "Bu yılki şirket pikniği için otobüs kirala ve katılımcı listesi çıkar.", "actions": []},
        # iki sorun bildirimi
        {"q": "7. kattaki yazıcı mürekkep basmıyor, arızayı bildir; bir de 7. kattaki klimayı 23 dereceye ayarlat.",
         "actions": [{"tool": "open_printer_support_ticket"},
                     {"tool": "request_hvac_adjustment", "contains": ["23"]}]},
        # veri bağımlılığı
        {"q": "Zimmetimdeki cihazların listesini envanter@kurum.com.tr adresine gönder.",
         "actions": [{"tool": "get_assigned_it_assets"},
                     {"tool": "send_email", "after": ["get_assigned_it_assets"], "contains": ["envanter@kurum.com.tr"]}]},
        # tamamen kapsam dışı
        {"q": "Yeni ürün lansmanı için bir basın bülteni yaz.", "actions": []},
        # olumsuzlama
        {"q": "IBAN'ımı TR12 0001 0000 0000 0000 0000 01 olarak güncelle; avans talebimi iptal etmene gerek yok.",
         "actions": [{"tool": "update_bank_iban", "contains": ["TR12 0001 0000 0000 0000 0000 01"]}]},
        # karışık: koşullu + kapsam dışı
        {"q": f"İzin bakiyem en az 5 iş günü ise {vac_a} – {vac_b} arasında izinli olayım; ayrıca tatil için bana otel öner.",
         "actions": [{"tool": "get_leave_balance"},
                     {"tool": "create_leave_request", "after": ["get_leave_balance"], "cond": True,
                      "contains": [vac_a, vac_b]}]},
        # iki veriye bağlı tek mail
        {"q": "Yemek kartımda kalan tutarı ve BES kesintilerimi getir, ikisini birlikte ik.destek@kurum.com.tr'ye mail at.",
         "actions": [{"tool": "get_meal_card_balance"}, {"tool": "get_pension_contributions"},
                     {"tool": "send_email", "after": ["get_meal_card_balance", "get_pension_contributions"],
                      "contains": ["ik.destek@kurum.com.tr"]}]},
        # çok istekli, değer koruma
        {"q": "Bugünden itibaren 3 günlük R-7702 numaralı raporum var; raporu gir ve rapor bitene kadar mailime otomatik yanıt koy.",
         "actions": [{"tool": "report_sick_leave", "contains": ["R-7702", _rel(0)]},
                     {"tool": "set_out_of_office", "contains": [_rel(0)]}]},
        # aynı ajana iki işlem (kaldır + iste)
        {"q": "Eski Photoshop lisansımı kaldırt, yerine Affinity Designer lisansı iste.",
         "actions": [{"tool": "request_software_uninstall", "contains": ["Photoshop"]},
                     {"tool": "request_software_license", "contains": ["Affinity Designer"]}]},
        # üç alan
        {"q": "Yarın Bursa şubesine gideceğim: şubenin adresini getir, yarın için havuz aracı ayır ve yöneticim ece.tan@kurum.com.tr'ye bilgi maili at.",
         "actions": [{"tool": "get_branch_office_directory", "contains": ["Bursa"]},
                     {"tool": "book_company_pool_car", "contains": [_rel(1), "Bursa"]},
                     {"tool": "send_email", "contains": ["ece.tan@kurum.com.tr"]}]},
    ]


SETS = {"dev": _dev_set, "heldout": _heldout_set}


# ---------------------------------------------------------------------------
# Değerlendirme
# ---------------------------------------------------------------------------

def _agent_of_tool(tool: str) -> str:
    return f"{TOOL_DOMAINS[tool]}_agent"


def _accepted(action: dict) -> List[str]:
    """Bir beklenen işlem için doğru sayılan araçlar: birincil araç + alternatifler."""
    return [action["tool"]] + list(action.get("alt", []))


def _first_rank(action: dict, cands: List[str]) -> Optional[int]:
    ranks = [cands.index(t) for t in _accepted(action) if t in cands]
    return min(ranks) if ranks else None


@dataclass
class PlanEval:
    query: str
    ok: bool
    problems: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    lines: List[str] = field(default_factory=list)       # plan ayrıntısı
    counts: Dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0


def _ancestors(tid: str, deps: Dict[str, List[str]]) -> Set[str]:
    seen: Set[str] = set()
    stack = list(deps.get(tid, []))
    while stack:
        d = stack.pop()
        if d not in seen:
            seen.add(d)
            stack.extend(deps.get(d, []))
    return seen


async def evaluate_one(orch, item: dict) -> PlanEval:
    from assistant import PlanningError

    q, expected = item["q"], item["actions"]
    c = {k: 0 for k in ("expected", "matched", "missing", "duplicate", "duplicate_write", "extra",
                        "wrong_agent", "rerouted", "agent_only", "dep_missing", "dep_extra",
                        "cond_missing", "cond_extra", "value_missing", "value_in_message", "quote_fallback",
                        "invented_email")}
    c["expected"] = len(expected)
    problems: List[str] = []
    warnings: List[str] = []
    lines: List[str] = []

    t0 = time.perf_counter()
    try:
        plan = await orch._plan_tasks(q)
    except PlanningError as exc:
        return PlanEval(q, False, [f"plan yok: {exc}"], counts={**c, "missing": len(expected)},
                        seconds=time.perf_counter() - t0)
    seconds = time.perf_counter() - t0
    tasks, cyc = orch._validate_plan(plan)
    if cyc:
        problems.append(f"döngüsel bağımlılık: {sorted(cyc)}")

    # Sohbet / kapsam dışı
    if item.get("chat"):
        if plan.needs_agents or tasks:
            problems.append(f"sohbet mesajı planlandı (needs_agents={plan.needs_agents}, {len(tasks)} alt istek)")
            c["extra"] += len(tasks)
        return PlanEval(q, not problems, problems, counts=c, seconds=seconds)

    if expected and not tasks:
        problems.append(f"plan boş döndü (needs_agents={plan.needs_agents}): "
                        "planlayıcı isteği kapsam dışı veya sohbet saydı")

    # Her alt isteğin adaylarını bul (ajanın alanında, alan kilitli).
    routed = await asyncio.gather(*[orch._route_and_retrieve(t) for t in tasks])
    cands: Dict[str, List[str]] = {}
    final_agent: Dict[str, str] = {}
    for t, (agent, tools, _notes, _primary) in zip(tasks, routed):
        cands[t.task_id] = [x.name for x in tools]
        final_agent[t.task_id] = agent.agent_id if agent else t.agent_id

    # Eşleştirme: bire bir atama; önce eşleşme sayısını en çoklar, eşitlikte
    # adaylardaki sıraların toplamını en aza indirir. (Açgözlü eşleştirme,
    # aynı aracın iki alt istekte de ilk sırada çıktığı durumda yanlış eşliyordu.)
    ranks = [{ei: _first_rank(e, cands[t.task_id]) for ei, e in enumerate(expected)
              if _first_rank(e, cands[t.task_id]) is not None} for t in tasks]
    best: Tuple[int, int, Dict[int, int]] = (0, 0, {})

    def search(ti: int, used: Set[int], cur: Dict[int, int], score: int) -> None:
        nonlocal best
        if ti == len(tasks):
            key = (len(cur), -score)
            if key > (best[0], -best[1]):
                best = (len(cur), score, dict(cur))
            return
        for ei, rk in ranks[ti].items():
            if ei not in used:
                cur[ti] = ei
                search(ti + 1, used | {ei}, cur, score + rk)
                del cur[ti]
        search(ti + 1, used, cur, score)

    search(0, set(), {}, 0)
    task_to_exp: Dict[int, int] = dict(best[2])
    exp_to_task: Dict[int, int] = {ei: ti for ti, ei in task_to_exp.items()}
    # Araç araması kaçırdıysa: aynı ajana verilmiş eşleşmemiş alt istekle eşleştir.
    for ei, e in enumerate(expected):
        if ei in exp_to_task:
            continue
        for ti, t in enumerate(tasks):
            if ti not in task_to_exp and final_agent[t.task_id] == _agent_of_tool(e["tool"]):
                task_to_exp[ti], exp_to_task[ei] = ei, ti
                c["agent_only"] += 1
                warnings.append(f"'{e['tool']}' adaylarda yok, yalnızca ajanla eşleşti "
                                f"({t.task_id} adayları={cands[t.task_id]}) -> araç araması kaçırmış olabilir")
                break
    # Planlayıcı alt isteği YANLIŞ AJANA verdiyse beklenen araç o ajanın alanında aranmaz ve
    # adaylarda çıkmaz; durum "fazla alt istek + eksik işlem" gibi görünür. Eşleşmeyen alt
    # istek alan filtresi olmadan bir kez daha aranır; beklenen araç orada çıkıyorsa ikisi
    # eşlenir ve aşağıdaki ajan kontrolü bunu "yanlış ajan" olarak sayar.
    unmatched_exp = [ei for ei in range(len(expected)) if ei not in exp_to_task]
    if unmatched_exp:
        for ti, t in enumerate(tasks):
            if ti in task_to_exp:
                continue
            try:
                global_res = await orch.retriever.retrieve(
                    t.task_instruction, orch.search_queries_for(t), domain=None)
                global_names = [x.name for x in global_res.tools]
            except Exception:
                global_names = []
            ei = next((ei for ei in unmatched_exp if ei not in exp_to_task
                       and any(x in global_names for x in _accepted(expected[ei]))), None)
            if ei is not None:
                task_to_exp[ti], exp_to_task[ei] = ei, ti
                warnings.append(f"'{expected[ei]['tool']}' {t.task_id} ({t.agent_id}) adaylarında yok, "
                                f"alan filtresiz aramada çıktı -> alt istek yanlış ajana verilmiş")

    # Eşleşmeyen alt istekler: tekrar mı, fazla mı?
    for ti, t in enumerate(tasks):
        if ti in task_to_exp:
            continue
        dup_of = next((expected[ei]["tool"] for ei in exp_to_task
                       if any(x in cands[t.task_id][:1] for x in _accepted(expected[ei]))), None)
        if dup_of:
            c["duplicate"] += 1
            if dup_of not in READ_ONLY_TOOLS:
                c["duplicate_write"] += 1
                problems.append(f"TEKRAR (çift yazma riski): {t.task_id} '{t.task_instruction}' -> {dup_of}")
            else:
                problems.append(f"tekrar: {t.task_id} '{t.task_instruction}' -> {dup_of}")
        else:
            c["extra"] += 1
            problems.append(f"fazla alt istek: {t.task_id} '{t.task_instruction}' (adaylar={cands[t.task_id]})")

    for ei, e in enumerate(expected):
        if ei not in exp_to_task:
            c["missing"] += 1
            problems.append(f"eksik işlem: {e['tool']}")
    c["matched"] = len(exp_to_task)

    # Eşleşen işlemler için ajan, bağımlılık, koşul, değer kontrolleri.
    deps = {t.task_id: list(t.depends_on) for t in tasks}
    tool_task = {expected[ei]["tool"]: tasks[ti] for ei, ti in exp_to_task.items()}
    for ei, ti in exp_to_task.items():
        e, t = expected[ei], tasks[ti]
        want_agent = _agent_of_tool(e["tool"])
        if t.agent_id != want_agent:
            if final_agent[t.task_id] == want_agent:
                c["rerouted"] += 1
                warnings.append(f"{t.task_id}: planlayıcı {t.agent_id} dedi, yönlendirmeyle {want_agent} oldu")
            else:
                c["wrong_agent"] += 1
                problems.append(f"yanlış ajan: {t.task_id} {t.agent_id} (beklenen {want_agent})")
        anc = _ancestors(t.task_id, deps)
        for prev in e.get("after", []):
            pt = tool_task.get(prev)
            if pt is not None and pt.task_id not in anc:
                c["dep_missing"] += 1
                problems.append(f"eksik bağımlılık: {e['tool']} ({t.task_id}) -> {prev} ({pt.task_id})")
        if e.get("cond") and not t.condition:
            c["cond_missing"] += 1
            problems.append(f"koşul eksik: {e['tool']} ({t.task_id}) koşulsuz planlandı")
        if not e.get("cond") and t.condition:
            c["cond_extra"] += 1
            problems.append(f"gereksiz koşul: {e['tool']} ({t.task_id}) koşul={t.condition!r}")
        # Değerler artık talimatta değil, kullanıcının sözlerinden yapılan alıntılarda.
        # Karma (ve full) modda ajan tüm mesajı da görür: alıntıda olmayan ama mesajda bulunan
        # bir değer ajana ulaşır, bu yüzden uyarıdır. Değer mesajın hiçbir yerinde de yoksa
        # (ne birebir ne göreli ifade olarak) hatadır. quote/none modunda eski davranış:
        # alıntıda olmayan değer hatadır.
        lenient = getattr(orch, "user_context", "quote") in LENIENT_USER_CONTEXTS
        quoted = _fold(" ".join(t.user_quotes))
        message = _fold(q)
        missing_vals, in_message_vals = [], []
        for v in e.get("contains", []):
            fv = _fold(v)
            if fv in message:
                if fv not in quoted:
                    (in_message_vals if lenient else missing_vals).append(v)
            else:
                # Mesajda birebir yok: göreli ifadeden çözülmüş tarih ("yarın" -> ISO).
                rel = [w for w in _RELATIVE_DATE_WORDS if w in message + " "]
                if rel and not any(w in quoted + " " for w in rel):
                    (in_message_vals if lenient else missing_vals).append(v)
                elif not rel and lenient and fv not in quoted:
                    missing_vals.append(v)   # mesajda da yok: ajan bulamaz
        if missing_vals:
            c["value_missing"] += 1
            problems.append(f"alıntıda eksik değer: {e['tool']} ({t.task_id}) {missing_vals}")
        if in_message_vals:
            c["value_in_message"] += 1
            warnings.append(f"alıntıda yok, mesajda var (ajan tüm mesajdan alır): "
                            f"{e['tool']} ({t.task_id}) {in_message_vals}")

    # Beklenmeyen bağımlılıklar: hata değil (paralelliği azaltır), bilgi olarak.
    # "after" zorunlu, "may_after" kabul edilen ama zorunlu olmayan bağımlılıktır.
    expected_edges = {(tool_task[p].task_id, tool_task[e["tool"]].task_id)
                      for e in expected for p in e.get("after", []) + e.get("may_after", [])
                      if e["tool"] in tool_task and p in tool_task}
    for t in tasks:
        for d in t.depends_on:
            if (d, t.task_id) not in expected_edges:
                c["dep_extra"] += 1
                warnings.append(f"beklenmeyen bağımlılık: {t.task_id} -> {d}")

    # Alıntı doğrulaması (gerçek akıştaki gibi) ve planlayıcının eklediği adresler.
    from assistant import quote_found
    message_emails = {m.casefold() for m in _EMAIL_RE.findall(q)}
    for t in tasks:
        if not t.user_quotes:
            c["quote_fallback"] += 1
            warnings.append(f"{t.task_id}: alıntı yok (ajan tüm mesajı görür)")
        else:
            bad = [x for x in t.user_quotes if not quote_found(x, q)]
            if bad:
                c["quote_fallback"] += 1
                warnings.append(f"{t.task_id}: alıntı mesajda yok (ajan tüm mesajı görür): {bad[0][:60]!r}")
        written = " ".join([t.task_instruction, t.condition] + list(t.user_quotes))
        invented = sorted({m for m in _EMAIL_RE.findall(written) if m.casefold() not in message_emails})
        if invented:
            c["invented_email"] += 1
            problems.append(f"EKLENEN ADRES: {t.task_id} mesajda olmayan adres yazdı: {invented}")

    for ti, t in enumerate(tasks):
        tag = expected[task_to_exp[ti]]["tool"] if ti in task_to_exp else "?"
        cond = f" | koşul={t.condition!r}" if t.condition else ""
        dep = f" | bağımlılık={t.depends_on}" if t.depends_on else ""
        lines.append(f"      {t.task_id} -> {t.agent_id} [{tag}] {t.task_instruction}{dep}{cond}")
        lines.append(f"         alıntı={t.user_quotes}")
        lines.append(f"         sorgular={t.search_queries} adaylar={cands[t.task_id]}")

    return PlanEval(q, not problems, problems, warnings, lines, c, seconds)


def select_items(items: list, spec: Optional[str], key=lambda x: x) -> list:
    """
    --queries filtresi: virgülle ayrılmış parçalar. Sayı olan parça setteki 1'den
    başlayan sıra numarasıdır (raporlardaki [i/N] ile aynı); diğerleri metinde
    (Türkçe büyük/küçük harf duyarsız) aranır. Boşsa tüm set döner.
    Döner: [(sıra numarası, öğe), ...]
    """
    if not spec:
        return list(enumerate(items, 1))
    fold = lambda s: s.replace("İ", "i").replace("I", "ı").casefold()
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    nums = {int(p) for p in parts if p.isdigit()}
    texts = [fold(p) for p in parts if not p.isdigit()]
    return [(i, it) for i, it in enumerate(items, 1)
            if i in nums or any(t in fold(key(it)) for t in texts)]


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:5.1f}%" if b else "   - "


# Ajanın tüm mesajı da gördüğü modlar: alıntıda olmayan ama mesajda bulunan değer uyarıdır.
LENIENT_USER_CONTEXTS = ("mixed", "full")


async def run(set_name: str, repeat: int, show_all: bool, queries: Optional[str] = None,
              user_context: str = "mixed", profile: Optional[str] = None) -> bool:
    from assistant import DEFAULT_PROFILE, PROFILES, AssistantOrchestrator

    profile = profile or DEFAULT_PROFILE

    items = _dev_set() + _heldout_set() if set_name == "all" else SETS[set_name]()
    if queries:
        chosen = select_items(items, queries, key=lambda it: it["q"])
        if not chosen:
            print(f"--queries {queries!r} hiçbir mesajla eşleşmedi.")
            return False
        print(f"Seçilen {len(chosen)} mesaj ({set_name} setindeki sıra numarasıyla):")
        for i, it in chosen:
            print(f"  #{i:<3} {it['q'][:100]}")
        items = [it for _, it in chosen]
    unknown = {x for it in items for a in it["actions"] for x in _accepted(a) if x not in ALL_TOOLS}
    unknown |= {p for it in items for a in it["actions"] for p in a.get("after", []) if p not in ALL_TOOLS}
    if unknown:
        print(f"Veri setinde bilinmeyen araçlar: {unknown}")
        return False
    cross = [(a["tool"], x) for it in items for a in it["actions"] for x in a.get("alt", [])
             if TOOL_DOMAINS[x] != TOOL_DOMAINS[a["tool"]]]
    if cross:
        print(f"Alternatif araç birincil araçla aynı alanda olmalı: {cross}")
        return False

    orch = AssistantOrchestrator(user_context=user_context, **PROFILES[profile])
    note(profile=profile, options=PROFILES[profile])
    print(f"Profil: {profile}")
    print(f"Ajanın gördüğü kullanıcı sözleri: {user_context} "
          f"({'alıntıda olmayan ama mesajda bulunan değer uyarı' if user_context in LENIENT_USER_CONTEXTS else 'alıntıda olmayan değer hata'}).")
    all_evals: List[PlanEval] = []
    per_query_ok: Dict[str, int] = {it["q"]: 0 for it in items}

    for r in range(1, repeat + 1):
        if repeat > 1:
            print(f"\n--- Tur {r}/{repeat} ---")
        for i, it in enumerate(items, 1):
            with llm_trace.capture() as calls:
                ev = await evaluate_one(orch, it)
            all_evals.append(ev)
            per_query_ok[it["q"]] += ev.ok
            print(f"[{'OK ' if ev.ok else 'HATA'}] {i:2}/{len(items)} {it['q'][:90]!r}  ({ev.seconds:.1f} sn)", flush=True)
            for p in ev.problems:
                print(f"      ! {p}")
            for w in ev.warnings:
                print(f"      ~ {w}")
            if ev.lines and (show_all or not ev.ok):
                print("\n".join(ev.lines))
            llm_trace.report(it["q"], calls, failed=not ev.ok)

    tot = {k: sum(e.counts.get(k, 0) for e in all_evals) for k in all_evals[0].counts} if all_evals else {}
    n = len(all_evals)
    ok = sum(e.ok for e in all_evals)
    print(f"\n### Planlayıcı özeti ({set_name}, {len(items)} mesaj x {repeat})")
    print(f"  Tamamen doğru plan                  {_pct(ok, n)}  ({ok}/{n})")
    print(f"  İşlem kapsama (bulunan/beklenen)    {_pct(tot['matched'], tot['expected'])}  ({tot['matched']}/{tot['expected']})")
    print(f"    eksik işlem                       {tot['missing']}")
    print(f"    yalnızca ajanla eşleşen           {tot['agent_only']}  (araç araması kaçırmış olabilir)")
    print(f"  Tekrarlanan işlem                   {tot['duplicate']}  (çift yazma riski: {tot['duplicate_write']})")
    print(f"  Fazla alt istek (kapsam dışı vb.)   {tot['extra']}")
    print(f"  Yanlış ajan                         {tot['wrong_agent']}  (yönlendirmeyle düzelen: {tot['rerouted']})")
    print(f"  Eksik bağımlılık                    {tot['dep_missing']}")
    print(f"  Beklenmeyen bağımlılık (uyarı)      {tot['dep_extra']}")
    print(f"  Koşul eksik / gereksiz koşul        {tot['cond_missing']} / {tot['cond_extra']}")
    print(f"  Alıntıda eksik değer (hata)         {tot['value_missing']}")
    print(f"  Alıntıda yok, mesajda var (uyarı)   {tot['value_in_message']}"
          + ("  (karma modda ajan tüm mesajdan alır)" if user_context in LENIENT_USER_CONTEXTS
             else "  (bu modda hesaplanmaz)"))
    print(f"  Alıntı yok/bulunamadı (tüm mesaja düşer)  {tot['quote_fallback']}")
    print(f"  Mesajda olmayan adres ekledi        {tot['invented_email']}")
    print(f"  Ortalama planlama süresi            {mean(e.seconds for e in all_evals):.1f} sn")
    note(set=set_name, counts=tot,
         summary={"doğru plan": f"{ok}/{n}", "yanlış ajan": tot.get("wrong_agent", 0),
                  "eksik işlem": tot.get("missing", 0), "fazla alt istek": tot.get("extra", 0),
                  "ort. planlama": f"{mean(e.seconds for e in all_evals):.1f} sn"},
         per_item={q: f"{k}/{repeat}" for q, k in per_query_ok.items()})
    if repeat > 1:
        flaky = [q for q, k in per_query_ok.items() if 0 < k < repeat]
        always = [q for q, k in per_query_ok.items() if k == 0]
        if flaky:
            print("  Kararsız (bazen doğru):")
            for q in flaky:
                print(f"    {per_query_ok[q]}/{repeat}  {q[:90]}")
        if always:
            print("  Hiç doğru olmayan:")
            for q in always:
                print(f"    0/{repeat}  {q[:90]}")
    return ok == n


async def main(argv: Optional[Sequence[str]] = None) -> int:
    from assistant import DEFAULT_PROFILE, PROFILES

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=list(PROFILES), default=DEFAULT_PROFILE,
                        help="orkestratör ayarları: eski, yeni, yalin veya kismi (varsayılan); bkz. assistant.PROFILES")
    parser.add_argument("--set", choices=["dev", "heldout", "all"], default="dev")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--show-all", action="store_true", help="Doğru planların ayrıntısını da göster")
    parser.add_argument("--queries", default=None,
                        help="Yalnızca seçilen mesajlar. Virgülle ayrılmış; sayılar setteki sıra numarası "
                             "([i/N]), diğerleri mesaj metninde aranır (ör. '1,7,34' veya 'vergi')")
    parser.add_argument("--user-context", choices=["mixed", "quote", "full", "none"], default="mixed",
                        help="Ajanın gördüğü kullanıcı sözleri (gerçek akış: mixed). mixed/full'da alıntıda "
                             "olmayan ama mesajda bulunan değer uyarıdır; quote/none'da hatadır.")
    parser.add_argument("--verbose", action="store_true")
    llm_trace.add_argument(parser)
    args = parser.parse_args(argv)
    llm_trace.setup(args.llm_output, heldout=args.set != "dev")
    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)
    ok = await run(args.set, max(1, args.repeat), args.show_all, args.queries, args.user_context, args.profile)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run_saved(__file__, main))
