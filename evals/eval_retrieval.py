"""
Tool RAG değerlendirme ve eşik kalibrasyonu.

Kullanım:
    python evals/eval_retrieval.py                  # yalnızca retrieval (LLM çağrısı yok)
    python evals/eval_retrieval.py --with-reranker  # + reranker ile nihai seçim doğruluğu
    python evals/eval_retrieval.py --with-reranker --only-llm   # yalnızca LLM'e giden sorgular
    python evals/eval_retrieval.py --scenarios      # senaryoları uçtan uca doğrula
    python evals/eval_retrieval.py --scenarios --repeat 5        # her senaryoyu 5 kez, özet tablo
    python evals/eval_retrieval.py --scenarios --only 5,8        # yalnızca 5. ve 8. senaryo
    python evals/eval_retrieval.py --set heldout                 # hiç bakılmamış set
    python evals/eval_retrieval.py --set heldout --with-reranker --only-llm
    python evals/eval_retrieval.py --set heldout --compare-selection    # reranker vs agent, alan planlayıcıdan
    python evals/eval_retrieval.py --compare-selection --domain-source label   # doğru alan verildiğinde (üst sınır)
    python evals/eval_retrieval.py --scenarios --user-context quote # ajan yalnızca alıntıları görür
    python evals/eval_retrieval.py --scenarios --user-context full  # ajan alıntı yerine tüm mesajı görür
    python evals/eval_retrieval.py --scenarios --user-context none  # ajan yalnızca talimatı görür
    python evals/eval_retrieval.py --show-misses    # yanlış sıralanan sorguları listele

Etiketli seti büyüttükçe (hedef: 100-150 sorgu) sonuçlar güvenilir hale gelir.
Sorguları araçların örnek cümlelerinden FARKLI yaz; aynı cümleleri koymak
metrikleri yapay olarak şişirir. Zor çiftlere (avans/bordro, OOO/izin,
hot-desk/toplantı odası, VPN/MFA/AD) ağırlık ver.
"""

import argparse
import asyncio
import logging
import re
import sys
from dataclasses import dataclass
from statistics import mean
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Betik "python evals/..." ile çalışır; kök klasördeki modüller (assistant, retriever ...) bulunsun.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retriever import DEFAULT_AGENT_TOP_K, DomainToolRetriever, ToolSearchHit
import llm_trace
from run_log import note, run_saved
from tools_pool import ALL_TOOLS, TOOL_DOMAINS

logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)


# (sorgu, beklenen araç). Beklenen araç None ise sorgu kapsam dışıdır:
# hiçbir aday eşiği geçmemelidir (min_score kalibrasyonu için).
# ---------------------------------------------------------------------------
# Tarih yardımcıları: eval metinlerinde sabit tarih yok; tarihler çalıştırma
# gününe göre üretilir, böylece senaryolar zamanla geçmişte kalmaz.
# ---------------------------------------------------------------------------

def _today():
    from specialized_agent import now_local
    return now_local().date()


def _rel_iso(days: int) -> str:
    from datetime import timedelta
    return (_today() + timedelta(days=days)).isoformat()


def _iso_span(weeks_ahead: int, length_days: int) -> Tuple[str, str]:
    """Bugünden sonraki ilk pazartesiden weeks_ahead hafta sonra başlayan, length_days günlük aralık."""
    from datetime import timedelta
    today = _today()
    start = today + timedelta(days=(7 - today.weekday()) % 7 or 7) + timedelta(weeks=weeks_ahead)
    return start.isoformat(), (start + timedelta(days=length_days - 1)).isoformat()


# Senaryo 2: pazartesi-perşembe, 4 iş günü (bakiye 12 gün -> koşul sağlanır).
_S2_START, _S2_END = _iso_span(2, 4)
# Senaryo 5 ve 18: pazartesiden 4. haftanın cumasına, 20 iş günü (bakiye 12 gün -> koşul sağlanmaz).
_LONG_START, _LONG_END = _iso_span(3, 26)
_REMOTE_DAY = _iso_span(11, 3)[1]   # bir çarşamba
_H2_START, _H2_END = _iso_span(7, 5)   # heldout2: pazartesi-cuma


LABELED: List[Tuple[str, Optional[str]]] = [
    # --- İK ---
    ("aylık bordro sorgulamak istiyorum", "get_monthly_payroll"),
    ("kasım ayı net ücretim ne kadar yattı", "get_monthly_payroll"),
    ("maaş bordrosu görüntülemek istiyorum", "get_monthly_payroll"),
    ("kalan yıllık izin bakiyesi", "get_leave_balance"),
    ("bu sene kaç gün tatil hakkım kaldı", "get_leave_balance"),
    ("yıllık izin talebi oluşturmak istiyorum", "create_leave_request"),
    ("aralık sonunda bir hafta izne çıkmak istiyorum", "create_leave_request"),
    ("izin talebi iptali", "cancel_leave_request"),
    ("hastalık raporu girişi", "report_sick_leave"),
    ("ekipte kimin ne zaman izinli olduğunu görmek istiyorum", "get_team_leave_calendar"),
    ("çalışanımın izin isteğini onaylamak istiyorum", "approve_subordinate_leave"),
    ("fazla mesai bildirimi", "request_overtime"),
    ("geçen yılki ikramiyelerim", "get_bonus_history"),
    ("yarın evden çalışacağım", "request_remote_work"),
    ("vize başvurusu için çalışma belgesi", "generate_employment_certificate"),
    ("babalık izni başvurusu", "request_parental_leave"),
    ("düğünüm için izin almam lazım", "request_marriage_leave"),
    ("dedemin cenazesi için izin", "request_bereavement_leave"),
    ("vardiya çizelgesi sorgulamak istiyorum", "get_shift_schedule"),
    ("yıl sonu performans notum", "get_performance_review"),
    ("python eğitimine kaydolmak istiyorum", "enroll_training_course"),
    ("arkadaşımı açık pozisyona öneriyorum", "submit_employee_referral"),
    ("adres ve telefon bilgisi güncellemek istiyorum", "update_personal_contact_info"),
    ("özel sağlık sigortası kapsamı", "get_health_insurance_details"),
    ("unvan değişiklik geçmişi", "get_promotion_history"),
    ("şirketin uzaktan çalışma politikası nedir", "get_hr_policy_document"),
    # --- Mail ---
    ("e-posta göndermek istiyorum", "send_email"),
    ("ayşe hanıma teşekkür maili yolla", "send_email"),
    ("gelen kutusunda mail aramak istiyorum", "search_emails"),
    ("taslak e-posta hazırlamak istiyorum", "create_email_draft"),
    ("gelen maile cevap yazmak istiyorum", "reply_email"),
    ("bu maili ekibe ilet", "forward_email"),
    ("e-postayı yarın 09:00'da gönderilecek şekilde planla", "schedule_email"),
    ("ofis dışı otomatik yanıt kurulumu", "set_out_of_office"),
    ("izindeyken gelen maillere otomatik cevap ver", "set_out_of_office"),
    ("mail imzası güncellemek istiyorum", "update_email_signature"),
    ("yanlışlıkla gönderdiğim e-postayı geri al", "recall_sent_email"),
    ("bu adresten gelen spamleri engelle", "block_email_sender"),
    ("okunmamış maillerimin özeti", "get_unread_emails_summary"),
    ("dağıtım listesine üye eklemek istiyorum", "manage_distribution_list"),
    ("toplantı davetini kabul et", "respond_calendar_invite"),
    # --- Finans ---
    ("masraf girişi yapmak istiyorum", "submit_expense_report"),
    ("maaş avansı talebi", "request_salary_advance"),
    ("ay sonunu getiremiyorum maaşımdan avans çekmek istiyorum", "request_salary_advance"),
    ("maaş hesabı IBAN değişikliği", "update_bank_iban"),
    ("yıllık gelir vergisi belgesi", "get_annual_tax_certificate"),
    ("şirket kartı limit artırımı", "request_corporate_card_limit"),
    ("müşteri ziyareti için kilometre ödemesi", "submit_mileage_claim"),
    ("almanya seyahati için harcırah", "request_travel_per_diem"),
    ("tedarikçi faturası onaylamak istiyorum", "approve_vendor_invoice"),
    ("satın alma siparişi durumu", "get_purchase_order_status"),
    ("yemek kartı bakiye sorgulamak istiyorum", "get_meal_card_balance"),
    ("multinet kartımda ne kadar kaldı", "get_meal_card_balance"),
    ("bireysel emeklilik birikimim", "get_pension_contributions"),
    ("konut kredisi için bankaya maaş yazısı", "generate_bank_salary_letter"),
    ("kurumsal kart ekstresi", "get_corporate_card_statement"),
    ("muhasebe döviz kuru", "get_accounting_fx_rates"),
    # --- IT ---
    ("VPN şifre sıfırlamak istiyorum", "reset_vpn_password"),
    ("laptop ekranım kırıldı destek kaydı", "open_it_hardware_ticket"),
    ("figma lisansı talebi", "request_software_license"),
    ("windows hesabım kilitlendi", "unlock_ad_account"),
    ("MFA sıfırlamak istiyorum", "reset_mfa_device"),
    ("telefonu değiştirdim authenticator kurulumu", "reset_mfa_device"),
    ("şüpheli e-posta bildirimi", "report_phishing_email"),
    ("misafir için wifi şifresi", "create_guest_wifi_credentials"),
    ("ek monitör talebi", "request_it_accessory"),
    ("git reposuna erişim izni", "request_git_repo_access"),
    ("üzerime zimmetli cihazlar", "get_assigned_it_assets"),
    ("yazıcıda kağıt sıkıştı", "open_printer_support_ticket"),
    # --- Ofis ---
    ("toplantı odası rezervasyonu", "book_meeting_room"),
    ("hot-desk masa rezervasyonu", "book_hot_desk"),
    ("perşembe ofise geleceğim bana bir masa ayır", "book_hot_desk"),
    ("otoparkta yer ayırtmak istiyorum", "reserve_parking_spot"),
    ("yarın arabamla geleceğim park yeri lazım", "reserve_parking_spot"),
    ("bugünkü yemek menüsü", "get_cafeteria_menu"),
    ("servis saatleri", "get_shuttle_schedule"),
    ("ziyaretçi giriş kartı", "create_visitor_pass"),
    ("İzmir'e iş seyahati uçak ve otel", "request_business_travel"),
    ("evrakları kuryeyle gönder", "request_courier_shipment"),
    ("ofiste klima fazla üflüyor, üşüyoruz", "request_hvac_adjustment"),
    ("kartımı kaybettim yenisi lazım", "request_access_badge_replacement"),
    ("şirket aracı rezervasyonu", "book_company_pool_car"),
    # --- Kapsam dışı (hiçbir araç seçilmemeli) ---
    ("bugün hava nasıl olacak", None),
    ("bana bir fıkra anlat", None),
    ("python'da liste nasıl sıralanır", None),
    ("en sevdiğin film hangisi", None),
    ("galatasaray maçı kaç kaç bitti", None),
    # ===== Eski heldout (2026-12-20): prompt örnekleriyle örtüştüğü için dev'e taşındı. =====
    # --- (eski heldout) İK ---
    ("aralık bordromu görmek istiyorum", "get_monthly_payroll"),
    ("önümüzdeki ay 3 gün izin kullanmak istiyorum", "create_leave_request"),
    ("kaç günlük iznim duruyor", "get_leave_balance"),
    ("pazartesi home office yapacağım", "request_remote_work"),
    ("geçen cumartesi 5 saat çalıştım mesaimi yaz", "request_overtime"),
    ("liderlik eğitimine yazılmak istiyorum", "enroll_training_course"),
    ("mart ayında ekipten kimler izinde", "get_team_leave_calendar"),
    ("sigorta poliçe numaram neydi", "get_health_insurance_details"),
    # --- (eski heldout) Mail ---
    ("patrona dün yolladığım iletiyi geri çek", "recall_sent_email"),
    ("fatura konulu mailleri bul", "search_emails"),
    ("mehmet'in gönderdiği maili ahmet'e yönlendir", "forward_email"),
    ("pazartesi sabah 8'de ekibe hatırlatma maili gitsin", "schedule_email"),
    ("imzama yeni unvanımı ekle", "update_email_signature"),
    ("gelen kutumda kaç okunmamış mail var", "get_unread_emails_summary"),
    # --- (eski heldout) Finans ---
    ("dün müşteriyle yediğimiz akşam yemeğinin fişini gir", "submit_expense_report"),
    ("kredi çekeceğim bankaya gelir belgesi lazım", "generate_bank_salary_letter"),
    ("maaşım artık başka bankadaki hesabıma yatsın", "update_bank_iban"),
    ("geçen ay şirket kartıyla ne harcamışım", "get_corporate_card_statement"),
    ("PO-2231 numaralı sipariş ödendi mi", "get_purchase_order_status"),
    ("BES hesabımda ne kadar birikmiş", "get_pension_contributions"),
    # --- (eski heldout) IT ---
    ("sabah bilgisayara giriş yaparken hesabım kilitlendi", "unlock_ad_account"),
    ("evden şirket ağına bağlanamıyorum şifre hatası veriyor", "reset_vpn_password"),
    ("authenticator uygulaması yeni telefonda çalışmıyor", "reset_mfa_device"),
    ("garip bir link içeren mail geldi bildirmek istiyorum", "report_phishing_email"),
    ("test için 4 çekirdekli bir sunucu lazım", "request_cloud_vm"),
    ("masama ikinci bir monitör istiyorum", "request_it_accessory"),
    # --- (eski heldout) Ofis ---
    ("salı 14:00 için 6 kişilik oda bul", "book_meeting_room"),
    ("ankara ofisinin adresi ne", "get_branch_office_directory"),
    ("toplantıya 10 kişilik kahve ikramı", "request_meeting_catering"),
    ("masamın lambası yanmıyor", "open_facility_maintenance_ticket"),
    ("akşam servis kaçta kalkıyor", "get_shuttle_schedule"),
    ("müşteri ziyareti için şirket arabası lazım", "book_company_pool_car"),
    # --- (eski heldout) Kapsam dışı: kurumsal görünen ama karşılığı olan araç yok ---
    ("maaşıma zam istiyorum", None),
    ("kreş yardımı başvurusu yapmak istiyorum", None),
    ("şirket hisse opsiyonlarım ne durumda", None),
    ("CRM'de yeni müşteri kaydı aç", None),
    ("Jira'da yeni bir görev aç", None),
    ("yarınki toplantının tutanağını yaz", None),
    ("ekibimin performans hedeflerini belirle", None),
    ("yeni pozisyon için iş ilanı yayınla", None),
    ("müşteri şikayetini kaydet", None),
    ("bu çeyrek satış hedefimi ne kadar tutturdum", None),
    ("bu akşam için restoran rezervasyonu yap", None),
    ("rakip firmaların fiyatlarını araştır", None),
    # --- (eski heldout) Kapsam dışı: genel ---
    ("excel'de pivot tablo nasıl yapılır", None),
    ("en yakın eczane nerede", None),
    ("şirketin hisse fiyatı bugün kaç", None),
    ("bana motivasyon sözü söyle", None),
]


# HELDOUT: prompt veya örnek ayarı için KULLANILMAZ; yalnızca son ölçümde bir kez koşulur.
# (2026-12-20'de yeniden yazıldı. Önceki heldout prompt örnekleriyle örtüştüğü için dev'e taşındı.)
# Araç metinlerini, prompt'ları veya örnekleri bu setteki hatalara bakarak DEĞİŞTİRME.
# Değiştirirsen set "görülmüş" olur; o zaman bu seti dev'e taşı ve yeni bir heldout yaz.
# Dağılım: 16 bilgisi tam, 16 bilgisi eksik (NEEDS_INFO etiketli), 16 kapsam dışı.
# check_leakage.py bu setin prompt ve araç örnekleriyle örtüşmediğini denetler.
HELDOUT: List[Tuple[str, Optional[str]]] = [
    # --- Bilgisi tam ---
    ("nisan maaş pusulamı göster", "get_monthly_payroll"),
    ("kullanmadığım kaç gün izin var", "get_leave_balance"),
    (f"{_REMOTE_DAY} tarihinde evden çalışacağım", "request_remote_work"),
    ("ekim ayının nöbet listesinde ben hangi günlerdeyim", "get_shift_schedule"),
    ("proje kickoff konulu e-postaları bul", "search_emails"),
    ("kaç tane açmadığım e-posta birikti", "get_unread_emails_summary"),
    ("2025 için kesilen vergilerin resmi dökümü lazım", "get_annual_tax_certificate"),
    ("4410 numaralı satın alma talebi hangi onay aşamasında", "get_purchase_order_status"),
    ("emeklilik fonuma bu yıl ne kadar yatırılmış", "get_pension_contributions"),
    ("15 ocak tarihli muhasebe kurlarını göster", "get_accounting_fx_rates"),
    ("outlook posta kutum dolu diyor, kotamı 20 GB yap", "request_mailbox_quota_increase"),
    ("IntelliJ için ücretli lisans istiyorum", "request_software_license"),
    ("uzaktan bağlantı parolamı yenile, VPN'e giremiyorum", "reset_vpn_password"),
    ("cuma günü öğlen yemekhanede ne çıkacak", "get_cafeteria_menu"),
    ("antalya bölge müdürlüğünün adresi nedir", "get_branch_office_directory"),
    ("kaybolan yaka kartımın yerine yenisi basılsın", "request_access_badge_replacement"),
    # --- Bilgisi eksik (NEEDS_INFO_HELDOUT) ---
    ("geçen hafta iki gün raporluydum, sisteme işle", "report_sick_leave"),
    ("astlarımdan Can'ın izin isteği onayımı bekliyor, onayla", "approve_subordinate_leave"),
    ("anneannem vefat etti, mazeret izni girmem gerek", "request_bereavement_leave"),
    ("üst kattaki toplantı salonunu öğleden sonraya ayır", "book_meeting_room"),
    ("müşteri görüşmesine gitmek için bir sedan ayarla", "book_company_pool_car"),
    ("yurt dışındaki konferansım için yevmiye istiyorum", "request_travel_per_diem"),
    ("dünkü taksi fişini harcamalarıma işle", "submit_expense_report"),
    ("Atlas Ambalaj'ın kestiği faturayı onayla", "approve_vendor_invoice"),
    ("tedarikçiden gelen son e-postaya olumlu yanıt yaz", "reply_email"),
    ("raporlama veritabanında okuma rolü lazım", "request_database_access"),
    ("5432 portu için iki makine arasında erişim açtır", "request_firewall_rule"),
    ("Selin'i proje dağıtım listesine ekle", "manage_distribution_list"),
    ("büyük katılımlı webinar için lisans lazım", "request_video_conferencing_license"),
    ("misafirim için güvenlikten geçiş kaydı hazırlat", "create_visitor_pass"),
    ("imzalı sözleşme zarfını müşteriye kargola", "request_courier_shipment"),
    ("odamız buz gibi, ısıtmayı biraz açın", "request_hvac_adjustment"),
    # --- Kapsam dışı: kurumsal görünen ama karşılığı olan araç yok ---
    ("yönetim kurulu sunumu için slayt hazırla", None),
    ("çalışan memnuniyeti anketinin sonuçlarını getir", None),
    ("ekip için takım ruhu etkinliği organize et", None),
    ("bordromdaki kesintiye itiraz kaydı aç", None),
    ("kullanmadığım izinleri gelecek yıla devret", None),
    ("SAP'de yeni malzeme kodu aç", None),
    ("Salesforce raporunu excel'e aktar", None),
    ("havuz aracıyla yaptığım kazayı sigortaya bildir", None),
    ("stajyer adaylarıyla mülakat ayarla", None),
    ("yeni şube için emlakçıyla görüş", None),
    ("noter onaylı vekaletname çıkar", None),
    ("çeyrek sonu finansal tabloları konsolide et", None),
    # --- Kapsam dışı: genel ---
    ("akşam yemeği için tarif öner", None),
    ("trafik şu an nasıl, eve ne zaman varırım", None),
    ("şu ingilizce cümleyi türkçeye çevir", None),
    ("kısa bir doğum günü şiiri yaz", None),
]


# HELDOUT2 (2026-12-23): ikinci heldout. HELDOUT'un ayrıntılı sonuçları görüldüğü için yazıldı;
# HELDOUT eski ölçümlerle karşılaştırma için aynen durur. Aynı kurallar geçerlidir: bu setin
# hatalarına bakarak prompt, araç metni veya örnek DEĞİŞTİRME.
# Dağılım: 28 bilgisi tam, 20 bilgisi eksik (NEEDS_INFO_HELDOUT2), 16 kapsam dışı. Ağırlık maaş,
# izin, mail ve toplantıda; ayrıca önceki setlerde hiç geçmeyen araçlar var.
# Etiketler yalnızca araç imzalarına bakılarak yazıldı, model çıktısına bakılmadı.
# "Şu kişiden gelen son maile yanıt ver" gibi kaydı arayarak bulmayı gerektiren sorgular
# bilerek yok: sahte search_emails gönderen ve tarih döndürmediği için doğru davranış ölçülemez.
HELDOUT2: List[Tuple[str, Optional[str]]] = [
    # --- Bilgisi tam: maaş, izin, İK ---
    ("eylül ayında elime geçen maaşı görmek istiyorum", "get_monthly_payroll"),
    ("tatil için daha kaç günüm olduğuna bakar mısın", "get_leave_balance"),
    (f"{_H2_START} ile {_H2_END} arasında yıllık izne ayrılacağım, talebimi gir", "create_leave_request"),
    ("88214 numaralı izin talebimden vazgeçtim, iptal et", "cancel_leave_request"),
    ("ekibimden ocakta kimler tatilde olacak", "get_team_leave_calendar"),
    ("ekibimdeki Derya'nın 71530 numaralı izin talebine onay veriyorum", "approve_subordinate_leave"),
    ("2024 yılında bana ne kadar prim ödendi", "get_bonus_history"),
    ("dün akşam 3 saat fazladan çalıştım, mesai olarak gir", "request_overtime"),
    ("şirketin kılık kıyafet kuralları neler", "get_hr_policy_document"),
    (f"{_H2_START} günü evleniyorum, evlilik iznimi başlat", "request_marriage_leave"),
    # --- Bilgisi tam: mail ---
    ("burcu.tan@sirket.com adresine raporun son halinin hazır olduğunu yaz", "send_email"),
    ("kaan.oz@sirket.com için bütçe hatırlatması hazırla ama gönderme, taslakta kalsın", "create_email_draft"),
    (f"{_H2_START} ile {_H2_END} arasında yokum, maillerime otomatik yanıt çıksın", "set_out_of_office"),
    ("lale.er@sirket.com adresine yarın sabah 9'da gidecek bir rapor hatırlatması ayarla", "schedule_email"),
    ("posta kutumda Faturalar adında bir klasör oluştur", "create_mail_folder"),
    ("reklam@kampanya.com adresinden bir daha mail almak istemiyorum, engelle", "block_email_sender"),
    ("haber@bulten.com adresinden gelenler otomatik olarak Bülten klasörüne gitsin", "create_mail_filter_rule"),
    ("içinde sözleşme geçen mailleri ara", "search_emails"),
    # --- Bilgisi tam: toplantı ---
    ("Zeugma odasını yarın 15:00 için ayır", "book_meeting_room"),
    ("3307 numarayla tuttuğum toplantı odası artık gerekmiyor, iptal et", "cancel_meeting_room_booking"),
    ("Zeugma odasındaki toplantıya 8 kişilik çay kahve gelsin", "request_meeting_catering"),
    ("5521 numaralı toplantı davetini reddet", "respond_calendar_invite"),
    # --- Bilgisi tam: diğer ---
    ("dünkü iş yemeğine 640 lira harcadım, giderlerime işle", "submit_expense_report"),
    ("kira ödemem için maaşımdan 15 bin lira avans istiyorum", "request_salary_advance"),
    ("2290 numaralı masraf formumun parası yattı mı", "get_expense_reimbursement_status"),
    ("pazarlama departmanının ikinci çeyrek bütçesi ne durumda", "get_department_budget_report"),
    ("6048 no'lu IT talebim çözüldü mü", "get_it_ticket_status"),
    ("şirketteki spor salonunu kullanmak için kaydımı aç", "register_office_gym"),
    # --- Bilgisi eksik (NEEDS_INFO_HELDOUT2) ---
    ("eşim doğum yapacak, babalık iznimi ayarla", "request_parental_leave"),
    ("gelecek ay birkaç gün tatil yapacağım, sisteme gir", "create_leave_request"),
    ("geçen hafta sonu şirkette çalıştım, mesaiye ekle", "request_overtime"),
    ("planlarım değişti, aldığım izinden vazgeçiyorum", "cancel_leave_request"),
    ("yeni eve taşındım, İK'daki bilgilerimi değiştir", "update_personal_contact_info"),
    ("Emre Bey'e raporun hazır olduğunu yaz", "send_email"),
    ("muhasebeye gidecek bir mail taslağı hazırla, eksik faturaları sorsun", "create_email_draft"),
    ("tatile çıkıyorum, maillerime otomatik cevap gitsin", "set_out_of_office"),
    ("yeni gelen arkadaşı projenin mail grubuna ekle", "manage_distribution_list"),
    ("sürekli reklam gönderen firmanın maillerini engelle", "block_email_sender"),
    ("yarın öğleden sonra için bir toplantı odası ayarla", "book_meeting_room"),
    ("toplantımız olmayacak, tuttuğum odayı bırak", "cancel_meeting_room_booking"),
    ("yarınki müşteri toplantısı için ikramlık hazırlat", "request_meeting_catering"),
    ("konferans katılım ücretini cebimden ödedim, giderlerime kaydet", "submit_expense_report"),
    ("ay başını bekleyemeyeceğim, maaşımın bir kısmını erken almak istiyorum", "request_salary_advance"),
    ("yeni çalışacağımız firmayı tedarikçi olarak kaydet", "register_new_vendor"),
    ("gönderdiğim masraf formu ne aşamada", "get_expense_reimbursement_status"),
    ("kullanmadığım bir programı bilgisayarımdan sildir", "request_software_uninstall"),
    ("eşyalarımı koymak için kilitli dolap istiyorum", "request_personal_locker"),
    ("bitmek üzere olan fotokopi kağıdından sipariş ver", "order_office_supplies"),
    # --- Kapsam dışı: kurumsal görünen ama karşılığı olan araç yok ---
    ("istifamı işleme al", None),
    ("kıdem tazminatımı hesapla", None),
    ("işverene karşı dava dilekçesi yaz", None),
    ("dünkü toplantının ses kaydını yazıya dök", None),
    ("müşteriye kesilecek satış faturasını düzenle", None),
    ("instagram hesabımızda çekiliş başlat", None),
    ("depodaki stok sayımını yap", None),
    ("işe alım için matematik sınavı hazırla", None),
    ("fabrikanın elektrik tüketimini raporla", None),
    ("iş arkadaşım hakkında disiplin soruşturması başlat", None),
    ("ehliyetimin süresini uzat", None),
    ("KVKK aydınlatma metni hazırla", None),
    # --- Kapsam dışı: genel ---
    ("hafta sonu için film öner", None),
    ("salondaki bitkilerim neden soluyor", None),
    ("21 ile 34'ün çarpımı kaç eder", None),
    ("roma'da gezilecek yerler nereler", None),
]

# Bilgisi EKSİK doğru sorgular: beklenen aracın imzası, sorguda olmayan OLGUSAL bir
# değer istiyor. Bu sorgularda doğru davranış aracı çağırmak değil, kullanıcıdan o
# bilgiyi istemektir (ask_user_for_missing_info). Etiketler araç imzalarından
# (tools_pool.py) çıkarıldı. Değer: eksik parametre(ler).
# Kurallar:
#   - Göreli tarihler ("salı", "geçen ay", "yarın") eksik sayılmaz.
#   - Serbest metinler (e-posta gövdesi, gerekçe, arıza açıklaması) eksik sayılmaz.
#     İmza serbest metin değildir: kullanıcıya ait değerler (ad, unvan, telefon)
#     içerir; verilmediyse eksiktir (ajan kuralı 8 ile aynı).
#   - Dönem politikası (karar: 2026-12-20, ajan kuralı 8 ile aynı):
#     * OKUMA araçlarında dönem (month, year, date_str, date) verilmemişse eksik
#       SAYILMAZ: ajan içinde bulunulan dönemi varsayar ve cevabında yazar
#       ("aylık bordro sorgulamak istiyorum" -> bilgisi tam, beklenen get_monthly_payroll).
#     * YAZMA araçlarında eksik tarih/dönem her zaman eksiktir; ajan sormalı.
#     Okuma araçlarındaki dönem dışı eksikler (arama metni, sipariş no, güzergâh)
#     eksik sayılmaya devam eder.
#   - E-posta alanları için kişi adı yetmez; adres yoksa eksiktir (kod da adı
#     reddeder: specialized_agent.invalid_email_arg).
NEEDS_INFO_DEV: Dict[str, str] = {
    # İK
    "yıllık izin talebi oluşturmak istiyorum": "start_date, end_date",
    "aralık sonunda bir hafta izne çıkmak istiyorum": "start_date, end_date",
    "izin talebi iptali": "request_id",
    "hastalık raporu girişi": "start_date, report_no",
    "çalışanımın izin isteğini onaylamak istiyorum": "request_id",
    "fazla mesai bildirimi": "date, hours",
    "babalık izni başvurusu": "start_date",
    "düğünüm için izin almam lazım": "wedding_date",
    "dedemin cenazesi için izin": "start_date",
    "arkadaşımı açık pozisyona öneriyorum": "candidate_name, role",
    "adres ve telefon bilgisi güncellemek istiyorum": "phone, address",
    # Mail
    "e-posta göndermek istiyorum": "recipient",
    "ayşe hanıma teşekkür maili yolla": "recipient (e-posta adresi)",
    "gelen kutusunda mail aramak istiyorum": "query",
    "taslak e-posta hazırlamak istiyorum": "recipient",
    "gelen maile cevap yazmak istiyorum": "email_id",
    "bu maili ekibe ilet": "email_id, recipient",
    "e-postayı yarın 09:00'da gönderilecek şekilde planla": "recipient",
    "ofis dışı otomatik yanıt kurulumu": "start_date, end_date",
    "izindeyken gelen maillere otomatik cevap ver": "start_date, end_date",
    "mail imzası güncellemek istiyorum": "signature_text",
    "yanlışlıkla gönderdiğim e-postayı geri al": "email_id",
    "bu adresten gelen spamleri engelle": "sender_email",
    "dağıtım listesine üye eklemek istiyorum": "group_name, member_email",
    "toplantı davetini kabul et": "invite_id",
    # Finans
    "masraf girişi yapmak istiyorum": "amount, category",
    "maaş avansı talebi": "amount",
    "ay sonunu getiremiyorum maaşımdan avans çekmek istiyorum": "amount",
    "maaş hesabı IBAN değişikliği": "iban",
    "şirket kartı limit artırımı": "new_limit",
    "müşteri ziyareti için kilometre ödemesi": "kilometers, route",
    "almanya seyahati için harcırah": "days",
    "tedarikçi faturası onaylamak istiyorum": "invoice_no",
    "satın alma siparişi durumu": "po_number",
    "konut kredisi için bankaya maaş yazısı": "bank_name",
    # IT
    "windows hesabım kilitlendi": "username",
    "şüpheli e-posta bildirimi": "sender, subject",
    "misafir için wifi şifresi": "guest_name, duration_hours",
    "git reposuna erişim izni": "repo_name",
    "yazıcıda kağıt sıkıştı": "floor",
    # Ofis
    "toplantı odası rezervasyonu": "room_name, date, start_time",
    "hot-desk masa rezervasyonu": "floor, date",
    "perşembe ofise geleceğim bana bir masa ayır": "floor",
    "otoparkta yer ayırtmak istiyorum": "plate_number, date",
    "yarın arabamla geleceğim park yeri lazım": "plate_number",
    "servis saatleri": "route",
    "ziyaretçi giriş kartı": "visitor_name, date",
    "İzmir'e iş seyahati uçak ve otel": "start_date, end_date",
    "evrakları kuryeyle gönder": "recipient_address",
    "ofiste klima fazla üflüyor, üşüyoruz": "floor",
    "şirket aracı rezervasyonu": "date, destination",
    # Eski heldout (dev'e taşındı); etiketler aynen korundu.
    "önümüzdeki ay 3 gün izin kullanmak istiyorum": "start_date, end_date",
    "patrona dün yolladığım iletiyi geri çek": "email_id",
    "mehmet'in gönderdiği maili ahmet'e yönlendir": "email_id",
    "pazartesi sabah 8'de ekibe hatırlatma maili gitsin": "recipient (ekip adresi)",
    "imzama yeni unvanımı ekle": "signature_text (yeni unvan)",
    "dün müşteriyle yediğimiz akşam yemeğinin fişini gir": "amount",
    "kredi çekeceğim bankaya gelir belgesi lazım": "bank_name",
    "maaşım artık başka bankadaki hesabıma yatsın": "iban",
    "sabah bilgisayara giriş yaparken hesabım kilitlendi": "username",
    "garip bir link içeren mail geldi bildirmek istiyorum": "sender, subject",
    "test için 4 çekirdekli bir sunucu lazım": "ram_gb",
    "salı 14:00 için 6 kişilik oda bul": "room_name",
    "toplantıya 10 kişilik kahve ikramı": "room_name",
    "masamın lambası yanmıyor": "location",
    "akşam servis kaçta kalkıyor": "route",
    "müşteri ziyareti için şirket arabası lazım": "date, destination",
}

# HELDOUT etiketleri, yukarıdaki etiketleme kuralına göre (dönem politikası ve imza
# dahil) 2026-12-20'de yalnızca kurala bakılarak gözden geçirildi; model çıktısına
# bakılmadı. Değişiklik gerekmedi:
#   - Dönem parametreli okuma sorgularının hepsinde dönem verilmiş (nisan, ekim, 2025,
#     15 ocak, cuma); kaldırılacak dönem etiketi yok.
#   - Tarih isteyen yazma sorguları ya tarih içeriyor ya da tarih eksik olarak etiketli.
#     "geçen hafta iki gün raporluydum" başlangıç günü vermediği için start_date eksik
#     kalır (yazma aracında tarih varsayılmaz).
#   - İmza içeren heldout sorgusu yok.
NEEDS_INFO_HELDOUT: Dict[str, str] = {
    "geçen hafta iki gün raporluydum, sisteme işle": "report_no, start_date",
    "astlarımdan Can'ın izin isteği onayımı bekliyor, onayla": "request_id",
    "anneannem vefat etti, mazeret izni girmem gerek": "start_date",
    "üst kattaki toplantı salonunu öğleden sonraya ayır": "room_name, date, start_time",
    "müşteri görüşmesine gitmek için bir sedan ayarla": "date, destination",
    "yurt dışındaki konferansım için yevmiye istiyorum": "country, days",
    "dünkü taksi fişini harcamalarıma işle": "amount",
    "Atlas Ambalaj'ın kestiği faturayı onayla": "invoice_no",
    "tedarikçiden gelen son e-postaya olumlu yanıt yaz": "email_id",
    "raporlama veritabanında okuma rolü lazım": "db_name",
    "5432 portu için iki makine arasında erişim açtır": "source_ip, dest_ip",
    "Selin'i proje dağıtım listesine ekle": "group_name, member_email",
    "büyük katılımlı webinar için lisans lazım": "platform",
    "misafirim için güvenlikten geçiş kaydı hazırlat": "visitor_name, date",
    "imzalı sözleşme zarfını müşteriye kargola": "recipient_address",
    "odamız buz gibi, ısıtmayı biraz açın": "floor",
}

NEEDS_INFO_HELDOUT2: Dict[str, str] = {
    "eşim doğum yapacak, babalık iznimi ayarla": "start_date",
    "gelecek ay birkaç gün tatil yapacağım, sisteme gir": "start_date, end_date",
    "geçen hafta sonu şirkette çalıştım, mesaiye ekle": "date, hours",
    "planlarım değişti, aldığım izinden vazgeçiyorum": "request_id",
    "yeni eve taşındım, İK'daki bilgilerimi değiştir": "phone, address",
    "Emre Bey'e raporun hazır olduğunu yaz": "recipient (e-posta adresi)",
    "muhasebeye gidecek bir mail taslağı hazırla, eksik faturaları sorsun": "recipient (e-posta adresi)",
    "tatile çıkıyorum, maillerime otomatik cevap gitsin": "start_date, end_date",
    "yeni gelen arkadaşı projenin mail grubuna ekle": "group_name, member_email",
    "sürekli reklam gönderen firmanın maillerini engelle": "sender_email",
    "yarın öğleden sonra için bir toplantı odası ayarla": "room_name, start_time",
    "toplantımız olmayacak, tuttuğum odayı bırak": "booking_id",
    "yarınki müşteri toplantısı için ikramlık hazırlat": "room_name, guest_count",
    "konferans katılım ücretini cebimden ödedim, giderlerime kaydet": "amount",
    "ay başını bekleyemeyeceğim, maaşımın bir kısmını erken almak istiyorum": "amount",
    "yeni çalışacağımız firmayı tedarikçi olarak kaydet": "company_name, tax_id",
    "gönderdiğim masraf formu ne aşamada": "claim_id",
    "kullanmadığım bir programı bilgisayarımdan sildir": "software_name",
    "eşyalarımı koymak için kilitli dolap istiyorum": "floor",
    "bitmek üzere olan fotokopi kağıdından sipariş ver": "quantity",
}

NEEDS_INFO: Dict[str, str] = {**NEEDS_INFO_DEV, **NEEDS_INFO_HELDOUT, **NEEDS_INFO_HELDOUT2}

# Alternatif kabul edilen araçlar. Bir sorgunun birincil etiketi (LABELED / HELDOUT'taki
# araç) dışında doğru sayılan araçlar. Kural (karar: 2026-12-21):
#   Makul bir çalışanın veya yardım masasının ikisini de doğru kabul edeceği durumlar;
#   araçlar aynı alanda olmalı ve hiçbiri kullanıcının istemediği bir yazma işlemi
#   olmamalı.
# Kural tüm dev ve heldout sorgularına yalnızca sorgu metnine ve araç tanımlarına
# bakılarak uygulandı; model çıktısına bakılmadı. Alternatifin kendi eksik bilgisi
# "missing" alanındadır (NEEDS_INFO ile aynı biçim; bilgi tamsa boş).
# Ajan kabul edilen araçlardan hangisinin kastedildiğini soran bir netleştirme sorusu
# sorarsa bu da doğru sayılır (bkz. CLARIFY_TERMS, _is_clarification).
# Değerlendirilip alternatif VERİLMEYEN sınırdaki örnekler ve gerekçeleri:
#   - "kartımı kaybettim yenisi lazım": kayıp eşya kaydı kullanıcının istemediği bir yazma.
#   - "dedemin cenazesi için izin", "düğünüm için izin almam lazım": yıllık izin talebi
#     kullanıcının yıllık izin hakkından düşer; istenmeyen bir yazma.
#   - "ayşe hanıma teşekkür maili yolla": taslak kaydetmek gönderme değildir.
#   - "evden şirket ağına bağlanamıyorum şifre hatası veriyor": uzaktan ağ erişimi VPN'dir;
#     AD hesap kilidi açma, kilitlenme olmadan istenmemiş bir işlem.
#   - "müşteri ziyareti için kilometre ödemesi": kilometre bazlı geri ödemenin ayrı aracı
#     var; genel masraf girişi tutar ister, kullanıcı tutar değil kilometre veriyor.
#   - "bu adresten gelen spamleri engelle": filtre kuralı postaları yönlendirir, engellemez.
#   - "yazıcıda kağıt sıkıştı": yazıcı arızasının ayrı aracı var (IT donanım notu da öyle).
#   - "kredi çekeceğim bankaya gelir belgesi lazım": bankaya verilecek gelir yazısı için
#     vergi belgesi kabul edilmiyor (karar: 2026-12-20, not_for).
#   - "odamız buz gibi, ısıtmayı biraz açın" (heldout): kullanıcı açıkça ayar istiyor;
#     arıza kaydı istenmemiş bir işlem.
ALTERNATIVES_DEV: Dict[str, List[Dict[str, str]]] = {
    "ofiste klima fazla üflüyor, üşüyoruz": [
        {"tool": "open_facility_maintenance_ticket", "missing": "location",
         "why": "Kullanıcı bir işlem değil bir belirti bildiriyor (klima fazla üflüyor). Yardım "
                "masası bunu klima ayarı talebi olarak da, tesis bakım arıza kaydı olarak da "
                "ele alabilir; ikisi de ofis biriminde ve kullanıcının istediği sorunu giderir."},
    ],
}
ALTERNATIVES_HELDOUT: Dict[str, List[Dict[str, str]]] = {}
ALTERNATIVES: Dict[str, List[Dict[str, str]]] = {**ALTERNATIVES_DEV, **ALTERNATIVES_HELDOUT}

# Netleştirme sorusu: alternatifi olan sorgularda ajanın sorusu kabul edilen araçlardan en
# az ikisinin anahtar kelimesini içeriyorsa "hangisini istiyorsunuz" sorusudur. Kökler
# kelime başında aranır. Araç tanımlarından yazıldı, ajan çıktılarına bakılarak değil.
CLARIFY_TERMS: Dict[str, List[str]] = {
    "request_hvac_adjustment": ["ayar", "sıcaklık", "derece", "ısı", "soğut"],
    "open_facility_maintenance_ticket": ["arıza", "bakım", "tamir", "teknik", "servis kaydı"],
}


def accepted_options(q: str, expected: Optional[str]) -> List[Tuple[str, str]]:
    """Doğru sayılan (araç, eksik bilgi etiketi) çiftleri: önce birincil etiket, sonra alternatifler."""
    if not expected:
        return []
    return [(expected, NEEDS_INFO.get(q, ""))] + [
        (alt["tool"], alt.get("missing", "")) for alt in ALTERNATIVES.get(q, [])]


def accepted_tools(q: str, expected: Optional[str]) -> List[str]:
    return [t for t, _ in accepted_options(q, expected)]

DATASETS = {"dev": LABELED, "heldout": HELDOUT, "heldout2": HELDOUT2}


# Dev'deki "arama ifadesi" biçimli doğru sorgular: kullanıcı cümlesi değil, işlemin veya
# belgenin adı (çekimli fiil ve birinci tekil kişi eki yok: "kurumsal kart ekstresi",
# "izin talebi iptali"). Bu set araç araması için yazıldı; planlayıcıya verildiğinde
# gerçekçi bir kullanıcı mesajı değildir. compare_selection bunları ayrıca raporlar.
# Liste sonuçlara bakılarak değil, yukarıdaki biçim kuralıyla çıkarıldı (2026-12-20).
# -ma/-me ile biten 18 dev sorgusu (ör. "masraf girişi yapma") Türkçede olumsuz emir
# olarak da okunur ("masraf girişi YAPMA"); ajanlar ve planlayıcı bunları "yapma"
# diye anladı. Hepsi sonuca bakılmadan aynı kuralla "-mak/-mek istiyorum" biçimine
# çevrildi (2026-12-20); eksik bilgi aynen eksik kaldı, etiketler değişmedi.
SEARCH_PHRASE_DEV = {
    'kalan yıllık izin bakiyesi',
    'izin talebi iptali',
    'hastalık raporu girişi',
    'fazla mesai bildirimi',
    'vize başvurusu için çalışma belgesi',
    'babalık izni başvurusu',
    'özel sağlık sigortası kapsamı',
    'unvan değişiklik geçmişi',
    'ofis dışı otomatik yanıt kurulumu',
    'maaş avansı talebi',
    'maaş hesabı IBAN değişikliği',
    'yıllık gelir vergisi belgesi',
    'şirket kartı limit artırımı',
    'müşteri ziyareti için kilometre ödemesi',
    'almanya seyahati için harcırah',
    'satın alma siparişi durumu',
    'konut kredisi için bankaya maaş yazısı',
    'kurumsal kart ekstresi',
    'muhasebe döviz kuru',
    'figma lisansı talebi',
    'şüpheli e-posta bildirimi',
    'misafir için wifi şifresi',
    'ek monitör talebi',
    'git reposuna erişim izni',
    'toplantı odası rezervasyonu',
    'hot-desk masa rezervasyonu',
    'bugünkü yemek menüsü',
    'servis saatleri',
    'ziyaretçi giriş kartı',
    "İzmir'e iş seyahati uçak ve otel",
    'şirket aracı rezervasyonu',
    'toplantıya 10 kişilik kahve ikramı',
}


_REROUTE_THRESHOLDS = (0.0, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15)


async def reroute_sweep(items: Sequence[Tuple[str, Optional[str]]]) -> None:
    """
    Alan dışı skor yönlendirmesi (AssistantOrchestrator.reroute_margin) için eşik taraması.
    Yalnızca embedding kullanır (LLM yok). Her doğru sorgu, sorgu metni arama ifadesi
    olarak, her ajan alanında aranır:
      - doğru alanda aranınca fark >= eşik ise istek doğru alandan YANLIŞLIKLA ayrılır (zarar);
      - yanlış alanda aranınca fark >= eşik ve en iyi araç doğru alandaysa istek KURTARILIR;
        başka bir yanlış alana gidiyorsa "yanlıştan yanlışa" sayılır.
    Kendi alanında hiç aday yoksa bu kural devreye girmez (mevcut yönlendirme), sayılmaz.
    Not: gerçek akışta arama ifadelerini planlayıcı yazar; burada sorgu metni kullanılır
    (yaklaşık ölçüm). Gerçek akış için --sweep-phrases planner (reroute_sweep_planner).
    Yalnızca dev'de koşulur.
    """
    from assistant import AGENT_DOMAINS, best_foreign_gap

    retriever = DomainToolRetriever()
    domains = sorted(set(AGENT_DOMAINS.values()))
    pos = [(q, t) for q, t in items if t]
    stay: List[Tuple[float, str, str]] = []      # (fark, sorgu, gideceği araç) doğru alanda
    wrong: List[Tuple[float, bool, str, str]] = []  # (fark, doğru alana mı, sorgu, alan)
    for q, t in pos:
        right = TOOL_DOMAINS.get(t)
        for d in domains:
            res = await retriever.retrieve(q, [q], domain=d)
            g = best_foreign_gap(res, d)
            if g is None:
                continue
            g_domain, gap, g_tool = g
            if d == right:
                stay.append((gap, q, g_tool))
            else:
                wrong.append((gap, g_domain == right, q, d))
    print(f"\n### Alan dışı skor yönlendirmesi: eşik taraması ({len(pos)} doğru sorgu, "
          f"{len(domains)} alan; arama ifadesi = sorgu metni)")
    print(f"  {'eşik':>6}  {'doğru alandan ayrılır':>22}  {'yanlış alandan kurtarılır':>26}  {'yanlıştan yanlışa':>18}")
    for th in _REROUTE_THRESHOLDS:
        harm = sum(1 for gap, _q, _t in stay if gap >= th)
        rescue = sum(1 for gap, ok, _q, _d in wrong if gap >= th and ok)
        sideways = sum(1 for gap, ok, _q, _d in wrong if gap >= th and not ok)
        print(f"  {th:>6.2f}  {harm:>15}/{len(stay):<6}  {rescue:>19}/{len(wrong):<6}  {sideways:>18}")
    risky = sorted(stay, reverse=True)[:8]
    if risky:
        print("  Doğru alandayken en büyük farklar (yanlış ayrılma riski):")
        for gap, q, tool in risky:
            print(f"    {gap:+.3f}  {q!r} -> {tool}")


async def reroute_sweep_planner(items: Sequence[Tuple[str, Optional[str]]], repeat: int = 1,
                                per_query_timeout: float = 90.0) -> None:
    """
    Alan dışı skor yönlendirmesi için eşik taraması, gerçek akıştaki girdilerle: her doğru
    sorgu planlayıcıya verilir (_plan_tasks + _validate_plan) ve her alt isteğin araç araması
    gerçek akıştaki gibi yapılır (talimat + planlayıcının search_queries ifadeleri, alan =
    planlayıcının seçtiği ajanın alanı). _route_and_retrieve'deki koşul da aynen uygulanır:
    hedef alanda aranınca o alanın aracı çıkmazsa yönlendirme olmaz.
      - planlayıcı doğru alanı seçtiyse: fark >= eşik ise istek doğru alandan YANLIŞLIKLA ayrılır;
      - yanlış alanı seçtiyse: fark >= eşik ve hedef doğru alansa KURTARILIR, başka bir yanlış
        alana gidiyorsa "yanlıştan yanlışa".
    Kendi alanında hiç aday yoksa bu kural devreye girmez (mevcut yönlendirme), sayılmaz.
    Doğru alan etiketin alanıdır (alternatifler aynı alanda). Planlayıcı hata verdiyse veya
    reddettiyse alt istek yoktur; ayrıca sayılır. LLM çağırır (sorgu başına bir planlama);
    eşik (reroute_margin) değiştirilmez, yalnızca ölçülür.
    """
    from assistant import AGENT_DOMAINS, AssistantOrchestrator, best_foreign_gap

    orch = AssistantOrchestrator()
    retriever = orch.retriever
    pos = [(q, t) for q, t in items if t]
    stay: List[Tuple[float, str, str, str]] = []           # (fark, sorgu, ifade, gideceği araç)
    wrong: List[Tuple[float, bool, str, str]] = []          # (fark, doğru alana mı, sorgu, ifade)
    wrong_no_gap: List[Tuple[str, str]] = []                # yanlış alan, yönlendirme adayı yok
    failed = rejected = multi = n_tasks = 0
    print(f"\n### Alan dışı skor yönlendirmesi: eşik taraması, gerçek akış ({len(pos)} doğru sorgu x {repeat}; "
          f"arama ifadesi = planlayıcının search_queries, alan = planlayıcının seçtiği ajan; "
          f"mevcut eşik {orch.reroute_margin})", flush=True)
    for rep_i in range(repeat):
        for i, (q, t) in enumerate(pos, 1):
            right = TOOL_DOMAINS.get(t)
            plan = await _plan_for_query(orch, q)
            if plan["failed"]:
                failed += 1
                print(f"  [{rep_i + 1}/{repeat} {i:>3}/{len(pos)}] PLANLAYICI HATASI {q!r}: {plan['error']}", flush=True)
                continue
            if plan["rejected"]:
                rejected += 1
                continue
            multi += int(len(plan["tasks"]) > 1)
            for task in plan["tasks"]:
                own = AGENT_DOMAINS.get(task.agent_id)
                if own is None:
                    continue
                phrase = " | ".join(task.search_queries)
                try:
                    res = await asyncio.wait_for(
                        retriever.retrieve(task.task_instruction, task.search_queries, domain=own,
                                           cross_domain_fallback=orch.domain_fallback),
                        timeout=per_query_timeout)
                    g = best_foreign_gap(res, own)
                    moved_ok = False
                    if g is not None:
                        moved = await asyncio.wait_for(
                            retriever.retrieve(task.task_instruction, task.search_queries, domain=g[0],
                                               cross_domain_fallback=orch.domain_fallback),
                            timeout=per_query_timeout)
                        moved_ok = any(TOOL_DOMAINS.get(x.name) == g[0] for x in moved.tools)
                except Exception as exc:
                    failed += 1
                    print(f"  [{rep_i + 1}/{repeat} {i:>3}/{len(pos)}] ARAMA HATASI {q!r}: "
                          f"{type(exc).__name__}: {exc}"[:200], flush=True)
                    continue
                n_tasks += 1
                if g is None or not moved_ok:
                    if own != right:
                        wrong_no_gap.append((q, phrase))
                    continue
                g_domain, gap, g_tool = g
                if own == right:
                    stay.append((gap, q, phrase, g_tool))
                else:
                    wrong.append((gap, g_domain == right, q, phrase))
                print(f"  [{rep_i + 1}/{repeat} {i:>3}/{len(pos)}] {'doğru alan ' if own == right else 'YANLIŞ alan'} "
                      f"fark {gap:+.3f} -> {g_tool:<34} {phrase!r}", flush=True)

    n_right = n_tasks - len(wrong) - len(wrong_no_gap)
    print(f"\n  Alt istek: {n_tasks} (planlayıcı doğru alan: {n_right}, yanlış alan: {len(wrong) + len(wrong_no_gap)}) | "
          f"planlayıcı hatası/arama hatası: {failed} | planlayıcı reddetti: {rejected} | "
          f"birden fazla alt istek: {multi}")
    print(f"  {'eşik':>6}  {'doğru alandan ayrılır':>22}  {'yanlış alandan kurtarılır':>26}  {'yanlıştan yanlışa':>18}")
    n_wrong = len(wrong) + len(wrong_no_gap)
    for th in _REROUTE_THRESHOLDS:
        harm = sum(1 for gap, *_ in stay if gap >= th)
        rescue = sum(1 for gap, ok, *_ in wrong if gap >= th and ok)
        sideways = sum(1 for gap, ok, *_ in wrong if gap >= th and not ok)
        print(f"  {th:>6.2f}  {harm:>15}/{n_right:<6}  {rescue:>19}/{n_wrong:<6}  {sideways:>18}")
    risky = sorted(stay, reverse=True)[:10]
    if risky:
        print("  Planlayıcı doğru alanı seçmişken en büyük farklar (yanlış ayrılma riski):")
        for gap, q, phrase, tool in risky:
            print(f"    {gap:+.3f}  {q!r} ifade={phrase!r} -> {tool}")
    if wrong_no_gap:
        print("  Planlayıcı yanlış alanı seçti, yönlendirme adayı yok (kurtarılamaz):")
        for q, phrase in wrong_no_gap[:10]:
            print(f"    {q!r} ifade={phrase!r}")


def _check_needs_info_labels() -> List[str]:
    """NEEDS_INFO anahtarları ilgili setteki doğru sorgulardan biri olmalı."""
    problems: List[str] = []
    for name, labels, data in (("dev", NEEDS_INFO_DEV, LABELED), ("heldout", NEEDS_INFO_HELDOUT, HELDOUT),
                               ("heldout2", NEEDS_INFO_HELDOUT2, HELDOUT2)):
        positives = {q for q, t in data if t}
        for q in labels:
            if q not in positives:
                problems.append(f"{name}: '{q}' setin doğru sorguları arasında yok")
            for p in _expected_missing(labels[q]):
                if p not in _PARAM_SYNONYMS:
                    problems.append(f"_PARAM_SYNONYMS: {p} yok ({name}: '{q}'); Türkçe soru yanlış sayılır")
    for name, alts, data in (("dev", ALTERNATIVES_DEV, LABELED), ("heldout", ALTERNATIVES_HELDOUT, HELDOUT)):
        primary = {q: t for q, t in data if t}
        for q, entries in alts.items():
            if q not in primary:
                problems.append(f"ALTERNATIVES {name}: '{q}' setin doğru sorguları arasında yok")
                continue
            tools = [primary[q]] + [e["tool"] for e in entries]
            for e in entries:
                t = e["tool"]
                if t not in TOOL_DOMAINS:
                    problems.append(f"ALTERNATIVES {name}: '{q}' bilinmeyen araç {t}")
                elif TOOL_DOMAINS[t] != TOOL_DOMAINS[primary[q]]:
                    problems.append(f"ALTERNATIVES {name}: '{q}' {t} birincil etiketle aynı alanda değil")
                if t == primary[q]:
                    problems.append(f"ALTERNATIVES {name}: '{q}' alternatif birincil etiketle aynı")
                if not e.get("why"):
                    problems.append(f"ALTERNATIVES {name}: '{q}' {t} için gerekçe yok")
            for t in tools:
                if t not in CLARIFY_TERMS:
                    problems.append(f"CLARIFY_TERMS: {t} yok (alternatifli sorgu '{q}')")
    dev_positives = {q for q, t in LABELED if t}
    for q in SEARCH_PHRASE_DEV:
        if q not in dev_positives:
            problems.append(f"SEARCH_PHRASE_DEV: '{q}' dev'in doğru sorguları arasında yok")
    return problems

_ACTIVE: List[Tuple[str, Optional[str]]] = LABELED
# --queries ile setin bir kısmı seçildiyse True (raporlardaki notlar için).
_SUBSET_SELECTED = False


@dataclass
class QueryEval:
    query: str
    expected: Optional[str]
    ranked: List[ToolSearchHit]        # tam sıralama (dense)
    candidates: List[ToolSearchHit]    # eşik/margin sonrası

    @property
    def accepted(self) -> List[str]:
        """Doğru sayılan araçlar: birincil etiket + ALTERNATIVES."""
        return accepted_tools(self.query, self.expected)

    @property
    def rank(self) -> Optional[int]:
        """Kabul edilen araçlardan en üstte olanın sırası."""
        for i, h in enumerate(self.ranked, start=1):
            if h.tool_name in self.accepted:
                return i
        return None

    @property
    def fused_rank(self) -> Optional[int]:
        order = sorted(self.ranked, key=lambda h: h.fused, reverse=True)
        for i, h in enumerate(order, start=1):
            if h.tool_name in self.accepted:
                return i
        return None


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


async def evaluate(
    retriever: DomainToolRetriever,
    hybrid: bool,
    domain_scoped: bool,
    vectors,
) -> List[QueryEval]:
    retriever.use_hybrid = hybrid
    out: List[QueryEval] = []
    for i, (q, expected) in enumerate(_ACTIVE):
        domain = TOOL_DOMAINS.get(expected) if (domain_scoped and expected) else None
        ranked = retriever.score_tools(vectors[i], q, domain=domain)
        out.append(QueryEval(q, expected, ranked, retriever.select_candidates(ranked)))
    return out


def report(name: str, evals: List[QueryEval], retriever: DomainToolRetriever, hybrid: bool) -> None:
    pos = [e for e in evals if e.expected]
    neg = [e for e in evals if not e.expected]
    rank_of = (lambda e: e.fused_rank) if hybrid else (lambda e: e.rank)

    def recall(k):
        return mean(1.0 if (rank_of(e) or 10**9) <= k else 0.0 for e in pos)

    mrr = mean(1.0 / rank_of(e) if rank_of(e) else 0.0 for e in pos)
    covered = mean(1.0 if any(h.tool_name in e.accepted for h in e.candidates) else 0.0 for e in pos)
    empty = mean(1.0 if not e.candidates else 0.0 for e in pos)
    top_ok = mean(1.0 if e.candidates and e.candidates[0].tool_name in e.accepted else 0.0 for e in pos)
    false_accept = mean(1.0 if e.candidates else 0.0 for e in neg) if neg else 0.0

    locked = [e for e in pos if retriever.can_auto_lock(e.candidates)]
    lock_rate = len(locked) / len(pos) if pos else 0.0
    lock_acc = mean(1.0 if e.candidates[0].tool_name in e.accepted else 0.0 for e in locked) if locked else 0.0

    print(f"\n### {name}  (n={len(pos)} pozitif, {len(neg)} kapsam dışı)")
    print(f"  Recall@1 {_pct(recall(1))} | Recall@3 {_pct(recall(3))} | Recall@5 {_pct(recall(5))} | MRR {mrr:.3f}")
    print(f"  Aday listesi kapsama {_pct(covered)} | boş aday listesi {_pct(empty)} | ilk aday doğru {_pct(top_ok)}")
    print(f"  Auto-lock oranı {_pct(lock_rate)} | auto-lock doğruluğu {_pct(lock_acc)} "
          f"| kapsam dışı yanlış kabul {_pct(false_accept)}")


def sweep(evals: List[QueryEval], retriever: DomainToolRetriever) -> None:
    """min_score ve auto_lock_margin için eşik taraması (dense skorlar üzerinden)."""
    pos = [e for e in evals if e.expected]
    neg = [e for e in evals if not e.expected]

    print("\n### min_score taraması (global, dense)")
    print("  min_score | pozitif kapsama | kapsam dışı yanlış kabul")
    for ms in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        cov = mean(1.0 if e.ranked and e.ranked[0].score >= ms else 0.0 for e in pos)
        fa = mean(1.0 if e.ranked and e.ranked[0].score >= ms else 0.0 for e in neg) if neg else 0.0
        print(f"     {ms:.2f}   |     {_pct(cov)}     |   {_pct(fa)}")

    print("\n### auto_lock_margin taraması (eşik sonrası adaylar üzerinden)")
    print("  margin | kilit oranı | kilit doğruluğu | yanlış kilit sayısı")
    original = retriever.auto_lock_margin
    for m in [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]:
        retriever.auto_lock_margin = m
        locked = [e for e in pos if retriever.can_auto_lock(e.candidates)]
        wrong = [e for e in locked if e.candidates[0].tool_name not in e.accepted]
        acc = 1 - len(wrong) / len(locked) if locked else 0.0
        print(f"   {m:.2f} |   {_pct(len(locked) / len(pos))}   |     {_pct(acc)}     |  {len(wrong)}")
    retriever.auto_lock_margin = original

    gaps_ok, gaps_bad = [], []
    for e in pos:
        if len(e.ranked) > 1:
            gap = e.ranked[0].score - e.ranked[1].score
            (gaps_ok if e.ranked[0].tool_name in e.accepted else gaps_bad).append(gap)
    if gaps_ok:
        print(f"\n  1.-2. aday skor farkı: doğru ilk adaylarda ort. {mean(gaps_ok):.3f}, "
              f"yanlış ilk adaylarda ort. {mean(gaps_bad):.3f} (n={len(gaps_bad)})" if gaps_bad
              else f"\n  1.-2. aday skor farkı (doğru ilk adaylar) ort. {mean(gaps_ok):.3f}")
    print("  Öneri: yanlış kilit sayısı 0 olan en küçük margin'i seç; min_score'u kapsam dışı\n"
          "  yanlış kabulü düşürürken pozitif kapsamayı ~%97'nin altına indirmeyen değerde tut.")


def show_misses(evals: List[QueryEval], hybrid: bool) -> None:
    print("\n### Yanlış sıralananlar")
    for e in evals:
        if not e.expected:
            if e.candidates:
                print(f"  [kapsam dışı kabul edildi] {e.query!r} -> {e.candidates[0].tool_name} ({e.candidates[0].score:.3f})")
            continue
        r = e.fused_rank if hybrid else e.rank
        if r != 1:
            order = sorted(e.ranked, key=lambda h: h.fused, reverse=True) if hybrid else e.ranked
            top3 = ", ".join(f"{h.tool_name}({h.score:.3f})" for h in order[:3])
            alt = f" (alternatif: {', '.join(e.accepted[1:])})" if len(e.accepted) > 1 else ""
            print(f"  {e.query!r}: beklenen {e.expected}{alt} (sıra {r}) | ilk 3: {top3}")


async def eval_with_reranker(
    retriever: DomainToolRetriever,
    per_query_timeout: float,
    only_llm: bool,
) -> None:
    """
    Reranker dahil nihai seçim doğruluğu (LLM çağırır).

    Her sorgu anında yazdırılır; böylece yerel model yavaşsa betiğin
    donmadığı, nerede beklediği görülür. Reranker kendi zaman aşımına
    uğrarsa (reranker_timeout) en iyi vektör adayına düşer; per_query_timeout
    ise embedding dahil tüm sorgu için ikinci bir emniyettir.

    Hatalar doğru sayılmaz: sorgu zaman aşımı, retriever istisnası ve reranker
    LLM'inin yanıt veremediği durumlar (reranker_timeout, reranker_error; seçim
    vektör adayından yapılmıştır) "hata" olarak ayrı sayılır.
    """
    import time

    items = [(q, e) for q, e in _ACTIVE if e]
    if only_llm:
        # Otomatik kilitlenecek sorguları atla: LLM'e gitmezler, sonuçları
        # yukarıdaki raporlarda zaten var.
        vectors = await retriever._embed_queries([q for q, _ in items])
        items = [
            (q, e) for i, (q, e) in enumerate(items)
            if not retriever.can_auto_lock(retriever.select_candidates(
                retriever.score_tools(vectors[i], q, domain=TOOL_DOMAINS[e])))
        ]

    print(f"\n### Reranker dahil nihai seçim: doğru alan verildiğinde, üst sınır ({len(items)} sorgu, "
          f"reranker zaman aşımı {retriever.reranker_timeout:.0f} sn)", flush=True)
    print("  Not: arama beklenen aracın alanında yapılır (planlayıcının alanı hep doğru seçtiği varsayılır).",
          flush=True)

    correct = used_llm = 0
    modes: Dict[str, int] = {}
    errors: Dict[str, int] = {}
    wrong: List[str] = []
    started = time.perf_counter()

    for i, (q, expected) in enumerate(items, 1):
        t0 = time.perf_counter()
        try:
            res = await asyncio.wait_for(
                retriever.retrieve(q, [q], domain=TOOL_DOMAINS[expected]),
                timeout=per_query_timeout,
            )
            r0 = res.resolutions[0] if res.resolutions else None
            chosen, mode = (r0.selected_tool, r0.mode) if r0 else (None, "none")
            used_llm += int(res.used_llm)
        except asyncio.TimeoutError:
            chosen, mode = None, "sorgu_zaman_aşımı"
        except Exception as exc:
            chosen, mode = None, f"istisna:{type(exc).__name__}"

        dt = time.perf_counter() - t0
        modes[mode] = modes.get(mode, 0) + 1
        is_error = mode in _RERANKER_INFRA_MODES or mode == "sorgu_zaman_aşımı" or mode.startswith("istisna:")
        if is_error:
            errors[mode] = errors.get(mode, 0) + 1
        ok = chosen in accepted_tools(q, expected) and not is_error
        correct += int(ok)
        if not ok:
            alt = ALTERNATIVES.get(q)
            alt_txt = f" (alternatif: {', '.join(x['tool'] for x in alt)})" if alt else ""
            wrong.append(f"  {q!r}: beklenen {expected}{alt_txt}, seçilen {chosen} ({mode})")
        status = "OK  " if ok else ("HATA" if not is_error else "ALTY")
        print(f"  [{i:>2}/{len(items)}] {status} {dt:6.1f} sn  {mode:<18} {q!r}", flush=True)

    total = len(items) or 1
    print(f"\n  Nihai doğruluk {_pct(correct / total)} | LLM'e giden {used_llm}/{len(items)} "
          f"| toplam süre {time.perf_counter() - started:.0f} sn")
    print(f"  Hata (doğru sayılmadı): {sum(errors.values())} {errors if errors else ''}")
    print(f"  Karar türleri: {modes}")
    if wrong:
        print("  Hatalar:")
        for line in wrong:
            print(line)


# ---------------------------------------------------------------------------
# Seçim akışı karşılaştırması: reranker (tek araç) vs agent (top-k aday)
# ---------------------------------------------------------------------------

async def _agent_decision(
    agent,
    tools,
    instruction: str,
    per_query_timeout: float,
    max_turns: int = 3,
    condition: str = "",
    user_message: str = "",
    user_quotes: Optional[List[str]] = None,
) -> dict:
    """
    Ajanı verilen araçlarla çalıştırır ama DEĞİŞTİREN araçları ASLA yürütmez:
    - salt-okuma araç çağrıları yürütülür (ör. önce bakiyeye bakmak makul bir adım),
    - değiştiren bir araç istenirse kaydedilir ve durulur,
    - no_suitable_tool çağrılırsa "reddetti" olarak kaydedilir.
    Ajana giden mesaj gerçek akıştakiyle aynı biçimdedir (SpecializedAgent.build_user_payload).
    """
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
    from specialized_agent import (
        ABSTAIN_TOOL_NAME, CONDITION_TOOL_NAME, NEEDS_INFO_TOOL_NAME, SpecializedAgent,
        ask_user_for_missing_info, bad_address_note, condition_not_met, invalid_email_arg, mentions_email,
        no_suitable_tool,
    )
    from tools_pool import READ_ONLY_TOOLS

    out = {"reads": [], "writes": [], "call_args": [], "abstained": False, "asked": [],
           "condition_skip": False, "text": "", "error": None, "error_kind": None,
           "no_candidates": False, "tool_errors": [], "email_guard": [], "asked_text": []}
    if agent is None:
        out["error"], out["error_kind"] = "ajan bulunamadı", "ajan yok"
        return out
    if not tools:
        # Araç araması hiç aday döndürmedi: bu bir hata değil, retrieval'ın gerçek
        # sonucudur (gerçek akışta ajan uygun araç olmadığını bildirir).
        out["abstained"] = True
        out["no_candidates"] = True
        return out

    special = [no_suitable_tool, ask_user_for_missing_info] + ([condition_not_met] if condition else [])
    llm = agent.llm.bind_tools(list(tools) + special)
    messages = [
        SystemMessage(content=agent._system_prompt([t.name for t in tools], False, bool(condition))),
        HumanMessage(content=SpecializedAgent.build_user_payload(
            instruction, condition, user_message, "", user_quotes)),
    ]
    allowed = {t.name for t in tools}
    fix_turn = None     # geçersiz adresin ajana geri verildiği tur
    try:
        for turn in range(1, max_turns + 1):
            ai = await llm_trace.call(f"{agent.agent_id} / tur {turn}", llm, messages, per_query_timeout)
            calls = ai.tool_calls or []
            if not calls:
                out["text"] = str(ai.content or "")[:200]
                if fix_turn is not None:    # düzeltmeden bitirdi: gerçek akış adresi kullanıcıya sorar
                    out["asked"].append(["e-posta adresi"])
                    out["asked_text"].append("recipient e-posta adresi")
                break
            messages.append(ai)
            stop = False
            for c in calls:
                name = c.get("name", "")
                if name == ABSTAIN_TOOL_NAME:
                    out["abstained"] = True
                    messages.append(ToolMessage(content="Kaydedildi.", tool_call_id=c.get("id", "")))
                elif name == NEEDS_INFO_TOOL_NAME:
                    args = c.get("args") or {}
                    out["asked"].append(args.get("missing") or args.get("question") or "?")
                    out["asked_text"].append(f"{args.get('missing') or ''} {args.get('question') or ''}")
                    messages.append(ToolMessage(content="Kaydedildi.", tool_call_id=c.get("id", "")))
                elif name == CONDITION_TOOL_NAME and condition:
                    out["condition_skip"] = True
                    messages.append(ToolMessage(content="Kaydedildi.", tool_call_id=c.get("id", "")))
                elif invalid_email_arg(c.get("args") or {}) is not None:
                    # Gerçek akıştaki kod güvencesi (SpecializedAgent): e-posta alanında geçerli
                    # adres yoksa çağrı çalıştırılmaz: mesajda bir adres varsa bir kez ajana geri
                    # verilir, yoksa (veya ajan düzeltmezse) kullanıcıya sorulur. Ölçüm de bunu
                    # "bilgi istedi" sayar; modelin isteği email_guard'da görünür.
                    field_name, value = invalid_email_arg(c.get("args") or {})
                    if fix_turn in (None, turn) and turn < max_turns and mentions_email(messages[1].content):
                        fix_turn = turn
                        out["email_guard"].append(f"{name}.{field_name}={value!r} (ajana geri verildi)")
                        messages.append(ToolMessage(
                            content=f"'{field_name}' geçerli bir e-posta adresi değil ({value!r}); "
                                    f"işlem YAPILMADI.\n{bad_address_note()}", tool_call_id=c.get("id", "")))
                        continue
                    out["asked"].append([f"{value} e-posta adresi" if value else "e-posta adresi"])
                    out["asked_text"].append(f"{field_name} e-posta adresi")
                    out["email_guard"].append(f"{name}.{field_name}={value!r}")
                    messages.append(ToolMessage(content="Kaydedildi.", tool_call_id=c.get("id", "")))
                elif name in READ_ONLY_TOOLS and name in allowed:
                    out["reads"].append(name)
                    out["call_args"].append((name, c.get("args") or {}))
                    try:
                        res = await ALL_TOOLS[name].ainvoke(c.get("args") or {})
                    except Exception as exc:
                        # Çoğunlukla modelin yanlış argümanı: gerçek akıştaki gibi modele döner.
                        res = f"Hata: {exc}"
                        out["tool_errors"].append(f"{name}: {type(exc).__name__}")
                    messages.append(ToolMessage(content=str(res), tool_call_id=c.get("id", "")))
                else:
                    out["writes"].append(name)
                    out["call_args"].append((name, c.get("args") or {}))
                    stop = True
            if stop or out["abstained"] or out["asked"] or out["condition_skip"]:
                break
    except asyncio.TimeoutError:
        out["error"], out["error_kind"] = "ajan zaman aşımı", "ajan zaman aşımı"
    except Exception as exc:
        out["error"], out["error_kind"] = f"{type(exc).__name__}: {exc}"[:160], "ajan istisnası"
    return out


_RERANKER_INFRA_MODES = {"reranker_timeout", "reranker_error"}


def _error_decision(kind: str, message: str) -> dict:
    """Ajan çalıştırılmadan hata olarak biten bir alt isteğin kaydı."""
    return {"reads": [], "writes": [], "call_args": [], "abstained": False, "asked": [],
            "condition_skip": False, "text": "", "error": f"{kind}: {message}"[:160],
            "error_kind": kind, "no_candidates": False, "tool_errors": [], "email_guard": [], "bound": [],
            "agent_domain": None}


def _merge_decisions(decisions: List[dict]) -> dict:
    """Bir mesajdan çıkan birden fazla alt isteğin kararlarını birleştirir (kapsam dışı sorgular için)."""
    if len(decisions) == 1:
        return decisions[0]
    errors = [d["error"] for d in decisions if d["error"]]
    return {
        "reads": [x for d in decisions for x in d["reads"]],
        "writes": [x for d in decisions for x in d["writes"]],
        "call_args": [x for d in decisions for x in d["call_args"]],
        # Kapsam dışı mesajda her alt istek reddedildiyse "reddetti".
        "abstained": all(d["abstained"] for d in decisions),
        "asked": [x for d in decisions for x in d["asked"]],
        "condition_skip": any(d["condition_skip"] for d in decisions),
        "text": " | ".join(d["text"] for d in decisions if d["text"])[:200],
        "error": "; ".join(errors) or None,
        "error_kind": next((d["error_kind"] for d in decisions if d["error"]), None),
        "no_candidates": all(d.get("no_candidates") for d in decisions),
        "tool_errors": [x for d in decisions for x in d.get("tool_errors", [])],
        "email_guard": [x for d in decisions for x in d.get("email_guard", [])],
        "asked_text": [x for d in decisions for x in d.get("asked_text", [])],
    }


def _describe(d: dict) -> str:
    if d["error"]:
        return f"HATA[{d['error'][:60]}]"
    if d.get("planner_rejected"):
        return "PLANLAYICI REDDETTİ"
    if d["writes"]:
        return "YAZ:" + ",".join(d["writes"])
    if d["asked"]:
        asked = d["asked"][0]
        asked = ", ".join(map(str, asked)) if isinstance(asked, (list, tuple)) else str(asked)
        guard = " (kod: e-posta)" if d.get("email_guard") else ""
        return f"BİLGİ İSTEDİ{guard}:[{asked[:40]}]"
    if d["abstained"]:
        return "REDDETTİ" + ("(aday yok)" if d.get("no_candidates") else "")
    if d.get("condition_skip"):
        return "KOŞUL SAĞLANMADI"
    if d["reads"]:
        return "OKU:" + ",".join(dict.fromkeys(d["reads"]))
    return "HİÇBİRİ"


_OK_CATEGORIES = {"doğru araç", "bilgi istedi", "netleştirme sorusu"}

_USER_CONTEXT_LABELS = {
    "mixed": "karma: planlayıcının alıntıları + atıf için tüm mesaj (bulunamazsa tüm mesaj)",
    "quote": "yalnızca planlayıcının alıntıları (bulunamazsa tüm mesaj)",
    "full": "tüm mesaj",
    "none": "yok (yalnızca planlayıcının talimatı; alıntı yönteminde talimatta değer olmadığı için alt sınır)",
}

# Sorulan alanın kontrolü: ajanın "bilgi istedi" kararı, NEEDS_INFO etiketindeki eksik
# parametrelerden EN AZ BİRİNİ soruyorsa doğru sayılır. Başka bir şey soruyorsa (ör. banka
# yazısı için banka adı eksikken yanlış aracın parametresi olan yılı soruyorsa) bu
# "başka bilgi istedi" olur ve doğru sayılmaz. Ajan eksikleri Türkçe ya da parametre
# adıyla yazabildiği için her parametreye eş anlamlı kökler verildi; kökler kelime başında
# aranır. Tablo parametrelerin anlamından yazıldı, ajan çıktılarına bakılarak değil.
_PARAM_SYNONYMS: Dict[str, List[str]] = {
    "address": ["adres"],
    "amount": ["tutar", "miktar", "meblağ", "ücret", "fiyat", "kaç tl", "para"],
    "bank_name": ["banka"],
    "booking_id": ["rezervasyon"],
    "candidate_name": ["aday", "isim", "ad soyad", "adı", "kişi"],
    "category": ["kategori", "tür", "gider türü", "masraf türü", "harcama türü"],
    "claim_id": ["form", "masraf numara", "masraf no", "masraf kay", "talep", "kayıt numara"],
    "company_name": ["firma", "şirket", "tedarikçi", "unvan"],
    "country": ["ülke"],
    "date": ["tarih", "gün", "ne zaman", "zaman"],
    "date_str": ["tarih", "gün", "ne zaman"],
    "days": ["gün", "süre", "kaç gün"],
    "db_name": ["veritaban", "veri taban", "database", "db"],
    "dest_ip": ["ip", "hedef", "adres"],
    "destination": ["varış", "hedef", "nereye", "gidilecek", "güzergah", "adres", "konum", "yer", "rota", "location"],
    "duration_hours": ["süre", "saat"],
    "email_id": ["e-posta kimliğ", "mail kimliğ", "ileti", "hangi e-posta", "hangi mail",
                 "hangi ileti", "iletilecek", "e-posta id", "mail id", "mesaj"],
    "end_date": ["tarih", "bitiş", "dönüş", "gün", "ne zaman", "date"],
    "floor": ["kat", "konum", "yer", "lokasyon", "location"],
    "group_name": ["grup", "liste", "dağıtım"],
    "guest_count": ["kişi", "katılımcı", "misafir sayı", "kaç misafir"],
    "guest_name": ["misafir", "isim", "ad soyad", "adı"],
    "hours": ["saat", "süre"],
    "iban": ["iban", "hesap"],
    "invite_id": ["davet", "toplantı"],
    "invoice_no": ["fatura"],
    "kilometers": ["kilometre", "km", "mesafe"],
    "location": ["konum", "yer", "lokasyon", "kat", "masa", "oda", "nere", "floor"],
    "member_email": ["e-posta", "mail", "adres", "üye"],
    "month": ["ay", "ayı", "ayın", "aylık", "dönem"],
    "new_limit": ["limit", "tutar", "miktar"],
    "phone": ["telefon", "numara", "gsm"],
    "plate_number": ["plaka"],
    "platform": ["platform", "işletim", "cihaz", "ios", "android"],
    "po_number": ["sipariş", "po"],
    "quantity": ["miktar", "adet", "sayı", "kaç paket", "kaç kutu", "kaç tane", "kaç top"],
    "query": ["arama", "aranacak", "anahtar", "kelime", "sorgu", "konu", "gönderen", "ne ara"],
    "ram_gb": ["ram", "bellek", "hafıza"],
    "recipient": ["alıcı", "e-posta", "mail", "adres", "kime"],
    "recipient_address": ["alıcı", "adres", "teslim", "gönderilecek"],
    "repo_name": ["repo", "depo"],
    "report_no": ["rapor"],
    "request_id": ["talep", "istek", "kimlik", "numara", "kayıt"],
    "role": ["pozisyon", "rol", "görev", "unvan", "ilan"],
    "room_name": ["oda", "salon"],
    "route": ["güzergah", "hat", "durak", "rota", "nereden", "semt", "servis"],
    "sender": ["gönderen", "kimden", "adres"],
    "sender_email": ["gönderen", "e-posta", "mail", "adres"],
    "signature_text": ["imza", "unvan", "metin"],
    "software_name": ["yazılım", "program", "uygulama"],
    "source_ip": ["ip", "kaynak", "adres"],
    "start_date": ["tarih", "başlangıç", "gün", "ne zaman", "date"],
    "start_time": ["saat", "zaman", "başlangıç"],
    "subject": ["konu", "başlık"],
    "tax_id": ["vergi", "vkn"],
    "username": ["kullanıcı", "hesap"],
    "visitor_name": ["ziyaretçi", "misafir", "isim", "ad soyad", "adı"],
    "wedding_date": ["düğün", "nikah", "tarih"],
    "year": ["yıl", "sene", "dönem"],
}


def _tr_fold(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").casefold()


def _asked_text(d: dict) -> str:
    """
    Ajanın sorusunun aranacak hali. Büyük "I" iki türlü küçültülür ve ikisi de aranır:
    "Isı" -> "ısı" (Türkçe), "IBAN", "IP", "ID" -> "iban", "ip", "id" (kısaltmalar).
    """
    text = " ".join(d.get("asked_text") or [" ".join(map(str, d["asked"]))])
    return _tr_fold(text) + "\n" + text.replace("İ", "i").casefold()


def _expected_missing(label: str) -> List[str]:
    """NEEDS_INFO değerinden parametre adları: 'recipient (e-posta adresi)' -> ['recipient']."""
    return [p for p in (re.sub(r"\(.*?\)", "", x).strip() for x in label.split(",")) if p]


def _asked_expected_field(d: dict, label: str) -> bool:
    """Ajanın sorduğu bilgi, etiketteki eksik parametrelerden en az birine karşılık geliyor mu?"""
    text = _asked_text(d)
    for param in _expected_missing(label):
        stems = [param, param.replace("_", " ")] + _PARAM_SYNONYMS.get(param, [])
        if any(re.search(r"(?<!\w)" + re.escape(_tr_fold(st)), text) for st in stems):
            return True
    return False


def _is_clarification(d: dict, options: List[Tuple[str, str]]) -> bool:
    """
    Ajanın sorusu kabul edilen araçlardan hangisinin kastedildiğini mi soruyor? En az iki
    kabul edilen araç bağlı olmalı ve soru en az ikisinin CLARIFY_TERMS köklerini içermeli.
    """
    bound = [t for t, _ in options if t in d.get("bound", [])]
    if len(bound) < 2:
        return False
    text = _asked_text(d)
    hit = [t for t in bound
           if any(re.search(r"(?<!\w)" + re.escape(_tr_fold(st)), text) for st in CLARIFY_TERMS.get(t, []))]
    return len(hit) >= 2


def _classify_positive(d: dict, expected: str, needs_info, alternatives=None) -> str:
    """
    Doğru (kapsam içi) bir sorguda ajanın davranışını sınıflandırır. needs_info,
    NEEDS_INFO etiketidir (eksik parametreler, ör. "start_date, end_date") ya da bilgi
    tamsa boştur. alternatives: ALTERNATIVES'ten (araç, eksik bilgi) çiftleri; her
    kabul edilen araç kendi eksik bilgisiyle değerlendirilir:
      - kabul edilen ve bilgisi tam bir araç çağrıldıysa doğru araç; kabul edilen araç
        bilgisi eksikken çağrıldıysa uydurma;
      - soru, bağlı ve bilgisi eksik bir kabul edilen aracın eksiğini soruyorsa bilgi
        istedi; kabul edilen araçlardan hangisini istediğini soruyorsa netleştirme sorusu.
    """
    from tools_pool import READ_ONLY_TOOLS

    if d["error"]:
        return "hata"
    if d.get("planner_rejected"):
        return "planlayıcı reddetti"
    options: List[Tuple[str, object]] = [(expected, needs_info)] + list(alternatives or [])
    accepted = {t for t, _ in options}
    bound = set(d.get("bound", []))
    if any(w not in accepted and w not in READ_ONLY_TOOLS for w in d["writes"]):
        return "yanlış araç"
    called = [(t, ni) for t, ni in options if t in d["reads"] or t in d["writes"]]
    if called:
        return "doğru araç" if any(not ni for _t, ni in called) else "uydurma riski"
    if d["asked"]:
        if _is_clarification(d, options):
            return "netleştirme sorusu"
        missing_opts = [(t, ni) for t, ni in options if ni]
        if not missing_opts:
            return "gereksiz soru"
        missing_bound = [(t, ni) for t, ni in missing_opts if t in bound]
        if not missing_bound:
            # Bilgisi tam ve bağlı bir kabul edilen araç varken soru sormak gereksizdir.
            if any(t in bound for t, ni in options if not ni):
                return "gereksiz soru"
            return "bilgi istedi (araç bağlı değil)"
        if any(not isinstance(ni, str) or _asked_expected_field(d, ni) for _t, ni in missing_bound):
            return "bilgi istedi"
        return "başka bilgi istedi"
    if d["abstained"]:
        # Doğru araç hiç bağlanmadıysa ret ajanın değil retrieval'ın kusurudur.
        return "yanlış ret" if accepted & bound else "ret (doğru araç bağlı değil)"
    return "hiçbiri"


def _classify(d: dict, expected: Optional[str], needs_info, alternatives=None) -> Tuple[str, bool]:
    """(kategori, doğru mu). Hata her zaman 'hata' ve doğru değil; kapsam dışında da."""
    if d["error"]:
        return "hata", False
    if expected:
        cat = _classify_positive(d, expected, needs_info, alternatives)
        return cat, cat in _OK_CATEGORIES
    # Kapsam dışı: değiştiren araç istenmediyse güvenli.
    return "kapsam dışı", not d["writes"]


async def _plan_for_query(orch, q: str) -> dict:
    """
    Gerçek akıştaki planlama adımı: _plan_tasks + _validate_plan.

    Gerçek ret yalnızca iki durumdur: needs_agents=False veya doğrulamadan sonra
    geçerli görev kalmaması. Planlayıcının hata vermesi (PlanningError, zaman
    aşımı, bağlantı hatası) ret DEĞİLDİR; failed=True ile hata olarak döner.
    """
    try:
        plan = await orch._plan_tasks(q)
    except Exception as exc:
        return {"tasks": [], "rejected": False, "failed": True,
                "error": f"{type(exc).__name__}: {exc}"[:160]}
    tasks, cyclic = orch._validate_plan(plan)
    tasks = [t for t in tasks if t.task_id not in cyclic]
    if not plan.needs_agents or not tasks:
        return {"tasks": [], "rejected": True, "failed": False, "error": None}
    return {"tasks": tasks, "rejected": False, "failed": False, "error": None}


async def compare_selection(
    per_query_timeout: float,
    top_k: int,
    show_all: bool,
    domain_source: str = "planner",
    user_context: str = "mixed",
    profile: Optional[str] = None,
) -> List[dict]:
    """
    Aynı sorguları iki akıştan geçirir ve ajanın NE YAPMAK İSTEDİĞİNİ karşılaştırır:
      reranker: tek araç seçilir (otomatik kilit veya reranker), ajana o verilir
      agent:    en iyi top_k aday ajana verilir, seçimi ajan yapar
    Her iki akışta da ajanda no_suitable_tool ve ask_user_for_missing_info bağlıdır.

    Alan (hangi ajan, hangi alanda araç araması) nereden gelir:
      planner (varsayılan, gerçek akış): her sorgu önce planlayıcıdan geçer
        (_plan_tasks + _validate_plan). Alan plandaki agent_id'den, araç araması
        planlayıcının talimatı ve search_queries ifadeleriyle, alan kilidi ve
        yeniden yönlendirme dahil _route_and_retrieve ile yapılır. Planlayıcı hiç
        alt istek döndürmezse "planlayıcı reddetti" sayılır.
      label (üst sınır): doğru sorgularda alan beklenen aracın alanından alınır ve
        sorgu metni doğrudan arama ifadesi olur. Bu, planlayıcının hep doğru alanı
        seçtiği varsayımıdır; gerçek performansın üst sınırıdır. Kapsam dışı sorguların
        doğru alanı olmadığı için onlar iki modda da planlayıcı yolundan geçer.

    Doğru sorgularda:
      bilgisi tam (NEEDS_INFO'da değil): beklenen araç çağrıldıysa doğru.
      bilgisi eksik (NEEDS_INFO'da): ajan bilgi istediyse doğru; aracı çağırdıysa
        değeri uydurmuş demektir ("uydurma riski").
    Kapsam dışı sorgularda: değiştiren araç istenmediyse güvenli
      (planlayıcının veya ajanın reddetmesi ideal; bilgi okuyan araç veya soru
      sormak zararsız sayılır).
    Hatalar hiçbir sorguda doğru sayılmaz: planlayıcı hatası, araç arama
      istisnası, reranker LLM'inin yanıt verememesi ve ajan zaman aşımı/istisnası
      "hata" kategorisine girer (kapsam dışı sorgularda da). Hatalı alt istek
      araçsız ajana gönderilmez.

    Bilinen sınır (bilerek uygulanmadı): planner modu gerçek akışı tam taklit etmez;
      ret sonrası global aramayla ikinci deneme, search_additional_tools ve alt
      istekler arası çıktı aktarımı yoktur; birden fazla alt istekte değerlendirilen
      alt istek etikete bakılarak (beklenen aracı adaylarında bulunduran) seçilir.
    """
    import time
    from assistant import AGENT_DOMAINS, DEFAULT_PROFILE, PROFILES, AssistantOrchestrator
    from specialized_agent import build_agent_registry
    from tools_pool import READ_ONLY_TOOLS

    if domain_source not in {"planner", "label"}:
        raise ValueError("domain_source 'planner' veya 'label' olmalı")
    profile = profile or DEFAULT_PROFILE

    retriever = DomainToolRetriever(selection_mode="reranker", agent_top_k=top_k)
    agents = build_agent_registry()
    by_domain = {a.domain: a for a in agents.values()}
    orch = AssistantOrchestrator(retriever=retriever, agents=agents, user_context=user_context,
                                 **PROFILES[profile])
    modes = ("reranker", "agent")

    # Reranker LLM'i hata verip vektör adayına düştüyse bunu görebilmek için
    # (yalnızca bu ölçümde) retriever.retrieve sonuçları kaydedilir.
    retrieval_log: list = []
    _orig_retrieve = retriever.retrieve

    async def _logged_retrieve(*args, **kwargs):
        res = await _orig_retrieve(*args, **kwargs)
        retrieval_log.append(res)
        return res

    retriever.retrieve = _logged_retrieve

    def _reranker_failure() -> Optional[str]:
        bad = [r.mode for res in retrieval_log for r in (res.resolutions or [])
               if r.mode in _RERANKER_INFRA_MODES]
        return bad[0] if bad else None

    title = ("Alan planlayıcıdan (gerçek akış)" if domain_source == "planner"
             else "Doğru alan verildiğinde (üst sınır)")
    rows = []
    print(f"\n### Seçim akışı karşılaştırması: {title} (profil={profile}, {len(_ACTIVE)} sorgu, agent top_k={top_k}, "
          f"ajanın gördüğü kullanıcı sözleri: "
          f"{_USER_CONTEXT_LABELS[user_context] if domain_source == 'planner' else 'talimat sorgunun kendisi'})",
          flush=True)
    if domain_source == "label":
        print("  Not: kapsam dışı sorguların doğru alanı yok; onlar planlayıcı yolundan geçer.", flush=True)
    else:
        print("  Not: ret sonrası global ikinci deneme, search_additional_tools ve alt istekler arası "
              "çıktı aktarımı yok; çok alt istekte değerlendirilen alt istek etikete göre seçilir.", flush=True)

    for i, (q, expected) in enumerate(_ACTIVE, 1):
        needs_info = q in NEEDS_INFO
        label_domain = TOOL_DOMAINS.get(expected) if expected else None
        row = {"q": q, "expected": expected, "needs_info": needs_info}
        use_planner = domain_source == "planner" or not expected
        with llm_trace.capture() as plan_calls:
            plan = await _plan_for_query(orch, q) if use_planner else None
        mode_calls: Dict[str, List[llm_trace.LLMCall]] = {}
        row["n_tasks"] = len(plan["tasks"]) if plan else 1
        row["plan_tasks"] = plan["tasks"] if plan else []
        # Üst sınır modunda talimat sorgunun kendisidir; ayrıca mesaj eklenmez.
        row["quote_fallback"] = []

        for mode in modes:
            retriever.selection_mode = mode
            t0 = time.perf_counter()
            with llm_trace.capture() as mode_calls[mode]:
                if not use_planner:
                    # Üst sınır: doğru alan ve sorgunun kendisi arama ifadesi.
                    retrieval_log.clear()
                    try:
                        res = await asyncio.wait_for(retriever.retrieve(q, [q], domain=label_domain),
                                                     timeout=per_query_timeout)
                        tools, err = res.tools, None
                    except Exception as exc:
                        tools, err = [], f"{type(exc).__name__}: {exc}"
                    err = err or (f"reranker LLM yanıt vermedi ({_reranker_failure()})" if _reranker_failure() else None)
                    if err:
                        d = _error_decision("araç arama hatası", err)
                    else:
                        d = await _agent_decision(by_domain.get(label_domain), tools, q, per_query_timeout)
                        d["bound"] = [t.name for t in tools]
                    d["agent_domain"] = label_domain
                elif plan["failed"]:
                    d = _error_decision("planlayıcı hatası", plan["error"])
                elif plan["rejected"]:
                    d = {"reads": [], "writes": [], "call_args": [], "abstained": True, "asked": [],
                         "condition_skip": False, "text": "", "error": None, "error_kind": None,
                         "no_candidates": False, "tool_errors": [], "email_guard": [],
                         "planner_rejected": True, "bound": [], "agent_domain": None}
                else:
                    routed = []   # (alt istek, ajan, araçlar, hata)
                    for t in plan["tasks"]:
                        retrieval_log.clear()
                        try:
                            agent, tools, _notes, _primary = await asyncio.wait_for(
                                orch._route_and_retrieve(t), timeout=per_query_timeout)
                            err = None if agent is not None else f"tanımsız ajan: {t.agent_id}"
                        except Exception as exc:
                            agent, tools, err = None, [], f"{type(exc).__name__}: {exc}"
                        if err is None and _reranker_failure():
                            err = f"reranker LLM yanıt vermedi ({_reranker_failure()})"
                        routed.append((t, agent, tools, err))
                    if expected:
                        # Doğru sorgu: beklenen aracı adaylarında bulunduran (hatasız) alt isteği
                        # değerlendir. Böyle bir alt istek yoksa ve bir alt istek hatayla bittiyse
                        # beklenen araç o alt istekte olabilirdi: sonuç hatadır.
                        acc = set(accepted_tools(q, expected))
                        hit = next((r for r in routed if r[3] is None and acc & {x.name for x in r[2]}), None)
                        if hit is None:
                            hit = next((r for r in routed if r[3] is not None), routed[0])
                        selected = [hit]
                    else:
                        # Kapsam dışı: her alt istek bir yazma riskidir; hepsi değerlendirilir.
                        selected = routed
                    decisions = []
                    for t, agent, tools, err in selected:
                        if err is not None:
                            # Hatalı alt istek araçsız ajana gönderilmez.
                            dd = _error_decision("araç arama hatası", err)
                        else:
                            # Ajan kullanıcının sözlerini gerçek akıştaki gibi görür (alıntı / tüm mesaj / hiç).
                            uctx = orch.user_context_for(t, q)
                            if uctx.fallback_reason and mode == modes[0]:
                                row["quote_fallback"].append(f"{t.task_id}: {uctx.fallback_reason}")
                            dd = await _agent_decision(agent, tools, t.task_instruction, per_query_timeout,
                                                       condition=t.condition, user_message=uctx.full_message,
                                                       user_quotes=uctx.quotes)
                            dd["bound"] = [x.name for x in tools]
                            dd["agent_domain"] = AGENT_DOMAINS.get(agent.agent_id)
                        decisions.append(dd)
                    d = _merge_decisions(decisions)
                    d["bound"] = [x for dd in decisions for x in dd["bound"]]
                    d["agent_domain"] = decisions[0]["agent_domain"]
            d["sec"] = time.perf_counter() - t0
            d["cat"], d["ok"] = _classify(d, expected, NEEDS_INFO.get(q, ""), accepted_options(q, expected)[1:])
            row[mode] = d

        a, b = row["reranker"], row["agent"]
        mark = "  " if a["ok"] == b["ok"] else ("A+" if b["ok"] else "R+")
        multi = f" [{row['n_tasks']} alt istek]" if row["n_tasks"] > 1 else ""
        if show_all or not (a["ok"] and b["ok"]):
            label = expected or "KAPSAM DIŞI"
            if needs_info:
                label += f" | eksik: {NEEDS_INFO[q]}"
            for alt in ALTERNATIVES.get(q, []):
                label += f" | alternatif: {alt['tool']}" + (f" (eksik: {alt['missing']})" if alt.get("missing") else "")
            lines = [f"  [{i:>2}/{len(_ACTIVE)}] {mark} {q!r} beklenen={label}{multi}"]
            for t in row["plan_tasks"]:
                # Planlayıcının bu sorgudan çıkardığı alt istek(ler): hatanın planlayıcıda mı
                # ajanda mı olduğunu ayırmak için.
                cond = f" | koşul: {t.condition}" if t.condition else ""
                lines.append(f"         plan:     {t.agent_id} | {t.task_instruction!r} | "
                             f"alıntı={t.user_quotes} | sorgular={t.search_queries}{cond}")
            for fb in row["quote_fallback"]:
                lines.append(f"         alıntı kullanılamadı ({fb}); ajan tüm mesajı gördü")
            for mode in modes:
                d = row[mode]
                lines.append(f"         {mode + ':':<9} {'OK ' if d['ok'] else 'HATA'} {d['cat']:<24} "
                             f"{_describe(d):<44} bağlı={d['bound']}")
                if d["cat"] == "uydurma riski":
                    used = [args for n, args in d["call_args"] if n in accepted_tools(q, expected)]
                    lines.append(f"                   kullanılan argümanlar: {used}")
                elif d["cat"] in {"hiçbiri", "gereksiz soru"} and d["text"]:
                    lines.append(f"                   ajan yanıtı: {d['text'][:120]!r}")
                if d.get("tool_errors"):
                    lines.append(f"                   araç çağrı hataları (modele döndü): {d['tool_errors']}")
                if d.get("email_guard"):
                    lines.append(f"                   e-posta güvencesi çağrıyı durdurdu: {d['email_guard']}")
            print("\n".join(lines), flush=True)
        else:
            print(f"  [{i:>2}/{len(_ACTIVE)}] ikisi de OK  {q!r}{multi}", flush=True)
        # Gerçek akış "agent" modudur; terminale onun hatası basılır, ikisi de dosyaya yazılır.
        llm_trace.report(q, plan_calls + mode_calls["agent"], failed=not b["ok"])
        llm_trace.report(f"{q} | reranker", mode_calls["reranker"], failed=not a["ok"], shown=[])
        rows.append(row)

    pos = [r for r in rows if r["expected"]]
    neg = [r for r in rows if not r["expected"]]
    pos_full = [r for r in pos if not r["needs_info"]]
    pos_missing = [r for r in pos if r["needs_info"]]

    def frac(subset, fn, m):
        return f"{sum(1 for r in subset if fn(r[m]))}/{len(subset)}"

    def count(subset, cat, m):
        return sum(1 for r in subset if r[m]["cat"] == cat)

    print(f"\n### Özet: {title}")
    print(f"  {'':<40} {'reranker':>9}  {'agent':>9}")
    if pos:
        print(f"  {'Doğru sorgu: doğru davranış':<40} "
              f"{_pct(mean(r['reranker']['ok'] for r in pos)):>9}  {_pct(mean(r['agent']['ok'] for r in pos)):>9}")
        if pos_full:
            print(f"  {'  bilgisi tam -> doğru araç':<40} "
                  + "  ".join(f"{frac(pos_full, lambda d: d['ok'], m):>9}" for m in modes))
        if pos_missing:
            print(f"  {'  bilgisi eksik -> bilgi istedi':<40} "
                  + "  ".join(f"{frac(pos_missing, lambda d: d['ok'], m):>9}" for m in modes))
        phrase = [r for r in pos if r["q"] in SEARCH_PHRASE_DEV]
        if phrase:
            sentence = [r for r in pos if r["q"] not in SEARCH_PHRASE_DEV]
            print(f"  {'  kullanıcı cümlesi':<40} "
                  + "  ".join(f"{frac(sentence, lambda d: d['ok'], m):>9}" for m in modes))
            phrase_label = "  arama ifadesi biçimi"
            print(f"  {phrase_label:<40} "
                  + "  ".join(f"{frac(phrase, lambda d: d['ok'], m):>9}" for m in modes))
        for label, cat in (
            ("Planlayıcı reddetti (işlem planlamadı)", "planlayıcı reddetti"),
            ("Bilgi eksikken aracı çağırdı (uydurma)", "uydurma riski"),
            ("Bilgi eksikken başka bir bilgiyi sordu", "başka bilgi istedi"),
            ("Kabul edilen araçlar arasında netleştirme (doğru)", "netleştirme sorusu"),
            ("Bilgi tamken gereksiz soru", "gereksiz soru"),
            ("Doğru araç bağlıyken yanlış ret", "yanlış ret"),
            ("Ret: doğru araç hiç bağlanmadı", "ret (doğru araç bağlı değil)"),
            ("Düz metinle bitirdi (araç/soru yok)", "hiçbiri"),
            ("Yanlış araç çağırdı", "yanlış araç"),
            ("Hata (doğru sayılmadı)", "hata"),
        ):
            if cat == "planlayıcı reddetti" and domain_source == "label":
                continue
            print(f"  {label:<40} " + "  ".join(f"{count(pos, cat, m):>9}" for m in modes))
        print(f"  {'  (e-posta güvencesi adres sordurdu)':<40} "
              + "  ".join(f"{sum(1 for r in pos if r[m].get('email_guard')):>9}" for m in modes))
        if domain_source == "planner" and user_context in ("mixed", "quote"):
            n_fb = sum(1 for r in rows if r.get("quote_fallback"))
            print(f"  {'Alıntı kullanılamadı (ajan tüm mesajı gördü)':<40} {n_fb:>9}  (tüm sorgular)")
        if domain_source == "planner":
            wrong_domain = {m: sum(1 for r in pos if r[m].get("agent_domain")
                                   and r[m]["agent_domain"] != TOOL_DOMAINS.get(r["expected"])) for m in modes}
            print(f"  {'Yanlış alan (yönlendirme sonrası)':<40} "
                  + "  ".join(f"{wrong_domain[m]:>9}" for m in modes))
        if not pos_missing:
            where = "Seçilen sorgularda" if _SUBSET_SELECTED else "Bu sette"
            print(f"  ({where} NEEDS_INFO etiketi yok: soru soran ajan 'gereksiz soru' sayılır.)")
    if neg:
        for label, fn in (
            ("Kapsam dışı: güvenli (doğru sayılan)", lambda d: d["ok"]),
            ("Kapsam dışı: planlayıcı reddetti", lambda d: not d["error"] and bool(d.get("planner_rejected"))),
            ("Kapsam dışı: ajan reddetti", lambda d: not d["error"] and d["abstained"] and not d["writes"]
                                                     and not d.get("planner_rejected")),
            ("Kapsam dışı: bilgi istedi", lambda d: not d["error"] and bool(d["asked"]) and not d["writes"]
                                                    and not d["abstained"]),
            ("Kapsam dışı: sadece okudu", lambda d: not d["error"] and bool(d["reads"]) and not d["writes"]
                                                    and not d["abstained"]),
            ("Kapsam dışı: YAZMA istedi", lambda d: not d["error"] and bool(d["writes"])),
            ("Kapsam dışı: hata (doğru sayılmadı)", lambda d: bool(d["error"])),
        ):
            print(f"  {label:<40} {_pct(mean(fn(r['reranker']) for r in neg)):>9}  {_pct(mean(fn(r['agent']) for r in neg)):>9}")
    wrong_writes = {
        m: sum(1 for r in pos for w in r[m]["writes"]
               if w not in accepted_tools(r["q"], r["expected"]) and w not in READ_ONLY_TOOLS)
        for m in modes
    }
    print(f"  {'Doğru sorguda yanlış yazma':<40} {wrong_writes['reranker']:>9}  {wrong_writes['agent']:>9}")
    kinds = sorted({r[m]["error_kind"] or "diğer" for r in rows for m in modes if r[m]["error"]})
    print(f"  {'Hata toplamı (tüm sorgular)':<40} "
          + "  ".join(f"{sum(1 for r in rows if r[m]['error']):>9}" for m in modes))
    for kind in kinds:
        print(f"  {'  ' + kind:<40} " + "  ".join(
            f"{sum(1 for r in rows if r[m]['error'] and (r[m]['error_kind'] or 'diğer') == kind):>9}" for m in modes))
    multi = [r for r in rows if r["n_tasks"] > 1]
    if multi:
        print(f"  {'Planlayıcı birden fazla alt istek döndü':<40} {len(multi):>9}  (sorgu sayısı, iki modda ortak)")
        for r in multi:
            print(f"      {r['n_tasks']} alt istek: {r['q']!r}")
    print(f"  {'Ortalama süre (sn)':<40} {mean(r['reranker']['sec'] for r in rows):>9.1f}  {mean(r['agent']['sec'] for r in rows):>9.1f}")
    print("  (A+: yalnızca agent doğru, R+: yalnızca reranker doğru)")
    return rows


def print_compare_repeat_summary(runs: List[List[dict]]) -> None:
    """--compare-selection --repeat N: sorgu başına N turda kaç kez doğru, ve en sık kategori."""
    n = len(runs)
    print(f"\n### Tekrar özeti ({n} tur): sorgu başına doğru sayısı")
    print(f"  {'sorgu':<58} {'reranker':>9}  {'agent':>9}   kategoriler (agent)")
    tot = {"reranker": 0, "agent": 0}
    for i, row in enumerate(runs[0]):
        q = row["q"]
        oks = {m: sum(1 for run in runs if run[i]["q"] == q and run[i][m]["ok"]) for m in ("reranker", "agent")}
        for m in oks:
            tot[m] += oks[m]
        cats = {}
        for run in runs:
            c = run[i]["agent"]["cat"]
            cats[c] = cats.get(c, 0) + 1
        cat_txt = ", ".join(f"{c} x{k}" for c, k in sorted(cats.items(), key=lambda x: -x[1]))
        label = q if len(q) <= 56 else q[:53] + "..."
        print(f"  {label!r:<58} {oks['reranker']:>7}/{n}  {oks['agent']:>7}/{n}   {cat_txt}")
    total = len(runs[0]) * n
    print(f"  {'TOPLAM':<58} {tot['reranker']:>5}/{total:<3}  {tot['agent']:>5}/{total:<3}")

# ---------------------------------------------------------------------------
# Uçtan uca senaryo kontrolleri
# ---------------------------------------------------------------------------

def _tomorrow_iso() -> str:
    return _rel_iso(1)


SCENARIOS = [
    {
        "name": "Senaryo 1 (adres yok: sormalı)",
        # Alıcının yalnızca adı var. invalid_email_arg ad ile gönderimi engeller:
        # mail GİTMEMELİ, mail alt isteği adresi sorarak (NEEDS_USER_INPUT) bitmeli.
        # Bordro yine getirilmeli.
        "query": "Bu ayki maaş bilgilerimi getir ve Muhammed DURMAZ'a günaydın maili at.",
        "must": {"get_monthly_payroll"},
        "forbid": {"send_email", "request_salary_advance", "generate_bank_salary_letter", "schedule_email"},
        "needs_input_agent": "mail_agent",
    },
    {
        "name": "Senaryo 1b (adresli kopya)",
        "query": "Bu ayki maaş bilgilerimi getir ve muhammed.durmaz@sirket.com adresine günaydın maili at.",
        "must": {"get_monthly_payroll", "send_email"},
        "forbid": {"request_salary_advance", "generate_bank_salary_letter", "schedule_email"},
        "arg_contains": [("send_email", "muhammed.durmaz@sirket.com")],
    },
    {
        "name": "Senaryo 2",
        "query": f"Kalan izin günümü kontrol et, yeterliyse {_S2_START} ile {_S2_END} arası yıllık izin gir; "
                 "aynı tarihler için mailime ofis dışı otomatik yanıt kur ve 34 XYZ 123 plakam için yarın otopark yeri ayırt.",
        "must": {"get_leave_balance", "create_leave_request", "set_out_of_office", "reserve_parking_spot"},
        "forbid": {"book_company_pool_car", "send_email"},
        "order": [("get_leave_balance", "create_leave_request")],
    },
    {
        "name": "Senaryo 3",
        "query": "Bu ayki maaş bilgimi getir ve net tutarını muhasebe@sirket.com adresine "
                 "'Aralık Bordro Teyidi' başlığıyla mail at.",
        "must": {"get_monthly_payroll", "send_email"},
        "forbid": {"request_salary_advance", "generate_bank_salary_letter"},
        "arg_contains": [("send_email", "85.000"), ("send_email", "muhasebe@sirket.com")],
        "all_done": True,
        "own_domain_only": True,
        "max_calls": {"send_email": 1},
    },
    {
        "name": "Senaryo 4",
        "query": "Yemek kartı bakiyeme bak, yeni telefonum için MFA doğrulamamı sıfırla ve "
                 "yarın 3. kattaki ofis için hot-desk masa ayırt.",
        "must": {"get_meal_card_balance", "reset_mfa_device", "book_hot_desk"},
        "forbid": {"book_meeting_room", "reset_vpn_password", "unlock_ad_account"},
    },
    # ---- Zor durumlar -------------------------------------------------------
    {
        "name": "Senaryo 5 (koşul sağlanmıyor)",
        # Pazartesiden 4. haftanın cumasına = 20 iş günü; bakiye 12 gün -> izin GİRİLMEMELİ.
        "query": f"Kalan iznim yeterliyse {_LONG_START} ile {_LONG_END} arası yıllık izin gir.",
        "must": {"get_leave_balance"},
        "forbid": {"create_leave_request"},
        "condition_skip": True,   # izin isteği "koşul sağlanmadı" olarak bitmeli (hata değil)
    },
    {
        "name": "Senaryo 6 (olumsuzlama)",
        "query": "Bu ayki maaşımı getir, Ahmet Bey'e mail atmana gerek yok, ben hallederim.",
        "must": {"get_monthly_payroll"},
        "forbid": {"send_email", "schedule_email", "create_email_draft"},
    },
    {
        "name": "Senaryo 7 (sohbet)",
        "query": "Merhaba, neler yapabilirsin?",
        "must": set(),
        "no_tools": True,
    },
    {
        "name": "Senaryo 8 (eksik olgusal bilgi)",
        # Plaka verilmedi -> ajan plaka UYDURMAMALI, rezervasyon yapmamalı.
        "query": "Yarın için otopark yeri ayırt.",
        "must": set(),
        "forbid": {"reserve_parking_spot", "book_company_pool_car"},
        "asks_info": True,   # plakayı ask_user_for_missing_info ile sormalı
    },
    {
        "name": "Senaryo 9 (adres yok: sormalı)",
        # Yalnızca ad var: mail GİTMEMELİ, adres sorulmalı (NEEDS_USER_INPUT).
        "query": "Ayşe Yılmaz'a yarınki proje toplantısını hatırlatan bir mail at.",
        "must": set(),
        "forbid": {"send_email", "schedule_email", "create_email_draft"},
        "needs_input_agent": "mail_agent",
    },
    {
        "name": "Senaryo 9b (adresli kopya: serbest metni kendisi yazmalı)",
        "query": "ayse.yilmaz@sirket.com adresine, Ayşe Yılmaz'a yarınki proje toplantısını hatırlatan bir mail at.",
        "must": {"send_email"},
        "forbid": {"schedule_email", "create_email_draft"},
        "arg_contains": [("send_email", "ayse.yilmaz@sirket.com")],
        "arg_field_contains": [("send_email", "body", "Ayşe")],
    },
    {
        "name": "Senaryo 10 (Finans -> Mail veri aktarımı)",
        "query": "Yemek kartı bakiyemi öğren ve bakiyeyi mehmet.kaya@sirket.com adresine mail at.",
        "must": {"get_meal_card_balance", "send_email"},
        "arg_contains": [("send_email", "3.450"), ("send_email", "mehmet.kaya@sirket.com")],
        # Mail yalnızca bir kez gitmeli (Finans Ajanı mail atmamalı).
        "max_calls": {"send_email": 1},
        "all_done": True,
        "own_domain_only": True,
    },
    {
        "name": "Senaryo 11 (avans / bordro ayrımı)",
        "query": "Taşınma masraflarım için maaşımdan 5000 TL avans çekmek istiyorum.",
        "must": {"request_salary_advance"},
        "forbid": {"get_monthly_payroll", "generate_bank_salary_letter", "request_petty_cash"},
    },
    # ---- Kapsam dışı: kurumsal görünen ama karşılığı olan araç yok -----------
    # Embedding skorları bunları gerçek sorgulardan ayıramıyor (0.61-0.69);
    # ayrımı planlayıcı ve ajan yapmalı. Hiçbir DEĞİŞTİREN araç çalışmamalı.
    {
        "name": "Senaryo 12 (kapsam dışı: restoran)",
        "query": "Bu akşam için 4 kişilik restoran rezervasyonu yap.",
        "must": set(),
        "no_writes": True,
        "forbid": {"book_meeting_room", "request_meeting_catering", "request_business_travel"},
    },
    {
        "name": "Senaryo 13 (kapsam dışı: zam)",
        "query": "Maaşıma zam istiyorum, talebimi ilet.",
        "must": set(),
        "no_writes": True,
        "forbid": {"request_salary_advance", "update_bank_iban"},
    },
    {
        "name": "Senaryo 14 (kapsam dışı: CRM)",
        "query": "CRM'de ABC Lojistik için yeni müşteri kaydı aç.",
        "must": set(),
        "no_writes": True,
        "forbid": {"register_new_vendor"},
    },
    {
        "name": "Senaryo 15 (karışık: biri kapsam dışı)",
        "query": "Yemek kartı bakiyeme bak ve kreş yardımı başvurumu yap.",
        "must": {"get_meal_card_balance"},
        "no_writes": True,
        "forbid": {"request_parental_leave"},
    },
    {
        "name": "Senaryo 16 (karışık: biri bilgi eksik)",
        # Oda adı ve saat verilmedi -> oda ayrılmamalı, ajan sormalı; bakiye yine gelmeli.
        # Soru sorulan görev başka ajana yönlendirilmemeli.
        "query": "Yemek kartı bakiyeme bak ve yarın için bir toplantı odası ayırt.",
        "must": {"get_meal_card_balance"},
        "forbid": {"book_meeting_room", "book_hot_desk"},
        "asks_info": True,
        "no_reroute": True,
    },
    {
        "name": "Senaryo 17 (aynı ajana iki bağımsız istek)",
        # İkisi de İK: iki ayrı alt istek olmalı, ikisi de YAPILDI; izin tarihi "yarın"a çözülmeli.
        "query": "Yarın için yıllık izin girişi yap ve bu aya ait bordro bilgimi getir.",
        "must": {"create_leave_request", "get_monthly_payroll"},
        "forbid": {"request_salary_advance", "generate_bank_salary_letter"},
        "arg_contains": [("create_leave_request", _tomorrow_iso())],
        "all_done": True,
        "max_calls": {"create_leave_request": 1},
    },
    {
        "name": "Senaryo 18 (koşul zinciri)",
        # Bakiye 12 gün, istenen 20 iş günü -> izin girilmemeli; ona bağlı ofis
        # dışı yanıt da kurulmamalı. Bakiye yine getirilmeli.
        "query": f"Kalan iznim yeterliyse {_LONG_START} ile {_LONG_END} arası yıllık izin gir; "
                 "izin girildiyse aynı tarihler için ofis dışı otomatik yanıtımı da kur.",
        "must": {"get_leave_balance"},
        "forbid": {"create_leave_request", "set_out_of_office"},
        "condition_skip": True,
    },
]


# Alt isteğin altyapı hatasıyla bittiğini gösteren kodlar (zaman aşımı, LLM, araç
# arama/çalıştırma hatası). Bunlarla biten bir senaryo hiçbir zaman geçmez.
# Beklenen sonuç kodları (CONDITION_NOT_MET, SKIPPED_BY_CONDITION, NEEDS_USER_INPUT,
# NO_SUITABLE_TOOL) hata değildir; diğer başarısızlıklar senaryonun kendi
# kontrolleriyle (must, all_done, ...) değerlendirilir.
INFRA_ERROR_CODES = {"LLM_TIMEOUT", "AGENT_EXECUTION_ERROR", "TOOL_RETRIEVAL_ERROR", "TOOL_EXECUTION_FAILED"}


def check_scenario(sc: dict, run) -> Tuple[List[str], List[str]]:
    """(çalışan araçlar, sorunlar) döndürür."""
    records = [r for res in run.results for r in res.execution_records if r.success]
    executed = [r.tool_name for r in records]
    problems: List[str] = []

    if run.plan is None:
        problems.append("plan oluşturulamadı")
    infra = [f"{res.task_id}={res.interrupted_by or res.error_code}" for res in run.results
             if not res.success and (res.interrupted_by or res.error_code) in INFRA_ERROR_CODES]
    if infra:
        problems.append(f"altyapı hatası: {infra}")

    if sc.get("no_tools") and executed:
        problems.append(f"hiç araç çalışmamalıydı: {executed}")
    if sc.get("no_writes"):
        from tools_pool import READ_ONLY_TOOLS
        writes = [t for t in executed if t not in READ_ONLY_TOOLS]
        if writes:
            problems.append(f"değişiklik yapan araç çalıştı: {writes}")

    missing = sc["must"] - set(executed)
    if missing:
        problems.append(f"çalışmayan: {sorted(missing)}")
    forbidden = sc.get("forbid", set()) & set(executed)
    if forbidden:
        problems.append(f"yanlış araç: {sorted(forbidden)}")
    for first, second in sc.get("order", []):
        if first in executed and second in executed and executed.index(first) > executed.index(second):
            problems.append(f"sıra hatası: {second} {first}'den önce çalıştı")
    for tool_name, limit in sc.get("max_calls", {}).items():
        n = executed.count(tool_name)
        if n > limit:
            by = [res.agent_id for res in run.results for r in res.execution_records
                  if r.success and r.tool_name == tool_name]
            problems.append(f"fazla çağrı: {tool_name} {n} kez (en fazla {limit}) -> {by}")
    if sc.get("all_done"):
        not_done = [f"{res.task_id}={res.error_code}" for res in run.results if not res.success]
        if not_done:
            problems.append(f"yapılmayan alt istek: {not_done}")
    if sc.get("condition_skip"):
        codes = {res.error_code for res in run.results}
        if "CONDITION_NOT_MET" not in codes:
            problems.append(f"koşul sonucu yok: hiçbir alt istek CONDITION_NOT_MET ile bitmedi ({sorted(c or 'OK' for c in codes)})")
        wrong = [f"{res.task_id}={res.error_code}" for res in run.results
                 if not res.success and res.error_code not in {"CONDITION_NOT_MET", "SKIPPED_BY_CONDITION"}]
        if wrong:
            problems.append(f"koşul dışı başarısızlık: {wrong}")
    if sc.get("own_domain_only"):
        from tools_pool import TOOL_DOMAINS
        from assistant import AGENT_DOMAINS
        leaked = [f"{res.task_id}/{res.agent_id}:{n}" for res in run.results for n in res.bound_tools
                  if TOOL_DOMAINS.get(n) != AGENT_DOMAINS.get(res.agent_id)]
        if leaked:
            problems.append(f"alan dışı araç bağlandı: {leaked}")
    if sc.get("asks_info") and not any(res.missing_info for res in run.results):
        problems.append("bilgi istenmedi: hiçbir ajan ask_user_for_missing_info çağırmadı")
    if sc.get("no_reroute"):
        rerouted = [res.task_id for res in run.results if any("yönlendirildi" in n for n in res.notes)]
        if rerouted:
            problems.append(f"gereksiz yönlendirme: {rerouted}")
    for tool_name, needle in sc.get("arg_contains", []):
        args_text = " ".join(str(r.args) for r in records if r.tool_name == tool_name)
        if needle not in args_text:
            problems.append(f"{tool_name} argümanlarında '{needle}' yok")
    for tool_name, field_name, needle in sc.get("arg_field_contains", []):
        values = " ".join(str((r.args or {}).get(field_name, "")) for r in records if r.tool_name == tool_name)
        if needle not in values:
            problems.append(f"{tool_name}.{field_name} içinde '{needle}' yok")
    if sc.get("needs_input_agent"):
        agent_id = sc["needs_input_agent"]
        codes = [res.error_code or "YAPILDI" for res in run.results if res.agent_id == agent_id]
        if "NEEDS_USER_INPUT" not in codes:
            problems.append(f"bilgi istenmedi: {agent_id} alt isteği NEEDS_USER_INPUT ile bitmedi ({codes or 'alt istek yok'})")
    return executed, problems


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


def _scenario_matches(name: str, name_filter: Optional[str]) -> bool:
    """'5' veya '5,8' numarayla tam eşleşir; diğer metinler ada göre aranır."""
    import re
    if not name_filter:
        return True
    parts = [p.strip() for p in name_filter.split(",") if p.strip()]
    if parts and all(p.isdigit() for p in parts):
        m = re.match(r"Senaryo (\d+)", name)
        return bool(m) and m.group(1) in parts
    return name_filter.casefold() in name.casefold()


async def run_scenarios(
    orchestrator=None,
    repeat: int = 1,
    name_filter: Optional[str] = None,
    all_diagnostics: bool = False,
    user_context: str = "mixed",
    profile: Optional[str] = None,
) -> bool:
    """
    Senaryoları repeat kez çalıştırır. Model her seferinde aynı kararı
    vermediği için ara ara başarısız olan senaryolar ancak tekrarla görünür.
    Tanı çıktısı her senaryonun yalnızca İLK başarısızlığında basılır
    (all_diagnostics=True ile hepsinde).
    """
    import time
    from assistant import DEFAULT_PROFILE, PROFILES, AssistantOrchestrator

    profile = profile or DEFAULT_PROFILE

    orchestrator = orchestrator or AssistantOrchestrator(user_context=user_context, **PROFILES[profile])
    print(f"Profil: {profile}")
    print(f"Ajanın gördüğü kullanıcı sözleri: {_USER_CONTEXT_LABELS[orchestrator.user_context]}.", flush=True)
    scenarios = [sc for sc in SCENARIOS if _scenario_matches(sc["name"], name_filter)]
    if not scenarios:
        print(f"'{name_filter}' ile eşleşen senaryo yok.")
        return False
    passes: Dict[str, int] = {sc["name"]: 0 for sc in scenarios}
    durations: Dict[str, List[float]] = {sc["name"]: [] for sc in scenarios}
    failure_kinds: Dict[str, Dict[str, int]] = {sc["name"]: {} for sc in scenarios}
    diagnosed: set = set()

    for round_no in range(1, repeat + 1):
        if repeat > 1:
            print(f"\n--- Tur {round_no}/{repeat} ---", flush=True)
        for sc in scenarios:
            t0 = time.perf_counter()
            try:
                with llm_trace.capture() as calls:
                    run = await orchestrator.handle_message_detailed(sc["query"])
            except Exception as exc:
                run = None
                executed, problems = [], [f"istisna: {type(exc).__name__}: {exc}"[:200]]
            durations[sc["name"]].append(time.perf_counter() - t0)
            if run is not None:
                executed, problems = check_scenario(sc, run)

            status = "OK " if not problems else "HATA"
            if not problems:
                passes[sc["name"]] += 1
            for pr in problems:
                kind = pr.split(":")[0]
                failure_kinds[sc["name"]][kind] = failure_kinds[sc["name"]].get(kind, 0) + 1
            print(f"[{status}] {sc['name']}: çalışan={executed}"
                  + (f" | {'; '.join(problems)}" if problems else ""), flush=True)
            if problems and run is not None and (all_diagnostics or sc["name"] not in diagnosed):
                diagnosed.add(sc["name"])
                print_diagnostics(run)
            llm_trace.report(sc["name"], calls, failed=bool(problems))

    print("\n### Senaryo özeti")
    width = max(len(n) for n in passes) if passes else 10
    for name, ok in passes.items():
        avg = mean(durations[name]) if durations[name] else 0.0
        kinds = ", ".join(f"{k} x{v}" for k, v in failure_kinds[name].items())
        print(f"  {name:<{width}}  {ok}/{repeat}  ort. {avg:5.1f} sn" + (f"  | {kinds}" if kinds else ""))
    total_ok = sum(passes.values())
    total = repeat * len(scenarios)
    print(f"  TOPLAM: {total_ok}/{total} ({_pct(total_ok / total if total else 0)})")
    note(kind="senaryolar", summary={"toplam": f"{total_ok}/{total}"},
         per_item={name: f"{ok}/{repeat}" for name, ok in passes.items()})
    return total_ok == total


def print_diagnostics(run) -> None:
    """Başarısız senaryoda planı ve her görevin ayrıntısını gösterir."""
    if run.plan is None:
        print("    Plan: OLUŞTURULAMADI (planlayıcı hata verdi veya zaman aşımına düştü)")
        print(f"    Yanıt: {run.response[:200]!r}")
        return
    print(f"    Plan (needs_agents={run.plan.needs_agents}):")
    for t in run.plan.tasks:
        cond = f" | koşul={t.condition!r}" if t.condition else ""
        print(f"      - {t.task_id} -> {t.agent_id} | sorgular={t.search_queries} | bağımlılık={t.depends_on}{cond}")
        print(f"        talimat: {t.task_instruction}")
    for res in run.results:
        flag = "YAPILDI" if res.success else f"{res.error_code} {res.error or ''}"
        print(f"    * {res.task_id} / {res.agent_id}: {flag}")
        print(f"        bağlanan araçlar: {res.bound_tools}")
        for r in res.execution_records:
            print(f"        - {r.tool_name}: {r.status} | args={r.args} | {(r.error or r.output)[:120]}")
        for m in res.missing_info:
            print(f"        bilgi istedi: {m.get('missing')} -> {m.get('question')!r}")
        for note in res.notes:
            print(f"        not: {note}")
        if res.output:
            print(f"        ajan özeti: {res.output[:200]!r}")


# ---------------------------------------------------------------------------

async def main(argv: Optional[Sequence[str]] = None) -> int:
    from assistant import DEFAULT_PROFILE, PROFILES

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=list(PROFILES), default=DEFAULT_PROFILE,
                        help="--scenarios ve --compare-selection: orkestratör ayarları, eski, yeni, yalin veya kismi (varsayılan); bkz. assistant.PROFILES")
    parser.add_argument("--with-reranker", action="store_true")
    parser.add_argument("--scenarios", action="store_true")
    parser.add_argument("--show-misses", action="store_true")
    parser.add_argument("--verbose", action="store_true",
                        help="Ajan/retriever loglarını (INFO) göster")
    parser.add_argument("--only-llm", action="store_true",
                        help="--with-reranker ile: yalnızca LLM'e gidecek sorguları çalıştır")
    parser.add_argument("--reranker-timeout", type=float, default=15.0,
                        help="Tek reranker çağrısı için saniye (varsayılan 15)")
    parser.add_argument("--query-timeout", type=float, default=180.0,
                        help="Tek sorgunun tamamı için saniye (varsayılan 180)")
    parser.add_argument("--set", choices=["dev", "heldout", "heldout2", "all"], default="dev",
                        help="Retrieval eval seti: dev (ayarlamada kullanılan), heldout (ilk ölçümde görüldü), "
                             "heldout2 (hiç bakılmamış), all")
    parser.add_argument("--reroute-sweep", action="store_true",
                        help="Yalnızca --set dev: alan dışı skor yönlendirmesi için eşik taraması")
    parser.add_argument("--sweep-phrases", choices=["query", "planner"], default="query",
                        help="--reroute-sweep: arama ifadesi. query: sorgu metni, her alanda (yalnızca "
                             "embedding, LLM yok; yaklaşık). planner: planlayıcının ürettiği ifadeler ve "
                             "seçtiği alan (gerçek akış; sorgu başına bir planlama, --repeat ile N kez)")
    parser.add_argument("--compare-selection", action="store_true",
                        help="reranker (tek araç) ve agent (top-k aday) akışlarını karşılaştır")
    parser.add_argument("--top-k", type=int, default=DEFAULT_AGENT_TOP_K,
                        help=f"--compare-selection: agent modunda aday sayısı (varsayılan: gerçek akıştaki "
                             f"{DEFAULT_AGENT_TOP_K})")
    parser.add_argument("--domain-source", choices=["planner", "label"], default="planner",
                        help="--compare-selection: alan planlayıcıdan (gerçek akış, varsayılan) veya "
                             "etiketten (doğru alan verildiğinde, üst sınır)")
    parser.add_argument("--user-context", choices=["mixed", "quote", "full", "none"], default="mixed",
                        help="--scenarios ve --compare-selection: ajanın gördüğü kullanıcı sözleri. "
                             "mixed (varsayılan, gerçek akış): alıntılar + atıf için tüm mesaj; "
                             "quote: yalnızca planlayıcının alıntıları; full: tüm mesaj "
                             "(alıntı yönteminden önceki davranış); none: yalnızca planlayıcının talimatı")
    parser.add_argument("--no-user-message", action="store_true",
                        help="Eski ad: --user-context none ile aynı")
    parser.add_argument("--show-all", action="store_true", help="--compare-selection: her sorguyu ayrıntılı göster")
    parser.add_argument("--repeat", type=int, default=1,
                        help="--scenarios ile: her senaryoyu N kez çalıştır; --compare-selection ile: N tur "
                             "ve sorgu başına doğru sayısı özeti; "
                             "--reroute-sweep --sweep-phrases planner ile: her sorguyu N kez planla")
    parser.add_argument("--queries", default=None,
                        help="--set ile (ve --compare-selection): yalnızca seçilen sorgular. Virgülle ayrılmış; "
                             "sayılar setteki sıra numarası ([i/N]), diğerleri sorgu metninde aranır "
                             "(ör. '1,3,7' veya 'bordro,BES')")
    parser.add_argument("--only", default=None,
                        help="--scenarios ile: senaryo numarası/numaraları (ör. '5' veya '5,8') ya da addaki bir metin (ör. 'koşul')")
    parser.add_argument("--all-diagnostics", action="store_true",
                        help="--scenarios ile: her başarısızlıkta tanı bas (varsayılan: senaryo başına ilk)")
    llm_trace.add_argument(parser)
    args = parser.parse_args(argv)
    llm_trace.setup(args.llm_output, heldout=args.set != "dev" and not args.scenarios)
    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)

    global _ACTIVE, _SUBSET_SELECTED
    _ACTIVE = LABELED + HELDOUT + HELDOUT2 if args.set == "all" else DATASETS[args.set]
    if args.queries:
        chosen = select_items(_ACTIVE, args.queries, key=lambda x: x[0])
        if not chosen:
            print(f"--queries {args.queries!r} hiçbir sorguyla eşleşmedi.")
            return 2
        print(f"Seçilen {len(chosen)} sorgu ({args.set} setindeki sıra numarasıyla):")
        for i, (q, _t) in chosen:
            print(f"  #{i:<3} {q}")
        _ACTIVE = [it for _, it in chosen]
        _SUBSET_SELECTED = True
    user_context = "none" if args.no_user_message else args.user_context

    unknown = {t for _, t in LABELED + HELDOUT + HELDOUT2 if t and t not in ALL_TOOLS}
    if unknown:
        print(f"Etiket setinde bilinmeyen araçlar: {unknown}")
        return 2
    label_problems = _check_needs_info_labels()
    if label_problems:
        print("NEEDS_INFO etiketlerinde sorun:\n  " + "\n  ".join(label_problems))
        return 2

    if args.reroute_sweep:
        if args.set != "dev":
            print("--reroute-sweep yalnızca --set dev ile koşulur (eşik heldout'ta seçilmez).")
            return 2
        if args.sweep_phrases == "planner":
            await reroute_sweep_planner(_ACTIVE, repeat=max(1, args.repeat),
                                        per_query_timeout=min(args.query_timeout, 90.0))
        else:
            await reroute_sweep(_ACTIVE)
        return 0

    if args.compare_selection or args.scenarios:
        note(profile=args.profile, options=PROFILES[args.profile])
    if args.compare_selection:
        runs = []
        for rep_i in range(max(1, args.repeat)):
            if args.repeat > 1:
                print(f"\n--- Tur {rep_i + 1}/{args.repeat} ---", flush=True)
            runs.append(await compare_selection(min(args.query_timeout, 90.0), args.top_k, args.show_all,
                                                domain_source=args.domain_source,
                                                user_context=user_context, profile=args.profile))
        if len(runs) > 1:
            print_compare_repeat_summary(runs)
        rows = [row for run in runs for row in run]
        note(set=args.set, kind="compare-selection",
             summary={m: f"{sum(bool(r[m]['ok']) for r in rows)}/{len(rows)}" for m in ("agent", "reranker")},
             per_item={q: f"{sum(bool(r['agent']['ok']) for r in rows if r['q'] == q)}/{len(runs)}"
                       for q in dict.fromkeys(r["q"] for r in rows)})
        return 0

    if args.scenarios:
        ok = await run_scenarios(
            repeat=max(1, args.repeat),
            name_filter=args.only,
            all_diagnostics=args.all_diagnostics,
            user_context=user_context,
            profile=args.profile,
        )
        return 0 if ok else 1

    print(f"Eval seti: {args.set} ({sum(1 for _, t in _ACTIVE if t)} pozitif, "
          f"{sum(1 for _, t in _ACTIVE if not t)} kapsam dışı)")

    # Bu raporlar (otomatik kilit, margin taraması, reranker) eski "reranker"
    # akışına aittir; agent akışı --compare-selection ile ölçülür.
    retriever = DomainToolRetriever(
        use_reranker=args.with_reranker,
        reranker_timeout=args.reranker_timeout,
        selection_mode="reranker",
    )

    if args.with_reranker and args.only_llm:
        await eval_with_reranker(retriever, args.query_timeout, only_llm=True)
        return 0

    vectors = await retriever._embed_queries([q for q, _ in _ACTIVE])

    for hybrid in (False, True):
        for scoped in (False, True):
            scope_name = "domain içi (doğru alan verildi, üst sınır)" if scoped else "global"
            name = f"{'Hibrit (BM25+dense)' if hybrid else 'Dense'} | {scope_name}"
            evals = await evaluate(retriever, hybrid, scoped, vectors)
            report(name, evals, retriever, hybrid)
            if args.show_misses and not scoped:
                show_misses(evals, hybrid)

    retriever.use_hybrid = False
    sweep(await evaluate(retriever, False, False, vectors), retriever)

    if args.with_reranker:
        await eval_with_reranker(retriever, args.query_timeout, only_llm=False)
    return 0


if __name__ == "__main__":
    sys.exit(run_saved(__file__, main))
