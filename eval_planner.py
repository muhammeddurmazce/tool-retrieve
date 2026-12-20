"""
Planlayıcı değerlendirmesi: çok işlemli mesajlar doğru alt isteklere bölünüyor mu?

Yalnızca planlayıcı (mesaj başına 1 LLM çağrısı) ve her alt isteğin araç araması
(embedding) çalışır; ajanlar ve araçlar ÇALIŞMAZ.

Kullanım:
    python eval_planner.py                     # dev seti
    python eval_planner.py --set heldout       # hiç bakılmamış set
    python eval_planner.py --set all --repeat 3
    python eval_planner.py --show-all          # doğru mesajların ayrıntısı da

Ölçülenler (mesaj başına):
  - eksik işlem     : beklenen bir işlem için alt istek yok
  - tekrar          : aynı işlem iki alt istek olmuş (yazma aracıysa ÇİFT YAZMA riski)
  - fazla alt istek : beklenmeyen bir işlem planlanmış (kapsam dışı / olumsuzlanmış iş)
  - yanlış ajan     : alt istek yanlış ajana verilmiş (yönlendirmeyle düzeldiyse uyarı)
  - eksik bağımlılık: B, A'nın sonucunu kullanmalıyken depends_on'da A yok
  - koşul hatası    : şartlı işlemde condition boş / koşulsuz işlemde condition dolu
  - eksik değer     : kullanıcının verdiği e-posta, plaka, tarih, kayıt no talimatta yok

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
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tools_pool import ALL_TOOLS, READ_ONLY_TOOLS, TOOL_DOMAINS

logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)


def _rel(days: int) -> str:
    from specialized_agent import now_local
    return (now_local().date() + timedelta(days=days)).isoformat()


# ---------------------------------------------------------------------------
# Veri seti
#   actions: beklenen işlemler. Her işlem:
#     tool     : işlemi yapan araç (ajan bu aracın alanından çıkarılır)
#     after    : bu işlemin sonucunu kullandığı işlemlerin araçları (depends_on zorunlu)
#     cond     : True ise şartlı işlem (condition dolu olmalı)
#     contains : talimatta AYNEN geçmesi gereken değerler (büyük/küçük harf duyarsız)
#   chat=True : sohbet mesajı (needs_agents=False, alt istek yok)
#   actions=[] ve chat yok: tamamen kapsam dışı (alt istek yok)
# ---------------------------------------------------------------------------

def _dev_set() -> List[dict]:
    return [
        {"q": "Bu ayın bordrosunu getir ve net tutarı ayse.kaya@sirket.com adresine mail at.",
         "actions": [{"tool": "get_monthly_payroll"},
                     {"tool": "send_email", "after": ["get_monthly_payroll"], "contains": ["ayse.kaya@sirket.com"]}]},
        {"q": "Yarın evden çalışacağım, home office talebimi gir ve ekip@sirket.com adresine bilgi maili at.",
         "actions": [{"tool": "request_remote_work", "contains": [_rel(1)]},
                     {"tool": "send_email", "contains": ["ekip@sirket.com"]}]},
        {"q": "Kalan iznim 5 günden fazlaysa 2027-02-02 ile 2027-02-06 arası izin gir.",
         "actions": [{"tool": "get_leave_balance"},
                     {"tool": "create_leave_request", "after": ["get_leave_balance"], "cond": True,
                      "contains": ["2027-02-02", "2027-02-06"]}]},
        {"q": "Yemek kartı bakiyeme ve BES birikimime bak.",
         "actions": [{"tool": "get_meal_card_balance"}, {"tool": "get_pension_contributions"}]},
        {"q": "VPN şifremi sıfırla, bir de yeni telefonuma authenticator kurmam gerekiyor, MFA'mı sıfırla.",
         "actions": [{"tool": "reset_vpn_password"}, {"tool": "reset_mfa_device"}]},
        {"q": "2026-12-22 saat 14:00 için Boğaziçi odasını ayır ve odaya 8 kişilik kahve ikramı ayarla.",
         "actions": [{"tool": "book_meeting_room", "contains": ["Boğaziçi", "2026-12-22", "14:00"]},
                     {"tool": "request_meeting_catering", "contains": ["8"]}]},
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
        {"q": "Ocak ayı ekip izin takvimine bak, 2027-01-12'de ekipten kimse izinli değilse o gün için yıllık izin gir.",
         "actions": [{"tool": "get_team_leave_calendar"},
                     {"tool": "create_leave_request", "after": ["get_team_leave_calendar"], "cond": True,
                      "contains": ["2027-01-12"]}]},
        {"q": "Bana yarınki yemekhane menüsünü söyle ve Excel'de pivot tablo yapmayı anlat.",
         "actions": [{"tool": "get_cafeteria_menu", "contains": [_rel(1)]}]},
        {"q": "2026 performans notumu getir, sonucu ik@sirket.com'a gönder, sonra Liderlik 101 eğitimine kaydol.",
         "actions": [{"tool": "get_performance_review"},
                     {"tool": "send_email", "after": ["get_performance_review"], "contains": ["ik@sirket.com"]},
                     {"tool": "enroll_training_course", "contains": ["Liderlik 101"]}]},
        {"q": "Bu ayki maaşımı ve net maaşımı göster.",
         "actions": [{"tool": "get_monthly_payroll"}]},
        {"q": "Tatile çıkıyorum: 2027-03-01 ile 2027-03-05 arası izin gir, aynı tarihlere mailime ofis dışı yanıtı kur.",
         "actions": [{"tool": "create_leave_request", "contains": ["2027-03-01", "2027-03-05"]},
                     {"tool": "set_out_of_office", "contains": ["2027-03-01", "2027-03-05"]}]},
        # heldout'tan taşındı: bu hataya bakılarak planlayıcı kuralı değiştirildi.
        {"q": "Almanya'ya 2027-02-10 ile 2027-02-14 arası iş seyahati talebi aç ve 5 günlük harcırah iste.",
         "actions": [{"tool": "request_business_travel", "contains": ["2027-02-10", "2027-02-14"]},
                     {"tool": "request_travel_per_diem", "contains": ["Almanya"]}]},
        {"q": "Ankara ofisinin adresini bul ve 2027-01-07 için Ankara ofisi ziyaretinde kullanmak üzere şirket aracı ayır.",
         "actions": [{"tool": "get_branch_office_directory"},
                     {"tool": "book_company_pool_car", "contains": ["2027-01-07"]}]},
        # ===== Eski heldout (2026-12-20): prompt örnekleriyle örtüştüğü için dev'e taşındı. =====
        {"q": "aralık bordrom ne kadar, rakamı muhasebe@sirket.com a da yolla",
         "actions": [{"tool": "get_monthly_payroll"},
                     {"tool": "send_email", "after": ["get_monthly_payroll"], "contains": ["muhasebe@sirket.com"]}]},
        {"q": "Hastalandım, R-5521 numaralı raporum bugün başlıyor; raporu sisteme gir ve müdürüm selin.ak@sirket.com'a haber ver.",
         "actions": [{"tool": "report_sick_leave", "contains": ["R-5521", _rel(0)]},
                     {"tool": "send_email", "contains": ["selin.ak@sirket.com"]}]},
        {"q": "İznim yetiyorsa 2027-04-19 ile 2027-04-23 arası izne çıkayım.",
         "actions": [{"tool": "get_leave_balance"},
                     {"tool": "create_leave_request", "after": ["get_leave_balance"], "cond": True,
                      "contains": ["2027-04-19", "2027-04-23"]}]},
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
        {"q": "RZ-45 numaralı oda rezervasyonunu iptal et ve yerine 2026-12-24 10:00 için Galata odasını ayır.",
         "actions": [{"tool": "cancel_meeting_room_booking", "contains": ["RZ-45"]},
                     {"tool": "book_meeting_room", "contains": ["Galata", "2026-12-24"]}]},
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
    return [
        # çok istekli, bağımsız
        {"q": "Mart ayı vardiya çizelgemi getir ve 2027-03-08 için 3 saat fazla mesai bildir.",
         "actions": [{"tool": "get_shift_schedule"},
                     {"tool": "request_overtime", "contains": ["2027-03-08"]}]},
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
        {"q": "Geçen yılın prim dökümünü çıkar, sonucu yöneticim tolga.er@kurum.com.tr'ye ilet; ayrıca 2027-05-03'te evden çalışacağım.",
         "actions": [{"tool": "get_bonus_history"},
                     {"tool": "send_email", "after": ["get_bonus_history"], "contains": ["tolga.er@kurum.com.tr"]},
                     {"tool": "request_remote_work", "contains": ["2027-05-03"]}]},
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
        {"q": "İzin bakiyem en az 5 iş günü ise 2027-06-14 – 2027-06-18 arasında izinli olayım; ayrıca tatil için bana otel öner.",
         "actions": [{"tool": "get_leave_balance"},
                     {"tool": "create_leave_request", "after": ["get_leave_balance"], "cond": True,
                      "contains": ["2027-06-14", "2027-06-18"]}]},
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
                        "cond_missing", "cond_extra", "value_missing")}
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
    ranks = [{ei: cands[t.task_id].index(e["tool"]) for ei, e in enumerate(expected)
              if e["tool"] in cands[t.task_id]} for t in tasks]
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

    # Eşleşmeyen alt istekler: tekrar mı, fazla mı?
    for ti, t in enumerate(tasks):
        if ti in task_to_exp:
            continue
        dup_of = next((expected[ei]["tool"] for ei in exp_to_task if expected[ei]["tool"] in cands[t.task_id][:1]), None)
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
        text = t.task_instruction.casefold()
        missing_vals = [v for v in e.get("contains", []) if v.casefold() not in text]
        if missing_vals:
            c["value_missing"] += 1
            problems.append(f"talimatta eksik değer: {e['tool']} ({t.task_id}) {missing_vals}")

    # Beklenmeyen bağımlılıklar: hata değil (paralelliği azaltır), bilgi olarak.
    expected_edges = {(tool_task[p].task_id, tool_task[e["tool"]].task_id)
                      for e in expected for p in e.get("after", [])
                      if e["tool"] in tool_task and p in tool_task}
    for t in tasks:
        for d in t.depends_on:
            if (d, t.task_id) not in expected_edges:
                c["dep_extra"] += 1
                warnings.append(f"beklenmeyen bağımlılık: {t.task_id} -> {d}")

    for ti, t in enumerate(tasks):
        tag = expected[task_to_exp[ti]]["tool"] if ti in task_to_exp else "?"
        cond = f" | koşul={t.condition!r}" if t.condition else ""
        dep = f" | bağımlılık={t.depends_on}" if t.depends_on else ""
        lines.append(f"      {t.task_id} -> {t.agent_id} [{tag}] {t.task_instruction}{dep}{cond}")
        lines.append(f"         sorgular={t.search_queries} adaylar={cands[t.task_id]}")

    return PlanEval(q, not problems, problems, warnings, lines, c, seconds)


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:5.1f}%" if b else "   - "


async def run(set_name: str, repeat: int, show_all: bool) -> bool:
    from assistant import AssistantOrchestrator

    items = _dev_set() + _heldout_set() if set_name == "all" else SETS[set_name]()
    unknown = {a["tool"] for it in items for a in it["actions"] if a["tool"] not in ALL_TOOLS}
    unknown |= {p for it in items for a in it["actions"] for p in a.get("after", []) if p not in ALL_TOOLS}
    if unknown:
        print(f"Veri setinde bilinmeyen araçlar: {unknown}")
        return False

    orch = AssistantOrchestrator()
    all_evals: List[PlanEval] = []
    per_query_ok: Dict[str, int] = {it["q"]: 0 for it in items}

    for r in range(1, repeat + 1):
        if repeat > 1:
            print(f"\n--- Tur {r}/{repeat} ---")
        for i, it in enumerate(items, 1):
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
    print(f"  Talimatta eksik değer               {tot['value_missing']}")
    print(f"  Ortalama planlama süresi            {mean(e.seconds for e in all_evals):.1f} sn")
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["dev", "heldout", "all"], default="dev")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--show-all", action="store_true", help="Doğru planların ayrıntısını da göster")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)
    ok = await run(args.set, max(1, args.repeat), args.show_all)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
