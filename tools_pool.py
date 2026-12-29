from typing import Dict, List, Optional, Set
from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool
ALL_TOOLS: Dict[str, BaseTool] = {}
TOOL_DOMAINS: Dict[str, str] = {}
TOOL_EXAMPLES: Dict[str, List[str]] = {}
# Gerçek sistemi değiştirmeyen araçlar. Elle tutulan ayrı bir liste yerine
# register_tool(read_only=True) ile aracın tanımıyla birlikte doldurulur.
READ_ONLY_TOOLS: Set[str] = set()
# Vektör indeksine giren metin: yalnızca aracın "ne yaptığı".
# "Şunun için değildir" notları embedding'e girmez; çünkü embedding modelleri
# olumsuzlamayı iyi ayırt edemez ve "maaş avansı için DEĞİLDİR" cümlesi aracı
# "maaş avansı" sorgularına YAKINLAŞTIRIR.
TOOL_INDEX_TEXT: Dict[str, str] = {}
# Ayırt edici notlar: yalnızca LLM'lerin okuduğu yerlerde kullanılır
# (bind_tools ile modele giden açıklama ve reranker promptu).
TOOL_NOT_FOR: Dict[str, str] = {}
# Ajanın kendi yazdığı metin alanları (konu, gövde, gerekçe). Hatadan sonra yeniden denenen
# aynı kayıtta sözcükleri değişebilir; kaydın hangi kayıt olduğunu belirlemezler.
TOOL_FREE_TEXT: Dict[str, Set[str]] = {}

def register_tool(
    domain: str,
    examples: List[str],
    read_only: bool = False,
    not_for: Optional[str] = None,
    free_text: Optional[List[str]] = None,
):
    """
    Aracı LangChain BaseTool olarak sarar; domain, Multi-Vector örnekleri,
    salt-okuma bilgisi, ayırt edici not ve serbest metin alanlarıyla birlikte kaydeder.
    """
    def decorator(func):
        lc_tool = tool(func)
        name = lc_tool.name
        if name in ALL_TOOLS:
            raise ValueError(f"Araç iki kez kaydedildi: {name}")
        TOOL_INDEX_TEXT[name] = lc_tool.description
        if not_for:
            TOOL_NOT_FOR[name] = not_for
            lc_tool.description = (
                f"{lc_tool.description}\nNot: {not_for}"
            )
        ALL_TOOLS[name] = lc_tool
        TOOL_DOMAINS[name] = domain
        TOOL_EXAMPLES[name] = examples
        if read_only:
            READ_ONLY_TOOLS.add(name)
        if free_text:
            unknown = set(free_text) - set(lc_tool.args)
            if unknown:
                raise ValueError(f"{name}: olmayan serbest metin alanı {sorted(unknown)}")
            TOOL_FREE_TEXT[name] = set(free_text)
        return lc_tool
    return decorator

# ==========================================
# 1. İK (HR) DOMAIN — 22 ARAÇ
# ==========================================
@register_tool("hr", ["Bu ayın maaş dökümünü göster", "Bordromu görüntüle", "Hesabıma yatan net maaş ne kadar"], read_only=True,
               not_for="Maaş avansı (request_salary_advance), banka için resmi maaş yazısı (generate_bank_salary_letter) veya maaş IBAN değişikliği (update_bank_iban) için kullanılmaz.")
def get_monthly_payroll(month: str) -> str:
    """Çalışanın belirtilen aya ait maaş ve bordro bilgilerini getirir. Format: YYYY-MM"""
    return f"{month} dönemi net maaşınız: 85.000 TL (Bordro onaylandı)."

@register_tool("hr", ["Yıllık izin talebi oluştur", "Tatile çıkacağım, izin kaydımı aç", "Senelik izin al"],
               not_for="Kalan izin gününü göstermez (get_leave_balance). Hastalık, doğum, evlilik ve vefat izinleri için ayrı araçlar vardır.")
def create_leave_request(start_date: str, end_date: str) -> str:
    """Belirtilen tarihler arasında yıllık izin talebi oluşturur. Format: YYYY-MM-DD"""
    return f"{start_date} - {end_date} tarihleri için yıllık izin talebiniz oluşturuldu (Onay bekliyor)."

@register_tool("hr", ["Kaç gün yıllık iznim kaldı", "Kalan izin bakiyemi sorgula", "Mevcut izin hakkım ne kadar"], read_only=True,
               not_for="İzin talebi oluşturmaz (create_leave_request).")
def get_leave_balance() -> str:
    """Çalışanın kalan yıllık izin gün sayısını getirir."""
    return "Kalan yıllık izin hakkınız: 12 gün."

@register_tool("hr", ["Aldığım izni iptal et", "Tatil planım değişti mevcut izin talebimi sil"])
def cancel_leave_request(request_id: str) -> str:
    """Daha önce oluşturulmuş veya onaylanmış bir yıllık izin talebini iptal eder."""
    return f"{request_id} numaralı yıllık izin talebi iptal edildi."

@register_tool("hr", ["Hastalandım doktor istirahat raporu yükle", "Sağlık raporu ve hastalık izni kaydı gir"])
def report_sick_leave(start_date: str, report_no: str) -> str:
    """Hastalık izni ve doktor sağlık raporu (istirahat raporu) kaydı girer."""
    return f"{start_date} başlangıçlı {report_no} numaralı sağlık raporu işlendi."

@register_tool("hr", ["Ekip izin takvimini görüntüle", "Departmandan kimler izinli kontrol et"], read_only=True,
               not_for="Çalışanın kendi kalan izin bakiyesini göstermez (get_leave_balance).")
def get_team_leave_calendar(month: str) -> str:
    """Departmandaki diğer ekip arkadaşlarının o ayki izin takvimini gösterir. Format: YYYY-MM"""
    return f"{month} ayı ekip izin takvimi: Ali (3-5), Ayşe (12-16)."

@register_tool("hr", ["Ekibimdeki çalışanın bekleyen izin talebini onayla", "Astımın iznine onay ver"])
def approve_subordinate_leave(request_id: str) -> str:
    """Yöneticilerin ekibindeki bir çalışanın bekleyen izin talebini onaylamasını sağlar."""
    return f"{request_id} numaralı ekip izin talebi onaylandı."

@register_tool("hr", ["Fazla mesai saatlerimi sisteme gir", "Hafta sonu ek çalışma bildirimi oluştur"])
def request_overtime(date: str, hours: int) -> str:
    """Hafta sonu veya mesai dışı fazla mesai (ek çalışma) bildirimi oluşturur."""
    return f"{date} tarihi için {hours} saat fazla mesai kaydı girildi."

@register_tool("hr", ["Geçen yıl ne kadar prim aldım", "Performans primi ve ikramiye ödemelerimi listele"], read_only=True)
def get_bonus_history(year: int) -> str:
    """Çalışanın belirtilen yılda aldığı prim ve ikramiye ödemelerini listeler."""
    return f"{year} yılında toplam 2 dönem performans primi ödendi."

@register_tool("hr", ["Evden çalışma talebi oluştur", "Uzaktan çalışma günü seç", "Home office bildirimi yap"],
               not_for="Uzaktan çalışma politikasını veya kurallarını öğrenmek için get_hr_policy_document kullanılır.")
def request_remote_work(date: str) -> str:
    """Belirtilen tarih için uzaktan (evden) çalışma talebi oluşturur. Format: YYYY-MM-DD"""
    return f"{date} tarihi için uzaktan çalışma talebiniz onaylandı."

@register_tool("hr", ["Çalışma belgesi al", "Vize için iş yeri çalışma yazısı oluştur", "SGK işe giriş belgesi"],
               not_for="Banka kredisi için gelir/maaş yazısı generate_bank_salary_letter ile alınır.")
def generate_employment_certificate(purpose: str) -> str:
    """Banka, vize veya resmi kurumlar için ıslak/e-imzalı çalışma belgesi üretir."""
    return f"'{purpose}' amaçlı e-imzalı çalışma belgeniz PDF olarak hazırlandı."

@register_tool("hr", ["Doğum izni başvurusu yap", "Babalık izni talebi oluştur", "Analık izni kaydı"])
def request_parental_leave(leave_type: str, start_date: str) -> str:
    """Doğum (analık) veya babalık izni başvurusu oluşturur."""
    return f"{start_date} başlangıçlı {leave_type} izni başvurunuz İK'ya iletildi."

@register_tool("hr", ["Evlilik izni talep et", "Nikah için ücretli mazeret izni aç"])
def request_marriage_leave(wedding_date: str) -> str:
    """Evlilik (nikah) nedeniyle yasal ücretli izin talebi oluşturur."""
    return f"{wedding_date} tarihli 3 günlük evlilik izni talebiniz açıldı."

@register_tool("hr", ["Vefat izni bildir", "Cenaze nedeniyle mazeret izni girişi yap"])
def request_bereavement_leave(start_date: str, relation: str) -> str:
    """Yakın vefatı nedeniyle ücretli mazeret izni kaydı oluşturur."""
    return f"{start_date} başlangıçlı ({relation}) vefat izni kaydınız oluşturuldu."

@register_tool("hr", ["Aylık vardiya çizelgemi göster", "Hangi gün hangi vardiyadayım"], read_only=True)
def get_shift_schedule(month: str) -> str:
    """Çalışanın belirtilen aya ait vardiya ve nöbet çizelgesini getirir. Format: YYYY-MM"""
    return f"{month} vardiya çizelgesi: Hafta içi 09:00-18:00."

@register_tool("hr", ["Performans değerlendirme notumu görüntüle", "Yıllık hedef ve yetkinlik puanlarım"], read_only=True)
def get_performance_review(year: int) -> str:
    """Belirtilen döneme ait performans değerlendirme puanı ve yönetici geri bildirimini getirir."""
    return f"{year} yılı performans değerlendirme puanınız: 4.4 / 5.0 (Beklentilerin Üstünde)."

@register_tool("hr", ["Şirket içi eğitime kayıt ol", "Online kurs veya sertifika eğitimi başvurusu yap"])
def enroll_training_course(course_name: str) -> str:
    """Kurum içi akademi veya teknik eğitim programına kayıt oluşturur."""
    return f"'{course_name}' eğitimine kaydınız tamamlandı."

@register_tool("hr", ["Açık pozisyon için arkadaşımı öner", "Çalışan referans başvurusu gir"])
def submit_employee_referral(candidate_name: str, role: str) -> str:
    """Açık iş ilanları için dış aday referans bildirimi oluşturur."""
    return f"{candidate_name}, '{role}' pozisyonu için referans olarak kaydedildi."

@register_tool("hr", ["İkametgah ve telefon numaramı güncelle", "Acil durum iletişim kişimi değiştir"])
def update_personal_contact_info(phone: str, address: str) -> str:
    """İK sistemindeki kişisel telefon, adres veya acil durum iletişim bilgilerini günceller."""
    return f"Kişisel iletişim bilgileriniz ({phone}) güncellendi."

@register_tool("hr", ["Özel sağlık sigortası poliçemi görüntüle", "Tamamlayıcı sağlık sigortası kapsamım ne"], read_only=True)
def get_health_insurance_details() -> str:
    """Çalışanın şirket özel sağlık sigortası poliçe numarası ve kapsam detaylarını getirir."""
    return "Özel Sağlık Sigortası aktif (Poliçe #OSS-88214, Yatarak + Ayakta %100)."

@register_tool("hr", ["Terfi ve unvan geçmişimi listele", "Şirketteki pozisyon değişikliklerim"], read_only=True)
def get_promotion_history() -> str:
    """Çalışanın şirket içindeki unvan, kademe ve departman değişiklik geçmişini gösterir."""
    return "2023: Uzman -> 2025: Kıdemli Uzman."

@register_tool("hr", ["İK yönetmeliğini ve izin politikasını sorgula", "Şirket içi çalışma kuralları neler",
                      "Hibrit çalışma kuralları neler", "Fazla mesai yönetmeliğini göster"], read_only=True)
def get_hr_policy_document(topic: str) -> str:
    """Belirtilen konu (izin, uzaktan çalışma, fazla mesai, kıyafet vb.) hakkında güncel İK yönetmeliği ve şirket politikası metnini getirir."""
    return f"'{topic}' konulu güncel İK yönetmeliği (v4.2) özeti hazırlandı."

# ==========================================
# 2. MAİL (E-POSTA) DOMAIN — 20 ARAÇ
# ==========================================
@register_tool("mail", ["Bir kişiye yeni e-posta gönder", "Mail at", "Çalışana günaydın veya bilgilendirme maili gönder"],
               not_for="İleri tarihli gönderim schedule_email, göndermeden kaydetme create_email_draft, mevcut bir maile cevap reply_email ile yapılır.", free_text=["subject", "body"])
def send_email(recipient: str, subject: str, body: str) -> str:
    """Belirtilen alıcıya (çalışan adı soyadı veya e-posta adresi) anında yeni e-posta gönderir."""
    return f"E-posta başarıyla gönderildi -> Alıcı: {recipient} | Konu: '{subject}' | İçerik: '{body}'"

@register_tool("mail", ["Gelen kutusunda e-posta ara", "Bana gelen mailleri kontrol et ve listele"], read_only=True)
def search_emails(query: str) -> str:
    """Gelen kutusunda belirtilen anahtar kelime veya gönderene göre e-posta arar."""
    return f"'{query}' için 2 e-posta bulundu: [1] 'Aralık Toplantı Notları', [2] 'Proje Takvimi'."

@register_tool("mail", ["E-posta taslağı oluştur ve kaydet", "Göndermeden önce taslak mail hazırla"],
               not_for="E-postayı göndermez; göndermek için send_email kullanılır.", free_text=["subject", "body"])
def create_email_draft(recipient: str, subject: str, body: str) -> str:
    """E-postayı göndermeden önce taslaklar klasörüne kaydeder."""
    return f"Taslak kaydedildi -> Alıcı: {recipient} | Konu: '{subject}'."

@register_tool("mail", ["Gelen bir e-postaya yanıt ver", "Mevcut mail zincirini cevapla"], free_text=["reply_body"])
def reply_email(email_id: str, reply_body: str) -> str:
    """Mevcut bir e-posta zincirine yanıt gönderir."""
    return f"{email_id} numaralı e-postaya yanıt gönderildi."

@register_tool("mail", ["Gelen maili başka birine ilet", "E-postayı forward et",
                        "Aldığım bir e-postayı başka bir adrese aktar", "Gelen e-postayı yöneticime ilet",
                        "Okuduğum e-postayı hukuk müşavirliğine yönlendir"])
def forward_email(email_id: str, recipient: str) -> str:
    """Mevcut bir e-postayı ekleriyle birlikte başka bir alıcıya yönlendirir (forward)."""
    return f"{email_id} numaralı e-posta {recipient} adresine iletildi."

@register_tool("mail", ["İleri tarihli e-posta planla", "Maili yarın sabah otomatik gönder"],
               not_for="Hemen gönderim için send_email kullanılır.", free_text=["subject", "body"])
def schedule_email(recipient: str, subject: str, body: str, send_at: str) -> str:
    """E-postanın belirtilen ileri tarih ve saatte otomatik gönderilmesini zamanlar."""
    return f"'{subject}' konulu mail {send_at} tarihinde {recipient} adresine gönderilmek üzere planlandı."

@register_tool("mail", ["Ofis dışı otomatik yanıt ayarla", "Tatildeyken otomatik mail cevabı aç", "Out of office kur"],
               not_for="İK sisteminde izin kaydı oluşturmaz (create_leave_request).", free_text=["message"])
def set_out_of_office(start_date: str, end_date: str, message: str) -> str:
    """Belirtilen tarihler arasında gelen e-postalara otomatik ofis dışı yanıtı tanımlar."""
    return f"{start_date} - {end_date} arası Ofis Dışı (OOO) otomatik yanıtı aktif edildi."

@register_tool("mail", ["E-posta imzamı güncelle", "Mail sonundaki unvan ve iletişim imzasını değiştir"], free_text=["signature_text"])
def update_email_signature(signature_text: str) -> str:
    """Giden tüm e-postaların altına eklenen varsayılan e-posta imzasını günceller."""
    return "Varsayılan e-posta imzanız güncellendi."

@register_tool("mail", ["E-postayı sil", "Gereksiz maili çöp kutusuna taşı"])
def delete_email(email_id: str) -> str:
    """Belirtilen e-postayı gelen kutusundan çöp kutusuna taşır."""
    return f"{email_id} numaralı e-posta çöp kutusuna taşındı."

@register_tool("mail", ["E-postayı arşivle", "Gelen kutusundan arşive kaldır"])
def archive_email(email_id: str) -> str:
    """Belirtilen e-postayı silmeden arşiv klasörüne kaldırır."""
    return f"{email_id} numaralı e-posta arşivlendi."

@register_tool("mail", ["Maili okundu veya okunmadı olarak işaretle", "Okunmamış durumunu değiştir"])
def mark_email_read_status(email_id: str, is_read: bool) -> str:
    """Bir e-postanın okundu/okunmadı durumunu günceller."""
    durum = "okundu" if is_read else "okunmadı"
    return f"{email_id} numaralı e-posta '{durum}' olarak işaretlendi."

@register_tool("mail", ["Mail klasörü veya etiketi oluştur", "Gelen kutusu için yeni kategori aç"])
def create_mail_folder(folder_name: str) -> str:
    """E-postaları düzenlemek için yeni bir klasör veya etiket oluşturur."""
    return f"'{folder_name}' adlı yeni e-posta klasörü oluşturuldu."

@register_tool("mail", ["Otomatik mail kuralı tanımla", "Belirli gönderenden gelen mailleri klasöre taşı"])
def create_mail_filter_rule(sender: str, target_folder: str) -> str:
    """Belirli gönderen veya konuya göre gelen e-postaları otomatik yönlendiren kural oluşturur."""
    return f"{sender} göndereninden gelen mailler için '{target_folder}' kuralı tanımlandı."

@register_tool("mail", ["E-postadaki ek dosyaları listele", "Maildeki PDF ve dokümanları göster"], read_only=True)
def list_email_attachments(email_id: str) -> str:
    """Belirtilen e-postanın içindeki ek dosyaların adlarını ve boyutlarını listeler."""
    return f"{email_id} ekleri: teklif_2026.pdf (1.4 MB), tablo.xlsx (320 KB)."

@register_tool("mail", ["Spam göndereni engelle", "Bu e-posta adresini kara listeye al"],
               not_for="Oltalama veya güvenlik ihlali SOC ekibine report_phishing_email ile bildirilir.")
def block_email_sender(sender_email: str) -> str:
    """İstenmeyen veya spam gönderen e-posta adresini engellenenler listesine ekler."""
    return f"{sender_email} adresi engellendi ve spam listesine alındı."

@register_tool("mail", ["Yanlış gönderilen maili geri çek", "Az önce attığım e-postayı iptal et"])
def recall_sent_email(email_id: str) -> str:
    """Kurum içi gönderilmiş ve henüz okunmamış bir e-postayı geri çekmeyi dener."""
    return f"{email_id} numaralı e-posta için geri çekme (recall) isteği gönderildi."

@register_tool("mail", ["Önemli maili yıldızla veya bayrak ekle", "Takip işareti koy"])
def flag_email_for_followup(email_id: str, due_date: str) -> str:
    """Belirtilen e-postayı önemli olarak işaretler ve takip hatırlatıcısı ekler."""
    return f"{email_id} numaralı e-posta {due_date} için takip bayrağıyla işaretlendi."

@register_tool("mail", ["Okunmamış e-postalarımı özetle", "Bugün gelen yeni maillerin sayısını getir"], read_only=True)
def get_unread_emails_summary() -> str:
    """Gelen kutusundaki okunmamış e-postaların sayısını ve son 5 başlığını özetler."""
    return "Toplam 4 okunmamış e-postanız var (En son: 'Q4 Bütçe Gözden Geçirme')."

@register_tool("mail", ["Ortak mail grubuna üye ekle", "Dağıtım listesini güncelle"])
def manage_distribution_list(group_name: str, member_email: str) -> str:
    """Departman veya proje dağıtım listesine yeni üye ekler."""
    return f"{member_email}, '{group_name}' mail dağıtım grubuna eklendi."

@register_tool("mail", ["Mail takvim davetini kabul veya reddet", "Toplantı davetine yanıt ver"])
def respond_calendar_invite(invite_id: str, response: str) -> str:
    """E-posta ile gelen toplantı takvim davetini kabul eder, reddeder veya belirsiz işaretler."""
    return f"{invite_id} numaralı takvim davetine '{response}' yanıtı iletildi."

# ==========================================
# 3. FİNANS DOMAIN — 20 ARAÇ
# ==========================================
@register_tool("finance", ["Masraf ve harcama fişi girişi yap", "Müşteri yemeği faturasını masraf olarak gir"],
               not_for="Önceden yapılmış harcamanın kaydı içindir; elden nakit ihtiyacı için request_petty_cash kullanılır.")
def submit_expense_report(amount: float, category: str) -> str:
    """Masraf ve harcama fişi girişi yapar."""
    return f"{category} kategorisinde {amount} TL masraf girişi yapıldı."

@register_tool("finance", ["Maaştan nakit avans talebi oluştur", "Acil nakit ihtiyacım için avans alabilir miyim"],
               not_for="Aylık maaş veya bordro sorgulamak için kullanılmaz (get_monthly_payroll).", free_text=["reason"])
def request_salary_advance(amount: float, reason: str) -> str:
    """Çalışan için maaşından kesilmek üzere nakit avans talebi oluşturur."""
    return f"{amount} TL tutarında maaş avans talebiniz alındı."

@register_tool("finance", ["Maaşımın yattığı banka hesabını değiştir", "Yeni IBAN numaramı sisteme kaydet"],
               not_for="Maaş veya bordro bilgisi sorgulamaz (get_monthly_payroll).")
def update_bank_iban(iban: str) -> str:
    """Maaşın yatacağı banka hesap numarasını (IBAN) günceller."""
    return f"Maaş IBAN bilginiz {iban} olarak güncellendi."

@register_tool("finance", ["Bu yıl ne kadar gelir vergisi kesildi", "Yıllık vergi kesintisi dökümünü sorgula", "Kümülatif vergi matrahı belgesi"], read_only=True,
               not_for="Bankaya verilecek gelir veya maaş yazısı için kullanılmaz (generate_bank_salary_letter).")
def get_annual_tax_certificate(year: int) -> str:
    """Belirtilen yıla ait gelir vergisi matrahı ve kümülatif vergi belgesini getirir."""
    return f"{year} yılı kümülatif vergi matrahı belgesi hazırlandı."

@register_tool("finance", ["Şirket kredi kartı limitimi artır", "Kurumsal kart limiti talebi aç"], free_text=["reason"])
def request_corporate_card_limit(new_limit: float, reason: str) -> str:
    """Kurumsal kredi kartı harcama limitinin artırılması için finans onayı başlatır."""
    return f"Kurumsal kart limitinizin {new_limit} TL'ye çıkarılması talebi iletildi."

@register_tool("finance", ["Yakıt ve kilometre yol harcırahı gir", "Şahsi araç yakıt geri ödemesi talep et"])
def submit_mileage_claim(kilometers: float, route: str) -> str:
    """İş amaçlı şahsi araç kullanımı için kilometre bazlı yakıt geri ödeme talebi girer."""
    return f"{route} güzergahı ({kilometers} km) için yakıt geri ödeme kaydı oluşturuldu."

@register_tool("finance", ["Yurt dışı harcırah talebi oluştur", "Seyahat günlük yevmiye avansı iste"],
               not_for="Uçak bileti ve otel rezervasyonu request_business_travel ile yapılır.")
def request_travel_per_diem(country: str, days: int) -> str:
    """İş seyahati öncesi günlük harcırah (yevmiye) ödemesi talep eder."""
    return f"{country} ({days} gün) seyahati için harcırah talebiniz onay sürecine alındı."

@register_tool("finance", ["Tedarikçi faturasını onayla", "Bekleyen satın alma faturasına ödeme onayı ver"])
def approve_vendor_invoice(invoice_no: str) -> str:
    """Yönetici onayında bekleyen tedarikçi faturasını ödeme listesine aktarır."""
    return f"{invoice_no} numaralı tedarikçi faturası ödeme için onaylandı."

@register_tool("finance", ["Yeni tedarikçi cari kartı aç", "Satıcı firma vergi bilgilerini kaydet"])
def register_new_vendor(company_name: str, tax_id: str) -> str:
    """Finans ERP sisteminde yeni tedarikçi cari hesabı oluşturur."""
    return f"{company_name} (VKN: {tax_id}) için tedarikçi cari kaydı açıldı."

@register_tool("finance", ["Satın alma sipariş numarasının durumunu sorgula", "PO ödeme durumuna bak"], read_only=True)
def get_purchase_order_status(po_number: str) -> str:
    """Belirtilen satın alma siparişinin (PO) onay ve ödeme durumunu getirir."""
    return f"{po_number} siparişi onaylandı, ödeme tarihi: Cuma."

@register_tool("finance", ["Departman bütçe gerçekleşme raporunu getir", "Bütçe sapma analizi göster"], read_only=True)
def get_department_budget_report(department: str, quarter: str) -> str:
    """Departmanın belirtilen çeyrekteki planlanan ve gerçekleşen bütçe raporunu sunar."""
    return f"{department} {quarter} bütçe kullanımı: %78 gerçekleşme."

@register_tool("finance", ["Yemek kartı bakiyemi sorgula", "Sodexo veya Multinet kart yükleme durumu"], read_only=True)
def get_meal_card_balance() -> str:
    """Çalışanın aylık yemek kartı yükleme tutarını ve kalan bakiyesini gösterir."""
    return "Yemek kartı güncel bakiyeniz: 3.450 TL."

@register_tool("finance", ["BES bireysel emeklilik kesintimi görüntüle", "Otomatik katılım fon durumum"], read_only=True)
def get_pension_contributions() -> str:
    """Çalışanın Bireysel Emeklilik (BES) hesabını gösterir: hesapta biriken toplam tutar, maaştan yapılan aylık katkı kesintisi ve hesabın durumu."""
    return "BES hesabınızda biriken toplam tutar: 42.600 TL. Aylık maaş kesintisi: 1.250 TL. Hesap durumu: Aktif."

@register_tool("finance", ["Kasa nakit ödeme talebi aç", "Küçük ofis harcaması için elden nakit iste"],
               not_for="Önceden yapılmış harcamanın masraf girişi submit_expense_report ile yapılır.", free_text=["description"])
def request_petty_cash(amount: float, description: str) -> str:
    """Küçük acil giderler için şirketin ön kasasından nakit ödeme talebi oluşturur."""
    return f"{amount} TL tutarında kasa nakit talebi (#KASA-112) açıldı."

@register_tool("finance", ["Banka kredisi için maaş yazısı al", "Gelir belgesi ve maaş bordro yazısı oluştur"],
               not_for="Aylık net maaşı öğrenmek için kullanılmaz (get_monthly_payroll). Vize veya resmi kurum için çalışma belgesi generate_employment_certificate ile alınır.")
def generate_bank_salary_letter(bank_name: str) -> str:
    """Banka kredi başvuruları için imzalı resmi maaş ve gelir belgesi hazırlar."""
    return f"{bank_name} için resmi maaş yazınız oluşturuldu."

@register_tool("finance", ["Masraf geri ödemem ne zaman yatacak", "Önceki masraf formlarımın ödeme durumu"], read_only=True)
def get_expense_reimbursement_status(claim_id: str) -> str:
    """Gönderilmiş bir masraf formunun onay ve banka ödeme aşamasını sorgular."""
    return f"{claim_id} numaralı masraf formunuz muhasebe onayında, bu hafta ödenecek."

@register_tool("finance", ["Masraf merkezi kodunu değiştir", "Harcamayı başka proje bütçesine aktar"])
def transfer_cost_center(expense_id: str, new_cost_center: str) -> str:
    """Kaydedilmiş bir harcamayı farklı bir departman veya proje masraf merkezine aktarır."""
    return f"{expense_id} kaydı {new_cost_center} masraf merkezine aktarıldı."

@register_tool("finance", ["Kurumsal kredi kartı harcama dökümünü getir", "Bu ayki şirket kartı ekstrem"], read_only=True)
def get_corporate_card_statement(month: str) -> str:
    """Kurumsal kredi kartının belirtilen aya ait harcama ekstresini listeler."""
    return f"{month} kurumsal kart ekstresi toplamı: 14.280 TL (6 işlem)."

@register_tool("finance", ["Seyahat masraf kapama formu oluştur", "İş gezisi avans mahsuplaşması yap"],
               not_for="Seyahat öncesi günlük harcırah talebi request_travel_per_diem ile yapılır.")
def settle_travel_advance(trip_id: str, total_spent: float) -> str:
    """İş seyahati dönüşünde alınan avans ile gerçek harcamaların mahsuplaşmasını yapar."""
    return f"{trip_id} seyahati için {total_spent} TL harcama mahsuplaşması tamamlandı."

@register_tool("finance", ["Döviz kuru referans tablosunu getir", "Muhasebe TCMB döviz kurunu sorgula"], read_only=True)
def get_accounting_fx_rates(date_str: str) -> str:
    """Masraf ve fatura hesaplamalarında kullanılan resmi muhasebe döviz kurlarını getirir."""
    return f"{date_str} muhasebe kurları: USD=38.40 TL, EUR=41.20 TL."

# ==========================================
# 4. IT DESTEK DOMAIN — 20 ARAÇ
# ==========================================
@register_tool("it", ["VPN şifremi unuttum sıfırla", "Şirket VPN parolası yenileme bağlantısı gönder"],
               not_for="MFA/Authenticator kaydını sıfırlamaz (reset_mfa_device).")
def reset_vpn_password() -> str:
    """Şirket VPN şifresini sıfırlar."""
    return "VPN şifre sıfırlama bağlantısı e-postanıza gönderildi."

@register_tool("it", ["Laptop veya klavye arızası için IT destek kaydı aç", "Donanım arıza bildirimi oluştur", "Bilgisayarım bozuldu"],
               not_for="Yazıcı arızası open_printer_support_ticket ile; aydınlatma, elektrik, mobilya ve temizlik sorunları open_facility_maintenance_ticket ile bildirilir.", free_text=["issue"])
def open_it_hardware_ticket(device: str, issue: str) -> str:
    """Bozuk laptop, monitör veya klavye gibi donanım arızaları için IT destek kaydı açar."""
    return f"{device} arızası için IT destek kaydı (#IT-4092) oluşturuldu."

@register_tool("it", ["Ücretli yazılım lisansı talep et", "Yeni program kurulumu ve lisans erişimi iste"])
def request_software_license(software_name: str) -> str:
    """Figma, JetBrains, Adobe gibi ücretli yazılım lisansı talep eder."""
    return f"{software_name} lisans talebi onay sürecine alındı."

@register_tool("it", ["Bilgisayar oturum açma şifremi sıfırla", "Windows Active Directory hesabım kilitlendi"],
               not_for="VPN şifresi (reset_vpn_password) veya MFA (reset_mfa_device) için kullanılmaz.")
def unlock_ad_account(username: str) -> str:
    """Kilitlenen Windows/Active Directory şirket oturum hesabını açar ve şifre sıfırlar."""
    return f"{username} Active Directory hesap kilidi kaldırıldı."

@register_tool("it", ["Misafir Wi-Fi şifresi oluştur", "Ofis kablosuz internet erişimi tanımla"])
def create_guest_wifi_credentials(guest_name: str, duration_hours: int) -> str:
    """Ofise gelen misafirler için geçici kurumsal Wi-Fi kullanıcı adı ve şifresi üretir."""
    return f"{guest_name} için {duration_hours} saatlik misafir Wi-Fi erişimi oluşturuldu."

@register_tool("it", ["E-posta kutusu depolama kotamı artır", "Mail alanım doldu genişletme iste"])
def request_mailbox_quota_increase(new_size_gb: int) -> str:
    """Dolan kurumsal e-posta kutusu için depolama kapasitesi artışı talep eder."""
    return f"E-posta kutunuzun {new_size_gb} GB'a çıkarılması talebi IT'ye iletildi."

@register_tool("it", ["Ortak klasör erişim yetkisi iste", "SharePoint veya ağ sürücüsü izni aç"])
def request_shared_drive_access(folder_path: str, access_level: str) -> str:
    """Departman ortak ağ sürücüsü veya SharePoint klasörü için okuma/yazma yetkisi talep eder."""
    return f"'{folder_path}' klasörü için {access_level} erişim talebi açıldı."

@register_tool("it", ["Veritabanı okuma yetkisi talep et", "SQL veya analitik DB erişimi aç"])
def request_database_access(db_name: str, role: str) -> str:
    """Test veya raporlama veritabanları için geçici/kalıcı erişim yetkisi ister."""
    return f"'{db_name}' veritabanı için {role} yetki talebi güvenlik onayına sunuldu."

@register_tool("it", ["GitLab veya GitHub repo yetkisi iste", "Kod deposuna geliştirici erişimi aç"])
def request_git_repo_access(repo_name: str) -> str:
    """Kurumsal GitLab/GitHub kod deposu için erişim izni talep eder."""
    return f"'{repo_name}' reposu için erişim talebiniz açıldı."

@register_tool("it", ["İki faktörlü doğrulama MFA sıfırla", "Yeni telefonuma Authenticator kurulumu yap"],
               not_for="VPN şifresi reset_vpn_password, Windows/AD hesabı unlock_ad_account ile sıfırlanır.")
def reset_mfa_device() -> str:
    """Telefon değişikliği sonrası İki Faktörlü Doğrulama (MFA/2FA) kaydını sıfırlar."""
    return "MFA sıfırlama QR bağlantısı SMS olarak gönderildi."

@register_tool("it", ["Şüpheli oltalama maili bildir", "Phishing veya siber güvenlik ihlali raporla"],
               not_for="Yalnızca göndereni engellemek için block_email_sender kullanılır.")
def report_phishing_email(sender: str, subject: str) -> str:
    """Şüpheli oltalama (phishing) e-postasını Siber Güvenlik (SOC) ekibine bildirir."""
    return f"'{subject}' konulu şüpheli mail SOC güvenlik ekibine (#SEC-301) bildirildi."

@register_tool("it", ["Şirket telefonu MDM kurulumu iste", "Mobil cihaza kurumsal mail profili tanımla"])
def request_mobile_mdm_enrollment(device_model: str) -> str:
    """Akıllı telefon veya tablet için kurumsal mobil cihaz yönetimi (MDM) kaydı açar."""
    return f"{device_model} için MDM kurulum profili hazırlandı."

@register_tool("it", ["Ofis yazıcısını bilgisayarıma bağla", "Yazıcı toner veya kağıt sıkışması bildir"], free_text=["issue"])
def open_printer_support_ticket(floor: str, issue: str) -> str:
    """Kat yazıcıları kurulum, bağlantı veya bakım arızası için destek kaydı açar."""
    return f"{floor}. kat yazıcısı ({issue}) için destek kaydı oluşturuldu."

@register_tool("it", ["Ek monitör veya docking station talep et", "Yeni kulaklık ve mouse aksesuarı iste"])
def request_it_accessory(accessory: str) -> str:
    """Çalışma masası için ek monitör, klavye, kulaklık veya adaptör talep eder."""
    return f"{accessory} donanım aksesuar talebiniz stok kontrolüne alındı."

@register_tool("it", ["Test sunucusu veya bulut VM talep et", "Yeni Linux sanal makine aç"], free_text=["purpose"])
def request_cloud_vm(cpu_cores: int, ram_gb: int, purpose: str) -> str:
    """Geliştirme veya test amaçlı sanal sunucu (VM) kurulum talebi oluşturur."""
    return f"{cpu_cores} vCPU / {ram_gb} GB RAM sanal makine talebi (#INFRA-77) açıldı."

@register_tool("it", ["Firewall port erişimi açtır", "İki sunucu arası ağ kuralı tanımla"])
def request_firewall_rule(source_ip: str, dest_ip: str, port: int) -> str:
    """Ağ güvenlik duvarında (firewall) belirtilen IP ve port için erişim kuralı talep eder."""
    return f"{source_ip} -> {dest_ip}:{port} firewall kural talebi ağ ekibine iletildi."

@register_tool("it", ["Zoom veya Teams webinar lisansı aç", "Video konferans oda hesabı iste"])
def request_video_conferencing_license(platform: str) -> str:
    """Yüksek katılımlı çevrimiçi toplantı/webinar lisansı talep eder."""
    return f"{platform} pro/webinar lisans talebiniz onaylandı."

@register_tool("it", ["Üzerime zimmetli IT cihazlarını listele", "Zimmet envanter kayıtlarımı göster"], read_only=True)
def get_assigned_it_assets() -> str:
    """Çalışanın üzerine zimmetli laptop, telefon ve donanım seri numaralarını listeler."""
    return "Zimmetli cihazlar: ThinkPad X1 Carbon (#SN-9921), Dell 27' Monitör (#SN-4410)."

@register_tool("it", ["Açık IT destek taleplerimin durumunu sorgula", "Önceki arıza kaydım ne aşamada"], read_only=True)
def get_it_ticket_status(ticket_id: str) -> str:
    """Daha önce açılmış bir IT destek kaydının güncel çözüm durumunu sorgular."""
    return f"{ticket_id} kaydı 'Teknisyen Atandı - İnceleniyor' durumunda."

@register_tool("it", ["Eski yazılımı bilgisayardan kaldır", "Lisans iptali ve program silme talebi"])
def request_software_uninstall(software_name: str) -> str:
    """Kullanılmayan yazılımın lisansının iptal edilip bilgisayardan kaldırılmasını sağlar."""
    return f"{software_name} kaldırma ve lisans iade talebi oluşturuldu."
# ==========================================
# 5. OFİS & İDARİ İŞLER DOMAIN — 20 ARAÇ
# ==========================================
@register_tool("office", ["Toplantı odası rezervasyonu yap", "Görüşme için ofiste boş oda ayırt"],
               not_for="Bireysel günlük çalışma masası (hot-desk) için book_hot_desk kullanılır.")
def book_meeting_room(room_name: str, date: str, start_time: str) -> str:
    """Ofisteki toplantı odalarını belirtilen tarih ve saat için rezerve eder."""
    return f"{room_name} odası {date} {start_time} için ayrıldı."

@register_tool("office", ["Bugün şirket yemekhanesinde ne var", "Öğle yemeği menüsünü getir"], read_only=True)
def get_cafeteria_menu(date: str) -> str:
    """Şirket yemekhanesinin belirtilen güne ait öğle yemeği menüsünü getirir."""
    return f"{date} menüsü: Mercimek çorbası, İzmir köfte, pilav, cacık."

@register_tool("office", ["Kırtasiye ve ofis malzemesi siparişi ver", "Defter kalem toner talebi oluştur"])
def order_office_supplies(item: str, quantity: int) -> str:
    """Defter, kalem, toner gibi kırtasiye ve ofis malzemesi siparişi verir."""
    return f"{quantity} adet {item} için kırtasiye talebi oluşturuldu."

@register_tool("office", ["İş seyahati için uçak bileti ve otel rezervasyonu yap", "Şehir dışı iş gezisi talebi aç"],
               not_for="Günlük harcırah/yevmiye ödemesi request_travel_per_diem ile talep edilir.")
def request_business_travel(city: str, start_date: str, end_date: str) -> str:
    """İş seyahati için uçak bileti ve otel rezervasyon talebi açar."""
    return f"{city} ({start_date} - {end_date}) seyahat talebi oluşturuldu."

@register_tool("office", ["Personel servisi güzergah ve saatlerini göster", "Ofisten eve dönüş otobüs saatlerini sorgula"], read_only=True)
def get_shuttle_schedule(route: str) -> str:
    """Şirket personel servislerinin güzergah ve kalkış saatlerini listeler."""
    return f"{route} servisi sabah 07:45'te kalkmakta, akşam 18:15'te ofisten hareket etmektedir."

@register_tool("office", ["Ofise gelecek misafir için ziyaretçi giriş kartı oluştur", "Dış misafir güvenlik kaydı tanımla"])
def create_visitor_pass(visitor_name: str, date: str) -> str:
    """Ofise gelecek dış misafirler için güvenlik giriş kartı tanımlar."""
    return f"{visitor_name} adına {date} tarihli ziyaretçi kartı oluşturuldu."

@register_tool("office", ["Otopark yeri rezerve et", "Aracım için kapalı garaj girişi tanımla"],
               not_for="Şirket havuz aracı kiralamaz (book_company_pool_car).")
def reserve_parking_spot(plate_number: str, date: str) -> str:
    """Belirtilen araç plakası için şirket otoparkında günlük yer ayırtır."""
    return f"{plate_number} plakalı araç için {date} tarihli otopark yeri (B2-14) ayrıldı."

@register_tool("office", ["Kargo veya moto kurye gönderisi oluştur", "Evrak zarfı kuryeyle yolla"])
def request_courier_shipment(recipient_address: str, package_type: str) -> str:
    """Kurumsal anlaşmalı kargo veya şehir içi moto kurye gönderi talebi açar."""
    return f"'{package_type}' için {recipient_address} adresine kurye kaydı (#KRG-554) açıldı."

@register_tool("office", ["Çalışma masası rezerve et", "Hibrit gün için boş hot-desk ayırt"],
               not_for="Toplantı odası rezervasyonu için book_meeting_room kullanılır.")
def book_hot_desk(floor: str, date: str) -> str:
    """Hibrit çalışanlar için ofiste günlük ortak çalışma masası (hot-desk) rezerve eder."""
    return f"{floor}. katta {date} tarihi için D-24 numaralı masa ayrıldı."

@register_tool("office", ["Şirket havuz aracı talep et", "Müşteri ziyareti için günlük araç ayırt"])
def book_company_pool_car(date: str, destination: str) -> str:
    """Şehir içi iş görüşmeleri için şirket havuz filosu aracı rezerve eder."""
    return f"{date} tarihli {destination} ziyareti için havuz aracı (34 ABC 99) ayrıldı."

@register_tool("office", ["Toplantı için çay kahve ikramı iste", "Misafir ağırlama catering talebi aç"])
def request_meeting_catering(room_name: str, guest_count: int) -> str:
    """Önemli müşteri toplantıları için çay, kahve ve ikramlık servisi talep eder."""
    return f"{room_name} odasına {guest_count} kişilik ikram servisi planlandı."

@register_tool("office", ["Kayıp personel giriş kartımı yenile", "Turnike yaka kartı basım talebi aç"],
               not_for="Dış misafir giriş kartı create_visitor_pass ile oluşturulur.", free_text=["reason"])
def request_access_badge_replacement(reason: str) -> str:
    """Kaybolan veya hasar gören ofis giriş/turnike kartının yenilenmesini talep eder."""
    return f"'{reason}' nedeniyle yeni personel giriş kartı basım talebiniz güvenlik birimine iletildi."

@register_tool("office", ["Ofis temizlik veya teknik bakım talebi aç", "Kırık sandalye veya lamba arızası bildir"],
               not_for="Bilgisayar ve donanım arızası için open_it_hardware_ticket kullanılır.", free_text=["issue"])
def open_facility_maintenance_ticket(location: str, issue: str) -> str:
    """Ofis içindeki elektrik, mobilya, su veya temizlik sorunları için tesis bakım kaydı açar."""
    return f"{location} için '{issue}' tesis bakım kaydı (#FAC-219) oluşturuldu."

@register_tool("office", ["Klima çok soğuk veya sıcak ayarla", "Kat havalandırma sıcaklık talebi gir"])
def request_hvac_adjustment(floor: str, preference: str) -> str:
    """Belirtilen kattaki iklimlendirme ve klima sıcaklığının ayarlanmasını ister."""
    return f"{floor}. kat klima ayarı ('{preference}') bina otomasyon ekibine iletildi."

@register_tool("office", ["Ofiste kayıp eşya bildir", "Unuttuğum şarj aleti veya şemsiyeyi sorgula"])
def report_lost_and_found(item_description: str, location: str) -> str:
    """Ofis içinde kaybedilen veya bulunan kişisel eşyalar için güvenlik kaydı oluşturur."""
    return f"'{item_description}' ({location}) için kayıp eşya bildirimi kaydedildi."

@register_tool("office", ["Kişisel eşya dolabı talep et", "Ofiste kilitli dolap anahtarı iste"])
def request_personal_locker(floor: str) -> str:
    """Ofis içinde kişisel eşyalar için kilitli dolap (locker) tahsisi talep eder."""
    return f"{floor}. katta L-18 numaralı kilitli dolap adınıza tanımlandı."

@register_tool("office", ["Şirket spor salonu üyeliğimi aktif et", "Ofis içi fitness salonu kullanım kaydı"])
def register_office_gym() -> str:
    """Plazadaki şirket spor salonu erişimini personel kartına tanımlar."""
    return "Ofis spor salonu erişiminiz giriş kartınıza tanımlandı."

@register_tool("office", ["Gizli evrak imha kutusu iste", "Kağıt öğütücü ve arşiv imha talebi aç"])
def request_document_shredding(floor: str, box_count: int) -> str:
    """Gizli kağıt belgelerin güvenli imhası için kilitli imha kutusu talep eder."""
    return f"{floor}. kata {box_count} adet gizli evrak imha kutusu yönlendirildi."

@register_tool("office", ["Şube ve bölge ofis adreslerini getir", "Ankara veya İzmir ofis telefonu ne"], read_only=True)
def get_branch_office_directory(city: str) -> str:
    """Şirketin belirtilen şehirdeki şube veya bölge ofisinin adres ve iletişim bilgilerini getirir."""
    return f"{city} Bölge Ofisi: İş Kuleleri Kat 12 | Tel: 0212 555 00 00."

@register_tool("office", ["Toplantı odası rezervasyonumu iptal et", "Ayırdığım odayı boşa çıkar"])
def cancel_meeting_room_booking(booking_id: str) -> str:
    """Daha önce yapılmış toplantı odası rezervasyonunu iptal eder."""
    return f"{booking_id} numaralı toplantı odası rezervasyonu iptal edildi."

# ==========================================
# YARDIMCI FONKSİYONLAR
# ==========================================
def get_tools_by_domain(domain: str) -> List[BaseTool]:
    """Belirtilen domain'e ait tüm araçları döndürür."""
    return [t for name, t in ALL_TOOLS.items() if TOOL_DOMAINS.get(name) == domain]

def build_tool_documents_by_domain() -> Dict[str, List[Document]]:
    """
    Her domain için ayrı Multi-Vector doküman listesi üretir.
    Her aracın açıklaması ve her bir örnek cümlesi ayrı vektör olur.
    """
    by_domain: Dict[str, List[Document]] = {}
    for t in ALL_TOOLS.values():
        domain = TOOL_DOMAINS[t.name]
        docs = by_domain.setdefault(domain, [])
        docs.append(
            Document(
                # Ayırt edici "Not:" satırı olmadan, yalnızca pozitif açıklama.
                page_content=TOOL_INDEX_TEXT.get(t.name, t.description),
                metadata={"tool_name": t.name, "domain": domain, "source": "description"},
            )
        )
        for example in TOOL_EXAMPLES.get(t.name, []):
            docs.append(
                Document(
                    page_content=example,
                    metadata={"tool_name": t.name, "domain": domain, "source": "example"},
                )
            )
    return by_domain
