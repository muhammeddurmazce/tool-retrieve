# tool-retrieve

Çok ajanlı kurumsal asistan: bir mesajdaki birden çok isteği ilgili alan ajanlarına verir. Her ajan, 102 araçtan yalnızca
işinin gerektirdiklerini retrieval ile bulup bağlar; böylece context şişmez. Araçlar sahtedir (sabit veri döndürür).

## Akış (`team.py`)

1. **Asistan** bütün mesajı ve geçmişi görür, alan kılavuzlarını görmez. Baştan plan yapmaz: her turda o an yapılabilecek
   işleri ajanlara verir (`delegate`). İş kullanıcının sözleriyle yazılır, yanında araç arama ifadeleri gider.
2. **Araç araması** (`retriever.py`): her ifade için ajanın kendi alanındaki en iyi 4 araç bağlanır.
3. **Alan ajanı** kendi uzun kılavuzuyla (`prompts/<alan>.md`) ve bağlanan araçlarla çalışır. Araç yetmezse `find_tools`
   ile arar, olgusal bilgi eksikse `ask_user` ile sorar. Farklı ajanlar aynı anda çalışır.
4. **Rapor** koddan yazılır: çağrılar, ham çıktıları, sorular ve ajanın notu.
5. **Asistan** raporları görür, kalan işe karar verir; iş kalmayınca kullanıcıya yanıtı yazar.

Başka bir ajanın sonucunu bekleyen iş (`waits_for`) o rapor gelmeden başlamaz. Sohbetin durumu mesaj geçmişidir; bekleyen
veya yapılmış iş için ayrı kayıt yoktur.

Kodda duran kurallar: bağlı olmayan araç çalışmaz; başarılı bir çağrı aynı mesajda ikinci kez çalışmaz; adres alanında
adres yoksa çağrı modele geri döner.

Döngüler hata anında da biter: iki döngü de en çok 8 tur sürer, yanıt vermeyen araç 60 saniyede kesilir, boş ya da
okunamayan model yanıtı yeniden istenir. Son yanıt yazılamadan kesilirse kullanıcıya ne yapıldığı çağrı kayıtlarından yazılır.

## Sınırlar

- Gizlilik ve tutar sınırı gibi kesin kurallar yalnızca kılavuzda yazıyor; model bunlara her zaman uymuyor. Gerçek
  araçlarda bunları aracın kendisi ya da bir onay adımı denetlemeli.
- Ham araç çıktıları sonraki ajanlara ve 5 tur boyunca geçmişe taşınır; uzun çıktılı araçlarda context'i büyütür.
- `prompts/` içindeki kılavuzlar temsilidir.

## Akış izi

Arayüzün sağ yarısı seçili mesajın bütün adımlarını çalışırken gösterir. Ajanın adımları kendi kutusunun içindedir; bir adıma
tıklayınca giden ve gelen veri kesilmeden açılır.
"İzi kopyala" kapalı bölümler dahil bütün adımları başlıklarıyla düz metin olarak kopyalar.

| Adım | Giden | Gelen |
| --- | --- | --- |
| Asistanın kararı, ajan modeli | sistem promptu, bütün mesajlar, bağlı araçların tanımları | yanıt, araç çağrıları, varsa düşünme metni, token |
| Ajan | verilen iş ve arama ifadeleri | asistana dönen rapor |
| Araç araması | embedding modeline giden metin | bulunan araçlar, skorları, eşleşen metin; bağlananlar |
| Araç çağrısı | argümanlar | ham çıktı ve durum |

İz yalnızca arayüzde tutulur, diske yazılmaz. Kılavuzlar ve mesajlar olduğu gibi göründüğü için arayüz varsayılan olarak
yalnızca bu bilgisayardan açılır (`--host`).

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| `team.py` | Asistan ve alan ajanları |
| `agent.py` | Ajanın araç döngüsü; ayrıca karşılaştırma için ajansız tek döngülü asistan |
| `prompts/` | Alan kılavuzları |
| `retriever.py`, `tools_pool.py` | Araç araması ve 102 sahte araç |
| `app.py`, `ui.html` | Web arayüzü: solda sohbet, sağda canlı akış izi |
| `flow_trace.py` | Akış izi: her katmana giden ve ondan gelen veri |
| `main.py` | Konsol sohbeti |
| `evals/run.py` | Kısmi başarı, çok turlu ve uçtan uca senaryolar; mesaj başına maliyeti yazar |
| `evals/many_requests.py`, `evals/domain_rules.py` | Beş-altı istekli mesajlar; alan kılavuzlarına uyma |
| `llm_trace.py`, `run_log.py` | LLM çağrılarının ve eval koşularının kaydı |
| `eski/` | Baştan plan yapan önceki mimari. `evals/run.py` senaryoları buradan alır |

## Kurulum ve çalıştırma

```
python -m venv venv
pip install -r requirements.txt
cp config.example.py config.py                      # sunucu adresi, model adları

python app.py                                       # web arayüzü: http://127.0.0.1:8765
python main.py                                      # konsol; LOG_LEVEL=INFO verilen işleri, aramayı ve araç çağrılarını gösterir
python -m unittest discover -s tests                # model gerekmez

python evals/run.py partial --only d,h --repeat 3   # kısmi başarı
python evals/run.py multi                           # çok turlu
python evals/run.py scenario                        # uçtan uca
python evals/many_requests.py
python evals/domain_rules.py
```

Eval'ler ajanlı mimariyi koşar. Karşılaştırmak için `--mimari tek`, `tek-uzun` (kılavuzlu tek döngü) veya `eski` ekle.

Eski mimarinin arayüzü (kendi `retriever.py` kopyasını kullanır): `cd eski && PYTHONPATH=.. python app.py`
