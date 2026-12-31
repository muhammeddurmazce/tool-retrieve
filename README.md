# tool-retrieve

Kurumsal asistan: 102 araçtan yalnızca mesajın gerektirdiklerini retrieval ile bulup bağlar ve birden çok istek
içeren mesajı tek döngüde yapar. Araçlar sahtedir (sabit veri döndürür).

## Akış (`agent.py`)

1. **Arama ifadeleri** (1 LLM çağrısı): mesajın gerektirdiği her işlem ve getirilmesi gereken her bilgi için kısa bir
   ifade yazılır. İfadeler yalnızca araç bulmak içindir; işi bölmez, sıralamaz, bağımlılık kurmaz.
2. **Araç araması** (`retriever.py`): her ifade için en iyi 4 araç bağlanır. Geçmişte çağrılan araçlar da bağlı kalır.
3. **Tek döngü**: model bütün mesajı, geçmişi ve araç sonuçlarını görür. Bağlı araç yetmezse `find_tools` ile arar,
   olgusal bilgi eksikse `ask_user` ile sorar. Araç çağırmayan yanıt döngüyü bitirir ve kullanıcıya gider.

Sohbetin durumu mesaj geçmişidir; bekleyen iş, yapılmış iş veya bağımlılık için ayrı kayıt yoktur.

Kodda duran kurallar yalnızca şunlardır: bağlı olmayan araç çalışmaz; aynı çağrı bir mesajda iki kez çalışmaz; adres
alanında adres yoksa çağrı modele geri döner; yarıda kesilen turda yapılmış işlemler geçmişte kalır.

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| `agent.py` | Asistan |
| `retriever.py`, `tools_pool.py` | Araç araması ve 102 sahte araç (eskiyle aynı) |
| `main.py` | Konsol sohbeti |
| `evals/run.py` | Eski uçtan uca senaryolar, iki mimaride de koşar; mesaj başına maliyeti yazar |
| `evals/many_requests.py` | Beş-altı istekli mesajlar |
| `llm_trace.py`, `run_log.py` | LLM çağrılarının ve eval koşularının kaydı |
| `eski/` | Önceki çok ajanlı mimarinin tamamı (planlayıcı, alan ajanları, sentez, web arayüzü, testler) |

## Kurulum ve çalıştırma

```
python -m venv venv
pip install -r requirements.txt
cp config.example.py config.py                      # sunucu adresi, model adları

python main.py                                      # LOG_LEVEL=INFO aramayı ve araç çağrılarını gösterir
python -m unittest discover -s tests                # model gerekmez

python evals/run.py partial --only d,h --repeat 3   # kısmi başarı
python evals/run.py multi                           # çok turlu
python evals/run.py scenario                        # uçtan uca
python evals/many_requests.py                       # her birine --eski eklenirse eski mimari koşar
```

Eski mimariyi çalıştırmak için: `cd eski && PYTHONPATH=.. python app.py`
