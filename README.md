# tool-retrieve

Çok ajanlı kurumsal asistan. Kullanıcının mesajı tek işlemlik alt isteklere bölünür. Her alt istek, Tool RAG ile bulunan araçlarla ilgili alanın ajanına (İK, Mail, Finans, IT, Ofis) yaptırılır. Araçlar sahtedir (102 araç, sabit veri döndürür).

## Akış

1. **Planlayıcı** (1 LLM çağrısı): mesajı alt isteklere böler. Her alt istekte ajan, değer içermeyen kısa bir talimat, kullanıcının o işle ilgili sözlerinden kelimesi kelimesine alıntılar (`user_quotes`), arama ifadesi, bağımlılık ve koşul bulunur. Ajan değerleri (tarih, adres, tutar, numara) planlayıcının yazdığı metinden değil, bu alıntılardan okur; böylece planlayıcının eklediği bir değer ajana ulaşmaz. Alıntılar ana kaynaktır; tüm mesaj da altta, yalnızca "aynı günlere" gibi bir atfı ya da mesajda bu işe ait söylenmiş ortak bir değeri çözmek için durur (karma mod). Alıntı mesajda birebir bulunamazsa hiçbir şey engellenmez, ajan tüm mesajı görür.
2. **Plan doğrulama** (kod): şema, tekrarlı id, geçersiz ve döngüsel bağımlılık kontrol edilir.
3. **Her alt istek** (bağımsızlar paralel, bağımlılar sırayla):
   - Araç araması ajanın kendi alanında yapılır, en iyi 4 aday ajana bağlanır (`retriever.DEFAULT_AGENT_TOP_K`).
   - Alan taşıma (`domain_fallback`) varsayılan olarak kapalıdır: istek planlayıcının seçtiği ajanda kalır, ajana yalnızca kendi alanının adayları bağlanır (başka alanın adayı daha yüksek skorlu olsa bile). Alanında aday yoksa ajan "uygun araç yok" der. `domain_fallback=True` eski davranıştır: retriever başka alanın adayı belirgin öndeyse global sonuçlara geçer, istek araçların bulunduğu alanın ajanına taşınır (çok turlu ölçümde doğru seçilmiş mail işini İK'ya taşıdı).
   - Alan dışı skor yönlendirmesi (`reroute_margin`) varsayılan olarak kapalıdır: dev'de planlayıcı hiç yanlış ajan seçmedi, yönlendirme ise doğru seçimleri bozdu. Açmak için eşik verin ve önce `--reroute-sweep` ile ölçün. Ajan hiç araç çalıştırmadan "uygun araç yok" derse aşağıdaki tur içi yeniden atama devreye girer.
   - Ajan aracı çağırır, eksik bilgiyi sorar, uygun araç olmadığını söyler veya koşulun sağlanmadığını bildirir.
   - **Tur içi yeniden atama** (`no_tool_recovery="reassign"`, varsayılan): bir ajan hiç araç çalıştırmadan "uygun araç yok" derse asistan bu turda bir kez, kısa bir çağrıyla yapılamayan her iş için başka bir ajan seçer ya da işi bırakır. Talimat, alıntılar, bağımlılık ve koşul ilk plandan kalır; yapılmış işler tekrar çalışmaz, iş onu yapamayan ajana geri verilmez. `"replan"` seçeneğinde planlayıcı bu turda bir kez, yapılamayanların ve bu turda yapılanların geri bildirimiyle yeniden planlar: işi başka bir ajana verir ya da bırakır. Kod güvenceleri: yalnızca yapılamayan alt istekler ve onları bekleyenler aynı `task_id` ile yeniden planlanabilir (yapılmış bir işlem tekrar çalışmaz, yeni işlem eklenmez), yapılamayan istek onu deneyen ajana tekrar verilemez, bu turda yapılmış işlere bağımlılık korunur. `"global"` eski davranıştır (kod global aramayla yönlendirir), `"off"` hiçbir şey yapmaz.
4. **Sentez** (1 LLM çağrısı): sonuçlar tek bir Türkçe yanıtta birleştirilir. Değerler yalnızca ham araç çıktılarından alınır.
5. **Sohbet durumu**: yapılan ve bilgi bekleyen işlemler bir sonraki tura bağlam olarak verilir. Bekleyen işlem ele alınmadıkça her yanıtta hatırlatılır; birkaç hatırlatmadan sonra yine ele alınmazsa düşer, ama hatırlatıldığı turun sonunda değil. Kullanıcının cevapladığı bekleyen işlem model zaman aşımı gibi geçici bir nedenle bitmezse açık kalır; kullanıcı isterse yalnızca kalanı yeniden denenir. Önceki turlardan ajana iki ayrı kanal gider:
   - *Kullanıcının sözleri*: alıntılar yalnızca kullanıcının kendi sözlerine (yeni mesaj, önceki kullanıcı mesajları, işlemlerin saklanan alıntıları) karşı doğrulanır. Asistanın yanıtları, planlayıcının talimat ve koşul metinleri, ajanın soruları ve araç çıktıları alıntı sayılmaz; böylece planlayıcının eklediği bir değer çok turda da ajana "kullanıcının sözü" olarak ulaşmaz. Karma ve tam modda önceki kullanıcı mesajları da, yalnızca atıf çözmek için, ayrı bir bölümde verilir.
   - *Yapılmış işlemlerin sonucu*: her yapılmış işlemin bir kimliği vardır (`Y1`, `Y2` ...). Yeni istek önceki bir sonucu ya da ayrıntısını kullanıyorsa planlayıcı çıktıyı kopyalamaz, kimliği `context_refs`'e yazar; kod o işlemin ham ve kesilmemiş çıktısını ajana "önceki turlarda yapılmış işlemlerin sonucu" bölümünde verir. Planlayıcı yine de bir araç çıktısını alıntı diye yazarsa o metin kullanıcının sözü sayılmaz, ilgili işlemin sonucu olarak bu bölüme taşınır.

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| `assistant.py` | Planlayıcı, plan doğrulama, alt isteklerin yürütülmesi, sentez |
| `specialized_agent.py` | ReAct ajanı ve kodda zorlanan kurallar (alan kilidi, okuma-yazma sırası, e-posta kontrolü) |
| `retriever.py` | Tool RAG: çok vektörlü indeks, alan önce arama, isteğe bağlı BM25 hibrit ve reranker |
| `tools_pool.py` | 102 sahte araç, örnek cümleler ve ayırt edici notlar |
| `conversation.py` | Sohbet durumu |
| `app.py`, `ui.html` | Web arayüzü (ek kütüphane gerektirmez) |
| `main.py` | Konsoldan 4 örnek senaryo |
| `evals/eval_retrieval.py` | Araç araması, seçim akışı karşılaştırması ve 20 uçtan uca senaryo |
| `evals/run_all.py` | Bütün eval'leri iki profille koşar, karşılaştırma tablosu yazar |
| `evals/eval_partial.py` | Kısmi başarı: bir işteki kayıtlardan biri yapılamadığında (araç hatası enjeksiyonu) kayıt, yanıt ve bağlı iş doğru mu |
| `evals/eval_planner.py` | Planlayıcı test seti |
| `llm_trace.py` | LLM çağrılarının tam çıktısını kaydeder ve gösterir |
| `run_log.py` | Eval çalıştırmalarını `eval_runs/` altına kaydeder |
| `evals/check_leakage.py` | Ölçüm sızıntısı kontrolü: prompt ve araç örnekleri eval metinleriyle örtüşüyor mu |

## Kurulum

```
python -m venv venv
pip install -r requirements.txt
cp config.example.py config.py   # sunucu adresi, model adları
```

## Çalıştırma ve ölçüm

```
python app.py                                       # http://127.0.0.1:8765
python main.py                                      # ONAY_SOR=1 ile yazma işlemleri onay ister

python evals/run_all.py --check                     # sunucu hazır mı
python evals/run_all.py --repeat 3                  # genel ölçüm: yeni / kismi karşılaştırması (--quick: hızlı deneme)
python evals/eval_partial.py --repeat 3             # kısmi başarı (--only a,f)
python evals/eval_retrieval.py --set dev                  # araç araması (LLM çağrısı yok)
python evals/eval_retrieval.py --set heldout2 --compare-selection --repeat 3   # hiç bakılmamış set
python evals/eval_retrieval.py --scenarios --repeat 3     # --only 5,8 / --verbose
python evals/eval_planner.py --set dev --repeat 3
python evals/eval_planner.py --set heldout --repeat 3
python evals/eval_multiturn.py --repeat 3                 # çok turlu konuşmalar (--only a,g / --verbose)
python evals/eval_replan.py --repeat 3                    # yanlış ajan enjeksiyonu (--modes reassign,replan,global,off)
python evals/eval_replan.py --clean --repeat 3            # enjeksiyonsuz: döngü normal akışı bozuyor mu

python evals/check_leakage.py                             # prompt/araç örnekleri ile eval metinleri örtüşmemeli (çıkış 0)
python evals/eval_retrieval.py --compare-selection --domain-source label   # doğru alan verildiğinde (üst sınır)
python evals/eval_retrieval.py --set dev --reroute-sweep --sweep-phrases planner --repeat 3   # yönlendirme eşiği, planlayıcının ifadeleriyle
python evals/eval_retrieval.py --scenarios --user-context quote           # ajan yalnızca alıntıları görür (atıf için tüm mesaj yok)
python evals/eval_retrieval.py --scenarios --user-context full            # ajan alıntı yerine tüm mesajı görür
python evals/eval_retrieval.py --scenarios --user-context none            # ajan yalnızca talimatı görür (alt sınır)
```

`--compare-selection` varsayılan olarak alanı planlayıcıdan alır (gerçek akış). `--domain-source label` alanı etiketten alır; bu, planlayıcının hep doğru alanı seçtiği varsayımıyla ölçülen üst sınırdır.

`--profile eski|yeni|yalin|kismi` (dört eval betiğinde de var) planlayıcının yükü azaltılmadan önceki ve sonraki davranışı karşılaştırır. `kismi` varsayılandır; `yeni` ondan önceki varsayılandır. `yalin` ayrıca planlayıcıdan arama ifadesi istemez. `kismi`, `yeni`ye ek olarak sonucu çağrı başına tutar (`partial_results`): bir alt istekteki kayıtların yalnızca bir kısmı yapılabildiyse sonuç "kısmen yapıldı" olur; yapılanlar ve yapılamayanlar yanıta, bağlı işlemlere ve sohbet kaydına ayrı ayrı gider, aynı işte yapılmış bir yazma tekrar çalıştırılmaz. Okumayla aynı anda istenip ertelenen bir yazma sonradan yapılmadıysa iş yapılmış sayılmaz. Bir işteki kayıtlardan birinin bilgisi eksikse bilgisi tam olanlar yapılır, eksik olan aynı yanıtta sorulur ve iş açık kalır. Sonraki turda kalan kısım istenirse iş kaldığı yerden sürdürülür. Ayarlar `assistant.PROFILES` içindedir.

Her eval çalıştırması `eval_runs/` altında kendi klasörüne kaydedilir: `output.txt` (ekran çıktısının tamamı) ve `meta.json` (komut, commit, profil, süre, özet sayılar, öğe başına sonuç). `eval_runs/INDEX.md` tüm çalıştırmaları listeler. Sunucu adresleri maskelenir. `EVAL_RUNS_DIR` klasörü değiştirir, `EVAL_RUNS_DIR=off` kaydı kapatır.

Hatalı öğelerde her LLM adımının (planlayıcı, ajan turları, yeniden atama, sentez) tam ve ham çıktısı terminale basılır. `--llm-output hepsi` bunu her öğede yapar, `kapali` hiç yapmaz; heldout içeren setlerde varsayılan `kapali`dır. Bütün çağrılar her durumda çalıştırma klasöründeki `llm_calls.jsonl` dosyasına yazılır, hatalı öğelerde prompt ile birlikte. `main.py` ve `app.py` için `LLM_TRACE=1` ortam değişkeni her çıktıyı geldiği anda terminale basar.

**Dev** seti ayar yaparken incelenir. **Heldout** seti yalnızca ölçüm içindir: heldout'taki hatalara bakarak araç metni veya prompt değiştirilmemelidir. Prompt veya araç örneği değiştirdikten sonra `check_leakage.py` çalıştırılmalıdır. Heldout görülmüş hale gelirse dev'e taşınır ve yeni heldout yazılır (2026-12-20'de böyle yapıldı). `eval_retrieval.py`'de iki heldout var: `heldout` sonuçları görüldü, eski ölçümlerle karşılaştırma için durur; yeni ölçüm `heldout2` ile yapılır.

## Bilinen sınırlamalar

- **Planlayıcı, rehberde olmayan bir işlemi yakın bir alana gönderebilir.** Planlayıcı araç listesini görmez; yalnızca ajan rehberini (`AGENT_DIRECTORY_PROMPT`) görür. Bu yüzden sistemde aracı olmayan ama konusu bir ajana yakın bir isteği o ajana alt istek olarak verebilir. Örneğin zam talebi İK ajanına gider. Bu durumda ajanın elinde uygun araç yoktur ve ajan isteği reddeder; hiçbir yazma işlemi yapılmaz ve kullanıcıya bu işin yapılamadığı söylenir. Uçtan uca güvenlidir: Senaryo 13 (yalnızca kapsam dışı istek) ve Senaryo 15 (kapsam dışı istek başka bir istekle birlikte) bunu ölçer. `eval_planner` ise bunu "fazla alt istek" hatası olarak sayar. Planlayıcıya bunun için ayrı bir kural eklenmedi, çünkü böyle bir kural geçerli istekleri de reddettirebilir.
