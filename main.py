import asyncio
from assistant import AssistantOrchestrator


async def main():
    assistant = AssistantOrchestrator()

    test_queries = [
        # 1. Paralel (İK: 22 tool içinden 1 | Mail: 20 tool içinden 1)
        (
            "SENARYO 1 (Paralel: İK + Mail Ajanı)",
            "Bu ayki maaş bilgilerimi getir ve Muhammed DURMAZ'a günaydın maili at.",
        ),
        # 2. Çapraz Bağımlı + Yoğun Çeldirici (İK -> Mail OOO + Ofis Otopark)
        (
            "SENARYO 2 (Ajan İçi Şartlı + Paralel: İK + Mail OOO + Ofis)",
            "Kalan izin günümü kontrol et, yeterliyse 2026-12-21 ile 2026-12-24 arası yıllık izin gir; "
            "aynı tarihler için mailime ofis dışı otomatik yanıt kur ve 34 XYZ 123 plakam için yarın otopark yeri ayırt.",
        ),
        # 3. Ajanlar Arası Veri Aktarımı (Dalga 1: İK -> Dalga 2: Mail)
        (
            "SENARYO 3 (Çapraz Bağımlı: İK -> Mail Ajanı)",
            "Bu ayki maaş bilgimi getir ve net tutarını muhasebe@sirket.com adresine "
            "'Aralık Bordro Teyidi' başlığıyla mail at.",
        ),
        # 4. 3 Farklı Yoğun Domain Paralel (Finans + IT + Ofis)
        (
            "SENARYO 4 (3 Yoğun Domain Paralel: Finans + IT + Ofis)",
            "Yemek kartı bakiyeme bak, yeni telefonum için MFA doğrulamamı sıfırla ve "
            "yarın 3. kattaki ofis için hot-desk masa ayırt.",
        ),
    ]

    for title, query in test_queries:
        print("=" * 85)
        print(f"{title}\nKullanıcı: {query}\n")
        response = await assistant.handle_message(query)
        print(f"\n[Asistan Final Yanıtı]:\n{response}\n")


if __name__ == "__main__":
    asyncio.run(main())
