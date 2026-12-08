import asyncio
import logging
import os
import sys

from assistant import AssistantOrchestrator

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(message)s",
    stream=sys.stdout,
)


async def console_approval(tool_name: str, tool_args: dict) -> bool:
    """Yazma işlemlerinden önce konsoldan onay ister (ONAY_SOR=1 ile açılır)."""
    answer = await asyncio.to_thread(
        input, f"\n[ONAY] {tool_name}({tool_args}) çalıştırılsın mı? [e/H]: "
    )
    return answer.strip().lower() in {"e", "evet", "y", "yes"}


async def main():
    approval = console_approval if os.getenv("ONAY_SOR") == "1" else None
    assistant = AssistantOrchestrator(approval_callback=approval)

    test_queries = [
        # 1. Paralel (İK: 22 tool içinden 1 | Mail: 20 tool içinden 1)
        (
            "SENARYO 1 (Paralel: İK + Mail Ajanı)",
            "Bu ayki maaş bilgilerimi getir ve Muhammed DURMAZ'a günaydın maili at.",
        ),
        # 2. Ajan içi şartlı + paralel (İK -> Mail OOO + Ofis Otopark)
        (
            "SENARYO 2 (Ajan İçi Şartlı + Paralel: İK + Mail OOO + Ofis)",
            "Kalan izin günümü kontrol et, yeterliyse 2026-12-21 ile 2026-12-24 arası yıllık izin gir; "
            "aynı tarihler için mailime ofis dışı otomatik yanıt kur ve 34 XYZ 123 plakam için yarın otopark yeri ayırt.",
        ),
        # 3. Ajanlar arası veri aktarımı (Dalga 1: İK -> Dalga 2: Mail)
        (
            "SENARYO 3 (Çapraz Bağımlı: İK -> Mail Ajanı)",
            "Bu ayki maaş bilgimi getir ve net tutarını muhasebe@sirket.com adresine "
            "'Aralık Bordro Teyidi' başlığıyla mail at.",
        ),
        # 4. 3 farklı domain paralel (Finans + IT + Ofis)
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
