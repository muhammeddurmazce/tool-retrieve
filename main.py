"""Konsol sohbeti:  python main.py   (LOG_LEVEL=INFO ajana verilen işleri, aramayı ve araç çağrılarını da gösterir)"""
import asyncio
import logging
import os

from agent import Conversation
from team import TeamAssistant


async def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "WARNING"), format="%(message)s")
    assistant, conversation = TeamAssistant(), Conversation()
    print("Çıkmak için boş satır gönder.")
    while message := (await asyncio.to_thread(input, "\nSen: ")).strip():
        print("\nAsistan:", (await assistant.handle(message, conversation)).text)


if __name__ == "__main__":
    asyncio.run(main())
