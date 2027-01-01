"""
config.py örneği. Kopyalayıp kendi değerlerinizle doldurun:

    cp config.example.py config.py

config.py .gitignore'dadır; sunucu adresi ve anahtar repoya girmez.
Değerler ortam değişkenlerinden okunur. Aşağıdaki kurulum OpenAI uyumlu bir
sunucu (ör. vLLM) içindir; farklı bir sağlayıcı kullanıyorsanız üç fonksiyonun
dönüş değerini değiştirmeniz yeterli.

Kod yalnızca şu üç fonksiyonu kullanır:
    get_router_llm()  -> tek döngünün arama ifadeleri; eski/ içinde planlayıcı ve sentez
    get_main_llm()    -> asistan ve alan ajanları (bind_tools desteklemeli)
    get_embeddings()  -> araç araması için embedding modeli
"""

import os

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "EMPTY")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen3.5-397B-A17B-FP8")

EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", LLM_BASE_URL)
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", LLM_API_KEY)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-4B")


def _chat(temperature: float) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        model=LLM_MODEL,
        temperature=temperature,
        timeout=120,
    )


def get_router_llm() -> ChatOpenAI:
    return _chat(temperature=0.0)


def get_main_llm() -> ChatOpenAI:
    return _chat(temperature=0.0)


def get_embeddings() -> OpenAIEmbeddings:
    # Embedding önbelleği model adına göre ayrılır (retriever.py, .tool_index_cache).
    return OpenAIEmbeddings(
        base_url=EMBEDDING_BASE_URL,
        api_key=EMBEDDING_API_KEY,
        model=EMBEDDING_MODEL,
        check_embedding_ctx_length=False,  # OpenAI dışı sunucularda tokenizer kontrolünü kapatır
    )
