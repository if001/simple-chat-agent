from __future__ import annotations
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()


def get_llm():
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    return ChatOllama(base_url=base_url, model=model, temperature=0)


def get_small_llm():
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_SMALL_MODEL", "qwen2.5:7b")
    return ChatOllama(base_url=base_url, model=model, temperature=0, reasoning=True)


def get_embedding():
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    emb_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    return OllamaEmbeddings(base_url=base_url, model=emb_model)
