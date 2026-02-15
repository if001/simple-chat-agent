from __future__ import annotations
import os
import json
from typing import Protocol
from dotenv import load_dotenv

from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, ToolMessage, SystemMessage, HumanMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from logging import getLogger, DEBUG as DEBUG

logger = getLogger(__name__)
logger.setLevel(DEBUG)


class LLMProt(Protocol):
    def llm(self) -> BaseChatModel:
        raise NotImplementedError()

    def small_llm(self) -> BaseChatModel:
        raise NotImplementedError()

    def embedding(self) -> Embeddings:
        raise NotImplementedError()


class LLMClient(LLMProt):
    def __init__(self):
        self._build()

    def _build(self):
        ollama_base_url = os.getenv("OLLAMA_BASE_URL")
        ollama_model_name = os.getenv("OLLAMA_MODEL")
        gemini_model_name = os.getenv("GEMINI_MODEL")

        if ollama_model_name is not None and ollama_base_url is not None:
            logger.info("use ollama model: %s", ollama_model_name)
            self._model = ChatOllama(
                base_url=ollama_base_url, model=ollama_model_name, temperature=0
            )
        elif gemini_model_name is not None:
            logger.info("use gemini model: %s", gemini_model_name)
            self._model = ChatGoogleGenerativeAI(
                model=gemini_model_name,
                temperature=1.0,
                max_tokens=None,
                timeout=None,
                max_retries=2,
            )
        else:
            raise ValueError(
                "base_model not set. ollama_model or gemini_model required"
            )

        ollama_small_model_name = os.getenv("OLLAMA_SMALL_MODEL")
        gemini_small_model_name = os.getenv("GEMINI_SMALL_MODEL")
        if ollama_small_model_name:
            logger.info("use small ollama model: %s", ollama_small_model_name)
            self._small_model = ChatOllama(
                base_url=ollama_base_url,
                model=ollama_small_model_name,
                temperature=0,
                reasoning=True,
            )
        elif gemini_small_model_name:
            logger.info("use small gemini model: %s", gemini_small_model_name)
            self._small_model = ChatGoogleGenerativeAI(
                model=gemini_small_model_name,
                temperature=1.0,
                max_tokens=None,
                timeout=None,
                max_retries=2,
            )
        else:
            raise ValueError(
                "small model not set. ollama_model or gemini_model required"
            )

        ollama_embd_model_name = os.getenv("OLLAMA_EMBED_MODEL")
        gemini_embd_model_name = os.getenv("GEMINI_EMBED_MODEL")
        if ollama_embd_model_name and ollama_base_url:
            logger.info("use ollama embedding model: %s", ollama_embd_model_name)
            self._embed_model = OllamaEmbeddings(
                base_url=ollama_base_url, model=ollama_embd_model_name
            )
        elif gemini_embd_model_name:
            logger.info("use gemini embedding model: %s", gemini_embd_model_name)
            self._embed_model = GoogleGenerativeAIEmbeddings(
                model=gemini_embd_model_name
            )
        else:
            raise ValueError(
                "embedding model not set. ollama_model or gemini_model required"
            )

    def llm(self):
        return self._model

    def small_llm(self):
        return self._small_model

    def embedding(self):
        return self._embed_model


class OllamaAdapter(LLMProt):
    def __init__(self):
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model_name = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        self.small_model_name = os.getenv("OLLAMA_SMALL_MODEL", "qwen2.5:7b")
        self.embd_model_name = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

    def _build(self):
        self._model = ChatOllama(
            base_url=self.base_url, model=self.model_name, temperature=0
        )
        self._small_model = ChatOllama(
            base_url=self.base_url,
            model=self.small_model_name,
            temperature=0,
            reasoning=True,
        )
        self._embd = OllamaEmbeddings(
            base_url=self.base_url, model=self.embd_model_name
        )

    def llm(self):
        return self._model

    def small_llm(self):
        return self._small_model

    def embedding(self):
        return self._embd


class GeminiAdapter(LLMProt):
    def __init__(self):
        if os.getenv("GEMINI_API_KEY") is None:
            raise ValueError("gemini_api_key must be set")

        self.model_name = os.getenv("GEMINI_MODEL", "gemini-3-pro-preview")
        self.small_model_name = os.getenv("GEMINI_SMALL_MODEL", "gemini-3-pro-preview")
        self.embd_model_name = os.getenv(
            "GEMINI_EMBED_MODEL", "models/gemini-embedding-001"
        )

    def _build(self):
        self._model = ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=1.0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
        )
        self._small_model = ChatGoogleGenerativeAI(
            model=self.small_model_name,
            temperature=1.0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
        )
        self._embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001", task_type="RETRIEVAL_DOCUMENT"
        )

    def llm(self):
        return self._model

    def small_llm(self):
        return self._small_model

    def embedding(self) -> Embeddings:
        return self._embeddings


def get_result_text(message: AIMessage) -> str:
    _out = message.content
    if type(_out) is str:
        return _out
    elif type(_out) is list:
        last = _out[-1]
        if type(last) is str:
            return last
        elif type(last) is dict:
            return last["text"]
        else:
            logger.error("response is unexpected type", last)
            return ""
    else:
        logger.error("response is unexpected type", _out)
        return ""


def build_tool_history_summary(messages: list, *, llm: LLMProt) -> str:
    """
    Extract tool usage history from LangChain messages and
    return a concise summary string.
    """

    tool_calls = []
    current_call = None

    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                current_call = {
                    "tool": tc["name"],
                    "args": tc.get("args", {}),
                    "result": None,
                }
                tool_calls.append(current_call)

        # ToolMessage: 直前の tool の結果
        elif isinstance(msg, ToolMessage):
            if tool_calls:
                tool_calls[-1]["result"] = msg.content

    if not tool_calls:
        return ""

    sys = SystemMessage(
        content=(
            "You are a tool usage summarizer.\n"
            "Create a concise list of tool usage in order.\n"
            "Format:\n"
            "1. tool_name → short_result_summary\n"
            "Do not include explanations.\n"
            "Be concise."
        )
    )

    human = HumanMessage(content=json.dumps(tool_calls, ensure_ascii=False, indent=2))

    try:
        result = llm.small_llm().invoke([sys, human])
        out = get_result_text(result)
        summary = out.strip()
    except Exception:
        # fallback: 単純整形
        lines = []
        for i, tc in enumerate(tool_calls, 1):
            result_preview = str(tc["result"])[:80] if tc["result"] else ""
            lines.append(f"{i}. {tc['tool']} → {result_preview}")
        summary = "\n".join(lines)

    return summary
