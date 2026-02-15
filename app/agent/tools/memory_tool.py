from __future__ import annotations
from typing import Any, Dict, List, Optional, Annotated
import re
import time
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo

from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage

from app.agent.llm import LLMProt, get_result_text
from app.agent.memory_chroma import ChromaMemory
from logging import getLogger

logger = getLogger(__name__)


def _format_docs(docs: List[Document]) -> str:
    if not docs:
        return "(no relevant memories)"
    lines = []
    for i, d in enumerate(docs, 1):
        meta = d.metadata or {}
        lines.append(f"- #{i}: {d.page_content}\n  meta={meta}")
    return "\n".join(lines)


MAX_K = 5
JST = ZoneInfo("Asia/Tokyo")


def build_time_where(
    time_query: Optional[Dict[str, str]],
) -> Optional[dict[str, Any]]:
    if not time_query:
        return None

    where_clauses: list[dict[str, Any]] = []
    ts_filter = {}

    def parse_date(s: str):
        dt = datetime.fromisoformat(s).replace(tzinfo=JST)
        return dt.timestamp()

    # --- time filter ---
    if time_query:
        ts_filter = {}
        if "after" in time_query:
            ts_filter["$gte"] = parse_date(time_query["after"])
        if "before" in time_query:
            ts_filter["$lte"] = parse_date(time_query["before"])
        if ts_filter:
            where_clauses.append({"ts": ts_filter})

    # combine
    where = None
    if where_clauses:
        if len(where_clauses) == 1:
            where = where_clauses[0]
        else:
            where = {"$and": where_clauses}

    return where


def make_memory_tools(memory: ChromaMemory, *, llm: LLMProt):
    @tool
    def memory_store(
        text: str,
        source: str,
    ) -> str:
        """
        Save one pre-processed shared-memory item into long-term storage.
        Yout must use prepare_memory.

        This memory is for information shared across user↔assistant interactions, such as:
        - user preferences / stable facts / recurring constraints
        - how the user wants to be addressed (name/nickname), communication style preferences
        - important ongoing projects or agreements between user and assistant
        - summaries of key decisions or recurring workflows

        When to use:
        - The user explicitly asks to remember ("覚えて", "記憶して", "次からこれで") OR
        - You judge it will be useful in future turns to keep consistency or reduce repeated questions
          (e.g., stable preferences, long-lived plans, definitions agreed upon)

        When NOT to use:
        - One-off or transient details that won't matter soon
        - Sensitive personal data, secrets, credentials, tokens, passwords
        - Private identifiers unnecessarily (store minimal, purpose-driven info)

        Input rule:
        - `text` MUST be already prepared/cleaned (use `prepare_memory` if needed).
        - Store ONE atomic, reusable item.
        - `source` must be either "user" or "assistant".

        """
        print("tool call memory store")
        memory.add_text(
            text=text, metadata={"source": source, "ts": float(time.time())}
        )
        return "(stored)"

    def _sanitize_text(s: str) -> str:
        s = s.strip()
        s = re.sub(r"\s+", " ", s)
        return s

    @tool
    def prepare_memory(
        raw_text: Annotated[str, "Raw user/assistant text to consider for memory."],
        recent_context: Annotated[
            str, "Recent conversation context (optional, short)."
        ] = "",
    ) -> str:
        """
        Convert raw conversation text into ONE atomic, reusable memory text for long-term storage.
        You must use this tool before memory_store.

        Use a model to:
        - extract a single stable fact/preference/constraint that will remain useful later
        - remove greetings, filler, and transient details
        - avoid secrets/credentials/sensitive personal data
        - return "" (empty) if nothing should be stored

        Output format:
        - Return ONLY the final memory text (no JSON, no explanation).
        - Keep it short (ideally <= 200 chars).
        """
        print("tool call prepare memory")
        raw_text_s = _sanitize_text(raw_text)
        ctx_s = _sanitize_text(recent_context)

        if not raw_text_s:
            return ""

        sys = SystemMessage(
            content=(
                "You are a memory extraction function.\n"
                "Your job: produce ONE short memory suitable for long-term storage.\n"
                "Rules:\n"
                "- Output ONLY the memory text, nothing else.\n"
                "- If there is nothing worth storing, output an empty string.\n"
                "- Store stable preferences, long-term plans, constraints, definitions.\n"
                "- Do NOT store secrets, passwords, tokens, API keys, credentials.\n"
                "- Do NOT store overly sensitive personal data.\n"
                "- Keep it concise (<= 200 characters).\n"
            )
        )

        human = HumanMessage(
            content=(
                f"Recent context (may be empty): {ctx_s}\n"
                f"Raw text: {raw_text_s}\n\n"
                "Extract ONE memory to store."
            )
        )

        try:
            result = llm.small_llm().invoke([sys, human])
            out = get_result_text(result)
        except Exception:
            # Fallback: heuristic — if it's short and looks like a stable statement, keep it
            out = raw_text_s

        out = _sanitize_text(out)

        # If model returns quotes or "''" style
        out = out.strip('"').strip("'").strip()

        # If model produces something like "（空）" etc.
        if out in {"", "なし", "無し", "N/A", "null", "None"}:
            return ""

        # Lightweight safety net: block obvious secrets-like patterns
        if re.search(r"(api[_-]?key|token|password|passwd|secret)", out, re.IGNORECASE):
            return ""

        # Keep it short-ish
        if len(out) > 300:
            out = out[:300].rstrip()

        return out

    @tool
    def prepare_recall_query(
        raw_text: Annotated[str, "Raw user text describing what to retrieve."],
        recent_context: Annotated[
            str, "Recent conversation context (optional, short)."
        ] = "",
    ) -> str:
        """
        Convert raw user text into a short search query for long-term memory retrieval.
        You must use this tool before memory_recall.

        Use a model to:
        - rewrite into keywords/entities/intent (short)
        - remove filler words and politeness
        - keep it specific enough for vector search
        - return ONLY the query string (no JSON, no explanation)

        Heuristic preference:
        - nouns / entities / topics
        - <= 12 tokens (roughly)
        """
        print("tool call prepare recall query")
        raw_text_s = _sanitize_text(raw_text)
        ctx_s = _sanitize_text(recent_context)

        if not raw_text_s:
            return ""

        sys = SystemMessage(
            content=(
                "You are a query generator for memory retrieval.\n"
                "Rules:\n"
                "- Output ONLY a short keyword query (no explanation).\n"
                "- Prefer nouns/entities/topics.\n"
                "- Remove greetings and filler.\n"
                "- Keep it short (<= 12 tokens roughly).\n"
            )
        )

        human = HumanMessage(
            content=(
                f"Recent context (may be empty): {ctx_s}\n"
                f"Raw request: {raw_text_s}\n\n"
                "Generate a short search query."
            )
        )

        try:
            result = llm.small_llm().invoke([sys, human])
            out = get_result_text(result)

        except Exception:
            # Fallback: just sanitize the raw text
            out = raw_text_s

        out = _sanitize_text(out).strip('"').strip("'").strip()

        # If model returns empty, fallback to raw
        if not out:
            out = raw_text_s

        # Keep it short
        if len(out) > 200:
            out = out[:200].rstrip()

        return out

    @tool
    def memory_recall(
        query: str,
        k: int = 5,
        time_query: dict | None = None,
    ) -> str:
        """
        Retrieve relevant shared long-term memories using a pre-processed query.
        Yout must use prepare_recall_query first.
        When to use:
        - The user references past context: "前に言った…", "以前の好み", "前回の方針"
        - You need consistency with previously shared info (name/calling, preferences, constraints)
        - You are about to make a decision or answer that depends on past agreements/facts
        - The user asks to resume an ongoing project/workflow

        When NOT to use:
        - The answer is simple and does not depend on past shared information
        - The needed info is already present in the recent conversation window

        Input rule:
        - `query` MUST be already prepared/cleaned (use `prepare_recall_query` if needed).
        - Prefer short keywords/entities rather than a long question.
        - `k` controls the number of results to return.
         - time_query: optional structured time filter:
        {
          "after": "YYYY-MM-DD",
          "before": "YYYY-MM-DD"
        }
        Either or both may be provided.
        Notes:
        - Use prepare_recall_query for query.
        - If time constraints exist, use structured time_query rather than embedding them in query.
        """
        print("tool call memory recall")
        if k > MAX_K:
            k = MAX_K
        where = None
        if time_query:
            where = build_time_where(time_query)
        docs = memory.search(query, k=k, where=where)
        return _format_docs(docs)

    return [memory_recall, memory_store, prepare_memory, prepare_recall_query]
