# deep_research_tools.py
from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.pregel.main import queue

from app.agent import llm
from app.agent.llm import LLMProt, get_result_text
from logging import getLogger

logger = getLogger(__name__)

# ==========
# Config (match worker)
# ==========
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
DR_DIR = Path(os.getenv("DEEP_RESEARCH_DIR", str(DATA_DIR / "deep_research")))
JOBS_JSONL = DR_DIR / "jobs.jsonl"
RESULTS_JSONL = DR_DIR / "results.jsonl"

CHROMA_DIR = os.getenv("CHROMA_DIR", str(DATA_DIR / "chroma"))
CHROMA_COLLECTION = os.getenv("DEEP_RESEARCH_CHROMA_COLLECTION", "deep_research_index")

DR_DIR.mkdir(parents=True, exist_ok=True)


def _append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _now() -> float:
    return time.time()


def _make_job_id() -> str:
    # dr_YYYYMMDD_HHMM_rand
    t = time.strftime("%Y%m%d_%H%M", time.localtime())
    r = uuid.uuid4().hex[:6]
    return f"dr_{t}_{r}"


def _sanitize(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _chroma_collection():
    client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(CHROMA_COLLECTION)


def make_deep_research_tools(*, llm: LLMProt):
    @tool
    def deep_research_start(
        topic: Annotated[str, "Deep research theme/topic to investigate."],
        title: Annotated[
            Optional[str], "Optional short title for indexing and display."
        ] = None,
        tags: Annotated[
            Optional[list[str]], "Optional tags for later retrieval."
        ] = None,
        timeout_sec: Annotated[
            int, "Timeout seconds for the worker to kill the job if it runs too long."
        ] = 1800,
    ) -> str:
        """
        Enqueue a deep research job for a separate worker process.

        Use when:
        - deep_research_list_ready returned no usable READY results, AND
        - the user request benefits from deep/broad research that may take time.

        Output (JSON only):
          { "job_id": "...", "status": "QUEUED", "title": "...", "topic": "...", "out_dir": "..." }
        """
        logger.info("call deep_research_start")
        t = _sanitize(topic)
        if not t:
            return json.dumps({"error": "topic is empty"}, ensure_ascii=False)

        job_id = _make_job_id()
        out_dir = str((DR_DIR / job_id).resolve())

        rec = {
            "job_id": job_id,
            "title": _sanitize(title) if title else t[:80],
            "topic": t,
            "tags": tags or [],
            "status": "QUEUED",
            "created_at": _now(),
            "updated_at": _now(),
            "timeout_sec": int(timeout_sec),
            "out_dir": out_dir,
            "artifact_paths": [],
            "summary": None,
            "error": None,
        }
        _append_jsonl(JOBS_JSONL, rec)

        return json.dumps(
            {
                "job_id": job_id,
                "status": "QUEUED",
                "title": rec["title"],
                "topic": t,
                "out_dir": out_dir,
            },
            ensure_ascii=False,
        )

    @tool
    def deep_research_list_ready(
        query: Annotated[
            Optional[str], "Optional query to search READY deep research results."
        ] = None,
        k: Annotated[int, "Number of results to return."] = 10,
        tags: Annotated[Optional[list[str]], "Optional tags to filter results."] = None,
    ) -> str:
        """
        List candidate READY deep research results for answering the user's question.

        Use this tool after `prepare_deep_research_query`.
        - If `query` is provided: semantic search in Chroma over (title + summary).
        - If `query` is omitted: return latest READY results.

        Output (JSON array only). Each item MUST include:
          {
            "result_id": "...",
            "title": "...",
            "summary": "...",
            "completed_at": <epoch seconds>,
            "tags": [...],
            "score": <optional numeric>
          }

        Next step:
        - If the list is non-empty, pick the best `result_id` and call `deep_research_get_result`.
        - If empty, consider starting a new job with `deep_research_start`.
        """
        logger.info("call deep_research_list_ready")
        k = max(1, min(int(k), 50))
        tags = tags or []

        # 1) Query given -> Chroma semantic search
        if query and query.strip():
            q = _sanitize(query)
            col = _chroma_collection()
            vec = llm.embedding().embed_query(q)
            res = col.query(
                query_embeddings=[vec],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )

            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]

            out = []
            for meta, dist in zip(metas, dists):
                if not meta:
                    continue
                if meta.get("status") != "READY":
                    continue
                if tags:
                    mtags = meta.get("tags") or []
                    if type(mtags) is list[str]:
                        # tags は “全包含” ではなく “どれか一致” にしておく（使いやすい）
                        if not any(t in mtags for t in tags):
                            continue

                out.append(
                    {
                        "result_id": meta.get("id")
                        or meta.get("result_id")
                        or meta.get("job_id"),
                        "title": meta.get("title"),
                        "summary": meta.get("summary"),
                        "completed_at": meta.get("completed_at"),
                        "tags": meta.get("tags") or [],
                        "score": float(dist),
                    }
                )
            return json.dumps(out, ensure_ascii=False)

        # 2) No query -> results.jsonl latest READY
        recs = _load_jsonl(RESULTS_JSONL)
        ready = [r for r in recs if r.get("status") == "READY"]
        ready.sort(key=lambda x: float(x.get("completed_at", 0.0)), reverse=True)

        out = []
        for r in ready:
            if tags:
                rt = r.get("tags") or []
                if not any(t in rt for t in tags):
                    continue
            out.append(
                {
                    "result_id": r.get("result_id"),
                    "title": r.get("title"),
                    "summary": r.get("summary"),
                    "completed_at": r.get("completed_at"),
                    "tags": r.get("tags") or [],
                }
            )
            if len(out) >= k:
                break

        return json.dumps(out, ensure_ascii=False)

    @tool
    def deep_research_get_result(
        result_id: Annotated[str, "Result id (e.g., drres_xxx) to retrieve."],
        format: Annotated[str, "summary|snippet|full (default: summary)"] = "summary",
        max_chars: Annotated[int, "Max characters for snippet/full content."] = 4000,
    ) -> str:
        """
        Get the content of a specific READY deep research result by `result_id`.

        Use this tool after selecting a candidate from `deep_research_list_ready`.

        Args:
        - result_id: id returned by deep_research_list_ready (e.g., "drres_...")
        - format:
            - "summary": return stored summary (content may be empty)
            - "snippet": return first part of report.md up to max_chars
            - "full": return report.md up to max_chars
        - max_chars: clip length for snippet/full

        Output (JSON only):
          {
            "result_id": "...",
            "title": "...",
            "summary": "...",
            "content": "...",
            "artifact_paths": [...],
            "completed_at": <epoch seconds>,
            "tags": [...]
          }
        """
        logger.info("call deep_research_get_result")
        rid = _sanitize(result_id)
        fmt = (format or "summary").strip().lower()
        max_chars = max(500, min(int(max_chars), 50000))

        # results.jsonl を引いて artifact を探す
        recs = _load_jsonl(RESULTS_JSONL)
        rec = next((r for r in reversed(recs) if r.get("result_id") == rid), None)
        if not rec:
            return json.dumps(
                {"error": f"result_id not found: {rid}"}, ensure_ascii=False
            )

        out = {
            "result_id": rid,
            "title": rec.get("title"),
            "summary": rec.get("summary"),
            "artifact_paths": rec.get("artifact_paths") or [],
            "completed_at": rec.get("completed_at"),
            "tags": rec.get("tags") or [],
        }

        if fmt in ("snippet", "full"):
            paths = rec.get("artifact_paths") or []
            report_path = None
            for p in paths:
                if str(p).endswith("report.md"):
                    report_path = p
                    break
            if report_path and Path(report_path).exists():
                md = Path(report_path).read_text(encoding="utf-8", errors="ignore")
                out["content"] = md[:max_chars]
            else:
                out["content"] = ""
        return json.dumps(out, ensure_ascii=False)

    ## 一旦queryは使わない
    @tool
    def prepare_deep_research_query(
        raw_text: Annotated[str, "Raw user request/question."],
        recent_context: Annotated[
            str, "Recent conversation context (optional, short)."
        ] = "",
    ) -> str:
        """
        Prepare search parameters to find existing READY deep research results.

        This tool does NOT retrieve any result content and does NOT return a result_id.
        After calling this tool, call `deep_research_list_ready(query, tags, k)`.

        Output (JSON only):
          {
            "query": "short keyword query for semantic search",
            "tags": ["0-5 broad tags"],
            "suggested_title": "short title for starting a new job if needed"
          }

        Rules:
        - query: short keywords/entities, not a long sentence.
        - tags: a few broad categories (e.g., "langchain", "agents").
        - suggested_title: <= 60 chars.
        - Return ONLY valid JSON. No extra text.
        """
        logger.info("call deep_research_query")
        raw = _sanitize(raw_text)
        ctx = _sanitize(recent_context)

        if not raw:
            return json.dumps(
                {"query": "", "tags": [], "suggested_title": ""}, ensure_ascii=False
            )

        sys = SystemMessage(
            content=(
                "You are a query builder for retrieving deep research results.\n"
                "Return ONLY valid JSON with keys: query, tags, suggested_title.\n"
                "Rules:\n"
                "- query: short keywords/entities, no long sentences.\n"
                "- tags: 0-5 broad tags.\n"
                "- suggested_title: <= 60 chars.\n"
                "- No explanations, no markdown.\n"
            )
        )
        human = HumanMessage(
            content=f"RECENT_CONTEXT: {ctx}\nRAW_TEXT: {raw}\n\nReturn JSON."
        )

        try:
            result = llm.small_llm().invoke([sys, human])
            out = get_result_text(result)
            out = out.strip()
            obj = json.loads(out)
            # normalize
            q = _sanitize(str(obj.get("query", "")))
            tags = obj.get("tags") or []
            if not isinstance(tags, list):
                tags = []
            tags = [str(t).strip() for t in tags if str(t).strip()][:5]
            title = _sanitize(str(obj.get("suggested_title", "")))[:60]
            return json.dumps(
                {"query": q, "tags": tags, "suggested_title": title}, ensure_ascii=False
            )
        except Exception:
            # fallback
            return json.dumps(
                {"query": raw[:160], "tags": [], "suggested_title": raw[:60]},
                ensure_ascii=False,
            )

    ## queryは使わない
    return [
        deep_research_start,
        deep_research_list_ready,
        deep_research_get_result,
    ]


def main():
    from dotenv import load_dotenv
    from app.agent.llm import LLMClient

    load_dotenv()
    llmClient = LLMClient()
    [start, get_list, get_result] = make_deep_research_tools(llm=llmClient)
    # result = start.invoke(
    #     {
    #         "topic": "2026のミステリー小説",
    #         "title": "2026のミステリー小説",
    #     }
    # )

    # result = get_list.invoke({"queue": "ミステリー", "k": 1})
    # print(result)
    result = get_result.invoke(
        {"result_id": "drres_dr_20260215_1502_746999", "format": "full"}
    )
    print(result)


if __name__ == "__main__":
    # main()
    pass
