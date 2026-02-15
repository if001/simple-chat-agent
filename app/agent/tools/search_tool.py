from __future__ import annotations
import os

from typing import List, TypedDict, Annotated, Optional
from dotenv import load_dotenv
import re

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage

from firecrawl import Firecrawl
from firecrawl.client import Document

from app.agent.llm import LLMProt, get_result_text
from logging import getLogger

logger = getLogger(__name__)

load_dotenv()


class FirecrawlDoc(TypedDict):
    url: Optional[str]
    title: str
    content: str


def _sanitize_search(s: str) -> str:
    """
    Simple cleaning: remove newlines and excessive whitespace.
    """
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def make_search_tools(*, llm: LLMProt):
    api_key = os.getenv("FIRECRAWL_API", "")
    base_url = os.getenv("FIRECRAWL_BASE_URL", "")
    client = Firecrawl(api_key=api_key, api_url=base_url)
    max_results = 3

    @tool
    def prepare_search_query(
        raw_text: Annotated[str, "Raw user text describing what to search for."],
        recent_context: Annotated[str, "Recent conversation context (optional)"] = "",
    ) -> str:
        """
        Convert raw user text (and optional recent context) into a short, focused search query.
        you must user this before search_web.

        Use a model to:
        - distill the core search intent
        - remove filler, politeness, and verbose structures
        - output only the final query string (no explanation, no JSON)
        - keep the result concise (ideally <= 12–15 tokens worth)

        Example:
          raw_text: "Could you find the latest research about transformer scaling laws?"
          -> "transformer scaling laws latest research"

        If the model fails or returns empty, falls back to simple sanitization.
        """
        print("tool call prepare search query")
        raw_text_s = _sanitize_search(raw_text)
        ctx_s = _sanitize_search(recent_context)

        if not raw_text_s:
            return ""

        sys = SystemMessage(
            content=(
                "You are a short search query generator.\n"
                "Your job: turn the input into a concise search query \n"
                "- focus on keywords/entities\n"
                "- remove filler, politeness, and full sentences\n"
                "- output EXACTLY the query string (no explanation)\n"
                "- keep it short (<= ~12–15 tokens)\n"
            )
        )

        human = HumanMessage(
            content=(
                f"Recent context (may be empty): {ctx_s}\n"
                f"User intent: {raw_text_s}\n\n"
                "Generate a short search query."
            )
        )

        try:
            result = llm.small_llm().invoke([sys, human])
            out = get_result_text(result)
        except Exception:
            # Fallback to sanitized raw text
            out = raw_text_s

        out = _sanitize_search(out).strip('"').strip("'").strip()

        # If empty, fallback to sanitized raw
        if not out:
            out = raw_text_s

        # Further safety: trim too-long query
        if len(out) > 200:
            out = out[:200].rstrip()

        return out

    def _inner(query: str, limit: int = 3):
        search_response = client.search(
            query=query, limit=limit, location="ja", timeout=120
        )
        if search_response.web is None:
            return []
        docs: list[FirecrawlDoc] = []
        for v in search_response.web:
            if isinstance(v, Document):
                r = FirecrawlDoc(
                    title="",
                    url="",
                    content=v.markdown or "",
                )
                docs.append(r)
                continue
            url = v.url
            if url is None:
                continue

            # raw_content = v.description
            try:
                result = client.scrape(
                    url,
                    formats=["markdown"],
                    # location=Location(country="jp"),
                    only_main_content=True,
                    block_ads=True,
                )
            except Exception as e:
                print("batch_scrape:", e)
                continue

            doc = FirecrawlDoc(
                title=result.metadata.title or "",
                url=result.metadata.url or "",
                content=result.markdown or "",
            )
            docs.append(doc)
        return docs

    @tool
    def search_web(
        query: str, limit: int = 3, fetch_full_page: bool = True
    ) -> List[FirecrawlDoc]:
        """
        Perform a web search for the given query and return the search results text.

        - Input `query` should be concise and specific (must use prepare_search_query first).
        - This tool returns the combined search results in text form (or structured summary).
        - Use this tool when you need up-to-date external information.
        """
        print("call search tool")
        try:
            return _inner(query)
        except Exception as e:
            print(f"query: {query}")
            print(f"Error in firecrawl search: {str(e)}")
            print(f"Full error details: {type(e).__name__}")
            return []

    return [search_web, prepare_search_query]
