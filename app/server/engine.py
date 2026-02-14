from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, List, Optional
from zoneinfo import ZoneInfo
from app.server.schema import ChatMessage, ToolCall, ToolDefinition, ThinkType
import os

from app.agent.graph import ReActAgentApp


@dataclass
class EngineChunk:
    """
    /api/chat のストリーミング 1 チャンク分に相当する出力。
    content/thinking/tool_calls を部分的に埋められるようにする。
    """

    content_delta: str = ""
    thinking_delta: str = ""
    tool_calls_delta: Optional[List[ToolCall]] = None


@dataclass
class EngineResult:
    content: str
    thinking: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None


class BaseChatEngine:
    async def chat_once(
        self,
        *,
        model: str,
        messages: List[ChatMessage],
        tools: Optional[List[ToolDefinition]],
        think: Optional[ThinkType],
    ) -> EngineResult:
        raise NotImplementedError

    async def chat_stream(
        self,
        *,
        model: str,
        messages: List[ChatMessage],
        tools: Optional[List[ToolDefinition]],
        think: Optional[ThinkType],
    ) -> AsyncIterator[EngineChunk]:
        raise NotImplementedError


class MockChatEngine(BaseChatEngine):
    async def chat_once(
        self,
        *,
        model: str,
        messages: List[ChatMessage],
        tools: Optional[List[ToolDefinition]],
        think: Optional[ThinkType],
    ) -> EngineResult:
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"), ""
        )
        thinking = None
        if think:
            thinking = "thinking... (mock)\n"

        # tools を受け取ったら、デモとして tool_calls を返すことも可能（ここでは返さない）
        content = f"[mock:{model}] {last_user}"
        return EngineResult(content=content, thinking=thinking)


TOKYO = ZoneInfo("Asia/Tokyo")


class ChatEngine(BaseChatEngine):
    def __init__(self):
        convo_dir = os.getenv("CONVO_DIR", "./data/conversations")
        chroma_dir = os.getenv("CHROMA_DIR", "./data/chroma")

        self.app = ReActAgentApp(convo_dir=convo_dir, chroma_dir=chroma_dir)
        self.conversation_id = "default"

    async def chat_once(
        self,
        *,
        model: str,
        messages: List[ChatMessage],
        tools: Optional[List[ToolDefinition]],
        think: Optional[ThinkType],
    ) -> EngineResult:
        user_input = next(
            (m.content for m in reversed(messages) if m.role == "user"), ""
        )
        thinking = None
        out = self.app.invoke(
            conversation_id=self.conversation_id, user_input=user_input
        )
        return EngineResult(content=out, thinking=thinking)

    async def chat_stream(
        self,
        *,
        model: str,
        messages: List[ChatMessage],
        tools: Optional[List[ToolDefinition]],
        think: Optional[ThinkType],
    ) -> AsyncIterator[EngineChunk]:
        pass


def build_engine() -> BaseChatEngine:
    # mock
    # return MockChatEngine()
    return ChatEngine()
