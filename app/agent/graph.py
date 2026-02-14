from __future__ import annotations
import os
import json
from typing import Any, Dict, List

from langchain_core.messages import SystemMessage, HumanMessage
from langchain.agents import create_agent
from app.agent.llm import get_llm, get_small_llm, get_embedding
from app.agent.memory_json import JsonConversationStore
from app.agent.memory_chroma import ChromaMemory
from app.agent.tools.memory_tool import make_memory_tools
from app.agent.prompt import build_system_prompt, build_user_prompt
from app.agent.tools.plan_tools import make_plan_tool
from app.agent.tools.search_tool import make_search_tools
from app.agent.tools.simple import get_current_time, simple_calc


def _format_recent_json(turns: List[Dict[str, Any]]) -> str:
    texts = []
    for v in turns:
        texts.append(v["role"] + ": " + v["content"])
    return "\n".join(texts)


class ReActAgentApp:
    def __init__(self, convo_dir: str, chroma_dir: str):
        self.convo = JsonConversationStore(convo_dir)

        emb = get_embedding()
        self.memory = ChromaMemory(chroma_dir, emb)

        self.llm = get_llm()
        self.small_llm = get_small_llm()

        # self.store_level = int(os.getenv("MEMORY_STORE_LEVEL", "2"))
        # self.recall_level = int(os.getenv("MEMORY_RECALL_LEVEL", "2"))

        memory_tools = make_memory_tools(self.memory, llm=self.small_llm)
        search_tools = make_search_tools(llm=self.small_llm)
        plan_tools = make_plan_tool(llm=self.small_llm)

        self.tools = (
            [get_current_time, simple_calc] + memory_tools + search_tools + plan_tools
        )
        system_prompt = build_system_prompt()
        self.agent = create_agent(
            model=self.llm, tools=self.tools, system_prompt=system_prompt
        )

    def invoke(
        self, conversation_id: str, user_input: str, recent_turns: int = 10
    ) -> str:
        recent = self.convo.load_recent(conversation_id, max_turns=recent_turns)
        recent_text = _format_recent_json(recent)
        user_prompt = build_user_prompt(user_input, recent_text)

        result = self.agent.invoke(
            {
                "messages": [
                    HumanMessage(content=user_prompt),
                ]
            }
        )

        messages = result.get("messages", [])
        final_text = messages[-1].content if messages else ""

        # 直近会話は常にJSON保存
        self.convo.append(conversation_id, "user", user_input)
        self.convo.append(conversation_id, "assistant", final_text)

        # 長期記憶の保存は LLM が memory_store tool を呼んだ時だけ行われる
        return final_text
