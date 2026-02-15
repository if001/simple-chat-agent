from __future__ import annotations
import os
import json
from typing import Any, Dict, List
from logging import getLogger, INFO, DEBUG

from langchain_core.tools import tool

from app.agent.tools.deep_research_tools import make_deep_research_tools

logger = getLogger(__name__)

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain.agents import create_agent
from app.agent.llm import LLMClient, build_tool_history_summary, get_result_text
from app.agent.memory_json import JsonConversationStore, format_recent_json
from app.agent.memory_chroma import ChromaMemory
from app.agent.tools.memory_tool import make_memory_tools
from app.agent.prompt import build_system_prompt, build_user_prompt
from app.agent.tools.plan_tools import make_plan_tool
from app.agent.tools.search_tool import make_search_tools
from app.agent.tools.simple import (
    calc_add,
    calc_division,
    calc_multiplication,
    get_current_time,
)


class ReActAgentApp:
    def __init__(self):
        convo_dir = os.getenv("CONVO_DIR", "./data/conversations")
        chroma_dir = os.getenv("CHROMA_DIR", "./data/chroma")

        self.convo = JsonConversationStore(convo_dir)
        self.llmClient = LLMClient()

        emb = self.llmClient.embedding()
        self.memory = ChromaMemory(chroma_dir, emb)

        memory_tools = make_memory_tools(self.memory, llm=self.llmClient)
        search_tools = make_search_tools(llm=self.llmClient)
        plan_tools = make_plan_tool(llm=self.llmClient)
        deep_research_tools = make_deep_research_tools(llm=self.llmClient)

        self.tools = (
            [get_current_time]
            + memory_tools
            + search_tools
            + plan_tools
            + deep_research_tools
        )
        # self.tools = [calc_add, calc_multiplication, calc_division]
        logger.info("use tools: %s", ",".join([v.get_name() for v in self.tools]))

        system_prompt = build_system_prompt()
        self.agent = create_agent(
            model=self.llmClient.llm(), tools=self.tools, system_prompt=system_prompt
        )

    def invoke(
        self, conversation_id: str, user_input: str, recent_turns: int = 10
    ) -> str:
        recent = self.convo.load_recent(conversation_id, max_turns=recent_turns)
        recent_text = format_recent_json(recent)
        user_prompt = build_user_prompt(user_input, recent_text)
        try:
            result = self.agent.invoke(
                {
                    "messages": [
                        HumanMessage(content=user_prompt),
                    ]
                }
            )
        except Exception as e:
            logger.error("invoke error", e)
            return "error "
        messages: List[AIMessage] = result.get("messages", [])

        tool_history = build_tool_history_summary(messages, llm=self.llmClient)

        final_text = ""
        if messages:
            final_text = get_result_text(messages[-1])

        save_assistant_text = final_text
        if tool_history:
            save_assistant_text = final_text + "\ntool_history\n" + tool_history

        # 直近会話は常にJSON保存
        self.convo.append(conversation_id, "user", user_input)
        self.convo.append(conversation_id, "assistant", save_assistant_text)

        # 長期記憶の保存は LLM が memory_store tool を呼んだ時だけ行われる
        return final_text
