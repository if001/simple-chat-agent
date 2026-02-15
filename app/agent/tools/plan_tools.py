from __future__ import annotations

import json
import os
import re
from typing import Annotated

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage

from app.agent.llm import LLMProt, get_result_text
from logging import getLogger

logger = getLogger(__name__)


def _sanitize(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def make_plan_tool(*, llm: LLMProt):
    @tool
    def prepare_plan_request(
        raw_task: Annotated[
            str, "Raw user request that may be long or underspecified."
        ],
        recent_context: Annotated[
            str, "Recent conversation context (optional, short)."
        ] = "",
        tools: Annotated[
            str, "Available tools hint, e.g. 'remember, recall, web_search' (optional)."
        ] = "",
    ) -> str:
        """
        Prepare a planning request by extracting a crisp goal and minimal context.
        You must use this tool before plan_tool.

        Use a model to:
        - convert raw task into a short, unambiguous goal
        - extract only the necessary context / constraints from the input
        - avoid verbose wording; remove filler/politeness
        - output ONLY a JSON string with fields:
            {"goal": "...", "context": "...", "tools": "...", "max_steps_suggestion": N}

        Notes:
        - Do NOT include any explanations outside JSON.
        - If raw_task is already clear and short, keep goal close to it.
        """
        logger.info("call prepare_plan_request")
        raw = _sanitize(raw_task)
        ctx = _sanitize(recent_context)
        tools_s = _sanitize(tools)

        if not raw:
            return json.dumps(
                {
                    "goal": "",
                    "context": ctx,
                    "tools": tools_s,
                    "max_steps_suggestion": 4,
                },
                ensure_ascii=False,
            )

        sys = SystemMessage(
            content=(
                "You are a planning request normalizer.\n"
                "Output ONLY valid JSON with keys: goal, context, tools, max_steps_suggestion.\n"
                "Rules:\n"
                "- goal: short, imperative, specific.\n"
                "- context: only what is needed to plan tool usage.\n"
                "- tools: pass through tools hint.\n"
                "- max_steps_suggestion: 4-10 depending on complexity.\n"
                "- No extra keys. No commentary. No markdown.\n"
            )
        )
        human = HumanMessage(
            content=(
                f"TOOLS_HINT: {tools_s}\n"
                f"RECENT_CONTEXT: {ctx}\n"
                f"RAW_TASK: {raw}\n\n"
                "Return JSON."
            )
        )

        try:
            result = llm.small_llm().invoke([sys, human])
            out = get_result_text(result)
            out = out.strip()
            # Ensure it's JSON; fallback if not parseable
            obj = json.loads(out)
            # minimal validation
            for k in ("goal", "context", "tools", "max_steps_suggestion"):
                obj.setdefault(k, "" if k != "max_steps_suggestion" else 6)
            return json.dumps(obj, ensure_ascii=False)
        except Exception:
            # fallback: simple heuristic
            obj = {
                "goal": raw[:200],
                "context": ctx,
                "tools": tools_s,
                "max_steps_suggestion": 6,
            }
            return json.dumps(obj, ensure_ascii=False)

    @tool
    def plan_tool(
        goal: Annotated[str, "Goal to achieve. Keep it specific."],
        context: Annotated[
            str, "Optional background, constraints, or current state."
        ] = "",
        tools: Annotated[str, "Available tools hint (optional)."] = "",
        max_steps: Annotated[int, "Maximum number of steps in the plan."] = 6,
    ) -> str:
        """
        Create an execution plan for multi-step tasks that may require repeated thinking or tool calls.
        You must use prepare_plan_request first.

        When to use:
        - The task likely needs multiple tool calls (e.g., prepare_* then remember/recall/search, or repeated retrieval).
        - The task needs iteration (e.g., research -> synthesize -> verify).

        When NOT to use:
        - Simple, direct answers that require no tools or only one tool call.

        Output:
        - Return ONLY valid JSON (no explanations) in this schema:
          {
            "goal": "...",
            "assumptions": ["..."],
            "steps": [
              {
                "id": 1,
                "intent": "what this step tries to do",
                "tool": "tool_name_or_null",
                "args": { "key": "value" },
                "success_check": "how to verify step success",
                "fallback": "what to do if it fails"
              }
            ]
          }

        Notes:
        - Use at most `max_steps` steps.
        - Prefer concrete tool calls with explicit args whenever possible.
        - Keep each step small and testable.
        """
        logger.info("call plan tool")
        goal_s = _sanitize(goal)
        ctx_s = _sanitize(context)
        tools_s = _sanitize(tools)
        max_steps = int(max(2, min(max_steps, 12)))  # clamp

        sys = SystemMessage(
            content=(
                "You are a planning engine.\n"
                "Output ONLY valid JSON matching the required schema.\n"
                "Rules:\n"
                f"- Use <= {max_steps} steps.\n"
                "- If a tool is not needed, set tool to null and args to {}.\n"
                "- Prefer the available tools hint if provided.\n"
                "- Include a success_check and fallback per step.\n"
                "- No extra commentary.\n"
            )
        )
        human = HumanMessage(
            content=(
                f"AVAILABLE_TOOLS_HINT: {tools_s}\n"
                f"CONTEXT: {ctx_s}\n"
                f"GOAL: {goal_s}\n\n"
                "Create the JSON plan now."
            )
        )

        try:
            result = llm.small_llm().invoke([sys, human])
            out = get_result_text(result)
            out = out.strip()
            obj = json.loads(out)  # validate
            return json.dumps(obj, ensure_ascii=False)
        except Exception:
            # fallback plan if model fails
            fallback = {
                "goal": goal_s,
                "assumptions": ["Tool availability and inputs are correct."],
                "steps": [
                    {
                        "id": 1,
                        "intent": "Clarify the goal and required tool sequence",
                        "tool": None,
                        "args": {},
                        "success_check": "Goal is specific enough to execute",
                        "fallback": "Ask a clarifying question or split the goal",
                    },
                    {
                        "id": 2,
                        "intent": "Execute the minimal tool calls needed",
                        "tool": None,
                        "args": {},
                        "success_check": "Obtained required external/internal info",
                        "fallback": "Try alternative query / reduce scope",
                    },
                ],
            }
            return json.dumps(fallback, ensure_ascii=False)

    return [plan_tool, prepare_plan_request]
