from __future__ import annotations
import os
from dotenv import load_dotenv

from app.agent.graph import ReActAgentApp
from logging import getLogger, basicConfig, INFO

basicConfig(format="%(name)s [%(levelname)s]: %(message)s")

app_logger = getLogger("app")
app_logger.setLevel(INFO)

logger = getLogger(__name__)

load_dotenv()


def main():
    app_logger.info("start...")

    app = ReActAgentApp()

    conversation_id = "default"  # 実運用ではUUID等に
    print("ReAct Agent (type 'exit' to quit)")
    while True:
        user_input = input("\nYou> ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        out = app.invoke(conversation_id=conversation_id, user_input=user_input)
        print(f"\nAssistant> {out}")


if __name__ == "__main__":
    main()
