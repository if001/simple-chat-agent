from __future__ import annotations
import os
from dotenv import load_dotenv

from app.agent.graph import ReActAgentApp

load_dotenv()
_debug1 = os.getenv("OLLAMA_BASE_URL")
_debug2 = os.getenv("OLLAMA_MODEL")
print("load env: base_url: ", _debug1)
print("load env: model: ", _debug2)


def main():
    convo_dir = os.getenv("CONVO_DIR", "./data/conversations")
    chroma_dir = os.getenv("CHROMA_DIR", "./data/chroma")

    app = ReActAgentApp(convo_dir=convo_dir, chroma_dir=chroma_dir)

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
