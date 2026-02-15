from __future__ import annotations
import json
import os
from dataclasses import dataclass
import datetime

from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class Turn:
    role: str  # "user" | "assistant" | "system"
    content: str
    ts: str


class JsonConversationStore:
    """
    - 直近の会話を conversation_id 単位で JSON 保存
    - 取り出し時に「直近Nターン」を返す
    """

    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, conversation_id: str) -> Path:
        return self.base_dir / f"{conversation_id}.json"

    def append(self, conversation_id: str, role: str, content: str) -> None:
        path = self._path(conversation_id)
        data = {"conversation_id": conversation_id, "turns": []}  # type: ignore[assignment]
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))

        turn = {
            "role": role,
            "content": content,
            "ts": datetime.datetime.now().isoformat(),
        }
        data["turns"].append(turn)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load_recent(
        self, conversation_id: str, max_turns: int = 10
    ) -> List[Dict[str, Any]]:
        path = self._path(conversation_id)
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        turns = data.get("turns", [])
        return turns[-max_turns:]


def format_recent_json(turns: List[Dict[str, Any]]) -> str:
    texts = []
    for v in turns:
        _t = datetime.datetime.fromisoformat(v["ts"])
        str_date = _t.strftime("%Y/%m/%d %H:%M:%S")
        line = "{} [{}]: {}".format(v["role"], str_date, v["content"])
        texts.append(line)
    return "\n".join(texts)
