from __future__ import annotations
from datetime import datetime
from zoneinfo import ZoneInfo


def get_time_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Tokyo")).isoformat()
