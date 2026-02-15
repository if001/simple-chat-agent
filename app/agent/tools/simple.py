from __future__ import annotations
from datetime import datetime
from typing import Optional

from langchain_core.tools import tool
from app.utils.time import get_time_iso


@tool
def get_current_time() -> str:
    """現在時刻を取得する"""
    return get_time_iso()


@tool
def calc_add(num_a: float, num_b: float) -> float:
    """
    num_aとnum_bを加算する
    """
    return num_a + num_b


@tool
def calc_multiplication(num_a: float, num_b: float) -> float:
    """
    num_aとnum_bの積を計算する
    """
    return num_a * num_b


@tool
def calc_division(num_a: float, num_b: float) -> float:
    """
    num_aとnum_bの割り算を行う
    """
    return num_a / num_b


@tool
def simple_calc(expression: str) -> str:
    """
    文字列の四則演算を簡易評価する（例: "12*(3+4)"）
    セキュリティ上の理由から許可文字を制限する。
    """
    allowed = set("0123456789+-*/(). ")
    if any(ch not in allowed for ch in expression):
        return "Error: expression contains invalid characters."
    try:
        val = eval(expression, {"__builtins__": {}}, {})
        return str(val)
    except Exception as e:
        return f"Error: {e}"
