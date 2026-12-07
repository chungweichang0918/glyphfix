"""字元層級對齊（Levenshtein 編輯距離 + 回溯）。

回傳的操作序列讓後續模組知道「目標字第 i 個」對應到「OCR 第 j 個」，
是 CER、簡繁混淆率與錯誤分類的共同基礎。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

Op = Literal["match", "sub", "del", "ins"]


@dataclass(frozen=True)
class AlignOp:
    op: Op
    t_idx: int | None   # 目標字串索引（ins 時為 None）
    p_idx: int | None   # OCR 字串索引（del 時為 None）
    t_char: str | None
    p_char: str | None


def align(
    target: str,
    pred: str,
    equal: Callable[[str, str], bool] | None = None,
) -> list[AlignOp]:
    """以最小編輯距離對齊兩字串。

    equal(t, p) 可自訂「視為相同」的規則（例如接受臺／台）。
    同分時優先順序：match > sub > del > ins，使結果穩定可重現。
    """
    eq = equal or (lambda a, b: a == b)
    n, m = len(target), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if eq(target[i - 1], pred[j - 1]) else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost, dp[i - 1][j] + 1, dp[i][j - 1] + 1)

    ops: list[AlignOp] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = eq(target[i - 1], pred[j - 1])
            if dp[i][j] == dp[i - 1][j - 1] + (0 if same else 1):
                ops.append(AlignOp("match" if same else "sub", i - 1, j - 1, target[i - 1], pred[j - 1]))
                i, j = i - 1, j - 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(AlignOp("del", i - 1, None, target[i - 1], None))
            i -= 1
            continue
        ops.append(AlignOp("ins", None, j - 1, None, pred[j - 1]))
        j -= 1
    ops.reverse()
    return ops


def edit_distance(target: str, pred: str, equal: Callable[[str, str], bool] | None = None) -> int:
    return sum(1 for o in align(target, pred, equal) if o.op != "match")
