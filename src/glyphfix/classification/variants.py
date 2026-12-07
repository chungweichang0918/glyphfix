"""簡繁對照與臺灣可接受異體字。

設計重點：只用 OpenCC 的 t2s（繁→簡）方向，從「目標繁體字」推出「可能被誤寫成的簡化字」。
s2t 方向有一對多問題（例：面 → 麵／面），不適合用來判定。
"""
from __future__ import annotations

import unicodedata
from functools import lru_cache
from typing import Mapping, Sequence

import opencc

_T2S = opencc.OpenCC("t2s")


@lru_cache(maxsize=65536)
def to_simplified_char(ch: str) -> str:
    """單字繁轉簡。轉換結果若不是單一字元（極少數情況）則回傳原字。"""
    out = _T2S.convert(ch)
    return out if len(out) == 1 else ch


def is_cjk(ch: str) -> bool:
    if len(ch) != 1:
        return False
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return False
    return name.startswith("CJK UNIFIED IDEOGRAPH") or name.startswith("CJK COMPATIBILITY IDEOGRAPH")


class VariantTable:
    """封裝「可接受異體字」與「簡繁混淆」判定。"""

    def __init__(self, acceptable: Mapping[str, Sequence[str]] | None = None):
        self.acceptable: dict[str, set[str]] = {
            k: set(v) for k, v in (acceptable or {}).items() if isinstance(v, (list, tuple, set))
        }

    def is_acceptable(self, target: str, observed: str) -> bool:
        """observed 與 target 相同，或屬於白名單內的異體字。"""
        return observed == target or observed in self.acceptable.get(target, set())

    def simplified_of(self, target: str) -> str | None:
        """目標字的簡化字；若該字沒有不同的簡化形，或簡化形在白名單內，回傳 None。"""
        s = to_simplified_char(target)
        if s == target or s in self.acceptable.get(target, set()):
            return None
        return s

    def is_confusable(self, target: str) -> bool:
        return self.simplified_of(target) is not None

    def is_st_confusion(self, target: str, observed: str) -> bool:
        s = self.simplified_of(target)
        return s is not None and observed == s

    def confusable_chars(self, text: str) -> list[str]:
        seen: list[str] = []
        for ch in text:
            if self.is_confusable(ch) and ch not in seen:
                seen.append(ch)
        return seen
