"""合成後端：沒有 GPU 時的替身，介面與 ZImageBackend 相同。

- generate：從提示中的「」取出目標文字，用 SyntheticGenerator 畫出招牌，並依種子決定性地注入一種錯誤。
- inpaint：原樣回傳（等同「擴散模型完全保留貼入的字形」），所以修正效果完全來自字形貼入。
用途：(1) 在本機驗證實驗腳本與 Web App 的程式流程；(2) Web App 在沒有 GPU 時的示範模式。
它的輸出**不是**擴散模型的結果，任何數字都不能當作實驗結果。
"""
from __future__ import annotations

import re
import time
from typing import Any

import numpy as np

from glyphfix.classification.variants import VariantTable
from glyphfix.config import load_config, resolve_font
from glyphfix.generation.base import SyntheticGenerator
from glyphfix.types import ErrorType

_CYCLE = [ErrorType.ST_MIXED, ErrorType.MISSING_STROKE, ErrorType.WRONG_CHAR, ErrorType.FAKE_CHAR, None]


def target_from_prompt(prompt: str) -> str:
    m = re.search(r"「([^」]+)」", prompt) or re.search(r'"([^"]+)"', prompt)
    return m.group(1) if m else prompt[:8]


class SyntheticBackend:
    name = "synthetic"

    def __init__(self, cfg: dict | None = None, error: str | None = "auto"):
        """error："auto" 依種子輪流注入；None 或 "none" 不注入；或指定 ErrorType 的值。"""
        cfg = cfg or load_config()
        self.font = resolve_font(cfg, "traditional")
        self.gen = SyntheticGenerator(self.font, resolve_font(cfg, "simplified"))
        self.variants = VariantTable(cfg.get("acceptable_variants"))
        self.error = error
        self.calls = 0
        self.seconds = 0.0

    def load(self) -> "SyntheticBackend":
        return self

    def describe(self) -> dict[str, Any]:
        return {"model": "synthetic（無 GPU 的示範後端，非擴散模型）", "device": "cpu"}

    def set_shift(self, shift: float | None) -> None:  # 介面相容，無作用
        return None

    def _inject(self, text: str, seed: int) -> list[dict[str, Any]]:
        if self.error in (None, "none"):
            return []
        et = _CYCLE[(seed + len(text)) % len(_CYCLE)] if self.error == "auto" else ErrorType(self.error)
        if et is None:
            return []
        conf = [i for i, ch in enumerate(text) if self.variants.is_confusable(ch)]
        if et == ErrorType.ST_MIXED and not conf:
            et = ErrorType.WRONG_CHAR
        idx = conf[0] if et == ErrorType.ST_MIXED else seed % len(text)
        return [{"index": idx, "type": et.value}]

    def generate(self, prompt: str, seed: int, steps: int | None = None, guidance: float | None = None,
                 size: int | None = None, shift: float | None = None) -> np.ndarray:
        t0 = time.perf_counter()
        text = target_from_prompt(prompt)
        max_chars = (self.gen.size[0] - 60) // int(self.gen.cell * 1.08)
        img = self.gen.render(text[:max_chars], self._inject(text[:max_chars], seed), seed).image
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        return img

    def inpaint(self, image: np.ndarray, mask: np.ndarray, prompt: str, strength: float, seed: int,
                steps: int | None = None) -> np.ndarray:
        self.calls += 1
        return np.asarray(image)[..., :3].astype(np.uint8).copy()
