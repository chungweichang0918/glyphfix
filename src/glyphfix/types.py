"""共用資料結構。"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class ErrorType(str, Enum):
    """字元層級錯誤類型。前四類是本專案的主要分類，後兩類處理字數不符。"""

    ST_MIXED = "st_mixed"            # 簡繁混用：寫成目標字的簡化字
    MISSING_STROKE = "missing_stroke"  # 缺筆畫：字形是目標字的子集
    WRONG_CHAR = "wrong_char"        # 錯字：寫成另一個存在的字
    FAKE_CHAR = "fake_char"          # 假字：不存在的字形 / OCR 無法辨識
    MISSING_CHAR = "missing_char"    # 漏字：目標字完全沒出現
    EXTRA_CHAR = "extra_char"        # 多字：多出目標以外的字

    @property
    def zh(self) -> str:
        return {
            "st_mixed": "簡繁混用",
            "missing_stroke": "缺筆畫",
            "wrong_char": "錯字",
            "fake_char": "假字",
            "missing_char": "漏字",
            "extra_char": "多字",
        }[self.value]


@dataclass(frozen=True)
class Box:
    """軸對齊矩形，座標為像素，x1/y1 不含。"""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    def expand(self, ratio: float, width: int | None = None, height: int | None = None) -> "Box":
        """依「短邊」比例外擴（四邊等寬），並裁在影像範圍內。

        用短邊而非各自邊長：整行文字框很寬，若按寬度比例外擴，左右會擴張過多而傷到背景
        （合成樣本實測：整行遮罩按寬度外擴 20% 時，遮罩外 SSIM 降到 0.94–0.96）。
        """
        dx = dy = round(min(self.w, self.h) * ratio)
        x0, y0, x1, y1 = self.x0 - dx, self.y0 - dy, self.x1 + dx, self.y1 + dy
        if width is not None:
            x0, x1 = max(0, x0), min(width, x1)
        if height is not None:
            y0, y1 = max(0, y0), min(height, y1)
        return Box(x0, y0, x1, y1)

    @staticmethod
    def from_quad(quad: Any) -> "Box":
        xs = [float(p[0]) for p in quad]
        ys = [float(p[1]) for p in quad]
        return Box(int(min(xs)), int(min(ys)), int(round(max(xs))), int(round(max(ys))))

    @staticmethod
    def union(boxes: list["Box"]) -> "Box":
        return Box(min(b.x0 for b in boxes), min(b.y0 for b in boxes),
                   max(b.x1 for b in boxes), max(b.y1 for b in boxes))

    def to_list(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]


@dataclass
class OCRChar:
    char: str
    score: float
    box: Box


@dataclass
class OCRLine:
    text: str
    score: float
    box: Box
    chars: list[OCRChar] = field(default_factory=list)
    orientation: str = "h"                 # h：橫書；v：直書
    parts: list["OCRLine"] = field(default_factory=list)   # 多行組合時的各行（單行時為空）

    @property
    def layout(self) -> str:
        """h（橫書單行）、v（直書單行）或 multi（目標文字分佈在多行）。"""
        return "multi" if len(self.parts) > 1 else self.orientation


@dataclass
class OCRResult:
    lines: list[OCRLine]
    elapsed_s: float = 0.0
    # 偵測到文字、卻沒有讀成字的區塊（每個大約一個字大小）：辨識分數太低的整行（切成字格），
    # 以及已讀行內沒有對應任何字的空段。見 detection/ocr.py 的 line_gaps、low_score_cells。
    unread: list[Box] = field(default_factory=list)


@dataclass
class CharError:
    """一個需要修正的錯誤。target_index 為目標字串中的位置（多字時為 None）。"""

    type: ErrorType
    target_index: int | None
    target_char: str | None
    observed: str | None
    box: Box | None
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["type"] = self.type.value
        d["type_zh"] = self.type.zh
        d["box"] = self.box.to_list() if self.box else None
        return d


@dataclass
class RepairPlan:
    error: CharError
    mask_box: Box
    glyph_text: str          # 要貼入的字形（多字時為空字串，代表只擦除）
    glyph_box: Box           # 字形要放置的範圍
    guidance: float
    denoise: float
    attempt: int
    ref_box: Box | None = None  # 用來估計文字色／背景色的參考範圍（整行）
    layout: str = "h"           # h：橫書單行；v：直書單行；multi：多行（決定字形框怎麼對齊相鄰字）

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": self.error.to_dict(),
            "mask_box": self.mask_box.to_list(),
            "glyph_text": self.glyph_text,
            "glyph_box": self.glyph_box.to_list(),
            "guidance": round(self.guidance, 3),
            "denoise": round(self.denoise, 3),
            "attempt": self.attempt,
        }
