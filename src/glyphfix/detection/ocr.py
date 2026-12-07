"""文字偵測 + OCR 的可替換介面。

- RapidOCREngine：原型實際使用（ONNX，CPU 可跑，內建 PP-OCR 系列模型）。
- StaticOCREngine：單元測試用，回傳事先指定的結果。
- 正式實驗計畫加入 PaddleOCREngine（lang=chinese_cht）與 TesseractEngine（chi_tra）做交叉驗證；
  只要實作 `read(image) -> OCRResult` 即可替換，見 docs/proposal.md 第 8 節。
"""
from __future__ import annotations

import time
from typing import Protocol

import numpy as np

from glyphfix.types import Box, OCRChar, OCRLine, OCRResult


class OCREngine(Protocol):
    name: str

    def read(self, image: np.ndarray) -> OCRResult: ...


def split_line_evenly(text: str, box: Box, score: float) -> list[OCRChar]:
    """OCR 沒有單字框時的後備：把行框依字數沿長邊平均切分（橫書切寬、直書切高）。"""
    n = max(1, len(text))
    vertical = n > 1 and box.h > 1.2 * box.w
    out = []
    for i, ch in enumerate(text):
        if vertical:
            y0 = box.y0 + round(box.h * i / n)
            y1 = box.y0 + round(box.h * (i + 1) / n)
            out.append(OCRChar(ch, score, Box(box.x0, y0, box.x1, y1)))
        else:
            x0 = box.x0 + round(box.w * i / n)
            x1 = box.x0 + round(box.w * (i + 1) / n)
            out.append(OCRChar(ch, score, Box(x0, box.y0, x1, box.y1)))
    return out


def _center(b: Box) -> tuple[float, float]:
    return (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2


def line_orientation(box: Box, chars: list[OCRChar]) -> str:
    """依單字框的排列方向判斷橫書（h）或直書（v）；只有一個字時看行框形狀。"""
    if len(chars) >= 2:
        cs = [_center(c.box) for c in chars]
        dx = max(c[0] for c in cs) - min(c[0] for c in cs)
        dy = max(c[1] for c in cs) - min(c[1] for c in cs)
        return "v" if dy > dx else "h"
    return "v" if box.h > 1.5 * box.w else "h"


def char_size(line: OCRLine) -> float:
    """字的大小：橫書取字高、直書取字寬（都是與書寫方向垂直的那一邊）。"""
    if line.chars:
        side = [c.box.w if line.orientation == "v" else c.box.h for c in line.chars]
        return float(np.median(side))
    return float(line.box.w if line.orientation == "v" else line.box.h)


class RapidOCREngine:
    name = "rapidocr"

    def __init__(self, min_line_score: float = 0.3):
        from rapidocr import RapidOCR  # 延遲匯入，讓測試不必載入模型

        self._engine = RapidOCR(params={"Global.log_level": "error"})
        self.min_line_score = min_line_score

    def read(self, image: np.ndarray) -> OCRResult:
        t0 = time.perf_counter()
        img = np.ascontiguousarray(np.asarray(image)[..., :3][..., ::-1])  # RGB → BGR
        r = self._engine(img, return_word_box=True)
        lines: list[OCRLine] = []
        if r.txts is None:
            return OCRResult([], time.perf_counter() - t0)
        words = r.word_results or [None] * len(r.txts)
        for text, score, quad, wr in zip(r.txts, r.scores, r.boxes, words):
            if float(score) < self.min_line_score:
                continue
            lbox = Box.from_quad(quad)
            chars: list[OCRChar] = []
            if wr:
                for item in wr:
                    ch, sc, q = item[0], float(item[1]), item[2]
                    if len(ch) == 1:
                        chars.append(OCRChar(ch, sc, Box.from_quad(q)))
                    else:  # 英數詞：平均切分
                        chars.extend(split_line_evenly(ch, Box.from_quad(q), sc))
            if "".join(c.char for c in chars) != text:
                chars = split_line_evenly(text, lbox, float(score))
            lines.append(OCRLine(text, float(score), lbox, chars, line_orientation(lbox, chars)))
        return OCRResult(merge_row_lines(lines), time.perf_counter() - t0)


def _join(lines: list[OCRLine], orientation: str) -> OCRLine:
    if len(lines) == 1:
        return lines[0]
    chars = [c for l in lines for c in l.chars]
    return OCRLine("".join(l.text for l in lines), float(np.mean([l.score for l in lines])),
                   Box.union([l.box for l in lines]), chars, orientation)


def _collinear(a: OCRLine, b: OCRLine) -> str | None:
    """a、b 是否為同一行被拆開的碎片；是的話回傳書寫方向。

    條件：字的大小相近（小的 ≥ 大的 60%）、方向相容（單字碎片可接任一方向）、
    在垂直於書寫方向上對齊（中心差 < 半個字），且沿書寫方向的間隙 < 1.5 個字。
    2026-12-05 Colab 實測：匾額左側的小字落款（直書、字約為主文字的 1/4）原本會被併進橫書主文字，
    讓「春風化雨」被讀成「共院传青春風化雨」。
    """
    sa, sb = char_size(a), char_size(b)
    if min(sa, sb) < 0.6 * max(sa, sb):
        # 例外：單字碎片可能是被 OCR 切成上下兩半的一個字（合成樣本實測：「龟」被讀成「鱼」＋「光」），
        # 只要它落在另一行的字高範圍內就照樣合併
        small, big = (a, b) if sa < sb else (b, a)
        if len(small.chars) > 1 or not _within_cross_extent(small.box, big):
            return None
    s = max(sa, sb)
    (ax, ay), (bx, by) = _center(a.box), _center(b.box)
    oa = a.orientation if len(a.chars) > 1 else None
    ob = b.orientation if len(b.chars) > 1 else None
    for o in ("h", "v"):
        if oa not in (None, o) or ob not in (None, o):
            continue
        if o == "h":
            gap = max(a.box.x0, b.box.x0) - min(a.box.x1, b.box.x1)
            if abs(ay - by) < 0.5 * s and gap < 1.5 * s:
                return o
        else:
            gap = max(a.box.y0, b.box.y0) - min(a.box.y1, b.box.y1)
            if abs(ax - bx) < 0.5 * s and gap < 1.5 * s:
                return o
    return None


def _within_cross_extent(small: Box, big: OCRLine) -> bool:
    """small 是否落在 big 這一行「垂直於書寫方向」的範圍內（容許 10% 誤差）。"""
    m = 0.1 * char_size(big)
    if big.orientation == "v":
        return small.x0 >= big.box.x0 - m and small.x1 <= big.box.x1 + m
    return small.y0 >= big.box.y0 - m and small.y1 <= big.box.y1 + m


def merge_row_lines(lines: list[OCRLine]) -> list[OCRLine]:
    """把同一行被 OCR 拆開的碎片合併（橫書依 x、直書依 y 排序）。

    OCR 對高筆畫字常把一行拆成多段（合成樣本實測：「鬱」被拆開），合併後才能與目標字串對齊。
    只合併字的大小相近且共線的碎片，不同大小或方向的文字（落款、副標）保持獨立。
    """
    out = list(lines)
    merged = True
    while merged:
        merged = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                o = _collinear(out[i], out[j])
                if o is None:
                    continue
                key = (lambda l: l.box.x0) if o == "h" else (lambda l: l.box.y0)
                out[i] = _join(sorted([out[i], out[j]], key=key), o)
                del out[j]
                merged = True
                break
            if merged:
                break
    return sorted(out, key=lambda l: (l.box.y0, l.box.x0))


def read_region(engine: "OCREngine", image: np.ndarray, box: Box, pad: int) -> OCRResult:
    """裁切 box（外擴 pad 像素）重新 OCR，並把座標換回原圖。"""
    h, w = image.shape[:2]
    x0, y0 = max(0, box.x0 - pad), max(0, box.y0 - pad)
    x1, y1 = min(w, box.x1 + pad), min(h, box.y1 + pad)
    r = engine.read(np.ascontiguousarray(image[y0:y1, x0:x1]))

    def sh(b: Box) -> Box:
        return Box(b.x0 + x0, b.y0 + y0, b.x1 + x0, b.y1 + y0)

    lines = [OCRLine(l.text, l.score, sh(l.box), [OCRChar(c.char, c.score, sh(c.box)) for c in l.chars],
                     l.orientation)
             for l in r.lines]
    return OCRResult(merge_row_lines(lines), r.elapsed_s)


class StaticOCREngine:
    """測試用：依呼叫次序回傳預先設定的結果。"""

    name = "static"
    supports_crop = False

    def __init__(self, results: list[OCRResult]):
        self._results = list(results)
        self.calls = 0

    def read(self, image: np.ndarray) -> OCRResult:
        r = self._results[min(self.calls, len(self._results) - 1)]
        self.calls += 1
        return r


def make_engine(cfg: dict) -> OCREngine:
    name = cfg.get("ocr", {}).get("engine", "rapidocr")
    if name == "rapidocr":
        return RapidOCREngine(cfg.get("ocr", {}).get("min_line_score", 0.3))
    raise ValueError(f"未知的 OCR 引擎：{name}（PaddleOCR／Tesseract 為待接點）")
