"""錯誤分類：把 OCR 結果與目標文字對齊後，判定每個位置的錯誤類型。

判定順序（對應 docs/proposal.md 第 9 節的規則表）：

對齊結果為「替換 sub」(OCR 讀到的字 ≠ 目標字)：
  R1 OCR 字 == 目標字的簡化字                              → 簡繁混用
  R2 OCR 字是合法漢字，且字框影像與「OCR 字」的模板高度吻合
     （f1 ≥ self_match_f1）——圖中確實是另一個真字          → 錯字
  R3 字形比對 precision ≥ P 且 Rmin ≤ recall < Rmax        → 缺筆畫（生成字是目標模板的子集）
  R4 OCR 字是合法漢字且信心 ≥ C                             → 錯字
  R5 其他（低信心、非漢字）                                 → 假字
對齊結果為「相符 match」：
  R6 字形比對符合 R3 條件                                   → 缺筆畫（OCR 依語境讀對，但筆畫不全）
對齊結果為「刪除 del」(目標字在 OCR 中缺席)：
  R7 估計字框內有墨水                                       → 假字（畫了東西但讀不出來）
  R8 否則                                                   → 漏字
對齊結果為「插入 ins」                                      → 多字

R2 放在 R3 之前的理由：形近字（衛／衡、未／末）在目標模板上也會有高精確率，
若先判 R3 會把錯字誤判成缺筆畫（單元測試實測發現）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from glyphfix.classification.variants import VariantTable, is_cjk
from glyphfix.evaluation.alignment import align
from glyphfix.repair.glyph import compare_glyph, ink_mask
from glyphfix.types import Box, CharError, ErrorType, OCRChar, OCRLine, OCRResult


@dataclass
class Thresholds:
    valid_char_conf: float = 0.60
    self_match_f1: float = 0.90
    subset_precision: float = 0.95
    missing_recall_max: float = 0.93
    missing_recall_min: float = 0.40
    ink_min_ratio: float = 0.02
    glyph_tolerance_px: int = 3

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "Thresholds":
        c = cfg.get("classification", {})
        return cls(**{k: c[k] for k in cls.__dataclass_fields__ if k in c})


@dataclass
class Analysis:
    target: str
    observed: str
    line: OCRLine | None
    char_boxes: list[Box | None]          # 與目標字串等長
    errors: list[CharError] = field(default_factory=list)

    @property
    def line_box(self) -> Box | None:
        boxes = [b for b in self.char_boxes if b is not None]
        return Box.union(boxes) if boxes else (self.line.box if self.line else None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "observed": self.observed,
            "char_boxes": [b.to_list() if b else None for b in self.char_boxes],
            "errors": [e.to_dict() for e in self.errors],
        }


def _crop(image: np.ndarray, box: Box) -> np.ndarray:
    h, w = image.shape[:2]
    b = box.expand(0.0, w, h)
    return image[b.y0:b.y1, b.x0:b.x1]


MAX_LINE_PARTS = 6


def _cluster(vals: list[float], tol: float) -> list[int]:
    """一維分群：排序後相鄰差距 > tol 就開新群；回傳每個值的群編號（依座標由小到大）。"""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    lab = [0] * len(vals)
    g, last = 0, None
    for i in order:
        if last is not None and vals[i] - last > tol:
            g += 1
        lab[i] = g
        last = vals[i]
    return lab


def _char_orders(chars: list[OCRChar], size: float) -> list[list[OCRChar]]:
    """把多行的字重新排成三種閱讀順序：逐列由左到右（網格橫讀）、逐欄由右到左、逐欄由左到右（直讀）。

    2026-12-05 Colab 實測：「請勿餵食鴿子」被排成每列兩字的網格，OCR 卻偵測成兩欄（請喂鸽／勿食子），
    逐欄接起來的順序不對；要逐列讀才是原本的文字。
    """
    cx = [(c.box.x0 + c.box.x1) / 2 for c in chars]
    cy = [(c.box.y0 + c.box.y1) / 2 for c in chars]
    row, col = _cluster(cy, 0.5 * size), _cluster(cx, 0.5 * size)
    idx = range(len(chars))
    return [[chars[i] for i in sorted(idx, key=lambda i: (row[i], cx[i]))],
            [chars[i] for i in sorted(idx, key=lambda i: (-col[i], cy[i]))],
            [chars[i] for i in sorted(idx, key=lambda i: (col[i], cy[i]))]]


def candidate_lines(ocr: OCRResult) -> list[OCRLine]:
    """候選：每一行，以及同方向、字大小相近、位置相鄰的 2–6 行組合（多種閱讀順序）。

    2026-12-05 Colab 實測：Z-Image 常把文字排成多行（長公告換成 4 行）、拆成兩欄或排成網格，
    只取單一行會把其餘的字全算成漏字。組合時的閱讀順序：
    - 整行相接：橫書由上到下；直書由右到左、由左到右；
    - 逐字重排：逐列橫讀、逐欄直讀（右到左、左到右），處理網格排版。
    單字的行（方向無法判斷）兩種方向都可以參與組合。各種順序中取最接近目標者（見 select_line），
    所以多行版面的 CER 是「在這幾種標準閱讀順序下」的最佳值，報告中需註明。
    """
    from glyphfix.detection.ocr import char_size

    out = list(ocr.lines)
    seen = {ln.text for ln in out}

    def add(text_chars: list[OCRChar], parts: list[OCRLine], o: str) -> None:
        text = "".join(c.char for c in text_chars)
        if text in seen:
            return
        seen.add(text)
        out.append(OCRLine(text, float(np.mean([l.score for l in parts])), Box.union([l.box for l in parts]),
                           list(text_chars), o, list(parts)))

    for o in ("h", "v"):
        group = [l for l in ocr.lines if l.orientation == o or len(l.chars) == 1]
        if len(group) < 2:
            continue
        if o == "h":
            seq = sorted(group, key=lambda l: (l.box.y0 + l.box.y1) / 2)
        else:
            seq = sorted(group, key=lambda l: -(l.box.x0 + l.box.x1) / 2)
        for i in range(len(seq)):
            s0 = char_size(seq[i])
            for k in range(i + 1, min(len(seq), i + MAX_LINE_PARTS)):
                sk = char_size(seq[k])
                if min(s0, sk) < 0.6 * max(s0, sk):
                    break
                parts = seq[i:k + 1]
                add([c for l in parts for c in l.chars], parts, o)
                if o == "v":
                    add([c for l in parts[::-1] for c in l.chars], parts, o)
                chars = [c for l in parts for c in l.chars]
                for order in _char_orders(chars, float(np.median([char_size(l) for l in parts]))):
                    add(order, parts, o)
    return out


def select_line(target: str, ocr: OCRResult, variants: VariantTable) -> OCRLine | None:
    """挑出與目標文字最接近的 OCR 行或多行組合。

    排序依據：編輯距離 → 目標字沒有對應到任何 OCR 字的數量（漏字）→ 行數。
    第二項的理由（2026-12-05 Colab 實測）：「盐／酥鸡」網格排版，「盐酥」與「盐酥鸡」對「鹽酥雞」的編輯距離都是 2，
    只看行數會選「盐酥」，把畫出來的「鸡」當成漏字；選對應較完整的組合，才會判成簡繁混用。
    """
    best, best_key = None, None
    for ln in candidate_lines(ocr):
        ops = align(target, ln.text, variants.is_acceptable)
        d = sum(1 for o in ops if o.op != "match")
        key = (d, sum(1 for o in ops if o.op == "del"), max(1, len(ln.parts)))
        if best_key is None or key < best_key:
            best, best_key = ln, key
    if best is not None and best_key[0] >= len(target) + len(best.text):
        return None  # 完全無關
    return best


def _tbox(b: Box) -> Box:
    return Box(b.y0, b.x0, b.y1, b.x1)


def refine_char_boxes(image: np.ndarray, line: OCRLine) -> list[Box]:
    """修正單字框：多行組合逐行處理；直書先轉置成橫書再處理（行投影變欄投影）。"""
    if len(line.parts) > 1:
        # 逐行修正後依字的身分對回去（多行組合的字序可能與各行串接的順序不同）
        fixed = {id(c): b for p in line.parts for c, b in zip(p.chars, refine_char_boxes(image, p))}
        return [fixed.get(id(c), c.box) for c in line.chars]
    if line.orientation == "v":
        t_img = np.ascontiguousarray(np.swapaxes(image, 0, 1))
        t_line = OCRLine(line.text, line.score, _tbox(line.box),
                         [OCRChar(c.char, c.score, _tbox(c.box)) for c in line.chars], "h")
        return [_tbox(b) for b in _refine_horizontal(t_img, t_line)]
    return _refine_horizontal(image, line)


def _refine_horizontal(image: np.ndarray, line: OCRLine) -> list[Box]:
    """用墨水的欄投影修正 OCR 單字框。

    OCR 回傳的單字框是辨識模型的近似位置，常切到相鄰字或切掉筆畫（合成樣本實測會讓
    字形比對的召回率下降而誤判缺筆畫）。做法：在每兩字的邊界附近 ±25% 字寬內，
    找墨水最少的欄當新邊界；上下邊界取整行墨水範圍。僅適用水平書寫。
    """
    boxes = [c.box for c in line.chars]
    n = len(boxes)
    lb = line.box
    if n == 0 or lb.w <= lb.h * 0.8:
        return boxes
    # 斜排（透視拍攝）時字框不在同一水平線上，投影會把整條斜帶當成字高，維持 OCR 原本的字框
    cy = [(b.y0 + b.y1) / 2 for b in boxes]
    if n > 1 and max(cy) - min(cy) > 0.25 * float(np.median([b.h for b in boxes])):
        return boxes
    h, w = image.shape[:2]
    lb = lb.expand(0.15, w, h)
    ink = ink_mask(image[lb.y0:lb.y1, lb.x0:lb.x1])
    # 去掉碰到裁切邊緣的墨水連通塊（招牌邊框、背景線條），只留文字筆畫
    n_cc, lab, _st, cent = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    # 也去掉重心落在原行框之外的連通塊：外擴範圍可能吃到相鄰行的字（Colab 實測：「酥」旁的「鸡」讓直書字框變寬）
    oy0, oy1 = line.box.y0 - lb.y0, line.box.y1 - lb.y0
    edge |= {i for i in range(1, n_cc) if not (oy0 <= cent[i][1] <= oy1)}
    if edge:
        ink = ink & ~np.isin(lab, list(edge))
    if ink.sum() == 0:
        return boxes
    cols = ink.sum(0)
    rows = np.nonzero(ink.any(1))[0]
    nz = np.nonzero(cols)[0]
    y0, y1 = lb.y0 + int(rows.min()), lb.y0 + int(rows.max()) + 1
    cw = lb.w / n
    win = max(2, int(cw * 0.25))
    cuts = [lb.x0 + int(nz.min())]
    for i in range(n - 1):
        b = (boxes[i].x1 + boxes[i + 1].x0) // 2 - lb.x0
        lo, hi = max(0, b - win), min(len(cols), b + win + 1)
        if hi <= lo:
            cuts.append(lb.x0 + b)
            continue
        seg = cols[lo:hi]
        cand = np.nonzero(seg == seg.min())[0] + lo
        cuts.append(lb.x0 + int(cand[np.argmin(np.abs(cand - b))]))
    cuts.append(lb.x0 + int(nz.max()) + 1)
    out = []
    for i in range(n):
        x0, x1 = cuts[i], cuts[i + 1]
        out.append(Box(x0, y0, x1, y1) if x1 > x0 else boxes[i])
    return out


def _estimate_missing_boxes(boxes: list[Box | None], orientation: str = "h") -> list[Box | None]:
    """為缺席的目標字估計字框：沿用相鄰字的大小，沿書寫方向往前或往後推（直書往下）。"""
    known = [b for b in boxes if b is not None]
    if not known:
        return boxes
    cw = int(np.median([b.w for b in known]))
    ch = int(np.median([b.h for b in known]))
    out = list(boxes)
    for i, b in enumerate(out):
        if b is not None:
            continue
        prev = next((out[j] for j in range(i - 1, -1, -1) if out[j] is not None), None)
        nxt = next((out[j] for j in range(i + 1, len(out)) if out[j] is not None), None)
        if orientation == "v":
            if prev is not None:
                out[i] = Box(prev.x0, prev.y1, prev.x1, prev.y1 + ch)
            elif nxt is not None:
                out[i] = Box(nxt.x0, nxt.y0 - ch, nxt.x1, nxt.y0)
        elif prev is not None:
            out[i] = Box(prev.x1, prev.y0, prev.x1 + cw, prev.y1)
        elif nxt is not None:
            out[i] = Box(nxt.x0 - cw, nxt.y0, nxt.x0, nxt.y1)
    return out


def _is_subset_glyph(m, th: Thresholds) -> bool:
    return (m.precision >= th.subset_precision
            and th.missing_recall_min <= m.recall < th.missing_recall_max)


def analyze(target: str, ocr: OCRResult, image: np.ndarray, font_path: str,
            variants: VariantTable, th: Thresholds) -> Analysis:
    line = select_line(target, ocr, variants)
    if line is None:
        errs = [CharError(ErrorType.MISSING_CHAR, i, ch, None, None, {"reason": "找不到任何對應的 OCR 行"})
                for i, ch in enumerate(target)]
        return Analysis(target, "", None, [None] * len(target), errs)

    refined = refine_char_boxes(image, line)
    chars = [OCRChar(c.char, c.score, b) for c, b in zip(line.chars, refined)]
    # 目標全是漢字時，丟掉 OCR 行裡的非漢字（標點、英數）。
    # 理由：OCR 常把招牌邊框或裝飾讀成「]」「|」等符號（合成樣本實測），這不是文字錯誤，
    # 卻會讓 CER 無法下降而誤拒正確的修正。
    if all(is_cjk(ch) for ch in target):
        kept = [c for c in chars if is_cjk(c.char)]
        if kept:
            chars = kept
    line = OCRLine("".join(c.char for c in chars), line.score, line.box, chars, line.orientation, line.parts)
    ops = align(target, line.text, variants.is_acceptable)
    boxes: list[Box | None] = [None] * len(target)
    for o in ops:
        if o.t_idx is not None and o.p_idx is not None:
            boxes[o.t_idx] = line.chars[o.p_idx].box
    boxes = _estimate_missing_boxes(boxes, line.orientation)

    errors: list[CharError] = []
    for o in ops:
        if o.op == "ins":
            c: OCRChar = line.chars[o.p_idx]
            errors.append(CharError(ErrorType.EXTRA_CHAR, None, None, c.char, c.box, {"ocr_score": c.score}))
            continue
        t_ch = o.t_char
        box = boxes[o.t_idx]
        crop = _crop(image, box) if box is not None else None
        if o.op == "del":
            ink = float(ink_mask(crop).mean()) if crop is not None and crop.size else 0.0
            et = ErrorType.FAKE_CHAR if ink >= th.ink_min_ratio else ErrorType.MISSING_CHAR
            errors.append(CharError(et, o.t_idx, t_ch, None, box, {"ink_ratio": round(ink, 4), "rule": "R7" if et == ErrorType.FAKE_CHAR else "R8"}))
            continue

        p = line.chars[o.p_idx]
        has_crop = crop is not None and crop.size > 0
        gm = compare_glyph(crop, t_ch, font_path, th.glyph_tolerance_px) if has_crop else None
        ev = {"ocr_score": round(p.score, 4), "glyph": gm.to_dict() if gm else None}
        if o.op == "match":
            if gm is not None and _is_subset_glyph(gm, th):
                errors.append(CharError(ErrorType.MISSING_STROKE, o.t_idx, t_ch, p.char, box, {**ev, "rule": "R6"}))
            continue
        # o.op == "sub"
        self_m = compare_glyph(crop, p.char, font_path, th.glyph_tolerance_px) if has_crop and is_cjk(p.char) else None
        if self_m is not None:
            ev["glyph_vs_observed"] = self_m.to_dict()
        if variants.is_st_confusion(t_ch, p.char):
            et, rule = ErrorType.ST_MIXED, "R1"
        elif self_m is not None and self_m.f1 >= th.self_match_f1:
            et, rule = ErrorType.WRONG_CHAR, "R2"
        elif gm is not None and _is_subset_glyph(gm, th):
            et, rule = ErrorType.MISSING_STROKE, "R3"
        elif is_cjk(p.char) and p.score >= th.valid_char_conf:
            et, rule = ErrorType.WRONG_CHAR, "R4"
        else:
            et, rule = ErrorType.FAKE_CHAR, "R5"
        errors.append(CharError(et, o.t_idx, t_ch, p.char, box, {**ev, "rule": rule}))

    return Analysis(target, line.text, line, boxes, errors)
