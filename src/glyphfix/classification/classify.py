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
    _add_mixed(ocr.lines, add)
    return out


def _add_mixed(lines: list[OCRLine], add) -> None:
    """不同方向的 2–3 行組合（直書接橫書等），行與行要緊鄰（間隙 < 1 個字）、字的大小相近。

    2026-12-09 v4：「濱海公路」被畫成直書「濱海」加橫書「公路」，同方向組合接不起來，
    修正後 OCR 只選到其中一段而判失敗。閱讀順序：上到下；左右並排時左到右。
    """
    from itertools import combinations

    from glyphfix.detection.ocr import char_size

    multi = [l for l in lines if len(l.chars) >= 2]
    if len(multi) < 2:
        return

    def near(a: OCRLine, b: OCRLine) -> bool:
        s = max(char_size(a), char_size(b))
        if min(char_size(a), char_size(b)) < 0.6 * s:
            return False
        gx = max(a.box.x0, b.box.x0) - min(a.box.x1, b.box.x1)
        gy = max(a.box.y0, b.box.y0) - min(a.box.y1, b.box.y1)
        return gx < s and gy < s

    for k in (2, 3):
        for combo in combinations(multi, k):
            if len({l.orientation for l in combo}) < 2:
                continue        # 同方向的組合已在上面處理
            if not all(any(near(a, b) for b in combo if b is not a) for a in combo):
                continue
            seq = sorted(combo, key=lambda l: (l.box.y0, l.box.x0))
            add([c for l in seq for c in l.chars], list(seq), "h")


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


UNREAD = "□"


def _overlap(a: Box, b: Box) -> float:
    """a 被 b 覆蓋的面積比例。"""
    iw = min(a.x1, b.x1) - max(a.x0, b.x0)
    ih = min(a.y1, b.y1) - max(a.y0, b.y0)
    return 0.0 if iw <= 0 or ih <= 0 or a.w <= 0 or a.h <= 0 else iw * ih / (a.w * a.h)


def _adjacent(b: Box, refs: list[Box], size: float) -> bool:
    """b 是否和 refs 中某個字排在同一列或同一欄，而且緊鄰（間隙 < 0.8 個字）。"""
    cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
    for r in refs:
        rx, ry = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        gap_x = max(r.x0, b.x0) - min(r.x1, b.x1)
        gap_y = max(r.y0, b.y0) - min(r.y1, b.y1)
        if abs(cy - ry) < 0.4 * size and gap_x < 0.8 * size:
            return True
        if abs(cx - rx) < 0.4 * size and gap_y < 0.8 * size:
            return True
    return False


def leftover_lines(line: OCRLine, lines: list[OCRLine], target: str, variants: VariantTable) -> list[OCRLine]:
    """選定行以外、緊貼文字區、而且一半以上是目標字（或其簡繁對應字）的其他 OCR 行：畫面上重複出現的舊字。

    2026-12-09 人工評分：「濱海公路」修正後，OCR 選到重排的「濱海公路」那一行，
    上方沒擦掉的直書「滨海」被忽略，自動評分判成功，人工判錯。
    """
    from glyphfix.detection.ocr import char_size

    used = {id(p) for p in (line.parts or [line])}
    tset = set(target)
    s0 = char_size(line)
    out = []
    for ln in lines:
        if id(ln) in used or not ln.chars:
            continue
        like = sum(1 for c in ln.chars if c.char in tset or any(variants.is_st_confusion(t, c.char) for t in tset))
        if like < max(1, (len(ln.chars) + 1) // 2):
            continue
        if char_size(ln) < 0.85 * s0:
            # 比主文字小的行是副標或背景文字，不是殘留（「衛生紙特價」上方的小字、「手工皂」後方模糊的「手」）
            continue
        s = max(s0, char_size(ln))
        gx = max(ln.box.x0, line.box.x0) - min(ln.box.x1, line.box.x1)
        gy = max(ln.box.y0, line.box.y0) - min(ln.box.y1, line.box.y1)
        if (gx < 0 and gy < 0.5 * s) or (gy < 0 and gx < 0.5 * s):   # 一個方向重疊、另一方向間隙 < 0.5 個字
            out.append(ln)
    return out


def attach_unread(line: OCRLine, unread: list[Box], read_boxes: list[Box],
                  leftovers: list[OCRLine] | None = None) -> OCRLine:
    """把緊鄰目標文字行的「未讀區塊」以「□」插入行內（依閱讀順序），讓它們計入 CER 並交給修正程式。

    2026-12-09 人工目視評分發現：OCR 讀不出來的假字常被直接略過（「鬱金香花展」左欄頂端的假字、
    「犇羴鱻火鍋」上排的假字），自動評分因此把「畫面上還留著假字」判成成功或把字框估錯位置。
    條件從嚴：大小 0.5–1.8 個字、與行內的字（或已接上的未讀區塊）同列／同欄且間隙 < 0.8 個字、
    不與任何已讀到的字重疊超過 30%。插入位置：與最近的字同列（或同欄）時插在它前後；
    在另一列（或另一欄）時，依閱讀順序（橫書上到下、直書右到左）插在整行的最前面或最後面。
    在另一列的未讀區塊會讓版面變成多行（layout = multi），修正時逐字處理。
    """
    leftovers = leftovers or []
    if (not unread and not leftovers) or not line.chars:
        return line
    size = float(np.median([max(c.box.w, c.box.h) for c in line.chars]))
    cands = [u for u in unread
             if 0.5 * size <= max(u.w, u.h) <= 1.8 * size and min(u.w, u.h) >= 0.3 * size
             and all(_overlap(u, r) <= 0.3 for r in read_boxes)]
    got: list[Box] = []
    changed = True
    while changed:
        changed = False
        for u in cands:
            if u in got or any(_overlap(u, g) > 0.5 for g in got):
                continue
            if _adjacent(u, [c.box for c in line.chars] + got, size):
                got.append(u)
                changed = True
    extra = [OCRChar(UNREAD, 0.0, u) for u in got] + [c for ln in leftovers for c in ln.chars]
    if not extra:
        return line

    def center(b: Box) -> tuple[float, float]:
        return (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2

    parts = line.parts or [line]
    part_of = {id(c): p for p in parts for c in p.chars}
    keys: list[tuple[float, float]] = [(float(i), 0.0) for i in range(len(line.chars))]
    items = list(line.chars)
    off_row: list[OCRChar] = []
    for uc in extra:
        u = uc.box
        ux, uy = center(u)
        i = min(range(len(line.chars)), key=lambda k: (center(line.chars[k].box)[0] - ux) ** 2
                + (center(line.chars[k].box)[1] - uy) ** 2)
        c = line.chars[i]
        cx, cy = center(c.box)
        p = part_of.get(id(c), line)
        o = p.orientation
        along, across = (ux - cx, uy - cy) if o == "h" else (uy - cy, ux - cx)
        if abs(across) < 0.4 * size:
            keys.append((i - 0.5 if along < 0 else i + 0.5, ux if o == "h" else uy))
        else:
            idx = [k for k, ch in enumerate(line.chars) if part_of.get(id(ch), line) is p]
            before = across < 0 if o == "h" else across > 0   # 橫書：在上一列；直書：在右一欄
            sec = ux + uy      # 另一列（欄）的字：排成一列時依 x、排成一欄時依 y，兩種都由這個和決定
            keys.append((min(idx) - 0.5, sec) if before else (max(idx) + 0.5, sec))
            off_row.append(uc)
        items.append(uc)
    order = sorted(range(len(items)), key=lambda k: keys[k])
    chars = [items[k] for k in order]
    new_parts = list(line.parts)
    if off_row:
        ob = Box.union([c.box for c in off_row])
        new_parts = (list(line.parts) or [line]) + [OCRLine("".join(c.char for c in off_row), 0.0, ob, off_row,
                                                             "h" if ob.w >= ob.h else "v")]
    return OCRLine("".join(c.char for c in chars), line.score, Box.union([line.box] + [c.box for c in extra]),
                   chars, line.orientation, new_parts)


def _fit_clipped_runs(boxes: list[Box | None], estimated: list[bool], w: int, h: int) -> list[Box | None]:
    """估計字框有一半以上落在畫面外時，把它和同一列（或欄）相鄰的字一起，在畫面內的範圍平均重新切格。

    v4（2026-12-09）：「犇羴鱻火鍋」上排只偵測到 2 個未讀區塊，第 3 個字的估計框被推到畫面左緣外，
    裁切後只剩窄窄一條，貼上的「犇」被擠成小字。改成 3 個字平分上排的範圍。
    """
    out = list(boxes)

    def visible(b: Box) -> float:
        c = b.expand(0.0, w, h)
        return max(0, c.w) * max(0, c.h) / max(1, b.w * b.h)

    for i, b in enumerate(boxes):
        if b is None or not estimated[i] or visible(b) >= 0.5:
            continue
        cy, cx = (b.y0 + b.y1) / 2, (b.x0 + b.x1) / 2
        horiz = True
        nb = next((boxes[j] for j in (i + 1, i - 1) if 0 <= j < len(boxes) and boxes[j] is not None), None)
        if nb is not None:
            horiz = abs((nb.x0 + nb.x1) / 2 - cx) >= abs((nb.y0 + nb.y1) / 2 - cy)
        same = (lambda o: o is not None and abs(((o.y0 + o.y1) / 2) - cy) < 0.5 * max(1, b.h)) if horiz else \
               (lambda o: o is not None and abs(((o.x0 + o.x1) / 2) - cx) < 0.5 * max(1, b.w))
        lo = hi = i
        while lo - 1 >= 0 and same(boxes[lo - 1]):
            lo -= 1
        while hi + 1 < len(boxes) and same(boxes[hi + 1]):
            hi += 1
        run = list(range(lo, hi + 1))
        inside = [boxes[j] for j in run if visible(boxes[j]) >= 0.5]
        if len(run) < 2 or not inside:
            continue
        u = Box.union(inside).expand(0.0, w, h)
        n = len(run)
        for k, j in enumerate(run):
            if horiz:
                out[j] = Box(u.x0 + round(u.w * k / n), u.y0, u.x0 + round(u.w * (k + 1) / n), u.y1)
            else:
                out[j] = Box(u.x0, u.y0 + round(u.h * k / n), u.x1, u.y0 + round(u.h * (k + 1) / n))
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
    selected = line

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
    left = leftover_lines(selected, ocr.lines, target, variants)
    if all(is_cjk(ch) for ch in target):
        left = [OCRLine(l.text, l.score, l.box, [c for c in l.chars if is_cjk(c.char)], l.orientation) for l in left]
    line = attach_unread(line, ocr.unread, [c.box for ln in ocr.lines for c in ln.chars], left)
    ops = align(target, line.text, variants.is_acceptable)
    boxes: list[Box | None] = [None] * len(target)
    for o in ops:
        if o.t_idx is not None and o.p_idx is not None:
            boxes[o.t_idx] = line.chars[o.p_idx].box
    estimated = [b is None for b in boxes]
    boxes = _estimate_missing_boxes(boxes, line.orientation)
    boxes = _fit_clipped_runs(boxes, estimated, image.shape[1], image.shape[0])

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
