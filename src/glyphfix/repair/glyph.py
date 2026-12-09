"""字形模板：從目標文字產生模板，並提供「生成字 vs 模板」的筆畫比對。

比對方法（用於判定缺筆畫／假字）：
1. 將字框內影像二值化（Otsu），自動判斷文字極性（墨水通常是少數像素）。
2. 裁到墨水外接框，等比縮放置中到 N×N。模板用同樣步驟處理。
3. 以容許位移 tol 做膨脹，計算
   precision = 生成字墨水落在模板（膨脹後）內的比例
   recall    = 模板墨水被生成字（膨脹後）覆蓋的比例
   缺筆畫的特徵是 precision 高、recall 偏低（生成字是模板的子集）。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

NORM = 64


_FONT_WEIGHT: int | None = None


def set_font_weight(weight: int | None) -> None:
    """設定可變字型的字重（100–900）。None 表示用字型預設值。

    Noto Sans TC 可變字型的預設字重是 Thin（100），比多數生成圖的字細很多；
    模板太細會讓字形比對的精確率偏低，也讓貼入的字和相鄰字不協調。
    """
    global _FONT_WEIGHT
    if weight != _FONT_WEIGHT:
        _FONT_WEIGHT = weight
        _font.cache_clear()


@lru_cache(maxsize=256)
def _font(path: str, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(path, size)
    w = weight if weight is not None else _FONT_WEIGHT
    if w is not None:
        try:
            f.set_variation_by_axes([w])
        except Exception:  # 靜態字型沒有可變軸，維持原樣
            pass
    return f


def is_variable(path: str) -> bool:
    try:
        return bool(ImageFont.truetype(path, 16).get_variation_axes())
    except Exception:
        return False


def render_text(text: str, font_path: str, size: int, fg: int = 0, bg: int = 255,
                padding: int = 4, weight: int | None = None) -> Image.Image:
    """把文字渲染成灰階模板圖（水平書寫）。weight：指定字重（None 用 set_font_weight 的設定）。"""
    font = _font(font_path, size, weight)
    l, t, r, b = font.getbbox(text)
    img = Image.new("L", (r - l + 2 * padding, b - t + 2 * padding), bg)
    ImageDraw.Draw(img).text((padding - l, padding - t), text, font=font, fill=fg)
    return img


def render_glyph_in_box(text: str, font_path: str, box_w: int, box_h: int,
                        fill: float = 0.92, weight: int | None = None) -> Image.Image:
    """產生恰好放進 box_w×box_h 的字形模板（白底黑字，等比縮放置中）。

    這是「從目標文字產生字形模板」的核心函式，結果可直接作為：
    (a) 字形貼入重繪的素材；(b) ControlNet／AnyText 類模型的字形條件圖。
    fill：字形墨水外接框占 box 的比例（OCR 字框通常緊貼墨水，貼字時用 1.0）。
    """
    if box_w <= 0 or box_h <= 0:
        raise ValueError("box 尺寸必須為正")
    size = max(8, int(box_h * 0.9))
    tmpl = render_text(text, font_path, size, padding=0, weight=weight)
    scale = min(box_w / tmpl.width, box_h / tmpl.height) * fill
    nw, nh = max(1, int(tmpl.width * scale)), max(1, int(tmpl.height * scale))
    tmpl = tmpl.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("L", (box_w, box_h), 255)
    canvas.paste(tmpl, ((box_w - nw) // 2, (box_h - nh) // 2))
    return canvas


def render_vertical_in_box(text: str, font_path: str, box_w: int, box_h: int,
                           fill: float = 0.92, weight: int | None = None) -> Image.Image:
    """直書字串模板：把 box 沿高度等分成 len(text) 格，每格放一個字（白底黑字）。

    用於直書的整行修正（漏字、假字）：模型畫的字數比目標少時，整欄重新排版。
    2026-12-05 Colab 實測：「機車停車場」只畫了 4 格，逐字修正無法補出第 5 個字。
    """
    n = max(1, len(text))
    canvas = Image.new("L", (box_w, box_h), 255)
    for i, ch in enumerate(text):
        y0, y1 = round(box_h * i / n), round(box_h * (i + 1) / n)
        if y1 > y0:
            canvas.paste(render_glyph_in_box(ch, font_path, box_w, y1 - y0, fill, weight), (0, y0))
    return canvas


def stroke_width(mask: np.ndarray) -> float:
    """筆畫寬度（像素）：骨架上距離轉換值的中位數 × 2。墨水太少時回傳 0。"""
    m = np.asarray(mask).astype(np.uint8)
    if m.sum() < 20:
        return 0.0
    sk = _skeleton(m > 0)
    if sk.sum() < 5:
        return 0.0
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    return float(2 * np.median(dist[sk]))


# 只在預設字重（500）附近微調：本機 P 組實測，太細（200）讓「氤」被讀成「氮」，
# 太粗（900）讓高筆畫字的筆畫黏在一起
WEIGHTS = (400, 500, 600, 700, 800)


def match_weight(text: str, font_path: str, box_w: int, box_h: int, target_sw: float,
                 vertical: bool = False) -> int | None:
    """挑出讓模板筆畫寬度最接近 target_sw（相鄰字的筆畫寬度）的字重；無法判斷時回傳 None（用預設字重）。

    2026-12-09 v4 改進（看過結果後加入）：v3 一律用字重 500，相鄰字很粗（招牌黑體）或很細（手寫、霓虹燈管）時，
    貼上的字一眼就看得出來。只對可變字型有效。
    """
    if target_sw <= 0 or box_w < 8 or box_h < 8 or not is_variable(font_path):
        return None
    render = render_vertical_in_box if (vertical and len(text) > 1) else render_glyph_in_box
    best, best_d = None, None
    for w in WEIGHTS:
        t = np.asarray(render(text, font_path, box_w, box_h, fill=1.0, weight=w))
        sw = stroke_width(t < 128)
        if sw <= 0:
            continue
        d = abs(sw - target_sw)
        if best_d is None or d < best_d:
            best, best_d = w, d
    if best is not None and len(text) == 1:
        # 自我檢查：選定字重畫出的字，用本系統的字形比對（預設字重模板）不能被判成缺筆畫，否則用預設字重
        t = np.asarray(render_glyph_in_box(text, font_path, box_w, box_h, fill=1.0, weight=best))
        if compare_glyph(t, text, font_path).recall < 0.93:
            return None
    return best


def ink_mask(gray: np.ndarray) -> np.ndarray:
    """Otsu 二值化並回傳墨水（文字）為 True 的遮罩；墨水取像素較少的一側。"""
    g = np.asarray(gray)
    if g.ndim == 3:
        g = cv2.cvtColor(g[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g = g.astype(np.uint8)
    if g.max() == g.min():
        return np.zeros(g.shape, bool)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = th == 0
    return dark if dark.sum() <= (~dark).sum() else ~dark


def normalize_ink(mask: np.ndarray, n: int = NORM) -> np.ndarray:
    """裁到墨水外接框後等比縮放置中到 n×n。"""
    ys, xs = np.nonzero(mask)
    out = np.zeros((n, n), bool)
    if len(xs) == 0:
        return out
    crop = mask[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].astype(np.uint8) * 255
    h, w = crop.shape
    s = (n - 4) / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA) > 96
    y0, x0 = (n - nh) // 2, (n - nw) // 2
    out[y0: y0 + nh, x0: x0 + nw] = r
    return out


@dataclass
class GlyphMatch:
    precision: float
    recall: float
    ink_ratio: float

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 0.0 if p + r == 0 else 2 * p * r / (p + r)

    def to_dict(self) -> dict[str, float]:
        return {"precision": round(self.precision, 4), "recall": round(self.recall, 4),
                "f1": round(self.f1, 4), "ink_ratio": round(self.ink_ratio, 4)}


def _skeleton(mask: np.ndarray) -> np.ndarray:
    from skimage.morphology import skeletonize

    return skeletonize(mask)


def drop_specks(mask: np.ndarray) -> np.ndarray:
    """去掉遠離字本體的小墨點（面積 < 總墨水 1%，且在主要墨水外接框外擴 5% 之外）。

    2026-12-09 v4：「鬱金香花展」貼上正確的「鬱」後，字框帶到招牌左上角的釘子，
    正規化時外接框被拉大，召回率掉到 0.78 而被誤判成缺筆畫。字本身的點畫緊貼其他筆畫，不受影響。
    """
    m = np.asarray(mask).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 2:
        return mask.astype(bool)
    total = float(st[1:, cv2.CC_STAT_AREA].sum())
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.01 * total]
    if not big:
        return mask.astype(bool)
    x0 = min(st[i, 0] for i in big); y0 = min(st[i, 1] for i in big)
    x1 = max(st[i, 0] + st[i, 2] for i in big); y1 = max(st[i, 1] + st[i, 3] for i in big)
    pad = 0.05 * max(m.shape)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        inside = x + w >= x0 - pad and x <= x1 + pad and y + h >= y0 - pad and y <= y1 + pad
        keep[i] = a >= 0.01 * total or inside
    return keep[lab]


def compare_glyph(crop: np.ndarray, target_char: str, font_path: str, tol: int = 2) -> GlyphMatch:
    """比對字框影像與目標字模板。

    兩邊都先骨架化（筆畫細化成 1 像素寬）再比對，讓結果不受筆畫粗細影響：
    生成圖的字重和模板字重通常不同，直接比墨水會把「比較粗」誤判成「不一樣」。
    precision = 生成字骨架落在模板骨架附近（tol 像素內）的比例；recall 反之。
    """
    ink = ink_mask(crop)
    ink_ratio = float(ink.mean()) if ink.size else 0.0
    a = normalize_ink(drop_specks(ink) if ink.size else ink)
    tmpl = np.asarray(render_glyph_in_box(target_char, font_path, NORM * 2, NORM * 2))
    b = normalize_ink(ink_mask(tmpl))
    if a.sum() == 0 or b.sum() == 0:
        return GlyphMatch(0.0, 0.0, ink_ratio)
    a_s, b_s = _skeleton(a), _skeleton(b)
    if a_s.sum() == 0 or b_s.sum() == 0:
        return GlyphMatch(0.0, 0.0, ink_ratio)
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    a_d = cv2.dilate(a_s.astype(np.uint8), k) > 0
    b_d = cv2.dilate(b_s.astype(np.uint8), k) > 0
    precision = float((a_s & b_d).sum() / a_s.sum())
    recall = float((b_s & a_d).sum() / b_s.sum())
    return GlyphMatch(precision, recall, ink_ratio)
