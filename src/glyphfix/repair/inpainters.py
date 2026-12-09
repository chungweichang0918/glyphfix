"""局部重繪器的可替換介面。

- GlyphPasteInpainter（原型實際使用，免 GPU）：
  在遮罩內擦除原字（OpenCV Telea inpaint）→ 依參考範圍估計文字色 → 貼入字形模板 → 以羽化遮罩混合。
  這是非生成式的基準方法，能證明「遮罩 → 字形 → 局部替換 → 重新評分」的流程可運作，
  但無法還原透視、材質與光影，正式實驗需換成擴散模型。
- DiffusionInpainter（在 Colab／Mac 的 GPU 上執行）：
  先用 GlyphPasteInpainter 產生「字形已貼入」的初始圖，再交給 Z-Image inpainting，
  用 strength（= 計畫的 denoise）控制改動幅度，讓字形融入場景；遮罩外強制保留原圖。
"""
from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

from glyphfix.repair.glyph import (ink_mask, match_weight, render_glyph_in_box, render_vertical_in_box,
                                   stroke_width)
from glyphfix.repair.mask import boxes_to_mask
from glyphfix.types import Box, RepairPlan


class Inpainter(Protocol):
    name: str

    def inpaint(self, image: np.ndarray, plans: list[RepairPlan], prompt: str = "",
                seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """回傳（新影像 RGB uint8, 二值遮罩 bool：True=被允許改動的區域）。"""
        ...


def _colors(image: np.ndarray, box: Box) -> tuple[np.ndarray, np.ndarray]:
    """估計參考範圍內的文字色與背景色（取中位數）。"""
    h, w = image.shape[:2]
    b = box.expand(0.0, w, h)
    crop = image[b.y0:b.y1, b.x0:b.x1, :3]
    ink = ink_mask(crop)
    if ink.sum() < 5 or (~ink).sum() < 5:
        return np.array([0, 0, 0], np.float32), np.median(crop.reshape(-1, 3), 0).astype(np.float32)
    return np.median(crop[ink], 0).astype(np.float32), np.median(crop[~ink], 0).astype(np.float32)


def glyph_target_box(p: RepairPlan) -> Box:
    """字形實際要畫進去的範圍：與相鄰字對齊。

    - 橫書：寬取該字框、高取整行（新字與相鄰字等高）；
    - 直書：高取該字框、寬取整欄；
    - 多行：只用該字框（整體範圍跨好幾行，拿來對齊會把字放大、放錯位置）。
    2026-12-05 Colab 實測：舊版一律「高取整行」，直書時整欄的高度讓字被畫到欄的正中央（「迎」疊在「光」上）。
    """
    g, ref = p.glyph_box, p.ref_box
    if ref is None or p.layout == "multi":
        return g
    if p.layout == "v":
        return Box(ref.x0, g.y0, ref.x1, g.y1)
    return Box(g.x0, ref.y0, g.x1, ref.y1)


def reference_stroke(image: np.ndarray, ref: Box | None, exclude: Box) -> float:
    """相鄰字的筆畫寬度（像素）：參考範圍（整行）去掉要修正的字框後量測；剩下的墨水太少就用整個參考範圍。

    量到的寬度超過字框短邊 30% 時視為不可靠（二值化把背景當成墨水），回傳 0（用預設字重）。
    """
    if ref is None:
        return 0.0
    h, w = image.shape[:2]
    r = ref.expand(0.0, w, h)
    if r.w < 4 or r.h < 4:
        return 0.0
    ink = ink_mask(image[r.y0:r.y1, r.x0:r.x1])
    rest = ink.copy()
    rest[max(0, exclude.y0 - r.y0):max(0, exclude.y1 - r.y0), max(0, exclude.x0 - r.x0):max(0, exclude.x1 - r.x0)] = False
    sw = stroke_width(rest if rest.sum() >= 0.3 * ink.sum() and rest.sum() >= 50 else ink)
    return sw if sw <= 0.3 * min(exclude.w, exclude.h) else 0.0


class GlyphPasteInpainter:
    name = "glyph_paste"

    def __init__(self, font_path: str, feather_px: int = 3, match_stroke: bool = True):
        self.font_path = font_path
        self.feather_px = feather_px
        self.match_stroke = match_stroke      # v4：依相鄰字的筆畫粗細挑字重
        self.last_weights: list[int | None] = []

    def inpaint(self, image: np.ndarray, plans: list[RepairPlan], prompt: str = "",
                seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        img = np.asarray(image)[..., :3].astype(np.uint8).copy()
        h, w = img.shape[:2]
        allowed = np.zeros((h, w), bool)
        src = img.copy()     # 量測相鄰字筆畫用原圖（前面的計畫可能已改動）
        self.last_weights = []
        for p in plans:
            mb = p.mask_box
            if p.glyph_box.expand(0.0, w, h).w <= 0 or p.glyph_box.expand(0.0, w, h).h <= 0:
                continue   # 字框完全在畫面外：無從修正（build_plans 已先排除，這裡是保險）
            allowed[mb.y0:mb.y1, mb.x0:mb.x1] = True
            fg, _bg = _colors(img, p.ref_box or p.glyph_box)

            # 1) 擦除：只擦「原字框（略外擴）」內的墨水，避免把招牌邊框等背景線條當成文字擦掉
            eb = p.glyph_box.expand(0.08, w, h)
            region = img[eb.y0:eb.y1, eb.x0:eb.x1]
            ink = ink_mask(region).astype(np.uint8)
            ink = cv2.dilate(ink, np.ones((3, 3), np.uint8), iterations=2)
            full = np.zeros((h, w), np.uint8)
            full[eb.y0:eb.y1, eb.x0:eb.x1] = ink
            full[~allowed] = 0
            erased = cv2.inpaint(img, full * 255, 5, cv2.INPAINT_TELEA)

            # 2) 貼入字形模板（多字錯誤 glyph_text 為空 → 只擦除）
            out = erased.astype(np.float32)
            if p.glyph_text:
                gb = glyph_target_box(p).expand(0.0, w, h)
                vertical = p.layout == "v" and len(p.glyph_text) > 1
                weight = None
                if self.match_stroke:
                    weight = match_weight(p.glyph_text, self.font_path, gb.w, gb.h,
                                          reference_stroke(src, p.ref_box, p.glyph_box), vertical)
                self.last_weights.append(weight)
                render = render_vertical_in_box if vertical else render_glyph_in_box
                tmpl = np.asarray(render(p.glyph_text, self.font_path, gb.w, gb.h, fill=1.0, weight=weight), np.float32)
                alpha = (255.0 - tmpl) / 255.0
                patch = out[gb.y0:gb.y1, gb.x0:gb.x1]
                out[gb.y0:gb.y1, gb.x0:gb.x1] = patch * (1 - alpha[..., None]) + fg[None, None, :] * alpha[..., None]

            # 3) 羽化混合：只在遮罩內混合，遮罩外保證不變
            soft = boxes_to_mask((w, h), [mb], 0.0, self.feather_px)[..., None]
            img = (img.astype(np.float32) * (1 - soft) + out * soft).round().clip(0, 255).astype(np.uint8)
        return img, allowed


class DiffusionInpainter:
    """擴散模型局部重繪：先貼入字形當骨架，再用 Z-Image inpainting 讓字融入場景。

    - plan.denoise → inpainting 的 strength：低則保留貼入的字形骨架，高則融合較自然但字形可能走樣。
    - paste=False 對應消融實驗「D − glyph」：不貼字形，只靠文字提示重繪。
    - 多字（只擦除）計畫沒有字形可貼，直接交給模型重繪背景。
    後端由 glyphfix.generation.zimage.ZImageBackend 提供，生成與重繪共用同一份權重。
    """

    name = "zimage_inpaint"

    def __init__(self, backend, font_path: str, paste: bool = True):
        self.backend = backend
        self.paste = GlyphPasteInpainter(font_path) if paste else None
        if not paste:
            self.name = "zimage_inpaint_noglyph"

    def inpaint(self, image: np.ndarray, plans: list[RepairPlan], prompt: str = "",
                seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        img = np.asarray(image)[..., :3].astype(np.uint8)
        h, w = img.shape[:2]
        allowed = np.zeros((h, w), bool)
        for p in plans:
            mb = p.mask_box
            allowed[mb.y0:mb.y1, mb.x0:mb.x1] = True
        init = self.paste.inpaint(img, plans)[0] if self.paste is not None else img
        strength = max(p.denoise for p in plans)
        out = self.backend.inpaint(init, allowed, prompt, strength, seed)
        out = np.asarray(out)[..., :3].astype(np.uint8).copy()
        out[~allowed] = img[~allowed]   # 強制遮罩外不變（VAE 重建誤差也排除）
        return out, allowed
