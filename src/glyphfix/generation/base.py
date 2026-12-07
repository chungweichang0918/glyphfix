"""圖像生成的可替換介面。

- FileGenerator：讀取既有圖片（例如手動用網頁介面生成、或雲端批次跑完下載回來的圖）。
- SyntheticGenerator：以程式合成「招牌場景 + 刻意注入錯誤的文字」，附逐字真值。
  用途只限於驗證後段流程（偵測、分類、遮罩、重繪、評分）；
  它的錯誤分佈與真實生成模型不同，**不能**拿來代表 A/B/C/D 組的實驗結果。
- 擴散模型的生成器在 glyphfix.generation.zimage（ZImageBackend／ZImageGenerator）。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from glyphfix.classification.variants import to_simplified_char
from glyphfix.repair.glyph import render_glyph_in_box
from glyphfix.types import Box, ErrorType


@dataclass
class Generated:
    image: np.ndarray                      # RGB uint8
    meta: dict[str, Any] = field(default_factory=dict)


class Generator(Protocol):
    name: str

    def generate(self, record: dict[str, Any], seed: int) -> Generated: ...


class FileGenerator:
    name = "file"

    def __init__(self, directory: str | Path, pattern: str = "{id}_s{seed}.png"):
        self.dir = Path(directory)
        self.pattern = pattern

    def generate(self, record: dict[str, Any], seed: int) -> Generated:
        p = self.dir / self.pattern.format(id=record["id"], seed=seed)
        if not p.exists():
            raise FileNotFoundError(f"找不到預先準備的圖片：{p}")
        return Generated(np.asarray(Image.open(p).convert("RGB")), {"source": str(p)})


# 合成錯字用的「形近字」表（作者自訂，用於製造測試樣本，不代表模型真實錯誤分佈）
SIMILAR = {"投": "授", "未": "末", "己": "已", "衛": "衡", "濱": "賓", "館": "棺", "書": "晝",
           "鳳": "風", "藥": "樂", "鹽": "監", "歡": "觀", "電": "雷", "機": "幾", "讀": "續"}
FILLER = "日月木水火土田口目"


def _glyph_ink(ch: str, font: str, s: int) -> np.ndarray:
    return np.asarray(render_glyph_in_box(ch, font, s, s)) < 128


def _drop_component(ink: np.ndarray, rng: random.Random, pick: str | None = None) -> np.ndarray:
    """移除一個筆畫連通塊（面積占 4%–35%），模擬缺筆畫；找不到時擦掉一段水平帶。

    pick="largest" 時固定移除候選中最大的一塊（單元測試用：隨機挑到很小的塊時，
    缺損可能小於分類門檻，結果會隨字型算繪版本而不同；2026-12-05 在 Colab 上遇到）。
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    total = ink.sum()
    cands = [i for i in range(1, n) if 0.04 * total <= stats[i, cv2.CC_STAT_AREA] <= 0.35 * total]
    out = ink.copy()
    if cands:
        k = rng.choice(cands)
        if pick == "largest":
            k = max(cands, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        out[lab == k] = False
        return out
    ys = np.nonzero(ink.any(1))[0]
    y0 = int(ys.min() + (ys.max() - ys.min()) * rng.uniform(0.3, 0.6))
    out[y0:y0 + max(3, (ys.max() - ys.min()) // 6), :] = False
    return out


def _fake(ch: str, font: str, s: int, rng: random.Random) -> np.ndarray:
    """左半取目標字、右半取另一個字，拼出不存在的字形，模擬假字。"""
    a = _glyph_ink(ch, font, s)
    b = _glyph_ink(rng.choice("永東國語說話鳥馬"), font, s)
    out = a.copy()
    out[:, s // 2:] = b[:, s // 2:]
    return out


class SyntheticGenerator:
    name = "synthetic"

    def __init__(self, font_tc: str, font_sc: str, cell: int = 84, size: tuple[int, int] = (768, 512)):
        self.font_tc, self.font_sc, self.cell, self.size = font_tc, font_sc, cell, size

    def _background(self, rng: random.Random) -> Image.Image:
        w, h = self.size
        c0 = np.array([rng.randint(60, 200) for _ in range(3)], np.float32)
        c1 = np.array([rng.randint(60, 200) for _ in range(3)], np.float32)
        t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        grad = c0 * (1 - t) + c1 * t
        arr = np.broadcast_to(grad, (h, w, 3)).copy()
        nrng = np.random.default_rng(rng.randint(0, 2**31))
        arr += nrng.normal(0, 8, arr.shape)
        img = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
        d = ImageDraw.Draw(img)
        for _ in range(6):  # 背景雜物：增加遮罩外 SSIM 的鑑別度
            x, y = rng.randint(0, w), rng.randint(0, h)
            r = rng.randint(15, 60)
            d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(rng.randint(0, 255) for _ in range(3)))
        return img.filter(ImageFilter.GaussianBlur(1.2))

    def render(self, text: str, injected: list[dict[str, Any]], seed: int) -> Generated:
        rng = random.Random(seed)
        img = self._background(rng)
        w, h = self.size
        n, s = len(text), self.cell
        gap = int(s * 0.08)
        tw = n * s + (n - 1) * gap
        if tw > w - 60:
            raise ValueError(f"文字過長：{text}")
        bx0, by0 = (w - tw) // 2, (h - s) // 2
        dark_board = rng.random() < 0.5
        board = (35, 60, 50) if dark_board else (238, 232, 215)
        ink_col = np.array((245, 240, 220) if dark_board else (30, 30, 35), np.float32)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([bx0 - 30, by0 - 26, bx0 + tw + 30, by0 + s + 26], radius=14,
                            fill=board, outline=(90, 70, 50), width=5)
        arr = np.asarray(img).astype(np.float32)
        spec = {d_["index"]: d_ for d_ in injected}
        boxes, rendered = [], []
        for i, ch in enumerate(text):
            x0 = bx0 + i * (s + gap)
            box = Box(x0, by0, x0 + s, by0 + s)
            boxes.append(box)
            et = spec.get(i, {}).get("type")
            r_ch = ch
            if et == ErrorType.ST_MIXED.value:
                r_ch = to_simplified_char(ch)
                ink = _glyph_ink(r_ch, self.font_sc, s)
            elif et == ErrorType.MISSING_STROKE.value:
                ink = _drop_component(_glyph_ink(ch, self.font_tc, s), rng, spec[i].get("pick"))
                r_ch = f"{ch}(缺筆)"
            elif et == ErrorType.WRONG_CHAR.value:
                r_ch = SIMILAR.get(ch) or rng.choice([c for c in FILLER if c != ch])
                ink = _glyph_ink(r_ch, self.font_tc, s)
            elif et == ErrorType.FAKE_CHAR.value:
                ink = _fake(ch, self.font_tc, s, rng)
                r_ch = f"{ch}(假字)"
            else:
                ink = _glyph_ink(ch, self.font_tc, s)
            rendered.append(r_ch)
            a = cv2.GaussianBlur(ink.astype(np.float32), (3, 3), 0)[..., None]
            arr[box.y0:box.y1, box.x0:box.x1] = arr[box.y0:box.y1, box.x0:box.x1] * (1 - a) + ink_col * a
        meta = {"target": text, "seed": seed, "char_boxes": [b.to_list() for b in boxes],
                "injected": injected, "rendered": rendered, "generator": self.name}
        return Generated(arr.round().clip(0, 255).astype(np.uint8), meta)

    def generate(self, record: dict[str, Any], seed: int) -> Generated:
        return self.render(record["target_text"], record.get("_inject", []), seed)
