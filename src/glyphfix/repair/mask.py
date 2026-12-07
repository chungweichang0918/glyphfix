"""由文字框產生重繪遮罩。"""
from __future__ import annotations

import cv2
import numpy as np

from glyphfix.types import Box


def boxes_to_mask(size: tuple[int, int], boxes: list[Box], dilation: float = 0.0,
                  feather_px: int = 0) -> np.ndarray:
    """size=(width, height)。回傳 float32 遮罩，1 = 重繪、0 = 保留。

    dilation：依每個框的邊長比例外擴（處理字框偵測誤差與筆畫外溢）。
    feather_px：邊緣羽化寬度，>0 時遮罩邊界為 0–1 漸層，避免貼圖接縫。
    羽化只向遮罩內側進行，保證遮罩外像素完全不被改動。
    """
    w, h = size
    m = np.zeros((h, w), np.uint8)
    for b in boxes:
        e = b.expand(dilation, w, h)
        if e.w > 0 and e.h > 0:
            m[e.y0:e.y1, e.x0:e.x1] = 1
    if feather_px <= 0:
        return m.astype(np.float32)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    return np.clip(dist / float(feather_px), 0.0, 1.0).astype(np.float32)


def mask_area_ratio(mask: np.ndarray) -> float:
    return float((np.asarray(mask) > 0).mean())
