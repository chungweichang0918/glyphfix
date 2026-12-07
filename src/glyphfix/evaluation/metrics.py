"""評估指標：CER、簡繁混淆率（STCR）、遮罩外 SSIM／LPIPS。

公式（與 docs/proposal.md 第 14 節一致）：

- CER = (S + D + I) / N，N 為目標字數。可能大於 1（OCR 多出很多字時）。
- STCR（簡繁混淆率）：
    分母 = 目標文字中「有不同簡化形」的字元位置數（可混淆位置，C）
    分子 = 這些位置中，對齊到的 OCR 字元恰為該字簡化形的數目
    STCR = 分子 / 分母；分母為 0 時回傳 None（該樣本不納入平均）
  語料層級用 micro 平均：Σ分子 / Σ分母。
- 遮罩外 SSIM：只在遮罩外像素計算 SSIM 平均，量化局部重繪對背景的影響。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from glyphfix.classification.variants import VariantTable
from glyphfix.evaluation.alignment import align


def cer(target: str, pred: str, variants: VariantTable | None = None) -> float:
    if len(target) == 0:
        raise ValueError("目標文字不可為空")
    eq = variants.is_acceptable if variants else None
    errors = sum(1 for o in align(target, pred, eq) if o.op != "match")
    return errors / len(target)


@dataclass
class STCount:
    confused: int      # 寫成簡化字的位置數
    confusable: int    # 可混淆位置數

    @property
    def rate(self) -> float | None:
        return None if self.confusable == 0 else self.confused / self.confusable


def st_confusion_count(target: str, pred: str, variants: VariantTable) -> STCount:
    confusable = sum(1 for ch in target if variants.is_confusable(ch))
    confused = 0
    for o in align(target, pred, variants.is_acceptable):
        if o.op == "sub" and o.t_char is not None and o.p_char is not None:
            if variants.is_st_confusion(o.t_char, o.p_char):
                confused += 1
    return STCount(confused, confusable)


def st_confusion_rate(target: str, pred: str, variants: VariantTable) -> float | None:
    return st_confusion_count(target, pred, variants).rate


def corpus_st_confusion_rate(pairs: Iterable[tuple[str, str]], variants: VariantTable) -> float | None:
    num = den = 0
    for t, p in pairs:
        c = st_confusion_count(t, p, variants)
        num += c.confused
        den += c.confusable
    return None if den == 0 else num / den


def corpus_cer(pairs: Sequence[tuple[str, str]], variants: VariantTable | None = None) -> float:
    """語料層級 CER（micro）：Σ編輯數 / Σ目標字數。"""
    eq = variants.is_acceptable if variants else None
    errs = n = 0
    for t, p in pairs:
        errs += sum(1 for o in align(t, p, eq) if o.op != "match")
        n += len(t)
    if n == 0:
        raise ValueError("語料為空")
    return errs / n


def _to_gray(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a[..., :3] @ np.array([0.299, 0.587, 0.114])
    return a


def ssim_outside_mask(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> float:
    """mask 為 True/非零代表被重繪區域；只對遮罩外像素平均 SSIM 圖。

    遮罩外沒有像素時回傳 1.0。
    """
    from skimage.metrics import structural_similarity

    a, b = _to_gray(before), _to_gray(after)
    if a.shape != b.shape:
        raise ValueError(f"影像尺寸不一致：{a.shape} vs {b.shape}")
    m = np.asarray(mask).astype(bool)
    if m.shape != a.shape:
        raise ValueError(f"遮罩尺寸不一致：{m.shape} vs {a.shape}")
    _, smap = structural_similarity(a, b, data_range=255.0, full=True)
    outside = ~m
    if not outside.any():
        return 1.0
    return float(smap[outside].mean())


def lpips_outside_mask(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> float | None:
    """遮罩外 LPIPS：把遮罩內像素以 before 填回 after，再算整張 LPIPS。

    需要安裝選用依賴 `pip install -e .[lpips]`（會下載 PyTorch 與骨幹權重）。
    未安裝時回傳 None，由呼叫端記錄「未評估」。原型階段未執行此函式。
    """
    try:
        import lpips  # type: ignore
        import torch  # type: ignore
    except ImportError:
        return None
    m = np.asarray(mask).astype(bool)
    a = np.asarray(before, dtype=np.float32)[..., :3]
    b = np.asarray(after, dtype=np.float32)[..., :3].copy()
    b[m] = a[m]

    def to_t(x: np.ndarray):
        return torch.from_numpy(x / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)

    global _LPIPS_NET
    if _LPIPS_NET is None:
        _LPIPS_NET = lpips.LPIPS(net="alex", verbose=False)
    with torch.no_grad():
        return float(_LPIPS_NET(to_t(a), to_t(b)).item())


_LPIPS_NET = None
