"""型別防護：在每個帶權重的層執行前，把浮點輸入轉成該層權重的型別。

背景（2026-12-05，Mac mini、torch 2.15.0、macOS 27.0.1）：
Z-Image 在 MPS 上生成第 1 步就中止，訊息為
`MPSNDArrayMatrixMultiplication ... Destination NDArray and Accumulator NDArray cannot have different datatype`。
同一台機器上，fp16／bf16 的矩陣相乘、Linear、bmm、SDPA、addmm 單獨測試全部正常，
推測是模型內部有「fp32 輸入 × 半精度權重」的混合運算（例如管線沒有轉型的時間步）。
在 CPU 上這種混合運算會丟出 RuntimeError，在 MPS 上則直接讓程式中止。

做法：用 forward pre-hook 在層的入口統一轉型；第一次發生轉型的層會記錄下來，方便確認是哪一層。
GLYPHFIX_TRACE_DTYPE=1 時，每次呼叫都印出層名稱與輸入型別（程式中止前最後一行就是出問題的層）。
"""
from __future__ import annotations

import os
from typing import Any, Callable

GUARDED_TYPES = ("Linear", "Conv1d", "Conv2d", "Conv3d", "LayerNorm", "GroupNorm", "RMSNorm", "Embedding")


def install_dtype_guards(model: Any, prefix: str = "", log: Callable[[str], None] = print,
                         trace: bool | None = None) -> list[str]:
    """在 model 的子層裝上型別防護；回傳一個清單，之後會記錄「實際發生轉型」的層名稱。

    同一個模型重複呼叫不會重複安裝。Embedding 的輸入是整數索引，不會被轉型。
    """
    import torch

    if getattr(model, "_glyphfix_guarded", None) is not None:
        return model._glyphfix_guarded
    trace = (os.environ.get("GLYPHFIX_TRACE_DTYPE") == "1") if trace is None else trace
    casted: list[str] = []

    def make_hook(name: str):
        def hook(mod, args, kwargs):
            w = getattr(mod, "weight", None)
            if not isinstance(w, torch.Tensor) or not w.is_floating_point():
                return None
            target = w.dtype
            changed: list[str] = []

            def cast(a):
                if isinstance(a, torch.Tensor) and a.is_floating_point() and a.dtype != target:
                    changed.append(str(a.dtype).replace("torch.", ""))
                    return a.to(target)
                return a

            new_args = tuple(cast(a) for a in args)
            new_kwargs = {k: cast(v) for k, v in kwargs.items()}
            if trace:
                dts = [str(a.dtype).replace("torch.", "") for a in args if isinstance(a, torch.Tensor)]
                log(f"[dtype] {name}（{type(mod).__name__}，權重 {str(target).replace('torch.', '')}）輸入 {dts}")
            if changed and name not in casted:
                casted.append(name)
                log(f"[glyphfix] 型別防護：{name} 的輸入由 {changed[0]} 轉成 {str(target).replace('torch.', '')}")
            if not changed:
                return None
            return new_args, new_kwargs
        return hook

    n = 0
    for name, mod in model.named_modules():
        if type(mod).__name__ in GUARDED_TYPES:
            mod.register_forward_pre_hook(make_hook(prefix + name), with_kwargs=True)
            n += 1
    model._glyphfix_guarded = casted
    log(f"[glyphfix] 已在 {prefix.rstrip('.') or type(model).__name__} 的 {n} 個層裝上型別防護")
    return casted
