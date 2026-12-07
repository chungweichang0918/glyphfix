"""Z-Image 後端：生成與局部重繪共用同一份權重。

裝置與模型的預設值（可用環境變數覆寫，見 .env.example）：
- CUDA（Colab T4，約 15 GB VRAM、12 GB RAM）：`unsloth/Z-Image-Turbo-unsloth-bnb-4bit`
  （4-bit 量化，6.82 GB，Apache-2.0）。原版 `Tongyi-MAI/Z-Image-Turbo` 共 32.9 GB，放不進免費 Colab。
- MPS（Apple Silicon，例如 Mac mini）：bitsandbytes 不支援 MPS，所以用原版權重；需要足夠的統一記憶體。
- 亂數一律用 CPU 的 torch.Generator，讓同一個種子在 Colab 與 Mac 上盡量一致。

省記憶體模式（low_mem，Mac 預設開啟）：
- 24 GB 的 Mac 同時載入去噪模型、文字編碼器（Qwen3）與 VAE 時，實測 MPS 記憶體用到 30 GB 上限而失敗（2026-12-05）。
- diffusers 0.43 的 Z-Image 管線接受預先算好的 `prompt_embeds`（每個提示一個張量的 list）；
  只要不傳 `prompt`、且不使用 CFG（或另外傳入 negative_prompt_embeds），就完全不會呼叫文字編碼器。
- 因此分兩階段：只載入文字編碼器把提示轉成向量並快取 → 釋放 → 只載入去噪模型與 VAE 來生成／重繪。
  遇到沒有快取的提示時，會自動卸下去噪模型、載入文字編碼器、算完再換回（較慢），
  所以實驗腳本會在每個步驟開始前，先用 precompute() 一次算好所有提示。

本模組在撰寫時無法於本機 GPU 實測（本機 VRAM 6 GB、未安裝 PyTorch），
因此以「可注入假管線」的方式做單元測試，真實管線由 Colab 筆記本的 selfcheck 驗證。
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image

from glyphfix.types import Box

QUANT_MODEL = "unsloth/Z-Image-Turbo-unsloth-bnb-4bit"
FULL_MODEL = "Tongyi-MAI/Z-Image-Turbo"


def detect_device() -> str:
    env = os.environ.get("GLYPHFIX_DEVICE")
    if env:
        return env
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class ZImageSettings:
    model_id: str | None = None
    device: str | None = None
    dtype: str | None = None          # bf16 | fp16 | fp32
    steps: int = 9                    # 模型卡範例：9 步（8 次網路前向）
    guidance: float = 0.0             # Turbo 官方範例不使用 CFG
    size: int = 1024
    inpaint_steps: int = 9
    crop_inpaint: bool = True         # 只裁切遮罩附近放大後重繪，讓小字有更多潛空間解析度
    crop_long_side: int = 768
    cpu_offload: bool = False
    low_mem: bool | None = None       # None：Mac（MPS）預設開啟，其餘預設關閉
    embed_cache: str | None = None    # 文字向量的硬碟快取資料夾（None 表示只放記憶體）

    def resolved(self) -> "ZImageSettings":
        dev = self.device or detect_device()
        model = self.model_id or os.environ.get("GLYPHFIX_GEN_MODEL") or (QUANT_MODEL if dev == "cuda" else FULL_MODEL)
        dtype = self.dtype or os.environ.get("GLYPHFIX_DTYPE") or "bf16"
        # 記憶體吃緊時（例如 24 GB 的 Mac）可用 GLYPHFIX_SIZE=768 降低生成解析度；重繪的裁切尺寸同步不超過它
        size = int(os.environ.get("GLYPHFIX_SIZE") or self.size)
        crop = min(self.crop_long_side, size)
        env_low = os.environ.get("GLYPHFIX_LOW_MEM")
        low = self.low_mem if self.low_mem is not None else (env_low == "1" if env_low else dev == "mps")
        cache = self.embed_cache or os.environ.get("GLYPHFIX_EMBED_CACHE") or (
            os.path.join(os.path.expanduser("~"), ".cache", "glyphfix", "embeds") if low else None)
        return ZImageSettings(model, dev, dtype, self.steps, self.guidance, size, self.inpaint_steps,
                              self.crop_inpaint, crop,
                              self.cpu_offload or os.environ.get("GLYPHFIX_CPU_OFFLOAD") == "1", low, cache)


def _round16(x: float) -> int:
    return max(256, int(round(x / 16.0)) * 16)


def crop_region(mask: np.ndarray, min_aspect: float = 0.5, pad: float = 0.35) -> Box:
    """由遮罩決定要裁切的範圍：遮罩外接框四周加上 pad 倍的脈絡，短邊至少是長邊的 min_aspect 倍。"""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return Box(0, 0, w, h)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    p = int(max(x1 - x0, y1 - y0) * pad) + 8
    x0, x1, y0, y1 = x0 - p, x1 + p, y0 - p, y1 + p
    bw, bh = x1 - x0, y1 - y0
    if bh < bw * min_aspect:
        d = int((bw * min_aspect - bh) / 2) + 1
        y0, y1 = y0 - d, y1 + d
    if bw < bh * min_aspect:
        d = int((bh * min_aspect - bw) / 2) + 1
        x0, x1 = x0 - d, x1 + d
    return Box(max(0, x0), max(0, y0), min(w, x1), min(h, y1))


@dataclass
class ZImageBackend:
    settings: ZImageSettings = field(default_factory=ZImageSettings)
    pipe: Any = None            # 可注入假管線做測試
    inpaint_pipe: Any = None
    calls: int = 0
    seconds: float = 0.0
    _base_shift: float | None = None
    text_pipe: Any = None       # 只含文字編碼器的管線（省記憶體模式），可注入假物件
    embeds: dict = field(default_factory=dict)   # 提示 → 文字向量
    encode_loads: int = 0       # 載入文字編碼器的次數（供測試與紀錄）
    dtype_report: dict = field(default_factory=dict)   # 去噪模型參數的型別分佈（轉型前後）

    name = "zimage"

    # ---------- 載入 ----------
    def _torch_dtype(self):
        import torch

        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[self.settings.dtype]

    def load(self) -> "ZImageBackend":
        """解析設定；一般模式會立刻載入完整管線，省記憶體模式則等到需要時才載入。"""
        if self.settings.device is None or self.settings.dtype is None:
            self.settings = self.settings.resolved()
        if not self.settings.low_mem:
            self._ensure_diffusion()
        return self

    def _load_diffusion_pipes(self):
        """回傳（生成管線, 重繪管線）。省記憶體模式不載入文字編碼器與 tokenizer。"""
        from diffusers import DiffusionPipeline, ZImageInpaintPipeline

        s = self.settings
        kw = {"text_encoder": None, "tokenizer": None} if s.low_mem else {}
        pipe = DiffusionPipeline.from_pretrained(s.model_id, torch_dtype=self._torch_dtype(), **kw)
        if s.cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(s.device)
        # 不要用不帶型別的 from_pipe(pipe)：diffusers 0.43 的 from_pipe 在沒有指定 dtype 時，
        # 會無條件執行 new_pipeline.to(dtype=torch.float32)（pipeline_utils.py），而元件是兩條管線共用的，
        # 結果 VAE 變成 bf16／fp32 混合，重繪時 VAE 編碼丟出
        # 「Input type (c10::BFloat16) and bias type (float) should be the same」（2026-12-05 Colab T4 實測）。
        # 直接用同一組元件建構重繪管線，不做任何轉型。
        try:
            inpaint = ZImageInpaintPipeline(**pipe.components)
        except TypeError:
            inpaint = ZImageInpaintPipeline.from_pipe(pipe, torch_dtype=self._torch_dtype())
        self._unify_vae(pipe)
        return pipe, inpaint

    def _unify_vae(self, pipe) -> None:
        """VAE 參數若混了不同型別（例如被其他程式轉過型），統一成設定的型別，並記錄轉型前後的分佈。"""
        vae = getattr(pipe, "vae", None)
        if vae is None or not hasattr(vae, "parameters"):
            return
        before = self._param_dtypes(vae)
        self.dtype_report["vae"] = before
        if len(before) > 1:
            vae.to(self._torch_dtype())
            self.dtype_report["vae_after"] = self._param_dtypes(vae)
            print(f"[glyphfix] VAE 參數型別不一致 {before}，已統一為 {self.settings.dtype}", flush=True)

    def _load_text_pipe(self):
        """只載入文字編碼器與 tokenizer，借用 ZImagePipeline.encode_prompt 的編碼邏輯（與正式流程一致）。"""
        from diffusers import ZImagePipeline

        s = self.settings
        try:
            from transformers import AutoTokenizer, Qwen3Model

            te = Qwen3Model.from_pretrained(s.model_id, subfolder="text_encoder", torch_dtype=self._torch_dtype())
            tok = AutoTokenizer.from_pretrained(s.model_id, subfolder="tokenizer")
            te.to(s.device)
            return ZImagePipeline(scheduler=None, vae=None, text_encoder=te, tokenizer=tok, transformer=None)
        except TypeError:
            # 建構子參數名稱與預期不同時，改用 from_pretrained 並略過大型元件
            pipe = ZImagePipeline.from_pretrained(s.model_id, transformer=None, vae=None,
                                                  torch_dtype=self._torch_dtype())
            pipe.text_encoder.to(s.device)
            return pipe

    def _ensure_diffusion(self) -> None:
        if self.pipe is None or self.inpaint_pipe is None:
            self.pipe, self.inpaint_pipe = self._load_diffusion_pipes()
            self._base_shift = float(self.pipe.scheduler.config.get("shift", 3.0))
            self._unify_dtype(self.pipe)
            self._guard(self.pipe)

    @staticmethod
    def _param_dtypes(model) -> dict[str, float]:
        """各型別的參數量（單位：十億個參數）。"""
        from collections import Counter

        c: Counter = Counter()
        for prm in model.parameters():
            c[str(prm.dtype).replace("torch.", "")] += prm.numel()
        return {k: round(v / 1e9, 3) for k, v in sorted(c.items())}

    def _unify_dtype(self, pipe) -> None:
        """把去噪模型的參數統一轉成設定的型別。

        2026-12-05 Mac 實測：指定 fp16 載入後，去噪模型仍有部分層是 fp32（例如 adaLN_modulation、
        第 22 層之後的部分 Linear），MPS 記憶體用到 29.46 GB 而吃到 swap，生成一張 181 秒。
        統一型別可減少記憶體與混合型別運算。MPS 預設開啟；GLYPHFIX_UNIFY_DTYPE=0 關閉、=1 在其他裝置強制開啟。
        """
        tr = getattr(pipe, "transformer", None)
        if tr is None or not hasattr(tr, "parameters"):
            return
        flag = os.environ.get("GLYPHFIX_UNIFY_DTYPE")
        on = (flag == "1") if flag else self.settings.device == "mps"
        before = self._param_dtypes(tr)
        self.dtype_report["transformer_before"] = before
        target = str(self._torch_dtype()).replace("torch.", "")
        if on and set(before) != {target}:
            tr.to(self._torch_dtype())
            after = self._param_dtypes(tr)
            self.dtype_report["transformer_after"] = after
            print(f"[glyphfix] 去噪模型參數型別（十億個）：轉型前 {before} → 轉型後 {after}", flush=True)
            self._free()
        else:
            print(f"[glyphfix] 去噪模型參數型別（十億個）：{before}", flush=True)

    def _guard(self, pipe) -> None:
        """MPS 上裝型別防護（見 dtype_guard.py）；GLYPHFIX_DTYPE_GUARD=0 可關閉，=1 可在其他裝置強制開啟。"""
        flag = os.environ.get("GLYPHFIX_DTYPE_GUARD")
        on = (flag == "1") if flag else self.settings.device == "mps"
        if not on:
            return
        from glyphfix.generation.dtype_guard import install_dtype_guards

        for comp in ("transformer", "vae"):
            m = getattr(pipe, comp, None)
            if m is not None and hasattr(m, "named_modules"):
                install_dtype_guards(m, prefix=f"{comp}.")

    def _free(self) -> None:
        import gc

        gc.collect()
        try:
            import torch

            if self.settings.device == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()
            elif self.settings.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # ---------- 文字向量（省記憶體模式） ----------
    def _cache_path(self, prompt: str):
        import hashlib

        if not self.settings.embed_cache:
            return None
        h = hashlib.sha1(f"{self.settings.model_id}|{self.settings.dtype}|{prompt}".encode("utf-8")).hexdigest()
        return os.path.join(self.settings.embed_cache, f"{h}.pt")

    def _load_cached(self, prompt: str) -> bool:
        if prompt in self.embeds:
            return True
        path = self._cache_path(prompt)
        if path and os.path.exists(path):
            import torch

            self.embeds[prompt] = torch.load(path, map_location="cpu")
            return True
        return False

    def precompute(self, prompts, negative: bool = False) -> int:
        """一次算好所有提示的文字向量。只在省記憶體模式有作用；回傳這次新算的數量。"""
        self.load()
        if not self.settings.low_mem:
            return 0
        wanted = list(dict.fromkeys(list(prompts) + ([""] if negative else [])))
        missing = [p for p in wanted if not self._load_cached(p)]
        if not missing:
            return 0
        # 釋放去噪模型，換上文字編碼器
        self.pipe = self.inpaint_pipe = None
        self._free()
        text_pipe = self.text_pipe if self.text_pipe is not None else self._load_text_pipe()
        self.encode_loads += 1
        for k in range(0, len(missing), 8):
            batch = missing[k:k + 8]
            # 傳複本：diffusers 的 _encode_prompt 會就地改寫傳入的清單（換成套上對話模板的文字），
            # 若直接傳 batch，向量會被存到改寫後的文字底下而查不到（2026-12-05 在 Mac 上實際遇到）。
            pos, _ = text_pipe.encode_prompt(prompt=list(batch), device=self.settings.device,
                                             do_classifier_free_guidance=False)
            if len(pos) != len(batch):
                raise RuntimeError(f"文字編碼器回傳 {len(pos)} 個向量，但送入 {len(batch)} 個提示")
            for prm, emb in zip(batch, pos):
                emb = emb.detach().to("cpu") if hasattr(emb, "detach") else emb
                self.embeds[prm] = emb
                path = self._cache_path(prm)
                if path:
                    import torch

                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    torch.save(emb, path)
        if self.text_pipe is None:      # 自己載入的就釋放；注入的假物件保留
            del text_pipe
        self._free()
        print(f"[glyphfix] 已算好 {len(missing)} 個提示的文字向量（快取：{self.settings.embed_cache or '僅記憶體'}）",
              flush=True)
        return len(missing)

    def _prompt_kwargs(self, prompt: str, guidance: float) -> dict[str, Any]:
        """一般模式直接傳提示；省記憶體模式改傳文字向量（不傳 prompt，避免管線呼叫文字編碼器）。"""
        if not self.settings.low_mem:
            return {"prompt": prompt}
        self.precompute([prompt], negative=guidance > 0)
        if prompt not in self.embeds or (guidance > 0 and "" not in self.embeds):
            raise RuntimeError("文字向量計算後仍找不到對應的提示，請回報這個錯誤")
        dev = self.settings.device

        def put(x):
            return x.to(dev) if hasattr(x, "to") else x

        kw: dict[str, Any] = {"prompt": None, "prompt_embeds": [put(self.embeds[prompt])]}
        if guidance > 0:
            kw["negative_prompt_embeds"] = [put(self.embeds[""])]
        return kw

    def describe(self) -> dict[str, Any]:
        s = self.settings
        return {"model": s.model_id, "device": s.device, "dtype": s.dtype, "steps": s.steps,
                "guidance": s.guidance, "size": s.size, "inpaint_steps": s.inpaint_steps,
                "crop_inpaint": s.crop_inpaint, "crop_long_side": s.crop_long_side, "low_mem": bool(s.low_mem),
                **({"dtype_report": self.dtype_report} if self.dtype_report else {})}

    def _generator(self, seed: int):
        import torch

        return torch.Generator(device="cpu").manual_seed(int(seed))

    def set_shift(self, shift: float | None) -> None:
        """調整排程器的 shift（None 表示還原成模型預設值）。管線尚未載入時不動作。"""
        target = self._base_shift if shift is None else float(shift)
        if target is None:
            return
        for p in (self.pipe, self.inpaint_pipe):
            if p is not None and float(p.scheduler.config.get("shift", target)) != target:
                p.scheduler = type(p.scheduler).from_config(p.scheduler.config, shift=target)

    # ---------- 生成 ----------
    def generate(self, prompt: str, seed: int, steps: int | None = None, guidance: float | None = None,
                 size: int | None = None, shift: float | None = None) -> np.ndarray:
        self.load()
        s = self.settings
        g = float(s.guidance if guidance is None else guidance)
        pkw = self._prompt_kwargs(prompt, g)          # 可能會先換上文字編碼器算向量
        self._ensure_diffusion()
        self.set_shift(shift)
        t0 = time.perf_counter()
        side = _round16(size or s.size)
        out = self.pipe(**pkw, height=side, width=side, num_inference_steps=int(steps or s.steps),
                        guidance_scale=g, generator=self._generator(seed)).images[0]
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        return np.asarray(out.convert("RGB"))

    # ---------- 局部重繪 ----------
    def inpaint(self, image: np.ndarray, mask: np.ndarray, prompt: str, strength: float, seed: int,
                steps: int | None = None) -> np.ndarray:
        """只重繪 mask（bool，True=可改）內的區域；回傳與輸入同尺寸的 RGB 影像，遮罩外像素保證不變。"""
        self.load()
        s = self.settings
        img = np.asarray(image)[..., :3].astype(np.uint8)
        mask = np.asarray(mask).astype(bool)
        if not mask.any():
            return img.copy()
        pkw = self._prompt_kwargs(prompt, float(s.guidance))
        self._ensure_diffusion()
        self.set_shift(None)
        h, w = mask.shape
        region = crop_region(mask) if s.crop_inpaint else Box(0, 0, w, h)
        sub = img[region.y0:region.y1, region.x0:region.x1]
        sub_mask = mask[region.y0:region.y1, region.x0:region.x1]
        long_side = s.crop_long_side if s.crop_inpaint else max(h, w)
        scale = long_side / max(region.w, region.h)
        tw, th = _round16(region.w * scale), _round16(region.h * scale)
        init = Image.fromarray(sub).resize((tw, th), Image.LANCZOS)
        m_img = Image.fromarray(sub_mask.astype(np.uint8) * 255).resize((tw, th), Image.NEAREST)
        strength = float(min(1.0, max(0.05, strength)))
        n_steps = int(steps or s.inpaint_steps)
        # strength 很低時，實際去噪步數 = floor(步數 × strength) 可能變成 0，所以至少保留 2 步
        n_steps = max(n_steps, math.ceil(2 / strength))
        t0 = time.perf_counter()
        out = self.inpaint_pipe(**pkw, image=init, mask_image=m_img, strength=strength,
                                height=th, width=tw, num_inference_steps=n_steps,
                                guidance_scale=float(s.guidance), generator=self._generator(seed)).images[0]
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        back = np.asarray(out.convert("RGB").resize((region.w, region.h), Image.LANCZOS))
        # 只在遮罩內貼回，邊緣向內羽化 3 px，避免接縫
        soft = cv2.distanceTransform(sub_mask.astype(np.uint8), cv2.DIST_L2, 3)
        soft = np.clip(soft / 3.0, 0, 1)[..., None]
        merged = (sub.astype(np.float32) * (1 - soft) + back.astype(np.float32) * soft).round().clip(0, 255)
        result = img.copy()
        result[region.y0:region.y1, region.x0:region.x1] = merged.astype(np.uint8)
        result[~mask] = img[~mask]
        return result


class ZImageGenerator:
    """Generator 介面的包裝，讓實驗腳本與 Web App 用同一個後端。"""

    name = "zimage"

    def __init__(self, backend: ZImageBackend):
        self.backend = backend

    def generate(self, record: dict[str, Any], seed: int):
        from glyphfix.generation.base import Generated

        t0 = time.perf_counter()
        img = self.backend.generate(record["prompt"], seed)
        return Generated(img, {**self.backend.describe(), "seed": seed, "seconds": round(time.perf_counter() - t0, 2)})
