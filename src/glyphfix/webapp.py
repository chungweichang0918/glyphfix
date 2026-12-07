"""Web App 的核心邏輯（不依賴 Gradio，方便單元測試）。介面在專案根目錄的 app.py。"""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glyphfix.config import PROJECT_ROOT
from glyphfix.evaluation.metrics import cer, st_confusion_count
from glyphfix.experiments import PROMPT_STYLES, REPAIR_PROMPT, SWEEPS, Context
from glyphfix.pipeline import _json_default

STATUS_ZH = {
    "success": "修正成功：文字已與目標一致",
    "already_correct": "不需修正：初始圖的文字已正確",
    "stopped_no_improvement": "已停止：連續兩輪的修正都被拒絕，保留目前最好的結果",
    "max_iterations": "已達輪數上限，保留目前最好的結果",
    "no_plan": "已停止：沒有可執行的修正計畫（缺字框或已達重試上限）",
    "no_text_detected": "無法修正：圖中偵測不到與目標相符的文字",
    "unsupported_long_text": "不支援：目標文字超過 16 字，系統只處理短文字",
    "unsupported_vertical": "不支援：直書（舊版程式的狀態；2026-12-05 起已支援直書）",
}
CHECK_COLUMNS = ["位置", "目標字", "OCR 讀到", "判定", "規則", "OCR 信心", "字形精確率", "字形召回率"]
ROUND_COLUMNS = ["輪次", "修正的錯誤", "候選圖 OCR", "CER（前→後）", "文字區外 SSIM", "文字變準", "背景保留", "結果"]
COMPARE_COLUMNS = ["條件", "OCR 讀到", "CER", "簡繁混淆", "耗時（秒）"]


def make_backend(cfg: dict | None = None):
    """有 GPU（CUDA／MPS）就用 Z-Image，否則用合成後端（示範模式）。回傳（後端, 是否為真實擴散模型）。"""
    from glyphfix.generation.zimage import detect_device

    if os.environ.get("GLYPHFIX_BACKEND") != "synthetic" and detect_device() in ("cuda", "mps"):
        from glyphfix.generation.zimage import ZImageBackend

        return ZImageBackend().load(), True
    from glyphfix.generation.fake import SyntheticBackend

    return SyntheticBackend(cfg), False


def _label_font(path: str, size: int = 18):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


class AppCore:
    def __init__(self, ctx: Context | None = None, real: bool | None = None):
        if ctx is None:
            from glyphfix.config import load_config

            cfg = load_config()
            backend, real = make_backend(cfg)
            ctx = Context(cfg, backend=backend)
        self.ctx = ctx
        self.real = bool(real)
        self.out_dir = PROJECT_ROOT / "results" / "runs" / "webapp"

    # ---------- 共用 ----------
    def mode_text(self) -> str:
        d = self.ctx.backend.describe()
        if self.real:
            extra = ("　省記憶體模式：第一次使用新的文字或場景時，要先換上文字編碼器計算，約需多等 1 分鐘。"
                     if d.get("low_mem") else "")
            return (f"**目前後端：擴散模型** `{d.get('model')}`（裝置 {d.get('device')}，{d.get('steps')} 步，"
                    f"guidance {d.get('guidance')}）。生成與局部重繪都由模型完成。{extra}")
        return ("**目前後端：示範模式（沒有 GPU）**。圖片是程式合成的招牌，錯字是刻意注入的；"
                "修正採用「直接貼入正確字形」，不是擴散模型的結果。步數、guidance、shift、denoise 在此模式下沒有作用。")

    def prompt(self, target: str, scene: str, style: str = "full") -> str:
        return PROMPT_STYLES[style].format(scene=scene.strip() or "招牌", target=target.strip())

    def _score(self, target: str, image: np.ndarray):
        scorer = self.ctx.scorer()
        a = scorer.analyze(target, image)
        return a, scorer.score(a)

    # ---------- 分頁 1：生成 ----------
    def generate(self, target: str, scene: str, seed: int, steps: int | None = None, guidance: float | None = None,
                 shift: float | None = None, inject: str = "auto") -> tuple[np.ndarray, str]:
        target = (target or "").strip()
        if not target:
            raise ValueError("請先輸入目標文字")
        b = self.ctx.backend
        if not self.real:
            b.error = {"自動輪流": "auto", "不注入錯誤": "none", "簡繁混用": "st_mixed", "缺筆畫": "missing_stroke",
                       "錯字": "wrong_char", "假字": "fake_char"}.get(inject, inject)
        p = self.prompt(target, scene)
        t0 = time.perf_counter()
        kw = {} if not self.real else {"steps": int(steps) if steps else None,
                                       "guidance": guidance, "shift": shift}
        img = b.generate(p, int(seed), **kw)
        info = f"提示：{p}\n\n種子 {int(seed)}，耗時 {time.perf_counter() - t0:.1f} 秒。"
        return img, info

    # ---------- 分頁 2：檢查 ----------
    def inspect(self, target: str, image: np.ndarray) -> tuple[np.ndarray, list[list[Any]], str]:
        target = (target or "").strip()
        if image is None or not target:
            raise ValueError("請先準備圖片與目標文字")
        img = np.asarray(image)[..., :3].astype(np.uint8)
        a, s = self._score(target, img)
        err_by_idx = {e.target_index: e for e in a.errors if e.target_index is not None}
        extras = [e for e in a.errors if e.target_index is None]
        canvas = Image.fromarray(img).convert("RGB")
        d = ImageDraw.Draw(canvas)
        font = _label_font(self.ctx.font, max(14, img.shape[0] // 45))
        rows: list[list[Any]] = []
        for i, ch in enumerate(target):
            e = err_by_idx.get(i)
            box = a.char_boxes[i] if i < len(a.char_boxes) else None
            if box is not None:
                color = (220, 38, 38) if e else (22, 163, 74)
                d.rectangle([box.x0, box.y0, box.x1, box.y1], outline=color, width=3)
                label = f"{i + 1}" + (f" {e.type.zh}" if e else "")
                tb = d.textbbox((box.x0, max(0, box.y0 - font.size - 6)), label, font=font)
                d.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2], fill=color)
                d.text((box.x0, max(0, box.y0 - font.size - 6)), label, font=font, fill="white")
            ev = e.evidence if e else {}
            g = ev.get("glyph") or {}
            rows.append([i + 1, ch, (e.observed or "（讀不到）") if e else ch, e.type.zh if e else "正確",
                         ev.get("rule", ""), ev.get("ocr_score", ""), g.get("precision", ""), g.get("recall", "")])
        for e in extras:
            if e.box is not None:
                d.rectangle([e.box.x0, e.box.y0, e.box.x1, e.box.y1], outline=(234, 88, 12), width=3)
            rows.append(["多出", "—", e.observed, e.type.zh, "", e.evidence.get("ocr_score", ""), "", ""])
        st = st_confusion_count(target, s.observed, self.ctx.variants)
        if a.line is None:
            summary = "**偵測不到與目標相符的文字。** 可能是圖中沒有文字、文字太小，或字形崩壞到 OCR 讀不出來。"
        else:
            summary = (f"OCR 讀到：**{s.observed}**｜目標：**{target}**｜CER = **{s.cer:.3f}**｜"
                       f"錯誤 {len(a.errors)} 個｜簡繁混淆 {st.confused}/{st.confusable}")
        return np.asarray(canvas), rows, summary

    # ---------- 分頁 3：修正 ----------
    def repair(self, target: str, scene: str, image: np.ndarray, seed: int = 0, group: str = "D"):
        target = (target or "").strip()
        if image is None or not target:
            raise ValueError("請先準備圖片與目標文字")
        img = np.asarray(image)[..., :3].astype(np.uint8)
        pipe = self.ctx.pipeline(group)
        res = pipe.run(target, img, REPAIR_PROMPT.format(scene=scene.strip(), target=target), int(seed),
                       keep_frames=True)
        gallery: list[tuple[np.ndarray, str]] = [(img, f"初始圖｜OCR：{res.initial_score.observed or '（讀不到）'}"
                                                       f"｜CER {res.initial_score.cer:.3f}")]
        rows: list[list[Any]] = []
        frames = {f["iteration"]: f for f in res.frames}
        for it in res.iterations:
            k = it.get("iteration")
            if "candidate" not in it:
                continue
            f = frames.get(k)
            if f is not None:
                overlay = img.copy().astype(np.float32)
                overlay[f["mask"]] = overlay[f["mask"]] * 0.45 + np.array([239, 68, 68], np.float32) * 0.55
                gallery.append((overlay.astype(np.uint8), f"第 {k} 輪：重繪遮罩（紅色區域）｜{'、'.join(f['types'])}"))
                gallery.append((f["candidate"], f"第 {k} 輪候選圖｜{'接受' if f['accepted'] else '拒絕'}"))
            rows.append([k, "、".join(p["error"]["type_zh"] + (f"（{p['error']['target_char']}）" if p["error"]["target_char"] else "")
                                      for p in it["plans"]),
                         it["candidate"]["observed"], f"{it['before']['cer']:.3f} → {it['candidate']['cer']:.3f}",
                         it["ssim_outside_text"], "是" if it["text_ok"] else "否", "是" if it["background_ok"] else "否",
                         "接受" if it["accepted"] else "拒絕"])
        gallery.append((res.final_image, f"最終圖｜OCR：{res.final_score.observed or '（讀不到）'}"
                                         f"｜CER {res.final_score.cer:.3f}"))
        if group == "P":
            how = "只貼字形（不用擴散模型）"
        elif self.real:
            how = "貼入字形後由 Z-Image 局部重繪"
        else:
            how = "只貼字形（示範模式，沒有擴散模型）"
        status = (f"### {STATUS_ZH.get(res.status, res.status)}\n\n"
                  f"CER {res.initial_score.cer:.3f} → **{res.final_score.cer:.3f}**｜修正 {len(rows)} 輪、"
                  f"接受 {res.n_accepted} 輪｜耗時 {res.elapsed_s:.1f} 秒｜重繪方式：{how}")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.out_dir / f"repair_{int(time.time())}.json"
        log = {"target": target, "scene": scene, "seed": int(seed), "backend": self.ctx.backend.describe(), **res.to_log()}
        log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
        return res.final_image, gallery, rows, status, str(log_path)

    # ---------- 分頁 4：參數比較 ----------
    def compare(self, target: str, scene: str, seed: int, param: str, image: np.ndarray | None = None):
        target = (target or "").strip()
        if not target:
            raise ValueError("請先輸入目標文字")
        gallery: list[tuple[np.ndarray, str]] = []
        rows: list[list[Any]] = []
        b = self.ctx.backend
        if param == "denoise":
            if image is None:
                raise ValueError("比較 denoise 需要一張有錯字的圖片：請先在「生成」分頁產生，或在「檢查」分頁上傳")
            img = np.asarray(image)[..., :3].astype(np.uint8)
            for v in (0.3, 0.5, 0.7, 0.9):
                cfg = copy.deepcopy(self.ctx.cfg)
                for stg in cfg["strategies"].values():
                    stg["denoise"] = v
                    stg["escalate"] = {"dilation": 0.0, "guidance": 0.0, "denoise": 0.0}
                cfg["loop"]["max_iterations"] = 1
                t0 = time.perf_counter()
                res = self.ctx.pipeline("D", cfg).run(target, img, REPAIR_PROMPT.format(scene=scene, target=target),
                                                      int(seed), keep_frames=True)
                cand = res.frames[0]["candidate"] if res.frames else img
                a, s = self._score(target, cand)
                st = st_confusion_count(target, s.observed, self.ctx.variants)
                gallery.append((cand, f"denoise={v}｜CER {s.cer:.3f}"))
                rows.append([f"denoise={v}", s.observed, round(s.cer, 3), f"{st.confused}/{st.confusable}",
                             round(time.perf_counter() - t0, 1)])
        else:
            for v in SWEEPS[param]:
                kw: dict[str, Any] = {}
                style = "full"
                if param == "prompt":
                    style = v
                else:
                    kw[param] = v
                t0 = time.perf_counter()
                img = b.generate(self.prompt(target, scene, style), int(seed), **kw)
                dt = time.perf_counter() - t0
                a, s = self._score(target, img)
                st = st_confusion_count(target, s.observed, self.ctx.variants)
                gallery.append((img, f"{param}={v}｜CER {s.cer:.3f}"))
                rows.append([f"{param}={v}", s.observed or "（讀不到）", round(s.cer, 3),
                             f"{st.confused}/{st.confusable}", round(dt, 1)])
            b.set_shift(None)
        note = "" if self.real else "（示範模式下這些參數沒有作用，結果會相同；請在有 GPU 的環境執行。）"
        return gallery, rows, note
