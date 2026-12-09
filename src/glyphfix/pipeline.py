"""閉環修正主流程。

generate → OCR → 對齊與錯誤分類 → 依類型產生修正計畫與遮罩 → 局部重繪
→ 重新 OCR 與評分 → 接受／拒絕 → 重複直到達標或達上限 → 輸出圖片與修正紀錄
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from glyphfix.classification.classify import Analysis, Thresholds, analyze
from glyphfix.classification.variants import VariantTable
from glyphfix.detection.ocr import OCREngine, read_region
from glyphfix.evaluation.metrics import cer, lpips_outside_mask, ssim_outside_mask, st_confusion_count
from glyphfix.repair.inpainters import Inpainter
from glyphfix.repair.mask import boxes_to_mask
from glyphfix.repair.strategy import build_plans, error_key, load_strategies
from glyphfix.types import Box, ErrorType


@dataclass
class Score:
    observed: str
    cer: float
    st_confused: int
    st_confusable: int
    n_errors: int

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["cer"] = round(self.cer, 4)
        return d


@dataclass
class RunResult:
    final_image: np.ndarray
    initial_score: Score
    final_score: Score
    iterations: list[dict[str, Any]] = field(default_factory=list)
    status: str = ""
    elapsed_s: float = 0.0
    frames: list[dict[str, Any]] = field(default_factory=list)   # 每輪的候選圖與遮罩（供 Web App 顯示，不寫入 JSON）
    first_analysis: Analysis | None = None

    @property
    def n_accepted(self) -> int:
        return sum(1 for it in self.iterations if it.get("accepted"))

    def to_log(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "initial": self.initial_score.to_dict(),
            "final": self.final_score.to_dict(),
            "n_iterations": len(self.iterations),
            "n_accepted": self.n_accepted,
            "elapsed_s": round(self.elapsed_s, 3),
            "iterations": self.iterations,
        }


class GlyphFixPipeline:
    def __init__(self, cfg: dict[str, Any], ocr: OCREngine, inpainter: Inpainter, font_path: str,
                 use_type_strategy: bool = True, two_stage_ocr: bool = True):
        """use_type_strategy=False 對應實驗 C 組：所有錯誤一律用同一組（錯字）參數。"""
        self.cfg = cfg
        self.ocr = ocr
        self.inpainter = inpainter
        self.font_path = font_path
        self.two_stage_ocr = two_stage_ocr          # False 對應消融「D − reread」
        self.variants = VariantTable(cfg.get("acceptable_variants"))
        self.th = Thresholds.from_cfg(cfg)
        self.strategies = load_strategies(cfg)
        if not use_type_strategy:
            uniform = self.strategies[ErrorType.WRONG_CHAR]
            self.strategies = {k: uniform for k in self.strategies}
        acc = cfg.get("acceptance", {})
        self.min_gain = float(acc.get("min_cer_gain", 1e-4))
        self.min_ssim = float(acc.get("min_ssim_outside", 0.97))
        self.max_lpips = float(acc.get("max_lpips_outside", 0.05))
        loop = cfg.get("loop", {})
        self.max_target_len = int(loop.get("max_target_len", 16))
        self.max_iter = int(loop.get("max_iterations", 3))
        self.patience = int(loop.get("patience", 2))
        # v4（2026-12-09，看過 v3 結果後加入）：逐張選 denoise。每輪由高到低試這些值，取第一個（最高）通過
        # 文字與背景檢查者；都不通過時該輪不接受。None 表示用策略表的 denoise（v3 的做法）。
        self.denoise_candidates: list[float] | None = None

    # ---- 評分 ----
    def analyze(self, target: str, image: np.ndarray) -> Analysis:
        """兩階段 OCR：先全圖偵測；若有錯誤，再裁切目標文字行（外擴 0.4 行高）重讀，取較好的結果。

        第二階段的理由：全圖 OCR 對高筆畫字較不穩（合成樣本實測「鬱金香花展」全圖讀成
        「楂木」+「金香花展」，裁切重讀則正確），若不重讀，正確的修正會被誤拒。
        """
        r1 = self.ocr.read(image)
        a = analyze(target, r1, image, self.font_path, self.variants, self.th)
        if (not self.two_stage_ocr or not a.errors or not getattr(self.ocr, "supports_crop", True)
                or a.line_box is None):
            return a
        # 裁切範圍也要涵蓋多出來的字（未讀區塊、殘留的舊字），否則重讀時被切掉，假字就「消失」了
        lb = Box.union([a.line_box] + [e.box for e in a.errors if e.box is not None])
        r2 = read_region(self.ocr, image, lb, max(20, int(lb.h * 0.4)))
        # 全圖找到的未讀區塊也帶進第二階段：裁切範圍可能切掉它們，否則重讀會「看不到」假字而誤判成功。
        # 第二階段讀到字的位置，attach_unread 會因重疊而略過，不會重複計算。
        r2.unread = r2.unread + list(r1.unread)
        a2 = analyze(target, r2, image, self.font_path, self.variants, self.th)
        c1 = cer(target, a.observed, self.variants)
        c2 = cer(target, a2.observed, self.variants) if a2.line is not None else float("inf")
        return a2 if (c2, len(a2.errors)) < (c1, len(a.errors)) else a

    def score(self, a: Analysis) -> Score:
        st = st_confusion_count(a.target, a.observed, self.variants)
        return Score(a.observed, cer(a.target, a.observed, self.variants),
                     st.confused, st.confusable, len(a.errors))

    def text_mask(self, a: Analysis, shape: tuple[int, int]) -> np.ndarray:
        """目標文字所在區域（字框聯集，含多出來的字）；背景保留指標只算此區域以外。

        v4（2026-12-09）起也包含錯誤字框（多字、未讀區塊、殘留舊字）：擦掉多出來的字是預期中的文字修改，
        不該算成背景被破壞（「鬱金香花展」擦掉多出的「郁」後文字正確，卻因背景 SSIM 0.948 被拒）。
        """
        boxes = [b for b in a.char_boxes if b is not None] + [e.box for e in a.errors if e.box is not None]
        return boxes_to_mask((shape[1], shape[0]), boxes, 0.0) > 0

    # ---- 主迴圈 ----
    def run(self, target: str, image: np.ndarray, prompt: str = "", seed: int = 0,
            keep_frames: bool = False) -> RunResult:
        t0 = time.perf_counter()
        img = np.asarray(image)[..., :3].astype(np.uint8)
        a = self.analyze(target, img)
        init = cur = self.score(a)
        first = a
        frames: list[dict[str, Any]] = []
        # 系統邊界：超過長度上限時不嘗試修正，明確回報「不支援」，而不是輸出不可靠的結果。
        # 直書與多行排版（2026-12-05 起）會照常修正，版面類型記錄在 layout，供報告分開統計。
        unsupported = None
        if len(target) > self.max_target_len:
            unsupported = "unsupported_long_text"
        if unsupported:
            note = {"iteration": 0, "note": f"不支援：{unsupported}（目標 {len(target)} 字；上限 {self.max_target_len} 字）"}
            return RunResult(img, init, cur, [note], unsupported, time.perf_counter() - t0, frames, first)
        bg_mask = self.text_mask(a, img.shape[:2])
        attempts: dict[str, int] = {}
        iters: list[dict[str, Any]] = []
        stale = 0
        status = "max_iterations"

        for it in range(self.max_iter):
            if cur.cer == 0 and not a.errors:
                break
            plans = build_plans(a, self.strategies, attempts, (img.shape[1], img.shape[0]))
            rec: dict[str, Any] = {"iteration": it + 1, "analysis": a.to_dict(),
                                   "plans": [p.to_dict() for p in plans]}
            if not plans:
                rec["note"] = "沒有可執行的計畫（缺字框或已達重試上限）"
                iters.append(rec)
                status = "no_plan" if a.line is not None else "no_text_detected"
                break
            for p in plans:
                k = error_key(p.error)
                attempts[k] = attempts.get(k, 0) + 1

            t1 = time.perf_counter()
            values = sorted(self.denoise_candidates, reverse=True) if self.denoise_candidates else [None]
            tries = []
            for v in values:
                ps = plans if v is None else [replace(p, denoise=float(v)) for p in plans]
                cand, allowed = self.inpainter.inpaint(img, ps, prompt, seed + it + 1)
                a2 = self.analyze(target, cand)
                new = self.score(a2)
                # 背景保留：與「第一張生成圖」比較，只算文字區以外（含遮罩外擴的環狀區）
                ssim_bg = ssim_outside_mask(image, cand, bg_mask)
                lp = lpips_outside_mask(image, cand, bg_mask)
                text_ok = new.cer <= cur.cer - self.min_gain or (new.cer == cur.cer == 0 and new.n_errors < cur.n_errors)
                bg_ok = ssim_bg >= self.min_ssim and (lp is None or lp <= self.max_lpips)
                accepted = bool(text_ok and bg_ok)
                if v is not None:
                    tries.append({"denoise": v, "observed": new.observed, "cer": round(new.cer, 4),
                                  "ssim_outside_text": round(ssim_bg, 4), "accepted": accepted})
                if accepted:
                    break
            if tries:
                rec["denoise_tries"] = tries
                rec["denoise_chosen"] = tries[-1]["denoise"] if accepted else None
            rec["n_inpaint"] = max(1, len(tries))
            rec.update({
                "candidate": new.to_dict(), "before": cur.to_dict(),
                "ssim_outside_text": round(ssim_bg, 4),
                "lpips_outside_text": None if lp is None else round(lp, 4),
                "lpips_note": "未安裝 lpips，未評估" if lp is None else "",
                "text_ok": text_ok, "background_ok": bg_ok, "accepted": accepted,
                "mask_area_ratio": round(float(allowed.mean()), 4),
                "repair_s": round(time.perf_counter() - t1, 3),
                "inpainter": self.inpainter.name,
            })
            iters.append(rec)
            if keep_frames:
                frames.append({"iteration": it + 1, "candidate": cand, "mask": allowed, "accepted": accepted,
                               "types": [p.error.type.zh for p in plans]})
            if accepted:
                img, a, cur, stale = cand, a2, new, 0
            else:
                stale += 1
                if stale >= self.patience:
                    status = "stopped_no_improvement"
                    break

        if cur.cer == 0 and not a.errors:
            status = "success" if any(r.get("accepted") for r in iters) else "already_correct"
        return RunResult(img, init, cur, iters, status, time.perf_counter() - t0, frames, first)


def save_run(result: RunResult, out_dir: str | Path, stem: str, initial: np.ndarray,
             extra: dict[str, Any] | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(initial).save(out / f"{stem}_0_initial.png")
    Image.fromarray(result.final_image).save(out / f"{stem}_1_final.png")
    log = {**(extra or {}), **result.to_log()}
    p = out / f"{stem}_log.json"
    p.write_text(json.dumps(log, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    return p


def _json_default(o: Any) -> Any:
    if isinstance(o, Box):
        return o.to_list()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)
