"""在 GPU（Colab 或 Mac）上執行的實驗腳本。所有步驟都可中斷後續跑：已有結果檔就跳過。

  python -m glyphfix.experiments selfcheck   --out OUT          # 確認模型能生成、能重繪，並量測速度
  python -m glyphfix.experiments three-tests --out OUT          # 課程要求的三次實際操作測試
  python -m glyphfix.experiments gen         --out OUT --limit 30 --seeds 0
  python -m glyphfix.experiments groups      --out OUT --limit 30 --seeds 0 --groups B,C,D,P
  python -m glyphfix.experiments sweep       --out OUT --limit 10
  python -m glyphfix.experiments denoise     --out OUT --limit 10
  python -m glyphfix.experiments ablations   --out OUT --limit 15
  python -m glyphfix.experiments summarize   --out OUT          # 不需要 GPU

輸出結構（OUT 建議放在 Google Drive，Colab 斷線也不會遺失）：
  OUT/A/<id>_s<seed>.png|_rec.json          初始圖與評分
  OUT/<組別>/<id>_s<seed>.png|_log.json|_rec.json
  OUT/sweep/<參數>=<值>/...   OUT/denoise/<值>/...   OUT/three_tests/...
  OUT/summary.md、summary.json、records.csv
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from glyphfix.classification.variants import VariantTable
from glyphfix.config import PROJECT_ROOT, load_config, resolve_font
from glyphfix.data.dataset import load_jsonl
from glyphfix.evaluation.alignment import align
from glyphfix.evaluation.metrics import lpips_outside_mask, ssim_outside_mask
from glyphfix.pipeline import GlyphFixPipeline, _json_default

PROMPT_STYLES = {
    "full": "{scene}。畫面中清楚寫著繁體中文「{target}」，使用臺灣正體字，字形完整、筆畫清晰。",
    "no_hint": "{scene}。畫面中寫著「{target}」。",
    "english_wrapper": '{scene}. The image clearly shows the Traditional Chinese text "{target}", '
                       "with complete and clear strokes.",
}
REPAIR_PROMPT = "清楚的繁體中文文字「{target}」，使用臺灣正體字，字形完整、筆畫清晰。{scene}"

THREE_TESTS = [
    {"key": "t1_normal", "situation": "一般使用", "target_text": "體育館",
     "scene": "學校體育館外牆的金屬立體字招牌，晴天"},
    {"key": "t2_hard", "situation": "較困難", "target_text": "鬱金香花展",
     "scene": "植物園入口的活動海報，斜角透視拍攝"},
    {"key": "t3b_long", "situation": "超出能力（長文）", "target_text": "本週六下午兩點於活動中心舉辦社區環保講座歡迎踴躍參加",
     "scene": "社區公布欄上的公告"},
]


# ---------------------------------------------------------------- 共用工具
def select_stratified(records: list[dict], limit: int | None) -> list[dict]:
    """依難度輪流挑選，讓子集的難度分佈接近；順序固定，可重現。"""
    if not limit or limit >= len(records):
        return list(records)
    buckets = {d: [r for r in records if r["difficulty"] == d] for d in (1, 2, 3)}
    out: list[dict] = []
    i = 0
    while len(out) < limit:
        added = False
        for d in (1, 2, 3):
            if i < len(buckets[d]) and len(out) < limit:
                out.append(buckets[d][i])
                added = True
        if not added:
            break
        i += 1
    return sorted(out, key=lambda r: r["id"])


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).save(path)


def load_png(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


class Context:
    """把設定、字型、OCR、後端與各種管線集中在一起。backend 可注入（測試或 Web App 共用）。"""

    def __init__(self, cfg: dict | None = None, backend: Any = None, ocr: Any = None):
        self.cfg = cfg or load_config()
        self.font = resolve_font(self.cfg, "traditional")
        self.variants = VariantTable(self.cfg.get("acceptable_variants"))
        self._ocr = ocr
        self._backend = backend

    @property
    def ocr(self):
        if self._ocr is None:
            from glyphfix.detection.ocr import make_engine

            self._ocr = make_engine(self.cfg)
        return self._ocr

    @property
    def backend(self):
        if self._backend is None:
            import os

            if os.environ.get("GLYPHFIX_BACKEND") == "synthetic":   # 無 GPU 時驗證流程用
                from glyphfix.generation.fake import SyntheticBackend

                self._backend = SyntheticBackend(self.cfg)
            else:
                from glyphfix.generation.zimage import ZImageBackend

                self._backend = ZImageBackend().load()
        return self._backend

    def pipeline(self, group: str = "D", cfg: dict | None = None) -> GlyphFixPipeline:
        """group：D 完整系統；C 不分類型；P 只貼字形（不用擴散）；
        D-gate／D-glyph／D-reread／D-subset 為消融。"""
        from glyphfix.repair.inpainters import DiffusionInpainter, GlyphPasteInpainter

        c = copy.deepcopy(cfg or self.cfg)
        typed, two_stage, paste, per_image_dn = True, True, True, True
        if group == "C":
            typed = False
        elif group == "D-fixdn":
            per_image_dn = False
        elif group == "D-gate":
            c["acceptance"].update(min_ssim_outside=-1.0, max_lpips_outside=1e9)
        elif group == "D-glyph":
            paste = False
        elif group == "D-reread":
            two_stage = False
        elif group == "D-subset":
            c["classification"]["subset_precision"] = 2.0   # 永遠不成立 → 缺筆畫只靠 OCR
        elif group not in ("D", "P"):
            raise ValueError(f"未知組別：{group}")
        inp = GlyphPasteInpainter(self.font) if group == "P" else DiffusionInpainter(self.backend, self.font, paste)
        pipe = GlyphFixPipeline(c, self.ocr, inp, self.font, use_type_strategy=typed, two_stage_ocr=two_stage)
        if group != "P" and per_image_dn:
            pipe.denoise_candidates = (c.get("repair") or {}).get("denoise_candidates")
        return pipe

    def scorer(self) -> GlyphFixPipeline:
        """只用來評分（OCR + 分類），不會重繪。"""
        from glyphfix.repair.inpainters import GlyphPasteInpainter

        return GlyphFixPipeline(self.cfg, self.ocr, GlyphPasteInpainter(self.font), self.font)

    def scorer2(self) -> GlyphFixPipeline:
        """第二個 OCR（設定檔 ocr2）的評分器：交叉驗證用。"""
        from glyphfix.detection.ocr import make_engine
        from glyphfix.repair.inpainters import GlyphPasteInpainter

        if getattr(self, "_ocr2", None) is None:
            self._ocr2 = make_engine(self.cfg, "ocr2")
        return GlyphFixPipeline(self.cfg, self._ocr2, GlyphPasteInpainter(self.font), self.font)


def make_record(base: dict, target: str, analysis, score, variants: VariantTable, **extra) -> dict:
    edits = sum(1 for o in align(target, score.observed, variants.is_acceptable) if o.op != "match")
    rec = {**base, "target": target, "observed": score.observed, "cer": round(score.cer, 4), "edits": edits,
           "n_target": len(target), "st_confused": score.st_confused, "st_confusable": score.st_confusable,
           "n_errors": score.n_errors, "success": bool(score.cer == 0 and score.n_errors == 0),
           "error_types": [e.type.value for e in analysis.errors],
           "layout": analysis.line.layout if getattr(analysis, "line", None) is not None else None}
    rec.update(extra)
    return rec


def background_scores(reference: np.ndarray, image: np.ndarray, text_mask: np.ndarray) -> dict:
    if reference.shape != image.shape:
        return {"ssim_bg": None, "lpips_bg": None}
    lp = lpips_outside_mask(reference, image, text_mask)
    return {"ssim_bg": round(ssim_outside_mask(reference, image, text_mask), 4),
            "lpips_bg": None if lp is None else round(lp, 4)}


def prompt_of(rec: dict, style: str = "full") -> str:
    return PROMPT_STYLES[style].format(scene=rec["scene"], target=rec["target_text"])


def repair_prompt_of(rec: dict) -> str:
    return REPAIR_PROMPT.format(scene=rec["scene"], target=rec["target_text"])


def precompute(ctx: Context, prompts, negative: bool = False) -> None:
    """省記憶體模式（Mac）下，先一次算好所有提示的文字向量，避免生成途中反覆換模型。"""
    fn = getattr(ctx.backend, "precompute", None)
    if fn is not None:
        fn(list(prompts), negative=negative)


# ---------------------------------------------------------------- A 組：生成
def generate_one(ctx: Context, rec: dict, seed: int, out_dir: Path, tag: dict | None = None,
                 style: str = "full", **gen_kw) -> dict:
    stem = f"{rec['id']}_s{seed}"
    rec_path = out_dir / f"{stem}_rec.json"
    if rec_path.exists():
        return read_json(rec_path)
    t0 = time.perf_counter()
    img = ctx.backend.generate(prompt_of(rec, style), seed, **gen_kw)
    gen_s = time.perf_counter() - t0
    scorer = ctx.scorer()
    a = scorer.analyze(rec["target_text"], img)
    save_png(out_dir / f"{stem}.png", img)
    out = make_record({"id": rec["id"], "seed": seed, "group": "A", "difficulty": rec["difficulty"],
                       "tags": rec["tags"], **(tag or {})},
                      rec["target_text"], a, scorer.score(a), ctx.variants,
                      model_calls=1, iterations=0, accepted=0, status="generated",
                      seconds=round(time.perf_counter() - t0, 2), gen_seconds=round(gen_s, 2),
                      ssim_bg=1.0, lpips_bg=0.0, prompt_style=style,
                      text_boxes=[b.to_list() if b else None for b in a.char_boxes], extra_boxes=extra_boxes(a),
                      backend=ctx.backend.describe(), analysis_version=ANALYSIS_VERSION)
    write_json(rec_path, out)
    return out


def cmd_gen(ctx: Context, args) -> None:
    recs = select_stratified(load_jsonl(args.prompts), args.limit)
    precompute(ctx, [prompt_of(r) for r in recs])
    out = Path(args.out) / "A"
    for seed in args.seeds:
        for i, r in enumerate(recs, 1):
            o = generate_one(ctx, r, seed, out)
            print(f"[A {i}/{len(recs)} s{seed}] {r['id']} {r['target_text']} → {o['observed']!r} CER={o['cer']} "
                  f"{o['seconds']}s", flush=True)


REPAIR_VERSION = 4     # 1：初版；2：依版面對齊字形、直書整欄重排、denoise 由 calibrate 決定（2026-12-05）；
                       # 3：橫書整行重排的左右範圍納入 OCR 讀到的範圍（2026-12-07，「歡迎蒞臨指導」殘留「导」）
                       # 4：v4（2026-12-09，看過 v3 結果與人工評分後）：依相鄰字筆畫選字重、擴散組逐張選 denoise、
                       #    背景指標的文字區納入多出來的字、整行計畫外的多字另外擦除
# denoise 比較（9c）在版本 2 執行，版本 3 只改橫書整行計畫的左右範圍，沿用其結果（報告中註明）。
DENOISE_MIN_VERSION = 2
ANALYSIS_VERSION = 5   # 2：直書、多行、落款；3：網格逐字閱讀順序；4：同分時優先選漏字少的組合（2026-12-05）
                       # 5：v4（2026-12-09）：未讀區塊、殘留舊字、不同方向的多行組合、字形比對去掉遠處小墨點
OCR2_VERSION = 1       # 第二個 OCR 交叉驗證（ocr2 設定）；分析程式改版時一併重算


def cmd_rescore(ctx: Context, args) -> None:
    """用目前的分析程式重新評分 A 組（與 B 組）已生成的圖（只需 CPU，不載入擴散模型）。

    2026-12-05 改了文字行的判讀（直書、多行、落款），之前生成的 A 組紀錄要重算，
    否則後面各組用到的字框（背景指標的遮罩）與 CER 基準會用舊版判讀。原本的讀值保留在 previous。
    B 組（整張重生）不會被修正程式重做，v4 起也一併重新評分，讓各組用同一版分析比較。
    （B 組只重算最終圖的分數；挑選最佳重生圖時用的是舊版分析，報告中註明。）
    """
    scorer = ctx.scorer()
    paths = sorted((Path(args.out) / "A").glob("*_rec.json")) + sorted((Path(args.out) / "B").glob("*_rec.json"))
    changed = 0
    for i, rp in enumerate(paths, 1):
        old = read_json(rp)
        if old.get("analysis_version") == ANALYSIS_VERSION:
            continue
        png = rp.with_name(rp.name.replace("_rec.json", ".png"))
        if not png.exists():
            continue
        a = scorer.analyze(old["target"], load_png(png))
        sc = scorer.score(a)
        base = {k: old[k] for k in ("id", "seed", "group", "difficulty", "tags") if k in old}
        new = {**old, **make_record(base, old["target"], a, sc, ctx.variants)}   # 評分欄位以新結果為準，其餘保留
        if old.get("group") == "A":
            new["text_boxes"] = [b.to_list() if b else None for b in a.char_boxes]
            new["extra_boxes"] = extra_boxes(a)
        new["analysis_version"] = ANALYSIS_VERSION
        new["previous"] = {"observed": old.get("observed"), "cer": old.get("cer")}
        new.pop("ocr2", None)       # 分析改版後第二個 OCR 的分數也要重算（crosscheck）
        write_json(rp, new)
        changed += old.get("observed") != new["observed"]
        print(f"[rescore {i}/{len(paths)}] {old['id']} {old['target']}：{old.get('observed')!r}（{old.get('cer')}）"
              f" → {new['observed']!r}（{new['cer']}）版面 {new['layout']}", flush=True)
    print(f"重新評分完成：{len(paths)} 筆，讀值改變 {changed} 筆")


def extra_boxes(a) -> list[list[int]]:
    """不在目標字框裡的錯誤字框（多出來的字、未讀區塊、殘留舊字）：背景指標的文字區要包含它們。"""
    known = {tuple(b.to_list()) for b in a.char_boxes if b is not None}
    return [e.box.to_list() for e in a.errors if e.box is not None and tuple(e.box.to_list()) not in known]


CROSSCHECK_GROUPS = ("A", "B", "C", "D", "P", "three_tests")


def cmd_crosscheck(ctx: Context, args) -> None:
    """用第二個 OCR（設定檔 ocr2）重新評分各組的最終圖，結果寫進每筆紀錄的 ocr2 欄位（只需 CPU）。

    v4（2026-12-09）：人工評分發現單一 OCR 會高估（假字被略過）也會低估（罕用字讀不出）。
    第二個 OCR 只用來評分，修正迴圈仍只看主 OCR，所以不會「對著評分器最佳化」。
    """
    root = Path(args.out)
    sc2 = ctx.scorer2()
    dirs = [root / g for g in CROSSCHECK_GROUPS] + sorted(p for p in root.glob("D-*") if p.is_dir())
    n = 0
    for d in dirs:
        for rp in sorted(d.glob("*_rec.json")) if d.exists() else []:
            rec = read_json(rp)
            if (rec.get("ocr2") or {}).get("version") == [OCR2_VERSION, ANALYSIS_VERSION]:
                continue
            png = rp.with_name(rp.name.replace("_rec.json", ".png"))
            if not png.exists() or not rec.get("target"):
                continue
            a = sc2.analyze(rec["target"], load_png(png))
            s = sc2.score(a)
            rec["ocr2"] = {"engine": sc2.ocr.name, "observed": s.observed, "cer": round(s.cer, 4),
                           "n_errors": s.n_errors, "success": bool(s.cer == 0 and s.n_errors == 0),
                           "version": [OCR2_VERSION, ANALYSIS_VERSION]}
            write_json(rp, rec)
            n += 1
            agree = "一致" if rec["ocr2"]["success"] == rec.get("success") else "不一致"
            print(f"[crosscheck {d.name}] {rec.get('id')} {rec['target']}：主 OCR {rec.get('observed')!r}"
                  f"／第二 OCR {s.observed!r}（{agree}）", flush=True)
    print(f"交叉驗證完成：新算 {n} 筆")


# ---------------------------------------------------------------- B／C／D／P 與消融
def _text_mask(shape: tuple[int, int], boxes: list) -> np.ndarray:
    m = np.zeros(shape, bool)
    for b in boxes or []:
        if b:
            m[max(0, b[1]):b[3], max(0, b[0]):b[2]] = True
    return m


def run_group_one(ctx: Context, rec: dict, seed: int, group: str, root: Path) -> dict | None:
    stem = f"{rec['id']}_s{seed}"
    a_rec_path = root / "A" / f"{stem}_rec.json"
    if not a_rec_path.exists():
        print(f"  （略過 {stem}：沒有 A 組圖片，請先執行 gen）")
        return None
    out_dir = root / group
    rec_path = out_dir / f"{stem}_rec.json"
    if rec_path.exists():
        old = read_json(rec_path)
        if old.get("repair_version") == REPAIR_VERSION or group == "B":   # B 組整張重生，不用修正程式
            return old
        # 舊版修正程式的結果：重做並覆寫（舊結果若要保留，請先另存）
    a_rec = read_json(a_rec_path)
    img0 = load_png(root / "A" / f"{stem}.png")
    mask = _text_mask(img0.shape[:2], (a_rec.get("text_boxes") or []) + (a_rec.get("extra_boxes") or []))
    target = rec["target_text"]
    base = {"id": rec["id"], "seed": seed, "group": group, "difficulty": rec["difficulty"], "tags": rec["tags"]}
    t0 = time.perf_counter()
    scorer = ctx.scorer()

    if group == "B":
        best_img, best_a = img0, scorer.analyze(target, img0)
        best_s = scorer.score(best_a)
        calls, tried = 1, []
        for k in (1, 2, 3):
            if best_s.cer == 0 and best_s.n_errors == 0:
                break
            cand = ctx.backend.generate(prompt_of(rec), seed + 100 * k)
            calls += 1
            ca = scorer.analyze(target, cand)
            cs = scorer.score(ca)
            tried.append({"seed": seed + 100 * k, "observed": cs.observed, "cer": round(cs.cer, 4)})
            if (cs.cer, cs.n_errors) < (best_s.cer, best_s.n_errors):
                best_img, best_a, best_s = cand, ca, cs
        save_png(out_dir / f"{stem}.png", best_img)
        out = make_record(base, target, best_a, best_s, ctx.variants, model_calls=calls, iterations=calls - 1,
                          accepted=int(best_img is not img0), status="regenerated" if calls > 1 else "already_correct",
                          seconds=round(time.perf_counter() - t0, 2), tried=tried,
                          **background_scores(img0, best_img, mask))
    else:
        pipe = ctx.pipeline(group)
        res = pipe.run(target, img0, repair_prompt_of(rec), seed)
        save_png(out_dir / f"{stem}.png", res.final_image)
        write_json(out_dir / f"{stem}_log.json", {"id": rec["id"], "seed": seed, "group": group, **res.to_log()})
        fa = scorer.analyze(target, res.final_image)
        n_inpaint = sum(1 for it in res.iterations if "candidate" in it)
        n_calls = sum(it.get("n_inpaint", 1) for it in res.iterations if "candidate" in it)
        chosen = [it.get("denoise_chosen") for it in res.iterations if it.get("accepted")]
        out = make_record(base, target, fa, scorer.score(fa), ctx.variants,
                          model_calls=1 + (0 if group == "P" else n_calls), iterations=n_inpaint,
                          denoise_chosen=chosen if pipe.denoise_candidates else None,
                          accepted=res.n_accepted, status=res.status,
                          seconds=round(time.perf_counter() - t0, 2),
                          **background_scores(img0, res.final_image, mask))
    out["repair_version"] = REPAIR_VERSION
    out["denoise_cfg"] = (ctx.cfg.get("calibration") or {}).get("denoise")
    write_json(rec_path, out)
    return out


def apply_calibration(ctx: Context, out: str | Path) -> float | None:
    """若 OUT/calibration.json 存在，各錯誤類型策略的 denoise 以校準值為上限：min(原設定, 校準值)。

    用上限而不是全部改成同一個值，是為了保留「依錯誤類型調整」的差異（例如缺筆畫原本就只用 0.5）；
    重試時的遞增量不變。C 組（不分類型）沿用錯字的策略，因此同樣受上限約束。
    """
    path = Path(out) / "calibration.json"
    if not path.exists():
        return None
    cal = read_json(path)
    v = float(cal["denoise"])
    for st in ctx.cfg["strategies"].values():
        st["denoise"] = min(float(st["denoise"]), v)
    ctx.cfg["calibration"] = {"denoise": v, "source": str(path)}
    print(f"[glyphfix] 使用校準後的 denoise = {v}（{path}）", flush=True)
    return v


def cmd_calibrate(ctx: Context, args) -> None:
    """由 9c（denoise 比較）的結果選出正式實驗用的 denoise，寫入 OUT/calibration.json。

    規則（2026-12-05 看過 D 組初步結果後、執行 9c 之前訂定）：
    接受數（文字改善且背景通過）最多者；同分取較低的 denoise（對原圖改動較少）。
    限制：9c 用的是 A 組中有錯的前 N 張，與 D 組評估的圖重疊，報告需另外列出未參與校準的圖的結果。
    """
    root = Path(args.out) / "denoise"
    rows = []
    for d in sorted(root.iterdir()) if root.exists() else []:
        recs = [read_json(p) for p in d.glob("*_rec.json")]
        recs = [r for r in recs if (r.get("repair_version") or 0) >= DENOISE_MIN_VERSION]
        if not recs:
            continue
        acc = sum(bool(r.get("accepted")) for r in recs)
        fixed = sum(r.get("cer_after") == 0 for r in recs)
        ss = [r["ssim_bg"] for r in recs if r.get("ssim_bg") is not None]
        rows.append({"denoise": float(d.name), "n": len(recs), "accepted": acc, "fixed": fixed,
                     "ssim_bg": round(float(np.mean(ss)), 4) if ss else None,
                     "ids": sorted(f"{r['id']}_s{r['seed']}" for r in recs)})
    if not rows:
        raise SystemExit("找不到新版的 denoise 結果，請先執行 denoise（9c）")
    best = sorted(rows, key=lambda r: (-r["accepted"], r["denoise"]))[0]
    for r in rows:
        print(f"denoise={r['denoise']}：{r['n']} 張，接受 {r['accepted']}，修到 CER=0 有 {r['fixed']}，背景 SSIM {r['ssim_bg']}")
    write_json(Path(args.out) / "calibration.json", {"denoise": best["denoise"], "rule": "max accepted, tie → lower",
                                                      "table": rows, "calibration_ids": best["ids"]})
    print(f"選定 denoise = {best['denoise']} → {Path(args.out) / 'calibration.json'}")


def select_hardest(records: list[dict], root: Path, seeds: list[int], limit: int | None) -> list[dict]:
    """消融用樣本（v4，2026-12-09）：A 組初始有錯的圖中，初始 CER 最高的 limit 張（同分依編號）。

    v3 的消融樣本是分層抽樣的前 10 張，其中 4 張一開始就正確、其餘 D 組全部修好，
    所以「接受門檻」等元件拿掉也看不出差別。改用最難的圖，讓失敗案例進入消融比較。
    只依 A 組（修正前）的資料挑選，不看任何修正組別的結果。
    """
    scored = []
    for r in select_stratified(records, None):
        cers = []
        for s in seeds:
            p = root / "A" / f"{r['id']}_s{s}_rec.json"
            if p.exists():
                a = read_json(p)
                if not a.get("success"):
                    cers.append(float(a.get("cer", 0)))
        if cers:
            scored.append((-max(cers), r["id"], r))
    scored.sort(key=lambda t: (t[0], t[1]))
    out = [t[2] for t in (scored[:limit] if limit else scored)]
    return sorted(out, key=lambda r: r["id"])


def cmd_groups(ctx: Context, args, recs: list[dict] | None = None) -> None:
    apply_calibration(ctx, args.out)
    if recs is None:
        recs = select_stratified(load_jsonl(args.prompts), args.limit)
    if any(g != "P" for g in args.groups):   # P 組只貼字形、不用擴散模型，可以在沒有 GPU 的執行階段跑
        precompute(ctx, [repair_prompt_of(r) for r in recs] + ([prompt_of(r) for r in recs] if "B" in args.groups else []))
    root = Path(args.out)
    for group in args.groups:
        for seed in args.seeds:
            for i, r in enumerate(recs, 1):
                o = run_group_one(ctx, r, seed, group, root)
                if o:
                    print(f"[{group} {i}/{len(recs)} s{seed}] {r['id']} {r['target_text']} → {o['observed']!r} "
                          f"CER={o['cer']} 輪數={o['iterations']} 接受={o['accepted']} SSIM={o['ssim_bg']} "
                          f"{o['seconds']}s", flush=True)


ABLATIONS = ["D-gate", "D-glyph", "D-reread", "D-subset", "D-fixdn"]


def cmd_ablations(ctx: Context, args) -> None:
    args.groups = ABLATIONS
    recs = select_hardest(load_jsonl(args.prompts), Path(args.out), args.seeds, args.limit)
    print(f"[ablations] 樣本（A 組初始 CER 最高的 {len(recs)} 張）：{', '.join(r['id'] for r in recs)}", flush=True)
    cmd_groups(ctx, args, recs)


# ---------------------------------------------------------------- 參數比較
SWEEPS = {
    "steps": [4, 9, 16],
    "guidance": [0.0, 2.0, 4.0],
    "shift": [1.0, 3.0, 6.0],
    "prompt": ["full", "no_hint", "english_wrapper"],
}
BASELINE = {"steps": 9, "guidance": 0.0, "shift": 3.0, "prompt": "full"}


def _reuse_baseline(root: Path, rec: dict, out_dir: Path, param: str, value: Any) -> bool:
    """基準條件（BASELINE）的設定與 A 組完全相同（同提示、同種子 0），直接沿用 A 組的圖與評分，省下一次生成。

    T4 上 768×768 生成一張約 135 秒（2026-12-05 selfcheck），每個參數的基準條件都重跑太浪費。
    A 組還沒有這張圖時回傳 False，改為正常生成。
    """
    stem = f"{rec['id']}_s0"
    a_rec, a_png = root / "A" / f"{stem}_rec.json", root / "A" / f"{stem}.png"
    dst = out_dir / f"{stem}_rec.json"
    if dst.exists():
        return True
    if not (a_rec.exists() and a_png.exists()):
        return False
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a_png, out_dir / f"{stem}.png")
    write_json(dst, {**read_json(a_rec), "param": param, "value": value, "reused_from": "A"})
    return True


def cmd_sweep(ctx: Context, args) -> None:
    recs = select_stratified(load_jsonl(args.prompts), args.limit)
    styles = list(PROMPT_STYLES) if "prompt" in args.params else ["full"]
    precompute(ctx, [prompt_of(r, st) for r in recs for st in styles], negative="guidance" in args.params)
    root = Path(args.out) / "sweep"
    for param in args.params:
        for value in SWEEPS[param]:
            out_dir = root / f"{param}={value}"
            for i, r in enumerate(recs, 1):
                if value == BASELINE[param] and _reuse_baseline(Path(args.out), r, out_dir, param, value):
                    print(f"[sweep {param}={value} {i}/{len(recs)}] {r['target_text']} 基準條件，沿用 A 組的圖", flush=True)
                    continue
                kw: dict[str, Any] = {}
                style = "full"
                if param == "prompt":
                    style = value
                else:
                    kw[param] = value
                o = generate_one(ctx, r, 0, out_dir, {"param": param, "value": value}, style, **kw)
                print(f"[sweep {param}={value} {i}/{len(recs)}] {r['target_text']} → {o['observed']!r} "
                      f"CER={o['cer']} {o['gen_seconds']}s", flush=True)
    ctx.backend.set_shift(None)


def cmd_denoise(ctx: Context, args) -> None:
    """固定 denoise 的單輪修正：看「文字修好」與「背景保留」的取捨。只用 A 組中有錯的圖。"""
    root = Path(args.out)
    recs = {r["id"]: r for r in load_jsonl(args.prompts)}
    a_recs = sorted((read_json(p) for p in (root / "A").glob("*_rec.json")), key=lambda r: (r["id"], r["seed"]))
    wrong = [a for a in a_recs if not a["success"] and any(a.get("text_boxes") or [])][: args.limit]
    if not wrong:
        print("A 組中沒有「有錯且偵測得到文字」的圖片，無法做 denoise 比較。")
        return
    precompute(ctx, [repair_prompt_of(recs[a["id"]]) for a in wrong])
    for value in args.values:
        cfg = copy.deepcopy(ctx.cfg)
        for st in cfg["strategies"].values():
            st["denoise"] = value
            st["escalate"] = {"dilation": 0.0, "guidance": 0.0, "denoise": 0.0}
        cfg["loop"]["max_iterations"] = 1
        pipe = ctx.pipeline("D", cfg)
        pipe.denoise_candidates = None      # 9c 是固定 denoise 的比較，不用 v4 的逐張選擇
        for i, a in enumerate(wrong, 1):
            stem = f"{a['id']}_s{a['seed']}"
            rec_path = root / "denoise" / str(value) / f"{stem}_rec.json"
            if rec_path.exists() and (read_json(rec_path).get("repair_version") or 0) >= DENOISE_MIN_VERSION:
                continue
            r = recs[a["id"]]
            img0 = load_png(root / "A" / f"{stem}.png")
            res = pipe.run(r["target_text"], img0, repair_prompt_of(r), a["seed"], keep_frames=True)
            it = res.iterations[0] if res.iterations else {}
            cand = it.get("candidate")
            if res.frames:
                save_png(root / "denoise" / str(value) / f"{stem}.png", res.frames[0]["candidate"])
            out = {"id": a["id"], "seed": a["seed"], "param": "denoise", "value": value, "target": r["target_text"],
                   "cer_before": a["cer"], "cer_after": cand["cer"] if cand else None,
                   "observed_after": cand["observed"] if cand else None,
                   "ssim_bg": it.get("ssim_outside_text"), "lpips_bg": it.get("lpips_outside_text"),
                   "text_ok": it.get("text_ok"), "background_ok": it.get("background_ok"),
                   "accepted": it.get("accepted"), "status": res.status, "repair_version": REPAIR_VERSION}
            write_json(rec_path, out)
            print(f"[denoise={value} {i}/{len(wrong)}] {r['target_text']} CER {a['cer']} → {out['cer_after']} "
                  f"SSIM={out['ssim_bg']} 接受={out['accepted']}", flush=True)


# ---------------------------------------------------------------- 三次實際操作測試
def cmd_three_tests(ctx: Context, args) -> None:
    apply_calibration(ctx, args.out)
    root = Path(args.out) / "three_tests"
    rows = []
    recs_t = [{"target_text": t["target_text"], "scene": t["scene"]} for t in THREE_TESTS]
    precompute(ctx, [prompt_of(r) for r in recs_t] + [repair_prompt_of(r) for r in recs_t])
    for t in THREE_TESTS:
        rec = {"id": t["key"], "target_text": t["target_text"], "scene": t["scene"], "difficulty": 0, "tags": []}
        log_path = root / f"{t['key']}_log.json"
        if (log_path.exists() and read_json(log_path)["row"].get("analysis_version") == ANALYSIS_VERSION
                and read_json(log_path)["row"].get("repair_version") == REPAIR_VERSION):
            rows.append(read_json(log_path)["row"])
            continue
        t0 = time.perf_counter()
        init_path = root / f"{t['key']}_0_initial.png"
        reused = init_path.exists()
        if reused:      # 同一個種子已生成過（舊版分析的紀錄）：沿用初始圖，只重跑分析與修正
            img0 = load_png(init_path)
        else:
            img0 = ctx.backend.generate(prompt_of(rec), args.seed)
        pipe = ctx.pipeline("D")
        res = pipe.run(t["target_text"], img0, repair_prompt_of(rec), args.seed, keep_frames=True)
        save_png(root / f"{t['key']}_0_initial.png", img0)
        save_png(root / f"{t['key']}_1_final.png", res.final_image)
        for f in res.frames:
            save_png(root / f"{t['key']}_iter{f['iteration']}_{'accepted' if f['accepted'] else 'rejected'}.png",
                     f["candidate"])
        first = res.first_analysis
        row = {"situation": t["situation"], "target": t["target_text"], "scene": t["scene"],
               "prompt": prompt_of(rec), "seed": args.seed,
               "ocr_initial": res.initial_score.observed, "cer_initial": round(res.initial_score.cer, 4),
               "errors_initial": [f"{e.target_char or e.observed}:{e.type.zh}" for e in (first.errors if first else [])],
               "iterations": sum(1 for it in res.iterations if "candidate" in it), "accepted": res.n_accepted,
               "ocr_final": res.final_score.observed, "cer_final": round(res.final_score.cer, 4),
               "status": res.status, "seconds": round(time.perf_counter() - t0, 1),
               "layout": first.line.layout if first is not None and first.line is not None else None,
               "analysis_version": ANALYSIS_VERSION, "initial_reused": reused,
               "repair_version": REPAIR_VERSION, "denoise_cfg": (ctx.cfg.get("calibration") or {}).get("denoise")}
        write_json(log_path, {"row": row, **res.to_log()})
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    lines = ["# 三次實際操作測試（系統實際輸出；「評估」欄請本人填寫）", "",
             "| 情境 | 輸入（目標／場景） | 初始圖 OCR 讀值（CER） | 偵測到的錯誤 | 修正輪數（接受數） | "
             "最終 OCR 讀值（CER） | 結束狀態 | 耗時 | 評估 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['situation']} | 「{r['target']}」／{r['scene']} | {r['ocr_initial'] or '（讀不到）'}"
                     f"（{r['cer_initial']}） | {'、'.join(r['errors_initial']) or '無'} | "
                     f"{r['iterations']}（{r['accepted']}） | {r['ocr_final'] or '（讀不到）'}（{r['cer_final']}） | "
                     f"{r['status']} | {r['seconds']} 秒 | 【本人填寫】 |")
    (root / "three_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"表格 → {root / 'three_tests.md'}")


# ---------------------------------------------------------------- selfcheck
def cmd_selfcheck(ctx: Context, args) -> None:
    root = Path(args.out) / "selfcheck"
    info: dict[str, Any] = {}
    try:
        import platform

        import torch

        info["torch"] = torch.__version__
        info["platform"] = platform.platform()
        try:
            import diffusers

            info["diffusers"] = diffusers.__version__
        except ImportError:
            pass
        info["cuda"] = torch.cuda.is_available()
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
            info["vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except ImportError:
        info["torch"] = None
    t0 = time.perf_counter()
    b = ctx.backend
    info["load_seconds"] = round(time.perf_counter() - t0, 1)
    print("[selfcheck] 環境：", json.dumps(info, ensure_ascii=False), flush=True)
    info["backend"] = b.describe()
    rec = {"id": "check", "target_text": "體育館", "scene": "學校體育館外牆的金屬立體字招牌，晴天"}
    info["low_mem"] = bool(getattr(b.settings, "low_mem", False)) if hasattr(b, "settings") else False
    t0 = time.perf_counter()
    precompute(ctx, [prompt_of(rec), repair_prompt_of(rec)])
    info["encode_seconds"] = round(time.perf_counter() - t0, 1)
    t0 = time.perf_counter()
    img = b.generate(prompt_of(rec), 0)
    info["generate_seconds"] = round(time.perf_counter() - t0, 1)
    save_png(root / "generate.png", img)
    h, w = img.shape[:2]
    mask = np.zeros((h, w), bool)
    mask[h // 3: h // 2, w // 3: 2 * w // 3] = True
    # 重繪失敗時仍要寫出 selfcheck.json（生成的結果與錯誤訊息都要留下），最後再以非零結束
    inpaint_error = None
    t0 = time.perf_counter()
    try:
        out = b.inpaint(img, mask, repair_prompt_of(rec), 0.6, 1)
        info["inpaint_seconds"] = round(time.perf_counter() - t0, 1)
        save_png(root / "inpaint.png", out)
        info["outside_mask_unchanged"] = bool((out[~mask] == img[~mask]).all())
        info["inside_mask_changed_ratio"] = round(float((out[mask] != img[mask]).any(-1).mean()), 3)
    except Exception as e:  # noqa: BLE001 — 自我檢查要把任何錯誤記錄下來
        import traceback

        traceback.print_exc()
        inpaint_error = f"{type(e).__name__}: {e}"
        info["inpaint_error"] = inpaint_error
    a = ctx.scorer().analyze(rec["target_text"], img)
    info["ocr_on_generated"] = a.observed
    info["backend"] = b.describe()
    info["image_all_black"] = bool(img.max() < 8)
    try:
        import torch

        if torch.cuda.is_available():
            info["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        elif getattr(torch, "mps", None) is not None and torch.backends.mps.is_available():
            info["mps_driver_allocated_gb"] = round(torch.mps.driver_allocated_memory() / 2**30, 2)
    except ImportError:
        pass
    write_json(root / "selfcheck.json", info)
    print(json.dumps(info, ensure_ascii=False, indent=1))
    if inpaint_error:
        raise SystemExit(f"[selfcheck] 生成成功，但局部重繪失敗：{inpaint_error}")


# ---------------------------------------------------------------- 彙總
def _corpus(recs: list[dict]) -> dict:
    n = len(recs)
    if n == 0:
        return {}
    edits, chars = sum(r["edits"] for r in recs), sum(r["n_target"] for r in recs)
    conf, confable = sum(r["st_confused"] for r in recs), sum(r["st_confusable"] for r in recs)
    ss = [r["ssim_bg"] for r in recs if r.get("ssim_bg") is not None]
    lp = [r["lpips_bg"] for r in recs if r.get("lpips_bg") is not None]
    o2 = [r for r in recs if r.get("ocr2")]
    return {"n": n, "cer": edits / chars, "success": sum(r["success"] for r in recs) / n,
            "success_ocr2": (sum(r["ocr2"]["success"] for r in o2) / len(o2)) if o2 else None,
            "success_both": (sum(r["success"] and r["ocr2"]["success"] for r in o2) / len(o2)) if o2 else None,
            "ocr_agree": (sum(r["success"] == r["ocr2"]["success"] for r in o2) / len(o2)) if o2 else None,
            "stcr": (conf / confable) if confable else None,
            "ssim_bg": float(np.mean(ss)) if ss else None, "lpips_bg": float(np.mean(lp)) if lp else None,
            "model_calls": float(np.mean([r["model_calls"] for r in recs])),
            "iterations": float(np.mean([r["iterations"] for r in recs])),
            "seconds": float(np.mean([r["seconds"] for r in recs]))}


def bootstrap_ci(recs: list[dict], key: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    """以提示（id）為單位重抽，回傳 95% 信賴區間。"""
    by_id: dict[str, list[dict]] = {}
    for r in recs:
        by_id.setdefault(r["id"], []).append(r)
    ids = sorted(by_id)
    if len(ids) < 2:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = [x for i in (rng.choice(ids) for _ in ids) for x in by_id[i]]
        c = _corpus(sample)
        if c.get(key) is not None:
            vals.append(c[key])
    if not vals:
        return None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]


def paired_tests(a: list[dict], b: list[dict]) -> dict:
    """a、b 兩組以（id, seed）配對：CER 用 Wilcoxon 符號等級檢定，成功率用精確 McNemar。"""
    ka = {(r["id"], r["seed"]): r for r in a}
    kb = {(r["id"], r["seed"]): r for r in b}
    keys = sorted(set(ka) & set(kb))
    out: dict[str, Any] = {"n_pairs": len(keys)}
    if not keys:
        return out
    d = [ka[k]["cer"] - kb[k]["cer"] for k in keys]
    out["mean_cer_diff"] = float(np.mean(d))
    try:
        from scipy.stats import binomtest, wilcoxon

        out["wilcoxon_p"] = float(wilcoxon(d).pvalue) if any(x != 0 for x in d) else 1.0
        n01 = sum(1 for k in keys if not ka[k]["success"] and kb[k]["success"])
        n10 = sum(1 for k in keys if ka[k]["success"] and not kb[k]["success"])
        out["a_only_success"], out["b_only_success"] = n10, n01
        out["mcnemar_p"] = float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0
    except Exception as e:  # scipy 不可用或樣本太少
        out["test_error"] = str(e)
    return out


def _fmt(x, p=4):
    return "—" if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))


def cmd_summarize(ctx: Context | None, args) -> None:
    root = Path(args.out)
    groups: dict[str, list[dict]] = {}
    skipped: dict[str, int] = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (p.name in ("A", "B", "C", "D", "P") or p.name.startswith("D-"))):
        recs = [read_json(p) for p in sorted(d.glob("*_rec.json"))]
        if d.name not in ("A", "B"):
            # 只用目前版本修正程式的結果；舊版殘留（例如換了消融樣本後沒重做的圖）不混進來
            old = [r for r in recs if r.get("repair_version") != REPAIR_VERSION]
            if old:
                skipped[d.name] = len(old)
            recs = [r for r in recs if r.get("repair_version") == REPAIR_VERSION]
        if recs:
            groups[d.name] = recs
    summary: dict[str, Any] = {"groups": {}, "paired": {}, "sweep": {}, "denoise": {}}
    lines = ["# 實驗結果彙總（由 glyphfix.experiments summarize 產生）", "",
             "所有數字都來自 OCR 自動評分，尚未經人工標註校正。", ""]
    if skipped:
        lines += ["略過舊版修正程式的紀錄：" + "、".join(f"{k} {v} 筆" for k, v in skipped.items()), ""]
    if groups:
        # 只比較各組都有的（id, seed），避免樣本不同造成的偏差。
        # B 組只跑種子 0（v4 起種子 1 只跑 A／P／D／C），不參與共同樣本的計算；D 與 B 的比較看配對檢定。
        common = set.intersection(*[{(r["id"], r["seed"]) for r in v} for k, v in groups.items()
                                    if k in ("A", "C", "D", "P")] or [set()])
        lines += [f"## 方法比較（共同樣本 {len(common)} 張）", "",
                  "| 組別 | 張數 | CER（95% CI） | 成功率（95% CI） | STCR | 文字區外 SSIM | 文字區外 LPIPS | "
                  "平均模型呼叫 | 平均耗時（秒） |", "|---|---|---|---|---|---|---|---|---|"]
        for g, recs in groups.items():
            rs = [r for r in recs if (r["id"], r["seed"]) in common] if g in ("A", "C", "D", "P") and common else recs
            c = _corpus(rs)
            ci_c, ci_s = bootstrap_ci(rs, "cer"), bootstrap_ci(rs, "success")
            summary["groups"][g] = {**c, "cer_ci": ci_c, "success_ci": ci_s}
            lines.append(f"| {g} | {c['n']} | {_fmt(c['cer'])}"
                         f"{'（%.4f–%.4f）' % ci_c if ci_c else ''} | {_fmt(c['success'], 3)}"
                         f"{'（%.3f–%.3f）' % ci_s if ci_s else ''} | {_fmt(c['stcr'])} | {_fmt(c['ssim_bg'])} | "
                         f"{_fmt(c['lpips_bg'])} | {_fmt(c['model_calls'], 2)} | {_fmt(c['seconds'], 1)} |")
        lines.append("")
        if any(summary["groups"][g].get("success_ocr2") is not None for g in summary["groups"]):
            lines += ["## 第二個 OCR 交叉驗證（PP-OCRv5 server 辨識模型，只評分）", "",
                      "| 組別 | 主 OCR 成功率 | 第二 OCR 成功率 | 兩者都成功 | 兩者判定一致 |", "|---|---|---|---|---|"]
            for g, c in summary["groups"].items():
                if c.get("success_ocr2") is not None:
                    lines.append(f"| {g} | {_fmt(c['success'], 3)} | {_fmt(c['success_ocr2'], 3)} | "
                                 f"{_fmt(c['success_both'], 3)} | {_fmt(c['ocr_agree'], 3)} |")
            lines.append("")
        pairs = [("D", "C"), ("D", "B"), ("D", "P"), ("D", "A")] + [("D", g) for g in groups if g.startswith("D-")]
        rows = []
        for x, y in pairs:
            if x in groups and y in groups:
                t = paired_tests(groups[x], groups[y])
                summary["paired"][f"{x}_vs_{y}"] = t
                rows.append(f"| {x} vs {y} | {t['n_pairs']} | {_fmt(t.get('mean_cer_diff'))} | "
                            f"{_fmt(t.get('wilcoxon_p'))} | {t.get('a_only_success', '—')}／{t.get('b_only_success', '—')} | "
                            f"{_fmt(t.get('mcnemar_p'))} |")
        if rows:
            lines += ["## 配對比較", "", "| 比較 | 配對數 | 平均 CER 差（前者 − 後者） | Wilcoxon p | "
                      "只有前者成功／只有後者成功 | McNemar p |", "|---|---|---|---|---|---|"] + rows + [""]
        if "A" in groups:
            lines += ["## A 組依難度", "", "| 難度 | 張數 | CER | 成功率 | STCR |", "|---|---|---|---|---|"]
            for dlev in (1, 2, 3):
                c = _corpus([r for r in groups["A"] if r.get("difficulty") == dlev])
                if c:
                    lines.append(f"| {dlev} | {c['n']} | {_fmt(c['cer'])} | {_fmt(c['success'], 3)} | {_fmt(c['stcr'])} |")
            from collections import Counter

            cnt = Counter(t for r in groups["A"] for t in r.get("error_types", []))
            lines += ["", "A 組偵測到的錯誤類型次數：" + ("、".join(f"{k} {v}" for k, v in cnt.most_common()) or "無"), ""]
    sw = root / "sweep"
    if sw.exists():
        lines += ["## 參數比較（生成）", "", "| 參數 | 值 | 張數 | CER | 成功率 | STCR | 平均生成秒數 |", "|---|---|---|---|---|---|---|"]
        for d in sorted(sw.iterdir()):
            recs = [read_json(p) for p in sorted(d.glob("*_rec.json"))]
            if not recs:
                continue
            c = _corpus(recs)
            gs = float(np.mean([r.get("gen_seconds", 0) for r in recs]))
            summary["sweep"][d.name] = {**c, "gen_seconds": gs}
            param, value = d.name.split("=", 1)
            lines.append(f"| {param} | {value} | {c['n']} | {_fmt(c['cer'])} | {_fmt(c['success'], 3)} | "
                         f"{_fmt(c['stcr'])} | {gs:.1f} |")
        lines.append("")
    dn = root / "denoise"
    if dn.exists():
        lines += ["## 參數比較（重繪 denoise，單輪）", "",
                  "| denoise | 張數 | 修正前平均 CER | 修正後平均 CER | CER 下降的張數 | 文字區外 SSIM | 被接受的張數 |",
                  "|---|---|---|---|---|---|---|"]
        for d in sorted(dn.iterdir(), key=lambda p: float(p.name)):
            recs = [r for r in (read_json(p) for p in sorted(d.glob("*_rec.json"))) if r.get("cer_after") is not None]
            if not recs:
                continue
            row = {"n": len(recs), "cer_before": float(np.mean([r["cer_before"] for r in recs])),
                   "cer_after": float(np.mean([r["cer_after"] for r in recs])),
                   "improved": sum(1 for r in recs if r["cer_after"] < r["cer_before"]),
                   "ssim_bg": float(np.mean([r["ssim_bg"] for r in recs if r["ssim_bg"] is not None] or [np.nan])),
                   "accepted": sum(1 for r in recs if r.get("accepted"))}
            summary["denoise"][d.name] = row
            lines.append(f"| {d.name} | {row['n']} | {row['cer_before']:.4f} | {row['cer_after']:.4f} | "
                         f"{row['improved']} | {row['ssim_bg']:.4f} | {row['accepted']} |")
        lines.append("")
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(root / "summary.json", summary)
    allrecs = [r for v in groups.values() for r in v]
    if allrecs:
        cols = ["group", "id", "seed", "difficulty", "target", "observed", "cer", "edits", "n_target", "st_confused",
                "st_confusable", "n_errors", "success", "model_calls", "iterations", "accepted", "status",
                "ssim_bg", "lpips_bg", "seconds", "ocr2_observed", "ocr2_success"]
        with open(root / "records.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows({**r, "ocr2_observed": (r.get("ocr2") or {}).get("observed"),
                         "ocr2_success": (r.get("ocr2") or {}).get("success")} for r in allrecs)
    print("\n".join(lines))


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="glyphfix.experiments")
    sub = ap.add_subparsers(dest="cmd", required=True)
    default_prompts = str(PROJECT_ROOT / "data" / "prompts" / "core60.jsonl")

    def common(p, limit=None):
        p.add_argument("--out", required=True)
        p.add_argument("--prompts", default=default_prompts)
        p.add_argument("--limit", type=int, default=limit)
        p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[0])

    common(sub.add_parser("selfcheck"))
    p = sub.add_parser("three-tests"); common(p); p.add_argument("--seed", type=int, default=0)
    common(sub.add_parser("gen"), 30)
    p = sub.add_parser("groups"); common(p, 30)
    p.add_argument("--groups", type=lambda s: s.split(","), default=["P", "D", "C", "B"])
    common(sub.add_parser("ablations"), 12)
    p = sub.add_parser("sweep"); common(p, 10)
    p.add_argument("--params", type=lambda s: s.split(","), default=list(SWEEPS))
    p = sub.add_parser("denoise"); common(p, 10)
    p.add_argument("--values", type=lambda s: [float(x) for x in s.split(",")], default=[0.3, 0.5, 0.7, 0.9])
    common(sub.add_parser("summarize"))
    common(sub.add_parser("rescore"))
    common(sub.add_parser("calibrate"))
    common(sub.add_parser("crosscheck"))
    args = ap.parse_args(argv)
    fn = {"selfcheck": cmd_selfcheck, "three-tests": cmd_three_tests, "gen": cmd_gen, "groups": cmd_groups,
          "ablations": cmd_ablations, "sweep": cmd_sweep, "denoise": cmd_denoise, "summarize": cmd_summarize,
          "rescore": cmd_rescore, "calibrate": cmd_calibrate, "crosscheck": cmd_crosscheck}[args.cmd]
    fn(None if args.cmd == "summarize" else Context(), args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
