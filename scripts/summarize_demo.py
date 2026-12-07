"""彙總 `glyphfix demo` 的輸出（合成樣本），產生可行性報告用的表格。

用法：python scripts/summarize_demo.py results/runs/demo_typed_s0 [results/runs/demo_typed_s1 ...]
注意：這些數字來自「程式合成並刻意注入錯誤」的樣本，只證明流程可運作，
不代表真實生成模型的錯誤率或修正效果。
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from glyphfix.classification.variants import VariantTable
from glyphfix.config import load_config
from glyphfix.evaluation.metrics import corpus_cer, corpus_st_confusion_rate


def main(dirs: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    v = VariantTable(load_config()["acceptable_variants"])
    rows = []
    for d in dirs:
        rows += json.loads((Path(d) / "summary.json").read_text(encoding="utf-8"))
    inj = [r for r in rows if r["injected"]]
    clean = [r for r in rows if not r["injected"]]
    det_ok = sum(1 for r in inj if r["detected_first"] and r["detected_first"][0] == r["injected"][0])
    det_any = sum(1 for r in inj if r["injected"][0] in r["detected_first"])
    missed = sum(1 for r in inj if not r["detected_first"])
    fp_clean = sum(1 for r in clean if r["detected_first"])
    extra_fp = sum(max(0, len(r["detected_first"]) - 1) for r in inj)
    # 「已修正」只計入：有被偵測並修正（status 不是 already_correct）且最終 OCR CER=0。
    # 未被偵測的缺筆畫，OCR CER 雖為 0，但依真值仍是錯字，不算修正。
    fixed = sum(1 for r in inj if r["cer_final"] == 0 and r["status"] != "already_correct")
    pairs0 = [(r["target"], r["ocr_initial"]) for r in rows]
    pairs1 = [(r["target"], r["ocr_final"]) for r in rows]
    iters = [r["iters"] for r in inj]
    secs = [r["sec"] for r in rows]
    ssims = [r["min_ssim_bg"] for r in rows if r["min_ssim_bg"] is not None]
    conf = Counter((r["injected"][0], r["detected_first"][0] if r["detected_first"] else "（未偵測）") for r in inj)
    by_type = Counter(r["injected"][0] for r in inj)
    fixed_by_type = Counter(r["injected"][0] for r in inj
                            if r["cer_final"] == 0 and r["status"] != "already_correct")

    print(f"樣本數：{len(rows)}（注入錯誤 {len(inj)}，乾淨對照 {len(clean)}）")
    print(f"首輪主要錯誤類型判對：{det_ok}/{len(inj)}；類型出現在偵測清單中：{det_any}/{len(inj)}；完全未偵測：{missed}")
    print(f"乾淨樣本誤報：{fp_clean}/{len(clean)}；注入樣本的額外誤報錯誤數：{extra_fp}")
    print(f"偵測到並修正到 OCR CER=0：{fixed}/{len(inj)}")
    print(f"語料 CER（OCR 讀值）：修正前 {corpus_cer(pairs0, v):.4f} → 修正後 {corpus_cer(pairs1, v):.4f}")
    s0, s1 = corpus_st_confusion_rate(pairs0, v), corpus_st_confusion_rate(pairs1, v)
    print(f"語料簡繁混淆率：修正前 {s0:.4f} → 修正後 {s1:.4f}")
    print(f"注入樣本平均修正輪數：{sum(iters)/len(iters):.2f}；每張平均耗時：{sum(secs)/len(secs):.2f} 秒（CPU）")
    if ssims:
        print(f"每輪候選圖的文字區外 SSIM：最小 {min(ssims):.4f}，平均 {sum(ssims)/len(ssims):.4f}")
    print("\n| 注入類型 | 樣本數 | 修正後 CER=0 |")
    print("|---|---|---|")
    for t, n in sorted(by_type.items()):
        print(f"| {t} | {n} | {fixed_by_type[t]} |")
    print("\n| 注入類型 | 首輪判定 | 次數 |")
    print("|---|---|---|")
    for (a, b), n in sorted(conf.items()):
        print(f"| {a} | {b} | {n} |")
    status = Counter(r["status"] for r in rows)
    print("\n狀態：", dict(status))


if __name__ == "__main__":
    main(sys.argv[1:])
