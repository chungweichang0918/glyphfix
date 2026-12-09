"""分析人工目視評分（make_human_eval.py 產生的網頁下載的 CSV）。

輸出：各組人工判定正確率、OCR 判定成功率、自然程度；D 與 P、C 的配對檢定；OCR 與人工判定不一致的圖。
用法：
  python scripts/analyze_human_eval.py --csv human_eval.csv --results results/gpu --out results/human_eval/human_eval.md
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

GROUPS = ["P", "D", "C"]


def load(csv_path: Path, results: Path) -> dict[str, dict[str, dict]]:
    """回傳 {group: {id: {"human": bool, "natural": int, "ocr": bool, "target":…, "observed":…}}}。"""
    data: dict[str, dict[str, dict]] = {g: {} for g in GROUPS}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not row["correct"] or not row["natural"]:
                continue
            g, key = row["group"], row["id"]
            rec = json.loads((results / g / f"{key}_rec.json").read_text(encoding="utf-8"))
            data[g][key] = {"human": row["correct"] == "yes", "natural": int(row["natural"]),
                            "ocr": bool(rec["success"]), "target": rec["target"], "observed": rec.get("observed"),
                            "note": row.get("note", "")}
    return data


def paired(data, a: str, b: str) -> dict:
    keys = sorted(set(data[a]) & set(data[b]))
    na = [data[a][k]["natural"] for k in keys]
    nb = [data[b][k]["natural"] for k in keys]
    n10 = sum(data[a][k]["human"] and not data[b][k]["human"] for k in keys)
    n01 = sum(data[b][k]["human"] and not data[a][k]["human"] for k in keys)
    out = {"n": len(keys), "nat_diff": mean(x - y for x, y in zip(na, nb)) if keys else 0.0,
           "nat_better": sum(x > y for x, y in zip(na, nb)), "nat_worse": sum(x < y for x, y in zip(na, nb)),
           "n10": n10, "n01": n01, "wilcoxon_p": None, "mcnemar_p": None}
    try:
        from scipy.stats import binomtest, wilcoxon
        diffs = [x - y for x, y in zip(na, nb)]
        out["wilcoxon_p"] = float(wilcoxon(diffs).pvalue) if any(diffs) else 1.0
        out["mcnemar_p"] = float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0
    except ImportError:
        pass
    return out


def fmt_p(p):
    return "—" if p is None else f"{p:.4f}"


def report(data) -> str:
    lines = ["# 人工目視評分結果（由 scripts/analyze_human_eval.py 產生）", "",
             "評分者 1 人（作者本人），盲測：P、D、C 三組結果以隨機順序標成甲、乙、丙，評分時不知道組別。",
             "範圍：A 組原圖 OCR 判定有錯的圖（原圖已正確的圖各組都沒有修改，不評）。", "",
             "## 各組結果", "",
             "| 組別 | 張數 | 人工判定正確 | OCR 判定成功 | 自然程度平均 | 自然程度中位數 |", "|---|---|---|---|---|---|"]
    for g in GROUPS:
        d = list(data[g].values())
        if not d:
            continue
        lines.append(f"| {g} | {len(d)} | {sum(x['human'] for x in d)}（{sum(x['human'] for x in d) / len(d):.3f}） | "
                     f"{sum(x['ocr'] for x in d)}（{sum(x['ocr'] for x in d) / len(d):.3f}） | "
                     f"{mean(x['natural'] for x in d):.2f} | {median(x['natural'] for x in d):g} |")
    lines += ["", "## 配對比較", "",
              "| 比較 | 配對數 | 自然程度平均差（前者 − 後者） | 前者較自然／後者較自然 | Wilcoxon p | 只有前者正確／只有後者正確 | McNemar p |",
              "|---|---|---|---|---|---|---|"]
    for a, b in [("D", "P"), ("D", "C"), ("P", "C")]:
        r = paired(data, a, b)
        lines.append(f"| {a} vs {b} | {r['n']} | {r['nat_diff']:+.2f} | {r['nat_better']}／{r['nat_worse']} | "
                     f"{fmt_p(r['wilcoxon_p'])} | {r['n10']}／{r['n01']} | {fmt_p(r['mcnemar_p'])} |")
    lines += ["", "## OCR 與人工判定的一致性", "",
              "| 組別 | 兩者都判正確 | 只有 OCR 判成功（OCR 高估） | 只有人工判正確（OCR 低估） | 兩者都判錯 |", "|---|---|---|---|---|"]
    disagree = []
    for g in GROUPS:
        d = data[g]
        if not d:
            continue
        both = sum(x["human"] and x["ocr"] for x in d.values())
        over = [k for k, x in d.items() if x["ocr"] and not x["human"]]
        under = [k for k, x in d.items() if x["human"] and not x["ocr"]]
        neither = sum(not x["human"] and not x["ocr"] for x in d.values())
        lines.append(f"| {g} | {both} | {len(over)} | {len(under)} | {neither} |")
        disagree += [(g, k, "OCR 高估") for k in over] + [(g, k, "OCR 低估") for k in under]
    if disagree:
        lines += ["", "不一致的圖：", "", "| 組別 | 圖 | 目標 | OCR 讀值 | 類型 | 備註 |", "|---|---|---|---|---|---|"]
        for g, k, kind in sorted(disagree, key=lambda t: (t[1], t[0])):
            x = data[g][k]
            lines.append(f"| {g} | {k} | {x['target']} | {x['observed']} | {kind} | {x['note']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--results", default="results/gpu")
    ap.add_argument("--out", default="results/human_eval/human_eval.md")
    args = ap.parse_args()
    data = load(Path(args.csv), Path(args.results))
    text = report(data)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
