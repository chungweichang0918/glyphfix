"""命令列介面。

  glyphfix build-prompts     由 demo20_source.yaml 產生 demo20.jsonl（計算自動欄位）
  glyphfix validate-data     驗證 JSONL 是否符合 schema 與難度規則
  glyphfix template          從目標文字產生字形模板 PNG
  glyphfix make-samples      合成「注入錯誤」的測試圖（只用來驗證後段流程）
  glyphfix run               對單張圖片執行閉環修正
  glyphfix demo              對合成樣本批次執行閉環，輸出彙總表
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from glyphfix.config import PROJECT_ROOT, load_config, resolve_font
from glyphfix.classification.variants import VariantTable
from glyphfix.types import ErrorType


def _ctx(args):
    cfg = load_config(args.config)
    return cfg, resolve_font(cfg, "traditional"), VariantTable(cfg.get("acceptable_variants"))


def cmd_build_prompts(args) -> int:
    from glyphfix.data.dataset import build_record, validate_records, write_jsonl

    cfg, font, variants = _ctx(args)
    rows = yaml.safe_load(Path(args.source).read_text(encoding="utf-8"))
    recs = [build_record(r["id"], r["target"], r["scene"], r.get("tags", []), font, variants) for r in rows]
    errs = validate_records(recs, font, variants)
    if errs:
        print("\n".join(errs))
        return 1
    write_jsonl(recs, args.out)
    print(f"寫入 {len(recs)} 筆 → {args.out}")
    for r in recs:
        print(f"{r['id']} {r['target_text']:<6} 難度={r['difficulty']} 可混淆={''.join(r['auto']['st_confusable_chars']) or '-'}"
              f" 高複雜={''.join(r['auto']['high_complexity_chars']) or '-'} 複雜度={r['auto']['complexity']}")
    return 0


def cmd_validate(args) -> int:
    from glyphfix.data.dataset import load_jsonl, validate_records

    cfg, font, variants = _ctx(args)
    recs = load_jsonl(args.path)
    errs = validate_records(recs, font, variants)
    for e in errs:
        print("✗", e)
    print(f"{len(recs)} 筆資料，{len(errs)} 個錯誤")
    return 1 if errs else 0


def cmd_template(args) -> int:
    from glyphfix.repair.glyph import render_glyph_in_box

    cfg, font, _ = _ctx(args)
    w = args.height * len(args.text)
    render_glyph_in_box(args.text, font, w, args.height).save(args.out)
    print(f"字形模板 {args.text!r} {w}x{args.height} → {args.out}")
    return 0


def _inject_plan(records, variants):
    """為每筆資料決定要注入的錯誤（決定性規則，可重現）：
    第 5、10、15、20 筆不注入（乾淨對照組），其餘依序輪替四種錯誤類型。"""
    cycle = [ErrorType.ST_MIXED, ErrorType.MISSING_STROKE, ErrorType.WRONG_CHAR, ErrorType.FAKE_CHAR]
    out, k = [], 0
    for i, r in enumerate(records):
        if (i + 1) % 5 == 0:
            out.append([])
            continue
        et = cycle[k % 4]
        k += 1
        conf = [j for j, ch in enumerate(r["target_text"]) if variants.is_confusable(ch)]
        if et == ErrorType.ST_MIXED and not conf:
            et = ErrorType.WRONG_CHAR
        idx = conf[0] if et == ErrorType.ST_MIXED else (len(r["target_text"]) - 1 if i % 2 else 0)
        out.append([{"index": idx, "type": et.value}])
    return out


def cmd_make_samples(args) -> int:
    from glyphfix.data.dataset import load_jsonl
    from glyphfix.generation.base import SyntheticGenerator

    cfg, font, variants = _ctx(args)
    gen = SyntheticGenerator(font, resolve_font(cfg, "simplified"))
    recs = load_jsonl(args.prompts)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for r, inj in zip(recs, _inject_plan(recs, variants)):
        g = gen.render(r["target_text"], inj, seed=args.seed)
        Image.fromarray(g.image).save(out / f"{r['id']}_s{args.seed}.png")
        (out / f"{r['id']}_s{args.seed}.json").write_text(json.dumps(g.meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{r['id']} {r['target_text']} 注入={inj or '無'} 實際渲染={''.join(x[0] for x in g.meta['rendered'])}")
    return 0


def _pipeline(cfg, font, typed=True):
    from glyphfix.detection.ocr import make_engine
    from glyphfix.pipeline import GlyphFixPipeline
    from glyphfix.repair.inpainters import GlyphPasteInpainter

    return GlyphFixPipeline(cfg, make_engine(cfg), GlyphPasteInpainter(font), font, use_type_strategy=typed)


def cmd_run(args) -> int:
    from glyphfix.pipeline import save_run

    cfg, font, _ = _ctx(args)
    pipe = _pipeline(cfg, font, not args.untyped)
    img = np.asarray(Image.open(args.image).convert("RGB"))
    res = pipe.run(args.target, img)
    p = save_run(res, args.out, Path(args.image).stem, img, {"target": args.target, "image": args.image})
    print(json.dumps({k: v for k, v in res.to_log().items() if k != "iterations"}, ensure_ascii=False, indent=1))
    print("紀錄 →", p)
    return 0


def cmd_demo(args) -> int:
    from glyphfix.data.dataset import load_jsonl
    from glyphfix.pipeline import save_run

    cfg, font, _ = _ctx(args)
    pipe = _pipeline(cfg, font, not args.untyped)
    recs = load_jsonl(args.prompts)
    rows = []
    for r in recs:
        stem = f"{r['id']}_s{args.seed}"
        meta = json.loads((Path(args.samples) / f"{stem}.json").read_text(encoding="utf-8"))
        img = np.asarray(Image.open(Path(args.samples) / f"{stem}.png").convert("RGB"))
        res = pipe.run(r["target_text"], img, r["prompt"], args.seed)
        save_run(res, args.out, stem, img, {"id": r["id"], "target": r["target_text"], "injected": meta["injected"]})
        detected = []
        if res.iterations:
            detected = [e["type"] for e in res.iterations[0]["analysis"]["errors"]]
        rows.append({
            "id": r["id"], "target": r["target_text"],
            "injected": [x["type"] for x in meta["injected"]],
            "detected_first": detected,
            "ocr_initial": res.initial_score.observed, "cer_initial": res.initial_score.cer,
            "ocr_final": res.final_score.observed, "cer_final": res.final_score.cer,
            "iters": len(res.iterations), "accepted": res.n_accepted,
            "min_ssim_bg": min([it["ssim_outside_text"] for it in res.iterations if "ssim_outside_text" in it], default=None),
            "status": res.status, "sec": round(res.elapsed_s, 2),
        })
        print(json.dumps(rows[-1], ensure_ascii=False))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="glyphfix")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = PROJECT_ROOT / "data"

    p = sub.add_parser("build-prompts")
    p.add_argument("--source", default=str(d / "prompts" / "demo20_source.yaml"))
    p.add_argument("--out", default=str(d / "prompts" / "demo20.jsonl"))
    p.set_defaults(fn=cmd_build_prompts)

    p = sub.add_parser("validate-data")
    p.add_argument("path", nargs="?", default=str(d / "prompts" / "demo20.jsonl"))
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("template")
    p.add_argument("text")
    p.add_argument("--height", type=int, default=128)
    p.add_argument("--out", default="template.png")
    p.set_defaults(fn=cmd_template)

    p = sub.add_parser("make-samples")
    p.add_argument("--prompts", default=str(d / "prompts" / "demo20.jsonl"))
    p.add_argument("--out", default=str(d / "samples"))
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_make_samples)

    p = sub.add_parser("run")
    p.add_argument("image")
    p.add_argument("--target", required=True)
    p.add_argument("--out", default=str(PROJECT_ROOT / "results" / "runs"))
    p.add_argument("--untyped", action="store_true", help="C 組：不分錯誤類型")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("demo")
    p.add_argument("--prompts", default=str(d / "prompts" / "demo20.jsonl"))
    p.add_argument("--samples", default=str(d / "samples"))
    p.add_argument("--out", default=str(PROJECT_ROOT / "results" / "runs" / "demo"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--untyped", action="store_true")
    p.set_defaults(fn=cmd_demo)

    args = ap.parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
