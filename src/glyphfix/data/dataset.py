"""測試集資料格式：載入、驗證、自動欄位計算與難度規則。

每筆資料一行 JSON（JSONL），格式由 data/prompts/schema.json 定義，可直接擴充到約 200 筆。
自動欄位（auto.*、difficulty）由程式計算，避免人工填錯；作者只需填 id、目標文字、場景與作者標籤。
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import jsonschema
import numpy as np
from skimage.morphology import skeletonize

from glyphfix.classification.variants import VariantTable, is_cjk
from glyphfix.repair.glyph import render_glyph_in_box

SCHEMA_PATH = Path(__file__).resolve().parents[3] / "data" / "prompts" / "schema.json"
PROMPT_TEMPLATE = "{scene}。畫面中清楚寫著繁體中文「{target}」，使用臺灣正體字，字形完整、筆畫清晰。"

# 字形複雜度門檻。以 demo 字元的實測分佈人工設定（見 results/feasibility-report.md），屬於假設值。
HIGH_COMPLEXITY = 33


@lru_cache(maxsize=8192)
def complexity_proxy(ch: str, font_path: str) -> int:
    """筆畫複雜度代理值 = 骨架端點數 + 骨架交叉像素數 // 2（字形渲染為 128×128）。

    筆畫越多，端點與交叉越多，因此與總筆畫數正相關，但不是筆畫數本身；
    正式資料集計畫改用 Unicode Unihan 的 kTotalStrokes 欄位（待取得），此代理值僅供原型使用。
    """
    import cv2

    g = np.asarray(render_glyph_in_box(ch, font_path, 128, 128)) < 128
    s = skeletonize(g).astype(np.uint8)
    nb = cv2.filter2D(s, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - s
    endpoints = int(((s == 1) & (nb == 1)).sum())
    junctions = int(((s == 1) & (nb >= 3)).sum())
    return endpoints + junctions // 2


def compute_auto(target: str, font_path: str, variants: VariantTable) -> dict[str, Any]:
    comp = {ch: complexity_proxy(ch, font_path) for ch in dict.fromkeys(target) if is_cjk(ch)}
    return {
        "char_count": len(target),
        "st_confusable_chars": variants.confusable_chars(target),
        "simplified_forms": {c: variants.simplified_of(c) for c in variants.confusable_chars(target)},
        "complexity": comp,
        "high_complexity_chars": [c for c, v in comp.items() if v >= HIGH_COMPLEXITY],
    }


def difficulty_rule(auto: dict[str, Any], tags: Iterable[str]) -> int:
    """難度 1–3。分數 = (字數≥5) + (字數≥8) + (高複雜字≥1) + (高複雜字≥2) + (罕用字) + (可混淆字≥2)
    分數 ≤1 → 1（易）；≤3 → 2（中）；其餘 → 3（難）。"""
    n = auto["char_count"]
    hc = len(auto["high_complexity_chars"])
    conf = len(auto["st_confusable_chars"])
    score = (n >= 5) + (n >= 8) + (hc >= 1) + (hc >= 2) + ("rare" in set(tags)) + (conf >= 2)
    return 1 if score <= 1 else 2 if score <= 3 else 3


def auto_tags(auto: dict[str, Any]) -> list[str]:
    t = []
    if auto["st_confusable_chars"]:
        t.append("st_confusable")
    else:
        t.append("no_st_variant")
    if auto["high_complexity_chars"]:
        t.append("high_complexity")
    return t


def build_record(rid: str, target: str, scene: str, author_tags: list[str], font_path: str,
                 variants: VariantTable, source_note: str = "") -> dict[str, Any]:
    auto = compute_auto(target, font_path, variants)
    tags = sorted(set(author_tags) | set(auto_tags(auto)))
    return {
        "id": rid,
        "target_text": target,
        "scene": scene,
        "prompt": PROMPT_TEMPLATE.format(scene=scene, target=target),
        "difficulty": difficulty_rule(auto, tags),
        "tags": tags,
        "auto": auto,
        "source": {"type": "author_written", "license": "CC BY 4.0（預定）", "note": source_note},
        "annotations": [],
    }


def load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln} JSON 格式錯誤：{e}") from e
    return out


def validate_records(records: list[dict[str, Any]], font_path: str | None = None,
                     variants: VariantTable | None = None) -> list[str]:
    """回傳錯誤訊息清單（空清單代表通過）。檢查 schema、id 唯一、難度與規則一致。"""
    errs: list[str] = []
    schema = load_schema()
    v = jsonschema.Draft202012Validator(schema)
    ids = set()
    for r in records:
        rid = r.get("id", "?")
        for e in v.iter_errors(r):
            errs.append(f"{rid}: {e.json_path} {e.message}")
        if rid in ids:
            errs.append(f"{rid}: id 重複")
        ids.add(rid)
        if font_path and variants and "target_text" in r and "auto" in r:
            auto = compute_auto(r["target_text"], font_path, variants)
            if auto["st_confusable_chars"] != r["auto"].get("st_confusable_chars"):
                errs.append(f"{rid}: auto.st_confusable_chars 與重新計算結果不符")
            if difficulty_rule(auto, r.get("tags", [])) != r.get("difficulty"):
                errs.append(f"{rid}: difficulty 與規則不符")
        for a in r.get("annotations", []):
            labels = a.get("char_labels", [])
            if labels and len(labels) != len(r.get("target_text", "")):
                errs.append(f"{rid}/{a.get('image_id')}: char_labels 長度須等於目標字數")
    return errs


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
