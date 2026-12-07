import copy

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glyphfix.config import PROJECT_ROOT
from glyphfix.data.dataset import build_record, difficulty_rule, load_jsonl, validate_records

DEMO = PROJECT_ROOT / "data" / "prompts" / "demo20.jsonl"


def test_demo20_valid(font, variants):
    recs = load_jsonl(DEMO)
    assert len(recs) == 20
    assert validate_records(recs, font, variants) == []
    assert {r["difficulty"] for r in recs} <= {1, 2, 3}
    for r in recs:
        assert r["target_text"] in r["prompt"]


def test_schema_rejects_bad_records(font, variants):
    r = load_jsonl(DEMO)[0]
    bad = copy.deepcopy(r)
    bad["id"] = "x1"
    bad["tags"] = ["not_a_tag"]
    errs = validate_records([bad, copy.deepcopy(r), copy.deepcopy(r)], font, variants)
    assert any("id" in e for e in errs) and any("not_a_tag" in e for e in errs)
    assert any("重複" in e for e in errs)
    wrong = copy.deepcopy(r)
    wrong["difficulty"] = 3 if r["difficulty"] != 3 else 1
    assert any("difficulty" in e for e in validate_records([wrong], font, variants))


def test_annotation_shape(font, variants):
    r = copy.deepcopy(load_jsonl(DEMO)[1])  # 體育館
    ann = {"image_id": "tw-0002_A_s0", "group": "A", "seed": 0, "iteration": 0, "annotator": "a1",
           "human_text": "体育館", "annotated_at": "2026-11-05",
           "char_labels": [{"index": 0, "label": "st_mixed", "observed": "体", "certainty": 3},
                           {"index": 1, "label": "correct"}, {"index": 2, "label": "correct"}]}
    r["annotations"] = [ann]
    assert validate_records([r], font, variants) == []
    ann2 = copy.deepcopy(ann)
    ann2["char_labels"] = ann2["char_labels"][:2]
    r["annotations"] = [ann2]
    assert any("char_labels" in e for e in validate_records([r], font, variants))


def test_difficulty_rule():
    base = {"char_count": 3, "high_complexity_chars": [], "st_confusable_chars": []}
    assert difficulty_rule(base, []) == 1
    hard = {"char_count": 8, "high_complexity_chars": ["鬱", "龜"], "st_confusable_chars": ["鬱", "龜"]}
    assert difficulty_rule(hard, ["rare"]) == 3


def test_build_record(font, variants):
    r = build_record("tw-0999", "颱風", "測試場景描述", ["screen"], font, variants)
    assert r["auto"]["simplified_forms"] == {"颱": "台", "風": "风"}
    assert "st_confusable" in r["tags"] and r["annotations"] == []


def test_rapidocr_distinguishes_traditional_and_simplified(font, font_sc):
    """實際載入 RapidOCR（CPU）確認能分辨繁簡字形——簡繁混淆率的前提。"""
    from glyphfix.detection.ocr import RapidOCREngine

    img = Image.new("RGB", (520, 240), "white")
    d = ImageDraw.Draw(img)
    d.text((20, 20), "體育館", font=ImageFont.truetype(font, 72), fill="black")
    d.text((20, 130), "体育馆", font=ImageFont.truetype(font_sc, 72), fill="black")
    res = RapidOCREngine().read(np.asarray(img))
    texts = sorted(ln.text for ln in res.lines)
    assert texts == sorted(["體育館", "体育馆"])
    assert all(len(ln.chars) == 3 for ln in res.lines)
