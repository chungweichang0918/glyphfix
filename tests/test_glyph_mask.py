import random

import numpy as np

from glyphfix.generation.base import _drop_component, _glyph_ink
from glyphfix.repair.glyph import compare_glyph, ink_mask, render_glyph_in_box
from glyphfix.repair.mask import boxes_to_mask, mask_area_ratio
from glyphfix.types import Box


def _to_img(ink):
    return np.where(ink, 0, 255).astype(np.uint8)


def test_template_size_and_ink(font):
    t = render_glyph_in_box("鬱金香", font, 300, 100)
    assert t.size == (300, 100)
    ink = np.asarray(t) < 128
    assert 0.05 < ink.mean() < 0.6
    cols = np.nonzero(ink.any(0))[0]
    assert cols.min() > 0 and cols.max() < 299         # 不超出邊界


def test_ink_polarity_light_text_on_dark():
    img = np.full((40, 40), 20, np.uint8)
    img[10:30, 18:22] = 230                               # 淺色細筆畫
    m = ink_mask(img)
    assert m[20, 20] and not m[0, 0]


def test_compare_same_char(font):
    crop = _to_img(_glyph_ink("體", font, 96))
    m = compare_glyph(crop, "體", font)
    assert m.precision > 0.95 and m.recall > 0.95


def test_compare_missing_stroke_is_subset(font, cfg):
    ink = _glyph_ink("濱", font, 96)
    dropped = _drop_component(ink, random.Random(2))   # 種子 2 會刪掉較大的筆畫塊
    assert dropped.sum() < ink.sum()
    m = compare_glyph(_to_img(dropped), "濱", font, cfg["classification"]["glyph_tolerance_px"])
    c = cfg["classification"]
    assert m.precision >= c["subset_precision"]
    assert m.recall < c["missing_recall_max"]


def test_compare_different_char_low(font):
    m = compare_glyph(_to_img(_glyph_ink("日", font, 96)), "鬱", font)
    assert m.f1 < 0.6


def test_mask_dilation_and_clip():
    m = boxes_to_mask((100, 50), [Box(10, 10, 30, 30)], dilation=0.5)
    ys, xs = np.nonzero(m)
    assert xs.min() == 0 and xs.max() == 39 and ys.min() == 0 and ys.max() == 39
    assert mask_area_ratio(m) == (40 * 40) / (100 * 50)


def test_mask_feather_stays_inside():
    hard = boxes_to_mask((60, 60), [Box(10, 10, 50, 50)])
    soft = boxes_to_mask((60, 60), [Box(10, 10, 50, 50)], feather_px=5)
    assert (soft[hard == 0] == 0).all()                    # 羽化不外溢
    assert soft[30, 30] == 1.0 and 0 < soft[10, 30] < 1
