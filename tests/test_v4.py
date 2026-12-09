"""v4（2026-12-09）新增：未讀區塊、殘留舊字、不同方向的多行組合、筆畫粗細比對。"""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from glyphfix.classification.classify import (UNREAD, Thresholds, analyze, attach_unread, leftover_lines,
                                              select_line)
from glyphfix.detection.ocr import line_gaps, low_score_cells
from glyphfix.generation.base import SyntheticGenerator
from glyphfix.repair.glyph import is_variable, match_weight, render_glyph_in_box, stroke_width
from glyphfix.types import Box, ErrorType, OCRChar, OCRLine, OCRResult


@pytest.fixture(scope="module")
def gen(font, font_sc):
    return SyntheticGenerator(font, font_sc)


def _line(text, boxes, orientation="h"):
    chars = [OCRChar(c, 0.99, b) for c, b in zip(text, boxes)]
    return OCRLine(text, 0.99, Box.union(boxes), chars, orientation)


def _row(text, x0=100, y0=100, s=100):
    return _line(text, [Box(x0 + i * s, y0, x0 + (i + 1) * s, y0 + s) for i in range(len(text))])


def test_unread_same_row_becomes_extra(gen, font, variants):
    g = gen.render("日月潭", [], seed=1)
    boxes = [Box(*b) for b in g.meta["char_boxes"]]
    s = boxes[0].h
    extra = Box(boxes[-1].x1 + 5, boxes[-1].y0, boxes[-1].x1 + 5 + boxes[-1].w, boxes[-1].y1)
    ocr = OCRResult([_line("日月潭", boxes)], 0.0, [extra])
    a = analyze("日月潭", ocr, g.image, font, variants, Thresholds())
    assert a.observed == "日月潭" + UNREAD
    assert [e.type for e in a.errors] == [ErrorType.EXTRA_CHAR]
    assert a.errors[0].box == extra and s > 0


def test_unread_other_row_goes_first_and_makes_multi():
    line = _row("火鍋", x0=100, y0=300)
    above = [Box(100, 190, 200, 290), Box(200, 190, 300, 290)]
    out = attach_unread(line, above, [c.box for c in line.chars])
    assert out.text == UNREAD * 2 + "火鍋"
    assert out.layout == "multi"


def test_unread_ignored_when_overlapping_far_or_tiny():
    line = _row("日月潭")
    read = [c.box for c in line.chars]
    cands = [Box(110, 110, 190, 190),      # 和已讀的字重疊
             Box(600, 100, 700, 200),      # 離太遠（間隙 2 個字）
             Box(400, 100, 420, 120)]      # 太小
    assert attach_unread(line, cands, read).text == "日月潭"


def test_leftover_line_bigger_is_attached_smaller_is_not(variants):
    main = _row("濱海公路", x0=20, y0=530, s=100)
    old = _line("滨海", [Box(150, 50, 410, 280), Box(150, 280, 410, 520)], "v")
    sub = _row("濱海", x0=60, y0=470, s=50)          # 小一號的副標
    left = leftover_lines(main, [main, old, sub], "濱海公路", variants)
    assert left == [old]
    out = attach_unread(main, [], [], left)
    assert out.text == "滨海濱海公路"


def test_mixed_orientation_combo_selected(variants):
    col = _line("濱海", [Box(150, 50, 400, 290), Box(150, 290, 400, 530)], "v")
    row = _line("公路", [Box(100, 560, 320, 760), Box(320, 560, 540, 760)], "h")
    best = select_line("濱海公路", OCRResult([col, row]), variants)
    assert best.text == "濱海公路" and best.layout == "multi"


def test_line_gaps_finds_unread_cell_with_ink():
    img = np.full((200, 400, 3), 255, np.uint8)
    img[60:140, 20:90] = 0          # 第一格有墨水，但 OCR 沒讀到
    img[60:140, 120:190] = 0
    img[60:140, 220:290] = 0
    line = OCRLine("月潭", 0.9, Box(10, 50, 300, 150),
                   [OCRChar("月", .9, Box(110, 50, 200, 150)), OCRChar("潭", .9, Box(210, 50, 300, 150))], "h")
    cells = line_gaps(line, img, True)
    assert len(cells) == 1 and cells[0].x0 == 10 and cells[0].x1 <= 110
    assert line_gaps(line, img, False) == []       # 沒有單字框時不判斷


def test_low_score_cells_split_by_char_size():
    cells = low_score_cells(Box(0, 0, 300, 100), 100.0)
    assert len(cells) == 3 and cells[1] == Box(100, 0, 200, 100)


def test_stroke_width_of_bar():
    m = np.zeros((100, 100), bool)
    m[20:80, 40:52] = True            # 寬 12 像素的直筆畫
    assert 9 <= stroke_width(m) <= 14


def test_match_weight_picks_heavy_for_heavy_reference(font):
    if not is_variable(font):
        pytest.skip("字型不是可變字型")
    heavy = np.asarray(render_glyph_in_box("國", font, 200, 200, fill=1.0, weight=900)) < 128
    light = np.asarray(render_glyph_in_box("國", font, 200, 200, fill=1.0, weight=200)) < 128
    assert match_weight("日", font, 200, 200, stroke_width(heavy)) >= 700
    assert match_weight("日", font, 200, 200, stroke_width(light)) <= 400
    assert match_weight("日", font, 200, 200, 0.0) is None


def test_text_mask_includes_extra_boxes(cfg, font):
    from glyphfix.classification.classify import Analysis
    from glyphfix.detection.ocr import StaticOCREngine
    from glyphfix.pipeline import GlyphFixPipeline
    from glyphfix.repair.inpainters import GlyphPasteInpainter
    from glyphfix.types import CharError

    p = GlyphFixPipeline(cfg, StaticOCREngine([OCRResult([])]), GlyphPasteInpainter(font), font)
    a = Analysis("日", "日□", None, [Box(0, 0, 10, 10)],
                 [CharError(ErrorType.EXTRA_CHAR, None, None, UNREAD, Box(20, 0, 30, 10))])
    m = p.text_mask(a, (40, 40))
    assert m[5, 5] and m[5, 25] and not m[30, 30]


def test_clipped_estimate_redistributes_row():
    from glyphfix.classification.classify import _fit_clipped_runs

    boxes = [Box(-200, 60, 100, 450), Box(100, 60, 400, 450), Box(400, 60, 700, 450), Box(120, 460, 400, 700)]
    out = _fit_clipped_runs(boxes, [True, False, False, False], 768, 768)
    assert out[0] == Box(100, 60, 300, 450) and out[2] == Box(500, 60, 700, 450)
    assert out[3] == boxes[3]


def test_drop_specks_removes_far_dot_only():
    from glyphfix.repair.glyph import drop_specks

    m = np.zeros((200, 200), bool)
    m[60:180, 60:70] = True          # 筆畫
    m[60:70, 60:180] = True
    m[100:104, 120:124] = True       # 字內的小點：保留
    m[2:6, 2:6] = True               # 遠處的釘子：去掉
    d = drop_specks(m)
    assert d[101, 121] and not d[3, 3] and d[65, 100]
