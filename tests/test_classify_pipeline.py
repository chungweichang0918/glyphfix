"""分類規則與閉環流程：用合成圖 + 固定 OCR 結果，讓測試不依賴 OCR 模型。"""
import numpy as np
import pytest

from glyphfix.classification.classify import Thresholds, analyze
from glyphfix.detection.ocr import StaticOCREngine
from glyphfix.generation.base import SyntheticGenerator
from glyphfix.pipeline import GlyphFixPipeline
from glyphfix.repair.inpainters import GlyphPasteInpainter
from glyphfix.repair.strategy import build_plans, load_strategies
from glyphfix.types import Box, ErrorType, OCRChar, OCRLine, OCRResult


def ocr_from_meta(text, meta, scores=None):
    boxes = [Box(*b) for b in meta["char_boxes"]]
    if len(text) != len(boxes):  # 字數不同時：依序取前 n 個框
        boxes = boxes[: len(text)]
    scores = scores or [0.99] * len(text)
    chars = [OCRChar(c, s, b) for c, s, b in zip(text, scores, boxes)]
    return OCRResult([OCRLine(text, 0.99, Box.union(boxes), chars)])


@pytest.fixture(scope="module")
def gen(font, font_sc):
    return SyntheticGenerator(font, font_sc)


def run_analyze(gen, font, variants, target, inject, ocr_text, scores=None):
    g = gen.render(target, inject, seed=1)
    a = analyze(target, ocr_from_meta(ocr_text, g.meta, scores), g.image, font, variants, Thresholds())
    return a, g


@pytest.mark.parametrize("target,inject,ocr_text,expected,rule", [
    ("體育館", [{"index": 0, "type": "st_mixed"}], "体育館", ErrorType.ST_MIXED, "R1"),
    ("衛生紙", [{"index": 0, "type": "wrong_char"}], "衡生紙", ErrorType.WRONG_CHAR, "R2"),
    ("濱海", [{"index": 0, "type": "missing_stroke", "pick": "largest"}], "濱海", ErrorType.MISSING_STROKE, "R6"),
])
def test_rules(gen, font, variants, target, inject, ocr_text, expected, rule):
    a, _ = run_analyze(gen, font, variants, target, inject, ocr_text)
    assert [e.type for e in a.errors] == [expected]
    assert a.errors[0].evidence["rule"] == rule
    assert a.errors[0].target_index == 0


def test_fake_char_low_confidence(gen, font, variants):
    # 假字：OCR 低信心地讀成別的字，字形既不像那個字、也不是目標字的子集 → R5
    a, _ = run_analyze(gen, font, variants, "日月潭", [{"index": 0, "type": "fake_char"}], "目月潭", [0.3, 0.99, 0.99])
    assert a.errors[0].type == ErrorType.FAKE_CHAR and a.errors[0].evidence["rule"] == "R5"


def test_deleted_char_with_ink_is_fake(gen, font, variants):
    # OCR 漏讀第 2 字，但字框內有墨水 → 假字（R7）
    g = gen.render("日月潭", [], seed=1)
    boxes = [Box(*b) for b in g.meta["char_boxes"]]
    ocr = OCRResult([OCRLine("日潭", 0.9, Box.union(boxes),
                             [OCRChar("日", .99, boxes[0]), OCRChar("潭", .99, boxes[2])])])
    a = analyze("日月潭", ocr, g.image, font, variants, Thresholds())
    assert [(e.type, e.target_index) for e in a.errors] == [(ErrorType.FAKE_CHAR, 1)]
    assert a.char_boxes[1] is not None


def test_no_ocr_line(gen, font, variants):
    g = gen.render("藥局", [], seed=1)
    a = analyze("藥局", OCRResult([]), g.image, font, variants, Thresholds())
    assert all(e.type == ErrorType.MISSING_CHAR for e in a.errors) and a.line is None


def test_clean_sample_no_errors(gen, font, variants):
    a, _ = run_analyze(gen, font, variants, "讀書會報名", [], "讀書會報名")
    assert a.errors == []


def test_strategy_word_scope_merges(gen, font, variants, cfg):
    a, g = run_analyze(gen, font, variants, "日月潭", [{"index": 0, "type": "fake_char"}], "目月潭", [0.3, 0.99, 0.99])
    st = load_strategies(cfg)
    plans = build_plans(a, st, {}, (768, 512))
    assert len(plans) == 1 and plans[0].glyph_text == "日月潭"        # 假字 → 整行重繪
    assert plans[0].denoise == cfg["strategies"]["fake_char"]["denoise"]
    plans2 = build_plans(a, st, {"t0": 99}, (768, 512))
    assert plans2 == []                                               # 超過重試上限


def test_strategy_escalation(cfg):
    st = load_strategies(cfg)[ErrorType.MISSING_STROKE]
    s2 = st.at_attempt(2)
    assert s2.denoise == pytest.approx(st.denoise + 2 * st.escalate["denoise"])
    assert s2.dilation > st.dilation


def _pipe(cfg, font, results):
    return GlyphFixPipeline(cfg, StaticOCREngine(results), GlyphPasteInpainter(font), font)


def test_pipeline_accepts_improvement(gen, font, cfg):
    g = gen.render("體育館", [{"index": 0, "type": "st_mixed"}], seed=2)
    pipe = _pipe(cfg, font, [ocr_from_meta("体育館", g.meta), ocr_from_meta("體育館", g.meta)])
    res = pipe.run("體育館", g.image)
    assert res.status == "success"
    assert res.initial_score.cer == pytest.approx(1 / 3) and res.final_score.cer == 0
    it = res.iterations[0]
    assert it["accepted"] and it["ssim_outside_text"] >= cfg["acceptance"]["min_ssim_outside"]
    # 遮罩外像素完全不變
    allowed = np.zeros(g.image.shape[:2], bool)
    b = it["plans"][0]["mask_box"]
    allowed[b[1]:b[3], b[0]:b[2]] = True
    assert (res.final_image[~allowed] == g.image[~allowed]).all()


def test_pipeline_rejects_no_gain_and_stops(gen, font, cfg):
    g = gen.render("體育館", [{"index": 0, "type": "st_mixed"}], seed=2)
    pipe = _pipe(cfg, font, [ocr_from_meta("体育館", g.meta)])   # 修了也讀不對
    res = pipe.run("體育館", g.image)
    assert res.status == "stopped_no_improvement"
    assert res.n_accepted == 0 and len(res.iterations) == cfg["loop"]["patience"]
    assert (res.final_image == g.image).all()                         # 被拒絕 → 保留原圖


def test_pipeline_rejects_background_damage(gen, font, cfg):
    g = gen.render("體育館", [{"index": 0, "type": "st_mixed"}], seed=2)

    class Destroyer:
        name = "destroyer"

        def inpaint(self, image, plans, prompt="", seed=0):
            return np.zeros_like(image), np.ones(image.shape[:2], bool)

    pipe = GlyphFixPipeline(cfg, StaticOCREngine([ocr_from_meta("体育館", g.meta), ocr_from_meta("體育館", g.meta)]),
                            Destroyer(), font)
    res = pipe.run("體育館", g.image)
    first = res.iterations[0]
    assert first["text_ok"] and not first["background_ok"] and not first["accepted"]


def test_untyped_strategy_uses_uniform_params(cfg, font):
    pipe = GlyphFixPipeline(cfg, StaticOCREngine([OCRResult([])]), GlyphPasteInpainter(font), font,
                            use_type_strategy=False)
    vals = {(s.mask_scope, s.denoise) for s in pipe.strategies.values()}
    assert len(vals) == 1


def test_non_cjk_noise_is_ignored(gen, font, variants):
    # OCR 把邊框讀成「]」：目標全是漢字時應忽略，不算多字
    g = gen.render("豐年祭", [], seed=1)
    boxes = [Box(*b) for b in g.meta["char_boxes"]]
    extra = Box(boxes[2].x1 + 2, boxes[2].y0, boxes[2].x1 + 20, boxes[2].y1)
    chars = [OCRChar(c, .99, b) for c, b in zip("豐年祭", boxes)] + [OCRChar("]", .6, extra)]
    ocr = OCRResult([OCRLine("豐年祭]", .95, Box.union(boxes + [extra]), chars)])
    a = analyze("豐年祭", ocr, g.image, font, variants, Thresholds())
    assert a.observed == "豐年祭" and a.errors == []


def test_keep_frames(gen, font, cfg):
    g = gen.render("體育館", [{"index": 0, "type": "st_mixed"}], seed=2)
    pipe = _pipe(cfg, font, [ocr_from_meta("体育館", g.meta), ocr_from_meta("體育館", g.meta)])
    res = pipe.run("體育館", g.image, keep_frames=True)
    assert len(res.frames) == 1 and res.frames[0]["accepted"]
    assert res.frames[0]["candidate"].shape == g.image.shape and res.frames[0]["mask"].any()
    assert res.first_analysis is not None and res.first_analysis.errors[0].type == ErrorType.ST_MIXED


def test_unsupported_long_text_is_reported(gen, font, cfg):
    g = gen.render("日月潭", [], seed=1)
    target = "本週六下午兩點於活動中心舉辦社區環保講座"          # 19 字，超過上限 16
    pipe = _pipe(cfg, font, [ocr_from_meta("日月潭", g.meta)])
    res = pipe.run(target, g.image)
    assert res.status == "unsupported_long_text" and (res.final_image == g.image).all()
    assert res.n_accepted == 0 and "不支援" in res.iterations[0]["note"]


def _vertical_image(font, chars, simplified_font=None, wrong=None):
    """白底直書：每字 100×100，由上往下排；wrong 指定要用簡體字型畫的位置。"""
    from PIL import Image as _I

    from glyphfix.repair.glyph import render_glyph_in_box

    img = _I.new("RGB", (400, 480), (250, 248, 240))
    boxes = []
    for i, ch in enumerate(chars):
        b = Box(150, 40 + 105 * i, 250, 140 + 105 * i)
        g = render_glyph_in_box(ch, simplified_font if i == wrong else font, b.w, b.h).convert("RGB")
        img.paste(g, (b.x0, b.y0))
        boxes.append(b)
    return np.asarray(img).copy(), boxes


def _vline(text, boxes, score=0.95):
    chars = [OCRChar(c, score, b) for c, b in zip(text, boxes)]
    return OCRLine(text, score, Box.union(boxes), chars, "v")


def test_vertical_text_is_repaired(font, font_sc, cfg):
    """直書（2026-12-05 起支援）：「体育館」直書，第 1 字簡繁混用 → 貼入正確字形後成功。"""
    img, boxes = _vertical_image(font, "體育館", font_sc, wrong=0)
    pipe = _pipe(cfg, font, [OCRResult([_vline("体育館", boxes)]), OCRResult([_vline("體育館", boxes)])])
    res = pipe.run("體育館", img)
    assert res.status == "success" and res.final_score.cer == 0
    assert res.first_analysis.line.layout == "v"
    assert res.first_analysis.errors[0].type == ErrorType.ST_MIXED
    # 修正只動第 1 字附近，第 3 字的區域不變
    b = boxes[2]
    assert (res.final_image[b.y0:b.y1, b.x0:b.x1] == img[b.y0:b.y1, b.x0:b.x1]).all()


def test_vertical_refine_keeps_boxes_in_column(font):
    from glyphfix.classification.classify import refine_char_boxes

    img, boxes = _vertical_image(font, "春風化")
    refined = refine_char_boxes(img, _vline("春風化", boxes))
    for r, b in zip(refined, boxes):
        assert abs((r.x0 + r.x1) / 2 - (b.x0 + b.x1) / 2) < 15 and r.h < 130
    assert all(refined[i].y1 <= refined[i + 1].y0 + 2 for i in range(2))


def test_merge_keeps_small_vertical_inscription_apart():
    """匾額：橫書主文字 + 左側小字直書落款，不可合併（Colab 實測的錯誤）；同列的碎片仍要合併。"""
    from glyphfix.detection.ocr import merge_row_lines

    main = [OCRChar(c, .99, Box(80 + 155 * i, 360, 230 + 155 * i, 556)) for i, c in enumerate("春風化雨")]
    sig = [OCRChar(c, .8, Box(55, 410 + 30 * i, 90, 435 + 30 * i)) for i, c in enumerate("女院任青")]
    a = OCRLine("春風", .99, Box.union([c.box for c in main[:2]]), main[:2], "h")
    b = OCRLine("化雨", .99, Box.union([c.box for c in main[2:]]), main[2:], "h")
    s = OCRLine("女院任青", .8, Box.union([c.box for c in sig]), sig, "v")
    out = merge_row_lines([s, b, a])
    assert sorted(l.text for l in out) == ["女院任青", "春風化雨"]


def test_multiline_text_uses_all_lines(cfg, variants):
    """長公告被排成多行：要把相鄰的行依閱讀順序接起來，而不是只取第一行。"""
    from glyphfix.classification.classify import select_line

    def hline(text, y):
        chars = [OCRChar(c, .95, Box(80 + 100 * i, y, 178 + 100 * i, y + 110)) for i, c in enumerate(text)]
        return OCRLine(text, .95, Box.union([c.box for c in chars]), chars, "h")

    ocr = OCRResult([hline("本週六下午", 100), hline("兩點舉辦", 250), hline("營業時間", 600)])
    ln = select_line("本週六下午兩點舉辦", ocr, variants)
    assert ln.text == "本週六下午兩點舉辦" and ln.layout == "multi" and len(ln.parts) == 2


def test_two_column_vertical_reads_both_orders(variants):
    """直書兩欄：由右到左、由左到右都試，取較接近目標的順序。"""
    from glyphfix.classification.classify import select_line

    left = _vline("鬱金", [Box(100, 50, 200, 150), Box(100, 160, 200, 260)])
    right = _vline("香花展", [Box(300, 50, 400, 150), Box(300, 160, 400, 260), Box(300, 270, 400, 370)])
    ln = select_line("鬱金香花展", OCRResult([right, left]), variants)
    assert ln.text == "鬱金香花展" and ln.layout == "multi"


def test_grid_layout_read_row_by_row(variants):
    """網格排版：每列兩字（請勿／餵食／鴿子），OCR 偵測成兩欄（請餵鴿、勿食子）→ 要能逐列讀回原文。"""
    from glyphfix.classification.classify import select_line

    left = _vline("請餵鴿", [Box(100, 50 + 110 * i, 200, 150 + 110 * i) for i in range(3)])
    right = _vline("勿食子", [Box(210, 50 + 110 * i, 310, 150 + 110 * i) for i in range(3)])
    ln = select_line("請勿餵食鴿子", OCRResult([left, right]), variants)
    assert ln.text == "請勿餵食鴿子" and ln.layout == "multi"


def test_single_char_fragment_joins_vertical_column(variants):
    """直書「鹽酥」下方單獨偵測到的「雞」（單字行，方向不明）要能接在同一欄。"""
    from glyphfix.classification.classify import select_line

    col = _vline("鹽酥", [Box(100, 50, 200, 150), Box(100, 160, 200, 260)])
    one = OCRLine("雞", .9, Box(102, 300, 198, 400), [OCRChar("雞", .9, Box(102, 300, 198, 400))], "h")
    ln = select_line("鹽酥雞", OCRResult([col, one]), variants)
    assert ln.text == "鹽酥雞"


def test_multi_part_refine_follows_reading_order(font):
    """網格組合的字序與各行串接順序不同時，修正後的字框仍要對應到正確的字。"""
    from glyphfix.classification.classify import candidate_lines, refine_char_boxes

    img, boxes = _vertical_image(font, "春風化")
    a = _vline("春風", boxes[:2])
    b = OCRLine("化", .95, boxes[2], [OCRChar("化", .95, boxes[2])], "h")
    for ln in candidate_lines(OCRResult([a, b])):
        if len(ln.parts) > 1:
            refined = refine_char_boxes(img, ln)
            for c, r in zip(ln.chars, refined):
                assert abs((r.y0 + r.y1) / 2 - (c.box.y0 + c.box.y1) / 2) < 30


def test_grid_prefers_fuller_reading_on_tie(variants):
    """「盐」在上、「酥鸡」在下（Colab 實測圖）：「盐酥」與「盐酥鸡」編輯距離相同，要選對應較完整的「盐酥鸡」。"""
    from glyphfix.classification.classify import select_line

    col = _vline("盐酥", [Box(80, 60, 180, 160), Box(80, 200, 180, 300)])
    one = OCRLine("鸡", .9, Box(200, 200, 300, 300), [OCRChar("鸡", .9, Box(200, 200, 300, 300))], "h")
    ln = select_line("鹽酥雞", OCRResult([col, one]), variants)
    assert ln.text == "盐酥鸡"


def test_glyph_target_box_follows_layout():
    """字形框對齊相鄰字：橫書取整行高、直書取整欄寬、多行只用字框。"""
    from glyphfix.repair.inpainters import glyph_target_box
    from glyphfix.types import CharError, RepairPlan

    err = CharError(ErrorType.WRONG_CHAR, 0, "體", "体", Box(10, 10, 20, 20))
    g, ref = Box(10, 12, 20, 18), Box(0, 0, 100, 30)
    mk = lambda layout: RepairPlan(err, g, "體", g, 4.0, 0.5, 1, ref, layout)  # noqa: E731
    assert glyph_target_box(mk("h")).to_list() == [10, 0, 20, 30]
    assert glyph_target_box(mk("v")).to_list() == [0, 12, 100, 18]
    assert glyph_target_box(mk("multi")).to_list() == g.to_list()


def test_render_vertical_in_box_stacks_chars(font):
    """直書整欄重排：n 個字等分高度，每格都有墨水。"""
    from glyphfix.repair.glyph import ink_mask, render_vertical_in_box

    im = np.asarray(render_vertical_in_box("機車停車場", font, 80, 400))
    assert im.shape == (400, 80)
    ink = ink_mask(im)
    for i in range(5):
        assert ink[i * 80:(i + 1) * 80].sum() > 50


def test_vertical_missing_char_relayouts_column(font, cfg):
    """直書漏字（4 格畫了「機車停車」、目標 5 字）：整欄計畫用觀察到的欄範圍，並重排 5 個字。"""
    img, boxes = _vertical_image(font, "機車停車")
    pipe = _pipe(cfg, font, [OCRResult([_vline("機車停車", boxes)]),
                             OCRResult([_vline("機車停車場", boxes + [Box(150, 460, 250, 470)])])])
    res = pipe.run("機車停車場", img)
    plan = res.iterations[0]["plans"][0]
    col = Box.union(boxes)
    assert plan["glyph_text"] == "機車停車場" and plan["glyph_box"] == col.to_list()
    assert res.iterations[0]["accepted"] and res.final_score.cer == 0
    # 遮罩只在欄的範圍附近，欄外左右兩側不變
    assert (res.final_image[:, :100] == img[:, :100]).all()


def test_untyped_missing_char_outside_image_does_not_crash(font, cfg):
    """C 組（不分類型）直書漏字：逐字補字的估計框落在畫面外時不可當掉（2026-12-06 Colab 讀書會報名）。"""
    img, boxes = _vertical_image(font, "讀書會報")
    img = img[:446]                      # 第 5 字的估計位置（y≥446）完全在畫面外
    pipe = GlyphFixPipeline(cfg, StaticOCREngine([OCRResult([_vline("讀書會報", boxes)])] * 4),
                            GlyphPasteInpainter(font), font, use_type_strategy=False)
    res = pipe.run("讀書會報名", img)
    # v4 起：落在畫面外的估計框會和同一欄的字一起在畫面內平均重新切格（_fit_clipped_runs）
    assert res.first_analysis.errors[0].box.y1 <= img.shape[0]
    assert res.final_image.shape == img.shape
    assert res.status != "success"


def test_horizontal_word_plan_spans_ocr_range(cfg):
    """橫書整行重排：左右範圍含 OCR 讀到的整行（逐字框被擠在左側時，右邊的舊字也要蓋掉），上下仍用逐字框。"""
    from glyphfix.classification.classify import Analysis
    from glyphfix.repair.strategy import build_plans, load_strategies
    from glyphfix.types import CharError, OCRChar

    line = OCRLine("歡迎葭旅指导", 0.9, Box(10, 360, 760, 530),
                   [OCRChar(c, 0.9, Box(10 + 120 * i, 375, 120 + 120 * i, 520)) for i, c in enumerate("歡迎葭旅指导")], "h")
    boxes = [Box(14 + 100 * i, 375, 110 + 100 * i, 520) for i in range(6)]   # 逐字框只到 x=610
    err = CharError(ErrorType.FAKE_CHAR, 2, "蒞", "葭", boxes[2])
    a = Analysis("歡迎蒞臨指導", "歡迎葭旅指导", line, boxes, [err])
    plan = build_plans(a, load_strategies(cfg), {}, (768, 768))[0]
    assert plan.glyph_box.to_list() == [10, 375, 760, 520]


def test_group_b_records_are_not_redone_on_repair_version_change(tmp_path, cfg):
    """B 組（整張重生）不用修正程式：修正程式改版時不重跑（一次要 2 小時 GPU）。"""
    import json as _json

    from glyphfix.experiments import Context, generate_one, run_group_one
    from glyphfix.generation.fake import SyntheticBackend

    ctx = Context(cfg, backend=SyntheticBackend(cfg, error="st_mixed"))
    rec = {"id": "tw-0002", "target_text": "體育館", "scene": "學校外牆的招牌", "difficulty": 2, "tags": []}
    generate_one(ctx, rec, 0, tmp_path / "A")
    p = tmp_path / "B" / "tw-0002_s0_rec.json"
    p.parent.mkdir()
    p.write_text(_json.dumps({"id": "tw-0002", "seed": 0, "group": "B", "repair_version": 1, "舊": True}), encoding="utf-8")
    assert run_group_one(ctx, rec, 0, "B", tmp_path)["舊"] is True