import numpy as np
import pytest

from glyphfix.classification.variants import VariantTable, is_cjk, to_simplified_char
from glyphfix.evaluation.alignment import align, edit_distance
from glyphfix.evaluation.metrics import (
    cer, corpus_cer, corpus_st_confusion_rate, ssim_outside_mask, st_confusion_count, st_confusion_rate,
)


# ---------- 對齊 ----------
def test_align_identical():
    ops = align("體育館", "體育館")
    assert [o.op for o in ops] == ["match"] * 3


def test_align_sub_del_ins():
    assert [o.op for o in align("體育館", "体育館")] == ["sub", "match", "match"]
    assert [o.op for o in align("體育館", "體館")] == ["match", "del", "match"]
    ops = align("藥局", "藥局局")
    assert [o.op for o in ops].count("ins") == 1 and edit_distance("藥局", "藥局局") == 1


def test_align_empty_pred():
    ops = align("日月潭", "")
    assert [o.op for o in ops] == ["del"] * 3
    assert [o.t_idx for o in ops] == [0, 1, 2]


def test_align_custom_equal():
    v = VariantTable({"臺": ["台"]})
    assert [o.op for o in align("臺北", "台北", v.is_acceptable)] == ["match", "match"]


# ---------- 簡繁 ----------
def test_simplified_and_cjk():
    assert to_simplified_char("體") == "体"
    assert to_simplified_char("颱") == "台"
    assert to_simplified_char("日") == "日"
    assert is_cjk("體") and not is_cjk("A") and not is_cjk("體育")


def test_variant_table(variants):
    assert variants.is_acceptable("臺", "台")
    assert not variants.is_confusable("臺")          # 簡化形「台」在白名單內 → 不算可混淆
    assert variants.is_confusable("颱")              # 颱→台 仍是簡化
    assert variants.is_st_confusion("颱", "台")
    assert variants.confusable_chars("圖書館圖") == ["圖", "書", "館"]


# ---------- CER ----------
def test_cer_basic(variants):
    assert cer("體育館", "體育館") == 0
    assert cer("體育館", "体育馆") == pytest.approx(2 / 3)
    assert cer("藥局", "") == 1.0
    assert cer("藥局", "藥局藥局") == 1.0                # 兩個插入 / 2
    assert cer("臺北", "台北", variants) == 0          # 可接受異體字
    assert cer("臺北", "台北") == 0.5                   # 不給白名單時仍算錯
    with pytest.raises(ValueError):
        cer("", "x")


def test_corpus_cer(variants):
    pairs = [("體育館", "体育馆"), ("藥局", "藥局")]
    assert corpus_cer(pairs, variants) == pytest.approx(2 / 5)


# ---------- 簡繁混淆率 ----------
def test_stcr(variants):
    assert st_confusion_rate("體育館", "体育馆", variants) == 1.0   # 體、館 皆可混淆且皆寫成簡體
    assert st_confusion_rate("體育館", "体育館", variants) == 0.5
    assert st_confusion_rate("體育館", "休育館", variants) == 0.0   # 錯字但非簡化字
    assert st_confusion_rate("日月潭", "日月潭", variants) is None  # 無可混淆字 → 不納入
    assert st_confusion_rate("颱風警報", "台风警报", variants) == 1.0
    assert st_confusion_rate("臺北車站", "台北车站", variants) == 1.0  # 臺→台 不算，車→车 算；分母只有「車」
    c = st_confusion_count("臺北車站", "台北车站", variants)
    assert (c.confused, c.confusable) == (1, 1)


def test_stcr_alignment_shift(variants):
    # 漏一字後，後面的字仍要正確對齊，不可把位移誤算成混淆
    assert st_confusion_rate("讀書會報名", "讀会報名", variants) == pytest.approx(1 / 4)


def test_corpus_stcr(variants):
    pairs = [("體育館", "体育館"), ("日月潭", "日月潭"), ("藥局", "药局")]
    assert corpus_st_confusion_rate(pairs, variants) == pytest.approx(2 / 3)
    assert corpus_st_confusion_rate([("日月潭", "日")], variants) is None


# ---------- 遮罩外 SSIM ----------
def test_ssim_outside_mask():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), bool)
    mask[20:40, 20:40] = True
    b = a.copy()
    b[mask] = 0                                   # 只改遮罩內
    assert ssim_outside_mask(a, a, mask) == pytest.approx(1.0)
    inside_only = ssim_outside_mask(a, b, mask)
    c = a.copy()
    c[:10] = 0                                    # 改遮罩外
    assert ssim_outside_mask(a, c, mask) < 0.9
    assert inside_only > ssim_outside_mask(a, c, mask)
    with pytest.raises(ValueError):
        ssim_outside_mask(a, a[:10], mask)
