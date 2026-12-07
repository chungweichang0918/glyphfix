"""Web App 核心邏輯：用合成後端 + 真實 RapidOCR 走一遍 生成 → 檢查 → 修正 → 參數比較。"""
import json

import pytest

from glyphfix.experiments import Context
from glyphfix.generation.fake import SyntheticBackend
from glyphfix.webapp import CHECK_COLUMNS, ROUND_COLUMNS, AppCore


@pytest.fixture(scope="module")
def core(cfg, tmp_path_factory):
    c = AppCore(Context(cfg, backend=SyntheticBackend(cfg)), real=False)
    c.out_dir = tmp_path_factory.mktemp("webapp")
    return c


def test_generate_inspect_repair(core):
    img, info = core.generate("體育館", "學校外牆的招牌", 0, inject="簡繁混用")
    assert img.ndim == 3 and "體育館" in info
    boxed, rows, summary = core.inspect("體育館", img)
    assert boxed.shape == img.shape and len(rows) == 3 and len(rows[0]) == len(CHECK_COLUMNS)
    assert rows[0][3] == "簡繁混用" and rows[1][3] == "正確" and "CER" in summary
    final, gallery, rounds, status, log_path = core.repair("體育館", "學校外牆的招牌", img, 0, "D")
    assert "修正成功" in status and len(gallery) >= 4 and len(rounds[0]) == len(ROUND_COLUMNS)
    assert rounds[0][-1] == "接受"
    log = json.loads(open(log_path, encoding="utf-8").read())
    assert log["status"] == "success" and log["final"]["cer"] == 0
    _, rows2, _ = core.inspect("體育館", final)
    assert all(r[3] == "正確" for r in rows2)


def test_unsupported_and_errors(core):
    img, _ = core.generate("日月潭", "湖畔的指示牌", 0, inject="不注入錯誤")
    _, _, _, status, _ = core.repair("本週六下午兩點於活動中心舉辦社區環保講座", "公告", img, 0, "D")
    assert "不支援" in status
    with pytest.raises(ValueError):
        core.generate("", "x", 0)
    with pytest.raises(ValueError):
        core.compare("體育館", "x", 0, "denoise", None)


def test_compare(core):
    gallery, rows, note = core.compare("藥局", "街角的燈箱", 0, "steps")
    assert len(gallery) == 3 and len(rows) == 3 and "示範模式" in note
    img, _ = core.generate("藥局", "街角的燈箱", 0, inject="錯字")
    g2, r2, _ = core.compare("藥局", "街角的燈箱", 0, "denoise", img)
    assert len(g2) == 4 and r2[0][0] == "denoise=0.3"
