"""Z-Image 後端（以假管線測試接線與裁切邏輯）與實驗腳本（以合成後端 + 固定 OCR 測試流程）。"""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from glyphfix.experiments import (Context, _reuse_baseline, bootstrap_ci, generate_one, paired_tests, run_group_one,
                                  select_stratified)
from glyphfix.generation.fake import SyntheticBackend, target_from_prompt
from glyphfix.generation.zimage import ZImageBackend, ZImageSettings, crop_region
from glyphfix.repair.inpainters import DiffusionInpainter
from glyphfix.types import Box, CharError, ErrorType, RepairPlan


class FakeScheduler:
    def __init__(self, shift=3.0):
        self.config = {"shift": shift}

    @classmethod
    def from_config(cls, config, **kw):
        return cls(kw.get("shift", config["shift"]))


class FakePipe:
    def __init__(self, fill=200):
        self.scheduler = FakeScheduler()
        self.kwargs = []
        self.fill = fill

    def __call__(self, **kw):
        self.kwargs.append(kw)
        return SimpleNamespace(images=[Image.new("RGB", (kw["width"], kw["height"]), (self.fill,) * 3)])


@pytest.fixture
def backend(monkeypatch):
    b = ZImageBackend(ZImageSettings(model_id="fake", device="cpu", dtype="fp32"), FakePipe(), FakePipe(10))
    b._base_shift = 3.0
    monkeypatch.setattr(b, "_generator", lambda seed: ("gen", seed))
    return b


def test_generate_passes_settings(backend):
    img = backend.generate("提示", seed=7, steps=4, guidance=2.0, size=1000, shift=6.0)
    kw = backend.pipe.kwargs[0]
    assert img.shape == (992, 992, 3)                         # 尺寸取 16 的倍數
    assert (kw["num_inference_steps"], kw["guidance_scale"], kw["generator"]) == (4, 2.0, ("gen", 7))
    assert backend.pipe.scheduler.config["shift"] == 6.0 and backend.inpaint_pipe.scheduler.config["shift"] == 6.0
    backend.generate("提示", seed=1)                           # 沒指定 shift → 還原預設
    assert backend.pipe.scheduler.config["shift"] == 3.0 and backend.calls == 2


def test_inpaint_only_changes_mask(backend):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (512, 768, 3), dtype=np.uint8)
    mask = np.zeros((512, 768), bool)
    mask[220:290, 300:380] = True
    out = backend.inpaint(img, mask, "提示", strength=0.5, seed=3)
    kw = backend.inpaint_pipe.kwargs[0]
    assert out.shape == img.shape and (out[~mask] == img[~mask]).all()
    assert (out[250, 340] == 10).all()                          # 遮罩中心已換成假管線的輸出
    assert kw["width"] % 16 == 0 and kw["height"] % 16 == 0 and max(kw["width"], kw["height"]) == 768
    assert kw["strength"] == 0.5 and kw["mask_image"].size == kw["image"].size
    assert kw["num_inference_steps"] >= 9


def test_inpaint_low_strength_keeps_two_steps(backend):
    img = np.zeros((256, 256, 3), np.uint8)
    mask = np.zeros((256, 256), bool); mask[100:140, 100:140] = True
    backend.inpaint(img, mask, "x", strength=0.1, seed=0)
    assert backend.inpaint_pipe.kwargs[0]["num_inference_steps"] >= 20
    assert (backend.inpaint(img, np.zeros((256, 256), bool), "x", 0.5, 0) == img).all()   # 空遮罩 → 原圖


def test_crop_region_aspect_and_bounds():
    mask = np.zeros((512, 768), bool); mask[240:270, 100:700] = True       # 很扁的整行遮罩
    r = crop_region(mask)
    assert 0 <= r.x0 < r.x1 <= 768 and 0 <= r.y0 < r.y1 <= 512
    assert r.h >= 0.45 * r.w and r.x0 <= 100 and r.x1 >= 700


def test_diffusion_inpainter_pastes_then_keeps_outside(backend, font):
    img = np.full((512, 768, 3), 230, np.uint8)
    box = Box(300, 220, 380, 290)
    plan = RepairPlan(CharError(ErrorType.WRONG_CHAR, 0, "體", "休", box), box.expand(0.15, 768, 512), "體", box,
                      0.9, 0.8, 0, box)
    out, allowed = DiffusionInpainter(backend, font).inpaint(img, [plan], "提示", 1)
    assert allowed.sum() > 0 and (out[~allowed] == img[~allowed]).all()
    init = np.asarray(backend.inpaint_pipe.kwargs[0]["image"])
    assert init.min() < 120                                      # 交給模型的初始圖已貼入深色字形
    assert backend.inpaint_pipe.kwargs[0]["strength"] == 0.8


def test_target_from_prompt_and_select():
    assert target_from_prompt("場景。畫面中清楚寫著繁體中文「體育館」，字形完整") == "體育館"
    assert target_from_prompt('scene. text "颱風"') == "颱風"
    recs = [{"id": f"tw-{i:04d}", "difficulty": d} for i, d in enumerate([1, 1, 2, 2, 2, 3, 3, 2, 1], 1)]
    sel = select_stratified(recs, 6)
    assert len(sel) == 6 and sorted(r["difficulty"] for r in sel) == [1, 1, 2, 2, 3, 3]
    assert select_stratified(recs, None) == recs


def test_stats_helpers():
    def rec(i, seed, cer, ok):
        return {"id": f"p{i}", "seed": seed, "cer": cer, "edits": int(cer * 4), "n_target": 4, "st_confused": 0,
                "st_confusable": 2, "success": ok, "model_calls": 1, "iterations": 0, "seconds": 1.0,
                "ssim_bg": 1.0, "lpips_bg": None}
    a = [rec(i, 0, 0.5, False) for i in range(8)]
    d = [rec(i, 0, 0.0, True) for i in range(8)]
    t = paired_tests(d, a)
    assert t["n_pairs"] == 8 and t["mean_cer_diff"] == -0.5 and t["a_only_success"] == 8 and t["mcnemar_p"] < 0.05
    lo, hi = bootstrap_ci(a + d, "cer", n_boot=200)
    assert lo <= 0.25 <= hi


def test_experiment_flow_with_synthetic_backend(tmp_path, cfg):
    """gen → P 組（只貼字形）→ B 組：用合成後端與真實 RapidOCR 跑一筆，確認紀錄欄位齊全且可續跑。"""
    ctx = Context(cfg, backend=SyntheticBackend(cfg, error="st_mixed"))
    rec = {"id": "tw-0002", "target_text": "體育館", "scene": "學校外牆的招牌", "difficulty": 2, "tags": []}
    a = generate_one(ctx, rec, 0, tmp_path / "A")
    assert a["group"] == "A" and a["cer"] > 0 and "st_mixed" in a["error_types"] and a["text_boxes"]
    assert generate_one(ctx, rec, 0, tmp_path / "A") == a                 # 已有結果 → 直接讀回
    p = run_group_one(ctx, rec, 0, "P", tmp_path)
    assert p["success"] and p["model_calls"] == 1 and p["ssim_bg"] > 0.97
    log = json.loads((tmp_path / "P" / "tw-0002_s0_log.json").read_text(encoding="utf-8"))
    assert log["status"] == "success"
    b = run_group_one(ctx, rec, 0, "B", tmp_path)
    assert b["model_calls"] >= 2 and "tried" in b
    assert run_group_one(ctx, rec, 1, "P", tmp_path) is None              # 沒有對應的 A 圖


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("GLYPHFIX_DEVICE", "mps")
    monkeypatch.setenv("GLYPHFIX_SIZE", "768")
    monkeypatch.delenv("GLYPHFIX_GEN_MODEL", raising=False)
    s = ZImageSettings().resolved()
    assert s.device == "mps" and s.model_id == "Tongyi-MAI/Z-Image-Turbo"     # Mac 用原版
    assert s.size == 768 and s.crop_long_side == 768
    monkeypatch.setenv("GLYPHFIX_DEVICE", "cuda")
    monkeypatch.delenv("GLYPHFIX_SIZE")
    s2 = ZImageSettings().resolved()
    assert s2.model_id.startswith("unsloth/") and s2.size == 1024              # Colab 用量化版


class FakeTextPipe:
    """模擬 ZImagePipeline.encode_prompt：每個提示回傳一個「向量」（這裡用字串長度代替）。"""

    def __init__(self):
        self.batches = []

    def encode_prompt(self, prompt, device=None, do_classifier_free_guidance=True):
        self.batches.append(list(prompt))
        out = [np.full((len(p) + 1, 4), len(p), np.float32) for p in prompt]
        for i, p in enumerate(prompt):            # 模擬 diffusers：就地把提示改寫成套上模板的文字
            prompt[i] = f"<|im_start|>user {p}<|im_end|>"
        return out, []


@pytest.fixture
def lowmem(monkeypatch):
    s = ZImageSettings(model_id="fake", device="mps", dtype="fp16", low_mem=True, embed_cache=None)
    b = ZImageBackend(s, text_pipe=FakeTextPipe())
    loads = []

    def load_pipes():
        loads.append(1)
        return FakePipe(), FakePipe(10)

    monkeypatch.setattr(b, "_load_diffusion_pipes", load_pipes)
    monkeypatch.setattr(b, "_generator", lambda seed: ("gen", seed))
    monkeypatch.setattr(b, "_free", lambda: None)
    b.loads = loads
    return b


def test_lowmem_uses_embeddings_not_prompt(lowmem):
    b = lowmem
    assert b.load().pipe is None                                   # 省記憶體模式不會先載入去噪模型
    assert b.precompute(["甲提示", "乙提示", "甲提示"]) == 2 and b.encode_loads == 1
    b.generate("甲提示", 0)
    kw = b.pipe.kwargs[0]
    assert kw["prompt"] is None and kw["prompt_embeds"][0].shape == (4, 4)
    assert "negative_prompt_embeds" not in kw and b.loads == [1]
    b.generate("乙提示", 1)                                         # 已快取 → 不再換文字編碼器
    assert b.encode_loads == 1 and b.loads == [1]


def test_lowmem_swaps_on_cache_miss_and_cfg(lowmem):
    b = lowmem
    b.generate("甲", 0)
    assert b.encode_loads == 1 and b.loads == [1]
    b.generate("新的提示", 0, guidance=2.0)                          # 沒快取 + CFG → 換上文字編碼器、連空白負向提示一起算
    assert b.encode_loads == 2 and b.loads == [1, 1]                # 去噪模型被釋放後重新載入
    assert "" in b.embeds and "negative_prompt_embeds" in b.pipe.kwargs[-1]
    img = np.zeros((256, 256, 3), np.uint8)
    mask = np.zeros((256, 256), bool); mask[100:140, 100:140] = True
    b.inpaint(img, mask, "甲", 0.6, 0)
    ikw = b.inpaint_pipe.kwargs[-1]
    assert ikw["prompt"] is None and ikw["prompt_embeds"][0].shape == (2, 4) and b.encode_loads == 2


def test_lowmem_default_on_mps(monkeypatch):
    monkeypatch.setenv("GLYPHFIX_DEVICE", "mps")
    monkeypatch.delenv("GLYPHFIX_LOW_MEM", raising=False)
    s = ZImageSettings().resolved()
    assert s.low_mem is True and s.embed_cache.endswith("embeds")
    monkeypatch.setenv("GLYPHFIX_DEVICE", "cuda")
    assert ZImageSettings().resolved().low_mem is False
    monkeypatch.setenv("GLYPHFIX_LOW_MEM", "1")
    assert ZImageSettings().resolved().low_mem is True


def test_commands_precompute_prompts(tmp_path, cfg):
    from glyphfix.experiments import cmd_gen, cmd_groups, prompt_of, repair_prompt_of

    class Recording(SyntheticBackend):
        def __init__(self, c):
            super().__init__(c, error="none")
            self.pre = []

        def precompute(self, prompts, negative=False):
            self.pre.append((list(prompts), negative))
            return len(prompts)

    b = Recording(cfg)
    ctx = Context(cfg, backend=b)
    recs = [{"id": "tw-0011", "target_text": "藥局", "scene": "街角的燈箱", "difficulty": 1, "tags": []},
            {"id": "tw-0017", "target_text": "日月潭", "scene": "湖畔的指示牌", "difficulty": 1, "tags": []}]
    path = tmp_path / "p.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    args = SimpleNamespace(prompts=str(path), limit=None, seeds=[0], out=str(tmp_path / "out"), groups=["P", "B"])
    cmd_gen(ctx, args)
    assert b.pre[0][0] == [prompt_of(r) for r in recs]                       # 生成前先算好全部提示
    cmd_groups(ctx, args)
    assert set(b.pre[1][0]) == {repair_prompt_of(r) for r in recs} | {prompt_of(r) for r in recs}


def test_inpaint_pipe_built_without_float32_cast(monkeypatch):
    """diffusers 的 from_pipe(pipe) 沒指定 dtype 時會把共用元件轉成 fp32（2026-12-05 Colab 重繪失敗的原因）。
    重繪管線必須直接用同一組元件建構，且 VAE 型別不一致時要統一。"""
    import sys
    import types

    torch = pytest.importorskip("torch")
    vae = torch.nn.Conv2d(3, 4, 3).to(torch.bfloat16)
    vae.bias.data = vae.bias.data.float()            # 模擬混合型別的 VAE
    calls = {}

    class FakePipe:
        def __init__(self, **kw):
            self.__dict__.update(kw)
            self.components = kw
            self.scheduler = SimpleNamespace(config={"shift": 3.0})

        def to(self, *a, **k):
            calls.setdefault("to", []).append((a, k))
            return self

    class FakeDiffusionPipeline:
        @staticmethod
        def from_pretrained(model_id, torch_dtype=None, **kw):
            return FakePipe(scheduler=None, vae=vae, text_encoder=None, tokenizer=None, transformer=None)

    class FakeInpaint(FakePipe):
        @classmethod
        def from_pipe(cls, pipe, **kw):
            calls["from_pipe"] = kw
            return cls(**pipe.components)

    monkeypatch.setitem(sys.modules, "diffusers", types.SimpleNamespace(
        DiffusionPipeline=FakeDiffusionPipeline, ZImageInpaintPipeline=FakeInpaint))
    b = ZImageBackend(ZImageSettings(model_id="m", device="cpu", dtype="bf16", low_mem=False))
    pipe, inpaint = b._load_diffusion_pipes()
    assert "from_pipe" not in calls
    assert inpaint.vae is pipe.vae
    assert {p.dtype for p in vae.parameters()} == {torch.bfloat16}
    assert b.dtype_report["vae"] == {"bfloat16": 0.0, "float32": 0.0}
    assert b.dtype_report["vae_after"] == {"bfloat16": 0.0}


def test_sweep_baseline_reuses_group_a(tmp_path):
    """sweep 的基準條件與 A 組相同 → 直接沿用 A 組的圖與評分，不再生成。"""
    rec = {"id": "tw-0002"}
    out = tmp_path / "sweep" / "steps=9"
    assert not _reuse_baseline(tmp_path, rec, out, "steps", 9)          # A 組還沒有 → 交給正常生成
    (tmp_path / "A").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "A" / "tw-0002_s0.png")
    (tmp_path / "A" / "tw-0002_s0_rec.json").write_text(json.dumps({"id": "tw-0002", "cer": 0.5}), encoding="utf-8")
    assert _reuse_baseline(tmp_path, rec, out, "steps", 9)
    r = json.loads((out / "tw-0002_s0_rec.json").read_text(encoding="utf-8"))
    assert r == {"id": "tw-0002", "cer": 0.5, "param": "steps", "value": 9, "reused_from": "A"}
    assert (out / "tw-0002_s0.png").exists()


def test_rescore_updates_group_a(tmp_path, cfg):
    """rescore：用目前的分析重算 A 組紀錄，保留舊讀值，第二次執行不重複計算。"""
    from glyphfix.experiments import ANALYSIS_VERSION, cmd_rescore

    ctx = Context(cfg, backend=SyntheticBackend(cfg, error="st_mixed"))
    rec = {"id": "tw-0002", "target_text": "體育館", "scene": "學校外牆的招牌", "difficulty": 2, "tags": []}
    a = generate_one(ctx, rec, 0, tmp_path / "A")
    p = tmp_path / "A" / "tw-0002_s0_rec.json"
    stale = {**a, "observed": "舊讀值", "cer": 9.9}
    stale.pop("analysis_version")
    p.write_text(json.dumps(stale, ensure_ascii=False), encoding="utf-8")
    cmd_rescore(ctx, SimpleNamespace(out=str(tmp_path)))
    r = json.loads(p.read_text(encoding="utf-8"))
    assert r["observed"] == a["observed"] and r["cer"] == a["cer"] and r["layout"] == "h"
    assert r["previous"] == {"observed": "舊讀值", "cer": 9.9} and r["analysis_version"] == ANALYSIS_VERSION
    assert r["gen_seconds"] == a["gen_seconds"] and r["text_boxes"]


def test_group_p_does_not_load_diffusion(tmp_path, cfg, monkeypatch):
    """只跑 P 組時不可載入擴散模型（Colab GPU 額度用完時要能在 CPU 執行階段跑）。"""
    from glyphfix import experiments as ex

    ctx = Context(cfg, backend=SyntheticBackend(cfg, error="st_mixed"))
    rec = {"id": "tw-0002", "target_text": "體育館", "scene": "學校外牆的招牌", "difficulty": 2, "tags": []}
    generate_one(ctx, rec, 0, tmp_path / "A")
    monkeypatch.setattr(ex, "select_stratified", lambda recs, limit: [rec])
    monkeypatch.setattr(ex, "load_jsonl", lambda p: [rec])
    monkeypatch.setattr(ex, "precompute", lambda *a, **k: (_ for _ in ()).throw(AssertionError("不該載入模型")))
    ex.cmd_groups(ctx, SimpleNamespace(prompts="x", limit=1, out=str(tmp_path), groups=["P"], seeds=[0]))
    assert (tmp_path / "P" / "tw-0002_s0_rec.json").exists()


def _denoise_rec(tmp_path, value, i, accepted, version=None):
    from glyphfix.experiments import REPAIR_VERSION

    d = tmp_path / "denoise" / str(value)
    d.mkdir(parents=True, exist_ok=True)
    r = {"id": f"tw-{i:04d}", "seed": 0, "value": value, "accepted": accepted, "cer_after": 0.0 if accepted else 0.5,
         "ssim_bg": 0.98, "repair_version": REPAIR_VERSION if version is None else version}
    (d / f"tw-{i:04d}_s0_rec.json").write_text(json.dumps(r), encoding="utf-8")


def test_calibrate_picks_most_accepted_then_lower(tmp_path):
    """calibrate：接受數最多者；同分取較低 denoise；舊版修正程式的紀錄不算。"""
    from glyphfix.experiments import cmd_calibrate

    for i in range(3):
        _denoise_rec(tmp_path, 0.3, i, i < 1)
        _denoise_rec(tmp_path, 0.5, i, i < 2)
        _denoise_rec(tmp_path, 0.7, i, i < 2)
        _denoise_rec(tmp_path, 0.9, i, True, version=1)   # 舊版：不列入
    cmd_calibrate(None, SimpleNamespace(out=str(tmp_path)))
    cal = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    assert cal["denoise"] == 0.5 and [r["denoise"] for r in cal["table"]] == [0.3, 0.5, 0.7]


def test_calibration_caps_denoise_and_redoes_stale_records(tmp_path, cfg, monkeypatch):
    """有 calibration.json 時各類型 denoise 以校準值為上限；舊版 P 紀錄會重做並標上 repair_version。"""
    from glyphfix import experiments as ex

    ctx = Context(copy.deepcopy(cfg), backend=SyntheticBackend(cfg, error="st_mixed"))
    rec = {"id": "tw-0002", "target_text": "體育館", "scene": "學校外牆的招牌", "difficulty": 2, "tags": []}
    generate_one(ctx, rec, 0, tmp_path / "A")
    (tmp_path / "calibration.json").write_text(json.dumps({"denoise": 0.6}), encoding="utf-8")
    stale = tmp_path / "P" / "tw-0002_s0_rec.json"
    stale.parent.mkdir(parents=True)
    stale.write_text(json.dumps({"id": "tw-0002", "seed": 0, "group": "P", "舊": True}), encoding="utf-8")
    monkeypatch.setattr(ex, "select_stratified", lambda recs, limit: [rec])
    monkeypatch.setattr(ex, "load_jsonl", lambda p: [rec])
    ex.cmd_groups(ctx, SimpleNamespace(prompts="x", limit=1, out=str(tmp_path), groups=["P"], seeds=[0]))
    d = {k: v["denoise"] for k, v in ctx.cfg["strategies"].items()}
    assert d["missing_stroke"] == 0.5 and d["wrong_char"] == 0.6 and d["fake_char"] == 0.6
    r = json.loads(stale.read_text(encoding="utf-8"))
    assert "舊" not in r and r["repair_version"] == ex.REPAIR_VERSION and r["denoise_cfg"] == 0.6
