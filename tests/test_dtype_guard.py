"""型別防護：用真實 PyTorch（CPU）測試。CPU 上混合型別會丟出 RuntimeError，MPS 上則是直接中止程式。"""
import pytest

torch = pytest.importorskip("torch")

from glyphfix.generation.dtype_guard import install_dtype_guards  # noqa: E402


class TinyModel(torch.nn.Module):
    """模擬「時間步以 fp32 進入半精度 MLP」的情況。"""

    def __init__(self):
        super().__init__()
        self.t_embed = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.SiLU(), torch.nn.Linear(16, 16))
        self.norm = torch.nn.LayerNorm(16)
        self.proj = torch.nn.Linear(16, 4)

    def forward(self, x, t):
        h = self.t_embed(t) + x
        return self.proj(self.norm(h))


def test_mixed_dtype_fails_without_guard():
    m = TinyModel().to(torch.bfloat16)
    with pytest.raises(RuntimeError):
        m(torch.randn(2, 16, dtype=torch.bfloat16), torch.randn(2, 8))       # t 是 fp32


def test_guard_casts_and_logs():
    m = TinyModel().to(torch.bfloat16)
    logs = []
    casted = install_dtype_guards(m, prefix="transformer.", log=logs.append, trace=False)
    out = m(torch.randn(2, 16, dtype=torch.bfloat16), torch.randn(2, 8))
    assert out.dtype == torch.bfloat16 and out.shape == (2, 4)
    assert casted == ["transformer.t_embed.0"]                              # 只有入口那一層需要轉型
    assert any("t_embed.0" in s and "float32" in s for s in logs)
    assert install_dtype_guards(m, log=logs.append) is casted               # 不會重複安裝
    n_hooks = sum(len(mod._forward_pre_hooks) for mod in m.modules())
    assert n_hooks == 4                                                     # 3 個 Linear + 1 個 LayerNorm


def test_guard_leaves_matching_and_integer_inputs():
    emb = torch.nn.Embedding(10, 4).to(torch.float16)
    lin = torch.nn.Linear(4, 4)
    seq = torch.nn.Sequential(emb, torch.nn.Flatten(0, 1))
    casted = install_dtype_guards(seq, log=lambda s: None, trace=False)
    out = seq(torch.tensor([[1, 2]]))                                       # 整數索引不轉型
    assert out.dtype == torch.float16 and casted == []
    casted2 = install_dtype_guards(lin, log=lambda s: None, trace=False)
    assert lin(torch.randn(3, 4)).dtype == torch.float32 and casted2 == []  # 型別一致不動作


def test_trace_prints_every_call():
    m = TinyModel().to(torch.bfloat16)
    logs = []
    install_dtype_guards(m, log=logs.append, trace=True)
    m(torch.randn(1, 16, dtype=torch.bfloat16), torch.randn(1, 8, dtype=torch.bfloat16))
    assert sum(1 for s in logs if s.startswith("[dtype]")) == 4


def test_backend_installs_guard_on_mps(monkeypatch):
    from types import SimpleNamespace

    from glyphfix.generation.zimage import ZImageBackend, ZImageSettings

    tr = TinyModel().to(torch.bfloat16)
    pipe = SimpleNamespace(transformer=tr, vae=None, scheduler=SimpleNamespace(config={"shift": 3.0}))
    b = ZImageBackend(ZImageSettings(model_id="fake", device="mps", dtype="bf16", low_mem=False))
    monkeypatch.setattr(b, "_load_diffusion_pipes", lambda: (pipe, pipe))
    monkeypatch.delenv("GLYPHFIX_DTYPE_GUARD", raising=False)
    b._ensure_diffusion()
    assert getattr(tr, "_glyphfix_guarded", None) is not None
    b2 = ZImageBackend(ZImageSettings(model_id="fake", device="cuda", dtype="bf16", low_mem=False))
    tr2 = TinyModel().to(torch.bfloat16)
    pipe2 = SimpleNamespace(transformer=tr2, vae=None, scheduler=SimpleNamespace(config={"shift": 3.0}))
    monkeypatch.setattr(b2, "_load_diffusion_pipes", lambda: (pipe2, pipe2))
    b2._ensure_diffusion()
    assert getattr(tr2, "_glyphfix_guarded", None) is None                 # CUDA 預設不裝


def _mixed_pipe():
    from types import SimpleNamespace

    tr = TinyModel().to(torch.bfloat16)
    tr.t_embed.to(torch.float32)                    # 模擬載入後部分層仍是 fp32
    return SimpleNamespace(transformer=tr, vae=None, scheduler=SimpleNamespace(config={"shift": 3.0})), tr


def test_unify_dtype_on_mps(monkeypatch):
    from glyphfix.generation.zimage import ZImageBackend, ZImageSettings

    pipe, tr = _mixed_pipe()
    b = ZImageBackend(ZImageSettings(model_id="fake", device="mps", dtype="bf16", low_mem=False))
    monkeypatch.setattr(b, "_load_diffusion_pipes", lambda: (pipe, pipe))
    monkeypatch.setattr(b, "_free", lambda: None)
    monkeypatch.delenv("GLYPHFIX_UNIFY_DTYPE", raising=False)
    b._ensure_diffusion()
    assert {p.dtype for p in tr.parameters()} == {torch.bfloat16}
    rep = b.describe()["dtype_report"]
    assert set(rep["transformer_before"]) == {"bfloat16", "float32"} and set(rep["transformer_after"]) == {"bfloat16"}
    out = tr(torch.randn(2, 16, dtype=torch.bfloat16), torch.randn(2, 8))   # 型別防護處理 fp32 時間步
    assert out.dtype == torch.bfloat16


def test_unify_dtype_off_on_cuda(monkeypatch):
    from glyphfix.generation.zimage import ZImageBackend, ZImageSettings

    pipe, tr = _mixed_pipe()
    b = ZImageBackend(ZImageSettings(model_id="fake", device="cuda", dtype="bf16", low_mem=False))
    monkeypatch.setattr(b, "_load_diffusion_pipes", lambda: (pipe, pipe))
    monkeypatch.delenv("GLYPHFIX_UNIFY_DTYPE", raising=False)
    b._ensure_diffusion()
    assert {p.dtype for p in tr.parameters()} == {torch.bfloat16, torch.float32}   # CUDA 不動（量化模型）
    assert "transformer_after" not in b.dtype_report
