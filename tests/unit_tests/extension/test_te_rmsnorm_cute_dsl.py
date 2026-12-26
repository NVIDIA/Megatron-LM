# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The CuTe DSL RMSNorm kernels against Transformer Engine's, and their routing at TE call sites."""

import logging

import pytest
import torch

te = pytest.importorskip("transformer_engine.pytorch")
te_recipe = pytest.importorskip("transformer_engine.common.recipe")
tex = pytest.importorskip("transformer_engine_torch")

from megatron.core.extensions import te_rmsnorm_cute_dsl  # noqa: E402
from tests.unit_tests.test_utilities import Utils  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="needs an SM100+ GPU",
)

EPS = 1e-5


@pytest.fixture
def te_names(monkeypatch):
    """Restore TE's RMSNorm names and this module's state after the test."""
    import transformer_engine.pytorch.cpp_extensions as te_cpp_extensions
    import transformer_engine.pytorch.ops.basic.rmsnorm as te_ops_rmsnorm

    pytest.importorskip("cutlass.experimental.primitives")
    for module in (te_ops_rmsnorm, te_cpp_extensions, tex):
        for name in ("rmsnorm_fwd", "rmsnorm_bwd"):
            monkeypatch.setattr(module, name, getattr(module, name), raising=False)
    for name, value in (("_installed", False), ("_engaged", False), ("_warned", set())):
        monkeypatch.setattr(te_rmsnorm_cute_dsl, name, value)
    return tex.rmsnorm_fwd, tex.rmsnorm_bwd


@pytest.fixture
def installed(te_names):
    assert te_rmsnorm_cute_dsl.install()
    return te_names


def _calls(monkeypatch):
    """Count the kernel calls made through the installed drop-ins."""
    from megatron.core.extensions import rmsnorm_cute_dsl_kernels as kernels

    calls = {"fwd": 0, "bwd": 0}
    for kind in ("fwd", "bwd"):
        original = getattr(kernels, f"rmsnorm_{kind}")

        def counted(*args, kind=kind, original=original):
            calls[kind] += 1
            return original(*args)

        monkeypatch.setattr(te_rmsnorm_cute_dsl._kernels, f"rmsnorm_{kind}", counted)
    return calls


def _reference(x, w, dz, zcg):
    """TE's terms in fp32: (y, rstd, dx, dgamma)."""
    xf, dzf = x.float(), dz.float()
    g = w.float() + (1.0 if zcg else 0.0)
    rs = torch.rsqrt(xf.pow(2).mean(-1) + EPS)
    y = xf * rs[..., None]
    dy = g * dzf
    dx = rs[..., None] * (dy - (dy * y).mean(-1, keepdim=True) * y)
    return (g * y), rs, dx, (dzf * y).reshape(-1, w.numel()).sum(0)


@pytest.mark.parametrize("rows, width", [(8192, 10240), (8192, 3072), (1000, 1024), (7, 512)])
@pytest.mark.parametrize("zcg", [False, True], ids=["gamma", "zero_centered"])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32], ids=["w_bf16", "w_fp32"])
@pytest.mark.parametrize("sm_margin", [0, 40])
def test_kernels_match_reference(te_names, rows, width, zcg, w_dtype, sm_margin):
    """TE's terms in fp32: rstd within 1e-5 relative, outputs within one bf16 rounding.

    TE's own kernels are compared at its call sites (test_te_call_sites_run_the_kernels).
    Calling ``tex.rmsnorm_{fwd,bwd}`` directly here would break later TE RMSNorm module
    backwards in the same process: with TE 2.20.0.dev0, a direct 1000x1024 forward and backward
    makes the next te.RMSNorm backward fail with "invalid device context" in its RTC occupancy
    query, without these kernels involved.
    """
    from megatron.core.extensions import rmsnorm_cute_dsl_kernels as kernels

    generator = torch.Generator(device="cuda").manual_seed(width + rows)
    x = torch.randn(rows, width, device="cuda", generator=generator).bfloat16() * 3
    w = (torch.rand(width, device="cuda", generator=generator) + 0.5).to(w_dtype)
    dz = torch.randn(rows, width, device="cuda", generator=generator).bfloat16()

    y, rs = kernels.rmsnorm_fwd(x, w, EPS, sm_margin, zcg)
    dx, dw = kernels.rmsnorm_bwd(dz, x, rs, w, sm_margin, zcg)
    y_ref, rs_ref, dx_ref, dw_ref = _reference(x, w, dz, zcg)

    assert y.dtype == torch.bfloat16 and dx.dtype == torch.bfloat16 and dw.dtype == w_dtype
    bf16 = dict(rtol=1.6e-2, atol=1e-2)
    dgamma = dict(rtol=1.6e-2, atol=1e-1)
    torch.testing.assert_close(rs, rs_ref, rtol=1e-5, atol=0)
    torch.testing.assert_close(y.float(), y_ref, **bf16)
    torch.testing.assert_close(dx.float(), dx_ref, **bf16)
    torch.testing.assert_close(dw.float(), dw_ref, **dgamma)


def test_kernels_take_no_rows(te_names):
    from megatron.core.extensions import rmsnorm_cute_dsl_kernels as kernels

    x = torch.empty(0, 3072, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(3072, device="cuda", dtype=torch.bfloat16)
    y, rs = kernels.rmsnorm_fwd(x, w, EPS, 0, False)
    dx, dw = kernels.rmsnorm_bwd(x, x, rs, w, 0, False)
    assert y.shape == x.shape and rs.numel() == 0 and dx.shape == x.shape
    torch.testing.assert_close(dw, torch.zeros_like(w), atol=0, rtol=0)


def _run(module, x, upstream, recipe=None):
    x = x.detach().clone().requires_grad_(True)
    with te.autocast(enabled=recipe is not None, recipe=recipe):
        out = module(x)
    out.backward(upstream)
    return out.float(), x.grad, [p.grad.clone() for p in module.parameters()]


def _modules(width):
    return {
        "RMSNorm": lambda: te.RMSNorm(width, eps=EPS, params_dtype=torch.bfloat16),
        "LayerNormLinear": lambda: te.LayerNormLinear(
            width, 256, eps=EPS, normalization="RMSNorm", bias=False, params_dtype=torch.bfloat16
        ),
        "LayerNormMLP": lambda: te.LayerNormMLP(
            width, 512, eps=EPS, normalization="RMSNorm", bias=False, params_dtype=torch.bfloat16
        ),
        "ops.RMSNorm": lambda: te.ops.Sequential(
            te.ops.RMSNorm(width, eps=EPS, dtype=torch.bfloat16)
        ),
    }


@pytest.mark.parametrize("name", ["RMSNorm", "LayerNormLinear", "LayerNormMLP", "ops.RMSNorm"])
@pytest.mark.parametrize("mxfp8", [False, True], ids=["bf16", "mxfp8"])
def test_te_call_sites_run_the_kernels(te_names, monkeypatch, caplog, name, mxfp8):
    """Every TE RMSNorm call site reaches the kernels and matches TE's own result."""
    if mxfp8 and name in ("RMSNorm", "ops.RMSNorm"):
        pytest.skip("a standalone norm has no MXFP8 consumer")
    recipe = te_recipe.MXFP8BlockScaling() if mxfp8 else None
    width = 1024
    torch.manual_seed(0)
    module = _modules(width)[name]().cuda()
    x = torch.randn(256, width, device="cuda").bfloat16()
    upstream = torch.randn_like(module(x).float()).bfloat16()
    for p in module.parameters():
        p.grad = None
    expected = _run(module, x, upstream, recipe)
    for p in module.parameters():
        p.grad = None

    assert te_rmsnorm_cute_dsl.install()
    calls = _calls(monkeypatch)
    with caplog.at_level(logging.WARNING, logger=te_rmsnorm_cute_dsl.__name__):
        got = _run(module, x, upstream, recipe)
    assert calls == {"fwd": 1, "bwd": 1}
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert messages == [
        "--rmsnorm-cute-dsl-kernels: Transformer Engine's RMSNorm runs on the CuTe DSL kernels."
    ]
    tolerance = dict(rtol=5e-2, atol=5e-2) if mxfp8 else dict(rtol=1.6e-2, atol=2e-2)
    for a, b in zip(got[:2], expected[:2]):
        torch.testing.assert_close(a.float(), b.float(), **tolerance)
    for a, b in zip(got[2], expected[2]):
        torch.testing.assert_close(a.float(), b.float(), rtol=5e-2, atol=1e-1)


def test_uncovered_calls_run_te_with_one_warning(installed, caplog):
    """An fp32 norm and a width the kernels do not take run TE's kernels bit for bit."""
    te_fwd, te_bwd = installed
    x = torch.randn(64, 1024, device="cuda")
    w = torch.rand(1024, device="cuda") + 0.5
    with caplog.at_level(logging.WARNING, logger=te_rmsnorm_cute_dsl.__name__):
        for _ in range(2):
            y, _, rs = tex.rmsnorm_fwd(x, w, EPS, None, None, tex.DType.kFloat32, 0, False)
        y_te, _, rs_te = te_fwd(x, w, EPS, None, None, tex.DType.kFloat32, 0, False)
        xb, wb = torch.randn(64, 100, device="cuda").bfloat16(), torch.ones(100, device="cuda")
        y2, _, _ = tex.rmsnorm_fwd(
            xb, wb.bfloat16(), EPS, None, None, tex.DType.kBFloat16, 0, False
        )
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(messages) == 2 and all(
        m.startswith("--rmsnorm-cute-dsl-kernels: ") for m in messages
    )
    assert "the output is not bf16" in messages[0] and "do not take its width" in messages[1]
    torch.testing.assert_close(y, y_te, atol=0, rtol=0)
    torch.testing.assert_close(rs, rs_te, atol=0, rtol=0)
    y2_te, _, _ = te_fwd(xb, wb.bfloat16(), EPS, None, None, tex.DType.kBFloat16, 0, False)
    torch.testing.assert_close(y2, y2_te, atol=0, rtol=0)


def test_older_gpu_keeps_te_with_one_warning(te_names, monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    with caplog.at_level(logging.WARNING, logger=te_rmsnorm_cute_dsl.__name__):
        assert not te_rmsnorm_cute_dsl.install()
    assert tex.rmsnorm_fwd is te_names[0] and tex.rmsnorm_bwd is te_names[1]
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(messages) == 1 and "needs an SM100 or newer GPU, found SM90" in messages[0]


def test_cuda_graph_replay_matches_eager(installed):
    module = te.RMSNorm(3072, eps=EPS, params_dtype=torch.bfloat16).cuda()
    static_x = torch.randn(512, 3072, device="cuda").bfloat16().requires_grad_(True)
    upstream = torch.randn(512, 3072, device="cuda").bfloat16()

    def step(x):
        out = module(x)
        return out, torch.autograd.grad(out, (x, module.weight), upstream)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # compile the kernels before capture
        for _ in range(2):
            step(static_x)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out, (static_dx, static_dw) = step(static_x)
    for _ in range(2):
        x = torch.randn(512, 3072, device="cuda").bfloat16().requires_grad_(True)
        with torch.no_grad():
            static_x.copy_(x)
        graph.replay()
        out, (dx, dw) = step(x)
        torch.testing.assert_close(static_out, out, atol=0, rtol=0)
        torch.testing.assert_close(static_dx, dx, atol=0, rtol=0)
        torch.testing.assert_close(static_dw, dw, atol=0, rtol=0)


def test_language_model_installs_on_build(te_names, monkeypatch):
    """A GPT model built with the flag runs its TE RMSNorms on the kernels."""
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=512,
            num_attention_heads=4,
            normalization="RMSNorm",
            bf16=True,
            params_dtype=torch.bfloat16,
            rmsnorm_cute_dsl_kernels=True,
        )
        model = GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=128,
            max_sequence_length=64,
        ).cuda()
        assert te_rmsnorm_cute_dsl._installed and tex.rmsnorm_fwd is te_rmsnorm_cute_dsl.rmsnorm_fwd
        calls = _calls(monkeypatch)
        ids = torch.randint(128, (2, 64), device="cuda")
        positions = torch.arange(64, device="cuda").expand(2, 64)
        logits = model(ids, positions, None)
        logits.float().sum().backward()
        # Two layers with a pre-attention and a pre-MLP norm each, plus the final norm.
        assert calls == {"fwd": 5, "bwd": 5}
    finally:
        Utils.destroy_model_parallel()
