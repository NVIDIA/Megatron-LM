# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Dense MLP binding and forward/backward compatibility."""

import sys

import pytest
import torch
import torch.nn.functional as F

from megatron.core.fusions.fused_bias_swiglu import bias_swiglu_impl
from megatron.core.ops.activation.backends import select_dense_swiglu
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig


def _config(**kwargs):
    options = dict(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        swiglu_impl="liger",
        gated_linear_unit=True,
        activation_func=F.silu,
        add_bias_linear=False,
        bias_activation_fusion=True,
        use_cpu_initialization=True,
    )
    return TransformerConfig(**(options | kwargs))


def test_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "liger_kernel.megatron", None)
    assert select_dense_swiglu("native") is None
    with pytest.raises(ImportError, match="Liger dense SwiGLU"):
        select_dense_swiglu("liger")


def test_liger_swiglu_requires_single_rounding_release(monkeypatch):
    pytest.importorskip("liger_kernel.megatron")
    monkeypatch.setattr(sys.modules["liger_kernel"], "__version__", "0.8.6", raising=False)
    with pytest.raises(ImportError, match=r"liger_kernel\.megatron>=0\.8\.7"):
        select_dense_swiglu("liger")


@pytest.mark.parametrize(
    "override",
    [
        {"add_bias_linear": True},
        {"bias_activation_fusion": False},
        {"activation_func": F.gelu},
        {"activation_func_fp8_input_store": True},
        {"activation_func_clamp_value": 2.0},
    ],
)
def test_invalid_config(override):
    with pytest.raises(ValueError, match="Liger SwiGLU"):
        _config(**override)


def test_mlp_rejects_a_config_specialized_after_validation():
    config = _config()
    config.gated_linear_unit = False
    with pytest.raises(ValueError, match="Liger SwiGLU requires fused, gated SiLU"):
        MLP(config, MLPSubmodules(None, None))


def test_dense_mlp_calls_bound_activation(monkeypatch):
    class Projection(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x):
            return x, None

    calls = []

    def gate(x, bias):
        calls.append(bias)
        a, b = x.chunk(2, -1)
        return F.silu(a) * b

    monkeypatch.setattr(
        "megatron.core.transformer.mlp.select_dense_swiglu",
        lambda impl: gate if impl == "liger" else None,
    )
    mlp = MLP(
        _config(), MLPSubmodules(Projection, Projection), tp_group=object(), ffn_hidden_size=64
    )
    x = torch.randn(7, 2, 128)
    y, bias = mlp(x)
    assert calls == [None] and bias is None
    torch.testing.assert_close(y, F.silu(x[..., :64]) * x[..., 64:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Liger kernels need CUDA")
@pytest.mark.parametrize("shape", [(17, 256), (13, 3, 510)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_swiglu_parity(shape, dtype):
    pytest.importorskip("liger_kernel.megatron")
    x = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    saved = x.detach().clone()
    ref_x = saved.clone().requires_grad_()
    ref = bias_swiglu_impl(ref_x, None)
    actual = select_dense_swiglu("liger")(x, None)
    dy = torch.randn_like(ref)
    tol = 0.035 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, ref, rtol=tol, atol=tol)
    expected = torch.autograd.grad(ref, ref_x, dy)[0]
    torch.testing.assert_close(torch.autograd.grad(actual, x, dy)[0], expected, rtol=tol, atol=tol)
    assert torch.equal(x, saved)
