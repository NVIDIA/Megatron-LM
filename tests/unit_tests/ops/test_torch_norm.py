# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for WrappedTorchNorm and L2Norm."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.ops.norm.torch_norm import L2Norm, WrappedTorchNorm


def _norm_config(normalization: str) -> SimpleNamespace:
    return SimpleNamespace(
        normalization=normalization,
        layernorm_zero_centered_gamma=False,
        persist_layer_norm=False,
        sequence_parallel=False,
        memory_efficient_layer_norm=False,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_wrapped_torch_norm_l2norm(device: str) -> None:
    """Verify WrappedTorchNorm dispatches L2Norm with matching eps and numerics."""
    eps = 1e-3
    norm = WrappedTorchNorm(config=_norm_config("L2Norm"), hidden_size=128, eps=eps)
    assert isinstance(norm, L2Norm)
    assert norm.hidden_size == 128
    assert norm.eps == eps
    assert norm.returns_residual is False
    norm = norm.to(device)

    x = torch.randn(4, 16, 128, device=device, dtype=torch.bfloat16)
    xf = x.float()
    expected = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)
    out = norm(x)
    assert out.dtype == x.dtype
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

    zeros = torch.zeros(4, 16, 128, device=device, dtype=torch.bfloat16)
    out_zeros = norm(zeros)
    assert out_zeros.dtype == zeros.dtype
    assert torch.isfinite(out_zeros).all()
    assert torch.equal(out_zeros, zeros)


@pytest.mark.parametrize(
    "normalization,expected_cls", [("LayerNorm", torch.nn.LayerNorm), ("RMSNorm", torch.nn.RMSNorm)]
)
def test_wrapped_torch_norm_existing_norms(normalization: str, expected_cls: type) -> None:
    """Verify LayerNorm and RMSNorm dispatch and metadata remain unchanged."""
    norm = WrappedTorchNorm(config=_norm_config(normalization), hidden_size=64, eps=1e-5)
    assert isinstance(norm, expected_cls)
    assert norm.returns_residual is False
    if normalization == "RMSNorm":
        assert norm.weight.is_rmsnorm_weight is True
    else:
        assert not getattr(norm.weight, "is_rmsnorm_weight", False)
