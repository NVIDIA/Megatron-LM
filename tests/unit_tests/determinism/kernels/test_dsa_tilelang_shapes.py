# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay SparseMLA shape dispatch and deterministic TileLang backward."""

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.ops import (
    tilelang_dsa,
    tilelang_sparse_mla_bwd,
)
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    count_differing_replays,
    deterministic_algorithms,
    seeded,
)

pytestmark = pytest.mark.single_rank


@pytest.mark.parametrize("dim", [512, 576])
@pytest.mark.parametrize("topk", [64, 65])
def test_absorbed_shape_forward_replays(dim, topk):
    """NoPE and top-k padding retain bit-exact forward replay under stream contention."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    pytest.importorskip("tilelang")
    if tilelang_dsa.SparseMLA is None:
        pytest.skip("TileLang SparseMLA is unavailable")
    torch.manual_seed(23)
    query = torch.randn(256, 1, 8, dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(256, 1, 1, dim, device="cuda", dtype=torch.bfloat16)
    indices = torch.arange(256, device="cuda")[:, None] - torch.arange(topk, device="cuda")
    indices = indices.clamp_min(-1).unsqueeze(0).to(torch.int32)
    outputs, _ = assert_replays_bit_exact(
        tilelang_dsa.fused_sparse_mla_absorbed,
        (query, key, indices, 0.037, 512),
        backward=False,
        replays=3,
        contention=True,
        what="TileLang absorbed SparseMLA shape adaptation",
    )
    assert torch.isfinite(outputs["out"]).all()


def _backward_inputs():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    pytest.importorskip("tilelang")
    if not tilelang_sparse_mla_bwd.HAVE_TILELANG:
        pytest.skip("TileLang SparseMLA is unavailable")

    # Two batches, multiple head blocks, and a partial final chunk. Exercise both
    # repeated keys within a row and collisions between queries, including padding.
    seeded(42)
    batch, queries, keys, heads, topk = 2, 129, 97, 64, 65
    kw = {"dtype": torch.bfloat16, "device": "cuda"}
    q = torch.randn(batch, queries, heads, 576, **kw) * 0.25
    kv = torch.randn(batch, keys, 1, 576, **kw) * 0.25
    do = torch.randn(batch, queries, heads, 512, **kw) * 0.25
    delta = torch.randn(batch, queries, heads, device="cuda")
    indices = torch.randint(-1, keys, (batch, queries, 1, topk), device="cuda", dtype=torch.int32)
    indices[:, 0] = -1
    indices[:, 1:, :, :2] = 0
    return (q, kv, None, do, indices, torch.full_like(delta, 6.0), None, delta)


def test_sparse_mla_backward_replays():
    """Switch modes at the same shape and check both gradients against the atomic path."""
    inputs = _backward_inputs()
    backward = tilelang_sparse_mla_bwd.sparse_mla_bwd
    with deterministic_algorithms(False):
        ref_dq, ref_dkv = backward(*inputs)
    with deterministic_algorithms(True):
        outputs, _ = assert_replays_bit_exact(
            backward, inputs, backward=False, contention=True, what="TileLang SparseMLA backward"
        )
    torch.testing.assert_close(outputs["out[0]"], ref_dq, rtol=0, atol=0)
    # FP32 addition order can change the final BF16 rounding.
    torch.testing.assert_close(outputs["out[1]"], ref_dkv, rtol=0.02, atol=1e-4)


def test_sparse_mla_backward_atomic_control():
    """Exercise the default path, whose atomic order is hardware dependent."""
    inputs = _backward_inputs()
    with deterministic_algorithms(False):
        differing = count_differing_replays(
            tilelang_sparse_mla_bwd.sparse_mla_bwd, inputs, backward=False
        )
    if not differing:
        pytest.xfail("The device serialized the contending atomics or rounding hid the differences")
