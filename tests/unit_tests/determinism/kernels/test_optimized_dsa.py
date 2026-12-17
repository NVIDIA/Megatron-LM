# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.dsa import (
    _dsa_weights_proj_forward_gemm,
)
from megatron.core.transformer.experimental_attention_variant.optimized_dsa import kpool
from megatron.core.transformer.experimental_attention_variant.optimized_dsa import rope as rope_ops
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded
from tests.unit_tests.determinism.kernels.test_fused_triton_kernels import _yarn_cos_sin

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_dsa_kpool_attention_indices_replay():
    """Replay canonicalization under contention, including shuffled pools and partial rows."""
    from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels
    from megatron.core.transformer.experimental_attention_variant.optimized_dsa.ops.kpool_indices import (
        prepare_pool_indices,
    )

    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    seeded()
    pool = torch.randperm(512, device="cuda", dtype=torch.int32)
    groups = (pool[None, :, None] * 4 + torch.arange(4, device="cuda") + 7).int()
    rows = torch.arange(513, device="cuda")[:, None, None]
    groups = groups.masked_fill(pool[None, :, None] >= rows, -1)
    lane = torch.arange(3, device="cuda", dtype=torch.int32)
    tail = (7 + rows.view(-1, 1) * 4 + lane).masked_fill(lane >= rows.view(-1, 1) % 4, -1)
    indices = torch.cat([groups.flatten(1), tail.int()], dim=1).unsqueeze(0)
    expected = dsa_cudnn_kernels._prepare_attention_topk_indices(indices, 4096)
    actual = prepare_pool_indices(indices)
    for reference, prepared in zip(expected, actual):
        torch.testing.assert_close(prepared, reference, rtol=0, atol=0)
    assert_replays_bit_exact(
        prepare_pool_indices,
        (indices,),
        backward=False,
        contention=True,
        what="DSA packed KPool attention indices and row lengths",
    )


@pytest.mark.parametrize("stride", [1, 2])
def test_dsa_packed_key_compression_replay(stride):
    """Cover nonaligned documents, empty documents, padded slots and HF BF16 cast points."""
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        _kpool_compress_keys_per_seg,
    )
    from megatron.core.transformer.experimental_attention_variant.optimized_dsa.ops.kpool_compress import (
        compress_packed_keys,
    )

    seeded()
    keys = torch.randn(8192 * stride, 1, 128, device="cuda", dtype=torch.bfloat16)[::stride]
    gates = torch.randn(8192 * stride, 1, 128, device="cuda", dtype=torch.float32)[::stride]
    ape = torch.randn(4, 128, device="cuda")
    cu = torch.tensor([0, 0, 3, 1028, 4081, 8192], device="cuda", dtype=torch.int32)
    gates[:64, :, 0] = float("nan")
    gates[64:128, :, 0] = float("inf")
    gates[:128, :, 1] = -float("inf")
    keys[3, :, 2] = float("inf")
    expected, base = _kpool_compress_keys_per_seg(
        keys, gates, ape, 4, cu, compress=kpool.compress_keys
    )
    actual = compress_packed_keys(keys, gates, ape, cu)
    for got, want in zip(actual, (expected, base, base.clamp_min(0) + 3, base >= 0)):
        torch.testing.assert_close(got, want, atol=0, rtol=0, equal_nan=True)
    # Finite values in replay so NaN equality is independent of harness conventions.
    assert_replays_bit_exact(
        compress_packed_keys,
        (keys.nan_to_num(), gates.nan_to_num(), ape, cu),
        backward=False,
        contention=True,
        what="DSA packed key compression and pool validity",
    )


@pytest.mark.parametrize("width", [640, 4096, 16384])
def test_dsa_native_pool_selection_replay(width):
    """Compare CUDA selection to sorted ATen top-k, including its two tie-ordering steps."""
    from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available

    if torch.cuda.get_device_capability() != (10, 0) or not CUDA_HOME or not is_ninja_available():
        pytest.skip("requires SM100 and the CUDA extension toolchain")
    from megatron.core.transformer.experimental_attention_variant.optimized_dsa.ops.kpool_select import (
        get_cuda_selector,
    )

    selector = get_cuda_selector()
    assert selector is not None
    seeded()
    scores = torch.randn(1, 65, width, device="cuda")
    columns = torch.arange(width, device="cuda")
    scores[:, :8].zero_()
    scores[:, 8:16] = torch.where(columns % 2 == 0, -0.0, 0.0)
    scores[:, 16:24] = scores[:, 16:24].round()
    scores[:, 24:32, ::3] = columns[::3].int().bitwise_or(0x7FC00000).view(torch.float32)
    scores[:, 24:32, ::5] = columns[::5].int().bitwise_or(-4194304).view(torch.float32)
    scores[:, 32:40, 127:] = -torch.inf
    scores[:, 40:48] = -torch.inf
    scores[:, 48:56, ::2] = torch.inf
    bases = columns * 4 + 7
    starts = torch.arange(65, device="cuda")
    ends = starts * 3 + 11

    def select(values, bases, starts, ends):
        tokens = bases.new_empty((1, values.size(1), 2051), dtype=torch.int32)
        selector(values, bases, starts, ends, tokens)
        return tokens

    values, indices = scores.topk(512)
    lanes = torch.arange(4, device="cuda")
    tokens = torch.where(
        values[..., None] != -torch.inf, bases[indices][..., None] + lanes, -1
    ).flatten(-2)
    tail = (ends - starts) % 4
    suffix = torch.where(lanes[:3] < tail[:, None], (ends - tail)[:, None] + lanes[:3], -1)
    expected = torch.cat([tokens, suffix.unsqueeze(0)], dim=-1).int()
    torch.testing.assert_close(select(scores, bases, starts, ends), expected, rtol=0, atol=0)
    assert_replays_bit_exact(
        select,
        (scores, bases, starts, ends),
        backward=False,
        contention=True,
        what="DSA exact top-k membership, ordered expansion and causal tail",
    )


@pytest.mark.parametrize("return_tokens", [False, True])
def test_dsa_hf_kpool_projected_head_weights_replay(return_tokens):
    """Replay the projected BF16 head weights through the SM100 pool selector."""

    if torch.cuda.get_device_capability() != (10, 0) or not torch.backends.cuda.matmul.allow_tf32:
        pytest.skip("requires SM100 with TF32 matmul enabled")
    seeded()
    q = torch.randn(1024, 1, 32, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(16384, 1, 128, device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(1024, 1, 512, device="cuda", dtype=torch.bfloat16)
    projection = torch.randn(32, 512, device="cuda", dtype=torch.bfloat16)
    base = torch.arange(16384, device="cuda") * 4
    ends = torch.arange(1024, device="cuda") * 64 + 1
    starts = torch.zeros_like(ends)

    def select(query, keys, hidden_states, weight):
        head_weights, _ = _dsa_weights_proj_forward_gemm(hidden_states, weight, None)
        head_weights = head_weights.bfloat16().float() * (32**-0.5)
        assert kpool._can_tile_kpool_scores(query, keys, head_weights, None)
        if not return_tokens:
            return kpool.select_chunks(
                query,
                keys,
                head_weights,
                2048,
                4,
                None,
                None,
                starts,
                ends,
                base + 3,
                base,
                65536,
                True,
            )
        from megatron.core.transformer.experimental_attention_variant.optimized_dsa.ops.kpool_scores import (
            pooled_topk_tokens,
        )

        return pooled_topk_tokens(
            query, keys, head_weights, starts, ends, base + 3, base >= 0, base
        )

    assert_replays_bit_exact(
        select,
        (q, k, hidden, projection),
        backward=False,
        contention=True,
        what="DSA projected head weights and pooled top-k",
    )


@pytest.mark.parametrize("rope_first", [False, True])
def test_packed_mla_rope_concat_replays(rope_first):
    seeded()
    cu = torch.tensor([0, 144, 256], device="cuda", dtype=torch.int32)
    nope = torch.randn(128, 12, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    rope = torch.randn_like(nope, requires_grad=True)
    cos, sin = _yarn_cos_sin(64, 144, nope.dtype)

    def run(nope, rope):
        return rope_ops.fused_mla_rope_concat(
            nope, rope, cos, sin, cu, 1, 2, rope_first=rope_first, round_products=True
        )

    assert_replays_bit_exact(run, (nope, rope), what="packed MLA RoPE concat")


def test_absorbed_projection_dispatch_replays():
    """Exercise both fused query absorption and token-major value projection."""
    from megatron.core.transformer.experimental_attention_variant.optimized_dsa import dispatch

    seeded()
    cu = torch.tensor([0, 128], device="cuda", dtype=torch.int32)
    cos, sin = _yarn_cos_sin(64, 128, torch.bfloat16)
    shapes = [(128, 8, 128), (8, 64, 128), (128, 1, 128), (128, 1, 64), (8, 64, 128)]
    tensors = tuple(
        torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for shape in shapes
    )

    def run(q, weight, kv, k_pe, up):
        q_out = rope_ops.fused_mla_project_query_rope(
            q, weight, cos, sin, cu, 0, 1, round_products=True
        )
        kv_out = rope_ops.fused_mla_rope_concat(kv, k_pe, cos, sin, cu, 0, 1, round_products=True)
        projected = dispatch.project_absorbed_values(q_out[..., :128].unsqueeze(1), up)
        return q_out, kv_out, projected

    assert_replays_bit_exact(run, tensors, what="absorbed MLA projections")


def test_eager_score_replay():
    """Exercise the compiled scale and ReLU fallback on a small, non-tiled input."""
    seeded()
    tensors = tuple(
        torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
        for shape in ((37, 1, 4, 128), (51, 1, 128), (37, 1, 4))
    )
    assert_replays_bit_exact(kpool.compute_scores, tensors, backward=False, what="KPool scores")
