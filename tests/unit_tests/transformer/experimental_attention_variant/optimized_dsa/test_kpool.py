# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.optimized_dsa import kpool


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("query_count", [1, 37])
def test_hf_kpool_cuda_score_fusion_preserves_scores_and_pool_ids(query_count):
    generator = torch.Generator(device="cuda").manual_seed(43)
    q = torch.randn(query_count, 1, 8, 128, device="cuda", generator=generator)
    k = torch.randn(79, 1, 128, device="cuda", generator=generator)
    weights = torch.randn(query_count, 1, 8, device="cuda", generator=generator)
    queries = q.permute(1, 0, 2, 3)
    keys = k.permute(1, 2, 0).unsqueeze(1)
    scores = torch.relu(torch.matmul(queries, keys) * (q.size(-1) ** -0.5))
    expected = torch.matmul(weights.permute(1, 0, 2).unsqueeze(-2), scores).squeeze(-2)
    actual = kpool.compute_scores(q, k, weights)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual.topk(16).indices, expected.topk(16).indices)


def test_packed_score_ranges_cover_only_candidate_windows():
    from megatron.core.transformer.experimental_attention_variant.optimized_dsa.layout import (
        packed_kpool_score_ranges,
    )

    # Include a very short final document to exercise a 512-pool window ending at the last key.
    bounds = (0, 1024, 64512, 65536)
    for rank in range(8):
        spans = packed_kpool_score_ranges(bounds, 8192, 65536, 8, rank)
        assert len(spans) == 6
        last_row = 0
        for doc in range(3):
            start, end = bounds[doc : doc + 2]
            half = (end - start) // 16
            for j, stripe in enumerate((rank, 15 - rank)):
                begin, last, col, stop = spans[2 * doc + j]
                assert begin == last_row and last - begin == half
                assert 0 <= col <= start // 4
                assert (start + (stripe + 1) * half) // 4 <= stop <= 65536 // 4
                assert stop - col >= 512
                last_row = last
        assert last_row == 8192

    assert packed_kpool_score_ranges((0, 15, 65536), 8192, 65536, 8, 0) == ()
    assert packed_kpool_score_ranges(bounds, 8191, 65536, 8, 0) == ()


@pytest.fixture
def sm100_tf32():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


@pytest.mark.parametrize("bounded", [False, True])
def test_tiled_hf_kpool_preserves_masked_selection(bounded, sm100_tf32):
    """Pool visibility follows absolute CP positions, even for empty or shuffled ranges."""

    torch.manual_seed(73)
    nq, nk = 1024, 16384
    # Use exactly representable logits to exercise selection and ties independently of
    # accumulation-order differences. Slicing exercises non-contiguous projections.
    q = torch.randint(-1, 2, (nq, 1, 33, 128), device="cuda").bfloat16()[:, :, :32]
    k = torch.randint(-1, 2, (nk, 2, 128), device="cuda").bfloat16()[:, :1]
    w = torch.zeros(nq, 1, 32, device="cuda")
    w[:, :, 3] = 1
    exists = torch.arange(nk, device="cuda") % 7 != 1
    base = torch.arange(nk, device="cuda") * 4
    pos = (base + 3).roll(83) if bounded else None
    starts = torch.arange(nq, device="cuda") * 51 if bounded else None
    ends = starts + torch.arange(nq, device="cuda") * 245 if bounded else None

    # Only head 3 contributes. Integer-valued QK is exactly representable here.
    raw = q[:, 0, 3].float() @ k[:, 0].float().t()
    expected_scores = torch.relu(raw * (128**-0.5)).unsqueeze(0)
    expected_scores.masked_fill_(~exists, float("-inf"))
    if bounded:
        valid = (starts[:, None] <= pos) & (pos < ends[:, None])
        expected_scores.masked_fill_(~valid, float("-inf"))
    expected_values, expected_ids = expected_scores.topk(512, dim=-1)
    expected_ids.masked_fill_(expected_values.isneginf(), -1)
    assert kpool._can_tile_kpool_scores(q, k, w, None)
    assert not kpool._can_tile_kpool_scores(q, k[:4096], w, None)
    assert not kpool._can_tile_kpool_scores(q[:17], k, w[:17], None)
    ids = kpool.select_chunks(q, k, w, 2048, 4, exists, None, starts, ends, pos, base, nk * 4, True)
    assert torch.equal(ids, expected_ids)
    if bounded:
        from megatron.core.transformer.experimental_attention_variant.optimized_dsa.ops.kpool_scores import (
            pooled_topk_tokens,
        )

        tokens = pooled_topk_tokens(q, k, w, starts, ends, pos, exists, base)
        pool_tokens = base[expected_ids.clamp_min(0)].unsqueeze(-1) + torch.arange(
            4, device=q.device
        )
        pool_tokens.masked_fill_(expected_ids.unsqueeze(-1) < 0, -1)
        offsets = torch.arange(3, device=q.device)
        tail_count = (ends - starts).remainder(4)[:, None]
        tail = (ends[:, None] - tail_count + offsets).masked_fill(offsets >= tail_count, -1)
        expected = torch.cat((pool_tokens.flatten(-2), tail[None]), dim=-1).int()
        assert torch.equal(tokens, expected)


@torch.no_grad()
def test_tiled_hf_kpool_scores_match_production_gemms(sm100_tf32):
    """Match all logits before top-k, including cancellation across signed head weights."""
    from megatron.core.transformer.experimental_attention_variant.optimized_dsa.ops.kpool_scores import (
        pooled_scores,
    )

    rng = torch.Generator(device="cuda").manual_seed(65)
    inputs = dict(device="cuda", dtype=torch.bfloat16, generator=rng)
    q = torch.randn((1024, 1, 32, 128), **inputs)
    k = torch.randn((16384, 1, 128), **inputs)
    weights = torch.randn((1024, 1, 32), **inputs).float() * (32**-0.5)
    expected = kpool.compute_scores(q, k, weights)
    actual = pooled_scores(q, k, weights, None, None, None, None)
    assert torch.equal(actual, expected)
    assert torch.equal(actual.topk(512).indices, expected.topk(512).indices)


def test_hf_selection_matches_differentiable_scores():
    """Check segment restarts, tail visibility and the score-returning gradient path."""
    from megatron.core.transformer.experimental_attention_variant.dsa import fused_qk_topk_kpool

    torch.manual_seed(802)
    q = torch.randn(20, 1, 4, 8, requires_grad=True)
    k = torch.randn(20, 1, 8, requires_grad=True)
    gate = torch.randn_like(k, requires_grad=True)
    ape = torch.randn(4, 8, requires_grad=True)
    w = torch.rand(20, 1, 4, requires_grad=True)
    pos = torch.arange(20)
    args = dict(
        q=q,
        k=k,
        weights=w,
        index_topk=8,
        pool_size=4,
        gate_score=gate,
        ape=ape,
        cu_seqlens_kv=torch.tensor([0, 9, 20]),
        varlen_starts=(pos >= 9).long() * 9,
        varlen_ends=pos + 1,
        kpool_ops=kpool,
    )
    scores, ids = fused_qk_topk_kpool(**args)
    _, discrete = fused_qk_topk_kpool(**args, return_index_scores=False)
    assert torch.equal(ids, discrete)
    assert ids[0, 9, -3:].tolist() == [9, -1, -1]
    starts = torch.tensor([0, 4, 9, 13])
    pools = starts[:, None] + torch.arange(4)
    expected_keys = ((gate[pools] + ape[:, None]).softmax(dim=1) * k[pools]).sum(dim=1)
    raw = torch.einsum("sbhd,tbd->sbht", q, expected_keys)
    expected = (torch.relu(raw * (8**-0.5)) * w.unsqueeze(-1)).sum(2).transpose(0, 1)
    valid = (starts >= args["varlen_starts"][:, None]) & (starts + 3 <= pos[:, None])
    torch.testing.assert_close(scores[..., :4], expected.masked_fill(~valid, -torch.inf))
    assert scores[..., 4].isneginf().all()
    for grad in torch.autograd.grad(scores[scores.isfinite()].sum(), (q, k, gate, ape, w)):
        assert grad.isfinite().all() and grad.abs().sum() > 0
