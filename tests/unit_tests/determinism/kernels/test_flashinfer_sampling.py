# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replay the FlashInfer speculative-sampling kernels bit-exact under side-stream contention.

Every TP rank runs these kernels on the same inputs with the same seeded generator and must
take the same sampling decisions, so a replay must reproduce every output bit for bit.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference.sampling.flashinfer_sampling import FlashInferSampling
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]

# A real vocabulary: the top-k pivot select and the top-p renorm split each row across CTAs.
VOCAB = 131072


def _sampling(seed: int) -> FlashInferSampling:
    pytest.importorskip("flashinfer")
    return FlashInferSampling(VOCAB, torch.Generator(device="cuda").manual_seed(seed))


def test_chain_speculative_sampling_replays_with_rejections_and_bonus_rows():
    """Seeded chain verification with p != q replays bit-exact.

    Rows 0..31 draft from a q unlike the target p, so most reject and emit a token from the
    residual max(0, p - q). Rows 32..63 draft from q == p and accept every draft, so they emit
    the bonus token from p_{D+1}.
    """
    batch, depth = 64, 3
    gen = torch.Generator(device="cuda").manual_seed(5)

    def dist(*shape):
        logits = 4 * torch.randn(*shape, VOCAB, device="cuda", generator=gen)
        return torch.softmax(logits, dim=-1)

    target = dist(batch, depth + 1)
    draft = dist(batch, depth)
    draft[batch // 2 :] = target[batch // 2 :, :depth]
    draft_ids = torch.multinomial(draft.view(-1, VOCAB), 1, generator=gen).view(batch, depth)

    def verify(draft, draft_ids, target):
        # A fresh generator per replay: the kernel advances the sampler's philox offset.
        return _sampling(7).chain_speculative_sampling(draft, draft_ids, target)

    reference, _ = assert_replays_bit_exact(
        verify,
        (draft, draft_ids, target),
        backward=False,
        contention=True,
        what="flashinfer chain_speculative_sampling",
    )
    tokens, accepted = reference["out[0]"], reference["out[1]"]
    rows = torch.arange(batch, device="cuda")
    assert (accepted[: batch // 2] < depth).sum() >= batch // 4, "expected rejections"
    assert torch.equal(accepted[batch // 2 :], torch.full_like(accepted[batch // 2 :], depth))
    # Accepted drafts are emitted as drafted, then one emitted token, then -1 padding.
    positions = torch.arange(depth + 1, device="cuda")
    assert torch.equal(
        torch.where(positions[:depth] < accepted[:, None], tokens[:, :depth], -1),
        torch.where(positions[:depth] < accepted[:, None], draft_ids, -1),
    )
    assert torch.equal(tokens >= 0, positions <= accepted[:, None])
    # A rejection's replacement comes from the residual: p > q at that position.
    emitted = tokens[rows, accepted]
    rejected = accepted < depth
    position = accepted.clamp(max=depth - 1)
    p = target[rows, accepted, emitted]
    q = draft[rows, position, emitted]
    assert bool((p[rejected] > q[rejected]).all())


def test_probs_kernel_replays_for_mixed_filters():
    """The draft / target distributions (top-k mask, temperature softmax, top-p renorm) replay
    bit-exact for a batch that mixes top-k, top-p, both and no filter."""
    num_rows = 64
    params = [(0.8, 50, 1.0), (1.2, VOCAB, 0.9), (0.7, 1000, 0.95), (1.0, VOCAB, 1.0)]
    temperature, top_k, top_p = (
        torch.tensor([params[i % len(params)][j] for i in range(num_rows)], device="cuda")
        for j in range(3)
    )
    context = SimpleNamespace(
        gpu_view=SimpleNamespace(
            temperature=temperature.float(),
            top_k=top_k.int(),
            top_p=top_p.float(),
            is_greedy=torch.zeros(num_rows, dtype=torch.bool, device="cuda"),
        ),
        total_request_count=num_rows,
        paused_request_count=0,
        active_request_metadata={"is_greedy": torch.zeros(num_rows, dtype=torch.bool)},
        active_sampling_filter_flags=lambda: (False, False),
    )
    gen = torch.Generator(device="cuda").manual_seed(9)
    logits = (4 * torch.randn(num_rows, VOCAB, device="cuda", generator=gen)).bfloat16()
    sampling = _sampling(0)

    reference, _ = assert_replays_bit_exact(
        lambda x: sampling.probs_kernel(x, context),
        (logits,),
        backward=False,
        contention=True,
        what="flashinfer probs_kernel",
    )
    probs = reference["out"]
    kept = probs > 0

    def in_top(k):
        # Top-k keeps every token at or above the k-th largest logit (bf16 ties included).
        return logits >= logits.topk(k, dim=-1).values[:, -1:]

    assert torch.equal(kept[0::4], in_top(50)[0::4])
    assert not bool((kept[2::4] & ~in_top(1000)[2::4]).any())
    unfiltered = torch.softmax(logits[3::4].float(), dim=-1)
    torch.testing.assert_close(probs[3::4], unfiltered, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(num_rows, device="cuda"))


def test_sample_from_probs_replays():
    """Seeded `sample_from_probs` (FlashInfer `sampling_from_probs`, deterministic) replays
    bit-exact. Half the rows carry the full softmax, half a top-50 support, so the per-row
    prefix scan crosses CTAs and the draws must land inside each row's support."""
    num_rows = 64
    gen = torch.Generator(device="cuda").manual_seed(13)
    probs = torch.softmax(4 * torch.randn(num_rows, VOCAB, device="cuda", generator=gen), dim=-1)
    top = probs[1::2].topk(50, dim=-1).indices
    probs[1::2] = torch.zeros_like(probs[1::2]).scatter_(1, top, probs[1::2].gather(1, top))
    probs[1::2] /= probs[1::2].sum(dim=-1, keepdim=True)

    def draw(probs):
        # A fresh generator per replay: the kernel advances the sampler's philox offset.
        return _sampling(17).sample_from_probs(probs)

    reference, _ = assert_replays_bit_exact(
        draw, (probs,), backward=False, contention=True, what="flashinfer sampling_from_probs"
    )
    tokens = reference["out"]
    assert tokens.dtype == torch.int64 and tokens.shape == (num_rows,)
    assert bool((probs[torch.arange(num_rows, device="cuda"), tokens] > 0).all())
    assert tokens.unique().numel() > num_rows // 2
