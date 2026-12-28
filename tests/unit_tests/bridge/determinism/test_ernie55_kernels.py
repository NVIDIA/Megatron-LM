# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the ERNIE 5.5 Triton kernels (``modeling_ernie55/fused_ops.py``).

With ``ernie_fused_ops`` (the default), ERNIE 5.5 runs three Triton kernels: SiTU-GLU in the dense,
shared-expert and routed-expert MLPs, the multimax output head, and the local RoPE of context-parallel
THD rows in the H layers. The SiTU-GLU and RoPE kernels are elementwise. The multimax backward writes
one partial sum per block for the range and scale gradients, and the host sums the blocks in a fixed
order. Shapes follow ERNIE 5.5 Flash: fc1 rows ``2 x 2048`` wide (the latent experts), the
201,216-entry vocabulary, and the H layers' 64 heads of 512 channels with a 64-channel rotary part.

The router's learned per-expert scale (``modeling_ernie55/moe.py``) is read as ``rho[top_indices]``,
so its gradient is an accumulating ``index_put_`` over every token that picked an expert; its replay
checks that sum bit for bit.
"""

import pytest
import torch

from megatron.bridge.models.ernie.modeling_ernie55.fused_ops import (
    fused_multimax,
    fused_situ_glu,
    fused_thd_cp_local_rope,
)
from megatron.bridge.models.ernie.modeling_ernie55.moe import ernie55_topk_routing
from megatron.core.models.common.embeddings import RotaryEmbedding
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

FFN, VOCAB, HEADS, HEAD_DIM, ROPE_DIM = 2048, 201216, 64, 512, 64


@pytest.mark.parametrize("linear_beta", [None, 25.0], ids=("no_linear_clamp", "linear_clamp"))
def test_situ_glu_replay(linear_beta):
    seeded()
    x = (torch.randn(CONTENTION_TOKENS, 2 * FFN, device="cuda") * 4).to(torch.bfloat16)
    x.requires_grad_()
    _, grads = assert_replays_bit_exact(
        lambda x: fused_situ_glu(x, 4.0, linear_beta),
        (x,),
        grad_outputs={"out": torch.randn(CONTENTION_TOKENS, FFN, device="cuda").to(torch.bfloat16)},
        contention=True,
        what=f"SiTU-GLU linear_beta={linear_beta}",
    )
    assert len(grads) == 1


def test_multimax_replay():
    seeded()
    tokens = 512
    logits = (torch.randn(1, tokens, VOCAB, device="cuda") * 8).to(torch.bfloat16).requires_grad_()
    ranges = torch.tensor([-6.0, 7.0, -2.0, 3.0], device="cuda", dtype=torch.bfloat16)
    ts = torch.tensor([0.5, -0.25, 0.01, -0.02], device="cuda", dtype=torch.bfloat16)
    ranges.requires_grad_()
    ts.requires_grad_()
    _, grads = assert_replays_bit_exact(
        fused_multimax,
        (logits, ranges, ts),
        grad_outputs={"out": torch.randn(1, tokens, VOCAB, device="cuda").to(torch.bfloat16)},
        contention=True,
        what="multimax head",
    )
    # The logits, ranges and scales gradients; the last two reduce over every logit.
    assert len(grads) == 3


@pytest.mark.parametrize("inverse", [False, True], ids=("rotate", "inverse"))
@pytest.mark.parametrize("zigzag", [False, True], ids=("contiguous", "zigzag"))
def test_thd_cp_local_rope_replay(inverse, zigzag):
    from megatron.bridge.models.ernie.modeling_ernie55 import fused_dispatch

    seeded()
    # A context-parallel rank's contiguous rows of a 4-rank THD pack with documents across rank boundaries.
    cp_size, global_start = 4, CONTENTION_TOKENS
    total = cp_size * CONTENTION_TOKENS
    cu_seqlens = torch.tensor([0, 3000, 7000, 7100, total], device="cuda", dtype=torch.int32)
    freqs = RotaryEmbedding(ROPE_DIM, rotary_percent=1.0, rotary_base=160000)(
        total, packed_seq=True
    )
    x = torch.randn(CONTENTION_TOKENS, HEADS, HEAD_DIM, device="cuda").to(torch.bfloat16)
    x.requires_grad_()
    positions = None
    implementation = fused_thd_cp_local_rope
    if zigzag:
        # Rank zero holds the first and last eighth of a single document.
        cu_seqlens = torch.tensor([0, total], device="cuda", dtype=torch.int32)
        half = CONTENTION_TOKENS // 2
        positions = torch.cat(
            (torch.arange(half, device="cuda"), torch.arange(total - half, total, device="cuda"))
        )
        global_start = None
        implementation = fused_dispatch.fused_thd_cp_local_rope
    _, grads = assert_replays_bit_exact(
        lambda x: implementation(
            x,
            freqs,
            HEAD_DIM - ROPE_DIM,
            ROPE_DIM,
            cu_seqlens,
            global_start,
            inverse=inverse,
            position_ids=positions,
        ),
        (x,),
        grad_outputs={"out": torch.randn_like(x)},
        contention=True,
        what=f"THD-CP local RoPE inverse={inverse}",
    )
    assert len(grads) == 1


@pytest.mark.parametrize("normalize", [False, True], ids=("raw_topk", "normalized_topk"))
def test_router_scale_gradient_replay(normalize):
    """Each expert's scale gradient sums the upstream gradients of the tokens that picked it."""
    seeded()
    experts, topk = 512, 8
    # Split-feature scores lie in (0, 2); the expert bias only selects. It stays below the spacing of
    # each token's top scores so that every expert is picked: a larger bias would decide the selection.
    scores = (2 * torch.rand(CONTENTION_TOKENS, experts, device="cuda")).requires_grad_()
    expert_bias = 1e-3 * torch.randn(experts, device="cuda")
    scale = (1.0 + 0.3 * torch.randn(experts, device="cuda")).requires_grad_()
    _, routing_map = ernie55_topk_routing(
        scores.detach(), expert_bias, scale.detach(), topk=topk, normalize=normalize
    )
    # Every expert is picked many times, so a different summation order would change its bits.
    assert routing_map.sum(dim=0).min() > 1
    _, grads = assert_replays_bit_exact(
        lambda scores, scale: ernie55_topk_routing(
            scores, expert_bias, scale, topk=topk, normalize=normalize
        ),
        (scores, scale),
        grad_outputs={"out[0]": torch.randn(CONTENTION_TOKENS, experts, device="cuda")},
        contention=True,
        what=f"router scale normalize={normalize}",
    )
    # The scores and scale gradients.
    assert len(grads) == 2
