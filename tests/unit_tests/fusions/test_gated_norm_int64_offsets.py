# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GDN output fusion offsets past 2**31 elements.

On both GDN inference paths the gate is a column view of the in_proj output
(``gdn.py`` ``_split_projection``), so its token stride is the full projection width
``W = 2*nk*K + 2*nv*V + 2*nv``. ``gated_norm_fwd`` formed the gate offsets
``token * W + head * V + d`` in int32, which wrap once ``(tokens - 1) * W + nv * V - 1`` passes
``2**31 - 1``. At Qwen3-Next's GDN layer at TP 1 (16 key heads, 32 value heads, K = V = 128,
W = 12352) that is 173858 tokens in one forward; 173857 tokens stay in range.

The projection buffer sits behind ``2**31`` elements of sentinel gate values, so a wrapped load
reads the sentinel, deterministically, instead of faulting. Each case compares the first and last
64 tokens with a plain-torch reference. About 11 GiB per case.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.fusions.fused_gated_norm import fused_gated_norm, validate_gated_norm

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
]

# Qwen3-Next GDN, TP 1.
KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM = 16, 32, 128, 128
QK_DIM, V_DIM = KEY_HEADS * KEY_DIM, VALUE_HEADS * VALUE_DIM
WIDTH = 2 * QK_DIM + 2 * V_DIM + 2 * VALUE_HEADS  # 12352: q, k, v, z (the gate), beta, alpha
SPLIT = (2 * QK_DIM + V_DIM, V_DIM, VALUE_HEADS, VALUE_HEADS)  # gdn.py _get_feat_dim_split
PAD = 2**31
"""Sentinel gate elements before the projection: they cover any wrapped int32 offset."""
SENTINEL = 1000.0
EPS = 1e-6
CHECK_TOKENS = 64


class RMSNorm(torch.nn.Module):
    """Stand-in for the GDN output norm: validate_gated_norm checks the class name and weight."""

    def __init__(self, weight) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.eps = EPS
        self.zero_centered_gamma = False


@pytest.mark.parametrize(
    "tokens", [pytest.param(173857, id="fits"), pytest.param(173858, id="past-int32")]
)
def test_gate_view_offsets_past_int32(tokens):
    """The last token's gate offsets reach 2147473407 at 173857 tokens and 2147485759 at 173858;
    the fused output must match the reference at both."""
    gen = torch.Generator(device="cuda").manual_seed(1234)
    buf = torch.empty(PAD + tokens * WIDTH, dtype=torch.bfloat16, device="cuda")
    buf[:PAD].fill_(SENTINEL)
    projected = buf[PAD:].view(1, tokens, WIDTH)
    projected.normal_(generator=gen)
    _, gate, _, _ = torch.split(projected, SPLIT, dim=-1)
    gate = gate.reshape(1, tokens, -1, VALUE_DIM)  # gdn.py _split_projection: a view, stride W
    assert gate.stride() == (tokens * WIDTH, WIDTH, VALUE_DIM, 1)
    x = torch.empty(1, tokens, VALUE_HEADS, VALUE_DIM, dtype=torch.bfloat16, device="cuda")
    x.normal_(generator=gen)
    weight = (1 + 0.1 * torch.randn(VALUE_DIM, generator=gen, device="cuda")).to(torch.bfloat16)
    module = SimpleNamespace(
        config=SimpleNamespace(deterministic_mode=False),
        activation="silu",
        out_norm=RMSNorm(weight),
    )

    with torch.no_grad():
        validate_gated_norm(module, x, gate)
        out = fused_gated_norm(x, gate, module.out_norm.weight, EPS, False)

    # TE materializes RMSNorm in the activation dtype before the FP32 gating.
    sel = torch.cat(
        [torch.arange(CHECK_TOKENS), torch.arange(tokens - CHECK_TOKENS, tokens)]
    ).cuda()
    xv, gv = x[0, sel].float(), gate[0, sel].float()
    norm = xv * torch.rsqrt(xv.pow(2).mean(-1, keepdim=True) + EPS) * weight.float()
    expected = (norm.to(torch.bfloat16).float() * (gv * torch.sigmoid(gv))).to(torch.bfloat16)
    torch.testing.assert_close(out[0, sel], expected, atol=5e-2, rtol=5e-2)
