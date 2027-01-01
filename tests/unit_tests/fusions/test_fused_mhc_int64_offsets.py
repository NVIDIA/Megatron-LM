# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Triton mHC forward kernels at token offsets past 2**31 elements.

``_triton_h_agg_fwd_kernel`` and ``_triton_hpb_fwd_kernel`` address a token's ``n`` residual
streams at ``token * n * C``. They formed that product in int32, so it wrapped from token
``2**31 / (n * C)`` on: in one forward of 74900 tokens of DeepSeek-V3-style mHC (n 4, C 7168).
Each case runs the fused entry ``HyperConnectionModule`` calls with the Triton backend at 74898
tokens (every element offset in range) and at 74900, and compares the first and last 64 tokens
with a plain-torch reference. The residual input sits behind ``2**31`` sentinel elements, so a
wrapped load reads the sentinel, deterministically, instead of faulting.

``fused_h_post_bda`` also stores at those offsets, into an output its launcher allocates, so its
cases place that output right after a canary-filled landing zone, through the caching allocator,
and require the landing zone intact. They need about 18 GiB each, so they are marked ``large``
(opt-in, ``-m large``, one per process); the ``fused_h_aggregate`` cases need about 9 GiB.
"""

import pytest
import torch

from megatron.core.fusions.fused_mhc_kernels import (
    fused_h_aggregate,
    fused_h_post_bda,
    is_triton_available,
)
from megatron.core.tuning import AutotunePolicy, active_policy, install

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    pytest.mark.skipif(not is_triton_available(), reason="Triton not installed"),
]

STREAMS, HIDDEN = 4, 7168
"""DeepSeek-V3-style mHC: 4 residual streams of hidden size 7168."""
TOKENS = [pytest.param(74898, id="fits"), pytest.param(74900, id="past-int32")]
"""The last token's offset ``(tokens - 1) * n * C`` is 2147446784 at 74898 tokens and
2147504128 at 74900."""
PAD = 2**31
"""Sentinel elements before the residual input: they cover any wrapped int32 offset."""
SENTINEL = 1000.0
LANDING_BYTES = 2**32 + 2**21
"""At least 2**31 bf16 elements before the output, in whole 512-byte allocator blocks."""
CANARY = 0x5A
CHECK_TOKENS = 64
ATOL = RTOL = 5e-2


@pytest.fixture(scope="module", autouse=True)
def pinned_autotune():
    """Pin the mHC kernels to one config, as deterministic runs do: a timed search compiles 48
    candidates at these sizes, and the offsets are the same for each."""
    previous = active_policy()
    install(AutotunePolicy(mode="pinned"))
    yield
    install(previous)


def _requires_free_memory(nbytes):
    free = torch.cuda.mem_get_info()[0]
    if free < nbytes:
        pytest.skip(f"needs {nbytes / 2**30:.1f} GiB of free GPU memory, {free / 2**30:.1f} free")


def _residual(tokens, gen):
    """A contiguous ``[s, b, n, C]`` residual with ``PAD`` sentinel elements before it."""
    buf = torch.empty(PAD + tokens * STREAMS * HIDDEN, dtype=torch.bfloat16, device="cuda")
    buf[:PAD].fill_(SENTINEL)
    return buf[PAD:].view(tokens, 1, STREAMS, HIDDEN).normal_(generator=gen)


def _checked(tokens):
    return torch.cat(
        [torch.arange(CHECK_TOKENS), torch.arange(tokens - CHECK_TOKENS, tokens)]
    ).cuda()


@pytest.mark.parametrize("tokens", TOKENS)
def test_h_aggregate_offsets_past_int32(tokens):
    """``fused_h_aggregate``: the x load at ``token * n * C`` (the output's ``token * C`` stays
    in range)."""
    gen = torch.Generator(device="cuda").manual_seed(1234)
    x = _residual(tokens, gen)
    h_pre = torch.randn(tokens, 1, STREAMS, generator=gen, device="cuda")
    h_pre = (h_pre.sigmoid() + 1e-6).to(torch.bfloat16)  # hyper_connection.py _compute_h

    with torch.no_grad():
        out = fused_h_aggregate(x, h_pre, backend="triton")

    sel = _checked(tokens)
    expected = (x[sel, 0].float() * h_pre[sel, 0].float().unsqueeze(-1)).sum(1)
    torch.testing.assert_close(out[sel, 0], expected.to(torch.bfloat16), atol=ATOL, rtol=RTOL)


@pytest.mark.large
@pytest.mark.parametrize("tokens", TOKENS)
def test_h_post_bda_offsets_past_int32(tokens):
    """``fused_h_post_bda``: the residual load and the output store at ``token * n * C`` (the x
    load's ``token * C`` stays in range)."""
    out_bytes = tokens * STREAMS * HIDDEN * 2
    # The padded residual, the landing zone, the output and x, with 1 GiB to spare.
    _requires_free_memory(
        2 * PAD + LANDING_BYTES + 2 * out_bytes + out_bytes // STREAMS + (1 << 30)
    )
    gen = torch.Generator(device="cuda").manual_seed(1234)
    orig = _residual(tokens, gen)
    x = torch.empty(tokens, 1, HIDDEN, dtype=torch.bfloat16, device="cuda").normal_(generator=gen)
    h_res = torch.rand(tokens, 1, STREAMS, STREAMS, generator=gen, device="cuda")
    h_res = (h_res / h_res.sum(-2, keepdim=True)).to(torch.bfloat16)
    h_post = torch.randn(tokens, 1, STREAMS, generator=gen, device="cuda")
    h_post = (h_post.sigmoid() * 2).to(torch.bfloat16)

    # Free one block of (landing zone + output) bytes, filled with the canary, and take the
    # landing zone back: the launcher's output then gets the rest of the block. A probe of the
    # output's size checks the placement first.
    rounded = -(-out_bytes // 512) * 512
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    block = torch.empty(LANDING_BYTES + rounded, dtype=torch.uint8, device="cuda").fill_(CANARY)
    base = block.data_ptr()
    del block
    landing = torch.empty(LANDING_BYTES, dtype=torch.uint8, device="cuda")
    probe = torch.empty_like(orig)
    placed = landing.data_ptr() == base and probe.data_ptr() == base + LANDING_BYTES
    del probe
    if not placed:
        pytest.skip("the caching allocator did not place the output after the landing zone")

    with torch.no_grad():
        out = fused_h_post_bda(h_res, orig, h_post, x, None, backend="triton")

    assert out.data_ptr() == base + LANDING_BYTES, "the output moved off the landing zone"
    words = landing.view(torch.int64)
    written = int((words != int.from_bytes(bytes([CANARY]) * 8, "little")).sum())
    assert written == 0, f"{written} 8-byte words of the landing zone before the output changed"
    sel = _checked(tokens)
    expected = torch.einsum("tji,tjc->tic", h_res[sel, 0].float(), orig[sel, 0].float())
    expected = expected + h_post[sel, 0].float().unsqueeze(-1) * x[sel, 0].float().unsqueeze(1)
    torch.testing.assert_close(out[sel, 0], expected.to(torch.bfloat16), atol=ATOL, rtol=RTOL)
