# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""``solve_tril`` at in-sequence row offsets past 2**31 elements.

The forward substitution of ``merge_16x16_to_64x64_inverse_kernel`` loads row ``r`` of a
sequence at ``r * H * 64``, which it formed in int32, so it wrapped from row
``2**31 / (H * 64)`` of one sequence: 524288 at 64 heads. Gated Delta Product prefill runs
``solve_tril`` on the Householder-expanded stream, so one sequence of 131073 tokens at 4
Householder steps and 64 heads already has 524292 rows. Each case inverts one sequence of 524288
rows (the last offset in range) or 524352 (131088 tokens), as ``chunk_gated_delta_product_fwd``
calls ``solve_tril``, and compares the first and the last two 64-row chunks with
``torch.linalg.inv``. The last chunk of 524352 rows is whole, so each of the kernel's four
forward-substitution loops loads rows past the limit. ``A`` sits behind ``2**31 + 2**16`` sentinel
elements, so a wrapped load reads the sentinel, deterministically, instead of faulting.

About 20 GiB per case, so both are marked ``large`` (opt-in, ``-m large``, one per process).
"""

import pytest
import torch

from megatron.core.ssm.ops.gdp.common import prepare_chunk_indices
from megatron.core.ssm.ops.gdp.solve_tril import solve_tril
from megatron.core.tuning import AutotunePolicy, active_policy, install

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
]

HEADS, BT, HOUSEHOLDER = 64, 64, 4
PAD = 2**31 + 2**16
"""Sentinel fp32 elements before ``A``: they cover any wrapped int32 offset."""
SENTINEL = 1000.0
SCALE = 0.05
"""Standard deviation of ``A``'s strictly-lower entries: keeps ``I + A`` well conditioned."""


@pytest.fixture(scope="module", autouse=True)
def pinned_autotune():
    """Pin the kernel to one config, as deterministic runs do: a timed search compiles every
    candidate at this size, and the offsets are the same for each."""
    previous = active_policy()
    install(AutotunePolicy(mode="pinned"))
    yield
    install(previous)


@pytest.mark.large
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(131072 * HOUSEHOLDER, id="fits"),
        pytest.param(131088 * HOUSEHOLDER, id="past-int32"),
    ],
)
def test_row_offsets_past_int32(rows):
    """The last row's offset ``(rows - 1) * H * 64`` is 2147479552 at 524288 rows (2147479615
    with its columns) and 2147741696 at 524352."""
    nbytes = 4 * PAD + 6 * rows * HEADS * BT + (1 << 30)  # fp32 A and its pad, a bf16 inverse
    free = torch.cuda.mem_get_info()[0]
    if free < nbytes:
        pytest.skip(f"needs {nbytes / 2**30:.1f} GiB of free GPU memory, {free / 2**30:.1f} free")
    gen = torch.Generator(device="cuda").manual_seed(1234)
    buf = torch.empty(PAD + rows * HEADS * BT, dtype=torch.float32, device="cuda")
    buf[:PAD].fill_(SENTINEL)
    A = buf[PAD:].view(1, rows, HEADS, BT).normal_(0.0, SCALE, generator=gen)
    # Strictly lower triangular inside each 64-row chunk: column j < row % 64.
    row_in_chunk = torch.arange(rows, device="cuda") % BT
    A.mul_((torch.arange(BT, device="cuda") < row_in_chunk[:, None])[None, :, None, :])
    cu_seqlens = torch.tensor([0, rows], dtype=torch.int32, device="cuda")

    with torch.no_grad():
        Ai = solve_tril(
            A=A,
            cu_seqlens=cu_seqlens,
            chunk_indices=prepare_chunk_indices(cu_seqlens, BT),
            output_dtype=torch.bfloat16,
        )

    chunks = (rows + BT - 1) // BT
    for chunk in (0, chunks - 2, chunks - 1):
        r0, r1 = chunk * BT, min(chunk * BT + BT, rows)
        n = r1 - r0
        blk = A[0, r0:r1, :, :n].permute(1, 0, 2).double()  # [H, n, n]
        expected = torch.zeros(HEADS, n, BT, dtype=torch.float64, device="cuda")
        expected[:, :, :n] = torch.linalg.inv(
            torch.eye(n, dtype=torch.float64, device="cuda") + blk
        )
        torch.testing.assert_close(
            Ai[0, r0:r1].permute(1, 0, 2).double(),
            expected,
            atol=2e-2,
            rtol=2e-2,
            msg=lambda m: f"inverse of rows {r0} to {r1} of {rows}: {m}",
        )
