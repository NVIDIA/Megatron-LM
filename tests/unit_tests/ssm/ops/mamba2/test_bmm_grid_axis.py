# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Mamba-2 CB launches at CUDA's grid-axis limit.

CUDA caps grid axes 1 and 2 at 65535 programs (axis 0 at 2**31 - 1). ``_bmm_chunk_fwd_kernel``
and the batch-invariant decode's ``_bmm_row_kernel`` run one program per tile, chunk and group,
and launched the ``nchunks * ngroups`` (chunk, group) pairs on axis 1, which fails from 8192
chunks of 8 groups. Each case launches 8191 chunks (65528 pairs) and 8192 (65536) through one
caller, and checks sampled chunks, the first and last among them, against a float64 reference:

* Mamba prefill (``ssd_combined``): one chunk per prefill request of 1 to 128 tokens;
* the batch-invariant decode fallback (``batch_invariant_decode``): one chunk per decode entry;
* ``bmm_rows``, the batch-invariant decode's row kernel, with the config deterministic mode pins.

Shape: a Nemotron-H-style Mamba-2 layer (8 groups, d_state 128, chunk size 128), 6 to 9 GiB per
case.
"""

import pytest
import torch

from megatron.core.ssm.ops.mamba2.batch_invariant_decode_rows import bmm_rows
from megatron.core.ssm.ops.mamba2.ssd_bmm import _bmm_chunk_fwd, _bmm_chunk_fwd_kernel
from megatron.core.tuning import AutotunePolicy, active_policy, install
from megatron.core.tuning.selection import cheapest

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
]

NGROUPS, DSTATE, CHUNK = 8, 128, 128
"""Nemotron-H-style Mamba-2 layer."""
CHUNKS = [pytest.param(8191, id="at-limit"), pytest.param(8192, id="past-limit")]
"""8191 chunks of 8 groups are 65528 (chunk, group) pairs, 8192 are 65536."""
SAMPLE = 64
ATOL = RTOL = 1e-3


@pytest.fixture(scope="module", autouse=True)
def pinned_autotune():
    """Pin ``_bmm_chunk_fwd_kernel`` to one config, as deterministic runs do: a timed search
    compiles every candidate at these sizes, and the launch limit is the same for each."""
    previous = active_policy()
    install(AutotunePolicy(mode="pinned"))
    yield
    install(previous)


def _randn(gen, *shape):
    return torch.empty(*shape, dtype=torch.bfloat16, device="cuda").normal_(generator=gen)


def _sample(n, gen):
    picks = torch.randperm(n, generator=gen, device="cuda")[:SAMPLE].tolist()
    return sorted(set(picks) | {0, 1, n // 2, n - 2, n - 1})


def _decode_buffers(entries, gen):
    """C and B laid out as ``BatchInvariantDecodeBuffers``: one chunk window per slot, one
    decode entry per slot in random order, and a target row in each entry's window."""
    slots = torch.randperm(entries, generator=gen, device="cuda")
    chunk_starts = (slots * CHUNK).to(torch.int32)  # _decode_step_prep_kernel: slot * chunk
    target_rows = torch.randint(0, CHUNK, (entries,), generator=gen, device="cuda").to(torch.int32)
    C = _randn(gen, entries * CHUNK, NGROUPS, DSTATE)  # buffers.C.view(-1, ngroups, dstate)
    B = _randn(gen, entries * CHUNK, NGROUPS, DSTATE)
    return C, B, chunk_starts, target_rows


def _check_target_rows(out, C, B, chunk_starts, target_rows, gen):
    """Each sampled entry's target row of CB, over its window's rows up to the target."""
    entries = chunk_starts.shape[0]
    for e in _sample(entries, gen):
        start, tr = int(chunk_starts[e]), int(target_rows[e])
        ref = torch.einsum("gk,ngk->gn", C[start + tr].double(), B[start : start + tr + 1].double())
        torch.testing.assert_close(
            out[e, :, tr, : tr + 1].double(),
            ref,
            rtol=RTOL,
            atol=ATOL,
            msg=f"target row of entry {e} of {entries} differs",
        )


@pytest.mark.parametrize("nchunks", CHUNKS)
def test_bmm_chunk_fwd_prefill_chunks_times_groups(nchunks):
    """Mamba prefill's CB: one prefill request per chunk, of 1 to 128 tokens."""
    gen = torch.Generator(device="cuda").manual_seed(1234)
    lengths = 1 + (torch.arange(nchunks, device="cuda") * 37) % CHUNK
    cu_chunk_seqlens = torch.zeros(nchunks + 1, dtype=torch.int32, device="cuda")
    cu_chunk_seqlens[1:] = lengths.cumsum(0)
    seqlen = int(cu_chunk_seqlens[-1])
    C, B = _randn(gen, seqlen, NGROUPS, DSTATE), _randn(gen, seqlen, NGROUPS, DSTATE)

    out = _bmm_chunk_fwd(C, B, CHUNK, cu_chunk_seqlens, output_dtype=torch.float32)

    for c in _sample(nchunks, gen):
        s, e = int(cu_chunk_seqlens[c]), int(cu_chunk_seqlens[c + 1])
        ref = torch.zeros(NGROUPS, CHUNK, CHUNK, dtype=torch.float64, device="cuda")
        ref[:, : e - s, : e - s] = torch.einsum("mgk,ngk->gmn", C[s:e].double(), B[s:e].double())
        torch.testing.assert_close(
            out[c].double(), ref, rtol=RTOL, atol=ATOL, msg=f"chunk {c} of {nchunks} differs"
        )


@pytest.mark.parametrize("entries", CHUNKS)
def test_bmm_chunk_fwd_decode_entries_times_groups(entries):
    """The batch-invariant decode fallback's CB: one chunk window per decode entry."""
    gen = torch.Generator(device="cuda").manual_seed(1234)
    C, B, chunk_starts, target_rows = _decode_buffers(entries, gen)

    out = _bmm_chunk_fwd(
        C,
        B,
        CHUNK,
        None,
        output_dtype=torch.float32,
        target_rows=target_rows,
        chunk_starts=chunk_starts,
    )

    _check_target_rows(out, C, B, chunk_starts, target_rows, gen)


@pytest.mark.parametrize("entries", CHUNKS)
def test_bmm_rows_entries_times_groups(entries):
    """The batch-invariant decode's row kernel, with the CB config deterministic mode pins when
    no tuned entry or block-size override applies."""
    gen = torch.Generator(device="cuda").manual_seed(1234)
    C, B, chunk_starts, target_rows = _decode_buffers(entries, gen)

    out = bmm_rows(C, B, CHUNK, target_rows, chunk_starts, cheapest(_bmm_chunk_fwd_kernel.configs))

    _check_target_rows(out, C, B, chunk_starts, target_rows, gen)
