# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.
"""Compress four-token packed pools for the BF16 HF index-only path."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _compress_pools(
    KEY,
    GATE,
    APE,
    CU,
    OUT,
    BASE,
    POS,
    EXISTS,
    sk,
    stride_key: tl.constexpr,
    stride_gate: tl.constexpr,
    stride_ape: tl.constexpr,
    docs: tl.constexpr,
    block: tl.constexpr,
):
    pool = tl.program_id(0) * block + tl.arange(0, block)
    dim = tl.arange(0, 128)
    # Mirror searchsorted(right=True) over complete-pool prefix sums. Empty
    # documents and partial trailing pools occupy no slots in that prefix.
    first = tl.load(CU).to(tl.int64)
    offset = tl.full((), 0, tl.int64)
    base = first + 4 * pool.to(tl.int64)
    for doc in tl.static_range(docs):
        end = tl.load(CU + doc + 1).to(tl.int64)
        base = tl.where(pool >= offset, first + (pool - offset) * 4, base)
        offset += (end - first) // 4
        first = end
    active = pool < sk // 4
    valid = pool < offset
    tl.store(BASE + pool, tl.where(valid, base, -1), active)
    tl.store(POS + pool, tl.where(valid, base + 3, 3), active)
    tl.store(EXISTS + pool, valid, active)
    logits = ()  # type: tuple
    keys = ()  # type: tuple
    for slot in tl.static_range(4):
        token = tl.minimum(tl.maximum(base + slot, 0), sk - 1)
        gate = tl.load(GATE + token[:, None] * stride_gate + dim[None, :]).to(tl.float32)
        bias = tl.load(APE + slot * stride_ape + dim).to(tl.float32)
        logits += (gate + bias[None, :],)
        keys += (tl.load(KEY + token[:, None] * stride_key + dim[None, :]).to(tl.float32),)
    maximum = tl.maximum(tl.maximum(logits[0], logits[1]), tl.maximum(logits[2], logits[3]))
    exps = ()  # type: tuple
    denom = tl.full((block, 128), 0.0, tl.float32)
    for slot in tl.static_range(4):
        e = libdevice.exp(logits[slot] - maximum)
        exps += (e,)
        denom += e
    out = tl.full((block, 128), 0.0, tl.float32)
    for slot in tl.static_range(4):
        p = tl.div_rn(exps[slot], denom)
        p = tl.where(p == p, p, 0.0).to(tl.bfloat16).to(tl.float32)
        out += (p * keys[slot]).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + pool[:, None] * 128 + dim[None, :], out, active[:, None])


def compress_packed_keys(k, gate, ape, cu):
    """Return BF16 keys and the three index arrays consumed by the tiled scorer."""
    pools = k.size(0) // 4
    out = k.new_empty((pools, 1, 128))
    base = k.new_empty((pools,), dtype=torch.int64)
    pos = torch.empty_like(base)
    exists = k.new_empty((pools,), dtype=torch.bool)
    block = 4
    _compress_pools[(triton.cdiv(pools, block),)](
        k,
        gate,
        ape,
        cu,
        out,
        base,
        pos,
        exists,
        k.size(0),
        k.stride(0),
        gate.stride(0),
        ape.stride(0),
        cu.numel() - 1,
        block,
        enable_fp_fusion=False,
    )
    return out, base, pos, exists
