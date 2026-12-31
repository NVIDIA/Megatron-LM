# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.
"""HF KPool scores for the single-sample SM100 packed indexer."""

import torch
import triton
import triton.language as tl


@triton.jit
def _weighted_heads(
    logits, W, row, nq, swq: tl.constexpr, swh: tl.constexpr, bq: tl.constexpr, bk: tl.constexpr
):
    # The reference GEMV accumulates 32 FP32 FMAs in increasing head order.
    # Static splits distribute the MMA result once; gathering a row per FMA
    # would repeatedly shuffle the same tile between warps.
    heads = tl.permute(tl.reshape(logits, (bq, 32, bk)), (0, 2, 1))
    acc = tl.full((bq, bk), 0.0, tl.float32)
    for h in tl.static_range(32):
        part = heads
        for bit in tl.static_range(5):
            pair = tl.split(tl.permute(tl.reshape(part, (bq, bk, 2, 16 >> bit)), (0, 1, 3, 2)))
            part = pair[(h >> (4 - bit)) & 1]
        weight = tl.load(W + row * swq + h * swh, row < nq, other=0).to(tl.float32)
        acc = tl.fma(tl.reshape(part, (bq, bk)), weight[:, None], acc)
    return acc


@triton.jit
def _score_tiles(
    Q,
    K,
    W,
    OUT,
    START,
    END,
    POS,
    EXISTS,
    nq,
    nk,
    sq: tl.constexpr,
    sh: tl.constexpr,
    sk: tl.constexpr,
    swq: tl.constexpr,
    swh: tl.constexpr,
    scale: tl.constexpr,
    bq: tl.constexpr,
    bk: tl.constexpr,
    bounded: tl.constexpr,
    has_exists: tl.constexpr,
):
    row = tl.program_id(1) * bq + tl.arange(0, bq)
    pool = tl.program_id(0) * bk + tl.arange(0, bk)
    visible = (row[:, None] < nq) & (pool[None, :] < nk)
    if bounded:
        begin = tl.load(START + row, row < nq, other=0)
        end = tl.load(END + row, row < nq, other=0)
        # Positions refer to the last token of each complete pool in global CP coordinates.
        pos = tl.load(POS + pool, pool < nk, other=0)
        visible &= (begin[:, None] <= pos[None, :]) & (pos[None, :] < end[:, None])
    if has_exists:
        visible &= tl.load(EXISTS + pool, pool < nk, other=0)[None, :]
    if tl.sum(tl.sum(visible.to(tl.int32), 1), 0) > 0:
        qh = tl.arange(0, bq * 32)
        qrow = tl.program_id(1) * bq + qh // 32
        dim = tl.arange(0, 128)
        query = tl.load(
            Q + qrow[:, None] * sq + (qh % 32)[:, None] * sh + dim[None, :],
            qrow[:, None] < nq,
            other=0,
        )
        key = tl.load(K + pool[:, None] * sk + dim[None, :], pool[:, None] < nk, other=0)
        dot = tl.dot(query.to(tl.float32), tl.trans(key.to(tl.float32)), input_precision="tf32")
        logits = tl.maximum(dot * scale, 0.0, propagate_nan=tl.PropagateNan.ALL)
        scores = _weighted_heads(logits, W, row, nq, swq, swh, bq, bk)
        scores = tl.where(visible, scores, -float("inf"))
    else:
        scores = tl.full((bq, bk), -float("inf"), tl.float32)
    tl.store(
        OUT + row[:, None] * nk + pool[None, :], scores, (row[:, None] < nq) & (pool[None, :] < nk)
    )


def pooled_scores(q, k, weights, starts, ends, positions, exists):
    """Return [1, queries, pools] FP32 scores, using -inf for invisible pools."""
    nq = q.size(0)
    nk = k.size(0)
    out = torch.empty((1, nq, nk), device=q.device, dtype=torch.float32)
    block_q, block_k = 4, 128
    _score_tiles[(triton.cdiv(nk, block_k), triton.cdiv(nq, block_q))](
        q,
        k,
        weights,
        out,
        starts,
        ends,
        positions,
        exists,
        nq,
        nk,
        q.stride(0),
        q.stride(2),
        k.stride(0),
        weights.stride(0),
        weights.stride(2),
        q.size(-1) ** -0.5,
        block_q,
        block_k,
        starts is not None,
        exists is not None,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _expand_selected_pools(
    VALUES, IDS, BASE, START, END, TOKENS, k: tl.constexpr, sort: tl.constexpr = False
):
    row = tl.program_id(0)
    pool = row * k + tl.arange(0, k)
    values = tl.load(VALUES + pool)
    ids = tl.load(IDS + pool).to(tl.int32)
    if sort:
        # ATen's final stable descending radix sort treats both zeros equally,
        # retaining the upstream order for ties including NaN payloads.
        bits = values.to(tl.uint32, bitcast=True)
        key = bits ^ tl.where(bits >> 31 != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
        key = tl.where(values == 0, 0x80000000, key)
        pair = (key.to(tl.uint64) << 32) | (k - 1 - tl.arange(0, k)).to(tl.uint64)
        ordered = tl.sort(pair, descending=True)
        order = k - 1 - ordered.to(tl.uint32).to(tl.int32)
        ids = tl.gather(ids, order, 0)
        valid = (ordered >> 32) != 0x007FFFFF
    else:
        valid = values != -float("inf")
    base = tl.load(BASE + ids, valid, other=0).to(tl.int32)
    lane = tl.arange(0, 4)
    tokens = tl.where(valid[:, None], base[:, None] + lane[None, :], -1)
    out = TOKENS + row * (4 * k + 3)
    tl.store(out + 4 * tl.arange(0, k)[:, None] + lane[None, :], tokens)
    end = tl.load(END + row)
    tail = (end - tl.load(START + row)) & 3
    tl.store(out + 4 * k + lane, tl.where(lane < tail, end - tail + lane, -1), lane < 3)


@torch.no_grad()
def pooled_topk_tokens(q, k, weights, starts, ends, positions, exists, pool_token_base, ranges=()):
    """Select 512 four-token pools and materialize the causal tail directly in the output."""
    from .kpool_select import get_cuda_selector

    selector = None
    if (
        not torch.compiler.is_compiling()
        and pool_token_base.dtype == starts.dtype == ends.dtype == torch.int64
        and pool_token_base.is_contiguous()
        and k.size(0) <= 16384
        and torch.cuda.get_device_capability(q.device) == (10, 0)
    ):
        with torch.cuda.device(q.device):
            selector = get_cuda_selector()
    starts, ends = starts.contiguous(), ends.contiguous()
    positions, exists = positions.contiguous(), exists.contiguous()
    count = q.size(0)
    tokens = torch.empty((1, count, 2051), dtype=torch.int32, device=q.device)
    # The tiled scorer materializes only the reduced FP32 scores (one per pool).
    # Limit temporary scores to 512 MiB, including when CP owns more than 8192 rows.
    rows_per_chunk = min(count, (512 * 1024**2) // (k.size(0) * 4))
    if not ranges:
        ranges = ((0, count, 0, k.size(0)),)
    for first, last, col, col_end in ranges:
        cols = slice(col, col_end)
        # A span may exceed the scratch-memory cap at smaller CP sizes.
        for start in range(first, last, rows_per_chunk):
            end = min(start + rows_per_chunk, last)
            rows = slice(start, end)
            scores = pooled_scores(
                q[rows],
                k[cols],
                weights[rows],
                starts[rows],
                ends[rows],
                positions[cols],
                exists[cols],
            )
            if selector is not None:
                selector(scores, pool_token_base[cols], starts[rows], ends[rows], tokens[:, rows])
            else:
                values, ids = scores.topk(512, dim=-1, sorted=False)
                _expand_selected_pools[(end - start,)](
                    values,
                    ids,
                    pool_token_base[cols],
                    starts[rows],
                    ends[rows],
                    tokens[:, rows],
                    512,
                    True,
                )
                del values, ids
            del scores
    return tokens
