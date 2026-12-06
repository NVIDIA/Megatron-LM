# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Differentiable row-sharded embedding lookup for Engram.

Adapted from NVIDIA/Megatron-LM#7231 by BestJuly, including uneven logical
checkpoint shapes and rank-local initialization that preserves replicated RNG.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from types import MethodType
from typing import Callable, NamedTuple, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from megatron.core.dist_checkpointing.mapping import (
    ShardedStateDict,
    ShardedTensor,
    ShardedTensorFactory,
)
from megatron.core.fp8_utils import (
    copy_tensor_to_quantized_param,
    dequantize_fp8_tensor,
    is_mxfp8tensor,
)
from megatron.core.models.engram.static_exchange import (
    StaticEngramLookup,
    StaticLookupLayout,
    accumulates_into_main_grad,
    static_requests,
)
from megatron.core.ops._backends import require
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import (
    ensure_params_ready,
    get_pg_rank,
    get_pg_size,
    nvtx_range_pop,
    nvtx_range_push,
)

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False


if HAVE_TRITON:

    @triton.jit
    def _engram_owner_key_kernel(
        rows,
        bases,
        remainders,
        keys,
        N,
        ROW_STRIDE: tl.constexpr,
        TABLES: tl.constexpr,
        STRIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Encode owner/table/global-row ordering before the single unique sort."""
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        table = (index % TABLES).to(tl.int64)
        row = tl.load(rows + index.to(tl.int64) * ROW_STRIDE, index < N, other=0).to(tl.int64)
        base = tl.load(bases + table)
        remainder = tl.load(remainders + table)
        large_end = (base + 1) * remainder
        owner = tl.where(
            row < large_end, row // (base + 1), remainder + (row - large_end) // tl.maximum(base, 1)
        )
        key = owner.to(tl.int64) * (TABLES * STRIDE) + table * STRIDE + row
        tl.store(keys + index, key, index < N)

    @triton.jit
    def _engram_mark_unique_kernel(
        keys, groups, boundaries, N, ENCODED: tl.constexpr, BLOCK: tl.constexpr
    ):
        """Mark sorted row boundaries without allocating a data-dependent output."""
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        key = tl.load(keys + index, index < N, other=0)
        previous = tl.load(keys + index - 1, (index > 0) & (index < N), other=0)
        first = (index == 0) | (key != previous)
        if not ENCODED:
            group = tl.load(groups + index, index < N, other=0)
            previous_group = tl.load(groups + index - 1, (index > 0) & (index < N), other=0)
            first = first | (group != previous_group)
        tl.store(boundaries + index, first.to(tl.int32), index < N)

    @triton.jit
    def _engram_compact_unique_kernel(
        keys,
        groups,
        sources,
        segments,
        bases,
        remainders,
        requests,
        order,
        inverse,
        starts,
        counts,
        N,
        TABLES: tl.constexpr,
        STRIDE: tl.constexpr,
        ENCODED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Write unique rows and exact group ranges, with one writer per output."""
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = index < N
        key = tl.load(keys + index, valid, other=0)
        previous = tl.load(keys + index - 1, (index > 0) & valid, other=0)
        following = tl.load(keys + index + 1, index + 1 < N, other=0)
        if ENCODED:
            group, previous_group, next_group = (
                key // STRIDE,
                previous // STRIDE,
                following // STRIDE,
            )
            global_row = key % STRIDE
        else:
            group = tl.load(groups + index, valid, other=0)
            previous_group = tl.load(groups + index - 1, (index > 0) & valid, other=0)
            next_group = tl.load(groups + index + 1, index + 1 < N, other=0)
            global_row = key
        segment = tl.load(segments + index, valid, other=0)
        source = tl.load(sources + index, valid, other=0)
        first = (index == 0) | (key != previous) | (group != previous_group)
        table, owner = group % TABLES, group // TABLES
        base = tl.load(bases + table)
        remainder = tl.load(remainders + table)
        local_row = global_row - owner * base - tl.minimum(owner, remainder)
        destination = (segment - 1) * 2
        tl.store(requests + destination, table, valid & first)
        tl.store(requests + destination + 1, local_row, valid & first)
        tl.store(inverse + source, segment - 1, valid)
        tl.store(order + index, index, valid)
        # Group starts and ends live in separate arrays: no cross-CTA read-after-write.
        tl.store(starts + group, segment - 1, valid & ((index == 0) | (group != previous_group)))
        tl.store(counts + group, segment, valid & ((index == N - 1) | (group != next_group)))

    @triton.jit
    def _engram_decode_owner_key_kernel(
        keys,
        bases,
        remainders,
        requests,
        order,
        groups,
        N,
        TABLES: tl.constexpr,
        STRIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Decode sorted unique keys directly into the final owner-local wire order."""
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        key = tl.load(keys + index, index < N, other=0)
        group = key // STRIDE
        table = group % TABLES
        owner = group // TABLES
        base = tl.load(bases + table)
        remainder = tl.load(remainders + table)
        local_row = key % STRIDE - owner * base - tl.minimum(owner, remainder)
        offset = index.to(tl.int64) * 2
        tl.store(requests + offset, table, index < N)
        tl.store(requests + offset + 1, local_row, index < N)
        tl.store(order + index, index, index < N)
        tl.store(groups + index, group, index < N)

    @triton.jit
    def _engram_route_splits_kernel(
        counts,
        routes,
        output,
        RANK: tl.constexpr,
        PEERS: tl.constexpr,
        COUNT_STRIDE: tl.constexpr,
        BLOCK_PEERS: tl.constexpr,
        BLOCK_TABLES: tl.constexpr,
    ):
        """Build both directions of every ticket's peer splits in one launch."""
        route = tl.program_id(0)
        offset = tl.load(routes + route * 2)
        tables = tl.load(routes + route * 2 + 1)
        peers = tl.arange(0, BLOCK_PEERS)
        columns = tl.arange(0, BLOCK_TABLES)
        valid = (peers[:, None] < PEERS) & (columns[None, :] < tables)
        sent = tl.load(
            counts + RANK * COUNT_STRIDE + offset + peers[:, None] * tables + columns[None, :],
            valid,
            other=0,
        )
        received = tl.load(
            counts + peers[:, None] * COUNT_STRIDE + offset + RANK * tables + columns[None, :],
            valid,
            other=0,
        )
        sent = tl.sum(sent, axis=1)
        received = tl.sum(received, axis=1)
        send_start = tl.cumsum(sent) - sent
        recv_start = tl.cumsum(received) - received
        forward = output + route * 2 * PEERS * 4 + peers * 4
        reverse = forward + PEERS * 4
        tl.store(forward, send_start, peers < PEERS)
        tl.store(forward + 1, sent, peers < PEERS)
        tl.store(forward + 2, recv_start, peers < PEERS)
        tl.store(forward + 3, received, peers < PEERS)
        tl.store(reverse, recv_start, peers < PEERS)
        tl.store(reverse + 1, received, peers < PEERS)
        tl.store(reverse + 2, send_start, peers < PEERS)
        tl.store(reverse + 3, sent, peers < PEERS)

    @triton.jit
    def _engram_validate_clamp_key_kernel(
        addresses,
        low,
        high,
        keys,
        violations,
        N,
        COLUMNS: tl.constexpr,
        USE_INT32: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Validate column bounds, clamp into range, and emit single-table sort keys."""
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = index < N
        col = index % COLUMNS
        row = tl.load(addresses + index, valid, other=0)
        lo = tl.load(low + col, valid, other=0)
        hi = tl.load(high + col, valid, other=0)
        out_of_range = (row < lo) | (row > hi)
        bad = tl.sum((valid & out_of_range).to(tl.int32), axis=0)
        if bad > 0:
            tl.atomic_add(violations, bad)
        clamped = tl.minimum(tl.maximum(row, lo), hi)
        if USE_INT32:
            tl.store(keys + index, clamped.to(tl.int32), valid)
        else:
            tl.store(keys + index, clamped, valid)

    @triton.jit
    def _engram_compact_single_table_kernel(
        keys,
        sources,
        segments,
        requests,
        order,
        inverse,
        starts,
        counts,
        N,
        base,
        remainder,
        large_end,
        small_base,
        TWO_COL_REQUESTS: tl.constexpr,
        WRITE_ORDER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Compact sorted single-table global rows directly into local IDs and peer counts."""
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = index < N
        key = tl.load(keys + index, valid, other=0).to(tl.int64)
        previous = tl.load(keys + index - 1, (index > 0) & valid, other=0).to(tl.int64)
        following = tl.load(keys + index + 1, index + 1 < N, other=0).to(tl.int64)
        owner = tl.where(
            key < large_end, key // (base + 1), remainder + (key - large_end) // small_base
        )
        prev_owner = tl.where(
            previous < large_end,
            previous // (base + 1),
            remainder + (previous - large_end) // small_base,
        )
        next_owner = tl.where(
            following < large_end,
            following // (base + 1),
            remainder + (following - large_end) // small_base,
        )
        segment = tl.load(segments + index, valid, other=0)
        source = tl.load(sources + index, valid, other=0)
        first = (index == 0) | (key != previous)
        local_row = key - owner * base - tl.minimum(owner, remainder)
        if TWO_COL_REQUESTS:
            destination = (segment - 1) * 2
            tl.store(requests + destination, 0, valid & first)
            tl.store(requests + destination + 1, local_row, valid & first)
        else:
            tl.store(
                requests + (segment - 1), local_row.to(requests.dtype.element_ty), valid & first
            )
        tl.store(inverse + source, segment - 1, valid)
        if WRITE_ORDER:
            tl.store(order + index, index, valid)
        tl.store(starts + owner, segment - 1, valid & ((index == 0) | (owner != prev_owner)))
        tl.store(counts + owner, segment, valid & ((index == N - 1) | (owner != next_owner)))

    @triton.jit
    def _engram_prepared_splits_kernel(
        send_counts,
        recv_counts,
        send_ends,
        recv_ends,
        splits,
        local_ranges,
        LSA_START: tl.constexpr,
        LSA_END: tl.constexpr,
        PEERS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Compute cumulative peer ends, forward/reverse splits, and LSA row ranges in one launch."""
        peer = tl.arange(0, BLOCK)
        valid = peer < PEERS
        sent = tl.load(send_counts + peer, valid, other=0)
        received = tl.load(recv_counts + peer, valid, other=0)
        send_end = tl.cumsum(sent, axis=0)
        recv_end = tl.cumsum(received, axis=0)
        send_start = send_end - sent
        recv_start = recv_end - received
        tl.store(send_ends + peer, send_end, valid)
        tl.store(recv_ends + peer, recv_end, valid)
        fwd = splits + peer * 4
        tl.store(fwd, send_start, valid)
        tl.store(fwd + 1, sent, valid)
        tl.store(fwd + 2, recv_start, valid)
        tl.store(fwd + 3, received, valid)
        rev = splits + PEERS * 4 + peer * 4
        tl.store(rev, recv_start, valid)
        tl.store(rev + 1, received, valid)
        tl.store(rev + 2, send_start, valid)
        tl.store(rev + 3, sent, valid)
        if LSA_END > LSA_START:
            tl.store(local_ranges + (peer - LSA_START), send_start, peer == LSA_START)
            tl.store(local_ranges + 1 + (peer - (LSA_END - 1)), send_end, peer == (LSA_END - 1))
            tl.store(local_ranges + 2 + (peer - LSA_START), recv_start, peer == LSA_START)
            tl.store(local_ranges + 3 + (peer - (LSA_END - 1)), recv_end, peer == (LSA_END - 1))

    @triton.jit
    def _engram_accumulate_rows_kernel(
        target,
        rows,
        order,
        gradients,
        N,
        D: tl.constexpr,
        TARGET_STRIDE: tl.constexpr,
        GRAD_STRIDE: tl.constexpr,
        ROW_STRIDE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        DEVICE_COUNT: tl.constexpr = False,
        ACCUMULATE: tl.constexpr = True,
    ):
        """One writer per sorted segment; sum duplicates sequentially in FP32 without atomics."""
        if DEVICE_COUNT:
            N = tl.load(N)
        first = tl.program_id(0).to(tl.int64)
        if first < N:
            source = tl.load(order + first).to(tl.int64)
            row = tl.load(rows + source * ROW_STRIDE)
            previous = tl.load(order + first - 1, first > 0, other=0).to(tl.int64)
            previous_row = tl.load(rows + previous * ROW_STRIDE, first > 0, other=0)
            if (first == 0) | (row != previous_row):
                cols = tl.arange(0, BLOCK_D)
                col_mask = cols < D
                # Fast path for the common single-row segment (no BLOCK_ROWS x D register tile).
                values = tl.zeros((BLOCK_D,), dtype=tl.float32) + tl.load(
                    gradients + source * GRAD_STRIDE + cols, col_mask, other=0.0
                ).to(tl.float32)
                start = first + 1
                in_b = start < N
                next_idx = tl.load(order + start, in_b, other=0).to(tl.int64)
                next_row = tl.load(rows + next_idx * ROW_STRIDE, in_b, other=0)
                more = in_b & (next_row == row)
                while more:
                    for step in tl.static_range(BLOCK_ROWS):
                        pos = start + step
                        p_in = pos < N
                        idx = tl.load(order + pos, p_in, other=0).to(tl.int64)
                        rid = tl.load(rows + idx * ROW_STRIDE, p_in, other=0)
                        match = p_in & (rid == row)
                        grad_row = tl.load(
                            gradients + idx * GRAD_STRIDE + cols, match & col_mask, other=0.0
                        ).to(tl.float32)
                        values = tl.where(match, values + grad_row, values)
                    start += BLOCK_ROWS
                    in_b = start < N
                    next_idx = tl.load(order + start, in_b, other=0).to(tl.int64)
                    next_row = tl.load(rows + next_idx * ROW_STRIDE, in_b, other=0)
                    more = in_b & (next_row == row)
                pointer = target + row.to(tl.int64) * TARGET_STRIDE + cols
                if ACCUMULATE:
                    old = tl.load(pointer, col_mask, other=0.0).to(tl.float32)
                    values = old + values
                tl.store(pointer, values.to(target.dtype.element_ty), col_mask)

    @triton.jit
    def _engram_prepared_gather_kernel(
        owner_rows,
        count,
        local_ranges,
        data,
        scales,
        output,
        WIDTH: tl.constexpr,
        SCALE_WIDTH: tl.constexpr,
        DATA_STRIDE: tl.constexpr,
        SCALE_STRIDE: tl.constexpr,
        OUT_STRIDE: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_SCALE: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        HAS_SCALES: tl.constexpr,
        SKIP_LOCAL: tl.constexpr,
    ):
        """Gather valid (optionally remote-only) owner rows into a fixed-capacity wire buffer."""
        total = tl.load(count)
        if SKIP_LOCAL:
            skip_lo = tl.load(local_ranges + 2)
            skip_hi = tl.load(local_ranges + 3)
            skip_len = skip_hi - skip_lo
            work = total - skip_len
        else:
            skip_lo = tl.zeros((), dtype=tl.int64)
            skip_len = tl.zeros((), dtype=tl.int64)
            work = total
        step = tl.num_programs(0).to(tl.int64) * BLOCK_ROWS
        cols = tl.arange(0, BLOCK_W)
        col_mask = cols < WIDTH
        base = tl.program_id(0).to(tl.int64) * BLOCK_ROWS
        while base < work:
            k = base + tl.arange(0, BLOCK_ROWS)
            valid = k < work
            pos = tl.where(k < skip_lo, k, k + skip_len) if SKIP_LOCAL else k
            row = tl.load(owner_rows + pos, valid, other=0).to(tl.int64)
            mask = valid[:, None] & col_mask[None, :]
            values = tl.load(data + row[:, None] * DATA_STRIDE + cols[None, :], mask=mask, other=0)
            tl.store(output + pos[:, None] * OUT_STRIDE + cols[None, :], values, mask=mask)
            if HAS_SCALES:
                scale_cols = tl.arange(0, BLOCK_SCALE)
                scale_mask = valid[:, None] & (scale_cols[None, :] < SCALE_WIDTH)
                svals = tl.load(
                    scales + row[:, None] * SCALE_STRIDE + scale_cols[None, :],
                    mask=scale_mask,
                    other=0,
                )
                tl.store(
                    output + pos[:, None] * OUT_STRIDE + WIDTH + scale_cols[None, :],
                    svals,
                    mask=scale_mask,
                )
            base += step

    @triton.jit
    def _engram_fill_owner_keys_kernel(
        owner_rows,
        recv_count,
        owner_keys,
        CAPACITY: tl.constexpr,
        SENTINEL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fill owner sort keys with valid rows and sentinel padding in one launch."""
        count = tl.load(recv_count)
        sentinel = tl.full((), SENTINEL, owner_keys.dtype.element_ty)
        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        in_bounds = idx < CAPACITY
        valid = idx < count
        row = tl.load(owner_rows + idx, valid, other=sentinel)
        tl.store(owner_keys + idx, tl.where(valid, row, sentinel), in_bounds)

    @triton.jit
    def _engram_row_lower_bound(rows, start, end, key, STRIDE: tl.constexpr):
        """Search independent sorted peer intervals, including empty intervals."""
        while tl.sum((start < end).to(tl.int32), axis=0) > 0:
            active = start < end
            middle = start + (end - start) // 2
            value = tl.load(rows + middle * STRIDE, active, other=0)
            right = active & (value < key)
            end = tl.where(active & (value >= key), middle, end)
            start = tl.where(right, middle + 1, start)
        return start

    @triton.jit
    def _engram_prepared_round_ranges_kernel(
        requests,
        owner_rows,
        splits,
        cuts,
        all_cuts,
        ranges,
        PEERS: tl.constexpr,
        ROUNDS: tl.constexpr,
        SENTINEL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Match complete-row send/receive intervals without a host count readback."""
        round_id = tl.program_id(0)
        peer = tl.arange(0, BLOCK)
        valid = peer < PEERS
        neg_one = tl.full((), -1, cuts.dtype.element_ty)
        sentinel = tl.full((), SENTINEL, cuts.dtype.element_ty)
        send_start = tl.load(splits + peer * 4, valid, other=0)
        send_end = send_start + tl.load(splits + peer * 4 + 1, valid, other=0)
        recv_start = tl.load(splits + peer * 4 + 2, valid, other=0)
        recv_end = recv_start + tl.load(splits + peer * 4 + 3, valid, other=0)
        send_low = tl.load(
            all_cuts + peer * (ROUNDS - 1) + round_id - 1, valid & (round_id > 0), other=neg_one
        )
        send_high = tl.load(
            all_cuts + peer * (ROUNDS - 1) + round_id,
            valid & (round_id < ROUNDS - 1),
            other=sentinel,
        )
        recv_low = tl.load(cuts + round_id - 1, round_id > 0, other=neg_one)
        recv_high = tl.load(cuts + round_id, round_id < ROUNDS - 1, other=sentinel)
        send_first = _engram_row_lower_bound(requests, send_start, send_end, send_low, 1)
        send_last = _engram_row_lower_bound(requests, send_first, send_end, send_high, 1)
        recv_first = _engram_row_lower_bound(owner_rows, recv_start, recv_end, recv_low, 1)
        recv_last = _engram_row_lower_bound(owner_rows, recv_first, recv_end, recv_high, 1)
        output = ranges + (round_id * PEERS + peer) * 4
        tl.store(output, send_first, valid)
        tl.store(output + 1, send_last - send_first, valid)
        # Keep original receive starts for remapping the stable owner order.
        tl.store(output + 2, recv_first, valid)
        tl.store(output + 3, recv_last - recv_first, valid)

    @triton.jit
    def _engram_prepared_round_order_kernel(
        owner_rows,
        owner_order,
        recv_ends,
        ranges,
        splits,
        sorted_offsets,
        round_rows,
        round_order,
        PEERS: tl.constexpr,
        ROUND: tl.constexpr,
        CAPACITY: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Map stable full-owner order to a compact peer-major gradient receive."""
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        first = tl.load(sorted_offsets + ROUND)
        end = tl.load(sorted_offsets + ROUND + 1)
        valid = (index < CAPACITY) & (first + index < end)
        source = tl.load(owner_order + first + index, valid, other=0)
        # upper_bound, not lower_bound: zero-length peers have repeated ends.
        low = tl.full((BLOCK,), 0, tl.int32)
        high = tl.full((BLOCK,), PEERS, tl.int32)
        while tl.sum((low < high).to(tl.int32), axis=0) > 0:
            active = low < high
            middle = low + (high - low) // 2
            boundary = tl.load(recv_ends + middle, valid & active, other=0)
            right = boundary <= source
            high = tl.where(active & (boundary > source), middle, high)
            low = tl.where(active & right, middle + 1, low)
        peer = low.to(tl.int64)
        old_start = tl.load(ranges + peer * 4 + 2, valid, other=0)
        new_start = tl.load(splits + peer * 4 + 2, valid, other=0)
        compact = new_start + source - old_start
        row = tl.load(owner_rows + source, valid, other=0)
        tl.store(round_rows + compact, row, valid)
        tl.store(round_order + index, compact, valid)

    @triton.jit
    def _mxfp8_gather_pack_kernel(
        data,
        scales,
        row_ids,
        table_order,
        packed,
        start,
        count,
        D: tl.constexpr,
        DATA_STRIDE: tl.constexpr,
        SCALE_STRIDE: tl.constexpr,
        ID_STRIDE: tl.constexpr,
        HAS_TABLE_ORDER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Gather one table directly into its slots in the EP return payload."""
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row, col = offset // (D + D // 32), offset % (D + D // 32)
        valid = row < count
        table_row = tl.load(row_ids + (start + row) * ID_STRIDE, valid, other=0)
        value = tl.load(data + table_row * DATA_STRIDE + col, valid & (col < D), other=0)
        scale = tl.load(scales + table_row * SCALE_STRIDE + col - D, valid & (col >= D), other=0)
        destination = start + row
        if HAS_TABLE_ORDER:
            destination = tl.load(table_order + destination, valid, other=0)
        tl.store(packed + destination * (D + D // 32) + col, tl.where(col < D, value, scale), valid)

    @triton.jit
    def _engram_inverse_permutation_kernel(order, inverse, count, BLOCK: tl.constexpr):
        """Map original token/head positions to received EP payload rows."""
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        original = tl.load(order + index, index < count, other=0)
        tl.store(inverse + original, index, index < count)

    @triton.jit
    def _mxfp8_repack_activation_kernel(
        packed,
        inverse,
        row_data,
        row_scales,
        col_data,
        col_scales,
        tokens,
        padded_tokens,
        D: tl.constexpr,
        WIDTH: tl.constexpr,
        ROW_SCALE_STRIDE: tl.constexpr,
        COL_SCALE_STRIDE: tl.constexpr,
        DTYPE: tl.constexpr,
        HAS_ORDER: tl.constexpr,
        NEEDS_WGRAD: tl.constexpr,
    ):
        """Restore heads and produce both GEMM orientations without a BF16 buffer."""
        rows = tl.program_id(0) * 32 + tl.arange(0, 32)
        cols = tl.program_id(1) * 32 + tl.arange(0, 32)
        valid_rows = (rows < tokens) & (tl.program_id(1) * 32 < WIDTH)
        # D is a multiple of 32: this block shares one retrieved row and scale per token.
        source = rows * (WIDTH // D) + tl.program_id(1) * 32 // D
        if HAS_ORDER:
            source = tl.load(inverse + source, valid_rows, other=0)
        raw = tl.load(
            packed + source[:, None] * (D + D // 32) + cols[None, :] % D,
            valid_rows[:, None],
            other=0,
        )
        scales = tl.load(
            packed + source * (D + D // 32) + D + tl.program_id(1) % (D // 32),
            valid_rows,
            other=127,
        )
        data_mask = (rows[:, None] < padded_tokens) & (cols[None, :] < WIDTH)
        tl.store(row_data + rows[:, None] * WIDTH + cols[None, :], raw, data_mask)
        # The grid covers TE's complete scale allocation, including 128-by-4 padding.
        tl.store(row_scales + rows * ROW_SCALE_STRIDE + tl.program_id(1), scales)
        if NEEDS_WGRAD:
            # Match TE dequantization and the logical dtype rounding before wgrad
            # quantization. In particular TE decodes E8M0 zero as FP32 zero.
            dequant_scale = (scales.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
            values = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32) * dequant_scale[:, None]
            values = values.to(DTYPE).to(tl.float32)
            # TE fmax ignores NaNs when reducing amax, but leaves them in the data.
            amax = tl.max(tl.where(values == values, tl.abs(values), 0.0), axis=0)
            scaled_amax = amax * (1.0 / 448.0)
            bits = scaled_amax.to(tl.uint32, bitcast=True)
            exponent, mantissa = (bits >> 23) & 255, bits & 0x7FFFFF
            # TE ptx::float_to_e8m0: round toward +inf, saturate, including subnormals.
            round_up = (mantissa > 0) & (exponent < 254)
            round_up = round_up & ((exponent != 0) | (mantissa > 0x400000))
            exponent = tl.minimum(exponent + round_up.to(tl.uint32), 254)
            reciprocal_bits = tl.where(exponent == 254, 0x00400000, (254 - exponent) << 23)
            reciprocal = reciprocal_bits.to(tl.float32, bitcast=True)
            quantized = (values * reciprocal[None, :]).to(
                tl.float8e4nv, fp_downcast_rounding='rtne'
            )
            tl.store(
                col_data + rows[:, None] * WIDTH + cols[None, :],
                quantized.to(tl.uint8, bitcast=True),
                data_mask,
            )
            tl.store(
                col_scales + tl.program_id(0) * COL_SCALE_STRIDE + cols,
                tl.where((tl.program_id(0) * 32 < padded_tokens) & (cols < WIDTH), exponent, 127),
            )


def _engram_fixed_bincount(indices, bins):
    """Count int64 routing IDs known to lie in [0, bins), without CUDA host reads."""
    assert indices.dtype == torch.int64 and bins > 0
    if indices.is_cuda:
        # Integer histc uses the same exact CUDA histogram as unweighted bincount.
        # Explicit bounds skip bincount's aminmax and host read, even with minlength.
        # Callers guarantee valid IDs; histc does not validate their range.
        return torch.histc(indices, bins=bins, min=0, max=bins)
    return torch.bincount(indices, minlength=bins)


def _engram_fixed_unique_requests(
    hash_ids,
    bases,
    remainders,
    ep_size,
    tables,
    stride,
    *,
    source_order=None,
    single_table_partition=None,
):
    """CUDA deduplication with capacity N; only counts describe the valid row prefix.

    The sort, mark, scan and compact scratch is lookup-local and released on its
    producing stream. Callers retain only the returned capacities until the batched
    count readback, then copy their valid prefixes into exact-sized persistent tensors.
    Graph callers may retain the stable source permutation in ``source_order``
    (int64 capacity N) to reuse it for duplicate-gradient reduction in backward.
    """
    rows = hash_ids.reshape(-1).long()
    capacity = rows.numel()
    inverse, order = torch.empty_like(rows), torch.empty_like(rows)
    requests = rows.new_empty((capacity, 2))
    counts = rows.new_zeros(ep_size * tables)
    if not capacity:
        return inverse, requests, order, counts

    if (
        tables == 1
        and single_table_partition is not None
        and stride <= torch.iinfo(torch.int32).max
    ):
        # Single-table row shards are a monotonic partition of global_row, so
        # sorting int32 global rows directly produces the exact owner-major order
        # at half the radix-sort key width without an owner-key encoding pass.
        base, remainder = single_table_partition
        keys = rows.to(torch.int32)
        keys, sources = torch.sort(keys, stable=True)
        if source_order is not None:
            source_order.copy_(sources)
        boundaries = torch.empty(capacity, dtype=torch.int32, device=rows.device)
        _engram_mark_unique_kernel[(triton.cdiv(capacity, 256),)](
            keys, keys, boundaries, capacity, True, 256
        )
        segments = torch.cumsum(boundaries, dim=0, dtype=torch.int64)
        starts = torch.zeros_like(counts)
        _engram_compact_single_table_kernel[(triton.cdiv(capacity, 256),)](
            keys,
            sources,
            segments,
            requests,
            order,
            inverse,
            starts,
            counts,
            capacity,
            base,
            remainder,
            (base + 1) * remainder,
            max(base, 1),
            True,
            True,
            256,
        )
        counts.sub_(starts)
        return inverse, requests, order, counts

    encoded = ep_size * tables * stride - 1 <= torch.iinfo(torch.int64).max
    groups = None
    if encoded:
        keys = torch.empty_like(rows)
        _engram_owner_key_kernel[(triton.cdiv(capacity, 256),)](
            rows, bases, remainders, keys, capacity, rows.stride(0), tables, stride, 256
        )
        keys, sources = torch.sort(keys, stable=True)
    else:
        # Avoid overflowing both owner-prefixed and table-prefixed int64 keys.
        # Each stable sort has a statically known output size, including this rare path.
        table_ids = torch.arange(capacity, device=rows.device, dtype=torch.int64) % tables
        base, remainder = bases[table_ids], remainders[table_ids]
        large_end = (base + 1) * remainder
        owners = torch.where(
            rows < large_end,
            rows // (base + 1),
            remainder + (rows - large_end) // base.clamp_min(1),
        )
        sources = torch.argsort(rows, stable=True)
        for column in (table_ids, owners):
            sources = sources[torch.argsort(column[sources], stable=True)]
        keys = rows[sources]
        groups = (owners * tables + table_ids)[sources]

    if source_order is not None:
        # Compaction assigns monotonically increasing inverse IDs in this order.
        # Stability preserves the original request order within each duplicate ID,
        # so this is exactly argsort(inverse, stable=True), without another sort.
        source_order.copy_(sources)

    boundaries = torch.empty(capacity, dtype=torch.int32, device=rows.device)
    _engram_mark_unique_kernel[(triton.cdiv(capacity, 256),)](
        keys, groups, boundaries, capacity, encoded, 256
    )
    segments = torch.cumsum(boundaries, dim=0, dtype=torch.int64)
    starts = torch.zeros_like(counts)
    _engram_compact_unique_kernel[(triton.cdiv(capacity, 256),)](
        keys,
        groups,
        sources,
        segments,
        bases,
        remainders,
        requests,
        order,
        inverse,
        starts,
        counts,
        capacity,
        tables,
        stride,
        encoded,
        256,
    )
    counts.sub_(starts)
    return inverse, requests, order, counts


def _mxfp8_pack_lookup(
    weights, row_ids, table_order, table_counts, embedding_dim, *, use_fused=True
):
    """Pack raw table values/scales in request order, with a native reference fallback."""
    packed = torch.empty(
        (row_ids.numel(), embedding_dim + embedding_dim // 32),
        device=row_ids.device,
        dtype=torch.uint8,
    )
    start = 0
    for weight, count in zip(weights, table_counts):
        if not is_mxfp8tensor(weight):
            raise RuntimeError('Move Engram FP8 tables to CUDA before performing lookups')
        storage = weight if hasattr(weight, '_rowwise_data') else weight.data
        if getattr(storage, '_with_gemm_swizzled_scales', False):
            raise ValueError('Engram FP8 table lookup requires unswizzled rowwise scales')
        if count:
            if use_fused and HAVE_TRITON and row_ids.is_cuda:
                _mxfp8_gather_pack_kernel[(triton.cdiv(count * packed.shape[1], 1024),)](
                    storage._rowwise_data,
                    storage._rowwise_scale_inv,
                    row_ids,
                    table_order,
                    packed,
                    start,
                    count,
                    embedding_dim,
                    storage._rowwise_data.stride(0),
                    storage._rowwise_scale_inv.stride(0),
                    row_ids.stride(0),
                    table_order is not None,
                    1024,
                )
            else:
                ids = row_ids.narrow(0, start, count)
                values = torch.cat(
                    (
                        storage._rowwise_data.index_select(0, ids),
                        storage._rowwise_scale_inv[:, : embedding_dim // 32].index_select(0, ids),
                    ),
                    dim=-1,
                )
                if table_order is None:
                    packed[start : start + count].copy_(values)
                else:
                    packed.index_copy_(0, table_order.narrow(0, start, count), values)
        start += count
    return packed


def _mxfp8_quantizer():
    """Use the same E4M3/E8M0 representation as TE's MXFP8 Linear."""
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
    from transformer_engine_torch import DType

    quantizer = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=False)
    quantizer.optimize_for_gemm = False
    return quantizer


def _mxfp8_lookup_activation(
    packed,
    embedding_dim,
    output_width,
    dtype,
    needs_wgrad,
    order=None,
    *,
    use_fused=True,
    inverse=None,
):
    """Repack retrieved bytes for GEMM; only the batch needs a columnwise representation."""
    if order is not None and inverse is not None:
        raise ValueError("Specify either request order or an explicit inverse map")
    rows = packed.shape[0] if inverse is None else inverse.numel()
    tokens = rows * embedding_dim // output_width
    # An empty requester still participates in EP and backward; give GEMM a valid tile.
    padded_tokens = max(32, (tokens + 31) // 32 * 32)
    quantizer = _mxfp8_quantizer()
    if use_fused and HAVE_TRITON and packed.is_cuda:
        quantizer.set_usage(rowwise=True, columnwise=needs_wgrad)
        output = quantizer.make_empty(
            (padded_tokens, output_width), dtype=dtype, device=packed.device
        )
        if order is not None and order.numel():
            inverse = torch.empty_like(order)
            _engram_inverse_permutation_kernel[(triton.cdiv(order.numel(), 1024),)](
                order, inverse, order.numel(), 1024
            )
        _mxfp8_repack_activation_kernel[
            (output._rowwise_scale_inv.shape[0] // 32, output._rowwise_scale_inv.shape[1])
        ](
            packed,
            inverse,
            output._rowwise_data,
            output._rowwise_scale_inv,
            output._columnwise_data,
            output._columnwise_scale_inv,
            tokens,
            padded_tokens,
            embedding_dim,
            output_width,
            output._rowwise_scale_inv.stride(0),
            output._columnwise_scale_inv.stride(0) if needs_wgrad else 0,
            {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}[dtype],
            inverse is not None,
            needs_wgrad,
        )
        return output

    if inverse is not None:
        packed = packed.index_select(0, inverse)
    if order is not None:
        ordered = torch.empty_like(packed)
        ordered.index_copy_(0, order, packed)
        packed = ordered
    output = quantizer.make_empty((padded_tokens, output_width), dtype=dtype, device=packed.device)
    output._rowwise_data.zero_()
    # E8M0 byte 127 encodes scale 1, including the unused alignment padding.
    output._rowwise_scale_inv.fill_(127)
    output._rowwise_data[:tokens].copy_(packed[:, :embedding_dim].reshape(tokens, output_width))
    output._rowwise_scale_inv[:tokens, : output_width // 32].copy_(
        packed[:, embedding_dim:].reshape(tokens, output_width // 32)
    )
    if needs_wgrad:
        # The forward uses the original retrieved rowwise bytes. wgrad needs columnwise
        # quantization of this batch, whose row ordering differs from the embedding table.
        dequantized = output.dequantize()
        quantizer.set_usage(rowwise=False, columnwise=True)
        columnwise = quantizer(dequantized)
        output._columnwise_data = columnwise._columnwise_data
        output._columnwise_scale_inv = columnwise._columnwise_scale_inv
        output._get_quantizer().set_usage(rowwise=True, columnwise=True)
    return output


def _embedding_row_gradients(row_ids, grad_output, shape, dtype):
    """Accumulate repeated row IDs in FP32, then cast once per touched row."""
    grad_weight = torch.zeros(shape, dtype=dtype, device=grad_output.device)
    if row_ids.numel():
        order = torch.argsort(row_ids, stable=True)
        sorted_rows = row_ids.index_select(0, order)
        accumulation_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        sorted_grads = grad_output.index_select(0, order).to(accumulation_dtype)
        unique_rows, counts = torch.unique_consecutive(sorted_rows, return_counts=True)
        row_grads = torch.segment_reduce(sorted_grads, 'sum', lengths=counts)
        grad_weight.index_copy_(0, unique_rows, row_grads.to(dtype))
    return grad_weight


class _EngramExchangePlan(NamedTuple):
    """Lookup-local sizes for interleaved dispatches, retained through backward."""

    max_rows: int
    recv_rows: tuple[int, ...]


@dataclass
class _EngramRowExchangePlan:
    """Ticket-local peer counts and immutable device splits, in source order.

    The caller must join the split producer stream before first use; runtime
    preparation does this through ``EngramRuntime._stream_context``.
    """

    max_rows: int
    peer_counts: Tensor
    device_splits: Tensor | None = None
    device_cache: object = None


class _EngramAllToAll:
    """Exact variable-split exchanges, independent of the MoE dispatcher and its buffers.

    HybridEP dispatch treats each row as a top-1 token and each shard rank as an expert.
    Packets contain an integer ordering key followed by opaque bytes. Dispatch copies
    UINT16 words without arithmetic; combine would sum BF16 values and corrupt integer
    IDs and MXFP8 data/scales, so the return and gradient paths also use dispatch.

    The "static" backend has no variable-split transport: its lookups size every exchange
    from the table layout (see ``static_exchange``), so this object only records the group.
    """

    def __init__(self, group, backend="nccl", chunk_size=4096, max_row_bytes=16):
        if backend not in ("nccl", "hybridep", "symmetric", "static"):
            raise ValueError(f"Unknown Engram communication backend: {backend}")
        if chunk_size <= 0 or chunk_size % 64:
            raise ValueError("Engram hybridep_chunk_size must be a positive multiple of 64")
        self.group = group
        self.size, self.rank = get_pg_size(group), get_pg_rank(group)
        self.backend, self.chunk_size = backend, chunk_size
        # HybridEP's UINT16 TMA path requires a multiple of 16 channels (32 bytes).
        self.max_packet_bytes = (max(16, max_row_bytes) + 8 + 31) // 32 * 32
        self.buffer = None
        self.workspace_bytes = 64 * 1024**2
        self.device_transport = (
            require(
                "megatron.core.ops.engram", "EngramDeviceTransport", needed_by="Engram symmetric"
            ).EngramDeviceTransport(group)
            if backend == "symmetric"
            else None
        )

    def _reject_static(self):
        if self.backend == "static":
            raise RuntimeError(
                "Engram communication_backend='static' has no variable-split exchange; "
                "use EPShardedMultiTableEmbedding's lookups"
            )

    def exchange_counts(self, send_counts, *, global_counts=False):
        """Return peer splits, owner table counts, and forward/reverse exchange plans."""
        self._reject_static()
        if self.backend == "nccl" and not global_counts:
            recv_counts = torch.empty_like(send_counts)
            torch.distributed.all_to_all_single(recv_counts, send_counts, group=self.group)
            sent, received = torch.stack((send_counts, recv_counts)).view(2, self.size, -1).cpu()
            plans = (None, None)
        else:
            gathered = send_counts.new_empty(self.size * send_counts.numel())
            torch.distributed.all_gather_into_tensor(gathered, send_counts, group=self.group)
            # One host transfer per lookup provides exact counts for every round in
            # all three directions. Never cache the current plan on the transport:
            # another microbatch may run before this lookup's backward.
            counts = gathered.view(self.size, self.size, -1).cpu()
            sent, received = counts[self.rank], counts[:, self.rank]
            peer_counts = counts.sum(dim=-1)
            plans = (
                (self._hybridep_plan(peer_counts), self._hybridep_plan(peer_counts.T))
                if self.backend == 'hybridep' and not global_counts
                else (
                    _EngramRowExchangePlan(int(peer_counts.sum(1).max()), peer_counts),
                    _EngramRowExchangePlan(
                        int(peer_counts.sum(0).max()), peer_counts.T.contiguous()
                    ),
                )
            )
        return (
            sent.sum(dim=1).tolist(),
            received.sum(dim=1).tolist(),
            received.sum(dim=0).tolist(),
            plans,
        )

    def _hybridep_plan(self, peer_counts):
        """Count rows destined for this rank when round r sends indices r::rounds."""
        max_rows = int(peer_counts.sum(dim=1).max())
        rounds = (max_rows + self.chunk_size - 1) // self.chunk_size
        if rounds == 0:
            return _EngramExchangePlan(0, ())
        ends = peer_counts.cumsum(dim=1)[:, self.rank]
        starts = ends - peer_counts[:, self.rank]
        offsets = torch.arange(rounds, dtype=torch.int64, device="cpu")[:, None]
        # Number of indices congruent to r modulo rounds in each [start, end).
        received = ((ends + rounds - 1 - offsets) // rounds) - (
            (starts + rounds - 1 - offsets) // rounds
        )
        return _EngramExchangePlan(max_rows, tuple(received.sum(dim=1).tolist()))

    def exchange_counts_batch(self, send_counts, *, table_storage=None):
        """Prepare routes and optional window changes with one collective/host transfer."""
        if not send_counts:
            return ([], []) if table_storage is not None else []
        count_size = sum(value.numel() for value in send_counts)
        packed_counts = send_counts
        if table_storage is not None:
            changed = self.device_transport._table_changes(table_storage)
            flags = torch.tensor(
                changed, dtype=send_counts[0].dtype, pin_memory=send_counts[0].is_cuda
            ).to(send_counts[0].device, non_blocking=True)
            packed_counts = [*send_counts, flags]
        packed = torch.cat(packed_counts)
        if self.size > 1:
            gathered = packed.new_empty(self.size * packed.numel())
            torch.distributed.all_gather_into_tensor(gathered, packed, group=self.group)
        else:
            gathered = packed
        gathered = gathered.view(self.size, -1)
        host = gathered.cpu()
        changed = host[:, count_size:].bool().any(0).tolist() if table_storage is not None else None
        sizes = [value.numel() for value in send_counts]
        device_splits = (
            self._device_row_splits(gathered, sizes)
            if self.backend == 'symmetric' and self.size > 1
            else None
        )
        result = []
        for index, counts in enumerate(host[:, :count_size].split(sizes, dim=1)):
            counts = counts.reshape(self.size, self.size, -1)
            sent, received = counts[self.rank], counts[:, self.rank]
            peers = counts.sum(-1)
            forward_splits = reverse_splits = None
            if device_splits is not None:
                forward_splits, reverse_splits = device_splits[index].unbind(0)
            result.append(
                (
                    sent.sum(1).tolist(),
                    received.sum(1).tolist(),
                    received.sum(0).tolist(),
                    (
                        (
                            _EngramRowExchangePlan(int(peers.sum(1).max()), peers, forward_splits),
                            _EngramRowExchangePlan(
                                int(peers.sum(0).max()), peers.T.contiguous(), reverse_splits
                            ),
                        )
                        if self.size > 1
                        else (None, None)
                    ),
                )
            )
        return (result, changed) if table_storage is not None else result

    def _device_row_splits(self, gathered, sizes):
        """Keep dynamic counts on the device; only static route headers cross from the host."""
        if gathered.is_cuda and HAVE_TRITON:
            descriptors, offset = [], 0
            for size in sizes:
                descriptors.append((offset, size // self.size))
                offset += size
            routes = torch.tensor(descriptors, dtype=torch.int64, pin_memory=True).to(
                gathered.device, non_blocking=True
            )
            splits = gathered.new_empty((len(sizes), 2, self.size, 4))
            _engram_route_splits_kernel[(len(sizes),)](
                gathered,
                routes,
                splits,
                self.rank,
                self.size,
                gathered.stride(0),
                triton.next_power_of_2(self.size),
                triton.next_power_of_2(max(size // self.size for size in sizes)),
            )
            return splits
        result = []
        for counts in gathered[:, : sum(sizes)].split(sizes, dim=1):
            peers = counts.reshape(self.size, self.size, -1).sum(-1)
            totals = torch.stack((peers[self.rank], peers[:, self.rank]), dim=1)
            starts = totals.cumsum(0) - totals
            result.append(
                torch.stack((starts[:, 0], totals[:, 0], starts[:, 1], totals[:, 1]), dim=1)
            )
            result.append(
                torch.stack((starts[:, 1], totals[:, 1], starts[:, 0], totals[:, 0]), dim=1)
            )
        return torch.stack(result).view(len(sizes), 2, self.size, 4)

    def exchange(self, input_, output_splits, input_splits, plan=None):
        """Return rows ordered by source rank, then by their original position."""
        self._reject_static()
        if self.backend == "nccl":
            output = input_.new_empty((sum(output_splits), *input_.shape[1:]))
            torch.distributed.all_to_all_single(
                output,
                input_.contiguous(),
                output_split_sizes=output_splits,
                input_split_sizes=input_splits,
                group=self.group,
            )
            return output
        if self.backend == 'symmetric':
            return self._symmetric_exchange(input_, output_splits, input_splits, plan)
        return self._hybridep_exchange(input_, output_splits, input_splits, plan)

    def _symmetric_exchange(self, input_, output_splits, input_splits, plan):
        if not isinstance(plan, _EngramRowExchangePlan):
            raise ValueError("Engram symmetric requires a lookup-local row exchange plan")
        return self.device_transport.exchange(
            input_, output_splits, input_splits, plan, self.workspace_bytes
        )

    @staticmethod
    def _table_storage(module):
        """Expose rowwise storage after the caller has completed parameter publication."""
        data, scales = [], []
        for table in module.tables:
            weight = table.weight
            if table.fp8_storage:
                if not is_mxfp8tensor(weight):
                    raise RuntimeError("Move Engram FP8 tables to CUDA before performing lookups")
                storage = weight if hasattr(weight, "_rowwise_data") else weight.data
                if getattr(storage, "_with_gemm_swizzled_scales", False):
                    raise ValueError("Engram FP8 lookup requires unswizzled rowwise scales")
                data.append(storage._rowwise_data)
                scales.append(storage._rowwise_scale_inv)
            else:
                data.append(weight)
        return data, scales

    def prepare_tables(self, modules, *, storage=None, changed=None):
        """Validate windows collectively and retain their storage for this schedule."""
        if storage is None:
            storage = [(module, *self._table_storage(module)) for module in modules]
        if not storage:
            return {}
        self.device_transport._initialize(storage[0][1][0].device, self.workspace_bytes)
        registrations = self.device_transport._register_tables_batch(storage, changed=changed)
        return {
            module: (data, scales, registration)
            for (module, data, scales), registration in zip(storage, registrations)
        }

    def lookup(self, module, ticket):
        """Read local-domain tables directly; GIN services only remote-domain rows."""
        if ticket.table_registration is None:
            data, scales = self._table_storage(module)
            registration = None
        else:
            data, scales, registration = ticket.table_registration
        payload = self.device_transport.lookup(
            module,
            data,
            scales,
            ticket.requests,
            ticket.send_splits,
            ticket.recv_splits,
            ticket.plans,
            self.workspace_bytes,
            registration=registration,
            owner_requests=ticket.owner_requests,
            table_read_token=ticket.table_read_token,
        )
        return payload if scales else payload.view(module.tables[0].weight.dtype)

    def _hybridep_exchange(self, input_, output_splits, input_splits, plan):
        if isinstance(plan, _EngramRowExchangePlan):
            plan = self._hybridep_plan(plan.peer_counts)
        if not input_.is_cuda:
            raise ValueError("Engram HybridEP communication requires CUDA tensors")
        if self.size > 8192:
            raise ValueError("Engram HybridEP top-1 routing supports at most 8192 EP ranks")
        if sum(input_splits) != input_.shape[0]:
            raise ValueError("Engram input splits must cover every input row")
        if plan is None:
            raise ValueError("Engram HybridEP exchange requires a lookup-local plan")

        # All ranks participate in the same bounded number of dispatches, including
        # empty requesters/owners. Capacity never scales with the full sequence length.
        max_rows, recv_rows = plan
        rounds = len(recv_rows)
        output_rows = sum(output_splits)
        if sum(recv_rows) != output_rows or input_.shape[0] > max_rows:
            raise ValueError("Engram HybridEP plan does not match the exchange splits")
        if max_rows == 0:
            return input_.new_empty((output_rows, *input_.shape[1:]))

        if self.buffer is None:
            try:
                from deep_ep import HybridEPBuffer
            except ImportError as exc:
                raise ImportError("Engram hybridep requires DeepEP with HybridEPBuffer") from exc
            self.buffer = HybridEPBuffer(
                self.group,
                hidden_dim=self.max_packet_bytes // 2,
                max_num_of_tokens_per_rank=self.chunk_size,
                # Four slots satisfy HybridEP's TMA alignment even for NVLink domains
                # of size one or two. Only slot zero on each rank receives requests.
                num_local_experts=4,
                use_fp8=False,
                # Match the supported MoE setting; custom all-gather can hang on MNNVL.
                enable_custom_allgather=False,
            )

        payload = input_.contiguous().view(torch.uint8).flatten(1)
        row_bytes = payload.shape[1]
        packet_bytes = (8 + row_bytes + 31) // 32 * 32
        destinations = torch.repeat_interleave(
            torch.arange(self.size, dtype=torch.int16, device=input_.device) * 4,
            torch.tensor(input_splits, dtype=torch.int64, device=input_.device),
            output_size=input_.shape[0],
        )
        output = payload.new_empty((output_rows, row_bytes))
        keys = torch.empty(output_rows, dtype=torch.int64, device=input_.device)
        packet = payload.new_zeros((self.chunk_size, packet_bytes))
        routes = torch.full((self.chunk_size, 1), -1, dtype=torch.int16, device=input_.device)
        received_rows = 0
        for round_id, expected_rows in enumerate(recv_rows):
            # Spread every owner's sorted segment across rounds instead of sending
            # to just the first few owners in round zero. Keep the original indices
            # in the packet keys to restore the same order as NCCL after reception.
            count = max(0, (input_.shape[0] + rounds - 1 - round_id) // rounds)
            routes.fill_(-1)
            if count:
                source_keys = torch.arange(round_id, input_.shape[0], rounds, device=input_.device)
                source_keys += self.rank * max_rows
                packet[:count, :8].copy_(source_keys.view(torch.uint8).view(count, 8))
                packet[:count, 8 : 8 + row_bytes].copy_(payload[round_id::rounds])
                routes[:count, 0].copy_(destinations[round_id::rounds])
            received, _, _, _, _ = self.buffer.dispatch_with_permute(
                hidden=packet.view(torch.bfloat16),
                topk_idx=routes,
                num_of_experts=self.size * 4,
                num_of_experts_per_rank=4,
                use_fp8=False,
                pad_multiple=1,
                num_permuted_tokens=expected_rows,
                non_blocking=True,
            )
            # No capacity/drop budget: keep every routed row, even for an all-to-one
            # hotspot. Copy before reusing HybridEP's workspace in the next dispatch.
            received = received.view(torch.uint8)
            count = received.shape[0]
            end = received_rows + count
            keys[received_rows:end].copy_(received[:, :8].contiguous().view(torch.int64).flatten())
            output[received_rows:end].copy_(received[:, 8 : 8 + row_bytes])
            received_rows = end
        if received_rows != output_rows:
            raise RuntimeError(
                f"Engram HybridEP received {received_rows} rows, expected {output_rows}"
            )
        order = torch.argsort(keys)
        return output.index_select(0, order).view(input_.dtype).view(output_rows, *input_.shape[1:])


class _MXFP8EngramLookup(torch.autograd.Function):
    """Exchange FP8 bytes/scales forward and high-precision row gradients backward."""

    @staticmethod
    def forward(ctx, module, hash_ids, output_width, needs_wgrad, *weights):
        requests, order, send_splits, recv_splits, table_counts, plans = module._route_requests(
            hash_ids
        )
        # V4.1 combines its hash heads into one table, so no table permutation is needed.
        table_order = torch.argsort(requests[:, 0], stable=True) if len(weights) > 1 else None
        row_ids = requests[:, 1]
        if table_order is not None:
            row_ids = row_ids.index_select(0, table_order)
        width = module.embedding_dim
        packed = _mxfp8_pack_lookup(weights, row_ids, table_order, table_counts, width)
        if module.ep_size > 1:
            packed = module.communication.exchange(packed, send_splits, recv_splits, plans[1])
        else:
            order = None
        ctx.save_for_backward(row_ids, table_order, order)
        ctx.communication, ctx.ep_size = module.communication, module.ep_size
        ctx.send_splits, ctx.recv_splits = send_splits, recv_splits
        ctx.request_plan = plans[0]
        ctx.table_counts = table_counts
        ctx.shapes = [tuple(weight.shape) for weight in weights]
        ctx.dtypes = [weight.dtype for weight in weights]
        ctx.width, ctx.rows = width, hash_ids.numel()
        return _mxfp8_lookup_activation(
            packed, width, output_width, weights[0].dtype, needs_wgrad, order
        )

    @staticmethod
    def backward(ctx, grad_output):
        row_ids, table_order, order = ctx.saved_tensors
        # Discard token alignment padding before reversing the request permutation.
        grad = grad_output.reshape(-1)[: ctx.rows * ctx.width].view(ctx.rows, ctx.width)
        if order is not None:
            grad = grad.index_select(0, order)
        if ctx.ep_size > 1:
            grad = ctx.communication.exchange(
                grad, ctx.recv_splits, ctx.send_splits, ctx.request_plan
            )
        if table_order is not None:
            grad = grad.index_select(0, table_order)
        gradients, start = [], 0
        for count, shape, dtype in zip(ctx.table_counts, ctx.shapes, ctx.dtypes):
            gradients.append(
                _embedding_row_gradients(
                    row_ids.narrow(0, start, count), grad.narrow(0, start, count), shape, dtype
                )
            )
            start += count
        return None, None, None, None, *gradients


class _DifferentiableEngramAllToAll(torch.autograd.Function):
    """Variable-split all-to-all with Engram-specific forward/backward NVTX ranges."""

    @staticmethod
    def forward(
        ctx, communication, input_: Tensor, output_splits: list[int], input_splits: list[int], plans
    ):
        """Exchange owner embeddings while retaining peer splits for the reverse exchange."""
        ctx.communication = communication
        ctx.output_splits = output_splits
        ctx.input_splits = input_splits
        ctx.request_plan = plans[0]
        message = "engram.lookup.return-a2a.forward"
        nvtx_range_push(message)
        try:
            return communication.exchange(input_, output_splits, input_splits, plans[1])
        finally:
            nvtx_range_pop(message)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        """Return embedding gradients to the owners using the reversed peer splits."""
        message = "engram.lookup.return-a2a.backward"
        nvtx_range_push(message)
        try:
            grad_input = ctx.communication.exchange(
                grad_output, ctx.input_splits, ctx.output_splits, ctx.request_plan
            )
        finally:
            nvtx_range_pop(message)
        return None, grad_input, None, None, None


class _DeterministicEmbedding(torch.autograd.Function):
    """Embedding lookup with sorted, segmented accumulation for repeated-row gradients."""

    @staticmethod
    def forward(ctx, weight: Tensor, row_ids: Tensor) -> Tensor:
        """Gather requested rows and save their IDs for deterministic accumulation."""
        ctx.save_for_backward(row_ids)
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        return weight.index_select(0, row_ids)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None]:
        """Sum duplicate-row gradients in sorted order and write each unique row once."""
        message = "engram.embedding.backward"
        nvtx_range_push(message)
        try:
            (row_ids,) = ctx.saved_tensors
            return (
                _embedding_row_gradients(row_ids, grad_output, ctx.weight_shape, ctx.weight_dtype),
                None,
            )
        finally:
            nvtx_range_pop(message)


def get_contiguous_row_range(global_rows: int, rank: int, world_size: int) -> tuple[int, int]:
    """Return the balanced, unpadded contiguous row interval owned by ``rank``."""
    if global_rows < 0:
        raise ValueError(f"global_rows must be nonnegative, got {global_rows}.")
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}.")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}.")
    base, remainder = divmod(global_rows, world_size)
    start = rank * base + min(rank, remainder)
    local_rows = base + int(rank < remainder)
    return start, start + local_rows


class EPShardedEmbeddingTable(MegatronModule):
    """One prime-sized embedding table sharded over an explicit EP group."""

    def __init__(
        self,
        config,
        global_num_embeddings: int,
        embedding_dim: int,
        init_method: Callable[[Tensor], None],
        ep_group=None,
        tp_group=None,
        expt_dp_group=None,
        fp8_storage: bool = False,
    ) -> None:
        super().__init__(config=config)
        self.global_num_embeddings = global_num_embeddings
        self.embedding_dim = embedding_dim
        self.fp8_storage = fp8_storage
        if fp8_storage and embedding_dim % 32:
            raise ValueError('Engram MXFP8 requires embedding_dim divisible by 32')
        if fp8_storage and config.params_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError('Engram MXFP8 primary weights require FP16/BF16 model parameters')
        self.tp_group = tp_group
        self.expt_dp_group = expt_dp_group
        self.deterministic_mode = getattr(config, "deterministic_mode", False)
        self.ep_rank = get_pg_rank(ep_group)
        self.ep_size = get_pg_size(ep_group)
        self.row_start, self.row_end = get_contiguous_row_range(
            global_num_embeddings, self.ep_rank, self.ep_size
        )
        physical_rows = self.row_end - self.row_start
        if fp8_storage:
            physical_rows = (physical_rows + 31) // 32 * 32

        device = (
            torch.device("cpu") if config.use_cpu_initialization else torch.cuda.current_device()
        )
        self.weight = nn.Parameter(
            torch.empty((physical_rows, embedding_dim), device=device, dtype=config.params_dtype)
        )
        if config.perform_initialization:
            self._initialize_weight(init_method)
        with torch.no_grad():
            self.weight[self.local_num_embeddings :].zero_()

        # The row shard is distinct across EP and synchronized only over expert-DP.
        self.weight.allreduce = False
        self.weight.is_engram_embedding = True
        self.weight.is_embedding_or_output_parameter = True
        # Matrix optimizers need the logical row partition, independently of DP replication.
        self.weight.row_shard_group = ep_group
        self.weight.row_shard_global_rows = global_num_embeddings
        self.weight.row_shard_start = self.row_start
        self.weight.row_shard_local_rows = self.local_num_embeddings
        self.weight.mxfp8_requires_columnwise = False
        if config.sequence_parallel:
            self.weight.sequence_parallel = True
        self._quantize_weight()

    def _quantize_weight(self):
        """Materialize primary FP8 storage, retaining the original optimizer initializer."""
        if not self.fp8_storage or self.weight.device.type != 'cuda' or is_mxfp8tensor(self.weight):
            return
        source = self.weight
        quantizer = _mxfp8_quantizer()
        weight = quantizer.make_empty(source.shape, dtype=source.dtype, device=source.device)
        if source.numel():
            copy_tensor_to_quantized_param(weight, source.detach())
        self.weight = nn.Parameter(weight, requires_grad=source.requires_grad)
        self.weight.__dict__.update(source.__dict__)
        if torch.is_grad_enabled():
            # Match TE Linear's native primary-weight contract: only optimizer owners keep
            # FP32 masters, and the factory releases all remaining CPU initializers.
            self.weight._high_precision_init_val = source.detach().cpu()
            self.weight.get_high_precision_init_val = MethodType(
                lambda parameter: parameter._high_precision_init_val, self.weight
            )
            self.weight.clear_high_precision_init_val = MethodType(
                lambda parameter: setattr(parameter, '_high_precision_init_val', None), self.weight
            )

    def _apply(self, fn, recurse=True):
        """Preserve parameter metadata through device/dtype moves and FP8 materialization."""
        source = self.weight
        attributes = dict(source.__dict__)
        result = super()._apply(fn, recurse=recurse)
        # PyTorch swaps traceable tensor subclasses even for no-op conversions. As in
        # TE's BaseModule, restore external metadata without replacing the new storage.
        for name, value in attributes.items():
            if name in self.weight.__dict__:
                continue
            if isinstance(value, MethodType) and value.__self__ is source:
                value = MethodType(value.__func__, self.weight)
            setattr(self.weight, name, value)
        # CPU initialization may precede the model's move to its training device.
        self._quantize_weight()
        return result

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """Use the bounded quantization path for high-precision checkpoint weights."""
        key = prefix + 'weight'
        source = state_dict.get(key)
        if (
            is_mxfp8tensor(self.weight)
            and isinstance(source, Tensor)
            and source.shape == self.weight.shape
        ):
            with torch.no_grad():
                copy_tensor_to_quantized_param(self.weight, source)
            # The normal loader still checks missing/unexpected keys. Give it the
            # already loaded parameter so it does not requantize the entire table.
            state_dict = state_dict.copy()
            state_dict[key] = self.weight
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _initialize_weight(self, init_method: Callable[[Tensor], None]) -> None:
        """Initialize the row shard on a forked RNG stream keyed by (table, EP rank).

        EP ranks own different row counts (prime table sizes never divide evenly), so drawing
        from the default generator would desynchronize it across EP ranks and silently diverge
        every subsequently initialized replicated parameter across data-parallel peers. The
        fork keeps the default stream untouched; the shard seed varies only with the globally
        unique prime table size and the EP rank, so TP and expert-DP replicas stay identical
        while EP shards are decorrelated.
        """
        base_seed = torch.initial_seed() % (2**31)
        shard_seed = base_seed + 100003 * self.global_num_embeddings + self.ep_rank
        devices = [self.weight.device] if self.weight.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            if devices:
                torch.cuda.manual_seed(shard_seed)
            else:
                # Seed only the CPU generator: torch.manual_seed would also reseed every CUDA
                # default generator with the EP-rank-dependent shard seed, and fork_rng([])
                # restores only the CPU state.
                torch.default_generator.manual_seed(shard_seed)
            init_method(self.weight[: self.local_num_embeddings])

    @property
    def local_num_embeddings(self) -> int:
        """Number of rows owned by this rank."""
        return self.row_end - self.row_start

    def forward(self, local_row_ids: Tensor) -> Tensor:
        """Look up owner-local row IDs."""
        if self.fp8_storage:
            raise RuntimeError('Use lookup_quantized for primary MXFP8 Engram tables')
        if self.deterministic_mode:
            return _DeterministicEmbedding.apply(self.weight, local_row_ids)
        return F.embedding(local_row_ids, self.weight)

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """Represent this uneven EP row shard with its exact global logical shape."""
        del metadata
        prepend_axis_num = len(sharded_offsets)
        global_shape = [1] * prepend_axis_num + [self.global_num_embeddings, self.embedding_dim]
        global_offset = [0] * prepend_axis_num + [self.row_start, 0]
        for axis, rank_offset, axis_fragmentation in sharded_offsets:
            global_shape[axis] = axis_fragmentation
            global_offset[axis] = rank_offset

        replica_id = (0, get_pg_rank(self.tp_group), get_pg_rank(self.expt_dp_group))
        key = f"{prefix}weight"
        if self.fp8_storage:
            logical_shape = (self.local_num_embeddings, self.embedding_dim)
            physical_shape = tuple(self.weight.shape)

            @torch.no_grad()
            def build(key, data, replica_id, flattened_range):
                if flattened_range is not None:
                    raise ValueError('Engram MXFP8 checkpoints require whole row-shard ownership')
                if is_mxfp8tensor(data):
                    data = dequantize_fp8_tensor(data)
                return [
                    ShardedTensor(
                        key=key,
                        data=data[: logical_shape[0]],
                        dtype=data.dtype,
                        local_shape=logical_shape,
                        global_shape=tuple(global_shape),
                        global_offset=tuple(global_offset),
                        axis_fragmentations=None,
                        replica_id=replica_id,
                        prepend_axis_num=prepend_axis_num,
                    )
                ]

            def merge(tensors):
                data = tensors[0]
                padded = data.new_zeros(physical_shape)
                padded[: logical_shape[0]].copy_(data)
                return padded

            return {key: ShardedTensorFactory(key, self.weight, build, merge, replica_id)}
        return {
            key: ShardedTensor(
                key=key,
                data=self.weight,
                dtype=self.weight.dtype,
                local_shape=tuple(self.weight.shape),
                global_shape=tuple(global_shape),
                global_offset=tuple(global_offset),
                axis_fragmentations=None,
                replica_id=replica_id,
                prepend_axis_num=prepend_axis_num,
            )
        }


class EPShardedMultiTableEmbedding(MegatronModule):
    """Batch variable-size requests for multiple independently EP-sharded tables.

    With ``communication_backend="static"`` (exactly one table) lookups use
    ``StaticEngramLookup``: exchange sizes follow from the table layout and the token count,
    so lookups can be captured in CUDA graphs. ``column_ranges`` gives each hash column's
    ``(offset, size)`` bucket range; without them every owner receives every request.
    """

    def __init__(
        self,
        config,
        table_sizes: tuple[int, ...],
        embedding_dim: int,
        init_method: Callable[[Tensor], None],
        ep_group=None,
        tp_group=None,
        expt_dp_group=None,
        fp8_storage: bool = False,
        communication_backend: str = "nccl",
        hybridep_chunk_size: int = 4096,
        column_ranges: Optional[Sequence[tuple[int, int]]] = None,
    ) -> None:
        super().__init__(config=config)
        self.table_sizes = tuple(table_sizes)
        if communication_backend == "static" and len(self.table_sizes) != 1:
            raise ValueError(
                "Engram communication_backend='static' supports exactly one table per module"
            )
        self.embedding_dim = embedding_dim
        self.ep_group = ep_group
        self.ep_size = get_pg_size(ep_group)
        self.communication = _EngramAllToAll(
            ep_group,
            communication_backend,
            hybridep_chunk_size,
            max_row_bytes=embedding_dim * config.params_dtype.itemsize,
        )
        self.tables = nn.ModuleList(
            [
                EPShardedEmbeddingTable(
                    config=config,
                    global_num_embeddings=table_size,
                    embedding_dim=embedding_dim,
                    init_method=init_method,
                    ep_group=ep_group,
                    tp_group=tp_group,
                    expt_dp_group=expt_dp_group,
                    fp8_storage=fp8_storage,
                )
                for table_size in self.table_sizes
            ]
        )

        # Per-table balanced-partition constants let forward resolve the owning EP rank of any
        # global row in closed form, without materializing per-request [N, ep_size] boundaries.
        device = self.tables[0].weight.device
        bases_and_remainders = [divmod(table_size, self.ep_size) for table_size in self.table_sizes]
        self._table_bases_and_remainders = tuple(bases_and_remainders)
        self.register_buffer(
            "table_row_base",
            torch.tensor(
                [base for base, _ in bases_and_remainders], dtype=torch.int64, device=device
            ),
            persistent=False,
        )
        self.register_buffer(
            "table_row_remainder",
            torch.tensor(
                [remainder for _, remainder in bases_and_remainders],
                dtype=torch.int64,
                device=device,
            ),
            persistent=False,
        )
        self.column_ranges = None
        self.static_layout = None
        self.set_column_ranges(column_ranges)

    def set_column_ranges(self, column_ranges: Optional[Sequence[tuple[int, int]]]) -> None:
        """Declare the ``(offset, size)`` bucket range of each hash column of the single table.

        Every request of column ``c`` must then address ``[offset_c, offset_c + size_c)``; the
        static backend checks this on the device. The ranges and the static layout are plain
        attributes and a non-persistent buffer, never part of the state dict.
        """
        if column_ranges is not None:
            if len(self.tables) != 1:
                raise ValueError("Engram column ranges describe the columns of a single table")
            column_ranges = tuple((int(offset), int(size)) for offset, size in column_ranges)
            rows = self.table_sizes[0]
            if any(
                size <= 0 or offset < 0 or offset + size > rows for offset, size in column_ranges
            ):
                raise ValueError(f"Engram column ranges must be non-empty and inside {rows} rows")
        self.column_ranges = column_ranges
        if self.communication.backend != "static":
            return
        table = self.tables[0]
        rows = table.global_num_embeddings
        self.static_layout = StaticLookupLayout(
            rows,
            [get_contiguous_row_range(rows, rank, self.ep_size) for rank in range(self.ep_size)],
            table.ep_rank,
            column_ranges,
        )
        self.register_buffer(
            "static_lookup_metadata",
            self.static_layout.metadata().to(table.weight.device),
            persistent=False,
        )

    def _static_lookup(self, hash_ids, output_width, needs_wgrad=False):
        weight = self.tables[0].weight
        if output_width is None and self.tables[0].fp8_storage:
            raise RuntimeError('Use lookup_quantized for primary MXFP8 Engram tables')
        # The owner gather reads table storage directly, without the table's forward hooks.
        ensure_params_ready((weight,))
        grad_enabled = torch.is_grad_enabled()
        return StaticEngramLookup.apply(
            self,
            hash_ids,
            output_width,
            grad_enabled and needs_wgrad,
            grad_enabled and weight.requires_grad,
            weight,
        )

    def prepare_symmetric_lookup(
        self,
        hash_ids,
        *,
        workspace_bytes,
        output_width=None,
        needs_wgrad=True,
        backward_rounds=1,
        owner_workspace=None,
    ):
        """Prepare one fixed-shape, synchronous lookup for CUDA graph capture.

        Call after table storage and DDP's ``main_grad`` have been materialized,
        then warm up both forward and backward before capture. The returned
        callable binds ``hash_ids``: change its contents in place between replays.
        Only valid unique rows are transmitted, despite fixed buffer capacities.

        One plan supports one outstanding forward/backward. Retain it and its
        module until its graphs are destroyed; serialize all plans sharing a
        transport. Parameter values may change in place, but input, parameter
        storage and main_grad must not be rebound while a graph can replay.
        Warmup/capture accumulate real gradients; the caller must restore them.

        ``backward_rounds`` bounds owner receive gradients using complete-row
        partitions, preserving FP32 reduction order. All shards use the same
        number of rounds; a single shard uses a local copy. ``owner_workspace``
        may reuse another plan's byte arena when large enough. Serialize every
        fetch/delivery using it, including across streams and graphs. Per-slot
        rows, order, payload and requester gradients have independent storage.
        Do not resize/rebind arena storage while any prepared plan can use it.

        This single-table interface does not attach to EngramRuntime or enable
        full-iteration capture. ``buffer_bytes`` counts the shared arena once
        within a plan, excluding captured operator scratch/model activations;
        deduplicate shared arenas when totaling multiple plans. It does not
        apply the eager runtime's budget. Fixed runtime scheduling is separate.
        """
        if type(backward_rounds) is not int or backward_rounds <= 0:
            raise ValueError('Engram backward_rounds must be a positive integer')
        if not hash_ids.is_cuda:
            raise ValueError('Engram prepared lookup requires CUDA hash IDs')
        return _PreparedSymmetricEngramLookup(
            self,
            hash_ids,
            workspace_bytes,
            output_width,
            needs_wgrad,
            backward_rounds,
            owner_workspace,
        )

    @property
    def local_parameter_count(self) -> int:
        """Local sparse parameter count."""
        return sum(table.local_num_embeddings * self.embedding_dim for table in self.tables)

    @property
    def global_parameter_count(self) -> int:
        """Global logical sparse parameter count."""
        return sum(self.table_sizes) * self.embedding_dim

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """Preserve each table's irregular EP row metadata through the ModuleList container."""
        sharded_state_dict = {}
        for table_id, table in enumerate(self.tables):
            sharded_state_dict.update(
                table.sharded_state_dict(
                    prefix=f"{prefix}tables.{table_id}.",
                    sharded_offsets=sharded_offsets,
                    metadata=metadata,
                )
            )
        return sharded_state_dict

    def _lookup_received_requests(self, requests: Tensor, table_counts: list[int]) -> Tensor:
        """Look up owner-local rows, grouping the received requests by table.

        ``table_counts`` comes from the request-count exchange, so no extra host
        synchronization is needed on the owner-side critical path.
        """
        order = torch.argsort(requests[:, 0], stable=True)
        sorted_rows = requests[:, 1].index_select(0, order)
        values = []
        start = 0
        for table, count in zip(self.tables, table_counts):
            values.append(table(sorted_rows.narrow(0, start, count)))
            start += count
        output = self.tables[0].weight.new_empty((requests.shape[0], self.embedding_dim))
        output.index_copy_(0, order, torch.cat(values))
        return output

    def forward(self, hash_ids: Tensor) -> Tensor:
        """Route global table rows to owners and restore token/head ordering.

        Args:
            hash_ids: Per-table row IDs with shape ``[..., num_tables]``.

        Returns:
            Retrieved embeddings with shape ``[..., num_tables, embedding_dim]``.
        """
        if hash_ids.shape[-1] != len(self.tables):
            raise ValueError(
                f"Expected {len(self.tables)} Engram hash heads, got {hash_ids.shape[-1]}."
            )
        if self.communication.backend == "static":
            return self._static_lookup(hash_ids, None)
        original_shape = hash_ids.shape

        if self.ep_size == 1:
            # Per-table layout is statically known: no routing, sorting, or host sync needed.
            values = [
                table(hash_ids[..., table_id].reshape(-1).to(torch.int64))
                for table_id, table in enumerate(self.tables)
            ]
            return torch.stack(values, dim=-2).view(*original_shape, self.embedding_dim)

        received_requests, owner_order, send_splits, recv_splits, table_counts, plans = (
            self._route_requests(hash_ids)
        )
        message = "engram.lookup.local-embedding"
        nvtx_range_push(message)
        try:
            owner_embeddings = self._lookup_received_requests(received_requests, table_counts)
        finally:
            nvtx_range_pop(message)
        sorted_embeddings = _DifferentiableEngramAllToAll.apply(
            self.communication, owner_embeddings, send_splits, recv_splits, plans
        )
        output = torch.empty_like(sorted_embeddings)
        output.index_copy_(0, owner_order, sorted_embeddings)
        return output.view(*original_shape, self.embedding_dim)

    def lookup_quantized(self, hash_ids, output_width, *, needs_wgrad=True):
        """Return a token-padded MXFP8 matrix with adjacent hash heads concatenated.

        The caller trims the Linear output to ``hash_ids.numel() * embedding_dim /
        output_width`` tokens. Byte payloads and scales share one EP exchange; their
        autograd boundary returns BF16/FP32 gradients to the original table parameters.
        """
        if output_width <= 0 or output_width % self.embedding_dim:
            raise ValueError('output_width must be a positive multiple of embedding_dim')
        if hash_ids.numel() * self.embedding_dim % output_width:
            raise ValueError('Quantized Engram lookup must contain complete output rows')
        if self.communication.backend == "static":
            return self._static_lookup(hash_ids, output_width, needs_wgrad)
        weights = tuple(table.weight for table in self.tables)
        # This path reads raw FP8 storage without calling the tables' forward hooks.
        ensure_params_ready(weights)
        return _MXFP8EngramLookup.apply(
            self, hash_ids, output_width, torch.is_grad_enabled() and needs_wgrad, *weights
        )

    def _route_requests(self, hash_ids):
        """Share the same exact row ownership and request order between BF16 and FP8."""
        if hash_ids.shape[-1] != len(self.tables):
            raise ValueError(f'Expected {len(self.tables)} Engram hash heads')
        original_shape = hash_ids.shape
        rows = hash_ids.reshape(-1).to(torch.int64)
        table_ids = (
            torch.arange(len(self.tables), device=hash_ids.device, dtype=torch.int64)
            .view(*([1] * (hash_ids.ndim - 1)), -1)
            .expand(original_shape)
            .reshape(-1)
        )
        return self._route_rows(rows, table_ids)

    def _unique_requests(self, hash_ids, *, use_fused=True, fixed_capacity=False):
        """Deduplicate requests; fixed capacities defer CUDA lengths to batched counts.

        With ``fixed_capacity``, only the first ``counts.sum()`` request/order rows
        are valid; the remaining capacity is unspecified and must not be routed.
        """
        stride, tables = max(self.table_sizes), len(self.tables)
        if fixed_capacity and use_fused and HAVE_TRITON and hash_ids.is_cuda:
            return _engram_fixed_unique_requests(
                hash_ids,
                self.table_row_base,
                self.table_row_remainder,
                self.ep_size,
                tables,
                stride,
                single_table_partition=(
                    self._table_bases_and_remainders[0] if tables == 1 else None
                ),
            )
        # Keep scalar/key arithmetic signed int64; unusually large tables retain
        # the existing table-major unique followed by stable owner permutation.
        if (
            use_fused
            and HAVE_TRITON
            and hash_ids.is_cuda
            and self.ep_size > 1
            and self.ep_size * tables * stride - 1 <= torch.iinfo(torch.int64).max
        ):
            rows = hash_ids.reshape(-1).long()
            keys = rows.new_empty(rows.numel())
            if rows.numel():
                _engram_owner_key_kernel[(triton.cdiv(rows.numel(), 256),)](
                    rows,
                    self.table_row_base,
                    self.table_row_remainder,
                    keys,
                    rows.numel(),
                    rows.stride(0),
                    tables,
                    stride,
                    256,
                )
            unique, inverse = torch.unique(keys, sorted=True, return_inverse=True)
            requests = unique.new_empty((unique.numel(), 2))
            order, groups = torch.empty_like(unique), torch.empty_like(unique)
            if unique.numel():
                _engram_decode_owner_key_kernel[(triton.cdiv(unique.numel(), 256),)](
                    unique,
                    self.table_row_base,
                    self.table_row_remainder,
                    requests,
                    order,
                    groups,
                    unique.numel(),
                    tables,
                    stride,
                    256,
                )
            counts = _engram_fixed_bincount(groups, self.ep_size * tables)
            return inverse, requests, order, counts

        table_ids = torch.arange(tables, device=hash_ids.device).expand(hash_ids.shape).reshape(-1)
        rows = hash_ids.reshape(-1).long()
        if tables * stride - 1 <= torch.iinfo(torch.int64).max:
            unique, inverse = torch.unique(
                rows + table_ids * stride, sorted=True, return_inverse=True
            )
            requests, order, counts = self._local_requests(unique % stride, unique // stride)
        else:
            unique, inverse = torch.unique(
                torch.stack((table_ids, rows), dim=-1), dim=0, sorted=True, return_inverse=True
            )
            requests, order, counts = self._local_requests(unique[:, 1], unique[:, 0])
        if fixed_capacity:
            request_capacity = requests.new_empty((rows.numel(), 2))
            order_capacity = order.new_empty(rows.numel())
            request_capacity[: requests.shape[0]].copy_(requests)
            order_capacity[: order.numel()].copy_(order)
            requests, order = request_capacity, order_capacity
        return inverse, requests, order, counts

    def _local_requests(self, rows, table_ids):
        """Map/sort owner-local requests without communication or host count transfer."""
        if self.ep_size == 1:
            return (
                torch.stack((table_ids, rows), dim=-1),
                torch.arange(rows.numel(), device=rows.device),
                (
                    rows.new_full((1,), rows.numel())
                    if len(self.tables) == 1
                    else _engram_fixed_bincount(table_ids, len(self.tables))
                ),
            )

        message = "engram.lookup.owner-map"
        nvtx_range_push(message)
        try:
            # Balanced contiguous partition: ranks below `remainder` own `base + 1` rows and the
            # rest own `base`, so the owner of a global row follows in O(1) per request.
            base = self.table_row_base.index_select(0, table_ids)
            remainder = self.table_row_remainder.index_select(0, table_ids)
            large_region_end = (base + 1) * remainder
            owners = torch.where(
                rows < large_region_end,
                rows // (base + 1),
                remainder + (rows - large_region_end) // base.clamp_min(1),
            )
            owner_starts = owners * base + torch.minimum(owners, remainder)
            local_rows = rows - owner_starts

            owner_order = torch.argsort(owners, stable=True)
            sorted_owners = owners.index_select(0, owner_order)
            requests = torch.stack(
                (table_ids.index_select(0, owner_order), local_rows.index_select(0, owner_order)),
                dim=-1,
            )
            # Count per (peer, table) rather than per peer: the same exchange then yields the
            # all-to-all splits and the owner-side per-table counts from one host transfer.
            num_tables = len(self.tables)
            send_counts = _engram_fixed_bincount(
                sorted_owners * num_tables + requests[:, 0], self.ep_size * num_tables
            )
        finally:
            nvtx_range_pop(message)

        return requests, owner_order, send_counts

    def _route_rows(self, rows, table_ids, *, global_counts=False, exchange_requests=True):
        """Route arbitrary (table,row) requests, including deduplicated requests."""
        if self.ep_size == 1:
            return (
                torch.stack((table_ids, rows), dim=-1),
                torch.arange(rows.numel(), device=rows.device),
                [rows.numel()],
                [rows.numel()],
                (
                    [rows.numel()]
                    if len(self.tables) == 1
                    else _engram_fixed_bincount(table_ids, len(self.tables)).cpu().tolist()
                ),
                (None, None),
            )

        requests, owner_order, send_counts = self._local_requests(rows, table_ids)

        message = "engram.lookup.count-a2a"
        nvtx_range_push(message)
        try:
            send_splits, recv_splits, table_counts, plans = self.communication.exchange_counts(
                send_counts, global_counts=global_counts
            )
        finally:
            nvtx_range_pop(message)

        message = "engram.lookup.request-a2a"
        nvtx_range_push(message)
        try:
            received_requests = (
                self.communication.exchange(requests, recv_splits, send_splits, plans[0])
                if exchange_requests
                else requests
            )
        finally:
            nvtx_range_pop(message)

        return received_requests, owner_order, send_splits, recv_splits, table_counts, plans


def _symmetric_lookup_capacity(module, hash_ids, backward_rounds):
    """Exact shape bounds shared by standalone plans and the fixed runtime pool."""
    table = module.tables[0]
    if module.column_ranges is not None and not module.column_ranges:
        raise ValueError('Prepared Engram column ranges must not be empty')
    ranges = [
        get_contiguous_row_range(table.global_num_embeddings, rank, module.ep_size)
        for rank in range(module.ep_size)
    ]
    layout = StaticLookupLayout(
        table.global_num_embeddings, ranges, table.ep_rank, module.column_ranges
    )
    tokens, _ = static_requests(hash_ids, layout)
    start, end = ranges[table.ep_rank]
    per_source = min(
        hash_ids.numel(),
        end - start,
        sum(
            min(tokens, max(0, min(end, offset + size) - max(start, offset)))
            for offset, size in layout.column_ranges
        ),
    )
    owner = per_source * module.ep_size if module.ep_size > 1 else hash_ids.numel()
    rounds = backward_rounds if module.ep_size > 1 else 1
    round_capacity = max(1, min(owner, (owner + rounds - 1) // rounds + module.ep_size - 1))
    width = module.embedding_dim
    payload_bytes = (
        width + width // 32 if table.fp8_storage else width * table.weight.element_size()
    )
    max_local_rows = max((hi - lo for lo, hi in ranges), default=0)
    row_bytes = 4 if max_local_rows < torch.iinfo(torch.int32).max else 8
    physical_owner = max(1, owner)
    grad_offset = (round_capacity * width * 4 + 7) // 8 * 8
    round_order_offset = grad_offset + (round_capacity * row_bytes + 7) // 8 * 8
    sort_second_offset = (physical_owner * row_bytes + 7) // 8 * 8
    # owner_rows receives request IDs directly in private per-slot storage, so
    # the shared arena holds only payload, sort keys, or round gradients at once.
    arena = max(
        physical_owner * payload_bytes,
        round_order_offset + round_capacity * 8,
        sort_second_offset + physical_owner * row_bytes,
    )
    return layout, tokens, owner, round_capacity, (arena + 7) // 8 * 8


class _PreparedSymmetricEngramLookup:
    """Fixed buffers for one single-table forward/backward graph slot.

    Preparation is collective, outside capture. Capacities follow the declared
    hash-column ranges, not observed sample counts. Short-lived owner payload,
    sorting and round-gradient storage shares one arena. Rows/order and other
    state needed from fetch to delivery remain private to each slot.
    """

    def __init__(
        self,
        module,
        hash_ids,
        workspace_bytes,
        output_width,
        needs_wgrad,
        backward_rounds,
        owner_workspace,
        gradient_workspace=None,
    ):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Prepare Engram lookups outside CUDA Graph capture')
        if module.communication.backend != 'symmetric' or len(module.tables) != 1:
            raise ValueError('Prepared Engram lookup requires symmetric and exactly one table')
        if not HAVE_TRITON:
            raise RuntimeError('Prepared Engram lookup requires Triton')
        if hash_ids.dtype != torch.int64 or not hash_ids.is_contiguous():
            raise ValueError('Prepared Engram hash IDs must be contiguous int64')
        if type(workspace_bytes) is not int or workspace_bytes <= 0:
            raise ValueError('Engram workspace_bytes must be a positive integer')
        self.module, self.hash_ids = module, hash_ids
        self.shape, self.width = tuple(hash_ids.shape), module.embedding_dim
        self.group, self.shards = module.ep_group, module.ep_size
        self.backward_rounds = backward_rounds if self.shards > 1 else 1
        self.weight = module.tables[0].weight
        ensure_params_ready((self.weight,))
        if self.weight.device != hash_ids.device:
            raise ValueError('Prepared Engram input and table must share a CUDA device')
        if not accumulates_into_main_grad(self.weight, module.config):
            raise ValueError('Prepare Engram after binding fused main_grad accumulation')
        self.target = self.weight.main_grad
        if (
            self.target.shape != self.weight.shape
            or self.target.dtype != torch.float32
            or self.target.device != hash_ids.device
            or not self.target.is_contiguous()
        ):
            raise ValueError(
                'Prepared Engram requires a contiguous FP32 main_grad on the table device'
            )
        self.output_width, self.needs_wgrad = output_width, needs_wgrad
        if output_width is not None and (
            output_width <= 0
            or output_width % self.width
            or hash_ids.numel() * self.width % output_width
        ):
            raise ValueError('output_width must contain complete Engram rows')
        if (output_width is not None) != bool(module.tables[0].fp8_storage):
            raise ValueError('Prepared MXFP8 tables require output_width; BF16 tables return rows')
        self.data, self.scales = self._table_storage()
        if self.scales is not None and self.weight.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError('Prepared MXFP8 activations require BF16 or FP16 logical dtype')
        if self.data.stride(1) != 1 or (self.scales is not None and self.scales.stride(1) != 1):
            raise ValueError('Prepared Engram table data and scales must be row-major')
        if output_width is None and self.data.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError('Prepared Engram tables must have a supported floating point dtype')
        self.payload_width = self.width + (self.width // 32 if self.scales is not None else 0)
        table = module.tables[0]
        (
            layout,
            self.tokens,
            self.owner_capacity,
            self.round_capacity,
            self.owner_workspace_bytes,
        ) = _symmetric_lookup_capacity(module, hash_ids, backward_rounds)
        self.columns = layout.columns
        self.requests_count = hash_ids.numel()
        self.partition_base, self.partition_remainder = divmod(
            table.global_num_embeddings, self.shards
        )
        max_local_rows = self.partition_base + int(self.partition_remainder > 0)
        self.row_dtype = (
            torch.int32 if max_local_rows < torch.iinfo(torch.int32).max else torch.int64
        )
        self.row_sentinel = torch.iinfo(self.row_dtype).max
        self.key_dtype = (
            torch.int32
            if table.global_num_embeddings <= torch.iinfo(torch.int32).max
            else torch.int64
        )
        max_arena_bytes = self.owner_workspace_bytes
        if self.shards > 1:
            metadata = (
                self.shape,
                table.global_num_embeddings,
                self.width,
                layout.column_ranges,
                self.data.dtype,
                self.weight.dtype,
                output_width,
                needs_wgrad,
                workspace_bytes,
                backward_rounds,
            )
            peers = [None] * self.shards
            torch.distributed.all_gather_object(
                peers, (metadata, self.owner_workspace_bytes), group=self.group
            )
            if any(peer_meta != metadata for peer_meta, _ in peers):
                raise ValueError(
                    'Prepare Engram with identical lookup shapes/layouts on all shards'
                )
            max_arena_bytes = max(peer_arena for _, peer_arena in peers)
        # Even an empty logical route owns a nonempty physical DLPack allocation.
        local_capacity, owner_capacity = max(1, self.requests_count), max(1, self.owner_capacity)
        device = hash_ids.device
        self.transport = module.communication.device_transport
        if self.shards > 1:
            self.transport._initialize(device, workspace_bytes)
        self.low = torch.tensor([o for o, _ in layout.column_ranges], device=device)
        self.high = torch.tensor([o + n - 1 for o, n in layout.column_ranges], device=device)
        self.violations = torch.zeros(1, dtype=torch.int32, device=device)
        self.local_ranges = torch.zeros(4, dtype=torch.int64, device=device)
        self.mapping = torch.empty(self.requests_count, dtype=torch.int64, device=device)
        # Private to this slot: another slot's prefetch must not overwrite the
        # forward permutation before this lookup's backward consumes it.
        self.requester_order = torch.empty_like(self.mapping)
        self.requests = torch.empty((local_capacity, 1), dtype=self.row_dtype, device=device)
        self.owner_rows = torch.empty(owner_capacity, dtype=self.row_dtype, device=device)
        self.owner_requests = self.owner_rows.view(owner_capacity, 1)
        self.owner_order = torch.empty(owner_capacity, dtype=torch.int64, device=device)
        self.send_counts = torch.zeros((self.shards, 1), dtype=torch.int64, device=device)
        self.recv_counts = torch.zeros_like(self.send_counts)
        self.send_ends, self.recv_ends = torch.empty_like(self.send_counts), torch.empty_like(
            self.recv_counts
        )
        self.recv_count = self.recv_ends[-1]
        self.splits = torch.empty((2, self.shards, 4), dtype=torch.int64, device=device)
        self.payload = torch.empty(
            (local_capacity, self.payload_width), dtype=self.data.dtype, device=device
        )
        if gradient_workspace is None:
            grad_bytes = local_capacity * self.width * 4
            if self.shards > 1 and self.transport.has_gin:
                gradient_workspace = (
                    self.transport.allocate_registered_buffer(grad_bytes, device, workspace_bytes)
                    .view(torch.float32)
                    .view(local_capacity, self.width)
                )
            else:
                gradient_workspace = torch.empty(
                    (local_capacity, self.width), dtype=torch.float32, device=device
                )
        if (
            gradient_workspace.device != device
            or gradient_workspace.dtype != torch.float32
            or gradient_workspace.shape != (local_capacity, self.width)
            or not gradient_workspace.is_contiguous()
        ):
            raise ValueError(
                'Prepared Engram gradient workspace has an incompatible shape or dtype'
            )
        self.unique_grad = gradient_workspace
        row_itemsize = 4 if self.row_dtype == torch.int32 else 8
        gradient_bytes = self.round_capacity * self.width * 4
        round_rows_offset = (gradient_bytes + 7) // 8 * 8
        round_order_offset = round_rows_offset + (self.round_capacity * row_itemsize + 7) // 8 * 8
        sorted_keys_offset = (owner_capacity * row_itemsize + 7) // 8 * 8
        if owner_workspace is None:
            if self.shards > 1 and self.transport.has_gin:
                owner_workspace = self.transport.allocate_registered_buffer(
                    max_arena_bytes, device, workspace_bytes
                )
            else:
                owner_workspace = torch.empty(
                    self.owner_workspace_bytes, dtype=torch.uint8, device=device
                )
        if (
            not isinstance(owner_workspace, Tensor)
            or owner_workspace.dtype != torch.uint8
            or owner_workspace.device != device
            or owner_workspace.ndim != 1
            or not owner_workspace.is_contiguous()
            or owner_workspace.data_ptr() % 8
            or owner_workspace.storage_offset() % 8
            or owner_workspace.numel() < self.owner_workspace_bytes
        ):
            raise ValueError(
                'Engram owner_workspace must be a contiguous, aligned CUDA byte arena '
                f'on the table device with at least {self.owner_workspace_bytes} bytes'
            )
        for live in (hash_ids, self.data, self.scales, self.target, self.unique_grad):
            if (
                live is not None
                and owner_workspace.untyped_storage().data_ptr()
                == live.untyped_storage().data_ptr()
            ):
                raise ValueError('Engram owner_workspace must not alias input, table or main_grad')
        self.owner_workspace = owner_workspace

        def arena_view(offset, shape, dtype):
            count = 1
            for dim in shape:
                count *= dim
            size = torch.empty((), dtype=dtype).element_size()
            return owner_workspace.narrow(0, offset, count * size).view(dtype).view(shape)

        self.owner_payload = arena_view(0, (owner_capacity, self.payload_width), self.data.dtype)
        self.owner_grad = arena_view(0, (self.round_capacity, self.width), torch.float32)
        self.round_rows = arena_view(round_rows_offset, (self.round_capacity,), self.row_dtype)
        self.round_order = arena_view(round_order_offset, (self.round_capacity,), torch.int64)
        self.owner_keys = arena_view(0, (owner_capacity,), self.row_dtype)
        self.sorted_keys = arena_view(sorted_keys_offset, (owner_capacity,), self.row_dtype)
        if self.backward_rounds > 1:
            rounds = self.backward_rounds
            self.cut_quantiles = torch.arange(1, rounds, device=device, dtype=torch.int64)
            self.cuts = torch.empty(rounds - 1, device=device, dtype=self.row_dtype)
            self.all_cuts = torch.empty(
                (self.shards, rounds - 1), device=device, dtype=self.row_dtype
            )
            self.round_offsets = torch.empty(rounds + 1, device=device, dtype=torch.int64)
            self.round_ranges = torch.empty(
                (rounds, self.shards, 4), device=device, dtype=torch.int64
            )
            self.round_splits = torch.empty_like(self.round_ranges)
            self.round_ends = torch.empty((rounds, self.shards), device=device, dtype=torch.int64)
        self.lsa_lookup = None
        self.use_lsa_direct_lookup = False
        self.lsa_start = self.lsa_end = 0
        if self.shards > 1:
            try:
                lsa_lookup = self.transport.prepare_lookup(
                    module,
                    self.data,
                    self.scales,
                    self.requests,
                    self.splits[0],
                    self.payload,
                    self.local_ranges,
                    workspace_bytes,
                )
            except RuntimeError:
                lsa_lookup = None
            statuses = [None] * self.shards
            torch.distributed.all_gather_object(statuses, lsa_lookup is not None, group=self.group)
            if all(statuses):
                self.lsa_lookup = lsa_lookup
                self.use_lsa_direct_lookup = True
                self.lsa_start, self.lsa_end = self.transport.lsa_range()
            peers = torch.arange(self.shards, device=device)
            ones = torch.ones_like(peers)
            self.count_splits = torch.stack((peers, ones, peers, ones), dim=-1)
            self.exchange_counts = self.transport.prepare_exchange(
                self.send_counts, self.recv_counts, self.count_splits, workspace_bytes
            )
            self.exchange_requests = self.transport.prepare_exchange(
                self.requests, self.owner_requests, self.splits[0], workspace_bytes
            )
            self.exchange_payload = (
                self.transport.prepare_exchange(
                    self.owner_payload,
                    self.payload,
                    self.splits[1],
                    workspace_bytes,
                    remote_only=self.use_lsa_direct_lookup,
                )
                if (not self.use_lsa_direct_lookup or self.transport.has_gin)
                else None
            )
            self.exchange_gradients = tuple(
                self.transport.prepare_exchange(
                    self.unique_grad,
                    self.owner_grad,
                    self.round_splits[r] if self.backward_rounds > 1 else self.splits[0],
                    workspace_bytes,
                )
                for r in range(self.backward_rounds)
            )
        self.bindings = self._bindings()
        # Views are excluded to avoid double counting. Operator temporary buffers
        # (including sort and MXFP8 activation packing) are deliberately separate.
        self.buffer_bytes = {
            name: value.numel() * value.element_size()
            for name, value in vars(self).items()
            if isinstance(value, Tensor)
            and name
            not in (
                'weight',
                'target',
                'data',
                'scales',
                'hash_ids',
                'recv_count',
                'owner_requests',
                'owner_payload',
                'owner_grad',
                'owner_keys',
                'sorted_keys',
                'round_rows',
                'round_order',
            )
        }
        self.buffer_bytes['transport_workspace'] = (
            self.transport.buffer.numel() * self.transport.buffer.element_size()
            if self.shards > 1
            else 0
        )
        self.buffer_bytes['transport_sequence'] = (
            self.transport.sequence.numel() * self.transport.sequence.element_size()
            if self.shards > 1
            else 0
        )

    def _table_storage(self):
        if self.output_width is None:
            return self.weight, None
        if not is_mxfp8tensor(self.weight):
            raise ValueError('Prepare Engram after materializing MXFP8 parameter storage')
        storage = self.weight if hasattr(self.weight, '_rowwise_data') else self.weight.data
        if getattr(storage, '_with_gemm_swizzled_scales', False):
            raise ValueError('Engram FP8 lookup requires unswizzled rowwise scales')
        return storage._rowwise_data, storage._rowwise_scale_inv

    def _bindings(self):
        data, scales = self._table_storage()
        return tuple(
            (
                None
                if value is None
                else (value.data_ptr(), tuple(value.shape), value.stride(), value.dtype)
            )
            for value in (
                self.hash_ids,
                data,
                scales,
                self.weight.main_grad,
                self.owner_workspace,
                self.unique_grad,
            )
        )

    def _validate_bindings(self):
        # A direct graph.replay bypasses Python: storage lifetime is also an
        # explicit caller contract, not something this check can enforce then.
        if self.module.tables[0].weight is not self.weight or self._bindings() != self.bindings:
            raise RuntimeError(
                'Engram prepared lookup storage changed; destroy graphs and prepare again'
            )

    def __call__(self):
        self.fetch()
        return self.consume()

    @torch.no_grad()
    def _gather_owner_rows(self, output, *, skip_local):
        scale_width = self.width // 32 if self.scales is not None else 0
        block_rows = 16
        grid = min(max(1, triton.cdiv(output.shape[0], block_rows)), 2048)
        _engram_prepared_gather_kernel[(grid,)](
            self.owner_rows,
            self.recv_count,
            self.local_ranges,
            self.data,
            self.scales if self.scales is not None else self.data,
            output,
            self.width,
            scale_width,
            self.data.stride(0),
            self.scales.stride(0) if self.scales is not None else 0,
            output.stride(0),
            triton.next_power_of_2(self.width),
            triton.next_power_of_2(max(scale_width, 1)),
            block_rows,
            self.scales is not None,
            skip_local,
            num_warps=4,
        )

    @torch.no_grad()
    def fetch_payload(self, *, managed_table_reads=False, needs_backward=True):
        """Prepare routes and materialize payload on the caller's ordered stream."""
        self._validate_bindings()
        self.violations.zero_()
        self.send_counts.zero_()
        if self.requests_count:
            use_int32 = self.key_dtype == torch.int32
            keys = torch.empty(
                self.requests_count, dtype=self.key_dtype, device=self.hash_ids.device
            )
            _engram_validate_clamp_key_kernel[(triton.cdiv(self.requests_count, 256),)](
                self.hash_ids,
                self.low,
                self.high,
                keys,
                self.violations,
                self.requests_count,
                self.columns,
                use_int32,
                256,
            )
            torch._assert_async(
                self.violations[0] == 0, 'Engram hash ID lies outside its column range'
            )
            sorted_keys = torch.empty_like(keys)
            torch.sort(keys, stable=True, out=(sorted_keys, self.requester_order))
            boundaries = torch.empty(
                self.requests_count, dtype=torch.int32, device=self.hash_ids.device
            )
            _engram_mark_unique_kernel[(triton.cdiv(self.requests_count, 256),)](
                sorted_keys, sorted_keys, boundaries, self.requests_count, True, 256
            )
            segments = torch.cumsum(boundaries, dim=0, dtype=torch.int64)
            starts = torch.zeros(self.shards, dtype=torch.int64, device=self.hash_ids.device)
            _engram_compact_single_table_kernel[(triton.cdiv(self.requests_count, 256),)](
                sorted_keys,
                self.requester_order,
                segments,
                self.requests,
                self.mapping,
                self.mapping,
                starts,
                self.send_counts,
                self.requests_count,
                self.partition_base,
                self.partition_remainder,
                (self.partition_base + 1) * self.partition_remainder,
                max(self.partition_base, 1),
                False,
                False,
                256,
            )
            self.send_counts[:, 0].sub_(starts)
        if self.shards > 1:
            self.exchange_counts()
        else:
            self.recv_counts.copy_(self.send_counts)
        _engram_prepared_splits_kernel[(1,)](
            self.send_counts,
            self.recv_counts,
            self.send_ends,
            self.recv_ends,
            self.splits,
            self.local_ranges,
            self.lsa_start if self.use_lsa_direct_lookup else 0,
            self.lsa_end if self.use_lsa_direct_lookup else 0,
            self.shards,
            triton.next_power_of_2(self.shards),
        )
        if self.shards == 1:
            self.owner_rows[: self.requests_count].copy_(self.requests[: self.requests_count, 0])
            self._gather_owner_rows(self.payload, skip_local=False)
            return
        if self.use_lsa_direct_lookup:
            if needs_backward or self.transport.has_gin:
                self.exchange_requests()
            if not managed_table_reads:
                self.transport.barrier(local_only=True)
            self.lsa_lookup()
            if not managed_table_reads:
                self.transport.barrier(local_only=True)
            if self.transport.has_gin:
                self._gather_owner_rows(self.owner_payload, skip_local=True)
                self.exchange_payload()
            return
        self.exchange_requests()
        self._gather_owner_rows(self.owner_payload, skip_local=False)
        self.exchange_payload()

    @torch.no_grad()
    def prepare_backward(self):
        """Sort owner rows and compute backward round intervals after payload is ready."""
        capacity = self.owner_rows.numel()
        _engram_fill_owner_keys_kernel[(triton.cdiv(capacity, 256),)](
            self.owner_rows, self.recv_count, self.owner_keys, capacity, self.row_sentinel, 256
        )
        torch.sort(self.owner_keys, stable=True, out=(self.sorted_keys, self.owner_order))
        if self.backward_rounds > 1:
            positions = self.recv_count * self.cut_quantiles // self.backward_rounds
            # Empty routes read the first (sentinel) key; all physical buffers
            # have at least one row. No Python branch depends on GPU counts.
            torch.index_select(self.sorted_keys, 0, positions, out=self.cuts)
            torch.distributed.all_gather_into_tensor(
                self.all_cuts.view(-1), self.cuts, group=self.group
            )
            self.round_offsets[0].zero_()
            self.round_offsets[-1:].copy_(self.recv_count)
            torch.searchsorted(self.sorted_keys, self.cuts, out=self.round_offsets[1:-1])
            _engram_prepared_round_ranges_kernel[(self.backward_rounds,)](
                self.requests,
                self.owner_rows,
                self.splits[0],
                self.cuts,
                self.all_cuts,
                self.round_ranges,
                self.shards,
                self.backward_rounds,
                self.row_sentinel,
                triton.next_power_of_2(self.shards),
            )
            torch.cumsum(self.round_ranges[:, :, 3], dim=1, out=self.round_ends)
            self.round_splits[:, :, :2].copy_(self.round_ranges[:, :, :2])
            self.round_splits[:, :, 2].copy_(self.round_ends - self.round_ranges[:, :, 3])
            self.round_splits[:, :, 3].copy_(self.round_ranges[:, :, 3])

    @torch.no_grad()
    def fetch(self):
        """Prepare routes, payload, and backward plan on the caller's ordered stream."""
        self.fetch_payload(managed_table_reads=False, needs_backward=True)
        self.prepare_backward()

    def consume(self, runtime=None):
        """Attach the table autograd edge after the caller has waited for fetch."""
        self._validate_bindings()
        return _PreparedSymmetricEngramAutograd.apply(self, self.weight, runtime)

    @torch.no_grad()
    def forward(self):
        """Materialize the private fetched payload; no communication here."""
        if self.output_width is not None:
            return _mxfp8_lookup_activation(
                self.payload,
                self.width,
                self.output_width,
                self.weight.dtype,
                self.needs_wgrad,
                inverse=self.mapping,
            )
        return self.payload.index_select(0, self.mapping).view(*self.shape, self.width)

    @torch.no_grad()
    def produce_grad(self, grad_output):
        """Form a private FP32 source; delivery may follow on another ordered stream."""
        if not self.requests_count:
            return
        grad = grad_output.reshape(-1)[: self.requests_count * self.width].view(
            self.requests_count, self.width
        )
        if grad.stride(1) != 1:
            grad = grad.contiguous()
        _accumulate_embedding_rows(
            self.unique_grad, self.mapping, grad, order=self.requester_order, accumulate=False
        )

    @torch.no_grad()
    def deliver_grad(self):
        """Deliver fixed complete-row rounds, serializing use of the shared arena."""
        block_d = triton.next_power_of_2(self.width)
        num_warps = 1 if block_d <= 512 else 4
        for round_id in range(self.backward_rounds):
            if self.shards > 1:
                self.exchange_gradients[round_id]()
                source_grad = self.owner_grad
            else:
                source_grad = self.unique_grad
            if self.backward_rounds > 1:
                _engram_prepared_round_order_kernel[(triton.cdiv(self.round_capacity, 256),)](
                    self.owner_rows,
                    self.owner_order,
                    self.recv_ends,
                    self.round_ranges[round_id],
                    self.round_splits[round_id],
                    self.round_offsets,
                    self.round_rows,
                    self.round_order,
                    self.shards,
                    round_id,
                    self.round_capacity,
                    256,
                )
                rows, order = self.round_rows, self.round_order
                count = self.round_ends[round_id, -1:]
            else:
                rows, order, count = self.owner_rows, self.owner_order, self.recv_count
            _engram_accumulate_rows_kernel[(source_grad.shape[0],)](
                self.target,
                rows,
                order,
                source_grad,
                count,
                self.width,
                self.target.stride(0),
                source_grad.stride(0),
                rows.stride(0),
                block_d,
                16,
                True,
                True,
                num_warps=num_warps,
            )

    def backward(self, grad_output):
        self.produce_grad(grad_output)
        self.deliver_grad()


class _PreparedSymmetricEngramAutograd(torch.autograd.Function):
    """Attach the prepared table writes to Megatron's fused gradient hook contract."""

    @staticmethod
    def forward(ctx, prepared, weight, runtime):
        ctx.prepared, ctx.runtime = prepared, runtime
        return prepared.forward()

    @staticmethod
    def backward(ctx, grad_output):
        prepared = ctx.prepared
        if ctx.runtime is not None:
            ctx.runtime._graph_backward(prepared, grad_output)
            # DDP deliberately installs no ordinary hook for deferred tables.
            # The runtime's final fence publishes main_grad through its producer.
            return None, None, None
        prepared.backward(grad_output)
        prepared.weight.grad_added_to_main_grad = True
        # Match the existing static lookup's storage-free DDP hook edge. Runtime
        # graph scheduling must still handle when those hooks make a bucket ready.
        return (
            None,
            torch._efficientzerotensor(
                prepared.weight.shape, dtype=prepared.weight.dtype, device=prepared.weight.device
            ),
            None,
        )


@dataclass(eq=False)
class _EngramGraphLookupTicket:
    """One fixed schedule entry; two prepared slots per table are reused in order."""

    runtime: object
    prepared: object
    hash_ids: Tensor
    prefetched: bool = False
    consumed: bool = False

    @property
    def module(self):
        return self.prepared.module

    @property
    def shape(self):
        return tuple(self.hash_ids.shape)


@dataclass
class EngramLookupTicket:
    """One request route; payload ownership ends at lookup consumption.

    ``requests`` holds requester-local IDs for direct table reads with the
    symmetric backend, and owner-received IDs for the other transports.
    """

    module: object
    shape: tuple
    inverse: Tensor
    requests: Tensor
    order: Tensor
    send_splits: list
    recv_splits: list
    table_counts: list
    plans: tuple
    payload_capacity: int
    lookup_scratch: int
    gradient_capacity: int
    gradient_scratch: int
    merge_scratch: int
    generation: int
    table_registration: object = None
    table_read_token: object = None
    payload: Tensor | None = None
    ready: object = None
    gradient_ready: object = None
    consumed: bool = False
    owner_requests: Tensor | None = None
    gradient_order: Tensor | None = None
    route_capacity: int = 0
    metadata_capacity: int = 0
    order_is_identity: bool = False


class _EngramStreamEvent(NamedTuple):
    event: object
    stream: object
    sequence: int


class _EngramStreamDependencies:
    """Track immutable events already joined by each consumer stream.

    Stream objects and monotonically increasing sequence numbers outlive route
    resets: the gradient arena can retain completion fences from an older step.
    This tracks enqueued dependencies, never rank-local completion or polling.
    """

    def __init__(self):
        self.sequence = 0
        self.latest = {}
        self.joined = {}

    def record(self, stream):
        event = torch.cuda.Event()
        event.record(stream)
        self.sequence += 1
        self.latest[stream] = self.sequence
        return _EngramStreamEvent(event, stream, self.sequence)

    def wait(self, consumer, ready):
        if consumer == ready.stream:
            return
        key = (consumer, ready.stream)
        if self.joined.get(key, 0) < ready.sequence:
            consumer.wait_event(ready.event)
            self.joined[key] = ready.sequence

    def wait_stream(self, consumer, producer):
        if consumer == producer:
            return
        # A stream can contain untracked work, including main_grad zeroing.
        # Always establish this dependency; only subsequent event waits dedupe.
        consumer.wait_stream(producer)
        self.joined[consumer, producer] = self.latest.get(producer, 0)


class _EngramGradientStorage:
    """One resident allocation with deterministic, event-ordered range reuse."""

    def __init__(self, capacity, device, *, dependencies=None, buffer=None):
        self.buffer = (
            buffer
            if buffer is not None
            else torch.empty(capacity, dtype=torch.uint8, device=device)
        )
        self.producers = set()
        self.dependencies = (
            dependencies if dependencies is not None else _EngramStreamDependencies()
        )
        ready = ()
        if self.buffer.is_cuda:
            # A reused allocator block may still contain earlier runtime work.
            # Protect the first cross-stream writer just like subsequent reuse.
            ready = (self.dependencies.record(torch.cuda.current_stream(device)),)
        self.free = [(0, capacity, ready)]

    @staticmethod
    def aligned(size):
        return (size + 511) // 512 * 512

    def allocate(self, size):
        """Return a range and its previous-reader fences, without polling CUDA."""
        if not size:
            return 0, self.buffer[:0], ()
        first, begin, previous_end, events = 0, 0, None, {}
        for index, (start, end, ready) in enumerate(self.free):
            if start != previous_end:
                first, begin, events = index, start, {}
            for event in ready:
                if event.stream not in events or event.sequence > events[event.stream].sequence:
                    events[event.stream] = event
            previous_end = end
            if end - begin < size:
                continue
            stop = begin + size
            # Adjacent bytes with different readers are still one allocatable
            # span. Preserve the untouched tail's own dependency when splitting.
            self.free[first : index + 1] = [] if stop == end else [(stop, end, ready)]
            return begin, self.buffer[begin:stop], tuple(events.values())
        return None

    def largest_free_range(self):
        """Physical capacity, ignoring boundaries between reader dependencies."""
        largest, span, previous_end = 0, 0, None
        for start, end, _ in self.free:
            span = (span if start == previous_end else 0) + end - start
            largest = max(largest, span)
            previous_end = end
        return largest

    def release(self, start, size, ready):
        """Return logical capacity; the allocation remains resident and charged."""
        if not size:
            return
        # Keep each range's last reader. A later retirement must not force a
        # producer reusing unrelated bytes to wait for that newer batch too.
        events = () if ready is None else (ready,)
        self.free.append((start, start + size, events))
        self.free.sort(key=lambda region: region[0])
        merged = []
        for start, end, events in self.free:
            if merged and merged[-1][1] == start and merged[-1][2] == events:
                old_start, _, _ = merged.pop()
                merged.append((old_start, end, events))
            else:
                merged.append((start, end, events))
        self.free = merged


class _EngramGradientBatch(NamedTuple):
    """Submitted owner writes whose source ranges remain occupied until retirement."""

    entries: list
    ready: object
    scratch: int


class EngramRuntime:
    """Bounded stage-local row prefetch and gradient delivery.

    Parameters remain owned by the modules and DDP. This object owns only request
    routes, prefetched rows and deferred row gradients. Budget accounting uses
    group-wide upper bounds, so every shard makes the same eviction/flush choice.
    Model activations, DDP buffers and opaque backend workspaces are not charged
    to this budget. A single stream serializes reusable transport workspaces.
    """

    def __init__(
        self, buffer_budget_mb=1024, *, defer_grad_transfer=False, communication_workspace_mb=None
    ):
        if communication_workspace_mb is not None and (
            type(communication_workspace_mb) is not int or communication_workspace_mb <= 0
        ):
            raise ValueError('Engram communication_workspace_mb must be a positive integer or None')
        self.budget = buffer_budget_mb * 1024**2
        # Preserve direct callers with sub-MiB workspaces. Model providers pass
        # an explicit size so changing their runtime budget cannot resize transport.
        self.communication_workspace_bytes = (
            self.budget // 4
            if communication_workspace_mb is None
            else communication_workspace_mb * 1024**2
        )
        self.defer_grad_transfer = defer_grad_transfer
        self.stream = None
        self._stream_generation = 0
        self._stream_joins = {}
        self.cached = []
        self.routes = []
        self.pending = []
        self.inflight = []
        self.gradient_events = {}
        self.dependencies = _EngramStreamDependencies()
        self.gradient_targets = {}
        self.gradient_pool = None
        self.gradient_pool_transport = None
        self.gradient_allocations = {}
        self.gradient_max_capacity = 0
        self.gradient_headroom = 0
        self.used = 0
        self.resident = 0
        self.generation = 0
        self.peak = 0
        self.communications = {}
        self.plan_metadata = []
        self.metadata_resident = 0
        self.metadata_storages = set()
        self.table_read_transports = {}
        self.graph_tickets = None
        self.graph_schedule = None
        self.graph_schedules = {}
        self.graph_ticket_set = frozenset()
        self._graph_specifications = {}
        self._graph_backward_rounds = None
        self._graph_storage_bytes = {}
        self._graph_source_storage_bytes = {}
        self.graph_slots = {}
        self.graph_states = {}
        self.graph_events = {}
        self.graph_gradient_events = {}
        self.graph_source_bindings = ()
        self.graph_buffer_bytes = 0
        self.graph_input_bytes = 0
        self.graph_active = False
        self._graph_uses_lsa_lookup = False
        self._graph_transport = None

    def choose_graph_backward_rounds(self, lookups, *, max_rounds=4):
        """Select the smallest backward_rounds in [1, max_rounds] that fits self.budget."""
        if self._graph_backward_rounds is not None:
            return self._graph_backward_rounds
        lookups = tuple(lookups)
        if not lookups:
            return max_rounds
        first_module, first_ids, _, _ = lookups[0]
        shards = first_module.ep_size
        if shards <= 1:
            return 1
        modules, examples, formats = [], {}, {}
        for module, ids, width, needs_wgrad in lookups:
            if module not in examples:
                modules.append(module)
                examples[module] = ids
                formats[module] = (width, needs_wgrad)
        # Account for retained input storages once across views.
        source_storages = {}
        for _, ids, _, _ in lookups:
            storage = ids.untyped_storage()
            source_storages[storage._cdata] = storage.nbytes()
        fixed_bytes = sum(source_storages.values())
        fixed_bytes += self.communication_workspace_bytes
        # Conservative upper bound for transport sequence metadata (<= 32 stripes).
        fixed_bytes += shards * 32 * 6 * 8
        for module in modules:
            ids = examples[module]
            table = module.tables[0]
            local_cap = max(1, ids.numel())
            width = module.embedding_dim
            payload_bytes = (
                width + width // 32 if table.fp8_storage else width * table.weight.element_size()
            )
            _, _, owner_cap, _, _ = _symmetric_lookup_capacity(module, ids, 1)
            phys_owner = max(1, owner_cap)
            base, rem = divmod(table.global_num_embeddings, shards)
            max_local = base + int(rem > 0)
            row_bytes = 4 if max_local < torch.iinfo(torch.int32).max else 8
            # One shared FP32 gradient source per table.
            fixed_bytes += max(256, local_cap * width * 4)
            # Two persistent lookup slots per table.
            per_slot = (
                ids.numel() * 8  # hash_ids
                + ids.numel() * 8 * 2  # mapping + requester_order
                + local_cap * row_bytes  # requests
                + phys_owner * row_bytes  # owner_rows
                + phys_owner * 8  # owner_order
                + local_cap * payload_bytes  # payload
                + shards * 8 * 16  # counts, ends, splits, count_splits
                + 4096  # low, high, violations, local_ranges, rounding slack
            )
            fixed_bytes += 2 * per_slot
        candidates = tuple(range(1, max_rounds + 1))
        arenas = [
            max(_symmetric_lookup_capacity(m, examples[m], r)[-1] for m in modules)
            for r in candidates
        ]
        peers = [None] * shards
        torch.distributed.all_gather_object(
            peers, (fixed_bytes, arenas), group=first_module.ep_group
        )
        for idx, rounds in enumerate(candidates):
            max_arena = max(peer_arenas[idx] for _, peer_arenas in peers)
            round_meta = (
                len(modules)
                * 2
                * (rounds * shards * 4 * 2 * 8 + rounds * shards * 8 + shards * rounds * 8 + 1024)
                if rounds > 1
                else 0
            )
            peak_total = max(peer_fixed + max_arena + round_meta for peer_fixed, _ in peers)
            if peak_total <= self.budget:
                return rounds
        return max_rounds

    def prepare_graph(self, lookups, *, backward_rounds=4, schedule=None):
        """Prepare a fixed PP1-style lookahead schedule outside capture.

        Entries are ``(module, hash_ids, output_width, needs_wgrad)`` in forward
        order. Two slots per table permit one microbatch of lookahead; a slot's
        previous backward must be submitted before its next fetch. All tables
        must already be attached to this deferred runtime, before DDP is built.
        Shapes, order, source storage and parameter bindings stay fixed across
        warmup/capture/replay. Values may change in place.

        One owner arena is shared by every table; each table shares one FP32
        gradient source between its two slots. Fixed events order source reuse,
        payload consumption and final owner writes, without polling or dynamic
        queue/budget decisions. Preparation charges unique persistent storages,
        including retained hash inputs, but excludes captured operator scratch
        and model activations. Named schedules may have different lookup counts,
        but must use the same tables, per-table formats and backward rounds. They
        share slots/workspaces and retain separate fixed input tensors. Preparing
        a new key also selects it; the default unnamed schedule is unchanged.
        """
        try:
            hash(schedule)
        except TypeError as error:
            raise ValueError('Engram graph schedule keys must be hashable') from error
        if type(backward_rounds) is not int or backward_rounds <= 0:
            raise ValueError('Engram backward_rounds must be a positive integer')
        lookups = tuple(lookups)
        if not lookups:
            raise ValueError('Engram graph preparation requires at least one lookup')
        if any(not ids.is_cuda for _, ids, _, _ in lookups):
            raise ValueError('Engram graph preparation requires CUDA hash IDs')
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Prepare the Engram graph schedule outside capture')
        if not self.defer_grad_transfer:
            raise ValueError('Engram graph preparation requires a deferred gradient producer')
        if self.graph_active:
            raise RuntimeError('Finish the active Engram graph schedule before preparing another')
        if schedule in self.graph_schedules:
            raise RuntimeError(f'Engram graph schedule {schedule!r} is already prepared')
        if self.routes or self.cached or self.pending or self.inflight:
            raise RuntimeError('Prepare the fixed Engram schedule on an unused runtime')
        if self.gradient_pool is not None:
            raise RuntimeError('Cannot mix eager gradient storage with an Engram graph schedule')
        first_module, first_ids, _, _ = lookups[0]
        group, device = first_module.ep_group, first_ids.device
        modules, specifications, metadata = [], {}, []
        for module, ids, width, needs_wgrad in lookups:
            if (
                getattr(module, 'runtime', None) is not self
                or module.communication.backend != 'symmetric'
                or len(module.tables) != 1
                or module.ep_group is not group
                or ids.device != device
                or ids.dtype != torch.int64
                or getattr(module.tables[0].weight, 'deferred_grad_producer', None) is not self
            ):
                raise ValueError(
                    'Engram graph tables require the same attached symmetric group/device'
                )
            table = module.tables[0]
            signature = (
                tuple(ids.shape),
                width,
                needs_wgrad,
                table.global_num_embeddings,
                module.embedding_dim,
                module.column_ranges,
                table.fp8_storage,
                table.weight.dtype,
            )
            if module not in specifications:
                modules.append(module)
                specifications[module] = signature
            elif specifications[module] != signature:
                raise ValueError('Engram graph lookup shapes/formats must be fixed per table')
            module_order = list(self.graph_slots) if self.graph_slots else modules
            if module not in module_order:
                raise ValueError('Engram graph schedules must reuse the same tables and formats')
            metadata.append((module_order.index(module), signature))
        if first_module.ep_size > 1:
            description = (
                metadata,
                backward_rounds,
                self.communication_workspace_bytes,
                self.budget,
                len(self.graph_schedules),
            )
            peers = [None] * first_module.ep_size
            torch.distributed.all_gather_object(peers, description, group=group)
            if any(peer != description for peer in peers):
                raise ValueError('Engram graph schedules must match across all row shards')
        if self.graph_slots:
            if (
                specifications != self._graph_specifications
                or backward_rounds != self._graph_backward_rounds
            ):
                raise ValueError(
                    'Engram graph schedules must reuse the same tables, formats and backward rounds'
                )
            for tickets, bindings in self.graph_schedules.values():
                self._validate_graph_bindings(tickets, bindings)
        slots = self.graph_slots
        created_registered = []
        created_transport = None
        if not slots:
            slots = {}
            ensure_params_ready(table.weight for module in modules for table in module.tables)
            examples = {module: ids for module, ids, _, _ in lookups}
            arena_bytes = max(
                _symmetric_lookup_capacity(module, examples[module], backward_rounds)[-1]
                for module in modules
            )
            max_arena_bytes = arena_bytes
            if first_module.ep_size > 1:
                arena_peers = [None] * first_module.ep_size
                torch.distributed.all_gather_object(arena_peers, arena_bytes, group=group)
                max_arena_bytes = max(arena_peers)
                created_transport = first_module.communication.device_transport
                created_transport._initialize(device, self.communication_workspace_bytes)
                if created_transport.has_gin:
                    arena = created_transport.allocate_registered_buffer(
                        max_arena_bytes, device, self.communication_workspace_bytes
                    )
                    created_registered.append(arena)
                else:
                    arena = torch.empty(arena_bytes, dtype=torch.uint8, device=device)
            else:
                arena = torch.empty(arena_bytes, dtype=torch.uint8, device=device)
            for module in modules:
                ids = examples[module]
                _, width, needs_wgrad = specifications[module][:3]
                local_cap = max(1, ids.numel())
                if created_transport is not None and created_transport.has_gin:
                    grad_buf = created_transport.allocate_registered_buffer(
                        local_cap * module.embedding_dim * 4,
                        device,
                        self.communication_workspace_bytes,
                    )
                    created_registered.append(grad_buf)
                    gradient = grad_buf.view(torch.float32).view(local_cap, module.embedding_dim)
                else:
                    gradient = torch.empty(
                        (local_cap, module.embedding_dim), device=device, dtype=torch.float32
                    )
                slots[module] = tuple(
                    _PreparedSymmetricEngramLookup(
                        module,
                        torch.empty(ids.shape, dtype=ids.dtype, device=device),
                        self.communication_workspace_bytes,
                        width,
                        needs_wgrad,
                        backward_rounds,
                        arena,
                        gradient_workspace=gradient,
                    )
                    for _ in range(2)
                )
        # Charge allocations, not tensor views, once across all slots/tables.
        storages = dict(self._graph_storage_bytes)
        source_storages = dict(self._graph_source_storage_bytes)

        def account(target, tensor):
            storage = tensor.untyped_storage()
            target[storage._cdata] = storage.nbytes()

        excluded = {'weight', 'target', 'data', 'scales'}
        for pair in slots.values():
            for plan in pair:
                for name, value in vars(plan).items():
                    if isinstance(value, Tensor) and name not in excluded:
                        account(storages, value)
                if plan.shards > 1:
                    account(storages, plan.transport.buffer)
                    account(storages, plan.transport.sequence)
        for _, ids, _, _ in lookups:
            account(source_storages, ids)
        total = sum({**storages, **source_storages}.values())
        totals = [total]
        if first_module.ep_size > 1:
            totals = [None] * first_module.ep_size
            torch.distributed.all_gather_object(totals, total, group=group)
        if max(totals) > self.budget:
            if created_transport is not None:
                for buf in created_registered:
                    created_transport.release_registered_buffer(buf)
            raise ValueError(
                f'Engram fixed buffers need {max(totals)} bytes, exceeding budget {self.budget}; '
                'captured operator scratch and activations are additional'
            )
        first_schedule = not self.graph_schedules
        self.graph_slots = slots
        if first_schedule:
            all_plans = [plan for pair in slots.values() for plan in pair]
            self._graph_uses_lsa_lookup = any(plan.use_lsa_direct_lookup for plan in all_plans)
            self._graph_transport = (
                first_module.communication.device_transport if first_module.ep_size > 1 else None
            )
        occurrence, tickets = {}, []
        for module, ids, _, _ in lookups:
            index = occurrence.get(module, 0)
            tickets.append(_EngramGraphLookupTicket(self, slots[module][index % 2], ids))
            occurrence[module] = index + 1
        tickets = tuple(tickets)
        bindings = tuple(self._gradient_target_signature(ticket.hash_ids) for ticket in tickets)
        self.graph_schedules[schedule] = (tickets, bindings)
        self._graph_specifications = specifications
        self._graph_backward_rounds = backward_rounds
        self._graph_storage_bytes = storages
        self._graph_source_storage_bytes = source_storages
        self.graph_buffer_bytes, self.graph_input_bytes = total, sum(source_storages.values())
        self.used = self.resident = total
        self.peak = max(self.peak, total)
        if first_schedule:
            self.stream = torch.cuda.Stream(device=device)
            for pair in slots.values():
                for plan in pair:
                    self.graph_states[plan] = 'idle'
                    self.graph_events[plan] = (torch.cuda.Event(), torch.cuda.Event())
            for module in modules:
                self.graph_gradient_events[module] = (torch.cuda.Event(), torch.cuda.Event())
        return self.select_graph_schedule(schedule)

    def select_graph_schedule(self, schedule=None):
        """Select prepared inputs outside capture; all graphs must run serially.

        Selection does not publish parameters or launch communication. Bindings
        are checked before changing the active tickets, including on replay-only
        steps where the captured Python lookup schedule will not run again.
        """
        if schedule not in self.graph_schedules:
            raise KeyError(f'Engram graph schedule {schedule!r} has not been prepared')
        if self.graph_active:
            raise RuntimeError('Finish the active Engram graph schedule before selecting another')
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Select the Engram graph schedule outside capture')
        tickets, bindings = self.graph_schedules[schedule]
        self._validate_graph_bindings(tickets, bindings)
        self.graph_schedule = schedule
        self.graph_tickets, self.graph_source_bindings = tickets, bindings
        self.graph_ticket_set = frozenset(tickets)
        return tickets

    def _validate_graph_bindings(self, tickets=None, bindings=None):
        if tickets is None:
            tickets, bindings = self.graph_tickets, self.graph_source_bindings
        for ticket, binding in zip(tickets, bindings):
            if self._gradient_target_signature(ticket.hash_ids) != binding:
                raise RuntimeError(
                    'Engram graph source storage changed; destroy graphs and prepare again'
                )
        for pair in self.graph_slots.values():
            for plan in pair:
                plan._validate_bindings()

    def begin_graph_step(self):
        """Publish tables and fork the communication stream for one fixed schedule.

        Invoke after main_grad initialization and parameter staging. This entry
        belongs inside capture; reset also validates bindings outside replay.
        Do not mix concurrent graphs/streams using this runtime.
        """
        if self.graph_tickets is None:
            raise RuntimeError('Prepare the Engram graph schedule before starting it')
        if self.graph_active:
            raise RuntimeError('Finish the previous Engram graph schedule before starting another')
        self._validate_graph_bindings()
        ensure_params_ready(table.weight for module in self.graph_slots for table in module.tables)
        current = torch.cuda.current_stream(self.stream.device)
        # Do not reuse the eager event-generation cache here: each replay needs
        # its own dependency after parameter AG/copy-back and staging cleanup.
        self.stream.wait_stream(current)
        if self._graph_uses_lsa_lookup and self._graph_transport is not None:
            # Publish all LSA table storage once for the entire fixed schedule.
            with torch.cuda.stream(self.stream):
                self._graph_transport.barrier(local_only=True)
        for _, done in self.graph_gradient_events.values():
            done.record(current)
        for plan, (_, consumed) in self.graph_events.items():
            consumed.record(current)
            self.graph_states[plan] = 'idle'
        for ticket in self.graph_tickets:
            ticket.prefetched = ticket.consumed = False
        self.graph_active = True

    def _graph_prefetch(self, ticket):
        if (
            ticket.runtime is not self
            or not self.graph_active
            or ticket not in self.graph_ticket_set
        ):
            raise RuntimeError('Begin the fixed Engram schedule before prefetch')
        if ticket.prefetched:
            return
        plan = ticket.prepared
        if self.graph_states[plan] not in ('idle', 'delivered'):
            raise RuntimeError(
                'Engram graph slot reused before its previous backward was submitted'
            )
        needs_backward = torch.is_grad_enabled() and plan.weight.requires_grad
        ready, consumed = self.graph_events[plan]
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(consumed)
            plan.hash_ids.copy_(ticket.hash_ids)
            plan.fetch_payload(
                managed_table_reads=plan.use_lsa_direct_lookup, needs_backward=needs_backward
            )
            # Unblock forward consumption as soon as payload is ready; backward
            # owner sorting and round planning proceed asynchronously afterward.
            ready.record(self.stream)
            if needs_backward:
                plan.prepare_backward()
        ticket.prefetched = True
        self.graph_states[plan] = 'fetched'

    def _graph_consume(self, ticket, output_width, needs_wgrad):
        if (
            ticket.runtime is not self
            or not self.graph_active
            or ticket.consumed
            or ticket not in self.graph_ticket_set
        ):
            raise RuntimeError('Engram graph ticket is not available for consumption')
        plan = ticket.prepared
        if output_width != plan.output_width or needs_wgrad != plan.needs_wgrad:
            raise ValueError('Engram graph output format must match preparation')
        if not ticket.prefetched:
            self._graph_prefetch(ticket)
        current = torch.cuda.current_stream(plan.hash_ids.device)
        ready, consumed = self.graph_events[plan]
        current.wait_event(ready)
        output = plan.consume(self)
        consumed.record(current)
        ticket.consumed = True
        self.graph_states[plan] = (
            'consumed' if torch.is_grad_enabled() and plan.weight.requires_grad else 'delivered'
        )
        return output

    def _graph_backward(self, plan, grad_output):
        if not self.graph_active or self.graph_states[plan] != 'consumed':
            raise RuntimeError('Engram fixed backward requires one live consumed lookup')
        current = torch.cuda.current_stream(grad_output.device)
        ready, done = self.graph_gradient_events[plan.module]
        # The two slots share this source. Its last delivery must finish before
        # the next producer overwrites it, even if that delivery is still queued.
        current.wait_event(done)
        plan.produce_grad(grad_output)
        ready.record(current)
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(ready)
            plan.deliver_grad()
            done.record(self.stream)
        plan.weight.grad_added_to_main_grad = True
        self.graph_states[plan] = 'delivered'

    def _finish_graph_step(self):
        if not self.graph_active:
            return
        if any(not ticket.consumed for ticket in self.graph_tickets) or any(
            state != 'delivered' for state in self.graph_states.values() if state != 'idle'
        ):
            raise RuntimeError('Finish every Engram graph lookup/backward before finalization')
        if self._graph_uses_lsa_lookup and self._graph_transport is not None:
            # Release all LSA table readers once before any optimizer table update.
            with torch.cuda.stream(self.stream):
                self._graph_transport.barrier(local_only=True)
        torch.cuda.current_stream(self.stream.device).wait_stream(self.stream)
        self.graph_active = False

    def attach(self, module):
        """Share transport workspace between tables with the same row format/group."""
        if self.graph_tickets is not None:
            raise RuntimeError('Attach all Engram tables before preparing the fixed schedule')
        transport = module.communication
        if transport.backend == "static":
            raise ValueError(
                "Engram communication_backend='static' does not use the prefetch/deferred "
                "gradient runtime"
            )
        # Duplicate gradients are summed before communication, in at least FP32.
        # The legacy lookup sends model-dtype gradients and sized its workspace
        # accordingly; enlarge it before HybridEP allocates its first buffer.
        grad_bytes = module.embedding_dim * max(4, module.tables[0].weight.dtype.itemsize)
        packet_bytes = (max(16, grad_bytes) + 8 + 31) // 32 * 32
        if packet_bytes > transport.max_packet_bytes:
            if transport.buffer is not None:
                raise RuntimeError('Attach the Engram runtime before the first lookup')
            transport.max_packet_bytes = packet_bytes
        key = (transport.group, transport.backend, transport.chunk_size, transport.max_packet_bytes)
        if key not in self.communications and transport.backend == 'symmetric':
            workspace_bytes = self.communication_workspace_bytes
            if self.resident + workspace_bytes >= self.budget:
                raise ValueError('Engram runtime budget cannot hold all transport workspaces')
            transport.workspace_bytes = workspace_bytes
            self.resident += workspace_bytes
            self.used += workspace_bytes
        module.communication = self.communications.setdefault(key, transport)
        module.runtime = self
        if self.defer_grad_transfer:
            for table in module.tables:
                table.weight.deferred_grad_producer = self

    @contextmanager
    def _stream_context(self, device, *, wait_for_current=True):
        if device.type != 'cuda':
            yield
            return
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=device)
        # All work owned by this runtime is enqueued in this scope. Invalidate
        # both ends: a nested operation may join before its caller adds work.
        self._stream_generation += 1
        try:
            if wait_for_current:
                self.dependencies.wait_stream(self.stream, torch.cuda.current_stream(device))
            with torch.cuda.stream(self.stream):
                yield
        finally:
            self._stream_generation += 1

    def _join_runtime(self):
        """Join owned work once per caller stream until the runtime enqueues more."""
        if self.stream is None:
            return
        consumer = torch.cuda.current_stream()
        if self._stream_joins.get(consumer) != self._stream_generation:
            self.dependencies.wait_stream(consumer, self.stream)
            self._stream_joins[consumer] = self._stream_generation

    @staticmethod
    def _gradient_target_signature(target):
        if target is None:
            return None
        storage = target.untyped_storage()
        return (
            id(target),
            storage._cdata,
            storage.data_ptr(),
            storage.nbytes(),
            target.storage_offset(),
            tuple(target.shape),
            target.stride(),
            target.dtype,
        )

    def mark_gradients_initialized(self, params):
        """Publish caller-stream main_grad initialization for these parameters.

        DDP calls this after zeroing/restoring its buffers. Publications belong
        to parameters, not route generations: model staging and other VPP chunks
        can reset a shared runtime without reinitializing these gradients.
        Callers must republish after every target initialization, even when its
        storage address stays unchanged.
        """
        if self.graph_tickets is not None:
            # begin_graph_step forks after both gradient initialization AND this
            # iteration's parameter publication/staging cleanup.
            return
        events = {}
        for param in params:
            if getattr(param, 'deferred_grad_producer', None) is not self:
                continue
            target = getattr(param, 'main_grad', None)
            if target is None or not target.is_cuda:
                self.gradient_targets.pop(param, None)
                continue
            stream = torch.cuda.current_stream(target.device)
            if stream not in events:
                events[stream] = self.dependencies.record(stream)
            # Retain both identities: rebinding a view can recycle a Python id,
            # and replacing its storage can otherwise recycle the storage handle.
            self.gradient_targets[param] = (
                target,
                target.untyped_storage(),
                self._gradient_target_signature(target),
                events[stream],
            )

    def invalidate_gradients(self, params):
        """Invalidate publications before target storage can be released/reused."""
        for param in params:
            self.gradient_targets.pop(param, None)

    def _gradient_initialization(self, module):
        ready, published = [], True
        for table in module.tables:
            param = table.weight
            target = getattr(param, 'main_grad', None)
            cached = self.gradient_targets.get(param)
            if (
                cached is None
                or cached[0] is not target
                or cached[2] != self._gradient_target_signature(target)
            ):
                self.gradient_targets.pop(param, None)
                published = False
            else:
                ready.append(cached[3])
        return published, ready

    def _prepare_gradient_pool(self, tickets):
        """Size persistent CUDA source storage before optional owner-route caches.

        Ordinary schedules reuse this allocation across resets. A larger row
        shape can explicitly reconfigure it here, at preparation time, after
        draining the old allocation. No backward/retirement path resizes it.
        """
        if not self.defer_grad_transfer or not tickets or not tickets[0].requests.is_cuda:
            return
        capacities = [self._gradient_capacity(ticket) for ticket in tickets]
        largest = max(self.gradient_max_capacity, max(capacities))
        # Leave room for the fallback transfer even if owner routes are evicted,
        # and for one payload while gradients are queued in the resident arena.
        headroom = max(
            self.gradient_headroom,
            max(
                max(ticket.payload_capacity + ticket.lookup_scratch, ticket.gradient_scratch)
                for ticket in tickets
            ),
        )
        self.gradient_max_capacity = largest
        self.gradient_headroom = headroom
        old_capacity = 0 if self.gradient_pool is None else self.gradient_pool.buffer.numel()
        available = self.budget - self.resident + old_capacity
        limit = max(0, (available - headroom) // 512 * 512)
        desired = max(2 * largest, min(sum(capacities), available // 2))
        capacity = min(desired // 512 * 512, limit)
        if capacity < largest:
            raise RuntimeError(
                'Engram runtime budget cannot hold gradient storage and transfer scratch'
            )
        if self.gradient_pool is not None and largest <= old_capacity <= limit:
            # A stable schedule keeps its address. Grow only when the planned
            # schedule needs more simultaneous source storage than before.
            if old_capacity >= capacity:
                return
        if old_capacity:
            # Reconfiguration destroys a physical allocation. This is the one
            # preparation-time exception to the asynchronous steady-state path.
            self.finish_deferred_gradients()
            if self.gradient_allocations:
                raise RuntimeError('Cannot resize Engram storage with an unqueued gradient')
            for producer in self.gradient_pool.producers:
                self.stream.wait_stream(producer)
            self.stream.synchronize()
            if self.gradient_pool_transport is not None:
                self.gradient_pool_transport.release_registered_buffer(self.gradient_pool.buffer)
                self.gradient_pool_transport = None
            self.gradient_pool = None
            self.used -= old_capacity
            self.resident -= old_capacity
        self._reserve(capacity, scratch=headroom)
        device = tickets[0].requests.device
        transports = list(dict.fromkeys(ticket.module.communication for ticket in tickets))
        pool_buffer = None
        pool_transport = None
        if (
            capacity > 0
            and len(transports) == 1
            and transports[0].backend == 'symmetric'
            and transports[0].size > 1
            and device.type == 'cuda'
            and transports[0].device_transport is not None
            and hasattr(transports[0].device_transport, 'allocate_registered_buffer')
        ):
            pool_transport = transports[0].device_transport
            pool_buffer = pool_transport.allocate_registered_buffer(
                capacity, device, transports[0].workspace_bytes
            )
        with self._stream_context(device):
            self.gradient_pool = _EngramGradientStorage(
                capacity, device, dependencies=self.dependencies, buffer=pool_buffer
            )
        self.gradient_pool_transport = pool_transport
        self.resident += capacity

    @staticmethod
    def _gradient_capacity(ticket):
        return _EngramGradientStorage.aligned(ticket.gradient_capacity)

    def _acquire_gradient(self, ticket, dtype, device, *, zero=True):
        """Reserve a source range before the producer writes any gradient rows."""
        shape = (ticket.order.numel(), ticket.module.embedding_dim)
        if device.type != 'cuda' or not self.defer_grad_transfer:
            self._reserve(
                ticket.gradient_capacity,
                scratch=lambda: self._single_gradient_scratch(ticket, dtype),
            )
            return (
                torch.zeros(shape, dtype=dtype, device=device)
                if zero
                else torch.empty(shape, dtype=dtype, device=device)
            )
        if self.gradient_pool is None:
            raise RuntimeError('Engram CUDA gradient storage must be prepared before backward')
        capacity = self._gradient_capacity(ticket)
        if capacity > self.gradient_pool.buffer.numel():
            raise RuntimeError('Engram gradient exceeds its prepared storage capacity')
        self._reserve(0, scratch=lambda: self._single_gradient_scratch(ticket, dtype))
        if (
            self.pending
            and not self.inflight
            and not self._fits_budget(capacity, self._single_gradient_scratch(ticket, dtype))
        ):
            self.submit_deferred_gradients()
        allocation = self.gradient_pool.allocate(capacity)
        # Existing transfers already have completion fences. Reclaim their
        # ranges before flushing pending gradients merely to obtain arena space.
        while allocation is None and self.inflight:
            self._retire_gradient_batches()
            allocation = self.gradient_pool.allocate(capacity)
        if allocation is None:
            # Queue old transfers BEFORE installing a producer wait on their
            # completion. Otherwise submit's main_grad initialization dependency
            # could make the runtime stream wait on its own future completion.
            self.submit_deferred_gradients()
            while allocation is None and self.inflight:
                self._retire_gradient_batches()
                allocation = self.gradient_pool.allocate(capacity)
        if allocation is None:
            raise RuntimeError('Engram gradient storage has unreleased ranges')
        # Retirement can drop this retained graph's optional owner cache. Its
        # next write then needs the larger request/gradient packet workspace.
        self._reserve(0, scratch=lambda: self._single_gradient_scratch(ticket, dtype))
        start, storage, events = allocation
        producer = torch.cuda.current_stream(device)
        # Explicit events protect reuse; this allocator annotation additionally
        # protects destruction if reduction raises before enqueue records a fence.
        self.gradient_pool.buffer.record_stream(producer)
        self.gradient_pool.producers.add(producer)
        for ready in events:
            self.dependencies.wait(producer, ready)
        gradient = storage[: shape[0] * shape[1] * dtype.itemsize].view(dtype).view(shape)
        self.gradient_allocations[id(gradient)] = (start, capacity)
        if zero:
            gradient.zero_()
        return gradient

    def _uses_indexed_gradient(self, ticket, dtype):
        """Whether cached owner rows can reduce directly from a receive buffer."""
        module = ticket.module
        if (
            not self.defer_grad_transfer
            or not HAVE_TRITON
            or module.communication.backend != 'symmetric'
            or module.ep_size <= 1
            or dtype != torch.float32
            or ticket.owner_requests is None
            or ticket.gradient_order is None
            or not ticket.gradient_order.is_cuda
        ):
            return False
        for table in module.tables:
            target = getattr(table.weight, 'main_grad', None)
            if target is None:
                target = table.weight.grad
            if (
                target is None
                or not target.is_cuda
                or target.dtype == torch.float64
                or target.stride(1) != 1
            ):
                return False
        return True

    def _single_gradient_scratch(self, ticket, dtype):
        """Scratch for one cached indexed reduction; fallbacks keep their bound."""
        if not self._uses_indexed_gradient(ticket, dtype):
            return ticket.gradient_scratch
        module = ticket.module
        # Backward produces contiguous FP32 rows. Cached IDs and order let the
        # Triton reducer index the receive buffer without copying or sorting it.
        # Keep headroom for the four int64 split columns and allocator rounding.
        scratch = ticket.plans[1].max_rows * module.embedding_dim * dtype.itemsize
        scratch += max(64 * 1024, module.ep_size * 4 * 8 + 1024)
        return min(scratch, ticket.gradient_scratch)

    def _uses_segmented_gradients(self, entries):
        return all(
            gradient.is_contiguous() and self._uses_indexed_gradient(ticket, gradient.dtype)
            for ticket, gradient in entries
        )

    def _batch_gradient_scratch(self, entries):
        if len(entries) == 1:
            ticket, gradient = entries[0]
            return self._single_gradient_scratch(ticket, gradient.dtype)
        if not self._uses_segmented_gradients(entries):
            return sum(ticket.gradient_scratch + ticket.merge_scratch for ticket, _ in entries)
        ticket, gradient = entries[0]
        rows = sum(ticket.plans[1].max_rows for ticket, _ in entries)
        # No concatenated send gradients. Reserve receive rows plus IDs, stable
        # sorting keys/indices and radix-sort workspace. Descriptor uploads and
        # allocator rounding share a separate fixed headroom.
        scratch = rows * (ticket.module.embedding_dim * gradient.element_size() + 128)
        return scratch + max(64 * 1024, ticket.module.ep_size * (4 + 3 * len(entries)) * 8 + 1024)

    def _required_scratch(self, scratch=0):
        # Pending gradients must always leave room to deliver at least one
        # ticket. Delivery temporaries are allocated, consumed and released on
        # the one runtime stream, so successive batches share their maximum
        # scratch allowance. CUDA sources occupy the separately charged arena.
        return max(
            scratch,
            max((self._single_gradient_scratch(t, g.dtype) for t, g in self.pending), default=0),
            max((batch.scratch for batch in self.inflight), default=0),
        )

    def _fits_budget(self, size, scratch=0):
        return self.used + size + self._required_scratch(scratch) <= self.budget

    def _should_submit_gradients(self, size):
        """Submit a newly available pair before another gradient can strand it."""
        by_module = {}
        for entry in self.pending:
            key = (entry[0].module, entry[0].owner_requests is not None)
            pair = by_module.setdefault(key, [])
            if len(pair) == 2:
                continue
            pair.append(entry)
            if len(pair) == 2:
                # The producer's allocation is already charged. Use its
                # group-wide capacity as lookahead, not as another reservation.
                merged_scratch = self._batch_gradient_scratch(pair)
                pool_pressure = (
                    self.gradient_pool is not None
                    and self.gradient_pool.largest_free_range()
                    < _EngramGradientStorage.aligned(size)
                )
                if self._fits_budget(0, merged_scratch) and (
                    pool_pressure or not self._fits_budget(size, merged_scratch)
                ):
                    return True
        return False

    def _reserve(self, size, *, scratch=0):
        # A flush can release this same retained graph's cached owner route.
        # Gradient reservations must then use the larger fallback bound.
        get_scratch = scratch if callable(scratch) else lambda: scratch
        if size + get_scratch() + self.resident > self.budget:
            raise RuntimeError(
                f'Engram lookup needs {(size + get_scratch()) / 1024**2:.1f} MiB of runtime buffers; '
                f'increase buffer_budget_mb (currently {self.budget // 1024**2})'
            )
        # Completion timing must not determine cross-rank exchange order. Reclaim
        # a deterministic FIFO prefix only when its memory is needed, never by
        # polling local CUDA events to change budget credit or merge decisions.
        while self.inflight and not self._fits_budget(size, get_scratch()):
            self._retire_gradient_batches()
        if self.pending and (
            not self._fits_budget(size, get_scratch())
            or (
                not self.inflight
                and self.pending[0][1].is_cuda
                and not self._fits_budget(2 * size, get_scratch())
            )
        ):
            # Early pressure submission preserves space for this caller.
            if self._fits_budget(size, get_scratch()):
                self.submit_deferred_gradients(reserve_bytes=size, reserve_scratch=get_scratch())
            else:
                self.submit_deferred_gradients()
        while self.inflight and not self._fits_budget(size, get_scratch()):
            self._retire_gradient_batches()
        while not self._fits_budget(size, get_scratch()) and self.cached:
            # Only optional prefetch payloads are evicted. Routes remain valid and
            # can fetch the same parameter version when their consumer arrives.
            old = self.cached.pop()
            if old.payload is not None:
                self._release_payload(old)
        if not self._fits_budget(size, get_scratch()):
            # Owner IDs are optional: a later, larger lookup can reclaim them
            # and use the original request/gradient packet path. Scratch bounds
            # cover that path even when the IDs were cached during prepare.
            self._release_routes()
        if not self._fits_budget(size, get_scratch()):
            raise RuntimeError('Engram runtime has unreleased buffers')
        self.used += size
        self.peak = max(self.peak, self.used + self._required_scratch(get_scratch()))

    @torch.no_grad()
    def prepare(self, lookups, *, hold_table_reads=False):
        """Prepare a schedule's routes/windows without fetching embedding payloads.

        All ranks must provide the same ordered module list. With hold_table_reads,
        published tables must stay immutable until finish_table_reads, which the
        caller must invoke after all forwards/backwards and before optimizer/DDP
        writes. Pressure-driven gradient flushes do not end that scope. Without
        this explicit lifecycle, every lookup retains its own table fences.
        Prepared tickets retain registered storage, including FP8 scales.
        """
        if self.graph_tickets is not None:
            raise RuntimeError('Use the prepared fixed Engram tickets instead of eager routing')
        routes, groups = [], {}
        for module, hash_ids in lookups:
            if hash_ids.shape[-1] != len(module.tables):
                raise ValueError('Engram prefetch expects one final dimension per table')
            # Prepare routes on the caller stream, before any payload transfers.
            # Keep the deduplicated length on the device until the batched
            # count exchange below. Dynamic torch.unique outputs would read a
            # scalar back to the host separately for every lookup.
            inverse, requests, order, counts = module._unique_requests(
                hash_ids, fixed_capacity=True
            )
            routes.append((module, tuple(hash_ids.shape), inverse, requests, order, counts))
            groups.setdefault(module.communication, []).append(len(routes) - 1)
        tickets = [None] * len(routes)
        for transport, indices in groups.items():
            modules = list(dict.fromkeys(routes[index][0] for index in indices))
            ensure_params_ready(table.weight for module in modules for table in module.tables)
            counts = [routes[index][-1] for index in indices]
            storage, changed = None, None
            metadata_capacity = 0
            if transport.backend == 'symmetric':
                if transport.size > 1 and counts[0].is_cuda:
                    # Reserve the shared [ticket, direction, peer, column] arena
                    # before allocation: a pending-gradient flush needs its full
                    # scratch budget while the new arena is still absent.
                    metadata_capacity = len(counts) * 2 * transport.size * 4 * 8
                    metadata_capacity = (metadata_capacity + 511) // 512 * 512
                    self._reserve(metadata_capacity)
                try:
                    # Inspect and register the same published allocations, including FP8 scales.
                    storage = [(module, *transport._table_storage(module)) for module in modules]
                    plans, changed = transport.exchange_counts_batch(counts, table_storage=storage)
                except Exception:
                    self.used -= metadata_capacity
                    raise
                if metadata_capacity:
                    self.resident += metadata_capacity
                    self.metadata_resident += metadata_capacity
                    self.metadata_storages.update(
                        plan.device_splits.untyped_storage().data_ptr()
                        for result in plans
                        for plan in result[3]
                    )
            else:
                plans = transport.exchange_counts_batch(counts)
            with self._stream_context(routes[indices[0]][3].device):
                registrations = (
                    transport.prepare_tables(modules, storage=storage, changed=changed)
                    if storage is not None
                    else {}
                )
                read_token = None
                if hold_table_reads and registrations:
                    read_token = transport.device_transport.begin_table_reads(modules)
                    self.table_read_transports[transport] = routes[indices[0]][3].device
                for index, (send, recv, counts, plan) in zip(indices, plans):
                    module, shape, inverse, requests, order, _ = routes[index]
                    if requests.is_cuda:
                        requests.record_stream(self.stream)
                        order.record_stream(self.stream)
                    # Exact lengths are now ordinary host metadata. Copy only
                    # when deduplication removed rows, so tickets do not retain
                    # capacity-sized backing allocations throughout the step.
                    unique_rows = sum(send)
                    if unique_rows != requests.shape[0]:
                        requests = requests[:unique_rows].clone()
                        order = order[:unique_rows].clone()
                    routes[index] = (module, shape, inverse, requests, order, None)
                    if module.ep_size > 1 and transport.backend != 'symmetric':
                        requests = transport.exchange(requests, recv, send, plan[0])
                    tickets[index] = self._make_ticket(
                        module,
                        shape,
                        inverse,
                        requests,
                        order,
                        send,
                        recv,
                        counts,
                        plan,
                        registrations.get(module),
                    )
                    tickets[index].table_read_token = read_token
                    tickets[index].order_is_identity = (
                        bool(HAVE_TRITON and requests.is_cuda) or module.ep_size == 1
                    )
                # Attribute the shared reservation once; _make_ticket recognizes
                # the arena's storage and does not reserve it a second time.
                tickets[indices[0]].metadata_capacity += metadata_capacity
        old_pool = self.gradient_pool
        self._prepare_gradient_pool(tickets)
        stable_pool = old_pool is not None and self.gradient_pool is old_pool
        headroom = max(
            (
                max(
                    t.payload_capacity + t.lookup_scratch,
                    t.gradient_scratch
                    + (0 if self.gradient_pool is not None else t.gradient_capacity),
                )
                for t in tickets
            ),
            default=0,
        )
        # The source arena is already resident. Reserve only transfer/payload
        # scratch here, including requirements from earlier VPP prepare calls.
        headroom = max(headroom, self.gradient_headroom)
        for transport, indices in groups.items():
            if transport.backend == 'symmetric' and transport.size > 1:
                # Registration already joined caller-side parameter/count
                # publication. An unchanged arena adds no new caller work.
                # Keep the conservative join after first allocation or resize.
                with self._stream_context(
                    routes[indices[0]][3].device, wait_for_current=not stable_pool
                ):
                    self._prepare_owner_routes([tickets[i] for i in indices], headroom)
        return tickets

    def _prepare_owner_routes(self, tickets, headroom):
        """Exchange bounded batches of IDs once, in peer-major/ticket-major order."""
        start = 0
        while start < len(tickets):
            batch, capacity, scratch = [], 0, 0
            for ticket in tickets[start:]:
                max_send, max_recv = (plan.max_rows for plan in ticket.plans)
                route_bytes = max_recv * 24  # int64 (table, row) and stable permutation
                # Concatenated IDs, sort keys and sorting workspace headroom.
                # Ticket copies do not retain the full batched receive storage.
                temporary = (max_send + max_recv) * 16 + max_recv * 64
                if not self._fits_budget(
                    capacity + route_bytes, max(headroom, scratch + temporary)
                ):
                    break
                batch.append(ticket)
                capacity += route_bytes
                scratch += temporary
            if not batch:
                start += 1
                continue
            self.used += capacity
            self.peak = max(self.peak, self.used + scratch)
            transport = batch[0].module.communication
            size = transport.size
            send = [sum(t.send_splits[p] for t in batch) for p in range(size)]
            recv = [sum(t.recv_splits[p] for t in batch) for p in range(size)]
            parts = [t.requests.split(t.send_splits) for t in batch]
            outgoing = torch.cat([part[p] for p in range(size) for part in parts])
            counts = sum(t.plans[0].peer_counts for t in batch)
            plan = _EngramRowExchangePlan(int(counts.sum(1).max()), counts)
            received = transport.exchange(outgoing, recv, send, plan)
            del outgoing
            parts = [
                chunk.split([t.recv_splits[p] for t in batch])
                for p, chunk in enumerate(received.split(recv))
            ]
            for i, ticket in enumerate(batch):
                ticket.owner_requests = torch.cat([parts[p][i] for p in range(size)])
                ticket.gradient_order = self._gradient_order(ticket.module, ticket.owner_requests)
                ticket.route_capacity = ticket.plans[1].max_rows * 24
                self.routes.append(ticket)
            del parts, received
            start += len(batch)

    @staticmethod
    def _gradient_order(module, requests):
        # Stable combined order preserves the original source-peer/row order
        # within each table's duplicate segment without copying gradient rows.
        rows = requests[:, 1]
        if len(module.tables) > 1:
            rows = requests[:, 0] * max(module.table_sizes) + rows
        return torch.argsort(rows, stable=True)

    def _release_routes(self, tickets=None):
        """Reclaim optional owner caches; requester IDs remain for repeated backward."""
        for ticket in self.routes if tickets is None else tickets:
            for tensor in (ticket.owner_requests, ticket.gradient_order):
                if tensor is not None and tensor.is_cuda:
                    tensor.record_stream(self.stream)
            ticket.owner_requests = ticket.gradient_order = None
            self.used -= ticket.route_capacity
            ticket.route_capacity = 0
        self.routes = [ticket for ticket in self.routes if ticket.owner_requests is not None]

    @torch.no_grad()
    def prefetch(self, module, hash_ids):
        """Prepare one lookup and fetch its rows before the hidden-state consumer."""
        ticket = self.prepare([(module, hash_ids)])[0]
        self.prefetch_ticket(ticket)
        return ticket

    def prefetch_ticket(self, ticket):
        """Load an already prepared route if the payload budget permits it."""
        if isinstance(ticket, _EngramGraphLookupTicket):
            self._graph_prefetch(ticket)
            return
        if ticket.generation != self.generation:
            raise RuntimeError('Engram lookup ticket belongs to an earlier training step')
        self._validate_table_reads(ticket)
        if ticket.consumed:
            raise RuntimeError('Engram lookup ticket has already been consumed')
        if ticket.payload is None:
            self._materialize(ticket, required=False)

    def _make_ticket(
        self, module, shape, inverse, requests, order, send, recv, counts, plans, registration
    ):
        weights = tuple(table.weight for table in module.tables)
        max_send = plans[0].max_rows if module.ep_size > 1 else order.numel()
        max_recv = plans[1].max_rows if module.ep_size > 1 else order.numel()
        # Charge only the payload or queued gradient that is alive. Transfer
        # scratch is reserved separately while it is needed, using global row
        # bounds so every shard makes identical flush/eviction decisions.
        grad_bytes = module.embedding_dim * max(4, weights[0].dtype.itemsize)
        payload_bytes = (
            module.embedding_dim + module.embedding_dim // 32
            if module.tables[0].fp8_storage
            else module.embedding_dim * weights[0].dtype.itemsize
        )
        symmetric = module.communication.backend == "symmetric"
        device_plans = [
            plan
            for plan in plans
            if plan is not None and plan.device_splits is not None and plan.device_splits.is_cuda
        ]
        # These descriptors outlive payloads and owner-route caches: retained
        # graphs can deliver another gradient until the next schedule reset.
        new_storages = {
            plan.device_splits.untyped_storage().data_ptr(): plan.device_splits.untyped_storage()
            for plan in device_plans
            if plan.device_splits.untyped_storage().data_ptr() not in self.metadata_storages
        }
        metadata_capacity = sum(
            (storage.nbytes() + 511) // 512 * 512 for storage in new_storages.values()
        )
        if metadata_capacity:
            self._reserve(metadata_capacity)
            self.resident += metadata_capacity
            self.metadata_resident += metadata_capacity
            self.metadata_storages.update(new_storages)
        self.plan_metadata.extend(device_plans)
        lookup_scratch = gradient_scratch = 0
        if module.ep_size > 1:
            lookup_scratch = max_recv * (payload_bytes + (16 if symmetric else 0))
            # Outgoing packets are released before decoding. Received gradients
            # are views; fallback regrouping still needs a dense copy. Count
            # receive IDs and row-order tensors as well as the gradient payload.
            # Cached single-ticket indexed reduction can use a smaller bound.
            gradient_scratch = (
                max(
                    (max_send + max_recv) * (grad_bytes + 16),
                    max_recv * (2 * grad_bytes + 48 if len(module.tables) > 1 else grad_bytes + 40),
                )
                if symmetric
                else max_recv * grad_bytes
            )
        ticket = EngramLookupTicket(
            module,
            shape,
            inverse,
            requests,
            order,
            send,
            recv,
            counts,
            plans,
            payload_capacity=max_send * payload_bytes,
            lookup_scratch=lookup_scratch,
            gradient_capacity=max_send * grad_bytes,
            gradient_scratch=gradient_scratch,
            # Symmetric batches pack directly into the outgoing packet already
            # included in gradient_scratch; other paths concatenate rows first.
            merge_scratch=(
                0
                if symmetric and module.ep_size > 1
                else max_send * grad_bytes + (max_send if symmetric else max_recv) * 16
            ),
            generation=self.generation,
            table_registration=registration,
            metadata_capacity=metadata_capacity,
        )
        return ticket

    def _validate_table_reads(self, ticket):
        token = ticket.table_read_token
        if token is not None:
            transport = ticket.module.communication.device_transport
            if (
                token is not transport.table_read_token
                or ticket.module not in transport.table_read_keys
            ):
                raise RuntimeError('Engram lookup ticket belongs to a finished table read scope')

    @torch.no_grad()
    def _materialize(self, ticket, *, required=True):
        self._validate_table_reads(ticket)
        # Prioritize known lookahead over queued gradients, without evicting a
        # nearer payload or flushing when the new payload still would not fit.
        if not required and not self._fits_budget(ticket.payload_capacity, ticket.lookup_scratch):
            queued = sum(
                t.gradient_capacity
                for t, gradient in self.pending
                if id(gradient) not in self.gradient_allocations
            ) + sum(
                t.gradient_capacity
                for batch in self.inflight
                for t, gradient in batch.entries
                if id(gradient) not in self.gradient_allocations
            )
            required_bytes = ticket.payload_capacity + ticket.lookup_scratch
            if self.used - queued + required_bytes > self.budget:
                return
        self._reserve(ticket.payload_capacity, scratch=ticket.lookup_scratch)
        module = ticket.module
        weights = tuple(table.weight for table in module.tables)
        if ticket.table_read_token is None:
            ensure_params_ready(weights)
        # A held scope publishes parameters and prepares immutable routes on
        # this runtime stream. Later payloads already follow that work. Lazy or
        # standalone lookups still join caller-side parameter publication.
        with self._stream_context(
            ticket.requests.device, wait_for_current=ticket.table_read_token is None
        ):
            if module.communication.backend == "symmetric":
                payload = module.communication.lookup(module, ticket)
            elif module.tables[0].fp8_storage:
                order = (
                    torch.argsort(ticket.requests[:, 0], stable=True) if len(weights) > 1 else None
                )
                rows = ticket.requests[:, 1]
                if order is not None:
                    rows = rows.index_select(0, order)
                payload = _mxfp8_pack_lookup(
                    weights, rows, order, ticket.table_counts, module.embedding_dim
                )
            else:
                payload = module._lookup_received_requests(ticket.requests, ticket.table_counts)
            if module.ep_size > 1 and module.communication.backend != "symmetric":
                payload = module.communication.exchange(
                    payload, ticket.send_splits, ticket.recv_splits, ticket.plans[1]
                )
            ticket.payload = payload
            if payload.is_cuda:
                ticket.ready = self.dependencies.record(self.stream)
        self.cached.append(ticket)

    def _release_payload(self, ticket):
        if ticket.payload is not None:
            if ticket.payload.is_cuda:
                ticket.payload.record_stream(torch.cuda.current_stream(ticket.payload.device))
            ticket.payload = None
            self.used -= ticket.payload_capacity

    def consume(self, ticket, output_width=None, *, needs_wgrad=True):
        """Attach the table-gradient edge exactly once, outside recompute/capture."""
        if isinstance(ticket, _EngramGraphLookupTicket):
            return self._graph_consume(ticket, output_width, needs_wgrad)
        if ticket.generation != self.generation:
            raise RuntimeError('Engram lookup ticket belongs to an earlier training step')
        self._validate_table_reads(ticket)
        if ticket.consumed:
            raise RuntimeError('Engram lookup ticket has already been consumed')
        if ticket.payload is None:
            self._materialize(ticket)
        if ticket.ready is not None:
            consumer = torch.cuda.current_stream(ticket.payload.device)
            self.dependencies.wait(consumer, ticket.ready)
            # Forward-only execution may release the ticket immediately after
            # launching the inverse permutation on the consumer stream.
            ticket.order.record_stream(consumer)
            ticket.inverse.record_stream(consumer)
        weights = tuple(table.weight for table in ticket.module.tables)
        output = _PrefetchedEngramLookup.apply(
            self, ticket, output_width, torch.is_grad_enabled() and needs_wgrad, *weights
        )
        ticket.consumed = True
        self.cached = [entry for entry in self.cached if entry is not ticket]
        self._release_payload(ticket)
        return output

    def enqueue(self, ticket, gradient):
        """Retain gradients and submit compatible pairs before headroom closes."""
        if gradient.is_cuda and id(gradient) not in self.gradient_allocations:
            raise RuntimeError('Deferred CUDA gradients must use the prepared gradient storage')
        # Backward reserves capacity before allocating the gradient, so a
        # pressure flush does not coexist with an unaccounted new gradient.
        if gradient.is_cuda:
            ready = self.dependencies.record(torch.cuda.current_stream(gradient.device))
            ticket.gradient_ready = ready.event
        entry = (ticket, gradient)
        self.pending.append(entry)
        # A retained graph may enqueue the same ticket again before its previous
        # write completes. The producer fence belongs to the entry, not the ticket.
        self.gradient_events[id(entry)] = ready if gradient.is_cuda else None
        # Interleaved modules may only form a pair with this new entry. Waiting
        # for the next reservation can consume its merge headroom. A feasible
        # pair already leaves room for all pending/inflight single transfers,
        # so submission needs no retirement; sources stay charged until done.
        if gradient.is_cuda and self._should_submit_gradients(ticket.gradient_capacity):
            self.submit_deferred_gradients()

    @torch.no_grad()
    def _deliver(self, ticket, gradient, *, accumulate):
        module = ticket.module
        requests = ticket.owner_requests if ticket.owner_requests is not None else ticket.requests
        if module.ep_size > 1:
            if module.communication.backend == "symmetric" and ticket.owner_requests is None:
                # Direct LSA lookup never sent IDs to the owner. Send each ID
                # together with its already locally reduced FP32 gradient.
                raw = gradient.contiguous().view(torch.uint8)
                packet = torch.cat((requests.contiguous().view(torch.uint8), raw), dim=1)
                received = module.communication.exchange(
                    packet, ticket.recv_splits, ticket.send_splits, ticket.plans[0]
                )
                del packet, raw
                # Odd-width FP32 packets do not have an int64-aligned row
                # stride, so IDs still need a copy. Payload rows remain views.
                requests = received[:, :16].reshape(-1).view(torch.int64).reshape(-1, 2)
                gradient = received[:, 16:].view(gradient.dtype)
                del received
            else:
                gradient = module.communication.exchange(
                    gradient, ticket.recv_splits, ticket.send_splits, ticket.plans[0]
                )
        return self._apply_gradients(
            module,
            requests,
            gradient,
            ticket.table_counts,
            accumulate=accumulate,
            order=ticket.gradient_order,
        )

    def _apply_gradients(self, module, requests, gradient, table_counts, *, accumulate, order=None):
        """Apply owner-local rows, preserving deterministic duplicate reduction."""
        rows = requests[:, 1]
        if order is None:
            order = self._gradient_order(module, requests)
        result, start = [], 0
        for table, count in zip(module.tables, table_counts):
            weight = table.weight
            if accumulate:
                target = getattr(weight, 'main_grad', None)
                if target is None:
                    if weight.grad is None:
                        weight.grad = torch.zeros(
                            weight.shape, dtype=weight.dtype, device=weight.device
                        )
                    target = weight.grad
                if target.is_cuda:
                    # Finalization may join a different caller stream from the
                    # target's allocation stream. Keep replacement/free safe
                    # until the actual owner write completes on this stream.
                    target.record_stream(torch.cuda.current_stream(target.device))
                _accumulate_embedding_rows(
                    target, rows, gradient, order=order[start : start + count]
                )
                weight.grad_added_to_main_grad = True
            else:
                target = torch.zeros(weight.shape, dtype=weight.dtype, device=weight.device)
                _accumulate_embedding_rows(
                    target, rows, gradient, order=order[start : start + count]
                )
                result.append(target)
            start += count
        return result

    @torch.no_grad()
    def _deliver_batch(self, entries):
        """Coalesce queued microbatches into one gradient exchange per table module."""
        if len(entries) == 1:
            return self._deliver(*entries[0], accumulate=True)
        module = entries[0][0].module
        size = module.ep_size
        send = [sum(ticket.send_splits[peer] for ticket, _ in entries) for peer in range(size)]
        recv = [sum(ticket.recv_splits[peer] for ticket, _ in entries) for peer in range(size)]
        send_parts = [gradient.split(ticket.send_splits) for ticket, gradient in entries]
        cached = entries[0][0].owner_requests is not None
        recv_parts = [
            (ticket.owner_requests if cached else ticket.requests).split(
                ticket.send_splits
                if module.communication.backend == "symmetric" and not cached
                else ticket.recv_splits
            )
            for ticket, _ in entries
        ]
        plan = None
        if size > 1:
            counts = sum(ticket.plans[0].peer_counts for ticket, _ in entries)
            plan = _EngramRowExchangePlan(int(counts.sum(1).max()), counts)
        table_counts = [
            sum(ticket.table_counts[i] for ticket, _ in entries) for i in range(len(module.tables))
        ]
        if size > 1 and module.communication.backend == 'symmetric' and not cached:
            # Write peer-major IDs/gradients into the final packet, avoiding a
            # concatenated gradient allocation followed by another packing copy.
            gradient = entries[0][1]
            dtype = gradient.dtype
            packet = gradient.new_empty(
                (sum(send), 16 + gradient.shape[1] * gradient.element_size()), dtype=torch.uint8
            )
            torch.cat(
                [parts[peer].view(torch.uint8) for peer in range(size) for parts in recv_parts],
                out=packet[:, :16],
            )
            torch.cat(
                [parts[peer] for peer in range(size) for parts in send_parts],
                out=packet[:, 16:].view(dtype),
            )
            received = module.communication.exchange(packet, recv, send, plan)
            del packet
            requests = received[:, :16].reshape(-1).view(torch.int64).reshape(-1, 2)
            gradient = received[:, 16:].view(dtype)
            return self._apply_gradients(module, requests, gradient, table_counts, accumulate=True)
        requests = torch.cat([parts[peer] for peer in range(size) for parts in recv_parts])
        if self._uses_segmented_gradients(entries):
            gradient = module.communication.exchange(
                tuple(gradient for _, gradient in entries),
                recv,
                [ticket.send_splits for ticket, _ in entries],
                plan,
            )
            return self._apply_gradients(module, requests, gradient, table_counts, accumulate=True)
        gradient = torch.cat([parts[peer] for peer in range(size) for parts in send_parts])
        if cached:
            gradient = module.communication.exchange(gradient, recv, send, plan)
            return self._apply_gradients(module, requests, gradient, table_counts, accumulate=True)
        ticket = replace(
            entries[0][0],
            requests=requests,
            send_splits=send,
            recv_splits=recv,
            plans=(plan, None),
            table_counts=table_counts,
        )
        return self._deliver(ticket, gradient, accumulate=True)

    def _retire_gradient_batches(self, count=1):
        """Release a deterministic FIFO prefix into reusable source ranges."""
        completed_batches = self.inflight[:count]
        del self.inflight[:count]
        active = {id(ticket) for ticket, _ in self.pending}
        active.update(id(ticket) for other in self.inflight for ticket, _ in other.entries)
        completed = {}
        for batch in completed_batches:
            for entry in batch.entries:
                ticket, gradient = entry
                self.gradient_events.pop(id(entry), None)
                allocation = self.gradient_allocations.pop(id(gradient), None)
                if allocation is None:
                    self.used -= ticket.gradient_capacity
                else:
                    self.gradient_pool.release(*allocation, batch.ready)
                if id(ticket) not in active:
                    completed[id(ticket)] = ticket
        self._release_routes(completed.values())

    def submit_deferred_gradients(self, *, reserve_bytes=0, reserve_scratch=0):
        """Submit queued owner writes without joining the caller to their completion.

        Source ranges stay occupied while in flight; their arena remains charged.
        Submitting a later batch can require retiring an older one for space;
        all such choices depend on
        group-wide byte bounds, never on rank-local event completion. Target
        gradient initialization must precede this call, including early submissions
        made by enqueue or a subsequent buffer reservation.
        ``reserve_bytes``/``reserve_scratch`` keep coalescing from consuming the
        caller allocation that an early submission is intended to overlap.
        """
        by_module = {}
        for entry in self.pending:
            # Cached and fallback routes have different wire formats.
            key = (entry[0].module, entry[0].owner_requests is not None)
            by_module.setdefault(key, []).append(entry)
        if by_module:
            del entry
        caller_joined = False
        for entries in by_module.values():
            while entries:
                # Reserve transfer scratch and any concatenation buffers needed
                # by this backend. Do not evict useful lookahead just to merge
                # more rows.
                first, gradient = entries[0]
                count, scratch = 1, self._single_gradient_scratch(first, gradient.dtype)
                while self.inflight and not self._fits_budget(
                    reserve_bytes, max(scratch, reserve_scratch)
                ):
                    self._retire_gradient_batches()
                for end in range(2, len(entries) + 1):
                    merged_scratch = self._batch_gradient_scratch(entries[:end])
                    if not self._fits_budget(reserve_bytes, max(merged_scratch, reserve_scratch)):
                        break
                    count, scratch = end, merged_scratch
                if not self._fits_budget(reserve_bytes, max(scratch, reserve_scratch)):
                    raise RuntimeError('Engram runtime has no reserved gradient transfer space')
                self.peak = max(self.peak, self.used + self._required_scratch(scratch))
                batch = entries[:count]
                del entries[:count]
                published, initialized = self._gradient_initialization(first.module)
                # DDP publishes target initialization once per version. Direct
                # callers retain the conservative join, including late zeroing
                # after enqueue. A later module may need this fallback even if
                # the first batch had a valid publication.
                wait_for_current = not published and not caller_joined
                with self._stream_context(batch[0][1].device, wait_for_current=wait_for_current):
                    if batch[0][1].is_cuda:
                        caller_joined |= wait_for_current
                    # A caller join need not cover initialization on another
                    # stream, even in a batch with some unpublished targets.
                    ready_by_stream = {}
                    for ready in initialized:
                        if (
                            ready.stream not in ready_by_stream
                            or ready.sequence > ready_by_stream[ready.stream].sequence
                        ):
                            ready_by_stream[ready.stream] = ready
                    for entry in batch:
                        ready = self.gradient_events[id(entry)]
                        if ready is not None and (
                            ready.stream not in ready_by_stream
                            or ready.sequence > ready_by_stream[ready.stream].sequence
                        ):
                            ready_by_stream[ready.stream] = ready
                    for ready in ready_by_stream.values():
                        self.dependencies.wait(self.stream, ready)
                    self._deliver_batch(batch)
                    # The source arena stays resident after logical retirement;
                    # its range cannot be overwritten until this fence is joined.
                    # Transfer scratch is allocated/freed on this same stream.
                    ready = None
                    if batch[0][1].is_cuda:
                        ready = self.dependencies.record(self.stream)
                self.inflight.append(_EngramGradientBatch(batch, ready, scratch))
                submitted = {id(entry) for entry in batch}
                self.pending = [entry for entry in self.pending if id(entry) not in submitted]
                del entry, gradient, batch

    def finish_deferred_gradients(self):
        """Finish all owner writes before DDP reduction, clipping or optimizer step."""
        if self.graph_tickets is not None:
            self._finish_graph_step()
            return
        self.submit_deferred_gradients()
        if self.inflight:
            self._retire_gradient_batches(len(self.inflight))
        # Pressure may already have flushed the last pending entry on a backward
        # stream. DDP must still join that work before publishing main_grad.
        self._join_runtime()

    def finish_table_reads(self):
        """Join all readers before parameter writes; independent of gradient delivery.

        Call after the entire schedule, including all VPP chunks and recompute,
        even for forward-only execution. Never use a pressure flush as this
        boundary. Repeated calls for a runtime shared by chunks are harmless.
        """
        if self.graph_tickets is not None:
            self._finish_graph_step()
            return
        for transport, device in self.table_read_transports.items():
            with self._stream_context(device):
                transport.device_transport.end_table_reads()
        if self.table_read_transports:
            self._join_runtime()
        self.table_read_transports.clear()

    def reset(self):
        """Discard tickets; callers must finish reads BEFORE any parameter mutation."""
        if self.graph_tickets is not None:
            self._finish_graph_step()
            self._validate_graph_bindings()
            return
        self.finish_table_reads()
        if self.pending or self.inflight:
            self.finish_deferred_gradients()
        if self.gradient_allocations:
            raise RuntimeError('Cannot reset Engram storage with an unqueued gradient')
        self._join_runtime()
        for ticket in self.cached:
            ticket.payload = None
        self.cached.clear()
        self.pending.clear()
        self.gradient_events.clear()
        self.gradient_allocations.clear()
        self.gradient_max_capacity = 0
        self.gradient_headroom = 0
        self._release_routes()
        for plan in self.plan_metadata:
            plan.device_splits = plan.device_cache = None
        self.plan_metadata.clear()
        self.metadata_storages.clear()
        self.resident -= self.metadata_resident
        self.metadata_resident = 0
        self.used = self.resident
        self.generation += 1

    def close(self):
        """Finish queued gradients and release device transports before group teardown."""
        self.finish_deferred_gradients()
        self.finish_table_reads()
        if self.stream is not None:
            if self.gradient_pool is not None:
                for producer in self.gradient_pool.producers:
                    self.stream.wait_stream(producer)
            self.stream.synchronize()
        self.gradient_targets.clear()
        if self.gradient_pool is not None:
            capacity = self.gradient_pool.buffer.numel()
            if self.gradient_pool_transport is not None:
                self.gradient_pool_transport.release_registered_buffer(self.gradient_pool.buffer)
                self.gradient_pool_transport = None
            self.gradient_pool = None
            self.used -= capacity
            self.resident -= capacity
        for transport in self.communications.values():
            if transport.device_transport is not None:
                transport.device_transport.close()


def _accumulate_embedding_rows(target, rows, gradients, *, order=None, accumulate=True):
    """Deterministically sum duplicates in FP32 and add/write only touched rows."""
    if order is None:
        order = torch.argsort(rows, stable=True)
    if not order.numel():
        return
    if (
        HAVE_TRITON
        and target.is_cuda
        and target.dtype != torch.float64
        and gradients.dtype != torch.float64
        and target.stride(1) == gradients.stride(1) == 1
    ):
        block_d = triton.next_power_of_2(target.shape[1])
        _engram_accumulate_rows_kernel[(order.numel(),)](
            target,
            rows,
            order,
            gradients,
            order.numel(),
            target.shape[1],
            target.stride(0),
            gradients.stride(0),
            rows.stride(0),
            block_d,
            16,
            False,
            accumulate,
            num_warps=1 if block_d <= 512 else 4,
        )
        return
    ids, counts = torch.unique_consecutive(rows[order], return_counts=True)
    acc_dtype = torch.float64 if target.dtype == torch.float64 else torch.float32
    values = gradients[order].to(acc_dtype)
    values = torch.segment_reduce(values, 'sum', lengths=counts)
    if accumulate:
        values = target.index_select(0, ids).to(acc_dtype) + values
    target.index_copy_(0, ids, values.to(target.dtype))


class _PrefetchedEngramLookup(torch.autograd.Function):
    """Bridge a no-grad row fetch to the owning table parameters."""

    @staticmethod
    def forward(ctx, runtime, ticket, output_width, needs_wgrad, *weights):
        if ticket.order_is_identity:
            mapping = ticket.inverse
        else:
            inverse_order = torch.empty_like(ticket.order)
            inverse_order[ticket.order] = torch.arange(
                ticket.order.numel(), device=ticket.order.device
            )
            mapping = inverse_order[ticket.inverse]
        ctx.runtime, ctx.ticket = runtime, ticket
        ctx.save_for_backward(mapping)
        module = ticket.module
        if output_width is not None:
            return _mxfp8_lookup_activation(
                ticket.payload,
                module.embedding_dim,
                output_width,
                weights[0].dtype,
                needs_wgrad,
                inverse=mapping,
            )
        return ticket.payload.index_select(0, mapping).view(*ticket.shape, module.embedding_dim)

    @staticmethod
    def backward(ctx, grad_output):
        ticket, module = ctx.ticket, ctx.ticket.module
        if ticket.generation != ctx.runtime.generation:
            raise RuntimeError('Engram lookup ticket belongs to an earlier training step')
        (mapping,) = ctx.saved_tensors
        count, width = mapping.numel(), module.embedding_dim
        grad = grad_output.reshape(-1)[: count * width].view(count, width)
        dtype = torch.float64 if grad.dtype == torch.float64 else torch.float32
        unique_grad = ctx.runtime._acquire_gradient(ticket, dtype, grad.device, zero=False)
        _accumulate_embedding_rows(unique_grad, mapping, grad, accumulate=False)
        if ctx.runtime.defer_grad_transfer:
            ctx.runtime.enqueue(ticket, unique_grad)
            gradients = [None] * len(module.tables)
        else:
            with ctx.runtime._stream_context(grad.device):
                gradients = ctx.runtime._deliver(ticket, unique_grad, accumulate=False)
                if unique_grad.is_cuda:
                    unique_grad.record_stream(ctx.runtime.stream)
                ctx.runtime._release_routes((ticket,))
            if unique_grad.is_cuda:
                consumer = torch.cuda.current_stream(grad.device)
                consumer.wait_stream(ctx.runtime.stream)
                for gradient in gradients:
                    gradient.record_stream(consumer)
            ctx.runtime.used -= ticket.gradient_capacity
        return None, None, None, None, *gradients
