# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Triton block-selection indexer and block-sparse GQAK kernels for Qwen4-Exp QSA."""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

_IDX_CHUNK_CAP = 4096
_MAX_PLAN_CACHE = 8

_GQAK_BLOCK_B = 8
_GQAK_NUM_WARPS = 4
_GQAK_NUM_STAGES = 2
_CSR_Q_WAVE = 4096
_CSR_CHUNK_Q = 512
_CSR_TARGET_M = 64
_CSR_MAX_TRITON_K = 1024
_LOG2E = 1.4426950408889634


@dataclass
class QSACompactSelection:
    """Compact per-query block selection consumed by the Triton GQAK kernels.

    Attributes:
        selected_blocks: ``[B, S_q, K_blk]`` int16 (uint16 bitcast when ``blk_is_u16``) or int32
            selected complete-block indices per query, packed valid-first.
        n_valid_blks: ``[B, S_q]`` int32 count of valid selected complete blocks in ``[0, K_blk]``.
        doc_start: ``[B, S_q]`` int32 global flat KV start token index of each query's document.
        tail_base: ``[B, S_q]`` int32 global flat KV start index of each query's partial tail block.
        q_pos: ``[B, S_q]`` int32 global flat KV position of each query (``-1`` for padded queries).
        S_kv: Full KV sequence length.
        compress_ratio: Tokens per compressed block.
        blk_is_u16: Whether ``selected_blocks`` stores uint16 indices bitcast to int16.
        doc_start_aligned: Optional cached hint indicating whether all ``doc_start`` entries are
            multiples of ``compress_ratio``.
    """

    selected_blocks: Tensor
    n_valid_blks: Tensor
    doc_start: Tensor
    tail_base: Tensor
    q_pos: Tensor
    S_kv: int
    compress_ratio: int
    blk_is_u16: bool
    doc_start_aligned: bool | None = None


@dataclass
class _IndexerSmallBatch:
    doc_id: int
    sel_rows: Tensor
    vis_c: Tensor
    nq: int
    max_vis: int


@dataclass
class _IndexerLargeChunk:
    doc_id: int
    sel_rows: Tensor
    vis_c: Tensor
    nq: int
    max_vis: int
    score_stride: int


@dataclass
class _IndexerChunkPlan:
    all_selected_from_vis: bool
    small_batches: list[_IndexerSmallBatch]
    large_chunks: list[_IndexerLargeChunk]
    max_score_elems: int
    max_large_nq: int


_CPU_INDEXER_PLAN_CACHE: dict[tuple, _IndexerChunkPlan] = {}
_PLAN_CACHE_OWNERS: list[weakref.ref] = []


def clear_indexer_plan_cache(cache_owner: object | None = None) -> None:
    """Clear cached QSA indexer chunk plans (all caches, or for a single ``cache_owner``)."""
    if cache_owner is not None:
        cache = getattr(cache_owner, "_qsa_indexer_plan_cache", None)
        if isinstance(cache, dict):
            cache.clear()
        return
    _CPU_INDEXER_PLAN_CACHE.clear()
    for ref in _PLAN_CACHE_OWNERS:
        owner = ref()
        if owner is not None:
            cache = getattr(owner, "_qsa_indexer_plan_cache", None)
            if isinstance(cache, dict):
                cache.clear()
    _PLAN_CACHE_OWNERS.clear()


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _anchor_tensor(t: Tensor) -> Tensor:
    """Return the underlying storage owner so ephemeral reshape views share cache lifetime."""
    base = getattr(t, "_base", None)
    return base if base is not None else t


def _cpu_tensor_value_sig(t: Tensor) -> tuple:
    """Return an immutable value-based cache key for a CPU tensor."""
    t_c = t.detach().contiguous()
    return ("cpu", tuple(t_c.shape), t_c.dtype, t_c.numpy().tobytes())


def _owned_tensor_cache_sig(t: Tensor) -> tuple:
    """Cache key for a tensor owned by an immutable layout/cache owner."""
    if t.device.type == "cpu":
        return _cpu_tensor_value_sig(t)
    anchor = _anchor_tensor(t)
    return (
        "gpu",
        weakref.ref(anchor),
        anchor._version,
        t.data_ptr(),
        tuple(t.shape),
        tuple(t.stride()),
        t.dtype,
        t.device,
    )


def _owned_tensor_sig_matches(sig: tuple, t: Tensor) -> bool:
    if sig[0] == "cpu":
        return t.device.type == "cpu" and sig == _cpu_tensor_value_sig(t)
    _, ref, ver, ptr, shape, stride, dtype, dev = sig
    anchor = _anchor_tensor(t)
    return (
        ref() is anchor
        and anchor._version == ver
        and t.data_ptr() == ptr
        and tuple(t.shape) == shape
        and tuple(t.stride()) == stride
        and t.dtype == dtype
        and t.device == dev
    )


if HAVE_TRITON:

    @triton.jit
    def _qsa_emit_all_valid_kernel(
        bvalid_ptr,
        vis_ptr,
        row_map_ptr,
        out_idx_ptr,
        out_nv_ptr,
        Q_LEN,
        MAX_VIS,
        K_BLK,
        o_sq,
        o_sk,
        HAS_ROW_MAP: tl.constexpr,
        BLK_IS_U16: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-sync compaction of valid blocks in [0, vis[row]) when max_vis <= block_topk."""
        row = tl.program_id(0).to(tl.int64)
        if row >= Q_LEN:
            return
        out_row = tl.load(row_map_ptr + row).to(tl.int64) if HAS_ROW_MAP else row
        n_lim = tl.minimum(tl.load(vis_ptr + row).to(tl.int32), tl.cast(MAX_VIS, tl.int32))
        k_lim = tl.cast(K_BLK, tl.int32)
        if n_lim <= 0 or k_lim <= 0:
            tl.store(out_nv_ptr + out_row, tl.zeros((), dtype=tl.int32))
            return
        row_o_ptr = out_idx_ptr + out_row * o_sq
        cur = tl.zeros((), dtype=tl.int32)
        for n0 in range(0, n_lim, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_mask = offs_n < n_lim
            bv = tl.load(bvalid_ptr + offs_n, mask=n_mask, other=0).to(tl.int1)
            valid = n_mask & bv
            n_v = tl.sum(valid.to(tl.int32), axis=0)
            if n_v > 0:
                pos = cur + tl.cumsum(valid.to(tl.int32), axis=0) - 1
                keep = valid & (pos < k_lim)
                val = offs_n.to(tl.int16) if BLK_IS_U16 else offs_n.to(tl.int32)
                tl.store(row_o_ptr + pos * o_sk, val, mask=keep)
                cur = tl.minimum(cur + n_v, k_lim)
        tl.store(out_nv_ptr + out_row, cur)

    @triton.jit
    def _qsa_indexer_score_kernel(
        q_ptr,
        k_ptr,
        vis_ptr,
        bvalid_ptr,
        out_ptr,
        row_map_ptr,
        Q_LEN,
        N_KEYS,
        q_sq,
        q_sh,
        q_sd,
        k_sn,
        k_sd,
        o_sq,
        o_sn,
        H_IDX: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        D_TILES: tl.constexpr,
        INPUT_PREC: tl.constexpr,
        HAS_ROW_MAP: tl.constexpr = False,
        SKIP_OOB_STORE: tl.constexpr = False,
    ):
        """Fused multi-head ``sum_h relu(q_h . k_block)`` scorer with causal/validity masking."""
        pid_q = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        q_start = pid_q * BLOCK_Q
        n_start = pid_n * BLOCK_N
        offs_q = q_start + tl.arange(0, BLOCK_Q)
        offs_n = n_start + tl.arange(0, BLOCK_N)
        q_mask = offs_q < Q_LEN
        n_mask = offs_n < N_KEYS

        vis = tl.load(vis_ptr + offs_q, mask=q_mask, other=0)
        tile_max_vis = tl.max(vis, axis=0)
        if n_start >= tile_max_vis:
            if not SKIP_OOB_STORE:
                out_ptrs = out_ptr + offs_q[:, None] * o_sq + offs_n[None, :] * o_sn
                out_mask = q_mask[:, None] & n_mask[None, :]
                tl.store(
                    out_ptrs,
                    tl.full((BLOCK_Q, BLOCK_N), -float("inf"), dtype=tl.float32),
                    mask=out_mask,
                )
            return

        q_rows = (
            tl.load(row_map_ptr + offs_q, mask=q_mask, other=0).to(tl.int64)
            if HAS_ROW_MAP
            else offs_q
        )
        bv = tl.load(bvalid_ptr + offs_n, mask=n_mask, other=0).to(tl.int1)
        acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)

        if D_TILES == 1:
            offs_d = tl.arange(0, BLOCK_D)
            d_mask = offs_d < HEAD_DIM
            k_tile = tl.load(
                k_ptr + offs_n[:, None] * k_sn + offs_d[None, :] * k_sd,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            kt = tl.trans(k_tile)
            for h in tl.static_range(0, H_IDX):
                q_tile = tl.load(
                    q_ptr + q_rows[:, None] * q_sq + h * q_sh + offs_d[None, :] * q_sd,
                    mask=q_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                dot = tl.dot(q_tile, kt, input_precision=INPUT_PREC, out_dtype=tl.float32)
                acc += tl.maximum(dot, 0.0)
        else:
            for h in tl.static_range(0, H_IDX):
                dot = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
                for dt in tl.static_range(0, D_TILES):
                    offs_d = dt * BLOCK_D + tl.arange(0, BLOCK_D)
                    d_mask = offs_d < HEAD_DIM
                    k_tile = tl.load(
                        k_ptr + offs_n[:, None] * k_sn + offs_d[None, :] * k_sd,
                        mask=n_mask[:, None] & d_mask[None, :],
                        other=0.0,
                    )
                    q_tile = tl.load(
                        q_ptr + q_rows[:, None] * q_sq + h * q_sh + offs_d[None, :] * q_sd,
                        mask=q_mask[:, None] & d_mask[None, :],
                        other=0.0,
                    )
                    dot = tl.dot(
                        q_tile,
                        tl.trans(k_tile),
                        acc=dot,
                        input_precision=INPUT_PREC,
                        out_dtype=tl.float32,
                    )
                acc += tl.maximum(dot, 0.0)

        valid = (offs_n[None, :] < vis[:, None]) & bv[None, :]
        acc = tl.where(valid, acc, -float("inf"))
        out_ptrs = out_ptr + offs_q[:, None] * o_sq + offs_n[None, :] * o_sn
        out_mask = q_mask[:, None] & n_mask[None, :]
        tl.store(out_ptrs, acc, mask=out_mask)

    @triton.jit
    def _qsa_radix_topk_kernel(
        scores_ptr,
        out_idx_ptr,
        out_nv_ptr,
        cand_val_ptr,
        cand_idx_ptr,
        row_map_ptr,
        N_KEYS,
        K_TAKE,
        CAND_CAP,
        s_sq,
        s_sn,
        o_sq,
        o_sk,
        c_sq,
        HAS_ROW_MAP: tl.constexpr = False,
        BLK_IS_U16: tl.constexpr = False,
        BLOCK_N: tl.constexpr = 2048,
        vis_ptr=None,
        HAS_VIS: tl.constexpr = False,
    ):
        """2-scan exact FP32 Top-K for non-negative scores (invalid = -inf) via 256-bin histograms.

        Scan 1 maps non-negative FP32 (``u >> 20``) into 256 bins:
          - bin 0: ``exp < 120`` (scores ``< 2^-7``, including ``0.0``)
          - bins 1..248: ``exp in [120..150]`` x top 3 mantissa bits (11-bit resolution)
          - bin 249: ``exp >= 151`` (scores ``>= 2^24``)

        When the threshold falls in bins 1..248 with ``cnt_star <= CAND_CAP``, Scan 2 emits all
        ``bin > b_star`` and compacts ``bin == b_star`` into ``cand_val/cand_idx`` to refine the
        remaining 20 bits in L1 without re-scanning HBM. Falls back to an exact 4-pass 256-bin
        radix pass otherwise so output is bit-exact for all non-negative FP32 inputs.
        """
        row = tl.program_id(0).to(tl.int64)
        out_row = tl.load(row_map_ptr + row).to(tl.int64) if HAS_ROW_MAP else row
        row_s_ptr = scores_ptr + row * s_sq
        row_o_ptr = out_idx_ptr + out_row * o_sq

        n_lim = (
            tl.minimum(tl.load(vis_ptr + row).to(tl.int32), tl.cast(N_KEYS, tl.int32))
            if HAS_VIS
            else tl.cast(N_KEYS, tl.int32)
        )
        bins = tl.arange(0, 256)
        max_valid_u32 = tl.full((), 0x7F7FFFFF, dtype=tl.uint32)
        mask_ff = tl.full((), 0xFF, dtype=tl.uint32)
        k_take_i32 = tl.cast(K_TAKE, tl.int32)
        if k_take_i32 <= 0 or n_lim <= 0:
            tl.store(out_nv_ptr + out_row, tl.zeros((), dtype=tl.int32))
            return
        LO_Q: tl.constexpr = 960  # 120 << 3
        HI_Q: tl.constexpr = 1208  # 151 << 3

        hist0 = tl.zeros((256,), dtype=tl.int32)
        for n0 in range(0, n_lim, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_mask = offs_n < n_lim
            x = tl.load(row_s_ptr + offs_n * s_sn, mask=n_mask, other=-float("inf"))
            x = x + 0.0
            u = x.to(tl.uint32, bitcast=True)
            active = n_mask & (u <= max_valid_u32)
            q11 = (u >> 20).to(tl.int32)
            b_idx = tl.where(q11 < LO_Q, 0, tl.where(q11 >= HI_Q, 249, q11 - (LO_Q - 1)))
            hist0 += tl.histogram(b_idx, 256, mask=active)

        tot = tl.sum(hist0, axis=0)
        if tot <= k_take_i32:
            tl.store(out_nv_ptr + out_row, tot)
            if tot == 0:
                return
            cur = tl.zeros((), dtype=tl.int32)
            for n0 in range(0, n_lim, BLOCK_N):
                offs_n = n0 + tl.arange(0, BLOCK_N)
                n_mask = offs_n < n_lim
                x = tl.load(row_s_ptr + offs_n * s_sn, mask=n_mask, other=-float("inf"))
                x = x + 0.0
                u = x.to(tl.uint32, bitcast=True)
                valid = n_mask & (u <= max_valid_u32)
                n_v = tl.sum(valid.to(tl.int32), axis=0)
                if n_v > 0:
                    pos = cur + tl.cumsum(valid.to(tl.int32), axis=0) - 1
                    val = offs_n.to(tl.int16) if BLK_IS_U16 else offs_n.to(tl.int32)
                    tl.store(row_o_ptr + pos * o_sk, val, mask=valid)
                    cur = cur + n_v
            return

        le0 = tl.cumsum(hist0, axis=0)
        gt0 = tot - le0
        ge0 = gt0 + hist0
        is_s0 = (gt0 < k_take_i32) & (ge0 >= k_take_i32)
        b_star = tl.sum(tl.where(is_s0, bins, 0), axis=0)
        gt_star = tl.sum(tl.where(is_s0, gt0, 0), axis=0)
        cnt_star = tl.sum(tl.where(is_s0, hist0, 0), axis=0)
        rem = k_take_i32 - gt_star

        tl.store(out_nv_ptr + out_row, k_take_i32)

        in_fine = (b_star >= 1) & (b_star <= 248)
        if (rem == cnt_star) | (in_fine & (cnt_star <= CAND_CAP)):
            row_cv_ptr = cand_val_ptr + row * c_sq
            row_ci_ptr = cand_idx_ptr + row * c_sq
            gt_cur = tl.zeros((), dtype=tl.int32)
            c_cur = tl.zeros((), dtype=tl.int32)
            emit_all_star = rem == cnt_star
            q_star = (b_star + (LO_Q - 1)).to(tl.uint32)
            mask_20 = tl.full((), 0xFFFFF, dtype=tl.uint32)

            for n0 in range(0, n_lim, BLOCK_N):
                offs_n = n0 + tl.arange(0, BLOCK_N)
                n_mask = offs_n < n_lim
                x = tl.load(
                    row_s_ptr + offs_n * s_sn,
                    mask=n_mask,
                    other=-float("inf"),
                    eviction_policy="evict_first",
                )
                x = x + 0.0
                u = x.to(tl.uint32, bitcast=True)
                valid = n_mask & (u <= max_valid_u32)

                if in_fine:
                    q11_u = u >> 20
                    is_gt = valid & (q11_u >= q_star if emit_all_star else (q11_u > q_star))
                    is_c = valid & (q11_u == q_star)
                else:
                    q11 = (u >> 20).to(tl.int32)
                    b_idx = tl.where(q11 < LO_Q, 0, tl.where(q11 >= HI_Q, 249, q11 - (LO_Q - 1)))
                    is_gt = valid & (b_idx >= b_star)
                    is_c = valid & (b_idx < 0)

                n_gt = tl.sum(is_gt.to(tl.int32), axis=0)
                if n_gt > 0:
                    pos_gt = gt_cur + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
                    val_gt = offs_n.to(tl.int16) if BLK_IS_U16 else offs_n.to(tl.int32)
                    tl.store(row_o_ptr + pos_gt * o_sk, val_gt, mask=is_gt)
                    gt_cur = gt_cur + n_gt

                if not emit_all_star:
                    n_c = tl.sum(is_c.to(tl.int32), axis=0)
                    if n_c > 0:
                        pos_c = c_cur + tl.cumsum(is_c.to(tl.int32), axis=0) - 1
                        tl.store(row_cv_ptr + pos_c, (u & mask_20).to(tl.int32), mask=is_c)
                        tl.store(row_ci_ptr + pos_c, offs_n.to(tl.int32), mask=is_c)
                        c_cur = c_cur + n_c

            if emit_all_star:
                return

            C_BLK: tl.constexpr = 512
            prefix20 = tl.zeros((), dtype=tl.uint32)
            c_gt_tot = tl.zeros((), dtype=tl.int32)
            c_rem = rem
            thresh20 = tl.zeros((), dtype=tl.uint32)
            ge_mode20 = tl.zeros((), dtype=tl.int32)
            eq_rem20 = tl.zeros((), dtype=tl.int32)
            c_done = tl.zeros((), dtype=tl.int32)

            for p in tl.static_range(0, 3):
                shift = 12 if p == 0 else (4 if p == 1 else 0)
                hi_shift = 20 if p == 0 else (12 if p == 1 else 4)
                dmask = mask_ff if p < 2 else tl.full((), 0xF, dtype=tl.uint32)
                if c_done == 0:
                    hc = tl.zeros((256,), dtype=tl.int32)
                    for c0 in range(0, cnt_star, C_BLK):
                        oc = c0 + tl.arange(0, C_BLK)
                        cm = oc < cnt_star
                        cv = tl.load(row_cv_ptr + oc, mask=cm, other=0).to(tl.uint32)
                        act = cm if p == 0 else (cm & ((cv >> hi_shift) == (prefix20 >> hi_shift)))
                        dg = ((cv >> shift) & dmask).to(tl.int32)
                        hc += tl.histogram(dg, 256, mask=act)
                    tc = tl.sum(hc, axis=0)
                    lec = tl.cumsum(hc, axis=0)
                    gtc = tc - lec
                    gec = gtc + hc
                    is_sc = (gtc < c_rem) & (gec >= c_rem)
                    bsc = tl.sum(tl.where(is_sc, bins, 0), axis=0)
                    gtsc = tl.sum(tl.where(is_sc, gtc, 0), axis=0)
                    cntsc = tl.sum(tl.where(is_sc, hc, 0), axis=0)
                    c_gt_tot = c_gt_tot + gtsc
                    c_rem = c_rem - gtsc
                    prefix20 = prefix20 | (bsc.to(tl.uint32) << shift)
                    if c_rem == cntsc:
                        thresh20 = prefix20
                        ge_mode20 = tl.full((), 1, dtype=tl.int32)
                        c_gt_tot = rem
                        eq_rem20 = tl.zeros((), dtype=tl.int32)
                        c_done = tl.full((), 1, dtype=tl.int32)
                    elif p == 2:
                        thresh20 = prefix20
                        eq_rem20 = c_rem
                        c_done = tl.full((), 1, dtype=tl.int32)

            o_gt_cur = gt_star
            o_eq_cur = gt_star + c_gt_tot
            eq_left = eq_rem20
            for c0 in range(0, cnt_star, C_BLK):
                oc = c0 + tl.arange(0, C_BLK)
                cm = oc < cnt_star
                cv = tl.load(row_cv_ptr + oc, mask=cm, other=0).to(tl.uint32)
                ci = tl.load(row_ci_ptr + oc, mask=cm, other=0)

                is_g = cm & tl.where(ge_mode20 != 0, cv >= thresh20, cv > thresh20)
                ng = tl.sum(is_g.to(tl.int32), axis=0)
                if ng > 0:
                    pg = o_gt_cur + tl.cumsum(is_g.to(tl.int32), axis=0) - 1
                    vg = ci.to(tl.int16) if BLK_IS_U16 else ci
                    tl.store(row_o_ptr + pg * o_sk, vg, mask=is_g)
                    o_gt_cur = o_gt_cur + ng

                if eq_left > 0:
                    is_e = cm & (cv == thresh20)
                    re = tl.cumsum(is_e.to(tl.int32), axis=0) - 1
                    te = is_e & (re < eq_left)
                    nt = tl.sum(te.to(tl.int32), axis=0)
                    if nt > 0:
                        ve = ci.to(tl.int16) if BLK_IS_U16 else ci
                        tl.store(row_o_ptr + (o_eq_cur + re) * o_sk, ve, mask=te)
                        o_eq_cur = o_eq_cur + nt
                        eq_left = eq_left - nt
            return

        prefix = tl.zeros((), dtype=tl.uint32)
        f_rem = k_take_i32
        f_gt = tl.zeros((), dtype=tl.int32)
        thresh = tl.zeros((), dtype=tl.uint32)
        ge_mode = tl.zeros((), dtype=tl.int32)
        eq_rem = tl.zeros((), dtype=tl.int32)
        done = tl.zeros((), dtype=tl.int32)
        for p in tl.static_range(0, 4):
            shift = 24 - 8 * p
            if done == 0:
                hf = tl.zeros((256,), dtype=tl.int32)
                for n0 in range(0, n_lim, BLOCK_N):
                    offs_n = n0 + tl.arange(0, BLOCK_N)
                    n_mask = offs_n < n_lim
                    x = tl.load(row_s_ptr + offs_n * s_sn, mask=n_mask, other=-float("inf"))
                    x = x + 0.0
                    u = x.to(tl.uint32, bitcast=True)
                    act = n_mask & (u <= max_valid_u32)
                    if p > 0:
                        hi_s = shift + 8
                        act = act & ((u >> hi_s) == (prefix >> hi_s))
                    dg = ((u >> shift) & mask_ff).to(tl.int32)
                    hf += tl.histogram(dg, 256, mask=act)
                tf = tl.sum(hf, axis=0)
                lef = tl.cumsum(hf, axis=0)
                gtf = tf - lef
                gef = gtf + hf
                is_sf = (gtf < f_rem) & (gef >= f_rem)
                bsf = tl.sum(tl.where(is_sf, bins, 0), axis=0)
                gtsf = tl.sum(tl.where(is_sf, gtf, 0), axis=0)
                cntsf = tl.sum(tl.where(is_sf, hf, 0), axis=0)
                f_gt = f_gt + gtsf
                f_rem = f_rem - gtsf
                prefix = prefix | (bsf.to(tl.uint32) << shift)
                if f_rem == cntsf:
                    thresh = prefix
                    ge_mode = tl.full((), 1, dtype=tl.int32)
                    f_gt = k_take_i32
                    eq_rem = tl.zeros((), dtype=tl.int32)
                    done = tl.full((), 1, dtype=tl.int32)
                elif p == 3:
                    thresh = prefix
                    eq_rem = f_rem
                    done = tl.full((), 1, dtype=tl.int32)

        gt_cur = tl.zeros((), dtype=tl.int32)
        eq_cur = f_gt
        eq_left = eq_rem
        for n0 in range(0, n_lim, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_mask = offs_n < n_lim
            x = tl.load(row_s_ptr + offs_n * s_sn, mask=n_mask, other=-float("inf"))
            x = x + 0.0
            u = x.to(tl.uint32, bitcast=True)
            valid = n_mask & (u <= max_valid_u32)

            is_gt = valid & tl.where(ge_mode != 0, u >= thresh, u > thresh)
            n_gt = tl.sum(is_gt.to(tl.int32), axis=0)
            if n_gt > 0:
                pos_gt = gt_cur + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
                val_gt = offs_n.to(tl.int16) if BLK_IS_U16 else offs_n.to(tl.int32)
                tl.store(row_o_ptr + pos_gt * o_sk, val_gt, mask=is_gt)
                gt_cur = gt_cur + n_gt

            if eq_left > 0:
                is_eq = valid & (u == thresh)
                rank_eq = tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
                take_eq = is_eq & (rank_eq < eq_left)
                n_take = tl.sum(take_eq.to(tl.int32), axis=0)
                if n_take > 0:
                    val_eq = offs_n.to(tl.int16) if BLK_IS_U16 else offs_n.to(tl.int32)
                    tl.store(row_o_ptr + (eq_cur + rank_eq) * o_sk, val_eq, mask=take_eq)
                    eq_cur = eq_cur + n_take
                    eq_left = eq_left - n_take

    @triton.jit
    def _gqa_delta_kernel(
        do_ptr,
        out_ptr,
        delta_ptr,
        S_q,
        B,
        H,
        do_sm,
        do_sb,
        do_sh,
        do_sd: tl.constexpr,
        o_sm,
        o_sb,
        o_sh,
        o_sd: tl.constexpr,
        dl_sb,
        dl_sm,
        dl_sh,
        VALUE_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        h_blk = tl.program_id(2).to(tl.int64)
        offs_h = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        offs_dv = tl.arange(0, BLOCK_DV)
        h_mask = offs_h < H
        dv_mask = offs_dv < VALUE_DIM
        mask = h_mask[:, None] & dv_mask[None, :]

        do = tl.load(
            do_ptr + q_idx * do_sm + b * do_sb + offs_h[:, None] * do_sh + offs_dv[None, :] * do_sd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        o = tl.load(
            out_ptr + q_idx * o_sm + b * o_sb + offs_h[:, None] * o_sh + offs_dv[None, :] * o_sd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        d = tl.sum(do * o, axis=1)
        tl.store(delta_ptr + b * dl_sb + q_idx * dl_sm + offs_h * dl_sh, d, mask=h_mask)

    @triton.jit
    def _gqa_fwd_v2_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        sel_ptr,
        n_valid_ptr,
        doc_start_ptr,
        tail_base_ptr,
        q_pos_ptr,
        out_ptr,
        lse_ptr,
        softmax_scale_log2,
        S_kv,
        q_sm,
        q_sb,
        q_sh,
        q_sd: tl.constexpr,
        k_ss,
        k_sb,
        k_sg,
        k_sd: tl.constexpr,
        v_ss,
        v_sb,
        v_sg,
        v_sd: tl.constexpr,
        sel_sb,
        sel_sm,
        sel_sk: tl.constexpr,
        nv_sb,
        nv_sm,
        ds_sb,
        ds_sm,
        tb_sb,
        tb_sm,
        qp_sb,
        qp_sm,
        o_sm,
        o_sb,
        o_sh,
        o_sd: tl.constexpr,
        l_sb,
        l_sm,
        l_sh,
        R: tl.constexpr,
        C: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        VALUE_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
        TAIL_N: tl.constexpr,
        MMA_ROWS: tl.constexpr,
        BLK_IS_U16: tl.constexpr,
        INPUT_PREC: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        g = tl.program_id(2).to(tl.int64)
        h0 = g * R
        LN2: tl.constexpr = 0.6931471805599453

        offs_r = tl.arange(0, MMA_ROWS)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        r_valid = offs_r < R
        d_mask = offs_d < HEAD_DIM
        dv_mask = offs_dv < VALUE_DIM

        n_blk = tl.load(n_valid_ptr + b * nv_sb + q_idx * nv_sm)
        d_start = tl.load(doc_start_ptr + b * ds_sb + q_idx * ds_sm)
        t_base = tl.load(tail_base_ptr + b * tb_sb + q_idx * tb_sm)
        qpos = tl.load(q_pos_ptr + b * qp_sb + q_idx * qp_sm)

        q = tl.load(
            query_ptr
            + q_idx * q_sm
            + b * q_sb
            + (h0 + offs_r)[:, None] * q_sh
            + offs_d[None, :] * q_sd,
            mask=r_valid[:, None] & d_mask[None, :],
            other=0.0,
        )

        m_i = tl.full((MMA_ROWS,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((MMA_ROWS,), dtype=tl.float32)
        acc = tl.zeros((MMA_ROWS, BLOCK_DV), dtype=tl.float32)

        if (t_base <= qpos) & (t_base >= 0) & (t_base < S_kv):
            offs_t = tl.arange(0, TAIL_N)
            t_tok = t_base + offs_t
            t_valid = (offs_t < C) & (t_tok < S_kv) & (t_tok <= qpos)
            t_tok64 = t_tok.to(tl.int64)
            k_t = tl.load(
                key_ptr + t_tok64[:, None] * k_ss + b * k_sb + g * k_sg + offs_d[None, :] * k_sd,
                mask=t_valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            s_t = (
                tl.dot(q, tl.trans(k_t), input_precision=INPUT_PREC, out_dtype=tl.float32)
                * softmax_scale_log2
            )
            s_t = tl.where(t_valid[None, :], s_t, -float("inf"))
            m_t = tl.max(s_t, axis=1)
            m_t_safe = tl.where(m_t > -float("inf"), m_t, 0.0)
            p_t = tl.where(t_valid[None, :], tl.math.exp2(s_t - m_t_safe[:, None]), 0.0)
            l_i = tl.sum(p_t, axis=1)
            m_i = m_t
            v_t = tl.load(
                value_ptr + t_tok64[:, None] * v_ss + b * v_sb + g * v_sg + offs_dv[None, :] * v_sd,
                mask=t_valid[:, None] & dv_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(p_t.to(v_t.dtype), v_t, input_precision=INPUT_PREC, out_dtype=tl.float32)

        offs_c = tl.arange(0, C)
        sel_row_ptr = sel_ptr + b * sel_sb + q_idx * sel_sm
        for b0 in range(0, n_blk, BLOCK_B):
            offs_b = b0 + tl.arange(0, BLOCK_B)
            b_mask = offs_b < n_blk
            blk_raw = tl.load(sel_row_ptr + offs_b * sel_sk, mask=b_mask, other=0)
            blk = (blk_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else blk_raw.to(tl.int32)
            tok_2d = d_start + blk[:, None] * C + offs_c[None, :]
            valid_2d = b_mask[:, None] & (tok_2d >= 0) & (tok_2d < S_kv) & (tok_2d <= qpos)
            tok = tl.reshape(tok_2d, (BLOCK_K,))
            valid = tl.reshape(valid_2d, (BLOCK_K,))
            tok64 = tok.to(tl.int64)

            k = tl.load(
                key_ptr + tok64[:, None] * k_ss + b * k_sb + g * k_sg + offs_d[None, :] * k_sd,
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            s = (
                tl.dot(q, tl.trans(k), input_precision=INPUT_PREC, out_dtype=tl.float32)
                * softmax_scale_log2
            )
            s = tl.where(valid[None, :], s, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_new_safe = tl.where(m_new > -float("inf"), m_new, 0.0)
            alpha = tl.where(m_i > -float("inf"), tl.math.exp2(m_i - m_new_safe), 0.0)
            p = tl.where(valid[None, :], tl.math.exp2(s - m_new_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            m_i = m_new

            v = tl.load(
                value_ptr + tok64[:, None] * v_ss + b * v_sb + g * v_sg + offs_dv[None, :] * v_sd,
                mask=valid[:, None] & dv_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(
                p.to(v.dtype), v, acc=acc, input_precision=INPUT_PREC, out_dtype=tl.float32
            )

        has_valid = l_i > 0.0
        denom = tl.where(has_valid, l_i, 1.0)
        out = tl.where(has_valid[:, None], acc / denom[:, None], 0.0)
        # Store +inf on empty rows so backward exp(s - lse) evaluates cleanly to 0.0.
        lse = tl.where(has_valid, m_i * LN2 + tl.log(denom), float("inf"))

        tl.store(
            out_ptr
            + q_idx * o_sm
            + b * o_sb
            + (h0 + offs_r)[:, None] * o_sh
            + offs_dv[None, :] * o_sd,
            out.to(out_ptr.dtype.element_ty),
            mask=r_valid[:, None] & dv_mask[None, :],
        )
        tl.store(lse_ptr + b * l_sb + q_idx * l_sm + (h0 + offs_r) * l_sh, lse, mask=r_valid)

    @triton.jit
    def _gqa_bwd_v2_atomic_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        sel_ptr,
        n_valid_ptr,
        doc_start_ptr,
        tail_base_ptr,
        q_pos_ptr,
        do_ptr,
        delta_ptr,
        lse_ptr,
        gq_ptr,
        gk_ptr,
        gv_ptr,
        softmax_scale,
        softmax_scale_log2,
        S_kv,
        q_sm,
        q_sb,
        q_sh,
        q_sd: tl.constexpr,
        k_ss,
        k_sb,
        k_sg,
        k_sd: tl.constexpr,
        v_ss,
        v_sb,
        v_sg,
        v_sd: tl.constexpr,
        sel_sb,
        sel_sm,
        sel_sk: tl.constexpr,
        nv_sb,
        nv_sm,
        ds_sb,
        ds_sm,
        tb_sb,
        tb_sm,
        qp_sb,
        qp_sm,
        do_sm,
        do_sb,
        do_sh,
        do_sd: tl.constexpr,
        dl_sb,
        dl_sm,
        dl_sh,
        l_sb,
        l_sm,
        l_sh,
        gq_sm,
        gq_sb,
        gq_sh,
        gq_sd: tl.constexpr,
        gk_ss,
        gk_sb,
        gk_sg,
        gk_sd: tl.constexpr,
        gv_ss,
        gv_sb,
        gv_sg,
        gv_sd: tl.constexpr,
        R: tl.constexpr,
        C: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        VALUE_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
        TAIL_N: tl.constexpr,
        MMA_ROWS: tl.constexpr,
        BLK_IS_U16: tl.constexpr,
        INPUT_PREC: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        g = tl.program_id(2).to(tl.int64)
        h0 = g * R
        LOG2E: tl.constexpr = 1.4426950408889634

        offs_r = tl.arange(0, MMA_ROWS)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        r_valid = offs_r < R
        d_mask = offs_d < HEAD_DIM
        dv_mask = offs_dv < VALUE_DIM
        rd_mask = r_valid[:, None] & d_mask[None, :]
        rdv_mask = r_valid[:, None] & dv_mask[None, :]

        n_blk = tl.load(n_valid_ptr + b * nv_sb + q_idx * nv_sm)
        d_start = tl.load(doc_start_ptr + b * ds_sb + q_idx * ds_sm)
        t_base = tl.load(tail_base_ptr + b * tb_sb + q_idx * tb_sm)
        qpos = tl.load(q_pos_ptr + b * qp_sb + q_idx * qp_sm)

        q = tl.load(
            query_ptr
            + q_idx * q_sm
            + b * q_sb
            + (h0 + offs_r)[:, None] * q_sh
            + offs_d[None, :] * q_sd,
            mask=rd_mask,
            other=0.0,
        )
        do = tl.load(
            do_ptr
            + q_idx * do_sm
            + b * do_sb
            + (h0 + offs_r)[:, None] * do_sh
            + offs_dv[None, :] * do_sd,
            mask=rdv_mask,
            other=0.0,
        )
        lse = (
            tl.load(
                lse_ptr + b * l_sb + q_idx * l_sm + (h0 + offs_r) * l_sh,
                mask=r_valid,
                other=float("inf"),
            )
            * LOG2E
        )
        delta = tl.load(
            delta_ptr + b * dl_sb + q_idx * dl_sm + (h0 + offs_r) * dl_sh, mask=r_valid, other=0.0
        )

        dq = tl.zeros((MMA_ROWS, BLOCK_D), dtype=tl.float32)

        if (t_base <= qpos) & (t_base >= 0) & (t_base < S_kv):
            offs_t = tl.arange(0, TAIL_N)
            t_tok = t_base + offs_t
            t_valid = (offs_t < C) & (t_tok < S_kv) & (t_tok <= qpos)
            t_tok64 = t_tok.to(tl.int64)
            k_t = tl.load(
                key_ptr + t_tok64[:, None] * k_ss + b * k_sb + g * k_sg + offs_d[None, :] * k_sd,
                mask=t_valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            v_t = tl.load(
                value_ptr + t_tok64[:, None] * v_ss + b * v_sb + g * v_sg + offs_dv[None, :] * v_sd,
                mask=t_valid[:, None] & dv_mask[None, :],
                other=0.0,
            )
            s_t = (
                tl.dot(q, tl.trans(k_t), input_precision=INPUT_PREC, out_dtype=tl.float32)
                * softmax_scale_log2
            )
            p_t = tl.where(
                r_valid[:, None] & t_valid[None, :], tl.math.exp2(s_t - lse[:, None]), 0.0
            )
            dp_t = tl.dot(do, tl.trans(v_t), input_precision=INPUT_PREC, out_dtype=tl.float32)
            ds_t = tl.where(
                r_valid[:, None] & t_valid[None, :],
                p_t * (dp_t - delta[:, None]) * softmax_scale,
                0.0,
            )
            dq = tl.dot(
                ds_t.to(k_t.dtype), k_t, acc=dq, input_precision=INPUT_PREC, out_dtype=tl.float32
            )
            dv_t = tl.dot(
                tl.trans(p_t).to(do.dtype), do, input_precision=INPUT_PREC, out_dtype=tl.float32
            )
            dk_t = tl.dot(
                tl.trans(ds_t).to(q.dtype), q, input_precision=INPUT_PREC, out_dtype=tl.float32
            )
            tl.atomic_add(
                gv_ptr
                + t_tok64[:, None] * gv_ss
                + b * gv_sb
                + g * gv_sg
                + offs_dv[None, :] * gv_sd,
                dv_t,
                mask=t_valid[:, None] & dv_mask[None, :],
                sem="relaxed",
            )
            tl.atomic_add(
                gk_ptr + t_tok64[:, None] * gk_ss + b * gk_sb + g * gk_sg + offs_d[None, :] * gk_sd,
                dk_t,
                mask=t_valid[:, None] & d_mask[None, :],
                sem="relaxed",
            )

        offs_c = tl.arange(0, C)
        sel_row_ptr = sel_ptr + b * sel_sb + q_idx * sel_sm
        for b0 in range(0, n_blk, BLOCK_B):
            offs_b = b0 + tl.arange(0, BLOCK_B)
            b_mask = offs_b < n_blk
            blk_raw = tl.load(sel_row_ptr + offs_b * sel_sk, mask=b_mask, other=0)
            blk = (blk_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else blk_raw.to(tl.int32)
            tok_2d = d_start + blk[:, None] * C + offs_c[None, :]
            valid_2d = b_mask[:, None] & (tok_2d >= 0) & (tok_2d < S_kv) & (tok_2d <= qpos)
            tok = tl.reshape(tok_2d, (BLOCK_K,))
            valid = tl.reshape(valid_2d, (BLOCK_K,))
            tok64 = tok.to(tl.int64)

            k = tl.load(
                key_ptr + tok64[:, None] * k_ss + b * k_sb + g * k_sg + offs_d[None, :] * k_sd,
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            v = tl.load(
                value_ptr + tok64[:, None] * v_ss + b * v_sb + g * v_sg + offs_dv[None, :] * v_sd,
                mask=valid[:, None] & dv_mask[None, :],
                other=0.0,
            )
            s = (
                tl.dot(q, tl.trans(k), input_precision=INPUT_PREC, out_dtype=tl.float32)
                * softmax_scale_log2
            )
            p = tl.where(r_valid[:, None] & valid[None, :], tl.math.exp2(s - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PREC, out_dtype=tl.float32)
            ds = tl.where(
                r_valid[:, None] & valid[None, :], p * (dp - delta[:, None]) * softmax_scale, 0.0
            )
            dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PREC, out_dtype=tl.float32)
            dv_blk = tl.dot(
                tl.trans(p).to(do.dtype), do, input_precision=INPUT_PREC, out_dtype=tl.float32
            )
            dk_blk = tl.dot(
                tl.trans(ds).to(q.dtype), q, input_precision=INPUT_PREC, out_dtype=tl.float32
            )
            tl.atomic_add(
                gv_ptr + tok64[:, None] * gv_ss + b * gv_sb + g * gv_sg + offs_dv[None, :] * gv_sd,
                dv_blk,
                mask=valid[:, None] & dv_mask[None, :],
                sem="relaxed",
            )
            tl.atomic_add(
                gk_ptr + tok64[:, None] * gk_ss + b * gk_sb + g * gk_sg + offs_d[None, :] * gk_sd,
                dk_blk,
                mask=valid[:, None] & d_mask[None, :],
                sem="relaxed",
            )

        tl.store(
            gq_ptr
            + q_idx * gq_sm
            + b * gq_sb
            + (h0 + offs_r)[:, None] * gq_sh
            + offs_d[None, :] * gq_sd,
            dq.to(gq_ptr.dtype.element_ty),
            mask=rd_mask,
        )

    @triton.jit
    def _gqa_bwd_dq_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        sel_ptr,
        n_valid_ptr,
        doc_start_ptr,
        tail_base_ptr,
        q_pos_ptr,
        do_ptr,
        delta_ptr,
        lse_ptr,
        gq_ptr,
        gk_ptr,
        gv_ptr,
        softmax_scale,
        softmax_scale_log2,
        S_kv,
        q_sm,
        q_sb,
        q_sh,
        q_sd: tl.constexpr,
        k_ss,
        k_sb,
        k_sg,
        k_sd: tl.constexpr,
        v_ss,
        v_sb,
        v_sg,
        v_sd: tl.constexpr,
        sel_sb,
        sel_sm,
        sel_sk: tl.constexpr,
        nv_sb,
        nv_sm,
        ds_sb,
        ds_sm,
        tb_sb,
        tb_sm,
        qp_sb,
        qp_sm,
        do_sm,
        do_sb,
        do_sh,
        do_sd: tl.constexpr,
        dl_sb,
        dl_sm,
        dl_sh,
        l_sb,
        l_sm,
        l_sh,
        gq_sm,
        gq_sb,
        gq_sh,
        gq_sd: tl.constexpr,
        gk_ss,
        gk_sb,
        gk_sg,
        gk_sd: tl.constexpr,
        gv_ss,
        gv_sb,
        gv_sg,
        gv_sd: tl.constexpr,
        R: tl.constexpr,
        C: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        VALUE_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
        TAIL_N: tl.constexpr,
        MMA_ROWS: tl.constexpr,
        BLK_IS_U16: tl.constexpr,
        INPUT_PREC: tl.constexpr,
        WRITE_TAIL_DKV: tl.constexpr = True,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        g = tl.program_id(2).to(tl.int64)
        h0 = g * R
        LOG2E: tl.constexpr = 1.4426950408889634

        offs_r = tl.arange(0, MMA_ROWS)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        r_valid = offs_r < R
        d_mask = offs_d < HEAD_DIM
        dv_mask = offs_dv < VALUE_DIM
        rd_mask = r_valid[:, None] & d_mask[None, :]
        rdv_mask = r_valid[:, None] & dv_mask[None, :]

        n_blk = tl.load(n_valid_ptr + b * nv_sb + q_idx * nv_sm)
        d_start = tl.load(doc_start_ptr + b * ds_sb + q_idx * ds_sm)
        t_base = tl.load(tail_base_ptr + b * tb_sb + q_idx * tb_sm)
        qpos = tl.load(q_pos_ptr + b * qp_sb + q_idx * qp_sm)

        q = tl.load(
            query_ptr
            + q_idx * q_sm
            + b * q_sb
            + (h0 + offs_r)[:, None] * q_sh
            + offs_d[None, :] * q_sd,
            mask=rd_mask,
            other=0.0,
        )
        do = tl.load(
            do_ptr
            + q_idx * do_sm
            + b * do_sb
            + (h0 + offs_r)[:, None] * do_sh
            + offs_dv[None, :] * do_sd,
            mask=rdv_mask,
            other=0.0,
        )
        lse = (
            tl.load(
                lse_ptr + b * l_sb + q_idx * l_sm + (h0 + offs_r) * l_sh,
                mask=r_valid,
                other=float("inf"),
            )
            * LOG2E
        )
        delta = tl.load(
            delta_ptr + b * dl_sb + q_idx * dl_sm + (h0 + offs_r) * dl_sh, mask=r_valid, other=0.0
        )

        dq = tl.zeros((MMA_ROWS, BLOCK_D), dtype=tl.float32)

        if (t_base <= qpos) & (t_base >= 0) & (t_base < S_kv):
            offs_t = tl.arange(0, TAIL_N)
            t_tok = t_base + offs_t
            t_valid = (offs_t < C) & (t_tok < S_kv) & (t_tok <= qpos)
            t_tok64 = t_tok.to(tl.int64)
            k_t = tl.load(
                key_ptr + t_tok64[:, None] * k_ss + b * k_sb + g * k_sg + offs_d[None, :] * k_sd,
                mask=t_valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            v_t = tl.load(
                value_ptr + t_tok64[:, None] * v_ss + b * v_sb + g * v_sg + offs_dv[None, :] * v_sd,
                mask=t_valid[:, None] & dv_mask[None, :],
                other=0.0,
            )
            s_t = (
                tl.dot(q, tl.trans(k_t), input_precision=INPUT_PREC, out_dtype=tl.float32)
                * softmax_scale_log2
            )
            p_t = tl.where(
                r_valid[:, None] & t_valid[None, :], tl.math.exp2(s_t - lse[:, None]), 0.0
            )
            dp_t = tl.dot(do, tl.trans(v_t), input_precision=INPUT_PREC, out_dtype=tl.float32)
            ds_t = tl.where(
                r_valid[:, None] & t_valid[None, :],
                p_t * (dp_t - delta[:, None]) * softmax_scale,
                0.0,
            )
            dq = tl.dot(
                ds_t.to(k_t.dtype), k_t, acc=dq, input_precision=INPUT_PREC, out_dtype=tl.float32
            )
            if WRITE_TAIL_DKV:
                dv_t = tl.dot(
                    tl.trans(p_t).to(do.dtype), do, input_precision=INPUT_PREC, out_dtype=tl.float32
                )
                dk_t = tl.dot(
                    tl.trans(ds_t).to(q.dtype), q, input_precision=INPUT_PREC, out_dtype=tl.float32
                )
                tl.atomic_add(
                    gv_ptr
                    + t_tok64[:, None] * gv_ss
                    + b * gv_sb
                    + g * gv_sg
                    + offs_dv[None, :] * gv_sd,
                    dv_t,
                    mask=t_valid[:, None] & dv_mask[None, :],
                    sem="relaxed",
                )
                tl.atomic_add(
                    gk_ptr
                    + t_tok64[:, None] * gk_ss
                    + b * gk_sb
                    + g * gk_sg
                    + offs_d[None, :] * gk_sd,
                    dk_t,
                    mask=t_valid[:, None] & d_mask[None, :],
                    sem="relaxed",
                )

        offs_c = tl.arange(0, C)
        sel_row_ptr = sel_ptr + b * sel_sb + q_idx * sel_sm
        for b0 in range(0, n_blk, BLOCK_B):
            offs_b = b0 + tl.arange(0, BLOCK_B)
            b_mask = offs_b < n_blk
            blk_raw = tl.load(sel_row_ptr + offs_b * sel_sk, mask=b_mask, other=0)
            blk = (blk_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else blk_raw.to(tl.int32)
            tok_2d = d_start + blk[:, None] * C + offs_c[None, :]
            valid_2d = b_mask[:, None] & (tok_2d >= 0) & (tok_2d < S_kv) & (tok_2d <= qpos)
            tok = tl.reshape(tok_2d, (BLOCK_K,))
            valid = tl.reshape(valid_2d, (BLOCK_K,))
            tok64 = tok.to(tl.int64)

            k = tl.load(
                key_ptr + tok64[:, None] * k_ss + b * k_sb + g * k_sg + offs_d[None, :] * k_sd,
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            s = (
                tl.dot(q, tl.trans(k), input_precision=INPUT_PREC, out_dtype=tl.float32)
                * softmax_scale_log2
            )
            p = tl.where(r_valid[:, None] & valid[None, :], tl.math.exp2(s - lse[:, None]), 0.0)
            v = tl.load(
                value_ptr + tok64[:, None] * v_ss + b * v_sb + g * v_sg + offs_dv[None, :] * v_sd,
                mask=valid[:, None] & dv_mask[None, :],
                other=0.0,
            )
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PREC, out_dtype=tl.float32)
            ds = tl.where(
                r_valid[:, None] & valid[None, :], p * (dp - delta[:, None]) * softmax_scale, 0.0
            )
            dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PREC, out_dtype=tl.float32)

        tl.store(
            gq_ptr
            + q_idx * gq_sm
            + b * gq_sb
            + (h0 + offs_r)[:, None] * gq_sh
            + offs_d[None, :] * gq_sd,
            dq.to(gq_ptr.dtype.element_ty),
            mask=rd_mask,
        )

    @triton.jit
    def _gqa_bwd_dkv_superblk_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        do_ptr,
        delta_ptr,
        lse_ptr,
        q_pos_ptr,
        task_sb_ptr,
        task_start_ptr,
        task_end_ptr,
        csr_q_ptr,
        csr_mask_ptr,
        gk_ptr,
        gv_ptr,
        softmax_scale,
        softmax_scale_log2,
        S_kv,
        b_idx,
        q_w0,
        q_sm,
        q_sb,
        q_sh,
        q_sd: tl.constexpr,
        k_ss,
        k_sb_s,
        k_sg,
        k_sd: tl.constexpr,
        v_ss,
        v_sb_s,
        v_sg,
        v_sd: tl.constexpr,
        do_sm,
        do_sb,
        do_sh,
        do_sd: tl.constexpr,
        dl_sb,
        dl_sm,
        dl_sh,
        l_sb,
        l_sm,
        l_sh,
        qp_sb,
        qp_sm,
        gk_ss,
        gk_sb,
        gk_sg,
        gk_sd: tl.constexpr,
        gv_ss,
        gv_sb,
        gv_sg,
        gv_sd: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        C: tl.constexpr,
        SB_TOKENS: tl.constexpr,
        BQ: tl.constexpr,
        M_ROWS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        VALUE_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        INPUT_PREC: tl.constexpr,
        USE_ATOMIC: tl.constexpr = True,
        ACCUMULATE_INTO_OUT: tl.constexpr = False,
    ):
        task_id = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        b64 = tl.cast(b_idx, tl.int64)
        h0 = g * R
        LOG2E: tl.constexpr = 1.4426950408889634

        sb_start = tl.load(task_sb_ptr + task_id)
        t_start = tl.load(task_start_ptr + task_id)
        t_end = tl.load(task_end_ptr + task_id)

        offs_k = tl.arange(0, SB_TOKENS)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        d_mask = offs_d < HEAD_DIM
        dv_mask = offs_dv < VALUE_DIM

        tok_k = sb_start + offs_k
        k_in_bounds = (tok_k >= 0) & (tok_k < S_kv)
        tok_k64 = tok_k.to(tl.int64)
        sub_bit_of_k = (1 << (offs_k // C)).to(tl.int32)

        k_sb = tl.load(
            key_ptr + tok_k64[:, None] * k_ss + b64 * k_sb_s + g * k_sg + offs_d[None, :] * k_sd,
            mask=k_in_bounds[:, None] & d_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        v_sb = tl.load(
            value_ptr + tok_k64[:, None] * v_ss + b64 * v_sb_s + g * v_sg + offs_dv[None, :] * v_sd,
            mask=k_in_bounds[:, None] & dv_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )

        dk_acc = tl.zeros((SB_TOKENS, BLOCK_D), dtype=tl.float32)
        dv_acc = tl.zeros((SB_TOKENS, BLOCK_DV), dtype=tl.float32)
        used_k = tl.zeros((SB_TOKENS,), dtype=tl.int32)

        offs_m = tl.arange(0, M_ROWS)
        iq = offs_m // R_PAD
        ir = offs_m % R_PAD
        r_ok = ir < R

        for e0 in range(t_start, t_end, BQ):
            e_idx = e0 + iq
            e_in_range = e_idx < t_end
            m_valid = e_in_range & r_ok

            q_loc = tl.load(
                csr_q_ptr + e_idx, mask=e_in_range, other=0, eviction_policy="evict_first"
            )
            q_glob = q_w0 + q_loc
            q_glob64 = q_glob.to(tl.int64)

            q_tile = tl.load(
                query_ptr
                + q_glob64[:, None] * q_sm
                + b64 * q_sb
                + (h0 + ir)[:, None] * q_sh
                + offs_d[None, :] * q_sd,
                mask=m_valid[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            s = (
                tl.dot(q_tile, tl.trans(k_sb), input_precision=INPUT_PREC, out_dtype=tl.float32)
                * softmax_scale_log2
            )
            lse_m = (
                tl.load(
                    lse_ptr + b64 * l_sb + q_glob64 * l_sm + (h0 + ir) * l_sh,
                    mask=m_valid,
                    other=float("inf"),
                    eviction_policy="evict_first",
                )
                * LOG2E
            )
            smask = tl.load(
                csr_mask_ptr + e_idx, mask=e_in_range, other=0, eviction_policy="evict_first"
            )
            qpos_m = tl.load(
                q_pos_ptr + b64 * qp_sb + q_glob64 * qp_sm,
                mask=m_valid,
                other=-1,
                eviction_policy="evict_first",
            )
            pair_valid = (
                m_valid[:, None]
                & k_in_bounds[None, :]
                & ((smask[:, None] & sub_bit_of_k[None, :]) != 0)
                & (tok_k[None, :] <= qpos_m[:, None])
            )
            used_k += tl.sum(pair_valid.to(tl.int32), axis=0)
            p = tl.where(pair_valid, tl.math.exp2(s - lse_m[:, None]), 0.0)

            do_tile = tl.load(
                do_ptr
                + q_glob64[:, None] * do_sm
                + b64 * do_sb
                + (h0 + ir)[:, None] * do_sh
                + offs_dv[None, :] * do_sd,
                mask=m_valid[:, None] & dv_mask[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            dp = tl.dot(do_tile, tl.trans(v_sb), input_precision=INPUT_PREC, out_dtype=tl.float32)
            delta_m = tl.load(
                delta_ptr + b64 * dl_sb + q_glob64 * dl_sm + (h0 + ir) * dl_sh,
                mask=m_valid,
                other=0.0,
                eviction_policy="evict_first",
            )
            ds = tl.where(p != 0.0, p * (dp - delta_m[:, None]) * softmax_scale, 0.0).to(
                q_tile.dtype
            )
            p_cast = p.to(do_tile.dtype)

            dv_acc = tl.dot(
                tl.trans(p_cast),
                do_tile,
                acc=dv_acc,
                input_precision=INPUT_PREC,
                out_dtype=tl.float32,
            )
            dk_acc = tl.dot(
                tl.trans(ds), q_tile, acc=dk_acc, input_precision=INPUT_PREC, out_dtype=tl.float32
            )

        w_mask = k_in_bounds & (used_k > 0)
        gv_ptrs = (
            gv_ptr + tok_k64[:, None] * gv_ss + b64 * gv_sb + g * gv_sg + offs_dv[None, :] * gv_sd
        )
        gk_ptrs = (
            gk_ptr + tok_k64[:, None] * gk_ss + b64 * gk_sb + g * gk_sg + offs_d[None, :] * gk_sd
        )
        if USE_ATOMIC:
            tl.atomic_add(gv_ptrs, dv_acc, mask=w_mask[:, None] & dv_mask[None, :], sem="relaxed")
            tl.atomic_add(gk_ptrs, dk_acc, mask=w_mask[:, None] & d_mask[None, :], sem="relaxed")
        else:
            if ACCUMULATE_INTO_OUT:
                dv_acc = dv_acc + tl.load(
                    gv_ptrs, mask=w_mask[:, None] & dv_mask[None, :], other=0.0
                )
                dk_acc = dk_acc + tl.load(
                    gk_ptrs, mask=w_mask[:, None] & d_mask[None, :], other=0.0
                )
            tl.store(gv_ptrs, dv_acc, mask=w_mask[:, None] & dv_mask[None, :])
            tl.store(gk_ptrs, dk_acc, mask=w_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _seg_or_combine(mask_a, flag_a, mask_b, flag_b):
        """Associative segmented prefix-OR for merging consecutive blocks in the same superblock."""
        return tl.where(flag_b != 0, mask_b, mask_a | mask_b), flag_a | flag_b

    @triton.jit
    def _csr_hist_kernel(
        sel_ptr,
        nv_ptr,
        ds_ptr,
        sb_counts_ptr,
        q_w0,
        w_q,
        b_idx,
        S_kv,
        N_SB,
        sel_sb,
        sel_sm,
        sel_sk: tl.constexpr,
        nv_sb,
        nv_sm,
        ds_sb,
        ds_sm,
        C: tl.constexpr,
        SB_TOKENS: tl.constexpr,
        K_PAD: tl.constexpr,
        BLK_IS_U16: tl.constexpr,
    ):
        q_loc = tl.program_id(0).to(tl.int64)
        if q_loc >= w_q:
            return
        q_glob = q_w0 + q_loc
        b64 = tl.cast(b_idx, tl.int64)
        nv = tl.load(nv_ptr + b64 * nv_sb + q_glob * nv_sm)
        if nv <= 0:
            return
        ds = tl.load(ds_ptr + b64 * ds_sb + q_glob * ds_sm)
        row_ptr = sel_ptr + b64 * sel_sb + q_glob * sel_sm

        offs = tl.arange(0, K_PAD)
        valid = offs < nv
        blk_raw = tl.load(row_ptr + offs * sel_sk, mask=valid, other=0)
        blk = (blk_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else blk_raw.to(tl.int32)
        tok0 = ds + blk * C
        tok_ok = valid & (tok0 >= 0) & (tok0 < S_kv)
        sb = tl.where(tok_ok, tok0 // SB_TOKENS, -1)

        next_offs = offs + 1
        next_valid = next_offs < nv
        next_raw = tl.load(row_ptr + next_offs * sel_sk, mask=next_valid, other=0)
        next_blk = (next_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else next_raw.to(tl.int32)
        next_tok0 = ds + next_blk * C
        next_ok = next_valid & (next_tok0 >= 0) & (next_tok0 < S_kv)
        next_sb = tl.where(next_ok, next_tok0 // SB_TOKENS, -2)

        is_end = tok_ok & (sb != next_sb) & (sb >= 0) & (sb < N_SB)
        tl.atomic_add(sb_counts_ptr + sb, 1, mask=is_end, sem="relaxed")

    @triton.jit
    def _csr_scatter_kernel(
        sel_ptr,
        nv_ptr,
        ds_ptr,
        sb_write_ptr,
        csr_q_ptr,
        csr_mask_ptr,
        q_w0,
        w_q,
        b_idx,
        S_kv,
        N_SB,
        sel_sb,
        sel_sm,
        sel_sk: tl.constexpr,
        nv_sb,
        nv_sm,
        ds_sb,
        ds_sm,
        C: tl.constexpr,
        SB_TOKENS: tl.constexpr,
        K_PAD: tl.constexpr,
        BLK_IS_U16: tl.constexpr,
    ):
        q_loc = tl.program_id(0).to(tl.int64)
        if q_loc >= w_q:
            return
        q_glob = q_w0 + q_loc
        b64 = tl.cast(b_idx, tl.int64)
        nv = tl.load(nv_ptr + b64 * nv_sb + q_glob * nv_sm)
        if nv <= 0:
            return
        ds = tl.load(ds_ptr + b64 * ds_sb + q_glob * ds_sm)
        row_ptr = sel_ptr + b64 * sel_sb + q_glob * sel_sm

        offs = tl.arange(0, K_PAD)
        valid = offs < nv
        blk_raw = tl.load(row_ptr + offs * sel_sk, mask=valid, other=0)
        blk = (blk_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else blk_raw.to(tl.int32)
        tok0 = ds + blk * C
        tok_ok = valid & (tok0 >= 0) & (tok0 < S_kv)
        sb = tl.where(tok_ok, tok0 // SB_TOKENS, -1)
        sub_bit = tl.where(tok_ok, (1 << ((tok0 % SB_TOKENS) // C)).to(tl.int32), 0)

        prev_offs = tl.maximum(offs - 1, 0)
        prev_valid = (offs > 0) & valid
        prev_raw = tl.load(row_ptr + prev_offs * sel_sk, mask=prev_valid, other=0)
        prev_blk = (prev_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else prev_raw.to(tl.int32)
        prev_tok0 = ds + prev_blk * C
        prev_ok = prev_valid & (prev_tok0 >= 0) & (prev_tok0 < S_kv)
        prev_sb = tl.where(prev_ok, prev_tok0 // SB_TOKENS, -2)
        seg_start = ((offs == 0) | (sb != prev_sb)).to(tl.int32)

        merged_mask, _ = tl.associative_scan(
            (sub_bit, seg_start), axis=0, combine_fn=_seg_or_combine
        )

        next_offs = offs + 1
        next_valid = next_offs < nv
        next_raw = tl.load(row_ptr + next_offs * sel_sk, mask=next_valid, other=0)
        next_blk = (next_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else next_raw.to(tl.int32)
        next_tok0 = ds + next_blk * C
        next_ok = next_valid & (next_tok0 >= 0) & (next_tok0 < S_kv)
        next_sb = tl.where(next_ok, next_tok0 // SB_TOKENS, -2)

        is_end = tok_ok & (sb != next_sb) & (sb >= 0) & (sb < N_SB)
        pos = tl.atomic_add(sb_write_ptr + sb, 1, mask=is_end, sem="relaxed")
        tl.store(csr_q_ptr + pos, q_loc.to(tl.int32), mask=is_end)
        tl.store(csr_mask_ptr + pos, merged_mask, mask=is_end)

    @triton.jit
    def _csr_build_tasks_kernel(
        sb_counts_ptr,
        sb_offsets_ptr,
        task_offsets_ptr,
        task_sb_ptr,
        task_start_ptr,
        task_end_ptr,
        N_SB,
        SB_TOKENS: tl.constexpr,
        CHUNK_Q: tl.constexpr,
        BLOCK_SB: tl.constexpr,
    ):
        pid = tl.program_id(0)
        sb_id = pid * BLOCK_SB + tl.arange(0, BLOCK_SB)
        mask = sb_id < N_SB
        cnt = tl.load(sb_counts_ptr + sb_id, mask=mask, other=0)
        off = tl.load(sb_offsets_ptr + sb_id, mask=mask, other=0)
        t_off = tl.load(task_offsets_ptr + sb_id, mask=mask, other=0)
        n_chk = (cnt + (CHUNK_Q - 1)) // CHUNK_Q

        has_1 = mask & (n_chk >= 1)
        tl.store(task_sb_ptr + t_off, sb_id * SB_TOKENS, mask=has_1)
        tl.store(task_start_ptr + t_off, off, mask=has_1)
        tl.store(task_end_ptr + t_off, tl.minimum(off + CHUNK_Q, off + cnt), mask=has_1)

        max_chk = tl.max(tl.where(mask, n_chk, 0), axis=0)
        for c in range(1, max_chk):
            has_c = mask & (c < n_chk)
            tc = t_off + c
            ts = off + c * CHUNK_Q
            te = tl.minimum(ts + CHUNK_Q, off + cnt)
            tl.store(task_sb_ptr + tc, sb_id * SB_TOKENS, mask=has_c)
            tl.store(task_start_ptr + tc, ts, mask=has_c)
            tl.store(task_end_ptr + tc, te, mask=has_c)

    @triton.jit
    def _gqa_bwd_dkv_superblk_fast_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        do_ptr,
        delta_ptr,
        lse_ptr,
        q_pos_ptr,
        task_sb_ptr,
        task_start_ptr,
        task_end_ptr,
        num_tasks_ptr,
        csr_q_ptr,
        csr_mask_ptr,
        gk_ptr,
        gv_ptr,
        softmax_scale,
        softmax_scale_log2,
        S_kv,
        b_idx,
        q_w0,
        q_sm,
        q_sb,
        q_sh,
        q_sd: tl.constexpr,
        k_ss,
        k_sb_s,
        k_sg,
        k_sd: tl.constexpr,
        v_ss,
        v_sb_s,
        v_sg,
        v_sd: tl.constexpr,
        do_sm,
        do_sb,
        do_sh,
        do_sd: tl.constexpr,
        dl_sb,
        dl_sm,
        dl_sh,
        l_sb,
        l_sm,
        l_sh,
        qp_sb,
        qp_sm,
        gk_ss,
        gk_sb,
        gk_sg,
        gk_sd: tl.constexpr,
        gv_ss,
        gv_sb,
        gv_sg,
        gv_sd: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        C: tl.constexpr,
        SB_TOKENS: tl.constexpr,
        BQ: tl.constexpr,
        M_ROWS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        VALUE_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        INPUT_PREC: tl.constexpr,
    ):
        task_id = tl.program_id(0).to(tl.int64)
        num_tasks = tl.load(num_tasks_ptr).to(tl.int64)
        if task_id >= num_tasks:
            return
        g = tl.program_id(1).to(tl.int64)
        b64 = tl.cast(b_idx, tl.int64)
        h0 = g * R
        LOG2E: tl.constexpr = 1.4426950408889634

        sb_start = tl.load(task_sb_ptr + task_id)
        t_start = tl.load(task_start_ptr + task_id)
        t_end = tl.load(task_end_ptr + task_id)

        offs_k = tl.arange(0, SB_TOKENS)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        d_mask = offs_d < HEAD_DIM
        dv_mask = offs_dv < VALUE_DIM

        tok_k = sb_start + offs_k
        k_in_bounds = (tok_k >= 0) & (tok_k < S_kv)
        tok_k64 = tok_k.to(tl.int64)
        sub_bit_of_k = (1 << (offs_k // C)).to(tl.int32)

        k_sb = tl.load(
            key_ptr + tok_k64[:, None] * k_ss + b64 * k_sb_s + g * k_sg + offs_d[None, :] * k_sd,
            mask=k_in_bounds[:, None] & d_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        v_sb = tl.load(
            value_ptr + tok_k64[:, None] * v_ss + b64 * v_sb_s + g * v_sg + offs_dv[None, :] * v_sd,
            mask=k_in_bounds[:, None] & dv_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )

        dk_acc = tl.zeros((SB_TOKENS, BLOCK_D), dtype=tl.float32)
        dv_acc = tl.zeros((SB_TOKENS, BLOCK_DV), dtype=tl.float32)

        offs_m = tl.arange(0, M_ROWS)
        iq = offs_m // R_PAD
        ir = offs_m % R_PAD
        r_ok = ir < R

        for e0 in range(t_start, t_end, BQ):
            e_idx = e0 + iq
            e_in_range = e_idx < t_end
            m_valid = e_in_range & r_ok

            q_loc = tl.load(
                csr_q_ptr + e_idx, mask=e_in_range, other=0, eviction_policy="evict_first"
            )
            q_glob = q_w0 + q_loc
            q_glob64 = q_glob.to(tl.int64)

            q_tile = tl.load(
                query_ptr
                + q_glob64[:, None] * q_sm
                + b64 * q_sb
                + (h0 + ir)[:, None] * q_sh
                + offs_d[None, :] * q_sd,
                mask=m_valid[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            s = (
                tl.dot(q_tile, tl.trans(k_sb), input_precision=INPUT_PREC, out_dtype=tl.float32)
                * softmax_scale_log2
            )
            lse_m = (
                tl.load(
                    lse_ptr + b64 * l_sb + q_glob64 * l_sm + (h0 + ir) * l_sh,
                    mask=m_valid,
                    other=float("inf"),
                    eviction_policy="evict_first",
                )
                * LOG2E
            )
            smask = tl.load(
                csr_mask_ptr + e_idx, mask=e_in_range, other=0, eviction_policy="evict_first"
            )
            qpos_m = tl.load(
                q_pos_ptr + b64 * qp_sb + q_glob64 * qp_sm,
                mask=m_valid,
                other=-1,
                eviction_policy="evict_first",
            )
            pair_valid = (
                m_valid[:, None]
                & k_in_bounds[None, :]
                & ((smask[:, None] & sub_bit_of_k[None, :]) != 0)
                & (tok_k[None, :] <= qpos_m[:, None])
            )
            p = tl.where(pair_valid, tl.math.exp2(s - lse_m[:, None]), 0.0)

            do_tile = tl.load(
                do_ptr
                + q_glob64[:, None] * do_sm
                + b64 * do_sb
                + (h0 + ir)[:, None] * do_sh
                + offs_dv[None, :] * do_sd,
                mask=m_valid[:, None] & dv_mask[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            dp = tl.dot(do_tile, tl.trans(v_sb), input_precision=INPUT_PREC, out_dtype=tl.float32)
            delta_m = tl.load(
                delta_ptr + b64 * dl_sb + q_glob64 * dl_sm + (h0 + ir) * dl_sh,
                mask=m_valid,
                other=0.0,
                eviction_policy="evict_first",
            )
            ds = tl.where(p != 0.0, p * (dp - delta_m[:, None]) * softmax_scale, 0.0).to(
                q_tile.dtype
            )
            p_cast = p.to(do_tile.dtype)

            dv_acc = tl.dot(
                tl.trans(p_cast),
                do_tile,
                acc=dv_acc,
                input_precision=INPUT_PREC,
                out_dtype=tl.float32,
            )
            dk_acc = tl.dot(
                tl.trans(ds), q_tile, acc=dk_acc, input_precision=INPUT_PREC, out_dtype=tl.float32
            )

        tl.atomic_add(
            gv_ptr + tok_k64[:, None] * gv_ss + b64 * gv_sb + g * gv_sg + offs_dv[None, :] * gv_sd,
            dv_acc,
            mask=k_in_bounds[:, None] & dv_mask[None, :],
            sem="relaxed",
        )
        tl.atomic_add(
            gk_ptr + tok_k64[:, None] * gk_ss + b64 * gk_sb + g * gk_sg + offs_d[None, :] * gk_sd,
            dk_acc,
            mask=k_in_bounds[:, None] & d_mask[None, :],
            sem="relaxed",
        )


def _run_indexer_scores(
    q_src: Tensor,
    keys: Tensor,
    vis_chunk: Tensor,
    bvalid_doc: Tensor,
    out_scores: Tensor,
    *,
    row_map: Tensor | None = None,
    skip_oob_store: bool = False,
) -> None:
    """Compute ``sum_h relu(q_h . k_block)`` scores with causal and validity masking.

    Note:
        ``q_src`` and ``keys`` are unconditionally cast to ``torch.bfloat16`` prior to the
        scoring matmul (both in the Triton kernel and the PyTorch fallback) so fp16/fp32 inputs
        follow the BF16 indexer precision contract.
    """
    nq = int(vis_chunk.shape[0])
    h_idx, dim = q_src.shape[1], q_src.shape[2]
    n_keys = keys.shape[0]
    q_bf16 = q_src if q_src.dtype == torch.bfloat16 else q_src.to(torch.bfloat16)
    k_bf16 = keys if keys.dtype == torch.bfloat16 else keys.to(torch.bfloat16)
    if HAVE_TRITON and q_src.is_cuda:
        vis_i32 = (
            vis_chunk
            if (vis_chunk.dtype == torch.int32 and vis_chunk.is_contiguous())
            else vis_chunk.to(torch.int32).contiguous()
        )
        bv_u8 = (
            bvalid_doc
            if (bvalid_doc.dtype == torch.uint8 and bvalid_doc.is_contiguous())
            else bvalid_doc.to(torch.uint8).contiguous()
        )
        has_rm = row_map is not None
        rm_arg = row_map if has_rm else vis_i32
        block_q = 64
        block_d = max(16, min(128, _next_pow2(dim)))
        d_tiles = (dim + block_d - 1) // block_d
        if d_tiles == 1:
            block_n = 128
            num_stages = 3
        else:
            block_n = 64
            num_stages = 2
        grid = (triton.cdiv(nq, block_q), triton.cdiv(n_keys, block_n))
        with torch.cuda.device(q_src.device):
            _qsa_indexer_score_kernel[grid](
                q_bf16,
                k_bf16,
                vis_i32,
                bv_u8,
                out_scores,
                rm_arg,
                nq,
                n_keys,
                q_bf16.stride(0),
                q_bf16.stride(1),
                q_bf16.stride(2),
                k_bf16.stride(0),
                k_bf16.stride(1),
                out_scores.stride(0),
                out_scores.stride(1),
                H_IDX=h_idx,
                HEAD_DIM=dim,
                BLOCK_Q=block_q,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                D_TILES=d_tiles,
                INPUT_PREC="tf32",
                HAS_ROW_MAP=has_rm,
                SKIP_OOB_STORE=bool(skip_oob_store),
                num_warps=4,
                num_stages=num_stages,
            )
        return
    q_c = q_bf16[row_map] if row_map is not None else q_bf16
    sc = torch.einsum("thd,nd->thn", q_c, k_bf16).float()
    sc.relu_()
    sc = sc.sum(dim=1)
    n_ids = torch.arange(n_keys, device=q_src.device)
    valid = (n_ids.unsqueeze(0) < vis_chunk.unsqueeze(1)) & bvalid_doc.unsqueeze(0)
    sc.masked_fill_(~valid, float("-inf"))
    out_scores.copy_(sc)


def _pack_valid_blocks(
    mask: Tensor, block_ids: Tensor, k_blk: int, out_dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    """Pack True positions of ``mask`` [nq, W] valid-first into [nq, k_blk] + n_valid [nq]."""
    nq, w = mask.shape
    n_valid = mask.sum(dim=-1, dtype=torch.int32).clamp_max(k_blk)
    sel_out = torch.zeros((nq, k_blk), dtype=out_dtype, device=mask.device)
    if w == 0 or k_blk == 0:
        return sel_out, n_valid
    if w == 1 or not bool(((~mask[:, :-1]) & mask[:, 1:]).any().item()):
        copy_w = min(w, k_blk)
        sel_out[:, :copy_w] = block_ids[:copy_w].to(out_dtype).unsqueeze(0)
        return sel_out, n_valid
    order = (~mask).to(torch.int8).argsort(dim=-1, stable=True)
    copy_w = min(w, k_blk)
    sel_out[:, :copy_w] = block_ids[order[:, :copy_w]].to(out_dtype)
    return sel_out, n_valid


def _get_indexer_chunk_plan(
    doc_ids: Tensor,
    positions: Tensor,
    visible_i32: Tensor,
    global_qpos: Tensor | None,
    *,
    tokens: int,
    n_docs: int,
    blocks: int,
    compress_ratio: int,
    block_topk: int,
    workspace_bytes: int,
    unpacked_sequence_length: int | None,
    device: torch.device,
    cache_owner: object | None = None,
) -> _IndexerChunkPlan:
    """Build or reuse a vis-sorted per-doc chunk plan.

    Caching is scoped to ``cache_owner`` (e.g. a per-microbatch ``PackedSeqParams`` or immutable
    layout owner) or, when all layout tensors reside on CPU, keyed by immutable host bytes.
    Externally-owned GPU buffers without a ``cache_owner`` are never cached globally by
    ``tensor._version`` alone, preventing stale hits when c10d collectives reuse GPU buffers
    in-place.
    """
    scalar_key = (
        int(tokens),
        int(n_docs),
        int(blocks),
        int(compress_ratio),
        int(block_topk),
        int(workspace_bytes),
        None if unpacked_sequence_length is None else int(unpacked_sequence_length),
        device,
    )
    all_cpu = (
        doc_ids.device.type == "cpu"
        and positions.device.type == "cpu"
        and (global_qpos is None or global_qpos.device.type == "cpu")
    )
    cpu_key: tuple | None = None
    owner_cache: dict[tuple, tuple] | None = None

    if cache_owner is not None:
        owner_cache = getattr(cache_owner, "_qsa_indexer_plan_cache", None)
        if owner_cache is None:
            owner_cache = {}
            setattr(cache_owner, "_qsa_indexer_plan_cache", owner_cache)
            _PLAN_CACHE_OWNERS[:] = [ref for ref in _PLAN_CACHE_OWNERS if ref() is not None]
            _PLAN_CACHE_OWNERS.append(weakref.ref(cache_owner))
        cached_entry = owner_cache.get(scalar_key)
        if cached_entry is not None:
            d_sig, p_sig, g_sig, plan = cached_entry
            if (
                _owned_tensor_sig_matches(d_sig, doc_ids)
                and _owned_tensor_sig_matches(p_sig, positions)
                and (
                    (global_qpos is None and g_sig is None)
                    or (
                        global_qpos is not None
                        and g_sig is not None
                        and _owned_tensor_sig_matches(g_sig, global_qpos)
                    )
                )
            ):
                return plan
    elif all_cpu:
        cpu_key = (
            scalar_key,
            _cpu_tensor_value_sig(doc_ids),
            _cpu_tensor_value_sig(positions),
            _cpu_tensor_value_sig(global_qpos) if global_qpos is not None else None,
        )
        cached_plan = _CPU_INDEXER_PLAN_CACHE.get(cpu_key)
        if cached_plan is not None:
            return cached_plan

    vis_cpu = visible_i32.detach().cpu()
    max_vis_global = int(vis_cpu.max().item()) if vis_cpu.numel() > 0 else 0
    all_selected_from_vis = max_vis_global <= block_topk

    small_batches: list[_IndexerSmallBatch] = []
    large_chunks: list[_IndexerLargeChunk] = []
    max_score_elems = 0
    max_large_nq = 0

    if max_vis_global > 0 and not all_selected_from_vis:
        if unpacked_sequence_length is not None:
            s_q = int(unpacked_sequence_length)
            doc_groups: list[tuple[int, Tensor]] = [
                (d, torch.arange(d * s_q, (d + 1) * s_q, dtype=torch.int64)) for d in range(n_docs)
            ]
        else:
            doc_cpu = doc_ids.detach().cpu().reshape(-1)
            uniq_docs = doc_cpu.unique(sorted=True).tolist()
            if len(uniq_docs) == 1:
                doc_groups = [(int(uniq_docs[0]), torch.arange(tokens, dtype=torch.int64))]
            else:
                order_doc = torch.argsort(doc_cpu, stable=True)
                sorted_doc = doc_cpu[order_doc]
                counts = (
                    torch.bincount(sorted_doc.to(torch.int64)).tolist()
                    if (uniq_docs and min(uniq_docs) >= 0)
                    else []
                )
                doc_groups = []
                offset = 0
                for d_id in uniq_docs:
                    d_i = int(d_id)
                    if d_i < len(counts) and counts[d_i] > 0:
                        cnt = counts[d_i]
                        doc_groups.append((d_i, order_doc[offset : offset + cnt].to(torch.int64)))
                        offset += cnt
                    else:
                        rows_d = torch.nonzero(doc_cpu == d_i, as_tuple=True)[0].to(torch.int64)
                        if rows_d.numel() > 0:
                            doc_groups.append((d_i, rows_d))

        max_ws_floats = max(1, workspace_bytes // 4)
        for d_id, rows_d in doc_groups:
            if rows_d.numel() == 0:
                continue
            v_d = vis_cpu[rows_d]
            sort_ord = torch.argsort(v_d, stable=True)
            rows_s = rows_d[sort_ord]
            vis_s = v_d[sort_ord]

            nz_start = int(torch.searchsorted(vis_s, 1, right=False).item())
            if nz_start >= vis_s.numel():
                continue
            lg_start = int(torch.searchsorted(vis_s, block_topk + 1, right=False).item())

            if lg_start > nz_start:
                sm_rows = (
                    rows_s[nz_start:lg_start].to(device=device, dtype=torch.int64).contiguous()
                )
                sm_vis = vis_s[nz_start:lg_start].to(device=device, dtype=torch.int32).contiguous()
                sm_max = int(vis_s[lg_start - 1].item())
                small_batches.append(
                    _IndexerSmallBatch(
                        doc_id=d_id,
                        sel_rows=sm_rows,
                        vis_c=sm_vis,
                        nq=int(sm_rows.numel()),
                        max_vis=sm_max,
                    )
                )

            n_lg = vis_s.numel() - lg_start
            if n_lg > 0:
                vis_lg_list = vis_s[lg_start:].tolist()
                pos = 0
                while pos < n_lg:
                    hi = min(pos + _IDX_CHUNK_CAP, n_lg)
                    while hi > pos + 1:
                        mv = int(vis_lg_list[hi - 1])
                        stride4 = ((mv + 3) // 4) * 4
                        if (hi - pos) * stride4 <= max_ws_floats:
                            break
                        fit = max(1, max_ws_floats // max(1, stride4))
                        hi = min(hi - 1, pos + fit)
                    mv = int(vis_lg_list[hi - 1])
                    stride4 = ((mv + 3) // 4) * 4
                    nq_c = hi - pos
                    c_rows = (
                        rows_s[lg_start + pos : lg_start + hi]
                        .to(device=device, dtype=torch.int64)
                        .contiguous()
                    )
                    c_vis = (
                        vis_s[lg_start + pos : lg_start + hi]
                        .to(device=device, dtype=torch.int32)
                        .contiguous()
                    )
                    large_chunks.append(
                        _IndexerLargeChunk(
                            doc_id=d_id,
                            sel_rows=c_rows,
                            vis_c=c_vis,
                            nq=nq_c,
                            max_vis=mv,
                            score_stride=stride4,
                        )
                    )
                    max_score_elems = max(max_score_elems, nq_c * stride4)
                    max_large_nq = max(max_large_nq, nq_c)
                    pos = hi

    plan = _IndexerChunkPlan(
        all_selected_from_vis=all_selected_from_vis,
        small_batches=small_batches,
        large_chunks=large_chunks,
        max_score_elems=max_score_elems,
        max_large_nq=max_large_nq,
    )
    if owner_cache is not None:
        if len(owner_cache) >= _MAX_PLAN_CACHE and scalar_key not in owner_cache:
            owner_cache.pop(next(iter(owner_cache)))
        owner_cache[scalar_key] = (
            _owned_tensor_cache_sig(doc_ids),
            _owned_tensor_cache_sig(positions),
            _owned_tensor_cache_sig(global_qpos) if global_qpos is not None else None,
            plan,
        )
    elif cpu_key is not None:
        if len(_CPU_INDEXER_PLAN_CACHE) >= _MAX_PLAN_CACHE:
            _CPU_INDEXER_PLAN_CACHE.pop(next(iter(_CPU_INDEXER_PLAN_CACHE)))
        _CPU_INDEXER_PLAN_CACHE[cpu_key] = plan
    return plan


def build_dense_mask_from_compact(compact: QSACompactSelection) -> Tensor:
    """Materialize ``[B, S_q, S_kv]`` boolean attention mask from a :class:`QSACompactSelection`."""
    B, S_q, K_blk = compact.selected_blocks.shape
    S_kv = compact.S_kv
    C = compact.compress_ratio
    dev = compact.selected_blocks.device
    mask = torch.zeros((B, S_q, S_kv), dtype=torch.bool, device=dev)
    if S_kv == 0 or S_q == 0 or B == 0:
        return mask
    off = torch.arange(C, device=dev, dtype=torch.int32)

    if K_blk > 0:
        blk = (
            (compact.selected_blocks.to(torch.int32) & 0xFFFF)
            if compact.blk_is_u16
            else compact.selected_blocks.to(torch.int32)
        )
        valid_b = torch.arange(K_blk, device=dev, dtype=torch.int32).view(
            1, 1, K_blk
        ) < compact.n_valid_blks.unsqueeze(-1)
        toks = (
            compact.doc_start.unsqueeze(-1).unsqueeze(-1)
            + blk.unsqueeze(-1) * C
            + off.view(1, 1, 1, C)
        )
        toks = toks.reshape(B, S_q, K_blk * C)
        valid_t = (
            valid_b.unsqueeze(-1).expand(B, S_q, K_blk, C).reshape(B, S_q, K_blk * C)
            & (toks >= 0)
            & (toks < S_kv)
            & (toks <= compact.q_pos.unsqueeze(-1))
        )
        safe_toks = toks.clamp(0, max(0, S_kv - 1)).long()
        mask_cnt = torch.zeros((B, S_q, S_kv), dtype=torch.int32, device=dev)
        mask_cnt.scatter_add_(2, safe_toks, valid_t.to(torch.int32))
        mask |= mask_cnt > 0

    tail_toks = compact.tail_base.unsqueeze(-1) + off.view(1, 1, C)
    tail_valid = (
        (compact.tail_base.unsqueeze(-1) >= 0)
        & (tail_toks >= 0)
        & (tail_toks < S_kv)
        & (tail_toks <= compact.q_pos.unsqueeze(-1))
    )
    safe_tail = tail_toks.clamp(0, max(0, S_kv - 1)).long()
    mask.scatter_(2, safe_tail, mask.gather(2, safe_tail) | tail_valid)
    return mask


@torch.no_grad()
def select_document_blocks_compact(
    q: Tensor,
    pooled_keys: Tensor,
    block_valid: Tensor,
    doc_ids: Tensor,
    positions: Tensor,
    *,
    compress_ratio: int,
    block_topk: int,
    workspace_bytes: int = 256 << 20,
    unpacked_sequence_length: int | None = None,
    doc_starts: Tensor | None = None,
    global_qpos: Tensor | None = None,
    kv_seq_len: int | None = None,
    global_max_doc_len: int | None = None,
    use_radix: bool = True,
    doc_start_aligned: bool | None = None,
    cache_owner: object | None = None,
) -> tuple[QSACompactSelection, bool]:
    """Compute compact block indices via fused BF16 scoring and Triton Radix Top-K."""
    tokens, _, _ = q.shape
    blocks = pooled_keys.shape[1]
    R = compress_ratio
    device = q.device
    pos_l = positions.long()

    if unpacked_sequence_length is None:
        B = 1
        S_q = tokens
        S_kv = int(kv_seq_len) if kv_seq_len is not None else tokens
        if doc_starts is not None:
            ds_flat = doc_starts.reshape(-1).to(device=device, dtype=torch.int32)
            doc_start_vec = ds_flat if ds_flat.numel() == tokens else ds_flat[doc_ids.long()]
        else:
            doc_start_vec = (torch.arange(tokens, device=device, dtype=torch.long) - pos_l).to(
                torch.int32
            )
        q_pos_vec = (
            global_qpos.reshape(tokens).to(device=device, dtype=torch.int32)
            if global_qpos is not None
            else torch.arange(tokens, device=device, dtype=torch.int32)
        )
    else:
        S_q = unpacked_sequence_length
        S_kv = int(kv_seq_len) if kv_seq_len is not None else S_q
        if (
            S_q <= 0
            or tokens % S_q != 0
            or pooled_keys.shape[0] != tokens // S_q
            or blocks != S_kv // R
        ):
            raise ValueError("Unpacked QSA metadata does not match the query and pooled-key shapes")
        B = tokens // S_q
        if doc_starts is not None:
            ds_flat = doc_starts.reshape(-1).to(device=device, dtype=torch.int32)
            doc_start_vec = ds_flat if ds_flat.numel() == tokens else ds_flat[doc_ids.long()]
        else:
            doc_start_vec = torch.zeros(tokens, device=device, dtype=torch.int32)
            if doc_start_aligned is None:
                doc_start_aligned = True
        q_pos_vec = (
            global_qpos.reshape(tokens).to(device=device, dtype=torch.int32)
            if global_qpos is not None
            else positions.to(device=device, dtype=torch.int32)
        )

    visible = ((pos_l + 1) // R).clamp(min=0, max=blocks)
    if global_qpos is not None:
        visible = torch.where(q_pos_vec >= 0, visible, torch.zeros_like(visible))
    visible_i32 = visible.to(torch.int32)
    tail_base_vec = doc_start_vec + (((pos_l + 1) // R) * R).to(torch.int32)

    blk_is_u16 = blocks <= 65536
    sel_dtype = torch.int16 if blk_is_u16 else torch.int32
    k_blk = min(block_topk, blocks)

    if blocks == 0 or k_blk == 0:
        compact = QSACompactSelection(
            selected_blocks=torch.empty((B, S_q, 0), dtype=sel_dtype, device=device),
            n_valid_blks=torch.zeros((B, S_q), dtype=torch.int32, device=device),
            doc_start=doc_start_vec.view(B, S_q).contiguous(),
            tail_base=tail_base_vec.view(B, S_q).contiguous(),
            q_pos=q_pos_vec.view(B, S_q).contiguous(),
            S_kv=S_kv,
            compress_ratio=R,
            blk_is_u16=blk_is_u16,
            doc_start_aligned=doc_start_aligned,
        )
        return compact, True

    if global_max_doc_len is not None:
        all_selected = (global_max_doc_len // R) <= block_topk
        plan: _IndexerChunkPlan | None = None
    elif unpacked_sequence_length is not None:
        all_selected = blocks <= block_topk
        plan = None
    else:
        plan = _get_indexer_chunk_plan(
            doc_ids,
            positions,
            visible_i32,
            global_qpos,
            tokens=tokens,
            n_docs=int(pooled_keys.shape[0]),
            blocks=blocks,
            compress_ratio=R,
            block_topk=block_topk,
            workspace_bytes=workspace_bytes,
            unpacked_sequence_length=unpacked_sequence_length,
            device=device,
            cache_owner=cache_owner,
        )
        all_selected = plan.all_selected_from_vis

    if all_selected:
        w = min(blocks, block_topk)
        b_ids = torch.arange(w, device=device, dtype=torch.int32)
        mask = (b_ids.unsqueeze(0) < visible.unsqueeze(1)) & block_valid[doc_ids.long(), :w]
        sel_flat, nv_flat = _pack_valid_blocks(mask, b_ids, k_blk, sel_dtype)
        compact = QSACompactSelection(
            selected_blocks=sel_flat.view(B, S_q, k_blk).contiguous(),
            n_valid_blks=nv_flat.view(B, S_q).contiguous(),
            doc_start=doc_start_vec.view(B, S_q).contiguous(),
            tail_base=tail_base_vec.view(B, S_q).contiguous(),
            q_pos=q_pos_vec.view(B, S_q).contiguous(),
            S_kv=S_kv,
            compress_ratio=R,
            blk_is_u16=blk_is_u16,
            doc_start_aligned=doc_start_aligned,
        )
        return compact, True

    if plan is None:
        plan = _get_indexer_chunk_plan(
            doc_ids,
            positions,
            visible_i32,
            global_qpos,
            tokens=tokens,
            n_docs=int(pooled_keys.shape[0]),
            blocks=blocks,
            compress_ratio=R,
            block_topk=block_topk,
            workspace_bytes=workspace_bytes,
            unpacked_sequence_length=unpacked_sequence_length,
            device=device,
            cache_owner=cache_owner,
        )

    sel_flat = torch.zeros((tokens, k_blk), dtype=sel_dtype, device=device)
    nv_flat = torch.zeros((tokens,), dtype=torch.int32, device=device)
    run_radix = bool(use_radix) and HAVE_TRITON and q.is_cuda

    for sb in plan.small_batches:
        doc_bv = block_valid[sb.doc_id]
        if HAVE_TRITON and q.is_cuda:
            bv_u8 = doc_bv[: sb.max_vis].to(torch.uint8).contiguous()
            with torch.cuda.device(device):
                _qsa_emit_all_valid_kernel[(sb.nq,)](
                    bv_u8,
                    sb.vis_c,
                    sb.sel_rows,
                    sel_flat,
                    nv_flat,
                    sb.nq,
                    sb.max_vis,
                    k_blk,
                    sel_flat.stride(0),
                    sel_flat.stride(1),
                    HAS_ROW_MAP=True,
                    BLK_IS_U16=blk_is_u16,
                    BLOCK_N=1024,
                    num_warps=4,
                )
        else:
            b_ids = torch.arange(sb.max_vis, device=device, dtype=torch.int32)
            bv_slice = doc_bv[: sb.max_vis]
            vis_i64 = sb.vis_c.to(torch.int64).unsqueeze(1)
            mask = (b_ids.unsqueeze(0) < vis_i64) & bv_slice.unsqueeze(0)
            sel_c, nv_c = _pack_valid_blocks(mask, b_ids, k_blk, sel_dtype)
            sel_flat[sb.sel_rows] = sel_c
            nv_flat[sb.sel_rows] = nv_c

    if plan.large_chunks:
        ws_buf = torch.empty((plan.max_score_elems,), dtype=torch.float32, device=device)
        cand_cap = 2048
        cand_val_buf: Tensor | None = None
        cand_idx_buf: Tensor | None = None
        if run_radix:
            cand_val_buf = torch.empty(
                (plan.max_large_nq * cand_cap,), dtype=torch.int32, device=device
            )
            cand_idx_buf = torch.empty(
                (plan.max_large_nq * cand_cap,), dtype=torch.int32, device=device
            )

        q_bf16 = q if q.dtype == torch.bfloat16 else q.to(torch.bfloat16)

        for lc in plan.large_chunks:
            doc_keys = pooled_keys[lc.doc_id]
            doc_bv = block_valid[lc.doc_id]
            scores_full = ws_buf[: lc.nq * lc.score_stride].view(lc.nq, lc.score_stride)
            scores = scores_full[:, : lc.max_vis]
            bv_slice = doc_bv[: lc.max_vis]

            _run_indexer_scores(
                q_bf16,
                doc_keys[: lc.max_vis],
                lc.vis_c,
                bv_slice,
                scores,
                row_map=lc.sel_rows,
                skip_oob_store=run_radix,
            )

            k_take = min(block_topk, lc.max_vis)
            if run_radix:
                assert cand_val_buf is not None and cand_idx_buf is not None
                cand_v = cand_val_buf[: lc.nq * cand_cap].view(lc.nq, cand_cap)
                cand_i = cand_idx_buf[: lc.nq * cand_cap].view(lc.nq, cand_cap)
                with torch.cuda.device(device):
                    _qsa_radix_topk_kernel[(lc.nq,)](
                        scores,
                        sel_flat,
                        nv_flat,
                        cand_v,
                        cand_i,
                        lc.sel_rows,
                        lc.max_vis,
                        k_take,
                        cand_cap,
                        scores.stride(0),
                        scores.stride(1),
                        sel_flat.stride(0),
                        sel_flat.stride(1),
                        cand_v.stride(0),
                        HAS_ROW_MAP=True,
                        BLK_IS_U16=blk_is_u16,
                        BLOCK_N=2048,
                        vis_ptr=lc.vis_c,
                        HAS_VIS=True,
                        num_warps=4,
                    )
            else:
                vals, sel_idx = torch.topk(scores, k=k_take, dim=-1, sorted=True)
                keep = torch.isfinite(vals)
                nv_c = keep.sum(dim=-1, dtype=torch.int32)
                sel_cast = sel_idx.masked_fill(~keep, 0).to(sel_dtype)
                sel_flat[lc.sel_rows, :k_take] = sel_cast
                nv_flat[lc.sel_rows] = nv_c

    compact = QSACompactSelection(
        selected_blocks=sel_flat.view(B, S_q, k_blk).contiguous(),
        n_valid_blks=nv_flat.view(B, S_q).contiguous(),
        doc_start=doc_start_vec.view(B, S_q).contiguous(),
        tail_base=tail_base_vec.view(B, S_q).contiguous(),
        q_pos=q_pos_vec.view(B, S_q).contiguous(),
        S_kv=S_kv,
        compress_ratio=R,
        blk_is_u16=blk_is_u16,
        doc_start_aligned=doc_start_aligned,
    )
    return compact, False


def _compute_delta(grad_output: Tensor, out: Tensor) -> Tensor:
    """Compute ``delta[B, S_q, H] = sum_d(do * out)`` in fp32 without an fp32 full-tensor temp."""
    S_q, B, H, DV = out.shape
    delta = torch.empty((B, S_q, H), device=out.device, dtype=torch.float32)
    if HAVE_TRITON and out.is_cuda:
        block_h = 16
        block_dv = max(16, _next_pow2(DV))
        grid = (S_q, B, triton.cdiv(H, block_h))
        with torch.cuda.device(out.device):
            _gqa_delta_kernel[grid](
                grad_output,
                out,
                delta,
                S_q,
                B,
                H,
                grad_output.stride(0),
                grad_output.stride(1),
                grad_output.stride(2),
                grad_output.stride(3),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                out.stride(3),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                VALUE_DIM=DV,
                BLOCK_H=block_h,
                BLOCK_DV=block_dv,
                num_warps=4,
            )
        return delta
    return (grad_output.float() * out.float()).sum(-1).transpose(0, 1).contiguous()


def _resolve_block_b(default_bb: int, compress_ratio: int) -> tuple[int, int]:
    if compress_ratio <= 0 or (compress_ratio & (compress_ratio - 1)) != 0:
        raise ValueError(
            f"compress_ratio={compress_ratio} must be a power of 2 for block-level GQAK"
        )
    # Target ~32 tokens per K tile (matching BLOCK_B=8 at compress_ratio=4) so large
    # compress_ratio values do not blow past Triton shared-memory limits.
    target_bk = max(16, default_bb * 4)
    bb = _next_pow2(max(1, (target_bk + compress_ratio - 1) // compress_ratio))
    return bb, bb * compress_ratio


def _gqak_num_stages(dtype: torch.dtype, d: int, dv: int, compress_ratio: int) -> int:
    """Guard shared memory by dropping software pipelining for fp32 large-D or large blocks."""
    if (dtype == torch.float32 and max(d, dv) >= 256) or compress_ratio >= 128:
        return 1
    return _GQAK_NUM_STAGES


def _csr_tile_config(
    dtype: torch.dtype, d: int, dv: int, r: int, compress_ratio: int
) -> tuple[int, int, int, int]:
    """Return ``(r_pad, bq, m_rows, num_stages)`` guarded against Triton SMEM overflow."""
    fp32_large_d = dtype == torch.float32 and max(d, dv) >= 256
    large_c_large_d = compress_ratio >= 128 and max(d, dv) >= 256
    target_m = min(_CSR_TARGET_M, 32) if (fp32_large_d or large_c_large_d) else _CSR_TARGET_M
    r_pad = _next_pow2(r)
    bq = _next_pow2(max(1, max(16, target_m) // r_pad))
    m_rows = bq * r_pad
    num_stages = _gqak_num_stages(dtype, d, dv, compress_ratio)
    return r_pad, bq, m_rows, num_stages


_SUPPORTED_GQAK_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _validate_gqak_inputs(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_blocks: Tensor,
    n_valid_blks: Tensor,
    doc_start: Tensor,
    tail_base: Tensor,
    q_pos: Tensor,
    S_kv: int,
) -> tuple[int, int, int, int, int, int, int]:
    """Validate Q/K/V and compact-selection metadata upfront for Triton GQAK kernels."""
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            "QSA Triton GQAK expects 4D [S, B, H, D] query/key/value tensors, got shapes "
            f"query={tuple(query.shape)}, key={tuple(key.shape)}, value={tuple(value.shape)}."
        )
    if not (query.is_cuda and key.is_cuda and value.is_cuda):
        raise ValueError(
            "QSA Triton sparse attention requires CUDA tensors, got devices "
            f"query={query.device}, key={key.device}, value={value.device}."
        )
    if query.device != key.device or query.device != value.device:
        raise ValueError(
            "query, key, and value must be on the same CUDA device, got "
            f"query={query.device}, key={key.device}, value={value.device}."
        )
    if query.dtype not in _SUPPORTED_GQAK_DTYPES:
        raise ValueError(
            f"Unsupported query dtype {query.dtype}; expected one of {_SUPPORTED_GQAK_DTYPES}."
        )
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError(
            "query, key, and value must have the same dtype, got "
            f"query={query.dtype}, key={key.dtype}, value={value.dtype}."
        )
    S_q, B, H, D = query.shape
    if key.shape[1] != B or value.shape[1] != B:
        raise ValueError(
            f"Batch size mismatch: query B={B}, key B={key.shape[1]}, value B={value.shape[1]}."
        )
    if key.shape[2] != value.shape[2]:
        raise ValueError(f"KV head count mismatch: key G={key.shape[2]}, value G={value.shape[2]}.")
    G = key.shape[2]
    DV = value.shape[3]
    if G <= 0 or H <= 0 or H % G != 0:
        raise ValueError(f"Query heads ({H}) must be a positive multiple of KV heads ({G}).")
    if key.shape[3] != D:
        raise ValueError(f"Head dim mismatch: query D={D}, key D={key.shape[3]}.")
    if S_kv < 0 or S_kv > key.shape[0] or S_kv > value.shape[0]:
        raise ValueError(
            f"S_kv={S_kv} out of range for key.shape[0]={key.shape[0]} "
            f"and value.shape[0]={value.shape[0]}."
        )
    for name, tensor, expected_prefix in (
        ("selected_blocks", selected_blocks, (B, S_q)),
        ("n_valid_blks", n_valid_blks, (B, S_q)),
        ("doc_start", doc_start, (B, S_q)),
        ("tail_base", tail_base, (B, S_q)),
        ("q_pos", q_pos, (B, S_q)),
    ):
        if tensor.device != query.device:
            raise ValueError(f"{name} must be on {query.device}, got {tensor.device}.")
        if tuple(tensor.shape[:2]) != expected_prefix:
            raise ValueError(
                f"{name} shape prefix mismatch: expected {expected_prefix}, "
                f"got {tuple(tensor.shape)}."
            )
    if selected_blocks.ndim != 3:
        raise ValueError(
            f"selected_blocks must be 3D [B, S_q, K_blk], got shape {tuple(selected_blocks.shape)}."
        )
    return S_q, B, H, G, H // G, D, DV


def gqa_block_sparse_attention_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_blocks: Tensor,
    n_valid_blks: Tensor,
    doc_start: Tensor,
    tail_base: Tensor,
    q_pos: Tensor,
    S_kv: int,
    compress_ratio: int,
    blk_is_u16: bool,
    softmax_scale: float,
) -> tuple[Tensor, Tensor]:
    """Block-level GQA forward (BF16/FP16/FP32). Returns ``(out [S_q, B, H, DV], lse [B, S_q, H])``."""
    if not HAVE_TRITON:
        raise RuntimeError("QSA Triton sparse attention requires Triton.")
    S_q, B, H, G, R, D, DV = _validate_gqak_inputs(
        query, key, value, selected_blocks, n_valid_blks, doc_start, tail_base, q_pos, S_kv
    )
    out = torch.empty((S_q, B, H, DV), device=query.device, dtype=query.dtype)
    lse = torch.empty((B, S_q, H), device=query.device, dtype=torch.float32)
    if S_q == 0 or B == 0:
        return out, lse

    block_d = max(16, _next_pow2(D))
    block_dv = max(16, _next_pow2(DV))
    block_b, block_k = _resolve_block_b(_GQAK_BLOCK_B, compress_ratio)
    tail_n = max(16, _next_pow2(compress_ratio))
    mma_rows = max(16, _next_pow2(R))
    input_prec = "ieee" if query.dtype == torch.float32 else "tf32"
    fwd_warps = 2 if (D >= 256 and R <= 8 and query.dtype != torch.float32) else _GQAK_NUM_WARPS
    fwd_stages = _gqak_num_stages(query.dtype, D, DV, compress_ratio)

    grid = (S_q, B, G)
    with torch.cuda.device(query.device):
        _gqa_fwd_v2_kernel[grid](
            query,
            key,
            value,
            selected_blocks,
            n_valid_blks,
            doc_start,
            tail_base,
            q_pos,
            out,
            lse,
            float(softmax_scale * _LOG2E),
            int(S_kv),
            query.stride(0),
            query.stride(1),
            query.stride(2),
            query.stride(3),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            key.stride(3),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            value.stride(3),
            selected_blocks.stride(0),
            selected_blocks.stride(1),
            selected_blocks.stride(2),
            n_valid_blks.stride(0),
            n_valid_blks.stride(1),
            doc_start.stride(0),
            doc_start.stride(1),
            tail_base.stride(0),
            tail_base.stride(1),
            q_pos.stride(0),
            q_pos.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            R=R,
            C=compress_ratio,
            HEAD_DIM=D,
            VALUE_DIM=DV,
            BLOCK_D=block_d,
            BLOCK_DV=block_dv,
            BLOCK_B=block_b,
            BLOCK_K=block_k,
            TAIL_N=tail_n,
            MMA_ROWS=mma_rows,
            BLK_IS_U16=blk_is_u16,
            INPUT_PREC=input_prec,
            num_warps=fwd_warps,
            num_stages=fwd_stages,
        )
    return out, lse


def _gqa_bwd_dkv_csr_waves_triton(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_blocks: Tensor,
    n_valid_blks: Tensor,
    doc_start: Tensor,
    q_pos: Tensor,
    grad_output: Tensor,
    delta: Tensor,
    lse: Tensor,
    gk: Tensor,
    gv: Tensor,
    S_kv: int,
    compress_ratio: int,
    blk_is_u16: bool,
    softmax_scale: float,
) -> None:
    """Zero-sync Triton counting-sort inverted-CSR dK/dV pass for C-aligned doc starts."""
    S_q, B, H, D = query.shape
    G, DV = key.shape[2], value.shape[3]
    R = H // G
    K_blk = selected_blocks.shape[2]
    dev = query.device

    sb_tokens = max(16, _next_pow2(compress_ratio))
    q_wave = _CSR_Q_WAVE
    chunk_q = _CSR_CHUNK_Q
    n_sb = (S_kv + sb_tokens - 1) // sb_tokens
    k_pad = max(16, _next_pow2(K_blk))

    r_pad, bq, m_rows, csr_stages = _csr_tile_config(query.dtype, D, DV, R, compress_ratio)

    block_d = max(16, _next_pow2(D))
    block_dv = max(16, _next_pow2(DV))
    input_prec = "ieee" if query.dtype == torch.float32 else "tf32"
    softmax_scale_log2 = float(softmax_scale * _LOG2E)

    w_q_max = min(S_q, q_wave)
    max_edges = w_q_max * K_blk
    max_tasks = n_sb + (max_edges // chunk_q) + 1

    sb_counts = torch.empty((n_sb,), dtype=torch.int32, device=dev)
    sb_offsets = torch.empty((n_sb,), dtype=torch.int32, device=dev)
    sb_write = torch.empty((n_sb,), dtype=torch.int32, device=dev)
    task_offsets = torch.empty((n_sb + 1,), dtype=torch.int32, device=dev)
    task_sb = torch.empty((max_tasks,), dtype=torch.int32, device=dev)
    task_start = torch.empty((max_tasks,), dtype=torch.int32, device=dev)
    task_end = torch.empty((max_tasks,), dtype=torch.int32, device=dev)
    csr_q = torch.empty((max_edges,), dtype=torch.int32, device=dev)
    csr_mask = torch.empty((max_edges,), dtype=torch.int32, device=dev)
    num_tasks_t = task_offsets[n_sb:]
    build_grid = (triton.cdiv(n_sb, 256),)

    with torch.cuda.device(dev):
        for b in range(B):
            for q_w0 in range(0, S_q, q_wave):
                q_w1 = min(q_w0 + q_wave, S_q)
                w_q = q_w1 - q_w0

                sb_counts.zero_()
                _csr_hist_kernel[(w_q,)](
                    selected_blocks,
                    n_valid_blks,
                    doc_start,
                    sb_counts,
                    int(q_w0),
                    int(w_q),
                    int(b),
                    int(S_kv),
                    int(n_sb),
                    selected_blocks.stride(0),
                    selected_blocks.stride(1),
                    selected_blocks.stride(2),
                    n_valid_blks.stride(0),
                    n_valid_blks.stride(1),
                    doc_start.stride(0),
                    doc_start.stride(1),
                    C=compress_ratio,
                    SB_TOKENS=sb_tokens,
                    K_PAD=k_pad,
                    BLK_IS_U16=blk_is_u16,
                    num_warps=4,
                )

                torch.cumsum(sb_counts, dim=0, out=sb_offsets)
                sb_offsets_ex = sb_offsets - sb_counts
                sb_write.copy_(sb_offsets_ex)

                n_chunks = (sb_counts + (chunk_q - 1)) // chunk_q
                task_offsets[0].zero_()
                torch.cumsum(n_chunks, dim=0, out=task_offsets[1:])

                _csr_build_tasks_kernel[build_grid](
                    sb_counts,
                    sb_offsets_ex,
                    task_offsets,
                    task_sb,
                    task_start,
                    task_end,
                    int(n_sb),
                    SB_TOKENS=sb_tokens,
                    CHUNK_Q=chunk_q,
                    BLOCK_SB=256,
                    num_warps=4,
                )

                _csr_scatter_kernel[(w_q,)](
                    selected_blocks,
                    n_valid_blks,
                    doc_start,
                    sb_write,
                    csr_q,
                    csr_mask,
                    int(q_w0),
                    int(w_q),
                    int(b),
                    int(S_kv),
                    int(n_sb),
                    selected_blocks.stride(0),
                    selected_blocks.stride(1),
                    selected_blocks.stride(2),
                    n_valid_blks.stride(0),
                    n_valid_blks.stride(1),
                    doc_start.stride(0),
                    doc_start.stride(1),
                    C=compress_ratio,
                    SB_TOKENS=sb_tokens,
                    K_PAD=k_pad,
                    BLK_IS_U16=blk_is_u16,
                    num_warps=4,
                )

                _gqa_bwd_dkv_superblk_fast_kernel[(max_tasks, G)](
                    query,
                    key,
                    value,
                    grad_output,
                    delta,
                    lse,
                    q_pos,
                    task_sb,
                    task_start,
                    task_end,
                    num_tasks_t,
                    csr_q,
                    csr_mask,
                    gk,
                    gv,
                    float(softmax_scale),
                    softmax_scale_log2,
                    int(S_kv),
                    int(b),
                    int(q_w0),
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    query.stride(3),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    key.stride(3),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    value.stride(3),
                    grad_output.stride(0),
                    grad_output.stride(1),
                    grad_output.stride(2),
                    grad_output.stride(3),
                    delta.stride(0),
                    delta.stride(1),
                    delta.stride(2),
                    lse.stride(0),
                    lse.stride(1),
                    lse.stride(2),
                    q_pos.stride(0),
                    q_pos.stride(1),
                    gk.stride(0),
                    gk.stride(1),
                    gk.stride(2),
                    gk.stride(3),
                    gv.stride(0),
                    gv.stride(1),
                    gv.stride(2),
                    gv.stride(3),
                    R=R,
                    R_PAD=r_pad,
                    C=compress_ratio,
                    SB_TOKENS=sb_tokens,
                    BQ=bq,
                    M_ROWS=m_rows,
                    HEAD_DIM=D,
                    VALUE_DIM=DV,
                    BLOCK_D=block_d,
                    BLOCK_DV=block_dv,
                    INPUT_PREC=input_prec,
                    num_warps=_GQAK_NUM_WARPS,
                    num_stages=csr_stages,
                )


def _gqa_bwd_dkv_csr_waves(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_blocks: Tensor,
    n_valid_blks: Tensor,
    doc_start: Tensor,
    tail_base: Tensor,
    q_pos: Tensor,
    grad_output: Tensor,
    delta: Tensor,
    lse: Tensor,
    gk: Tensor,
    gv: Tensor,
    S_kv: int,
    compress_ratio: int,
    blk_is_u16: bool,
    softmax_scale: float,
    doc_start_aligned: bool | None = None,
    deterministic: bool = False,
) -> None:
    """L2-wave-tiled inverted-CSR dK/dV pass with a bit-exact deterministic mode."""
    K_blk = selected_blocks.shape[2]
    if S_kv <= 0 or (K_blk == 0 and not deterministic):
        return
    if (
        not deterministic
        and HAVE_TRITON
        and query.is_cuda
        and K_blk <= _CSR_MAX_TRITON_K
        and (compress_ratio & (compress_ratio - 1)) == 0
    ):
        aligned = doc_start_aligned
        if aligned is None:
            aligned = bool(((doc_start & (compress_ratio - 1)) == 0).all().item())
        if aligned:
            _gqa_bwd_dkv_csr_waves_triton(
                query,
                key,
                value,
                selected_blocks,
                n_valid_blks,
                doc_start,
                q_pos,
                grad_output,
                delta,
                lse,
                gk,
                gv,
                S_kv,
                compress_ratio,
                blk_is_u16,
                softmax_scale,
            )
            return

    S_q, B, H, D = query.shape
    G, DV = key.shape[2], value.shape[3]
    R = H // G
    dev = query.device

    sb_tokens = max(16, _next_pow2(compress_ratio))
    super_blk = sb_tokens // compress_ratio
    q_wave = _CSR_Q_WAVE
    chunk_q = _CSR_CHUNK_Q

    r_pad, bq, m_rows, csr_stages = _csr_tile_config(query.dtype, D, DV, R, compress_ratio)

    block_d = max(16, _next_pow2(D))
    block_dv = max(16, _next_pow2(DV))
    input_prec = "ieee" if query.dtype == torch.float32 else "tf32"
    softmax_scale_log2 = float(softmax_scale * _LOG2E)

    for b in range(B):
        for q_w0 in range(0, S_q, q_wave):
            q_w1 = min(q_w0 + q_wave, S_q)
            w_q = q_w1 - q_w0
            ds_w = doc_start[b, q_w0:q_w1]
            q_parts: list[Tensor] = []
            blk_parts: list[Tensor] = []
            ds_parts: list[Tensor] = []

            if K_blk > 0:
                nv_w = n_valid_blks[b, q_w0:q_w1]
                max_nv = int(nv_w.max().item())
                if max_nv > 0:
                    sel_w = selected_blocks[b, q_w0:q_w1, :max_nv]
                    blk_w = (
                        (sel_w.to(torch.int32) & 0xFFFF) if blk_is_u16 else sel_w.to(torch.int32)
                    )
                    q_local = (
                        torch.arange(w_q, device=dev, dtype=torch.int32)
                        .unsqueeze(1)
                        .expand(w_q, max_nv)
                    )
                    min_nv = int(nv_w.min().item())
                    if min_nv == max_nv:
                        q_parts.append(q_local.reshape(-1))
                        blk_parts.append(blk_w.reshape(-1))
                        ds_parts.append(ds_w.unsqueeze(1).expand(w_q, max_nv).reshape(-1))
                    else:
                        valid_e = torch.arange(max_nv, device=dev, dtype=torch.int32).unsqueeze(
                            0
                        ) < nv_w.unsqueeze(1)
                        q_parts.append(q_local[valid_e])
                        blk_parts.append(blk_w[valid_e])
                        ds_parts.append(ds_w.unsqueeze(1).expand(w_q, max_nv)[valid_e])

            if deterministic:
                tb_w = tail_base[b, q_w0:q_w1]
                qp_w = q_pos[b, q_w0:q_w1]
                has_tail = (tb_w >= 0) & (tb_w <= qp_w) & (tb_w < S_kv)
                if bool(has_tail.any().item()):
                    q_local_1d = torch.arange(w_q, device=dev, dtype=torch.int32)
                    tail_blk = torch.div(tb_w - ds_w, compress_ratio, rounding_mode="floor")
                    q_parts.append(q_local_1d[has_tail])
                    blk_parts.append(tail_blk[has_tail].to(torch.int32))
                    ds_parts.append(ds_w[has_tail])

            if not q_parts:
                continue
            q_e = q_parts[0] if len(q_parts) == 1 else torch.cat(q_parts, dim=0)
            blk_e = blk_parts[0] if len(blk_parts) == 1 else torch.cat(blk_parts, dim=0)
            ds_e = ds_parts[0] if len(ds_parts) == 1 else torch.cat(ds_parts, dim=0)
            if q_e.numel() == 0:
                continue

            sb_tok = ds_e + torch.div(blk_e, super_blk, rounding_mode="floor") * sb_tokens
            sub_bit = (1 << (blk_e % super_blk)).to(torch.int32)

            q_bits = max(1, (w_q - 1).bit_length())
            q_mask = (1 << q_bits) - 1
            if q_bits < 31 and S_kv <= (1 << (31 - q_bits)):
                pair_key = (sb_tok << q_bits) | q_e
            else:
                pair_key = (sb_tok.to(torch.int64) << q_bits) | q_e.to(torch.int64)

            sorted_keys, perm = torch.sort(pair_key, stable=True)
            sorted_sub = sub_bit[perm]

            is_new = torch.ones_like(sorted_keys, dtype=torch.bool)
            if sorted_keys.numel() > 1:
                is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
            uniq_id = torch.cumsum(is_new, dim=0) - 1
            u_cnt = int(uniq_id[-1].item()) + 1
            if u_cnt == sorted_keys.numel():
                uniq_keys = sorted_keys
                uniq_mask = sorted_sub.contiguous()
            else:
                uniq_keys = sorted_keys[is_new]
                # Selected complete blocks and the tail block per query are distinct,
                # so summing their one-hot sub-block bits equals bitwise OR.
                uniq_mask = torch.zeros(u_cnt, dtype=torch.int32, device=dev)
                uniq_mask.scatter_add_(0, uniq_id, sorted_sub)

            uniq_sb = (uniq_keys >> q_bits).to(torch.int32)
            csr_q = (uniq_keys & q_mask).to(torch.int32).contiguous()

            sb_vals, sb_counts = torch.unique_consecutive(uniq_sb, return_counts=True)
            n_sb = sb_vals.numel()
            sb_offsets = torch.zeros(n_sb + 1, dtype=torch.int32, device=dev)
            sb_offsets[1:] = torch.cumsum(sb_counts, dim=0).to(torch.int32)

            if deterministic:
                # One task per superblock guarantees strictly disjoint writes without atomics.
                task_sb = sb_vals.contiguous()
                task_start = sb_offsets[:-1].contiguous()
                task_end = sb_offsets[1:].contiguous()
            else:
                n_chunks = (sb_counts + chunk_q - 1) // chunk_q
                if int(n_chunks.max().item()) == 1:
                    task_sb = sb_vals.contiguous()
                    task_start = sb_offsets[:-1].contiguous()
                    task_end = sb_offsets[1:].contiguous()
                else:
                    sb_idx = torch.repeat_interleave(
                        torch.arange(n_sb, device=dev, dtype=torch.int64), n_chunks
                    )
                    chunk_offsets = torch.zeros(n_sb, dtype=torch.int64, device=dev)
                    if n_sb > 1:
                        chunk_offsets[1:] = torch.cumsum(n_chunks[:-1], dim=0)
                    local_chunk = (
                        torch.arange(sb_idx.numel(), device=dev, dtype=torch.int64)
                        - chunk_offsets[sb_idx]
                    )
                    task_sb = sb_vals[sb_idx].contiguous()
                    base_off = sb_offsets[:-1][sb_idx]
                    end_off = sb_offsets[1:][sb_idx]
                    task_start = (base_off + local_chunk.to(torch.int32) * chunk_q).contiguous()
                    task_end = torch.minimum(task_start + chunk_q, end_off).contiguous()

            grid = (task_sb.numel(), G)
            with torch.cuda.device(dev):
                _gqa_bwd_dkv_superblk_kernel[grid](
                    query,
                    key,
                    value,
                    grad_output,
                    delta,
                    lse,
                    q_pos,
                    task_sb,
                    task_start,
                    task_end,
                    csr_q,
                    uniq_mask,
                    gk,
                    gv,
                    float(softmax_scale),
                    softmax_scale_log2,
                    int(S_kv),
                    int(b),
                    int(q_w0),
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    query.stride(3),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    key.stride(3),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    value.stride(3),
                    grad_output.stride(0),
                    grad_output.stride(1),
                    grad_output.stride(2),
                    grad_output.stride(3),
                    delta.stride(0),
                    delta.stride(1),
                    delta.stride(2),
                    lse.stride(0),
                    lse.stride(1),
                    lse.stride(2),
                    q_pos.stride(0),
                    q_pos.stride(1),
                    gk.stride(0),
                    gk.stride(1),
                    gk.stride(2),
                    gk.stride(3),
                    gv.stride(0),
                    gv.stride(1),
                    gv.stride(2),
                    gv.stride(3),
                    R=R,
                    R_PAD=r_pad,
                    C=compress_ratio,
                    SB_TOKENS=sb_tokens,
                    BQ=bq,
                    M_ROWS=m_rows,
                    HEAD_DIM=D,
                    VALUE_DIM=DV,
                    BLOCK_D=block_d,
                    BLOCK_DV=block_dv,
                    INPUT_PREC=input_prec,
                    USE_ATOMIC=not deterministic,
                    ACCUMULATE_INTO_OUT=deterministic and (q_w0 > 0),
                    num_warps=_GQAK_NUM_WARPS,
                    num_stages=csr_stages,
                )


def gqa_block_sparse_attention_backward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_blocks: Tensor,
    n_valid_blks: Tensor,
    doc_start: Tensor,
    tail_base: Tensor,
    q_pos: Tensor,
    S_kv: int,
    compress_ratio: int,
    blk_is_u16: bool,
    grad_output: Tensor,
    out: Tensor,
    lse: Tensor,
    softmax_scale: float,
    bwd_mode: str = "csr",
    doc_start_aligned: bool | None = None,
    compute_dkv: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Block-level GQA backward (BF16/FP16/FP32). Returns ``(gq [query.dtype], gk [fp32], gv [fp32])``."""
    if not HAVE_TRITON:
        raise RuntimeError("QSA Triton sparse attention requires Triton.")
    S_q, B, H, G, R, D, DV = _validate_gqak_inputs(
        query, key, value, selected_blocks, n_valid_blks, doc_start, tail_base, q_pos, S_kv
    )
    expected_out_shape = (S_q, B, H, DV)
    if tuple(out.shape) != expected_out_shape:
        raise ValueError(
            f"out shape mismatch: expected {expected_out_shape}, got {tuple(out.shape)}."
        )
    if tuple(grad_output.shape) != expected_out_shape:
        raise ValueError(
            f"grad_output shape mismatch: expected {expected_out_shape}, "
            f"got {tuple(grad_output.shape)}."
        )
    if tuple(lse.shape) != (B, S_q, H):
        raise ValueError(f"lse shape mismatch: expected {(B, S_q, H)}, got {tuple(lse.shape)}.")
    for name, tensor in (("grad_output", grad_output), ("out", out), ("lse", lse)):
        if tensor.device != query.device:
            raise ValueError(f"{name} must be on {query.device}, got {tensor.device}.")

    grad_output = grad_output.to(query.dtype).contiguous()
    gq = torch.empty_like(query)
    gk = torch.zeros_like(key, dtype=torch.float32)
    gv = torch.zeros_like(value, dtype=torch.float32)
    if S_q == 0 or B == 0:
        return gq, gk, gv
    delta = _compute_delta(grad_output, out)

    block_d = max(16, _next_pow2(D))
    block_dv = max(16, _next_pow2(DV))
    block_b, block_k = _resolve_block_b(_GQAK_BLOCK_B, compress_ratio)
    tail_n = max(16, _next_pow2(compress_ratio))
    mma_rows = max(16, _next_pow2(R))
    input_prec = "ieee" if query.dtype == torch.float32 else "tf32"
    dq_warps = 2 if (D >= 256 and R <= 8 and query.dtype != torch.float32) else _GQAK_NUM_WARPS
    bwd_stages = _gqak_num_stages(query.dtype, D, DV, compress_ratio)
    grid = (S_q, B, G)

    deterministic = torch.are_deterministic_algorithms_enabled()
    if bwd_mode not in ("csr", "atomic"):
        raise ValueError(f"Unknown bwd_mode={bwd_mode!r}; expected 'atomic' or 'csr'")

    if bwd_mode == "csr" or deterministic or not compute_dkv:
        with torch.cuda.device(query.device):
            _gqa_bwd_dq_kernel[grid](
                query,
                key,
                value,
                selected_blocks,
                n_valid_blks,
                doc_start,
                tail_base,
                q_pos,
                grad_output,
                delta,
                lse,
                gq,
                gk,
                gv,
                float(softmax_scale),
                float(softmax_scale * _LOG2E),
                int(S_kv),
                query.stride(0),
                query.stride(1),
                query.stride(2),
                query.stride(3),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                key.stride(3),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                value.stride(3),
                selected_blocks.stride(0),
                selected_blocks.stride(1),
                selected_blocks.stride(2),
                n_valid_blks.stride(0),
                n_valid_blks.stride(1),
                doc_start.stride(0),
                doc_start.stride(1),
                tail_base.stride(0),
                tail_base.stride(1),
                q_pos.stride(0),
                q_pos.stride(1),
                grad_output.stride(0),
                grad_output.stride(1),
                grad_output.stride(2),
                grad_output.stride(3),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                gq.stride(0),
                gq.stride(1),
                gq.stride(2),
                gq.stride(3),
                gk.stride(0),
                gk.stride(1),
                gk.stride(2),
                gk.stride(3),
                gv.stride(0),
                gv.stride(1),
                gv.stride(2),
                gv.stride(3),
                R=R,
                C=compress_ratio,
                HEAD_DIM=D,
                VALUE_DIM=DV,
                BLOCK_D=block_d,
                BLOCK_DV=block_dv,
                BLOCK_B=block_b,
                BLOCK_K=block_k,
                TAIL_N=tail_n,
                MMA_ROWS=mma_rows,
                BLK_IS_U16=blk_is_u16,
                INPUT_PREC=input_prec,
                WRITE_TAIL_DKV=compute_dkv and (not deterministic),
                num_warps=dq_warps,
                num_stages=bwd_stages,
            )
        if compute_dkv:
            _gqa_bwd_dkv_csr_waves(
                query,
                key,
                value,
                selected_blocks,
                n_valid_blks,
                doc_start,
                tail_base,
                q_pos,
                grad_output,
                delta,
                lse,
                gk,
                gv,
                S_kv,
                compress_ratio,
                blk_is_u16,
                softmax_scale,
                doc_start_aligned=doc_start_aligned,
                deterministic=deterministic,
            )
        return gq, gk, gv

    with torch.cuda.device(query.device):
        _gqa_bwd_v2_atomic_kernel[grid](
            query,
            key,
            value,
            selected_blocks,
            n_valid_blks,
            doc_start,
            tail_base,
            q_pos,
            grad_output,
            delta,
            lse,
            gq,
            gk,
            gv,
            float(softmax_scale),
            float(softmax_scale * _LOG2E),
            int(S_kv),
            query.stride(0),
            query.stride(1),
            query.stride(2),
            query.stride(3),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            key.stride(3),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            value.stride(3),
            selected_blocks.stride(0),
            selected_blocks.stride(1),
            selected_blocks.stride(2),
            n_valid_blks.stride(0),
            n_valid_blks.stride(1),
            doc_start.stride(0),
            doc_start.stride(1),
            tail_base.stride(0),
            tail_base.stride(1),
            q_pos.stride(0),
            q_pos.stride(1),
            grad_output.stride(0),
            grad_output.stride(1),
            grad_output.stride(2),
            grad_output.stride(3),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            gq.stride(0),
            gq.stride(1),
            gq.stride(2),
            gq.stride(3),
            gk.stride(0),
            gk.stride(1),
            gk.stride(2),
            gk.stride(3),
            gv.stride(0),
            gv.stride(1),
            gv.stride(2),
            gv.stride(3),
            R=R,
            C=compress_ratio,
            HEAD_DIM=D,
            VALUE_DIM=DV,
            BLOCK_D=block_d,
            BLOCK_DV=block_dv,
            BLOCK_B=block_b,
            BLOCK_K=block_k,
            TAIL_N=tail_n,
            MMA_ROWS=mma_rows,
            BLK_IS_U16=blk_is_u16,
            INPUT_PREC=input_prec,
            num_warps=_GQAK_NUM_WARPS,
            num_stages=bwd_stages,
        )
    return gq, gk, gv


class GQABlockSparseAttention(torch.autograd.Function):
    """Autograd wrapper around the Triton block-level BF16 GQA kernels."""

    @staticmethod
    def forward(
        ctx,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        selected_blocks: Tensor,
        n_valid_blks: Tensor,
        doc_start: Tensor,
        tail_base: Tensor,
        q_pos: Tensor,
        S_kv: int,
        compress_ratio: int,
        blk_is_u16: bool,
        softmax_scale: float,
        bwd_mode: str = "csr",
        doc_start_aligned: bool | None = None,
    ) -> Tensor:
        """Forward pass saving inputs and LSE for sparse backward."""
        out, lse = gqa_block_sparse_attention_forward(
            query,
            key,
            value,
            selected_blocks,
            n_valid_blks,
            doc_start,
            tail_base,
            q_pos,
            S_kv,
            compress_ratio,
            blk_is_u16,
            softmax_scale,
        )
        ctx.save_for_backward(
            query, key, value, selected_blocks, n_valid_blks, doc_start, tail_base, q_pos, out, lse
        )
        ctx.S_kv = S_kv
        ctx.compress_ratio = compress_ratio
        ctx.blk_is_u16 = blk_is_u16
        ctx.softmax_scale = softmax_scale
        ctx.bwd_mode = bwd_mode
        ctx.doc_start_aligned = doc_start_aligned
        return out

    @staticmethod
    def backward(ctx, grad_output: Tensor | None):
        """Backward pass computing gradients for inputs that require grad."""
        if grad_output is None:
            return (None,) * 14
        needs_q, needs_k, needs_v = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.needs_input_grad[2],
        )
        if not (needs_q or needs_k or needs_v):
            return (None,) * 14
        (
            query,
            key,
            value,
            selected_blocks,
            n_valid_blks,
            doc_start,
            tail_base,
            q_pos,
            out,
            lse,
        ) = ctx.saved_tensors
        gq, gk, gv = gqa_block_sparse_attention_backward(
            query,
            key,
            value,
            selected_blocks,
            n_valid_blks,
            doc_start,
            tail_base,
            q_pos,
            ctx.S_kv,
            ctx.compress_ratio,
            ctx.blk_is_u16,
            grad_output,
            out,
            lse,
            ctx.softmax_scale,
            bwd_mode=ctx.bwd_mode,
            doc_start_aligned=ctx.doc_start_aligned,
            compute_dkv=needs_k or needs_v,
        )
        return (
            gq if needs_q else None,
            gk.to(key.dtype) if needs_k else None,
            gv.to(value.dtype) if needs_v else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


__all__ = [
    "GQABlockSparseAttention",
    "HAVE_TRITON",
    "QSACompactSelection",
    "build_dense_mask_from_compact",
    "clear_indexer_plan_cache",
    "gqa_block_sparse_attention_backward",
    "gqa_block_sparse_attention_forward",
    "select_document_blocks_compact",
]
