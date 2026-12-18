# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Iter 13 — 4-Token-Unrolled Single-Doc Fast-Path Shift-Register Fused Varlen Strided
QKV CausalConv1D (W=4) + SiLU + CP Halo for NVIDIA B200 (HBM3e Roofline).

Key B200 Hardware Insights:
  1. In `[T, 5, H, D]` THD layout, `stride_t = 5*H*D*2B = 120 KB` (at H=96, D=128), so tiling
     along `T` busts L1 across the 4 conv taps. Streaming `t` through a 1.0x HBM shift-register
     `(x0, x1, x2)` eliminates 4x HBM read amplification.
  2. Single-Doc Fast Path (`doc_start[t_start] == doc_start[t_end - 1]`, true for >99% of tiles):
     - Eliminates ALL per-token `doc_start` loads, `tl.where` masks, and inner-loop `if` branches.
     - Unrolls 4 tokens per loop iteration (matching `W=4` period): issues 4 parallel `LDG`s in
       forward (8 parallel `LDG`s in backward) and 4 parallel `STG`s, eliminating shift-register
       moves and maximizing B200 HBM3e memory-level parallelism!
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _build_doc_bounds_kernel(
    cu_ptr,
    doc_start_ptr,
    N_DOCS,
    BLOCK_T: tl.constexpr,
):
    doc = tl.program_id(0)
    if doc >= N_DOCS:
        return
    s = tl.load(cu_ptr + doc)
    e = tl.load(cu_ptr + doc + 1)
    offs = s + tl.arange(0, BLOCK_T)
    while tl.min(offs, axis=0) < e:
        mask = offs < e
        tl.store(doc_start_ptr + offs, s, mask=mask)
        offs += BLOCK_T


def _compute_doc_starts(cu_seqlens: torch.Tensor, T: int) -> torch.Tensor:
    n_docs = cu_seqlens.shape[0] - 1
    doc_start = torch.empty((T,), dtype=torch.int32, device=cu_seqlens.device)
    _build_doc_bounds_kernel[(n_docs,)](cu_seqlens, doc_start, n_docs, BLOCK_T=1024)
    return doc_start


@triton.jit
def _load_tap_init_vec(
    X_ptr,
    HALO_ptr,
    t_idx,
    dstart0,
    x_base_off,
    stride_x_t,
    s,
    h0,
    offs_hd,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    HAS_HALO: tl.constexpr,
):
    if t_idx >= dstart0:
        return tl.load(X_ptr + t_idx * stride_x_t + x_base_off + offs_hd).to(tl.float32)
    if HAS_HALO:
        if (dstart0 == 0) and (t_idx < 0):
            h_idx = t_idx + 3
            return tl.load(HALO_ptr + ((s * 3 + h_idx) * H + h0) * D + offs_hd).to(tl.float32)
    return tl.zeros([BLOCK_HD], dtype=tl.float32)


@triton.jit
def _qkv_conv1d_fwd_sr_kernel(
    X_ptr,
    W_ptr,       # [3, H, D, 4]
    B_ptr,       # [3, H, D]
    HALO_ptr,    # [3, 3, H, D]
    OUT_ptr,     # [T, 3, H, D]
    DOC_START_ptr,
    stride_x_t,
    stride_x_s,
    stride_o_t,
    stride_o_s,
    T,
    TILE_T,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_HALO: tl.constexpr,
    APPLY_SILU: tl.constexpr,
):
    """4-token-unrolled Single-Doc Fast-Path + varlen fallback shift-register forward."""
    pid_t = tl.program_id(0)
    pid_sh = tl.program_id(1)
    n_hblk = H // BLOCK_H
    s = pid_sh // n_hblk
    h0 = (pid_sh % n_hblk) * BLOCK_H

    t_start = pid_t * TILE_T
    if t_start >= T:
        return
    t_end = tl.minimum(t_start + TILE_T, T)

    offs_hd = tl.arange(0, BLOCK_HD)
    w_base = (s * H + h0) * D * 4
    w0 = tl.load(W_ptr + w_base + offs_hd * 4 + 0).to(tl.float32)
    w1 = tl.load(W_ptr + w_base + offs_hd * 4 + 1).to(tl.float32)
    w2 = tl.load(W_ptr + w_base + offs_hd * 4 + 2).to(tl.float32)
    w3 = tl.load(W_ptr + w_base + offs_hd * 4 + 3).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(B_ptr + (s * H + h0) * D + offs_hd).to(tl.float32)
    else:
        bias = tl.zeros([BLOCK_HD], dtype=tl.float32)

    x_base = s * stride_x_s + h0 * D
    o_base = s * stride_o_s + h0 * D

    dstart0 = tl.load(DOC_START_ptr + t_start)
    dstart_last = tl.load(DOC_START_ptr + t_end - 1)
    x0 = _load_tap_init_vec(X_ptr, HALO_ptr, t_start - 3, dstart0, x_base, stride_x_t, s, h0, offs_hd, H, D, BLOCK_HD, HAS_HALO)
    x1 = _load_tap_init_vec(X_ptr, HALO_ptr, t_start - 2, dstart0, x_base, stride_x_t, s, h0, offs_hd, H, D, BLOCK_HD, HAS_HALO)
    x2 = _load_tap_init_vec(X_ptr, HALO_ptr, t_start - 1, dstart0, x_base, stride_x_t, s, h0, offs_hd, H, D, BLOCK_HD, HAS_HALO)

    if dstart0 == dstart_last:
        # ---- Single-Doc Fast Path: 4-token unrolled, 0 doc_start loads, 0 masks ----
        n_tok = t_end - t_start
        t_vec_end = t_start + (n_tok // 4) * 4
        x_ptr0 = X_ptr + t_start * stride_x_t + x_base + offs_hd
        o_ptr0 = OUT_ptr + t_start * stride_o_t + o_base + offs_hd
        for _ in tl.range(t_start, t_vec_end, 4, num_stages=2):
            x3 = tl.load(x_ptr0).to(tl.float32)
            x4 = tl.load(x_ptr0 + stride_x_t).to(tl.float32)
            x5 = tl.load(x_ptr0 + 2 * stride_x_t).to(tl.float32)
            x6 = tl.load(x_ptr0 + 3 * stride_x_t).to(tl.float32)

            u0 = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + bias
            u1 = x1 * w0 + x2 * w1 + x3 * w2 + x4 * w3 + bias
            u2 = x2 * w0 + x3 * w1 + x4 * w2 + x5 * w3 + bias
            u3 = x3 * w0 + x4 * w1 + x5 * w2 + x6 * w3 + bias
            if APPLY_SILU:
                y0 = u0 * tl.sigmoid(u0)
                y1 = u1 * tl.sigmoid(u1)
                y2 = u2 * tl.sigmoid(u2)
                y3 = u3 * tl.sigmoid(u3)
            else:
                y0, y1, y2, y3 = u0, u1, u2, u3
            tl.store(o_ptr0, y0.to(OUT_ptr.dtype.element_ty))
            tl.store(o_ptr0 + stride_o_t, y1.to(OUT_ptr.dtype.element_ty))
            tl.store(o_ptr0 + 2 * stride_o_t, y2.to(OUT_ptr.dtype.element_ty))
            tl.store(o_ptr0 + 3 * stride_o_t, y3.to(OUT_ptr.dtype.element_ty))

            x0 = x4
            x1 = x5
            x2 = x6
            x_ptr0 += 4 * stride_x_t
            o_ptr0 += 4 * stride_o_t

        for t in range(t_vec_end, t_end):
            x3 = tl.load(X_ptr + t * stride_x_t + x_base + offs_hd).to(tl.float32)
            u = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + bias
            y = u * tl.sigmoid(u) if APPLY_SILU else u
            tl.store(OUT_ptr + t * stride_o_t + o_base + offs_hd, y.to(OUT_ptr.dtype.element_ty))
            x0 = x1
            x1 = x2
            x2 = x3
    else:
        for t in tl.range(t_start, t_end, num_stages=3):
            ds = tl.load(DOC_START_ptr + t)
            keep = (t == t_start) | (t != ds)
            x0 = tl.where(keep, x0, 0.0)
            x1 = tl.where(keep, x1, 0.0)
            x2 = tl.where(keep, x2, 0.0)
            x3 = tl.load(X_ptr + t * stride_x_t + x_base + offs_hd).to(tl.float32)
            u = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + bias
            y = u * tl.sigmoid(u) if APPLY_SILU else u
            tl.store(OUT_ptr + t * stride_o_t + o_base + offs_hd, y.to(OUT_ptr.dtype.element_ty))
            x0 = x1
            x1 = x2
            x2 = x3


@triton.jit
def _qkv_conv1d_bwd_sr_kernel(
    DY_ptr,
    X_ptr,
    W_ptr,
    B_ptr,
    HALO_ptr,
    DX_ptr,
    DW_PART_ptr,    # [3 * n_hblk, GRID_T, BLOCK_HD, 4] fp32
    DB_PART_ptr,    # [3 * n_hblk, GRID_T, BLOCK_HD] fp32
    DHALO_ptr,      # [3, 3, H, D] fp32
    DOC_START_ptr,
    stride_dy_t,
    stride_dy_s,
    stride_x_t,
    stride_x_s,
    stride_dx_t,
    stride_dx_s,
    T,
    TILE_T,
    GRID_T,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_HALO: tl.constexpr,
    APPLY_SILU: tl.constexpr,
):
    """4-token-unrolled Single-Doc Fast-Path + varlen fallback shift-register backward."""
    pid_t = tl.program_id(0)
    pid_sh = tl.program_id(1)
    n_hblk = H // BLOCK_H
    s = pid_sh // n_hblk
    h0 = (pid_sh % n_hblk) * BLOCK_H

    offs_hd = tl.arange(0, BLOCK_HD)
    zeros = tl.zeros([BLOCK_HD], dtype=tl.float32)
    t_start = pid_t * TILE_T
    if t_start >= T:
        part_base = (pid_sh * GRID_T + pid_t) * 4 * BLOCK_HD
        tl.store(DW_PART_ptr + part_base + 0 * BLOCK_HD + offs_hd, zeros)
        tl.store(DW_PART_ptr + part_base + 1 * BLOCK_HD + offs_hd, zeros)
        tl.store(DW_PART_ptr + part_base + 2 * BLOCK_HD + offs_hd, zeros)
        tl.store(DW_PART_ptr + part_base + 3 * BLOCK_HD + offs_hd, zeros)
        if HAS_BIAS:
            tl.store(DB_PART_ptr + (pid_sh * GRID_T + pid_t) * BLOCK_HD + offs_hd, zeros)
        return
    t_end = tl.minimum(t_start + TILE_T, T)

    w_base = (s * H + h0) * D * 4
    w0 = tl.load(W_ptr + w_base + offs_hd * 4 + 0).to(tl.float32)
    w1 = tl.load(W_ptr + w_base + offs_hd * 4 + 1).to(tl.float32)
    w2 = tl.load(W_ptr + w_base + offs_hd * 4 + 2).to(tl.float32)
    w3 = tl.load(W_ptr + w_base + offs_hd * 4 + 3).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(B_ptr + (s * H + h0) * D + offs_hd).to(tl.float32)
    else:
        bias = zeros

    x_base = s * stride_x_s + h0 * D
    dy_base = s * stride_dy_s + h0 * D
    dx_base = s * stride_dx_s + h0 * D

    dstart0 = tl.load(DOC_START_ptr + t_start)
    dstart_last = tl.load(DOC_START_ptr + t_end - 1)
    x0 = _load_tap_init_vec(X_ptr, HALO_ptr, t_start - 3, dstart0, x_base, stride_x_t, s, h0, offs_hd, H, D, BLOCK_HD, HAS_HALO)
    x1 = _load_tap_init_vec(X_ptr, HALO_ptr, t_start - 2, dstart0, x_base, stride_x_t, s, h0, offs_hd, H, D, BLOCK_HD, HAS_HALO)
    x2 = _load_tap_init_vec(X_ptr, HALO_ptr, t_start - 1, dstart0, x_base, stride_x_t, s, h0, offs_hd, H, D, BLOCK_HD, HAS_HALO)

    dw0 = zeros
    dw1 = zeros
    dw2 = zeros
    dw3 = zeros
    db = zeros
    dh0 = zeros
    dh1 = zeros
    dh2 = zeros

    dx_m3 = zeros
    dx_m2 = zeros
    dx_m1 = zeros

    is_halo_tile0 = HAS_HALO and (pid_t == 0)
    use_fast = (dstart0 == dstart_last) and (t_end - t_start >= 7) and (not is_halo_tile0)

    if use_fast:
        # ---- 1. Prologue: 3 tokens (t_start, t_start+1, t_start+2) ----
        for k in tl.static_range(3):
            tk = t_start + k
            x3 = tl.load(X_ptr + tk * stride_x_t + x_base + offs_hd).to(tl.float32)
            dy = tl.load(DY_ptr + tk * stride_dy_t + dy_base + offs_hd).to(tl.float32)
            if APPLY_SILU:
                u = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + bias
                sig = tl.sigmoid(u)
                du = dy * sig * (1.0 + u * (1.0 - sig))
            else:
                du = dy
            dw0 += du * x0
            dw1 += du * x1
            dw2 += du * x2
            dw3 += du * x3
            if HAS_BIAS:
                db += du
            dx_m3 += du * w0
            dx_m2 += du * w1
            dx_m1 += du * w2
            dx_cur = du * w3
            x0, x1, x2 = x1, x2, x3
            dx_m3, dx_m2, dx_m1 = dx_m2, dx_m1, dx_cur

        # ---- 2. Hot Main Loop: 4-token unrolled, 0 doc_start loads, 0 masks, 0 branches ----
        t_main_start = t_start + 3
        n_main = t_end - t_main_start
        t_vec_end = t_main_start + (n_main // 4) * 4
        x_p = X_ptr + t_main_start * stride_x_t + x_base + offs_hd
        dy_p = DY_ptr + t_main_start * stride_dy_t + dy_base + offs_hd
        dx_p = DX_ptr + t_start * stride_dx_t + dx_base + offs_hd

        for _ in tl.range(t_main_start, t_vec_end, 4, num_stages=2):
            x3 = tl.load(x_p).to(tl.float32)
            x4 = tl.load(x_p + stride_x_t).to(tl.float32)
            x5 = tl.load(x_p + 2 * stride_x_t).to(tl.float32)
            x6 = tl.load(x_p + 3 * stride_x_t).to(tl.float32)
            dy0 = tl.load(dy_p).to(tl.float32)
            dy1 = tl.load(dy_p + stride_dy_t).to(tl.float32)
            dy2 = tl.load(dy_p + 2 * stride_dy_t).to(tl.float32)
            dy3 = tl.load(dy_p + 3 * stride_dy_t).to(tl.float32)

            if APPLY_SILU:
                u0 = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + bias
                u1 = x1 * w0 + x2 * w1 + x3 * w2 + x4 * w3 + bias
                u2 = x2 * w0 + x3 * w1 + x4 * w2 + x5 * w3 + bias
                u3 = x3 * w0 + x4 * w1 + x5 * w2 + x6 * w3 + bias
                s0 = tl.sigmoid(u0)
                s1 = tl.sigmoid(u1)
                s2 = tl.sigmoid(u2)
                s3 = tl.sigmoid(u3)
                du0 = dy0 * s0 * (1.0 + u0 * (1.0 - s0))
                du1 = dy1 * s1 * (1.0 + u1 * (1.0 - s1))
                du2 = dy2 * s2 * (1.0 + u2 * (1.0 - s2))
                du3 = dy3 * s3 * (1.0 + u3 * (1.0 - s3))
            else:
                du0, du1, du2, du3 = dy0, dy1, dy2, dy3

            dw0 += du0 * x0 + du1 * x1 + du2 * x2 + du3 * x3
            dw1 += du0 * x1 + du1 * x2 + du2 * x3 + du3 * x4
            dw2 += du0 * x2 + du1 * x3 + du2 * x4 + du3 * x5
            dw3 += du0 * x3 + du1 * x4 + du2 * x5 + du3 * x6
            if HAS_BIAS:
                db += du0 + du1 + du2 + du3

            out0 = dx_m3 + du0 * w0
            out1 = dx_m2 + du0 * w1 + du1 * w0
            out2 = dx_m1 + du0 * w2 + du1 * w1 + du2 * w0
            out3 = du0 * w3 + du1 * w2 + du2 * w1 + du3 * w0

            tl.store(dx_p, out0.to(DX_ptr.dtype.element_ty))
            tl.store(dx_p + stride_dx_t, out1.to(DX_ptr.dtype.element_ty))
            tl.store(dx_p + 2 * stride_dx_t, out2.to(DX_ptr.dtype.element_ty))
            tl.store(dx_p + 3 * stride_dx_t, out3.to(DX_ptr.dtype.element_ty))

            dx_m3 = du1 * w3 + du2 * w2 + du3 * w1
            dx_m2 = du2 * w3 + du3 * w2
            dx_m1 = du3 * w3
            x0, x1, x2 = x4, x5, x6
            x_p += 4 * stride_x_t
            dy_p += 4 * stride_dy_t
            dx_p += 4 * stride_dx_t

        # ---- 3. Remainder (0..3 tokens) ----
        for t in range(t_vec_end, t_end):
            x3 = tl.load(X_ptr + t * stride_x_t + x_base + offs_hd).to(tl.float32)
            dy = tl.load(DY_ptr + t * stride_dy_t + dy_base + offs_hd).to(tl.float32)
            if APPLY_SILU:
                u = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + bias
                sig = tl.sigmoid(u)
                du = dy * sig * (1.0 + u * (1.0 - sig))
            else:
                du = dy
            dw0 += du * x0
            dw1 += du * x1
            dw2 += du * x2
            dw3 += du * x3
            if HAS_BIAS:
                db += du
            out_m3 = dx_m3 + du * w0
            tl.store(DX_ptr + (t - 3) * stride_dx_t + dx_base + offs_hd, out_m3.to(DX_ptr.dtype.element_ty))
            dx_m3 = dx_m2 + du * w1
            dx_m2 = dx_m1 + du * w2
            dx_m1 = du * w3
            x0, x1, x2 = x1, x2, x3

        # ---- 4. Epilogue: 3 halo tokens (t_end, t_end+1, t_end+2) with doc-boundary check ----
        for k in tl.static_range(3):
            t = t_end + k
            in_t = t < T
            ds = tl.load(DOC_START_ptr + t, mask=in_t, other=0)
            keep = t != ds
            x0 = tl.where(keep, x0, 0.0)
            x1 = tl.where(keep, x1, 0.0)
            x2 = tl.where(keep, x2, 0.0)
            x3 = tl.load(X_ptr + t * stride_x_t + x_base + offs_hd, mask=in_t, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + t * stride_dy_t + dy_base + offs_hd, mask=in_t, other=0.0).to(tl.float32)
            if APPLY_SILU:
                u = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + bias
                sig = tl.sigmoid(u)
                du = dy * sig * (1.0 + u * (1.0 - sig))
            else:
                du = dy
            du = tl.where(in_t, du, 0.0)
            dx_m3 += tl.where(in_t & (t - 3 >= ds), du * w0, 0.0)
            dx_m2 += tl.where(in_t & (t - 2 >= ds), du * w1, 0.0)
            dx_m1 += tl.where(in_t & (t - 1 >= ds), du * w2, 0.0)
            dx_cur = du * w3
            tl.store(DX_ptr + (t - 3) * stride_dx_t + dx_base + offs_hd, dx_m3.to(DX_ptr.dtype.element_ty))
            x0, x1, x2 = x1, x2, x3
            dx_m3, dx_m2, dx_m1 = dx_m2, dx_m1, dx_cur
    else:
        # ---- General Varlen + Halo Fallback Path ----
        for t in tl.range(t_start, t_end + 3, num_stages=3):
            in_t = t < T
            ds = tl.load(DOC_START_ptr + t, mask=in_t, other=0)
            keep = (t == t_start) | (t != ds)
            x0 = tl.where(keep, x0, 0.0)
            x1 = tl.where(keep, x1, 0.0)
            x2 = tl.where(keep, x2, 0.0)
            x3 = tl.load(X_ptr + t * stride_x_t + x_base + offs_hd, mask=in_t, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + t * stride_dy_t + dy_base + offs_hd, mask=in_t, other=0.0).to(tl.float32)
            if APPLY_SILU:
                u = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + bias
                sig = tl.sigmoid(u)
                du = dy * sig * (1.0 + u * (1.0 - sig))
            else:
                du = dy
            du = tl.where(in_t, du, 0.0)

            own = t < t_end
            du_own = tl.where(own, du, 0.0)
            dw0 += du_own * x0
            dw1 += du_own * x1
            dw2 += du_own * x2
            dw3 += du_own * x3
            if HAS_BIAS:
                db += du_own
            if HAS_HALO and (pid_t == 0):
                m0 = own & (ds == 0) & (t == 0)
                m1 = own & (ds == 0) & (t == 1)
                m2 = own & (ds == 0) & (t == 2)
                dh0 += tl.where(m0, du * w0, 0.0)
                dh1 += tl.where(m0, du * w1, 0.0) + tl.where(m1, du * w0, 0.0)
                dh2 += tl.where(m0, du * w2, 0.0) + tl.where(m1, du * w1, 0.0) + tl.where(m2, du * w0, 0.0)

            dx_m3 += tl.where(in_t & (t - 3 >= ds), du * w0, 0.0)
            dx_m2 += tl.where(in_t & (t - 2 >= ds), du * w1, 0.0)
            dx_m1 += tl.where(in_t & (t - 1 >= ds), du * w2, 0.0)
            dx_cur = du * w3

            x0 = x1
            x1 = x2
            x2 = x3

            t_out = t - 3
            if t_out >= t_start:
                tl.store(DX_ptr + t_out * stride_dx_t + dx_base + offs_hd, dx_m3.to(DX_ptr.dtype.element_ty))

            dx_m3 = dx_m2
            dx_m2 = dx_m1
            dx_m1 = dx_cur

    part_base = (pid_sh * GRID_T + pid_t) * 4 * BLOCK_HD
    tl.store(DW_PART_ptr + part_base + 0 * BLOCK_HD + offs_hd, dw0)
    tl.store(DW_PART_ptr + part_base + 1 * BLOCK_HD + offs_hd, dw1)
    tl.store(DW_PART_ptr + part_base + 2 * BLOCK_HD + offs_hd, dw2)
    tl.store(DW_PART_ptr + part_base + 3 * BLOCK_HD + offs_hd, dw3)
    if HAS_BIAS:
        tl.store(DB_PART_ptr + (pid_sh * GRID_T + pid_t) * BLOCK_HD + offs_hd, db)
    if HAS_HALO and (pid_t == 0):
        tl.store(DHALO_ptr + ((s * 3 + 0) * H + h0) * D + offs_hd, dh0)
        tl.store(DHALO_ptr + ((s * 3 + 1) * H + h0) * D + offs_hd, dh1)
        tl.store(DHALO_ptr + ((s * 3 + 2) * H + h0) * D + offs_hd, dh2)


@triton.jit
def _reduce_dw_db_kernel(
    DW_PART_ptr,   # [n_sh, GRID_T, 4, BLOCK_HD] fp32
    DB_PART_ptr,   # [n_sh, GRID_T, BLOCK_HD] fp32
    DW_ptr,        # [3, H, D, 4] io_dtype
    DB_ptr,        # [3, H, D] io_dtype
    GRID_T,
    BLOCK_HD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """High-occupancy (n_sh, 5) deterministic fp32->bf16 reduction of dw_part & db_part."""
    pid_sh = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs = tl.arange(0, BLOCK_HD)
    acc = tl.zeros([BLOCK_HD], dtype=tl.float32)

    if pid_k < 4:
        base_w = (pid_sh * GRID_T * 4 + pid_k) * BLOCK_HD + offs
        for gt in tl.range(0, GRID_T, num_stages=3):
            acc += tl.load(DW_PART_ptr + base_w + gt * 4 * BLOCK_HD)
        tl.store(DW_ptr + pid_sh * BLOCK_HD * 4 + offs * 4 + pid_k, acc.to(DW_ptr.dtype.element_ty))
    else:
        if HAS_BIAS:
            base_b = pid_sh * GRID_T * BLOCK_HD + offs
            for gt in tl.range(0, GRID_T, num_stages=3):
                acc += tl.load(DB_PART_ptr + base_b + gt * BLOCK_HD)
            tl.store(DB_ptr + pid_sh * BLOCK_HD + offs, acc.to(DB_ptr.dtype.element_ty))


def _pick_block_h(H: int) -> int:
    bh = int(os.environ.get("KDA_CONV_BH", "2"))
    if bh > 1 and H % bh == 0:
        return bh
    return 1


def fused_qkv_conv1d_fwd_raw(
    x_fused: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    *,
    halo: Optional[torch.Tensor] = None,
    apply_silu: bool = True,
    out: Optional[torch.Tensor] = None,
    doc_bounds: Optional[Tuple[torch.Tensor, ...]] = None,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    T, slots, H, D = x_fused.shape
    assert slots >= 3 and x_fused.stride(-1) == 1 and x_fused.stride(2) == D
    assert weight.shape == (3, H, D, 4) and weight.is_contiguous()
    if doc_bounds is None:
        doc_start = _compute_doc_starts(cu_seqlens, T)
        doc_bounds = (doc_start, doc_start)
    doc_start = doc_bounds[0]
    if out is None:
        out = torch.empty((T, 3, H, D), dtype=x_fused.dtype, device=x_fused.device)

    block_h = _pick_block_h(H)
    block_hd = block_h * D
    n_sh = 3 * (H // block_h)
    tile_t = int(os.environ.get("KDA_CONV_TT_FWD", "64"))
    grid_t = triton.cdiv(T, tile_t)
    num_warps = int(os.environ.get("KDA_CONV_NW_FWD", str(2 if block_h >= 2 else 1)))

    _qkv_conv1d_fwd_sr_kernel[(grid_t, n_sh)](
        x_fused,
        weight,
        bias if bias is not None else weight,
        halo if halo is not None else weight,
        out,
        doc_start,
        x_fused.stride(0), x_fused.stride(1),
        out.stride(0), out.stride(1),
        T, tile_t,
        H=H, D=D, BLOCK_H=block_h, BLOCK_HD=block_hd,
        HAS_BIAS=bias is not None,
        HAS_HALO=halo is not None,
        APPLY_SILU=bool(apply_silu),
        num_warps=num_warps,
    )
    return out, doc_bounds


def fused_qkv_conv1d_bwd_raw(
    dy: torch.Tensor,
    x_fused: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    doc_bounds: Tuple[torch.Tensor, ...],
    *,
    halo: Optional[torch.Tensor] = None,
    apply_silu: bool = True,
    dx_out: Optional[torch.Tensor] = None,
    in_place_dy: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    T, slots, H, D = x_fused.shape
    doc_start = doc_bounds[0]
    block_h = _pick_block_h(H)
    block_hd = block_h * D
    n_sh = 3 * (H // block_h)
    target_ctas = int(os.environ.get("KDA_CONV_BWD_CTAS", str(max(148 * 64, n_sh))))
    grid_t = max(1, min(triton.cdiv(T, 128), triton.cdiv(target_ctas, n_sh)))
    tile_t = triton.cdiv(T, grid_t)
    num_warps = int(os.environ.get("KDA_CONV_NW_BWD", str(4 if block_h >= 2 else 2)))

    dx = dx_out if dx_out is not None else torch.empty((T, 3, H, D), dtype=x_fused.dtype, device=x_fused.device)
    dw_part = torch.empty((n_sh, grid_t, 4, block_hd), dtype=torch.float32, device=x_fused.device)
    db_part = torch.empty((n_sh, grid_t, block_hd), dtype=torch.float32, device=x_fused.device) if bias is not None else dw_part
    dhalo = torch.zeros((3, 3, H, D), dtype=torch.float32, device=x_fused.device) if halo is not None else dw_part

    _qkv_conv1d_bwd_sr_kernel[(grid_t, n_sh)](
        dy,
        x_fused,
        weight,
        bias if bias is not None else weight,
        halo if halo is not None else weight,
        dx,
        dw_part,
        db_part,
        dhalo,
        doc_start,
        dy.stride(0), dy.stride(1),
        x_fused.stride(0), x_fused.stride(1),
        dx.stride(0), dx.stride(1),
        T, tile_t, grid_t,
        H=H, D=D, BLOCK_H=block_h, BLOCK_HD=block_hd,
        HAS_BIAS=bias is not None,
        HAS_HALO=halo is not None,
        APPLY_SILU=bool(apply_silu),
        num_warps=num_warps,
    )
    dw = torch.empty_like(weight)
    db = torch.empty_like(bias) if bias is not None else None
    n_k = 5 if bias is not None else 4
    _reduce_dw_db_kernel[(n_sh, n_k)](
        dw_part,
        db_part,
        dw,
        db if db is not None else dw,
        grid_t,
        BLOCK_HD=block_hd,
        HAS_BIAS=bias is not None,
        num_warps=2 if block_h >= 2 else 1,
    )
    dhalo_ret = dhalo.to(halo.dtype) if halo is not None else None
    return dx, dw, db, dhalo_ret


class _FusedStridedQKVConv1DFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_fused: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        halo: Optional[torch.Tensor],
        cu_seqlens: torch.Tensor,
        apply_silu: bool,
    ) -> torch.Tensor:
        out, doc_bounds = fused_qkv_conv1d_fwd_raw(
            x_fused, weight, bias, cu_seqlens, halo=halo, apply_silu=apply_silu
        )
        ctx.save_for_backward(x_fused, weight, bias, halo, doc_bounds[0])
        ctx.apply_silu = apply_silu
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_fused, weight, bias, halo, doc_start = ctx.saved_tensors
        dx_out = torch.zeros_like(x_fused) if x_fused.shape[1] != 3 else None
        dx, dw, db, dhalo = fused_qkv_conv1d_bwd_raw(
            dy, x_fused, weight, bias, (doc_start,),
            halo=halo, apply_silu=ctx.apply_silu, dx_out=dx_out,
        )
        return dx, dw, db, dhalo, None, None


def fused_strided_qkv_conv1d(
    x_fused: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    *,
    halo: Optional[torch.Tensor] = None,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Fused varlen strided QKV causal conv1d (W=4) + optional SiLU with CP halo support."""
    return _FusedStridedQKVConv1DFn.apply(x_fused, weight, bias, halo, cu_seqlens, bool(apply_silu))
