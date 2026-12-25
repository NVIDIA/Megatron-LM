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

"""Triton fusions for Qwen4-Exp GDN gated output RMSNorm and GatedResidual hyper-connections."""

from __future__ import annotations

import threading
import weakref
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

_GR_TLS = threading.local()


# =============================================================================
# 1. Fused GDN Output RMSNorm + Sigmoid/SiLU Gate (zero-atomic Triton fwd + bwd)
# =============================================================================

if HAVE_TRITON:

    @triton.jit
    def _gdn_row_offset(
        row, seq_len, HEADS: tl.constexpr, stride_b, stride_s, stride_h, FLAT_TOKENS: tl.constexpr
    ):
        token = row // HEADS
        if FLAT_TOKENS:
            offset = token * stride_s
        else:
            offset = (token // seq_len) * stride_b + (token % seq_len) * stride_s
        return offset + (row % HEADS) * stride_h

    @triton.jit
    def _gdn_gated_norm_fwd_kernel(
        x_ptr,
        gate_ptr,
        weight_ptr,
        out_ptr,
        rstd_ptr,
        rows,
        seq_len,
        x_stride_b,
        x_stride_s,
        x_stride_h,
        x_stride_d,
        g_stride_b,
        g_stride_s,
        g_stride_h,
        g_stride_d,
        HEADS: tl.constexpr,
        D: tl.constexpr,
        X_CONTIG: tl.constexpr,
        G_CONTIG: tl.constexpr,
        X_FLAT_TOKENS: tl.constexpr,
        G_FLAT_TOKENS: tl.constexpr,
        X_STRIDE_D_IS_1: tl.constexpr,
        G_STRIDE_D_IS_1: tl.constexpr,
        EPS: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
        USE_SIGMOID: tl.constexpr,
        BT: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
        row_mask = row < rows
        mask = row_mask[:, None]
        d = tl.arange(0, D)
        off = row[:, None] * D + d[None, :]

        if X_CONTIG:
            xoff = off
        else:
            xrow = _gdn_row_offset(
                row, seq_len, HEADS, x_stride_b, x_stride_s, x_stride_h, X_FLAT_TOKENS
            )
            if X_STRIDE_D_IS_1:
                xoff = xrow[:, None] + d[None, :]
            else:
                xoff = xrow[:, None] + d.to(tl.int64)[None, :] * x_stride_d

        xv = tl.load(x_ptr + xoff, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + d).to(tl.float32)
        if ZERO_CENTERED:
            w = w + 1.0
        inv = tl.rsqrt(tl.sum(xv * xv, axis=1) / D + EPS)
        # Match RMSNorm's activation-dtype boundary before FP32 gating.
        norm = (xv * inv[:, None] * w[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)

        if G_CONTIG:
            goff = off
        else:
            grow = _gdn_row_offset(
                row, seq_len, HEADS, g_stride_b, g_stride_s, g_stride_h, G_FLAT_TOKENS
            )
            if G_STRIDE_D_IS_1:
                goff = grow[:, None] + d[None, :]
            else:
                goff = grow[:, None] + d.to(tl.int64)[None, :] * g_stride_d

        gv = tl.load(gate_ptr + goff, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gv)
        act = sig if USE_SIGMOID else (gv * sig)

        result = (norm * act).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + off, result, mask=mask)
        tl.store(rstd_ptr + row, inv, mask=row_mask)

    @triton.jit
    def _gdn_gated_norm_bwd_kernel(
        x_ptr,
        gate_ptr,
        weight_ptr,
        rstd_ptr,
        dy_ptr,
        dx_ptr,
        dgate_ptr,
        dw_partial_ptr,
        rows,
        seq_len,
        x_stride_b,
        x_stride_s,
        x_stride_h,
        x_stride_d,
        g_stride_b,
        g_stride_s,
        g_stride_h,
        g_stride_d,
        HEADS: tl.constexpr,
        D: tl.constexpr,
        X_CONTIG: tl.constexpr,
        G_CONTIG: tl.constexpr,
        X_FLAT_TOKENS: tl.constexpr,
        G_FLAT_TOKENS: tl.constexpr,
        X_STRIDE_D_IS_1: tl.constexpr,
        G_STRIDE_D_IS_1: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
        USE_SIGMOID: tl.constexpr,
        BT: tl.constexpr,
    ):
        tile = tl.program_id(0).to(tl.int64)
        row = tile * BT + tl.arange(0, BT)
        row_mask = row < rows
        mask = row_mask[:, None]
        d = tl.arange(0, D)
        off = row[:, None] * D + d[None, :]

        if X_CONTIG:
            xoff = off
        else:
            xrow = _gdn_row_offset(
                row, seq_len, HEADS, x_stride_b, x_stride_s, x_stride_h, X_FLAT_TOKENS
            )
            if X_STRIDE_D_IS_1:
                xoff = xrow[:, None] + d[None, :]
            else:
                xoff = xrow[:, None] + d.to(tl.int64)[None, :] * x_stride_d

        xv = tl.load(x_ptr + xoff, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + d).to(tl.float32)
        if ZERO_CENTERED:
            w = w + 1.0
        inv = tl.load(rstd_ptr + row, mask=row_mask, other=0.0)
        xn = xv * inv[:, None]
        norm = (xn * w[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)
        grad = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)

        if G_CONTIG:
            goff = off
        else:
            grow = _gdn_row_offset(
                row, seq_len, HEADS, g_stride_b, g_stride_s, g_stride_h, G_FLAT_TOKENS
            )
            if G_STRIDE_D_IS_1:
                goff = grow[:, None] + d[None, :]
            else:
                goff = grow[:, None] + d.to(tl.int64)[None, :] * g_stride_d

        gv = tl.load(gate_ptr + goff, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gv)
        if USE_SIGMOID:
            act = sig
            d_act = sig * (1.0 - sig)
        else:
            act = gv * sig
            d_act = sig * (1.0 + gv * (1.0 - sig))

        grad_norm = (grad * act).to(x_ptr.dtype.element_ty).to(tl.float32)
        grad_gate = (grad * norm) * d_act
        weighted_grad = grad_norm * w[None, :]
        dot = tl.sum(weighted_grad * xn, axis=1) / D
        grad_x = (weighted_grad - xn * dot[:, None]) * inv[:, None]

        tl.store(dx_ptr + off, grad_x.to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(dgate_ptr + off, grad_gate.to(dgate_ptr.dtype.element_ty), mask=mask)
        dw = tl.sum(tl.where(mask, grad_norm * xn, 0.0), axis=0)
        tl.store(dw_partial_ptr + tile * D + d, dw)

    @triton.jit
    def _gr_mix_fwd_kernel(
        up_ptr, xn_ptr, out_ptr, C: tl.constexpr, N: tl.constexpr, BLOCK_C: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        base_nc = row * (N * C)
        dtype = out_ptr.dtype.element_ty
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for s in tl.static_range(N):
            ptr_off = base_nc + s * C + offs_c
            u = tl.load(up_ptr + ptr_off, mask=mask_c, other=0.0).to(tl.float32)
            x = tl.load(xn_ptr + ptr_off, mask=mask_c, other=0.0).to(tl.float32)
            g = tl.sigmoid(u).to(dtype).to(tl.float32)
            p = (g * x).to(dtype).to(tl.float32)
            acc += p
        out = (acc * (1.0 / N)).to(dtype)
        tl.store(out_ptr + row * C + offs_c, out, mask=mask_c)

    @triton.jit
    def _gr_inject_fwd_kernel(
        res_ptr, inject_ptr, x_ptr, y_ptr, C: tl.constexpr, N: tl.constexpr, BLOCK_C: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        dtype = y_ptr.dtype.element_ty
        xv = tl.load(x_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        base_nc = row * (N * C)
        base_inj = row * N
        for s in tl.static_range(N):
            inj = tl.load(inject_ptr + base_inj + s).to(tl.float32)
            ptr_off = base_nc + s * C + offs_c
            res = tl.load(res_ptr + ptr_off, mask=mask_c, other=0.0).to(tl.float32)
            upd = (inj * xv).to(dtype).to(tl.float32)
            y = (res + upd).to(dtype)
            tl.store(y_ptr + ptr_off, y, mask=mask_c)

    @triton.jit
    def _gr_inject_and_norm_fwd_1cta_kernel(
        res_ptr,
        inj_ptr,
        x_ptr,
        w_norm_ptr,
        y_ptr,
        xn_ptr,
        rstd_ptr,
        eps,
        GROUPS: tl.constexpr,
        CHANNELS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_c = tl.arange(0, BLOCK)
        mask = offs_c < CHANNELS
        width: tl.constexpr = GROUPS * CHANNELS
        dtype = y_ptr.dtype.element_ty

        xv = tl.load(x_ptr + row * CHANNELS + offs_c, mask=mask, other=0.0).to(tl.float32)
        base_nc = row * width
        base_inj = row * GROUPS
        for s in tl.static_range(GROUPS):
            cols = s * CHANNELS + offs_c
            offsets = base_nc + cols
            inj = tl.load(inj_ptr + base_inj + s).to(tl.float32)
            res = tl.load(res_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            upd = (inj * xv).to(dtype).to(tl.float32)
            y_bf = (res + upd).to(dtype)
            tl.store(y_ptr + offsets, y_bf, mask=mask)

            yv = y_bf.to(tl.float32)
            gain = tl.load(w_norm_ptr + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
            rstd = tl.rsqrt(tl.sum(yv * yv, axis=0) * (1.0 / CHANNELS) + eps)
            tl.store(rstd_ptr + base_inj + s, rstd)
            xn = (yv * rstd * gain).to(xn_ptr.dtype.element_ty)
            tl.store(xn_ptr + offsets, xn, mask=mask)

    @triton.jit
    def _gr_norm_1pass_fwd_kernel(
        x_ptr,
        w_ptr,
        xn_ptr,
        rstd_ptr,
        eps,
        GROUPS: tl.constexpr,
        CHANNELS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        group = tl.program_id(1).to(tl.int64)
        channels = tl.arange(0, BLOCK)
        mask = channels < CHANNELS
        width: tl.constexpr = GROUPS * CHANNELS
        columns = group * CHANNELS + channels
        offsets = row * width + columns
        xv = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        gain = tl.load(w_ptr + columns, mask=mask, other=0.0).to(tl.float32) + 1.0
        rstd = tl.rsqrt(tl.sum(xv * xv, axis=0) * (1.0 / CHANNELS) + eps)
        tl.store(rstd_ptr + row * GROUPS + group, rstd)
        xn = (xv * rstd * gain).to(xn_ptr.dtype.element_ty)
        tl.store(xn_ptr + offsets, xn, mask=mask)

    @triton.jit
    def _gr_fwd_act_proj_kernel(
        proj_ptr,
        down_scaled_ptr,
        down_ptr,
        inj_sig_ptr,
        inject_ptr,
        PROJ_STRIDE: tl.constexpr,
        R: tl.constexpr,
        N: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_INJ: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        dtype = down_ptr.dtype.element_ty
        inv_n = 1.0 / N
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < R
        raw_r = tl.load(proj_ptr + row * PROJ_STRIDE + offs_r, mask=mask_r, other=0.0).to(
            tl.float32
        )
        scaled_r = (raw_r * inv_n).to(dtype)
        tl.store(down_scaled_ptr + row * R + offs_r, scaled_r, mask=mask_r)
        s_f = scaled_r.to(tl.float32)
        down_r = (s_f * tl.sigmoid(s_f)).to(dtype)
        tl.store(down_ptr + row * R + offs_r, down_r, mask=mask_r)
        if HAS_INJ:
            offs_n = tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            raw_n = tl.load(proj_ptr + row * PROJ_STRIDE + R + offs_n, mask=mask_n, other=0.0).to(
                tl.float32
            )
            scaled_n = (raw_n * inv_n).to(dtype).to(tl.float32)
            sig_n = tl.sigmoid(scaled_n).to(dtype)
            inj_n = (2.0 * sig_n.to(tl.float32)).to(dtype)
            tl.store(inj_sig_ptr + row * N + offs_n, sig_n, mask=mask_n)
            tl.store(inject_ptr + row * N + offs_n, inj_n, mask=mask_n)

    @triton.jit
    def _gr_mix_bwd_dup_only_kernel(
        up_ptr, xn_ptr, dout_ptr, dup_ptr, C: tl.constexpr, N: tl.constexpr, BLOCK_C: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        dtype = up_ptr.dtype.element_ty
        dout = tl.load(dout_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        d_prod = (dout * (1.0 / N)).to(dtype).to(tl.float32)
        base_nc = row * (N * C)
        for s in tl.static_range(N):
            ptr_off = base_nc + s * C + offs_c
            u = tl.load(up_ptr + ptr_off, mask=mask_c, other=0.0).to(tl.float32)
            x = tl.load(xn_ptr + ptr_off, mask=mask_c, other=0.0).to(tl.float32)
            g = tl.sigmoid(u).to(dtype).to(tl.float32)
            dg = (d_prod * x).to(dtype).to(tl.float32)
            dup = (dg * g * (1.0 - g)).to(dtype)
            tl.store(dup_ptr + ptr_off, dup, mask=mask_c)

    @triton.jit
    def _gr_bwd_prep_dproj_kernel(
        d_down_ptr,
        down_scaled_ptr,
        d_inj_ptr,
        inj_sig_ptr,
        d_proj_ptr,
        d_inj_raw_ptr,
        PROJ_STRIDE: tl.constexpr,
        R: tl.constexpr,
        N: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_INJ: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        dtype = d_proj_ptr.dtype.element_ty
        inv_n = 1.0 / N
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < R
        dd = tl.load(d_down_ptr + row * R + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        ds = tl.load(down_scaled_ptr + row * R + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        sig = tl.sigmoid(ds)
        d_scaled = (dd * (sig * (1.0 + ds * (1.0 - sig)))).to(dtype).to(tl.float32)
        d_down_raw = (d_scaled * inv_n).to(dtype)
        tl.store(d_proj_ptr + row * PROJ_STRIDE + offs_r, d_down_raw, mask=mask_r)
        if HAS_INJ:
            offs_n = tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            di = tl.load(d_inj_ptr + row * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            isig = tl.load(inj_sig_ptr + row * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            d_inj_raw = ((2.0 * inv_n) * di * isig * (1.0 - isig)).to(dtype)
            tl.store(d_proj_ptr + row * PROJ_STRIDE + R + offs_n, d_inj_raw, mask=mask_n)
            tl.store(d_inj_raw_ptr + row * N + offs_n, d_inj_raw, mask=mask_n)
            if PROJ_STRIDE > R + N:
                pad_len: tl.constexpr = PROJ_STRIDE - R - N
                offs_p = tl.arange(0, 32)
                mask_p = offs_p < pad_len
                tl.store(
                    d_proj_ptr + row * PROJ_STRIDE + R + N + offs_p,
                    tl.zeros([32], dtype=dtype),
                    mask=mask_p,
                )

    @triton.jit
    def _gr_mega_norm_bwd_kernel(
        x_ptr,
        w_norm_ptr,
        rstd_ptr,
        dxn_down_ptr,
        up_ptr,
        dout_ptr,
        d_inj_raw_ptr,
        w_inj_ptr,
        d_res_ptr,
        dx_ptr,
        dw_norm_part_ptr,
        rows_count,
        GROUPS: tl.constexpr,
        CHANNELS: tl.constexpr,
        BLOCK: tl.constexpr,
        HAS_INJ: tl.constexpr,
        HAS_DRES: tl.constexpr,
    ):
        partition = tl.program_id(0)
        partitions = tl.num_programs(0)
        group = tl.program_id(1)
        channels = tl.arange(0, BLOCK)
        mask = channels < CHANNELS
        width: tl.constexpr = GROUPS * CHANNELS
        columns = group * CHANNELS + channels
        dtype = dx_ptr.dtype.element_ty

        gain = tl.load(w_norm_ptr + columns, mask=mask, other=0.0).to(tl.float32) + 1.0
        dw_norm_acc = tl.zeros([BLOCK], dtype=tl.float32)

        rows_per_split = tl.cdiv(rows_count, partitions)
        row_begin = partition * rows_per_split
        row_end = tl.minimum(row_begin + rows_per_split, rows_count)
        for row in range(row_begin, row_end):
            row64 = row.to(tl.int64)
            offsets = row64 * width + columns
            values = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row64 * GROUPS + group)
            normalized = values * rstd
            dxn = tl.load(dxn_down_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            dout_v = tl.load(dout_ptr + row64 * CHANNELS + channels, mask=mask, other=0.0).to(
                tl.float32
            )
            d_prod = (dout_v * (1.0 / GROUPS)).to(dtype).to(tl.float32)
            g_sig = tl.sigmoid(u).to(dtype).to(tl.float32)
            dxn = dxn + (d_prod * g_sig).to(dtype).to(tl.float32)
            if HAS_INJ:
                ib = row64 * GROUPS
                dxn_inj = tl.zeros([BLOCK], dtype=tl.float32)
                for j in tl.static_range(GROUPS):
                    dj = tl.load(d_inj_raw_ptr + ib + j).to(tl.float32)
                    wj = tl.load(w_inj_ptr + j * width + columns, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    dxn_inj += dj * wj
                dxn = dxn + dxn_inj.to(dtype).to(tl.float32)
            scaled = dxn * gain
            projection = tl.sum(scaled * normalized, axis=0) * (1.0 / CHANNELS)
            dx_val = (rstd * (scaled - normalized * projection)).to(dtype)
            if HAS_DRES:
                dres = tl.load(d_res_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                dx_val = (dx_val.to(tl.float32) + dres).to(dtype)
            tl.store(dx_ptr + offsets, dx_val, mask=mask)
            dw_norm_acc += dxn * normalized
        tl.store(
            dw_norm_part_ptr + partition.to(tl.int64) * width + columns, dw_norm_acc, mask=mask
        )

    @triton.jit
    def _gr_dw_norm_reduce_kernel(partial_ptr, dw_ptr, partitions, width, BLOCK: tl.constexpr):
        columns = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = columns < width
        total = tl.zeros([BLOCK], dtype=tl.float32)
        for p in range(partitions):
            total += tl.load(partial_ptr + p.to(tl.int64) * width + columns, mask=mask, other=0.0)
        tl.store(dw_ptr + columns, total.to(dw_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _gr_inject_bwd_single_kernel(
        dy_ptr,
        inject_ptr,
        x_ptr,
        dx_ptr,
        dinject_ptr,
        C: tl.constexpr,
        N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        xv = tl.load(x_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        base_nc = row * (N * C)
        base_inj = row * N
        dx_c = tl.zeros([BLOCK_C], dtype=tl.float32)
        for s in tl.static_range(N):
            inj_s = tl.load(inject_ptr + base_inj + s).to(tl.float32)
            dy_s = tl.load(dy_ptr + base_nc + s * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            dx_c += dy_s * inj_s
            dinj_s = tl.sum(dy_s * xv, axis=0)
            tl.store(dinject_ptr + base_inj + s, dinj_s.to(dinject_ptr.dtype.element_ty))
        tl.store(dx_ptr + row * C + offs_c, dx_c.to(dx_ptr.dtype.element_ty), mask=mask_c)

    @triton.jit
    def _gr_inject_bwd_kernel(
        dy_ptr,
        inject_ptr,
        x_ptr,
        dx_ptr,
        dinject_ptr,
        C: tl.constexpr,
        N: tl.constexpr,
        N_PAD: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_s = tl.arange(0, N_PAD)
        mask_s = offs_s < N
        inj = tl.load(inject_ptr + row * N + offs_s, mask=mask_s, other=0.0).to(tl.float32)
        acc_dinj = tl.zeros([N_PAD, BLOCK_C], dtype=tl.float32)
        base_nc = row * (N * C)
        base_c = row * C
        for c_start in range(0, C, BLOCK_C):
            offs_c = c_start + tl.arange(0, BLOCK_C)
            mask_c = offs_c < C
            xv = tl.load(x_ptr + base_c + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            mask_sc = mask_s[:, None] & mask_c[None, :]
            dy_sc = tl.load(
                dy_ptr + base_nc + offs_s[:, None] * C + offs_c[None, :], mask=mask_sc, other=0.0
            ).to(tl.float32)
            dx_c = tl.sum(dy_sc * inj[:, None], axis=0)
            tl.store(dx_ptr + base_c + offs_c, dx_c.to(dx_ptr.dtype.element_ty), mask=mask_c)
            acc_dinj += dy_sc * xv[None, :]
        dinj = tl.sum(acc_dinj, axis=1)
        tl.store(dinject_ptr + row * N + offs_s, dinj.to(dinject_ptr.dtype.element_ty), mask=mask_s)


def _normalize_4d_layout(t: Tensor) -> Tuple[int, int, int, int, Tuple[int, int, int, int]]:
    if t.ndim == 2:
        r, d = t.shape
        return 1, r, 1, d, (0, t.stride(0), 0, t.stride(1))
    if t.ndim == 3:
        b, s, d = t.shape
        return b, s, 1, d, (t.stride(0), t.stride(1), 0, t.stride(2))
    if t.ndim == 4:
        b, s, h, d = t.shape
        return b, s, h, d, t.stride()
    raise ValueError(f"Expected 2D, 3D, or 4D tensor, got {t.ndim}D")


class _FusedGDNGatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        gate: Tensor,
        weight: Tensor,
        eps: float,
        zero_centered: bool,
        use_sigmoid: bool,
    ) -> Tensor:
        batch, seq_len, heads, d, x_strides = _normalize_4d_layout(x)
        _, _, _, _, g_strides = _normalize_4d_layout(gate)
        rows = batch * seq_len * heads
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        rstd = torch.empty((rows,), device=x.device, dtype=torch.float32)
        bt = 4 if d <= 256 else 1
        warps = 2 if d <= 128 else 4
        with torch.cuda.device(x.device):
            _gdn_gated_norm_fwd_kernel[(triton.cdiv(rows, bt),)](
                x,
                gate,
                weight,
                out,
                rstd,
                rows,
                seq_len,
                x_strides[0],
                x_strides[1],
                x_strides[2],
                x_strides[3],
                g_strides[0],
                g_strides[1],
                g_strides[2],
                g_strides[3],
                HEADS=heads,
                D=d,
                X_CONTIG=x.is_contiguous(),
                G_CONTIG=gate.is_contiguous(),
                X_FLAT_TOKENS=(batch == 1 or x_strides[0] == seq_len * x_strides[1]),
                G_FLAT_TOKENS=(batch == 1 or g_strides[0] == seq_len * g_strides[1]),
                X_STRIDE_D_IS_1=(x_strides[3] == 1),
                G_STRIDE_D_IS_1=(g_strides[3] == 1),
                EPS=eps,
                ZERO_CENTERED=zero_centered,
                USE_SIGMOID=use_sigmoid,
                BT=bt,
                num_warps=warps,
                enable_fp_fusion=True,
            )
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.zero_centered = zero_centered
        ctx.use_sigmoid = use_sigmoid
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy: Optional[Tensor]):
        if dy is None:
            return None, None, None, None, None, None
        x, gate, weight, rstd = ctx.saved_tensors
        dy = dy.contiguous()
        batch, seq_len, heads, d, x_strides = _normalize_4d_layout(x)
        _, _, _, _, g_strides = _normalize_4d_layout(gate)
        rows = batch * seq_len * heads
        dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        dgate = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
        bt = 16 if d <= 128 else (8 if d <= 256 else 2)
        warps = 2 if d <= 128 else 4
        num_tiles = triton.cdiv(rows, bt)
        dw_partial = torch.empty((num_tiles, d), device=x.device, dtype=torch.float32)
        with torch.cuda.device(x.device):
            _gdn_gated_norm_bwd_kernel[(num_tiles,)](
                x,
                gate,
                weight,
                rstd,
                dy,
                dx,
                dgate,
                dw_partial,
                rows,
                seq_len,
                x_strides[0],
                x_strides[1],
                x_strides[2],
                x_strides[3],
                g_strides[0],
                g_strides[1],
                g_strides[2],
                g_strides[3],
                HEADS=heads,
                D=d,
                X_CONTIG=x.is_contiguous(),
                G_CONTIG=gate.is_contiguous(),
                X_FLAT_TOKENS=(batch == 1 or x_strides[0] == seq_len * x_strides[1]),
                G_FLAT_TOKENS=(batch == 1 or g_strides[0] == seq_len * g_strides[1]),
                X_STRIDE_D_IS_1=(x_strides[3] == 1),
                G_STRIDE_D_IS_1=(g_strides[3] == 1),
                ZERO_CENTERED=ctx.zero_centered,
                USE_SIGMOID=ctx.use_sigmoid,
                BT=bt,
                num_warps=warps,
                enable_fp_fusion=True,
            )
        return dx, dgate, dw_partial.sum(0).to(weight.dtype), None, None, None


@torch.compiler.disable
def fused_gdn_gated_norm(
    x: Tensor,
    gate: Tensor,
    weight: Tensor,
    eps: float,
    zero_centered: bool = False,
    activation: str = "sigmoid",
) -> Tensor:
    """Fused Triton RMSNorm + sigmoid/silu output gate supporting 2D/3D/4D strided inputs."""
    if not HAVE_TRITON:
        raise RuntimeError("fused_gdn_gated_norm requires Triton.")
    if activation == "sigmoid":
        use_sigmoid = True
    elif activation in ("silu", "swish"):
        use_sigmoid = False
    else:
        raise ValueError(f"Unsupported GDN gate activation: {activation!r}")
    if x.ndim not in (2, 3, 4):
        raise ValueError(f"Expected 2D, 3D, or 4D input x, got {x.ndim}D.")
    if gate.shape != x.shape:
        raise ValueError(f"Expected gate shape {tuple(x.shape)}, got {tuple(gate.shape)}.")
    if x.numel() == 0:
        raise ValueError("fused_gdn_gated_norm does not support empty tensors.")
    d = x.shape[-1]
    if d <= 0 or (d & (d - 1)) != 0 or d > 1024:
        raise ValueError(f"Expected power-of-2 head_dim in [1, 1024], got {d}.")
    if weight.shape != (d,):
        raise ValueError(f"Expected weight shape ({d},), got {tuple(weight.shape)}.")
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if not x.is_cuda or not gate.is_cuda or not weight.is_cuda:
        raise ValueError("fused_gdn_gated_norm requires CUDA tensors.")
    if gate.device != x.device or weight.device != x.device:
        raise ValueError("fused_gdn_gated_norm requires x, gate, and weight on the same device.")
    return _FusedGDNGatedNorm.apply(x, gate, weight, float(eps), bool(zero_centered), use_sigmoid)


def can_use_fused_gdn_norm(module, x: Tensor, gate: Tensor) -> Optional[str]:
    """Return ``'sigmoid'`` or ``'silu'`` when ``module`` can run :func:`fused_gdn_gated_norm`."""
    if not HAVE_TRITON:
        return None
    out_norm = getattr(module, "out_norm", None)
    if (
        out_norm is None
        or "RMSNorm" not in type(out_norm).__name__
        or getattr(out_norm, "bias", None) is not None
        or not hasattr(out_norm, "weight")
        or not hasattr(out_norm, "eps")
    ):
        return None
    act = getattr(module.config, "linear_attention_output_gate_activation", None)
    if act is None:
        act = getattr(module, "activation", None)
    if act not in ("sigmoid", "silu", "swish"):
        return None
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16) or x.numel() == 0:
        return None
    if x.ndim not in (2, 3, 4) or gate.shape != x.shape:
        return None
    if not gate.is_cuda or gate.device != x.device or gate.dtype not in (x.dtype, torch.float32):
        return None
    d = x.shape[-1]
    if d <= 0 or (d & (d - 1)) != 0 or d > 1024:
        return None
    weight = out_norm.weight
    if (
        weight.device != x.device
        or weight.shape != (d,)
        or not weight.is_contiguous()
        or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return None
    return "sigmoid" if act == "sigmoid" else "silu"


# =============================================================================
# 2. Fused GatedResidual (full read/write mix + inject + lookahead norm)
# =============================================================================


def _clear_gr_norm_stash() -> None:
    _GR_TLS.norm_stash = None


def _set_gr_norm_stash(
    y: Tensor, w_norm: Tensor, eps: float, streams: int, xn_2d: Tensor, rstd: Tensor
) -> None:
    _GR_TLS.norm_stash = (
        weakref.ref(y),
        y._version,
        weakref.ref(w_norm),
        w_norm._version,
        float(eps),
        int(streams),
        xn_2d.detach(),
        rstd.detach(),
    )


def _pop_gr_norm_stash(
    x: Tensor, w_norm: Tensor, streams: int, eps: float, rows: int, width: int
) -> Optional[Tuple[Tensor, Tensor]]:
    entry = getattr(_GR_TLS, "norm_stash", None)
    _GR_TLS.norm_stash = None
    if entry is None:
        return None
    y_ref, y_ver, w_ref, w_ver, st_eps, st_streams, xn_2d, rstd = entry
    if (
        y_ref() is not x
        or x._version != y_ver
        or w_ref() is not w_norm
        or w_norm._version != w_ver
        or st_streams != streams
        or st_eps != float(eps)
        or xn_2d.shape != (rows, width)
        or rstd.shape != (rows, streams)
        or xn_2d.dtype != x.dtype
        or xn_2d.device != x.device
        or rstd.device != x.device
    ):
        return None
    return xn_2d, rstd


def _get_fused_next_hc_norm(
    next_hc: object, n: int, c: int, dtype: torch.dtype, device: torch.device
) -> Optional[Tuple[Tensor, float]]:
    if next_hc is None or c > 2048:
        return None
    if not getattr(getattr(next_hc, "config", None), "qwen4_fused_ops", False):
        return None
    if getattr(next_hc, "n", 0) != n or getattr(next_hc, "hidden_size", 0) != c:
        return None
    rank = getattr(next_hc, "rank", 0)
    if rank <= 0 or rank > 2048:
        return None
    hc_norm = getattr(next_hc, "hc_norm", None)
    w_norm = getattr(hc_norm, "weight", None) if hc_norm is not None else None
    if (
        w_norm is None
        or not w_norm.is_cuda
        or w_norm.device != device
        or w_norm.dtype not in (dtype, torch.float32)
        or w_norm.shape != (n * c,)
        or not w_norm.is_contiguous()
    ):
        return None
    norm_eps = getattr(next_hc, "norm_eps", None)
    if norm_eps is None:
        return None
    return w_norm, float(norm_eps)


def resolve_next_gr_hc(hc_mod: object) -> Optional[object]:
    """Return the downstream GatedResidualHyperConnection eligible for inject+norm lookahead."""
    ref = getattr(hc_mod, "_gr_next_hc", None)
    if ref is not None:
        return ref()
    cross_ref = getattr(hc_mod, "_gr_next_cross_layer_hc", None)
    if cross_ref is not None:
        from megatron.core.activation_policy.recompute.checkpointing import (
            is_activation_recomputing,
        )

        if is_activation_recomputing():
            return None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None
        return cross_ref()
    return None


def wire_gr_stack_cross_layer_lookahead(stack: object, gr_cls: type) -> None:
    """Link each layer's MLP gated residual to the next attention gated residual or mixer."""
    layers = getattr(stack, "layers", None)
    if not layers:
        return
    num_layers = len(layers)
    for i, layer in enumerate(layers):
        cur_mlp_hc = getattr(layer, "mlp_hyper_connection", None)
        if not isinstance(cur_mlp_hc, gr_cls):
            continue
        if i + 1 < num_layers:
            nxt_layer = layers[i + 1]
            if getattr(nxt_layer, "per_layer_embedding", None) is not None:
                continue
            nxt_attn_hc = getattr(nxt_layer, "self_attention_hyper_connection", None)
            if isinstance(nxt_attn_hc, gr_cls):
                cur_mlp_hc._gr_next_cross_layer_hc = weakref.ref(nxt_attn_hc)
        else:
            final_norm = getattr(stack, "final_norm", None)
            pp_size = getattr(getattr(stack, "config", None), "pipeline_model_parallel_size", 1)
            if (
                getattr(stack, "post_process", False)
                and pp_size == 1
                and isinstance(final_norm, gr_cls)
            ):
                cur_mlp_hc._gr_next_cross_layer_hc = weakref.ref(final_norm)


class _FusedGRInject(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, residual: Tensor, inject: Tensor, x: Tensor, n: int, next_hc: object = None
    ) -> Tensor:
        res_c = residual.contiguous()
        inj_c = inject.contiguous()
        x_c = x.contiguous()
        c = x_c.shape[-1]
        rows = x_c.numel() // c
        y = torch.empty_like(res_c)
        next_norm = _get_fused_next_hc_norm(next_hc, n, c, y.dtype, y.device)
        _clear_gr_norm_stash()
        with torch.cuda.device(res_c.device):
            if next_norm is not None:
                from megatron.core.utils import ensure_params_ready

                w_norm_next, eps_next = next_norm
                ensure_params_ready((w_norm_next,))
                width = n * c
                xn_next = torch.empty((rows, width), device=y.device, dtype=y.dtype)
                rstd_next = torch.empty((rows, n), device=y.device, dtype=torch.float32)
                block_c = max(16, triton.next_power_of_2(c))
                warps = 8 if block_c >= 1024 else 4
                _gr_inject_and_norm_fwd_1cta_kernel[(rows,)](
                    res_c,
                    inj_c,
                    x_c,
                    w_norm_next,
                    y,
                    xn_next,
                    rstd_next,
                    eps_next,
                    GROUPS=n,
                    CHANNELS=c,
                    BLOCK=block_c,
                    num_warps=warps,
                )
                _set_gr_norm_stash(y, w_norm_next, eps_next, n, xn_next, rstd_next)
            else:
                block_c = max(16, min(2048, triton.next_power_of_2(c)))
                warps = 8 if block_c >= 1024 else 4
                _gr_inject_fwd_kernel[(rows, triton.cdiv(c, block_c))](
                    res_c, inj_c, x_c, y, C=c, N=n, BLOCK_C=block_c, num_warps=warps
                )
        ctx.save_for_backward(inj_c, x_c)
        ctx.n = n
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy: Optional[Tensor]):
        if dy is None:
            return None, None, None, None, None
        inj_c, x_c = ctx.saved_tensors
        n = ctx.n
        d_res = dy if ctx.needs_input_grad[0] else None
        need_dinj = ctx.needs_input_grad[1]
        need_dx = ctx.needs_input_grad[2]
        if not need_dinj and not need_dx:
            return d_res, None, None, None, None
        dy_c = dy.contiguous()
        c = x_c.shape[-1]
        rows = x_c.numel() // c
        dx = torch.empty_like(x_c)
        dinject = torch.empty_like(inj_c)
        with torch.cuda.device(dy_c.device):
            if c <= 2048:
                block_c = max(16, triton.next_power_of_2(c))
                warps = 8 if block_c >= 1024 else 4
                _gr_inject_bwd_single_kernel[(rows,)](
                    dy_c, inj_c, x_c, dx, dinject, C=c, N=n, BLOCK_C=block_c, num_warps=warps
                )
            else:
                n_pad = max(2, triton.next_power_of_2(n))
                block_c = max(16, min(2048 // n_pad, 512, triton.next_power_of_2(c)))
                _gr_inject_bwd_kernel[(rows,)](
                    dy_c,
                    inj_c,
                    x_c,
                    dx,
                    dinject,
                    C=c,
                    N=n,
                    N_PAD=n_pad,
                    BLOCK_C=block_c,
                    num_warps=4,
                )
        return d_res, dinject if need_dinj else None, dx if need_dx else None, None, None


class _FusedGRFullMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        w_norm: Tensor,
        w_down: Tensor,
        w_up: Tensor,
        w_inj: Optional[Tensor],
        streams: int,
        eps: float,
        return_residual: bool,
    ):
        x_c = x.contiguous()
        w_norm_c = w_norm.contiguous()
        w_down_c = w_down.contiguous()
        w_up_c = w_up.contiguous()
        w_inj_c = w_inj.contiguous() if w_inj is not None else None

        lead_shape = x_c.shape[:-1]
        width = x_c.shape[-1]
        c = width // streams
        rows = x_c.numel() // width
        r = w_down_c.shape[0]
        has_inj = w_inj_c is not None

        x_2d = x_c.view(rows, width)
        block_c = max(16, triton.next_power_of_2(c))
        stashed = _pop_gr_norm_stash(x, w_norm, streams, eps, rows, width)

        with torch.cuda.device(x_c.device):
            if stashed is not None:
                xn_2d, rstd = stashed
            else:
                xn_2d = torch.empty_like(x_2d)
                rstd = torch.empty((rows, streams), device=x_c.device, dtype=torch.float32)
                norm_warps = 8 if block_c >= 1024 else 4
                _gr_norm_1pass_fwd_kernel[(rows, streams)](
                    x_2d,
                    w_norm_c,
                    xn_2d,
                    rstd,
                    eps,
                    GROUPS=streams,
                    CHANNELS=c,
                    BLOCK=block_c,
                    num_warps=norm_warps,
                )

            if has_inj:
                pad_k = ((r + streams + 31) // 32) * 32
                w_proj = torch.empty((pad_k, width), device=x_c.device, dtype=x_c.dtype)
                w_proj[:r].copy_(w_down_c)
                w_proj[r : r + streams].copy_(w_inj_c)
                if pad_k > r + streams:
                    w_proj[r + streams :].zero_()
                proj = F.linear(xn_2d, w_proj)
                del w_proj
                proj_stride = pad_k
                inj_sig = torch.empty((rows, streams), device=x_c.device, dtype=x_c.dtype)
                inject = torch.empty((rows, streams), device=x_c.device, dtype=x_c.dtype)
            else:
                proj = F.linear(xn_2d, w_down_c)
                proj_stride = r
                inj_sig = x_2d.new_empty(0)
                inject = x_2d.new_empty(0)

            down_scaled = torch.empty((rows, r), device=x_c.device, dtype=x_c.dtype)
            down = torch.empty((rows, r), device=x_c.device, dtype=x_c.dtype)
            block_r = max(16, triton.next_power_of_2(r))
            block_n = max(16, triton.next_power_of_2(streams))
            _gr_fwd_act_proj_kernel[(rows,)](
                proj,
                down_scaled,
                down,
                inj_sig,
                inject,
                PROJ_STRIDE=proj_stride,
                R=r,
                N=streams,
                BLOCK_R=block_r,
                BLOCK_N=block_n,
                HAS_INJ=has_inj,
                num_warps=4,
            )
            del proj

            up_2d = F.linear(down, w_up_c)
            out_2d = torch.empty((rows, c), device=x_c.device, dtype=x_c.dtype)
            mix_block_c = max(16, min(2048, block_c))
            mix_warps = 8 if mix_block_c >= 1024 else 4
            _gr_mix_fwd_kernel[(rows, triton.cdiv(c, mix_block_c))](
                up_2d, xn_2d, out_2d, C=c, N=streams, BLOCK_C=mix_block_c, num_warps=mix_warps
            )

        ctx.save_for_backward(
            x_c,
            w_norm_c,
            w_down_c,
            w_up_c,
            w_inj_c if has_inj else x_2d.new_empty(0),
            xn_2d,
            rstd,
            down_scaled,
            down,
            up_2d,
            inj_sig,
        )
        ctx.streams = streams
        ctx.has_inj = has_inj
        ctx.return_residual = return_residual

        out = out_2d.view(*lead_shape, c)
        inject_out = inject.view(*lead_shape, streams) if has_inj else None
        res_out = x.view_as(x) if return_residual else None
        return out, inject_out, res_out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout: Optional[Tensor], d_inj: Optional[Tensor], d_res: Optional[Tensor]):
        (
            x_c,
            w_norm_c,
            w_down_c,
            w_up_c,
            w_inj_saved,
            xn_2d,
            rstd,
            down_scaled,
            down,
            up_2d,
            inj_sig,
        ) = ctx.saved_tensors
        streams = ctx.streams
        has_inj = ctx.has_inj
        w_inj_c = w_inj_saved if has_inj else None

        width = x_c.shape[-1]
        c = width // streams
        rows = x_c.numel() // width
        r = w_down_c.shape[0]
        x_2d = x_c.view(rows, width)

        if dout is None and d_inj is None:
            dx = (
                d_res.contiguous().view_as(x_c)
                if (d_res is not None and ctx.needs_input_grad[0])
                else None
            )
            dw_norm = torch.zeros_like(w_norm_c) if ctx.needs_input_grad[1] else None
            dw_down = torch.zeros_like(w_down_c) if ctx.needs_input_grad[2] else None
            dw_up = torch.zeros_like(w_up_c) if ctx.needs_input_grad[3] else None
            dw_inj = torch.zeros_like(w_inj_c) if (has_inj and ctx.needs_input_grad[4]) else None
            return dx, dw_norm, dw_down, dw_up, dw_inj, None, None, None

        dout_2d = (
            dout.contiguous().view(rows, c)
            if dout is not None
            else torch.zeros((rows, c), device=x_c.device, dtype=x_c.dtype)
        )
        use_dinj = has_inj and (d_inj is not None)
        d_inj_2d = d_inj.contiguous().view(rows, streams) if use_dinj else x_2d.new_empty(0)
        has_dres = d_res is not None
        d_res_2d = d_res.contiguous().view(rows, width) if has_dres else x_2d

        block_c = max(16, triton.next_power_of_2(c))
        mix_block_c = max(16, min(2048, block_c))
        mix_warps = 8 if mix_block_c >= 1024 else 4

        with torch.cuda.device(x_c.device):
            d_up = torch.empty_like(up_2d)
            _gr_mix_bwd_dup_only_kernel[(rows, triton.cdiv(c, mix_block_c))](
                up_2d,
                xn_2d,
                dout_2d,
                d_up,
                C=c,
                N=streams,
                BLOCK_C=mix_block_c,
                num_warps=mix_warps,
            )

            d_down = torch.matmul(d_up, w_up_c)
            dw_up = torch.matmul(d_up.t(), down) if ctx.needs_input_grad[3] else None
            del d_up

            if use_dinj:
                pad_k = ((r + streams + 31) // 32) * 32
                proj_stride = pad_k
                d_proj = torch.empty((rows, pad_k), device=x_c.device, dtype=x_c.dtype)
                d_inj_raw = torch.empty((rows, streams), device=x_c.device, dtype=x_c.dtype)
            else:
                proj_stride = r
                d_proj = torch.empty((rows, r), device=x_c.device, dtype=x_c.dtype)
                d_inj_raw = x_2d.new_empty(0)

            block_r = max(16, triton.next_power_of_2(r))
            block_n = max(16, triton.next_power_of_2(streams))
            _gr_bwd_prep_dproj_kernel[(rows,)](
                d_down,
                down_scaled,
                d_inj_2d,
                inj_sig,
                d_proj,
                d_inj_raw,
                PROJ_STRIDE=proj_stride,
                R=r,
                N=streams,
                BLOCK_R=block_r,
                BLOCK_N=block_n,
                HAS_INJ=use_dinj,
                num_warps=4,
            )
            del d_down

            need_dw_down = ctx.needs_input_grad[2]
            need_dw_inj = has_inj and ctx.needs_input_grad[4]
            if need_dw_down or (use_dinj and need_dw_inj):
                dw_proj = torch.matmul(d_proj.t(), xn_2d)
                dw_down = dw_proj[:r].contiguous() if need_dw_down else None
                if use_dinj and need_dw_inj:
                    dw_inj = dw_proj[r : r + streams].contiguous()
                elif need_dw_inj:
                    dw_inj = torch.zeros_like(w_inj_c)
                else:
                    dw_inj = None
                del dw_proj
            else:
                dw_down = None
                dw_inj = torch.zeros_like(w_inj_c) if need_dw_inj else None

            dxn_down = torch.matmul(d_proj[:, :r], w_down_c)
            del d_proj

            dx_2d = torch.empty_like(x_2d)
            num_sms = torch.cuda.get_device_properties(x_c.device).multi_processor_count
            partitions = min(rows, num_sms)
            dw_norm_part = torch.empty((partitions, width), device=x_c.device, dtype=torch.float32)
            mega_warps = 4 if (block_c >= 2048 or block_c <= 256) else 8
            _gr_mega_norm_bwd_kernel[(partitions, streams)](
                x_2d,
                w_norm_c,
                rstd,
                dxn_down,
                up_2d,
                dout_2d,
                d_inj_raw if use_dinj else x_2d,
                w_inj_c if use_dinj else w_norm_c,
                d_res_2d,
                dx_2d,
                dw_norm_part,
                rows,
                GROUPS=streams,
                CHANNELS=c,
                BLOCK=block_c,
                HAS_INJ=use_dinj,
                HAS_DRES=has_dres,
                num_warps=mega_warps,
            )
            del dxn_down

            if ctx.needs_input_grad[1]:
                dw_norm = torch.empty_like(w_norm_c)
                _gr_dw_norm_reduce_kernel[(triton.cdiv(width, 256),)](
                    dw_norm_part, dw_norm, partitions, width, BLOCK=256, num_warps=8
                )
            else:
                dw_norm = None
            del dw_norm_part

        dx_out = dx_2d.view_as(x_c) if ctx.needs_input_grad[0] else None
        return dx_out, dw_norm, dw_down, dw_up, dw_inj, None, None, None


@torch.compiler.disable
def fused_gr_full_mix(
    x: Tensor,
    w_norm: Tensor,
    w_down: Tensor,
    w_up: Tensor,
    w_inj: Optional[Tensor],
    streams: int,
    eps: float,
    *,
    return_residual: bool = False,
) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
    """Fused GatedResidualHyperConnection read/write gate computation (cuBLAS + Triton)."""
    if not HAVE_TRITON:
        raise RuntimeError("fused_gr_full_mix requires Triton.")
    from megatron.core.utils import ensure_params_ready

    ensure_params_ready(p for p in (w_norm, w_down, w_up, w_inj) if p is not None)
    return _FusedGRFullMix.apply(
        x, w_norm, w_down, w_up, w_inj, int(streams), float(eps), bool(return_residual)
    )


@torch.compiler.disable
def fused_gr_inject(
    residual: Tensor, inject: Tensor, x: Tensor, n: int, *, next_hc: object = None
) -> Tensor:
    """Fused residual stream write: ``residual + inject * x`` with optional next-HC norm fusion."""
    if not HAVE_TRITON:
        raise RuntimeError("fused_gr_inject requires Triton.")
    return _FusedGRInject.apply(residual, inject, x, n, next_hc)


def can_use_gr_inject(
    residual: Tensor, inject: Tensor, x: Tensor, bias: Optional[Tensor], n: int
) -> bool:
    """Return True when :func:`fused_gr_inject` supports these inputs."""
    return (
        HAVE_TRITON
        and bias is None
        and residual.is_cuda
        and inject.is_cuda
        and x.is_cuda
        and residual.device == inject.device == x.device
        and residual.dtype == inject.dtype == x.dtype
        and residual.dtype in (torch.bfloat16, torch.float16)
        and residual.numel() > 0
        and 1 <= n <= 16
        and residual.ndim >= 2
        and inject.ndim == residual.ndim
        and x.ndim == residual.ndim
        and residual.shape[:-1] == inject.shape[:-1] == x.shape[:-1]
        and inject.shape[-1] == n
        and x.shape[-1] > 0
        and residual.shape[-1] == n * x.shape[-1]
    )


def can_use_fused_gr_full(module, x: Tensor) -> bool:
    """Return True when ``module`` can run :func:`fused_gr_full_mix`."""
    if not HAVE_TRITON:
        return False
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16) or x.numel() == 0:
        return False
    if x.ndim < 2:
        return False
    n = getattr(module, "n", 0)
    c = getattr(module, "hidden_size", 0)
    r = getattr(module, "rank", 0)
    width = n * c
    if not (1 <= n <= 16) or c <= 0 or c > 4096 or r <= 0 or r > 2048 or x.shape[-1] != width:
        return False
    hc_norm = getattr(module, "hc_norm", None)
    w_down_mod = getattr(module, "input_mix_weight_down", None)
    w_up_mod = getattr(module, "input_mix_weight_up", None)
    w_inj_mod = getattr(module, "block_inject_weight", None)
    if hc_norm is None or w_down_mod is None or w_up_mod is None:
        return False
    w_norm = getattr(hc_norm, "weight", None)
    w_down = getattr(w_down_mod, "weight", None)
    w_up = getattr(w_up_mod, "weight", None)
    if getattr(w_down_mod, "bias", None) is not None or getattr(w_up_mod, "bias", None) is not None:
        return False
    if w_norm is None or w_down is None or w_up is None:
        return False
    if (
        w_norm.device != x.device
        or w_down.device != x.device
        or w_up.device != x.device
        or w_norm.dtype not in (x.dtype, torch.float32)
        or w_down.dtype != x.dtype
        or w_up.dtype != x.dtype
        or w_norm.shape != (width,)
        or w_down.shape != (r, width)
        or w_up.shape != (width, r)
    ):
        return False
    if w_inj_mod is not None:
        w_inj = getattr(w_inj_mod, "weight", None)
        if (
            getattr(w_inj_mod, "bias", None) is not None
            or w_inj is None
            or w_inj.device != x.device
            or w_inj.dtype != x.dtype
            or w_inj.shape != (n, width)
        ):
            return False
    return True


__all__ = [
    "HAVE_TRITON",
    "can_use_fused_gdn_norm",
    "can_use_fused_gr_full",
    "can_use_gr_inject",
    "fused_gdn_gated_norm",
    "fused_gr_full_mix",
    "fused_gr_inject",
    "resolve_next_gr_hc",
    "wire_gr_stack_cross_layer_lookahead",
]
