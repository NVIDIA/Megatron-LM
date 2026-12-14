# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Triton WY-form scan kernels for MemT-1.0-Pro GDN2 / stable_gdn2 recurrence.

For each head and sub-chunk of ``C`` tokens, the per-token GDN2 recurrence

    M_t = (I - k_t (b_t * k_t)^T) diag(exp(g_t)) M_{t-1} + k_t u_t^T

is transformed via ``M_t = diag(exp(gamma_t)) N_t`` (``gamma_t = cumsum_t g``) into the
block-parallel WY form::

    K~ = k * exp(-gamma),  A~ = (b * k) * exp(gamma)
    T = (I + triu(K~ A~^T, 1))^{-1},  W = T K~,  e = exp(gamma_C)
    Q = A~ M_in - U,  N = M_in - W^T Q,  M_out = diag(e) N

Forward saves only chunk-boundary states; backward recomputes sub-chunk states within a
bounded workspace group and propagates gradients in reverse through fused Triton kernels.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from megatron.bridge.models.memt.modeling.kernels.reference import (
    gdn2_chunk_states_reference,
    memt_memory_scan_reference,
)

try:
    import triton  # type: ignore[import-untyped]
    import triton.language as tl  # type: ignore[import-untyped]

    HAVE_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAVE_TRITON = False

__all__ = ["HAVE_TRITON", "gdn2_chunk_states_triton", "memt_memory_scan_triton", "triton_available"]

_MAX_NK = 8
_DEFAULT_WORKSPACE_BYTES = 4 << 30
_VALID_PRECISION = ("tf32", "tf32x3", "ieee")
_SCAN_SMEM_BUDGET = 200 * 1024
_PREP_BD = 128
_PREP_BD_BWD2 = 64


def triton_available(device: torch.device | None = None) -> bool:
    """Return ``True`` when the Triton scan kernels can run on ``device``."""
    if not HAVE_TRITON:
        return False
    if device is not None and device.type != "cuda":
        return False
    return torch.cuda.is_available()


if HAVE_TRITON:

    @triton.jit
    def _ld(base, row0, ld, col0, R: tl.constexpr, CC: tl.constexpr):
        r = row0 + tl.arange(0, R)
        c = col0 + tl.arange(0, CC)
        return tl.load(base + r[:, None] * ld + c[None, :])

    @triton.jit
    def _ld_masked(base, row0, ld, col0, on, R: tl.constexpr, CC: tl.constexpr):
        r = row0 + tl.arange(0, R)
        c = col0 + tl.arange(0, CC)
        msk = (r[:, None] >= 0) & (c[None, :] >= 0) & on
        return tl.load(base + r[:, None] * ld + c[None, :], mask=msk, other=0.0)

    @triton.jit
    def _st(base, row0, ld, col0, val, R: tl.constexpr, CC: tl.constexpr):
        r = row0 + tl.arange(0, R)
        c = col0 + tl.arange(0, CC)
        tl.store(base + r[:, None] * ld + c[None, :], val)

    @triton.jit
    def _ld1(base, off, R: tl.constexpr):
        return tl.load(base + off + tl.arange(0, R))

    @triton.jit
    def _st1(base, off, val, R: tl.constexpr):
        tl.store(base + off + tl.arange(0, R), val)

    @triton.jit
    def _tf32_hi(x):
        return (x.to(tl.int32, bitcast=True) & -8192).to(tl.float32, bitcast=True)

    @triton.jit
    def _dotp(a, b, acc, PREC: tl.constexpr):
        if PREC == "tf32x3":
            m_dim: tl.constexpr = a.shape[0]
            k_dim: tl.constexpr = a.shape[1]
            n_dim: tl.constexpr = b.shape[1]
            a_hi = _tf32_hi(a)
            a_lo = a - a_hi
            b_hi = _tf32_hi(b)
            b_lo = b - b_hi
            a4 = tl.reshape(tl.join(tl.join(a_hi, a_hi), tl.join(a_lo, a_lo)), [m_dim, 4 * k_dim])
            b4 = tl.join(tl.join(b_hi, b_lo), tl.join(b_hi, tl.zeros_like(b)))
            b4 = tl.reshape(tl.permute(b4, (0, 2, 3, 1)), [4 * k_dim, n_dim])
            return tl.dot(a4, b4, acc=acc, input_precision="tf32")
        return tl.dot(a, b, acc=acc, input_precision=PREC)

    @triton.jit
    def _gdn2_scan_fwd_kernel(
        A,
        W,
        U,
        E,
        M0,
        STATES,
        WSM,
        QBUF,
        n_sub_total,
        c_begin,
        n_steps_launch,
        stride_ab,
        stride_eb,
        stride_m0b,
        stride_stb,
        stride_wsb,
        stride_qb,
        NB,
        D: tl.constexpr,
        C: tl.constexpr,
        S: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        RECOMPUTE: tl.constexpr,
        PREC: tl.constexpr,
    ):
        NK: tl.constexpr = D // BK
        pid_v = tl.program_id(0)
        pid_b = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2)
        col0 = pid_v * BV

        if RECOMPUTE:
            c = c_begin + pid_c
            s0 = c * S
            n_steps = tl.minimum(s0 + S, n_sub_total) - s0
        else:
            c = c_begin
            s0 = c_begin * S
            n_steps = n_steps_launch

        first = M0 + pid_b * stride_m0b
        prev = STATES + pid_b * stride_stb + tl.maximum(c - 1, 0).to(tl.int64) * (D * D)
        is_first = c == 0
        m_0 = _ld_masked(first, 0 * BK, D, col0, is_first, BK, BV) + _ld_masked(
            prev, 0 * BK, D, col0, c > 0, BK, BV
        )
        m_1 = (
            _ld_masked(first, 1 * BK, D, col0, is_first, BK, BV)
            + _ld_masked(prev, 1 * BK, D, col0, c > 0, BK, BV)
            if NK > 1
            else tl.zeros([BK, BV], dtype=tl.float32)
        )
        m_2 = (
            _ld_masked(first, 2 * BK, D, col0, is_first, BK, BV)
            + _ld_masked(prev, 2 * BK, D, col0, c > 0, BK, BV)
            if NK > 2
            else tl.zeros([BK, BV], dtype=tl.float32)
        )
        m_3 = (
            _ld_masked(first, 3 * BK, D, col0, is_first, BK, BV)
            + _ld_masked(prev, 3 * BK, D, col0, c > 0, BK, BV)
            if NK > 3
            else tl.zeros([BK, BV], dtype=tl.float32)
        )
        m_4 = (
            _ld_masked(first, 4 * BK, D, col0, is_first, BK, BV)
            + _ld_masked(prev, 4 * BK, D, col0, c > 0, BK, BV)
            if NK > 4
            else tl.zeros([BK, BV], dtype=tl.float32)
        )
        m_5 = (
            _ld_masked(first, 5 * BK, D, col0, is_first, BK, BV)
            + _ld_masked(prev, 5 * BK, D, col0, c > 0, BK, BV)
            if NK > 5
            else tl.zeros([BK, BV], dtype=tl.float32)
        )
        m_6 = (
            _ld_masked(first, 6 * BK, D, col0, is_first, BK, BV)
            + _ld_masked(prev, 6 * BK, D, col0, c > 0, BK, BV)
            if NK > 6
            else tl.zeros([BK, BV], dtype=tl.float32)
        )
        m_7 = (
            _ld_masked(first, 7 * BK, D, col0, is_first, BK, BV)
            + _ld_masked(prev, 7 * BK, D, col0, c > 0, BK, BV)
            if NK > 7
            else tl.zeros([BK, BV], dtype=tl.float32)
        )

        a_base = A + pid_b * stride_ab
        w_base = W + pid_b * stride_ab
        u_base = U + pid_b * stride_ab
        e_base = E + pid_b * stride_eb
        st_base = STATES + pid_b * stride_stb
        ws_base = WSM + pid_b * stride_wsb
        q_base = QBUF + pid_b * stride_qb

        for i in range(n_steps):
            s = s0 + i
            row0 = s * C
            a_row = a_base + row0 * D
            w_row = w_base + row0 * D
            e_row = e_base + s * D

            if RECOMPUTE:
                ws_idx = pid_c * S + i
                wm = ws_base + ws_idx.to(tl.int64) * (D * D)
                _st(wm, 0 * BK, D, col0, m_0, BK, BV)
                if NK > 1:
                    _st(wm, 1 * BK, D, col0, m_1, BK, BV)
                if NK > 2:
                    _st(wm, 2 * BK, D, col0, m_2, BK, BV)
                if NK > 3:
                    _st(wm, 3 * BK, D, col0, m_3, BK, BV)
                if NK > 4:
                    _st(wm, 4 * BK, D, col0, m_4, BK, BV)
                if NK > 5:
                    _st(wm, 5 * BK, D, col0, m_5, BK, BV)
                if NK > 6:
                    _st(wm, 6 * BK, D, col0, m_6, BK, BV)
                if NK > 7:
                    _st(wm, 7 * BK, D, col0, m_7, BK, BV)

            q = -_ld(u_base + row0 * D, 0, D, col0, C, BV)
            q = _dotp(_ld(a_row, 0, D, 0 * BK, C, BK), m_0, q, PREC)
            if NK > 1:
                q = _dotp(_ld(a_row, 0, D, 1 * BK, C, BK), m_1, q, PREC)
            if NK > 2:
                q = _dotp(_ld(a_row, 0, D, 2 * BK, C, BK), m_2, q, PREC)
            if NK > 3:
                q = _dotp(_ld(a_row, 0, D, 3 * BK, C, BK), m_3, q, PREC)
            if NK > 4:
                q = _dotp(_ld(a_row, 0, D, 4 * BK, C, BK), m_4, q, PREC)
            if NK > 5:
                q = _dotp(_ld(a_row, 0, D, 5 * BK, C, BK), m_5, q, PREC)
            if NK > 6:
                q = _dotp(_ld(a_row, 0, D, 6 * BK, C, BK), m_6, q, PREC)
            if NK > 7:
                q = _dotp(_ld(a_row, 0, D, 7 * BK, C, BK), m_7, q, PREC)

            if RECOMPUTE:
                _st(q_base + (ws_idx * C).to(tl.int64) * D, 0, D, col0, q, C, BV)

            m_0 = (
                _dotp(-tl.trans(_ld(w_row, 0, D, 0 * BK, C, BK)), q, m_0, PREC)
                * _ld1(e_row, 0 * BK, BK)[:, None]
            )
            if NK > 1:
                m_1 = (
                    _dotp(-tl.trans(_ld(w_row, 0, D, 1 * BK, C, BK)), q, m_1, PREC)
                    * _ld1(e_row, 1 * BK, BK)[:, None]
                )
            if NK > 2:
                m_2 = (
                    _dotp(-tl.trans(_ld(w_row, 0, D, 2 * BK, C, BK)), q, m_2, PREC)
                    * _ld1(e_row, 2 * BK, BK)[:, None]
                )
            if NK > 3:
                m_3 = (
                    _dotp(-tl.trans(_ld(w_row, 0, D, 3 * BK, C, BK)), q, m_3, PREC)
                    * _ld1(e_row, 3 * BK, BK)[:, None]
                )
            if NK > 4:
                m_4 = (
                    _dotp(-tl.trans(_ld(w_row, 0, D, 4 * BK, C, BK)), q, m_4, PREC)
                    * _ld1(e_row, 4 * BK, BK)[:, None]
                )
            if NK > 5:
                m_5 = (
                    _dotp(-tl.trans(_ld(w_row, 0, D, 5 * BK, C, BK)), q, m_5, PREC)
                    * _ld1(e_row, 5 * BK, BK)[:, None]
                )
            if NK > 6:
                m_6 = (
                    _dotp(-tl.trans(_ld(w_row, 0, D, 6 * BK, C, BK)), q, m_6, PREC)
                    * _ld1(e_row, 6 * BK, BK)[:, None]
                )
            if NK > 7:
                m_7 = (
                    _dotp(-tl.trans(_ld(w_row, 0, D, 7 * BK, C, BK)), q, m_7, PREC)
                    * _ld1(e_row, 7 * BK, BK)[:, None]
                )

            if not RECOMPUTE:
                if ((s + 1) % S == 0) | (s + 1 == n_sub_total):
                    cc = s // S
                    sp = st_base + cc.to(tl.int64) * (D * D)
                    _st(sp, 0 * BK, D, col0, m_0, BK, BV)
                    if NK > 1:
                        _st(sp, 1 * BK, D, col0, m_1, BK, BV)
                    if NK > 2:
                        _st(sp, 2 * BK, D, col0, m_2, BK, BV)
                    if NK > 3:
                        _st(sp, 3 * BK, D, col0, m_3, BK, BV)
                    if NK > 4:
                        _st(sp, 4 * BK, D, col0, m_4, BK, BV)
                    if NK > 5:
                        _st(sp, 5 * BK, D, col0, m_5, BK, BV)
                    if NK > 6:
                        _st(sp, 6 * BK, D, col0, m_6, BK, BV)
                    if NK > 7:
                        _st(sp, 7 * BK, D, col0, m_7, BK, BV)

    @triton.jit
    def _gdn2_scan_bwd_kernel(
        A,
        W,
        E,
        WSM,
        WSDN,
        DU,
        DGP,
        GST,
        DMIN,
        DMOUT,
        s_begin,
        n_local,
        n_sub_total,
        stride_ab,
        stride_eb,
        stride_stb,
        stride_wsb,
        stride_dnb,
        stride_dgb,
        stride_mb,
        NVMAX,
        NB,
        D: tl.constexpr,
        C: tl.constexpr,
        S: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        PREC: tl.constexpr,
    ):
        NK: tl.constexpr = D // BK
        pid_v = tl.program_id(0)
        pid_b = tl.program_id(1).to(tl.int64)
        col0 = pid_v * BV

        dmin = DMIN + pid_b * stride_mb
        dm_0 = _ld(dmin, 0 * BK, D, col0, BK, BV)
        dm_1 = (
            _ld(dmin, 1 * BK, D, col0, BK, BV) if NK > 1 else tl.zeros([BK, BV], dtype=tl.float32)
        )
        dm_2 = (
            _ld(dmin, 2 * BK, D, col0, BK, BV) if NK > 2 else tl.zeros([BK, BV], dtype=tl.float32)
        )
        dm_3 = (
            _ld(dmin, 3 * BK, D, col0, BK, BV) if NK > 3 else tl.zeros([BK, BV], dtype=tl.float32)
        )
        dm_4 = (
            _ld(dmin, 4 * BK, D, col0, BK, BV) if NK > 4 else tl.zeros([BK, BV], dtype=tl.float32)
        )
        dm_5 = (
            _ld(dmin, 5 * BK, D, col0, BK, BV) if NK > 5 else tl.zeros([BK, BV], dtype=tl.float32)
        )
        dm_6 = (
            _ld(dmin, 6 * BK, D, col0, BK, BV) if NK > 6 else tl.zeros([BK, BV], dtype=tl.float32)
        )
        dm_7 = (
            _ld(dmin, 7 * BK, D, col0, BK, BV) if NK > 7 else tl.zeros([BK, BV], dtype=tl.float32)
        )

        a_base = A + pid_b * stride_ab
        w_base = W + pid_b * stride_ab
        du_base = DU + pid_b * stride_ab
        e_base = E + pid_b * stride_eb
        gs_base = GST + pid_b * stride_stb
        ws_base = WSM + pid_b * stride_wsb
        dn_base = WSDN + pid_b * stride_dnb
        dg_base = DGP + pid_b * stride_dgb

        for i in range(n_local):
            s_local = n_local - 1 - i
            s = s_begin + s_local
            c = s // S
            is_end = ((s + 1) % S == 0) | (s + 1 == n_sub_total)
            gp = gs_base + c.to(tl.int64) * (D * D)
            mo = ws_base + (s_local + 1).to(tl.int64) * (D * D)
            dn = dn_base + s_local.to(tl.int64) * (D * D)
            dg = dg_base + (s_local * NVMAX + pid_v).to(tl.int64) * D
            e_row = e_base + s * D
            row0 = s * C
            a_row = a_base + row0 * D
            w_row = w_base + row0 * D

            dm_0 += _ld_masked(gp, 0 * BK, D, col0, is_end, BK, BV)
            _st1(dg, 0 * BK, tl.sum(dm_0 * _ld(mo, 0 * BK, D, col0, BK, BV), axis=1), BK)
            dn_0 = dm_0 * _ld1(e_row, 0 * BK, BK)[:, None]
            _st(dn, 0 * BK, D, col0, dn_0, BK, BV)
            dq = _dotp(
                -_ld(w_row, 0, D, 0 * BK, C, BK), dn_0, tl.zeros([C, BV], dtype=tl.float32), PREC
            )
            if NK > 1:
                dm_1 += _ld_masked(gp, 1 * BK, D, col0, is_end, BK, BV)
                _st1(dg, 1 * BK, tl.sum(dm_1 * _ld(mo, 1 * BK, D, col0, BK, BV), axis=1), BK)
                dn_1 = dm_1 * _ld1(e_row, 1 * BK, BK)[:, None]
                _st(dn, 1 * BK, D, col0, dn_1, BK, BV)
                dq = _dotp(-_ld(w_row, 0, D, 1 * BK, C, BK), dn_1, dq, PREC)
            else:
                dn_1 = dm_1
            if NK > 2:
                dm_2 += _ld_masked(gp, 2 * BK, D, col0, is_end, BK, BV)
                _st1(dg, 2 * BK, tl.sum(dm_2 * _ld(mo, 2 * BK, D, col0, BK, BV), axis=1), BK)
                dn_2 = dm_2 * _ld1(e_row, 2 * BK, BK)[:, None]
                _st(dn, 2 * BK, D, col0, dn_2, BK, BV)
                dq = _dotp(-_ld(w_row, 0, D, 2 * BK, C, BK), dn_2, dq, PREC)
            else:
                dn_2 = dm_2
            if NK > 3:
                dm_3 += _ld_masked(gp, 3 * BK, D, col0, is_end, BK, BV)
                _st1(dg, 3 * BK, tl.sum(dm_3 * _ld(mo, 3 * BK, D, col0, BK, BV), axis=1), BK)
                dn_3 = dm_3 * _ld1(e_row, 3 * BK, BK)[:, None]
                _st(dn, 3 * BK, D, col0, dn_3, BK, BV)
                dq = _dotp(-_ld(w_row, 0, D, 3 * BK, C, BK), dn_3, dq, PREC)
            else:
                dn_3 = dm_3
            if NK > 4:
                dm_4 += _ld_masked(gp, 4 * BK, D, col0, is_end, BK, BV)
                _st1(dg, 4 * BK, tl.sum(dm_4 * _ld(mo, 4 * BK, D, col0, BK, BV), axis=1), BK)
                dn_4 = dm_4 * _ld1(e_row, 4 * BK, BK)[:, None]
                _st(dn, 4 * BK, D, col0, dn_4, BK, BV)
                dq = _dotp(-_ld(w_row, 0, D, 4 * BK, C, BK), dn_4, dq, PREC)
            else:
                dn_4 = dm_4
            if NK > 5:
                dm_5 += _ld_masked(gp, 5 * BK, D, col0, is_end, BK, BV)
                _st1(dg, 5 * BK, tl.sum(dm_5 * _ld(mo, 5 * BK, D, col0, BK, BV), axis=1), BK)
                dn_5 = dm_5 * _ld1(e_row, 5 * BK, BK)[:, None]
                _st(dn, 5 * BK, D, col0, dn_5, BK, BV)
                dq = _dotp(-_ld(w_row, 0, D, 5 * BK, C, BK), dn_5, dq, PREC)
            else:
                dn_5 = dm_5
            if NK > 6:
                dm_6 += _ld_masked(gp, 6 * BK, D, col0, is_end, BK, BV)
                _st1(dg, 6 * BK, tl.sum(dm_6 * _ld(mo, 6 * BK, D, col0, BK, BV), axis=1), BK)
                dn_6 = dm_6 * _ld1(e_row, 6 * BK, BK)[:, None]
                _st(dn, 6 * BK, D, col0, dn_6, BK, BV)
                dq = _dotp(-_ld(w_row, 0, D, 6 * BK, C, BK), dn_6, dq, PREC)
            else:
                dn_6 = dm_6
            if NK > 7:
                dm_7 += _ld_masked(gp, 7 * BK, D, col0, is_end, BK, BV)
                _st1(dg, 7 * BK, tl.sum(dm_7 * _ld(mo, 7 * BK, D, col0, BK, BV), axis=1), BK)
                dn_7 = dm_7 * _ld1(e_row, 7 * BK, BK)[:, None]
                _st(dn, 7 * BK, D, col0, dn_7, BK, BV)
                dq = _dotp(-_ld(w_row, 0, D, 7 * BK, C, BK), dn_7, dq, PREC)
            else:
                dn_7 = dm_7

            _st(du_base + row0 * D, 0, D, col0, -dq, C, BV)

            dm_0 = _dotp(tl.trans(_ld(a_row, 0, D, 0 * BK, C, BK)), dq, dn_0, PREC)
            if NK > 1:
                dm_1 = _dotp(tl.trans(_ld(a_row, 0, D, 1 * BK, C, BK)), dq, dn_1, PREC)
            if NK > 2:
                dm_2 = _dotp(tl.trans(_ld(a_row, 0, D, 2 * BK, C, BK)), dq, dn_2, PREC)
            if NK > 3:
                dm_3 = _dotp(tl.trans(_ld(a_row, 0, D, 3 * BK, C, BK)), dq, dn_3, PREC)
            if NK > 4:
                dm_4 = _dotp(tl.trans(_ld(a_row, 0, D, 4 * BK, C, BK)), dq, dn_4, PREC)
            if NK > 5:
                dm_5 = _dotp(tl.trans(_ld(a_row, 0, D, 5 * BK, C, BK)), dq, dn_5, PREC)
            if NK > 6:
                dm_6 = _dotp(tl.trans(_ld(a_row, 0, D, 6 * BK, C, BK)), dq, dn_6, PREC)
            if NK > 7:
                dm_7 = _dotp(tl.trans(_ld(a_row, 0, D, 7 * BK, C, BK)), dq, dn_7, PREC)

        dmout = DMOUT + pid_b * stride_mb
        _st(dmout, 0 * BK, D, col0, dm_0, BK, BV)
        if NK > 1:
            _st(dmout, 1 * BK, D, col0, dm_1, BK, BV)
        if NK > 2:
            _st(dmout, 2 * BK, D, col0, dm_2, BK, BV)
        if NK > 3:
            _st(dmout, 3 * BK, D, col0, dm_3, BK, BV)
        if NK > 4:
            _st(dmout, 4 * BK, D, col0, dm_4, BK, BV)
        if NK > 5:
            _st(dmout, 5 * BK, D, col0, dm_5, BK, BV)
        if NK > 6:
            _st(dmout, 6 * BK, D, col0, dm_6, BK, BV)
        if NK > 7:
            _st(dmout, 7 * BK, D, col0, dm_7, BK, BV)

    @triton.jit
    def _gdn2_bmm_kernel(
        X,
        Y,
        Z,
        K,
        N,
        alpha,
        sxb,
        sxs,
        sxm,
        sxk,
        syb,
        sys,
        syk,
        syn,
        szb,
        szs,
        szm,
        szn,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)
        rm = tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        x_ptr = X + pid_b * sxb + pid_s * sxs + rm[:, None] * sxm + rk[None, :] * sxk
        y_ptr = Y + pid_b * syb + pid_s * sys + rk[:, None] * syk + rn[None, :] * syn
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for _ in range(0, K, BK):
            acc = _dotp(tl.load(x_ptr), tl.load(y_ptr), acc, PREC)
            x_ptr += BK * sxk
            y_ptr += BK * syk
        z_ptr = Z + pid_b * szb + pid_s * szs + rm[:, None] * szm + rn[None, :] * szn
        tl.store(z_ptr, acc * alpha)

    @triton.jit
    def _wy_prep1_kernel(
        K,
        Bg,
        G,
        KT,
        AT,
        IU,
        E,
        length,
        sk_b,
        sk_l,
        so_b,
        siu_b,
        se_b,
        D: tl.constexpr,
        C: tl.constexpr,
        BD: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_b = tl.program_id(1).to(tl.int64)
        rl = tl.arange(0, C)
        rows = pid_s * C + rl
        rmask = rows < length
        in_off = pid_b * sk_b + rows.to(tl.int64)[:, None] * sk_l
        out_off = pid_b * so_b + rows.to(tl.int64)[:, None] * D
        acc = tl.zeros([C, C], dtype=tl.float32)
        for j in range(0, D, BD):
            cols = j + tl.arange(0, BD)
            k = tl.load(K + in_off + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            b = tl.load(Bg + in_off + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            g = tl.load(G + in_off + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            gamma = tl.cumsum(g, axis=0)
            kt = k * tl.exp(-gamma)
            at = k * b * tl.exp(gamma)
            tl.store(KT + out_off + cols[None, :], kt)
            tl.store(AT + out_off + cols[None, :], at)
            acc = _dotp(kt, tl.trans(at), acc, PREC)
            g_last = tl.sum(tl.where((rl == C - 1)[:, None], gamma, 0.0), axis=0)
            tl.store(E + pid_b * se_b + pid_s.to(tl.int64) * D + cols, tl.exp(g_last))
        ii = rl[:, None]
        jj = rl[None, :]
        iu = tl.where(jj > ii, acc, 0.0) + tl.where(jj == ii, 1.0, 0.0)
        tl.store(IU + pid_b * siu_b + pid_s.to(tl.int64) * (C * C) + ii * C + jj, iu)

    @triton.jit
    def _wy_prep2_kernel(
        T, KT, W, so_b, st_b, D: tl.constexpr, C: tl.constexpr, BD: tl.constexpr, PREC: tl.constexpr
    ):
        pid_s = tl.program_id(0)
        pid_b = tl.program_id(1).to(tl.int64)
        rl = tl.arange(0, C)
        t = tl.load(T + pid_b * st_b + pid_s.to(tl.int64) * (C * C) + rl[:, None] * C + rl[None, :])
        off = pid_b * so_b + (pid_s * C + rl).to(tl.int64)[:, None] * D
        for j in range(0, D, BD):
            cols = j + tl.arange(0, BD)
            kt = tl.load(KT + off + cols[None, :])
            w = _dotp(t, kt, tl.zeros([C, BD], dtype=tl.float32), PREC)
            tl.store(W + off + cols[None, :], w)

    @triton.jit
    def _wy_bwd1_kernel(
        T,
        KT,
        DW,
        DT,
        so_b,
        st_b,
        D: tl.constexpr,
        C: tl.constexpr,
        BD: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_b = tl.program_id(1).to(tl.int64)
        rl = tl.arange(0, C)
        t_off = pid_b * st_b + pid_s.to(tl.int64) * (C * C) + rl[:, None] * C + rl[None, :]
        tt = tl.trans(tl.load(T + t_off))
        off = pid_b * so_b + (pid_s * C + rl).to(tl.int64)[:, None] * D
        acc = tl.zeros([C, C], dtype=tl.float32)
        for j in range(0, D, BD):
            cols = j + tl.arange(0, BD)
            dw = tl.load(DW + off + cols[None, :])
            kt = tl.load(KT + off + cols[None, :])
            acc = _dotp(dw, tl.trans(kt), acc, PREC)
            dkt = _dotp(tt, dw, tl.zeros([C, BD], dtype=tl.float32), PREC)
            tl.store(DW + off + cols[None, :], dkt)
        tl.store(DT + t_off, acc)

    @triton.jit
    def _wy_bwd2_kernel(
        K,
        Bg,
        G,
        KT,
        AT,
        DKT,
        DAT,
        DU,
        DGL,
        DK,
        DB,
        DG,
        length,
        sk_b,
        sk_l,
        so_b,
        sdu_b,
        sgl_b,
        D: tl.constexpr,
        C: tl.constexpr,
        BD: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_b = tl.program_id(1).to(tl.int64)
        rl = tl.arange(0, C)
        rows = pid_s * C + rl
        rmask = rows < length
        du = tl.load(
            DU + pid_b * sdu_b + pid_s.to(tl.int64) * (C * C) + rl[:, None] * C + rl[None, :]
        )
        dut = tl.trans(du)
        in_off = pid_b * sk_b + rows.to(tl.int64)[:, None] * sk_l
        off = pid_b * so_b + rows.to(tl.int64)[:, None] * D
        last = (rl == C - 1)[:, None]
        for j in range(0, D, BD):
            cols = j + tl.arange(0, BD)
            k = tl.load(K + in_off + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            b = tl.load(Bg + in_off + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            g = tl.load(G + in_off + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            kt = tl.load(KT + off + cols[None, :])
            at = tl.load(AT + off + cols[None, :])
            dkt = _dotp(du, at, tl.load(DKT + off + cols[None, :]), PREC)
            dat = _dotp(dut, kt, tl.load(DAT + off + cols[None, :]), PREC)
            gamma = tl.cumsum(g, axis=0)
            eg = tl.exp(gamma)
            emg = tl.exp(-gamma)
            dk = dkt * emg + dat * b * eg
            db = dat * k * eg
            dgl = tl.load(DGL + pid_b * sgl_b + pid_s.to(tl.int64) * D + cols)
            dgam = dat * at - dkt * kt + tl.where(last, dgl[None, :], 0.0)
            dg = tl.cumsum(dgam, axis=0, reverse=True)
            tl.store(DK + in_off + cols[None, :], dk.to(DK.dtype.element_ty), mask=rmask[:, None])
            tl.store(DB + in_off + cols[None, :], db.to(DB.dtype.element_ty), mask=rmask[:, None])
            tl.store(DG + in_off + cols[None, :], dg.to(DG.dtype.element_ty), mask=rmask[:, None])

    def _scan_configs(kind: str) -> list[Any]:
        cfgs = []
        if kind == "fwd":
            cfgs.append(triton.Config({"BV": 32, "BK": 512}, num_warps=8, num_stages=1))
            cfgs.append(triton.Config({"BV": 64, "BK": 256}, num_warps=8, num_stages=1))
        else:
            cfgs.append(triton.Config({"BV": 32, "BK": 512}, num_warps=16, num_stages=1))
            cfgs.append(triton.Config({"BV": 32, "BK": 512}, num_warps=8, num_stages=1))
        cfgs.append(triton.Config({"BV": 32, "BK": 128}, num_warps=8, num_stages=1))
        cfgs.append(triton.Config({"BV": 32, "BK": 64}, num_warps=8, num_stages=1))
        return cfgs

    def _scan_operand_bytes(c: int, bk: int, bv: int, prec: str) -> int:
        return 4 * (c * bk + bk * bv) * (4 if prec == "tf32x3" else 1)

    def _prune_scan_configs(configs, named_args, **kwargs):
        d = kwargs["D"] if "D" in kwargs else named_args["D"]
        c = kwargs["C"] if "C" in kwargs else named_args["C"]
        prec = kwargs["PREC"] if "PREC" in kwargs else named_args["PREC"]
        out = []
        for cfg in configs:
            bk, bv = cfg.kwargs["BK"], cfg.kwargs["BV"]
            if d % bk or d % bv or d // bk > _MAX_NK or bk > d or bv > d:
                continue
            if _scan_operand_bytes(c, bk, bv, prec) > _SCAN_SMEM_BUDGET:
                continue
            out.append(cfg)
        if not out:
            out = [triton.Config({"BV": min(32, d), "BK": min(64, d)}, num_warps=4, num_stages=1)]
        return sorted(out, key=lambda cfg: (-cfg.kwargs["BK"], cfg.kwargs["BV"]))

    _scan_fwd = triton.autotune(
        configs=_scan_configs("fwd"),
        key=["D", "C", "S", "NB", "RECOMPUTE", "PREC"],
        prune_configs_by={"early_config_prune": _prune_scan_configs},
    )(_gdn2_scan_fwd_kernel)
    _scan_bwd = triton.autotune(
        configs=_scan_configs("bwd"),
        key=["D", "C", "S", "NB", "PREC"],
        prune_configs_by={"early_config_prune": _prune_scan_configs},
    )(_gdn2_scan_bwd_kernel)

    def _bmm_configs() -> list[Any]:
        return [
            triton.Config({"BN": 128, "BK": 64}, num_warps=8, num_stages=3),
            triton.Config({"BN": 64, "BK": 64}, num_warps=4, num_stages=3),
        ]

    def _prune_bmm_configs(configs, named_args, **kwargs):
        n = named_args["N"]
        kdim = named_args["K"]
        out = [c for c in configs if n % c.kwargs["BN"] == 0 and kdim % c.kwargs["BK"] == 0]
        return out or [triton.Config({"BN": 32, "BK": 32}, num_warps=4, num_stages=3)]

    _bmm = triton.autotune(
        configs=_bmm_configs(),
        key=["K", "N", "BM", "PREC"],
        prune_configs_by={"early_config_prune": _prune_bmm_configs},
    )(_gdn2_bmm_kernel)
else:
    _scan_fwd = None
    _scan_bwd = None
    _bmm = None
    _wy_prep1_kernel = None
    _wy_prep2_kernel = None
    _wy_bwd1_kernel = None
    _wy_bwd2_kernel = None


def _pick_sub_chunk(chunk_size: int, sub_chunk: int) -> int | None:
    """Select an internal WY sub-chunk size in ``{16, 32, 64}`` dividing ``chunk_size``."""
    if sub_chunk in (16, 32, 64) and chunk_size % sub_chunk == 0:
        return sub_chunk
    for candidate in (64, 32, 16):
        if chunk_size % candidate == 0:
            return candidate
    return None


def _triton_applicable(k: Tensor, chunk_size: int, sub_chunk: int) -> bool:
    if not triton_available(k.device):
        return False
    d = k.shape[-1]
    if d % 64 != 0 or d > _MAX_NK * 128:
        return False
    return _pick_sub_chunk(chunk_size, sub_chunk) is not None


def _to_padded_fp32(x: Tensor, nb: int, length: int, d: int, padded: int) -> Tensor:
    y = x.reshape(nb, length, d).to(torch.float32)
    if padded > length:
        y = F.pad(y, (0, 0, 0, padded - length))
    return y.contiguous()


class _Fp32MatmulGuard:
    """Context manager forcing full FP32 cuBLAS precision when TF32 is disabled."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.prev = True

    def __enter__(self) -> _Fp32MatmulGuard:
        if self.enabled:
            self.prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
        return self

    def __exit__(self, *exc) -> None:
        if self.enabled:
            torch.backends.cuda.matmul.allow_tf32 = self.prev


def _prep_block(d: int, prec: str) -> int:
    return min(64 if prec == "tf32x3" else _PREP_BD, d)


def _wy_forward_kernels(k3, b3, g3, *, length, lp, c, prec):
    nb, _, d = k3.shape
    n_sub = lp // c
    f32, dev = torch.float32, k3.device
    kt = torch.empty(nb, lp, d, dtype=f32, device=dev)
    at = torch.empty(nb, lp, d, dtype=f32, device=dev)
    iu = torch.empty(nb, n_sub, c, c, dtype=f32, device=dev)
    e = torch.empty(nb, n_sub, d, dtype=f32, device=dev)
    bd = _prep_block(d, prec)
    grid = (n_sub, nb)
    _wy_prep1_kernel[grid](
        k3,
        b3,
        g3,
        kt,
        at,
        iu,
        e,
        length,
        k3.stride(0),
        k3.stride(1),
        kt.stride(0),
        iu.stride(0),
        e.stride(0),
        D=d,
        C=c,
        BD=bd,
        PREC=prec,
        num_warps=8,
        num_stages=1,
    )
    eye = torch.eye(c, dtype=f32, device=dev)
    t = torch.linalg.solve_triangular(iu, eye.expand(nb, n_sub, c, c), upper=True).contiguous()
    w = torch.empty_like(kt)
    _wy_prep2_kernel[grid](
        t, kt, w, kt.stride(0), t.stride(0), D=d, C=c, BD=bd, PREC=prec, num_warps=8, num_stages=1
    )
    return kt, at, w, e, t


def _wy_backward_kernels(k3, b3, g3, kt, at, t, dw, dat, dgl, *, length, lp, c, prec):
    nb, _, d = k3.shape
    n_sub = lp // c
    bd = _prep_block(d, prec)
    grid = (n_sub, nb)
    dt = torch.empty_like(t)
    _wy_bwd1_kernel[grid](
        t,
        kt,
        dw,
        dt,
        kt.stride(0),
        t.stride(0),
        D=d,
        C=c,
        BD=bd,
        PREC=prec,
        num_warps=8,
        num_stages=1,
    )
    with _Fp32MatmulGuard(prec != "tf32"):
        tt = t.transpose(-1, -2)
        du = (-torch.triu(torch.matmul(torch.matmul(tt, dt), tt), diagonal=1)).contiguous()
    dk, db, dg = torch.empty_like(k3), torch.empty_like(b3), torch.empty_like(g3)
    bd2 = min(bd, _PREP_BD_BWD2)
    _wy_bwd2_kernel[grid](
        k3,
        b3,
        g3,
        kt,
        at,
        dw,
        dat,
        du,
        dgl,
        dk,
        db,
        dg,
        length,
        k3.stride(0),
        k3.stride(1),
        kt.stride(0),
        du.stride(0),
        dgl.stride(0),
        D=d,
        C=c,
        BD=bd2,
        PREC=prec,
        num_warps=8,
        num_stages=1,
    )
    return dk, db, dg


def _launch_scan_fwd(a, w, u, e, m0, states, *, n_sub, s_per_chunk, prec):
    nb, lp, d = a.shape
    c = lp // n_sub
    grid = lambda meta: (d // meta["BV"], nb, 1)
    _scan_fwd[grid](
        a,
        w,
        u,
        e,
        m0,
        states,
        states,
        a,
        n_sub,
        0,
        n_sub,
        a.stride(0),
        e.stride(0),
        m0.stride(0),
        states.stride(0),
        0,
        0,
        nb,
        D=d,
        C=c,
        S=s_per_chunk,
        RECOMPUTE=False,
        PREC=prec,
    )


def _launch_scan_recompute(a, w, u, e, m0, states, wsm, qbuf, *, c0, c1, n_sub, s_per_chunk, prec):
    nb, lp, d = a.shape
    c = lp // n_sub
    grid = lambda meta: (d // meta["BV"], nb, c1 - c0)
    _scan_fwd[grid](
        a,
        w,
        u,
        e,
        m0,
        states,
        wsm,
        qbuf,
        n_sub,
        c0,
        0,
        a.stride(0),
        e.stride(0),
        m0.stride(0),
        states.stride(0),
        wsm.stride(0),
        qbuf.stride(0),
        nb,
        D=d,
        C=c,
        S=s_per_chunk,
        RECOMPUTE=True,
        PREC=prec,
    )


def _launch_scan_bwd(
    a,
    w,
    e,
    wsm,
    wsdn,
    du,
    dgp,
    gstates,
    dm_in,
    dm_out,
    *,
    s_begin,
    n_local,
    n_sub,
    s_per_chunk,
    prec,
):
    nb, lp, d = a.shape
    c = lp // n_sub
    grid = lambda meta: (d // meta["BV"], nb, 1)
    _scan_bwd[grid](
        a,
        w,
        e,
        wsm,
        wsdn,
        du,
        dgp,
        gstates,
        dm_in,
        dm_out,
        s_begin,
        n_local,
        n_sub,
        a.stride(0),
        e.stride(0),
        gstates.stride(0),
        wsm.stride(0),
        wsdn.stride(0),
        dgp.stride(0),
        dm_in.stride(0),
        dgp.shape[2],
        nb,
        D=d,
        C=c,
        S=s_per_chunk,
        PREC=prec,
    )


def _launch_bmm(x, y, z, *, n_local, alpha, transpose_y, prec):
    nb, _, m, kdim = x.shape
    n_out = z.shape[-1]
    if transpose_y:
        syk, syn = y.stride(3), y.stride(2)
    else:
        syk, syn = y.stride(2), y.stride(3)
    grid = lambda meta: (n_out // meta["BN"], n_local, nb)
    _bmm[grid](
        x,
        y,
        z,
        kdim,
        n_out,
        alpha,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        y.stride(0),
        y.stride(1),
        syk,
        syn,
        z.stride(0),
        z.stride(1),
        z.stride(2),
        z.stride(3),
        BM=m,
        PREC=prec,
    )


class _GDN2ChunkStates(torch.autograd.Function):
    """Chunk-boundary states of the GDN2 recurrence with Triton forward and backward."""

    @staticmethod
    def forward(ctx, k, u, b, g, m0, chunk_size, sub_chunk, precision, workspace_bytes):
        lead = tuple(k.shape[:-2])
        length, d = k.shape[-2], k.shape[-1]
        nb = int(math.prod(lead)) if lead else 1
        c = sub_chunk
        s_per_chunk = chunk_size // c
        n_chunks = (length + chunk_size - 1) // chunk_size
        lp = ((length + c - 1) // c) * c
        n_sub = lp // c

        k3, b3, g3 = (x.reshape(nb, length, d).contiguous() for x in (k, b, g))
        uf = _to_padded_fp32(u, nb, length, d, lp)
        _, at, w, e, _ = _wy_forward_kernels(k3, b3, g3, length=length, lp=lp, c=c, prec=precision)
        m0f = m0.reshape(nb, d, d).to(torch.float32).contiguous()
        states = torch.empty(nb, n_chunks, d, d, dtype=torch.float32, device=k.device)
        _launch_scan_fwd(
            at, w, uf, e, m0f, states, n_sub=n_sub, s_per_chunk=s_per_chunk, prec=precision
        )

        ctx.save_for_backward(k, u, b, g, m0, states)
        ctx.meta = (
            lead,
            length,
            d,
            nb,
            c,
            s_per_chunk,
            n_chunks,
            lp,
            n_sub,
            precision,
            workspace_bytes,
        )
        return states.reshape(*lead, n_chunks, d, d)

    @staticmethod
    def backward(ctx, grad_states):
        k, u, b, g, m0, states = ctx.saved_tensors
        lead, length, d, nb, c, s_per_chunk, n_chunks, lp, n_sub, precision, workspace_bytes = (
            ctx.meta
        )
        dev = k.device
        f32 = torch.float32

        gs = grad_states.reshape(nb, n_chunks, d, d).to(f32).contiguous()
        k3, b3, g3 = (x.reshape(nb, length, d).contiguous() for x in (k, b, g))
        uf = _to_padded_fp32(u, nb, length, d, lp)
        m0f = m0.reshape(nb, d, d).to(f32).contiguous()
        kt, at, w, e, t = _wy_forward_kernels(k3, b3, g3, length=length, lp=lp, c=c, prec=precision)

        per_chunk = s_per_chunk * (2 * d * d + c * d) * 4 * nb
        group = int(max(1, min(n_chunks, workspace_bytes // max(per_chunk, 1))))
        slots = group * s_per_chunk
        nvmax = d // 32
        wsm = torch.empty(nb, slots + 1, d, d, dtype=f32, device=dev)
        wsdn = torch.empty(nb, slots, d, d, dtype=f32, device=dev)
        qbuf = torch.empty(nb, slots * c, d, dtype=f32, device=dev)
        dgp = torch.zeros(nb, slots, nvmax, d, dtype=f32, device=dev)

        da = torch.empty_like(at)
        dw = torch.empty_like(w)
        du = torch.empty_like(uf)
        dgamma_c = torch.empty(nb, n_sub, d, dtype=f32, device=dev)
        carry = torch.zeros(nb, d, d, dtype=f32, device=dev)
        carry_out = torch.empty_like(carry)

        for c0 in range(((n_chunks - 1) // group) * group, -1, -group):
            c1 = min(c0 + group, n_chunks)
            s_begin = c0 * s_per_chunk
            s_end = min(c1 * s_per_chunk, n_sub)
            n_local = s_end - s_begin
            rows = slice(s_begin * c, s_end * c)

            _launch_scan_recompute(
                at,
                w,
                uf,
                e,
                m0f,
                states,
                wsm,
                qbuf,
                c0=c0,
                c1=c1,
                n_sub=n_sub,
                s_per_chunk=s_per_chunk,
                prec=precision,
            )
            wsm[:, n_local].copy_(states[:, c1 - 1])
            _launch_scan_bwd(
                at,
                w,
                e,
                wsm,
                wsdn,
                du,
                dgp,
                gs,
                carry,
                carry_out,
                s_begin=s_begin,
                n_local=n_local,
                n_sub=n_sub,
                s_per_chunk=s_per_chunk,
                prec=precision,
            )
            du_v = du[:, rows].view(nb, n_local, c, d)
            _launch_bmm(
                du_v,
                wsm,
                da[:, rows].view(nb, n_local, c, d),
                n_local=n_local,
                alpha=-1.0,
                transpose_y=True,
                prec=precision,
            )
            _launch_bmm(
                qbuf[:, : n_local * c].view(nb, n_local, c, d),
                wsdn,
                dw[:, rows].view(nb, n_local, c, d),
                n_local=n_local,
                alpha=-1.0,
                transpose_y=True,
                prec=precision,
            )
            dgamma_c[:, s_begin:s_end] = dgp[:, :n_local].sum(dim=2)
            carry, carry_out = carry_out, carry

        dk, db, dg = _wy_backward_kernels(
            k3, b3, g3, kt, at, t, dw, da, dgamma_c, length=length, lp=lp, c=c, prec=precision
        )
        du_out = du[:, :length].reshape(*lead, length, d).to(u.dtype)
        dm0 = carry.reshape(*lead, d, d).to(m0.dtype)
        shape = (*lead, length, d)
        return (
            dk.reshape(shape),
            du_out,
            db.reshape(shape),
            dg.reshape(shape),
            dm0,
            None,
            None,
            None,
            None,
        )


def gdn2_chunk_states_triton(
    k: Tensor,
    u: Tensor,
    b: Tensor | None,
    g: Tensor,
    m0: Tensor,
    chunk_size: int,
    sub_chunk_size: int = 64,
    *,
    precision: str = "tf32",
    workspace_bytes: int = _DEFAULT_WORKSPACE_BYTES,
) -> Tensor:
    """Triton-backed drop-in for :func:`gdn2_chunk_states_reference`.

    Args:
        k: Keys ``[..., L, d]`` (BF16 or FP32).
        u: Gated values ``[..., L, d]``.
        b: Erase gates ``[..., L, d]`` or ``None`` for unit erase (``stable_gdn2``).
        g: Per-channel log decays ``[..., L, d]``.
        m0: Initial state ``[..., d, d]``.
        chunk_size: Tokens per committed chunk.
        sub_chunk_size: WY sub-chunk size (power of two in ``[16, 64]`` dividing ``chunk_size``).
        precision: FP32 tensor-core matmul precision (``"tf32"``, ``"tf32x3"``, or ``"ieee"``).
        workspace_bytes: Maximum backward recompute workspace in bytes.

    Returns:
        FP32 tensor of shape ``[..., n_chunks, d, d]`` containing post-chunk states.
    """
    if precision not in _VALID_PRECISION:
        raise ValueError(f"precision must be one of {_VALID_PRECISION}, got {precision!r}.")
    if not _triton_applicable(k, chunk_size, sub_chunk_size):
        return gdn2_chunk_states_reference(k, u, b, g, m0, chunk_size, sub_chunk_size)
    b_eff = torch.ones_like(k) if b is None else b
    c = _pick_sub_chunk(chunk_size, sub_chunk_size)
    return _GDN2ChunkStates.apply(k, u, b_eff, g, m0, chunk_size, c, precision, workspace_bytes)


def memt_memory_scan_triton(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    b: Tensor | None,
    w: Tensor,
    *,
    sample_offsets: Tensor,
    turn_offsets: Tensor,
    commit_mask: Tensor,
    scale: float,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    sub_chunk_size: int = 64,
    precision: str = "tf32",
) -> tuple[Tensor, Tensor | None]:
    """Triton-backed packed/THD MemT memory scan with automatic PyTorch fallback.

    Matches :func:`memt_memory_scan_reference` semantics for both ``stable_gdn2`` (``b=None``)
    and ``gdn2`` (explicit ``b``), MHA/GQA head geometries, and ``fixed_tokens_v1`` chunking.
    """
    if not triton_available(q.device) or q.shape[-1] % 64 != 0 or q.shape[-1] > _MAX_NK * 128:
        return memt_memory_scan_reference(
            q,
            k,
            v,
            g,
            b,
            w,
            sample_offsets=sample_offsets,
            turn_offsets=turn_offsets,
            commit_mask=commit_mask,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            sub_chunk_size=sub_chunk_size,
        )

    _, total_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    groups = num_q_heads // num_kv_heads
    samples = [int(x) for x in sample_offsets.detach().cpu().tolist()]
    turns = [int(x) for x in turn_offsets.detach().cpu().tolist()]
    commits = [bool(x) for x in commit_mask.detach().cpu().tolist()]
    num_samples = len(samples) - 1

    # Transpose once to [H, T, D] for Triton scan and readout matmuls.
    q_h = q[0].transpose(0, 1).float()  # [Hq, T, D]
    k_h = k[0].transpose(0, 1).contiguous()  # [Hkv, T, D]
    u_h = (w[0].float() * v[0].float()).transpose(0, 1).contiguous()  # [Hkv, T, D]
    g_h = g[0].transpose(0, 1).float().contiguous()  # [Hkv, T, D]
    b_h = None if b is None else b[0].transpose(0, 1).contiguous()

    read_segments: list[Tensor] = []
    final_states: list[Tensor] = []

    turn_idx = 0
    num_turns = len(turns) - 1
    for sample_idx in range(num_samples):
        s_start, s_end = samples[sample_idx], samples[sample_idx + 1]
        s_turns: list[tuple[int, int, bool]] = []
        while turn_idx < num_turns and turns[turn_idx] < s_end:
            s_turns.append((turns[turn_idx], turns[turn_idx + 1], commits[turn_idx]))
            turn_idx += 1

        m0 = (
            initial_state[sample_idx].float()
            if initial_state is not None
            else q_h.new_zeros(num_kv_heads, head_dim, head_dim)
        )

        # Check whether this sample has fixed-token uniform chunk size usable by Triton scan.
        n_sample_turns = len(s_turns)
        first_chunk_len = s_turns[0][1] - s_turns[0][0]
        interior_uniform = all(
            (te - ts) == first_chunk_len and commit for ts, te, commit in s_turns[:-1]
        )
        can_use_triton_sample = (
            interior_uniform
            and _pick_sub_chunk(first_chunk_len, sub_chunk_size) is not None
            and (n_sample_turns == 1 or (s_turns[-1][1] - s_turns[-1][0]) <= first_chunk_len)
        )

        if can_use_triton_sample:
            # Determine how many leading tokens actually need to be committed.
            last_commit = s_turns[-1][2]
            if n_sample_turns == 1:
                if last_commit and output_final_state:
                    states = gdn2_chunk_states_triton(
                        k_h[:, s_start:s_end, :],
                        u_h[:, s_start:s_end, :],
                        None if b_h is None else b_h[:, s_start:s_end, :],
                        g_h[:, s_start:s_end, :],
                        m0,
                        chunk_size=first_chunk_len,
                        sub_chunk_size=sub_chunk_size,
                        precision=precision,
                    )
                    final_sample_state = states[:, -1]
                else:
                    final_sample_state = m0
                snap_states = [m0]
            else:
                commit_end = s_end if (last_commit and output_final_state) else s_turns[-1][0]
                states = gdn2_chunk_states_triton(
                    k_h[:, s_start:commit_end, :],
                    u_h[:, s_start:commit_end, :],
                    None if b_h is None else b_h[:, s_start:commit_end, :],
                    g_h[:, s_start:commit_end, :],
                    m0,
                    chunk_size=first_chunk_len,
                    sub_chunk_size=sub_chunk_size,
                    precision=precision,
                )
                # Chunk 0 reads m0; chunk c >= 1 reads states[:, c - 1].
                snap_states = [m0] + [states[:, c - 1] for c in range(1, n_sample_turns)]
                final_sample_state = states[:, -1]

            for (t_start, t_end, _), snap in zip(s_turns, snap_states):
                q_chunk = q_h[:, t_start:t_end, :]
                if groups == 1:
                    r_chunk = torch.matmul(q_chunk, snap) * scale
                else:
                    q_grouped = q_chunk.view(num_kv_heads, groups, t_end - t_start, head_dim)
                    r_chunk = (
                        torch.matmul(q_grouped, snap.unsqueeze(1)).reshape(
                            num_q_heads, t_end - t_start, head_dim
                        )
                        * scale
                    )
                read_segments.append(r_chunk.transpose(0, 1).to(v.dtype))
            if output_final_state:
                final_states.append(final_sample_state)
        else:
            # Fallback for irregular per-sample turn lengths.
            sub_turns = torch.tensor(
                [0] + [te - s_start for _, te, _ in s_turns], dtype=torch.int32, device=q.device
            )
            sub_samples = torch.tensor([0, s_end - s_start], dtype=torch.int32, device=q.device)
            sub_commits = torch.tensor(
                [commit for _, _, commit in s_turns], dtype=torch.bool, device=q.device
            )
            sub_init = None if initial_state is None else initial_state[sample_idx : sample_idx + 1]
            sub_read, sub_final = memt_memory_scan_reference(
                q[:, s_start:s_end],
                k[:, s_start:s_end],
                v[:, s_start:s_end],
                g[:, s_start:s_end],
                None if b is None else b[:, s_start:s_end],
                w[:, s_start:s_end],
                sample_offsets=sub_samples,
                turn_offsets=sub_turns,
                commit_mask=sub_commits,
                scale=scale,
                initial_state=sub_init,
                output_final_state=output_final_state,
                sub_chunk_size=sub_chunk_size,
            )
            read_segments.append(sub_read[0])
            if output_final_state and sub_final is not None:
                final_states.append(sub_final[0])

    readout = torch.cat(read_segments, dim=0).unsqueeze(0)
    final_state_tensor = torch.stack(final_states, dim=0) if output_final_state else None
    return readout, final_state_tensor
