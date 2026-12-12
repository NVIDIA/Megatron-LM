# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""RMSNorm forward and backward kernels in CuTe DSL with Transformer Engine's numerics.

They replace TE's ``rmsnorm_fwd_general_kernel``, ``rmsnorm_bwd_general_kernel`` and
``rmsnorm_bwd_finalize_general_kernel`` for bf16 activations
(``te_rmsnorm_cute_dsl`` routes TE's RMSNorm calls here).

Terms and dtypes follow TE's ``rmsnorm_fwd_kernels.cuh`` / ``rmsnorm_bwd_kernels.cuh``:

* forward: ``rs = rsqrt(sum(x^2) / N + eps)`` in fp32, ``y = g * (rs * x)`` (``g = gamma``,
  or ``1 + gamma`` with zero-centered gamma) rounded to bf16; ``rs`` is returned in fp32.
* backward: ``y = rs * x``, ``dy = g * dz``, ``mdyy = sum(dy * y) / N``,
  ``dx = rs * (dy - mdyy * y)`` rounded to bf16; dgamma partials ``sum_rows(dz * y)`` in fp32
  per CTA, summed in a fixed order by a finalize kernel and rounded to the weight dtype.

Only the summation order differs from TE, so results are close to, not bitwise equal with,
TE's; they are deterministic for a given GPU and SM margin.

Each CTA owns whole rows (a persistent grid of ``(SMs - sm_margin) * CTAS_PER_SM`` CTAs,
honouring TE's SM-margin contract) and keeps its rows in registers between the reduction and
the normalisation, so ``x`` (and ``dz``) are read from DRAM once. Widths must be a multiple of
128 and at most 32768 (``row_layout``).

Registered as ``torch.ops.megatron_rmsnorm.fwd`` and ``torch.ops.megatron_rmsnorm.bwd``.
"""

from functools import lru_cache
from typing import Callable, Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.experimental import primitives as prims

_VEC = 8  # bf16 elements per 16-byte vector
_WARP = 32
_FIN_WARPS = 8
_FIN_VEC = 4  # fp32 elements per 16-byte vector

_TORCH_TO_CUTLASS = {torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32}


def row_layout(n: int) -> Optional[tuple[int, int]]:
    """Return ``(THREADS, VPT)`` with ``n == THREADS * VPT * 8``, or None."""
    if n % (_VEC * 16) != 0:
        return None
    num_vec = n // _VEC
    for threads in (256, 128, 512, 64):
        if num_vec % threads == 0 and num_vec // threads <= 8:
            return threads, num_vec // threads
    return None


# ---------------------------------------------------------------------------
# Device kernels
# ---------------------------------------------------------------------------


@cute.kernel
def _fwd_kernel(
    x: cute.Tensor,  # [M, N] bf16
    w: cute.Tensor,  # [N] bf16 or fp32
    y: cute.Tensor,  # [M, N] bf16
    rstd: cute.Tensor,  # [M] fp32
    eps: cutlass.Float32,
    N: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    VPT: cutlass.Constexpr,
    ROWS: cutlass.Constexpr,
    ZCG: cutlass.Constexpr,
) -> None:
    NW = THREADS // _WARP
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    nctas, _, _ = cute.arch.grid_dim()
    warp = tid // _WARP
    lane = tid % _WARP
    # [parity][row][warp] partial sums; double-buffered so one barrier per row group.
    red = cutlass.Array(cutlass.Float32, 2 * ROWS * NW, space=cutlass.AddressSpace.smem)
    red_ptr = red.data_ptr()
    xp = x.iterator.raw_ptr()
    yp = y.iterator.raw_ptr()
    wp = w.iterator.raw_ptr()
    rp = rstd.iterator.raw_ptr()
    num_rows = x.shape[0]
    rn = cutlass.Float32(1.0 / N)

    gam = []
    for j in cutlass.range_constexpr(VPT):
        g = (wp + (j * THREADS + tid) * _VEC).load(count=_VEC, alignment=16)
        g = g.to(cutlass.Float32)
        if cutlass.const_expr(ZCG):
            g = g + cutlass.Float32(1.0)
        gam.append(g)

    parity = cutlass.Int32(0)
    for row0 in range(bid * ROWS, num_rows, nctas * ROWS):
        xs = []
        for r in cutlass.range_constexpr(ROWS):
            for j in cutlass.range_constexpr(VPT):
                off = (row0 + r) * N + (j * THREADS + tid) * _VEC
                xs.append((xp + off).load(count=_VEC, alignment=16))
        sbase = red_ptr + parity * (ROWS * NW)
        for r in cutlass.range_constexpr(ROWS):
            ss = cutlass.Float32(0.0)
            for j in cutlass.range_constexpr(VPT):
                xf = xs[r * VPT + j].to(cutlass.Float32)
                ss = ss + (xf * xf).reduce("add")
            for sh in [16, 8, 4, 2, 1]:
                ss = ss + cute.arch.shuffle_sync_bfly(ss, sh)
            if lane == 0:
                (sbase + r * NW + warp).store(ss)
        prims.barrier_cta_sync(0)
        parity = 1 - parity
        for r in cutlass.range_constexpr(ROWS):
            tot = cutlass.Float32(0.0)
            for wi in cutlass.range_constexpr(NW):
                tot = tot + (sbase + r * NW + wi).load()
            rs = cute.math.rsqrt(tot * rn + eps, approx=True)
            if tid == 0:
                (rp + row0 + r).store(rs)
            for j in cutlass.range_constexpr(VPT):
                z = gam[j] * (xs[r * VPT + j].to(cutlass.Float32) * rs)
                off = (row0 + r) * N + (j * THREADS + tid) * _VEC
                (yp + off).store(z.to(cutlass.BFloat16), alignment=16)


@cute.kernel
def _bwd_kernel(
    dz: cute.Tensor,  # [M, N] bf16
    x: cute.Tensor,  # [M, N] bf16
    rstd: cute.Tensor,  # [M] fp32
    w: cute.Tensor,  # [N] bf16 or fp32
    dx: cute.Tensor,  # [M, N] bf16
    dwp: cute.Tensor,  # [G, N] fp32 dgamma partials, G = grid size
    N: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    VPT: cutlass.Constexpr,
    ROWS: cutlass.Constexpr,
    ZCG: cutlass.Constexpr,
) -> None:
    NW = THREADS // _WARP
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    nctas, _, _ = cute.arch.grid_dim()
    warp = tid // _WARP
    lane = tid % _WARP
    red = cutlass.Array(cutlass.Float32, 2 * ROWS * NW, space=cutlass.AddressSpace.smem)
    red_ptr = red.data_ptr()
    dzp = dz.iterator.raw_ptr()
    xp = x.iterator.raw_ptr()
    rp = rstd.iterator.raw_ptr()
    wp = w.iterator.raw_ptr()
    dxp = dx.iterator.raw_ptr()
    pp = dwp.iterator.raw_ptr()
    num_rows = x.shape[0]
    rn = cutlass.Float32(1.0 / N)

    gam = []
    for j in cutlass.range_constexpr(VPT):
        gam.append((wp + (j * THREADS + tid) * _VEC).load(count=_VEC, alignment=16))

    acc = cutlass.Array(cutlass.Float32, VPT * _VEC, space=cutlass.AddressSpace.rmem)
    for i in cutlass.range_constexpr(VPT * _VEC):
        acc[i] = cutlass.Float32(0.0)

    parity = cutlass.Int32(0)
    for row0 in range(bid * ROWS, num_rows, nctas * ROWS):
        xs = []
        dzs = []
        rss = []
        for r in cutlass.range_constexpr(ROWS):
            rss.append((rp + row0 + r).load())
            for j in cutlass.range_constexpr(VPT):
                off = (row0 + r) * N + (j * THREADS + tid) * _VEC
                xs.append((xp + off).load(count=_VEC, alignment=16))
                dzs.append((dzp + off).load(count=_VEC, alignment=16))
        sbase = red_ptr + parity * (ROWS * NW)
        for r in cutlass.range_constexpr(ROWS):
            s = cutlass.Float32(0.0)
            for j in cutlass.range_constexpr(VPT):
                yv = xs[r * VPT + j].to(cutlass.Float32) * rss[r]
                g = gam[j].to(cutlass.Float32)
                if cutlass.const_expr(ZCG):
                    g = g + cutlass.Float32(1.0)
                dzf = dzs[r * VPT + j].to(cutlass.Float32)
                dyv = g * dzf
                s = s + (dyv * yv).reduce("add")
                dzy = dzf * yv
                for e in cutlass.range_constexpr(_VEC):
                    acc[j * _VEC + e] = acc[j * _VEC + e] + dzy[e]
            for sh in [16, 8, 4, 2, 1]:
                s = s + cute.arch.shuffle_sync_bfly(s, sh)
            if lane == 0:
                (sbase + r * NW + warp).store(s)
        prims.barrier_cta_sync(0)
        parity = 1 - parity
        for r in cutlass.range_constexpr(ROWS):
            tot = cutlass.Float32(0.0)
            for wi in cutlass.range_constexpr(NW):
                tot = tot + (sbase + r * NW + wi).load()
            mdyy = tot * rn
            for j in cutlass.range_constexpr(VPT):
                yv = xs[r * VPT + j].to(cutlass.Float32) * rss[r]
                g = gam[j].to(cutlass.Float32)
                if cutlass.const_expr(ZCG):
                    g = g + cutlass.Float32(1.0)
                dyv = g * dzs[r * VPT + j].to(cutlass.Float32)
                dxv = (dyv - yv * mdyy) * rss[r]
                off = (row0 + r) * N + (j * THREADS + tid) * _VEC
                (dxp + off).store(dxv.to(cutlass.BFloat16), alignment=16)

    accp = acc.data_ptr()
    for j in cutlass.range_constexpr(VPT):
        part = (accp + j * _VEC).load(count=_VEC)
        (pp + bid * N + (j * THREADS + tid) * _VEC).store(part, alignment=16)


@cute.kernel
def _fin_kernel(
    dwp: cute.Tensor,  # [G, N] fp32
    dw: cute.Tensor,  # [N] weight dtype
    N: cutlass.Constexpr,
    OUT_DTYPE: cutlass.Constexpr,
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = tid // _WARP
    lane = tid % _WARP
    col = (bid * _WARP + lane) * _FIN_VEC
    pp = dwp.iterator.raw_ptr()
    op = dw.iterator.raw_ptr()
    num_parts = dwp.shape[0]
    red = cutlass.Array(
        cutlass.Float32, _FIN_WARPS * _WARP * _FIN_VEC, space=cutlass.AddressSpace.smem
    )
    red_ptr = red.data_ptr()

    a0 = cutlass.Float32(0.0)
    a1 = cutlass.Float32(0.0)
    a2 = cutlass.Float32(0.0)
    a3 = cutlass.Float32(0.0)
    for r in range(warp, num_parts, _FIN_WARPS):
        v = (pp + r * N + col).load(count=_FIN_VEC, alignment=16)
        a0 = a0 + v[0]
        a1 = a1 + v[1]
        a2 = a2 + v[2]
        a3 = a3 + v[3]
    sbase = (warp * _WARP + lane) * _FIN_VEC
    (red_ptr + sbase + 0).store(a0)
    (red_ptr + sbase + 1).store(a1)
    (red_ptr + sbase + 2).store(a2)
    (red_ptr + sbase + 3).store(a3)
    prims.barrier_cta_sync(0)
    if warp == 0:
        t0 = cutlass.Float32(0.0)
        t1 = cutlass.Float32(0.0)
        t2 = cutlass.Float32(0.0)
        t3 = cutlass.Float32(0.0)
        for k in cutlass.range_constexpr(_FIN_WARPS):
            kb = (k * _WARP + lane) * _FIN_VEC
            t0 = t0 + (red_ptr + kb + 0).load()
            t1 = t1 + (red_ptr + kb + 1).load()
            t2 = t2 + (red_ptr + kb + 2).load()
            t3 = t3 + (red_ptr + kb + 3).load()
        out = cutlass.Vector.from_elements((t0, t1, t2, t3), cutlass.Float32)
        (op + col).store(out.to(OUT_DTYPE))


# ---------------------------------------------------------------------------
# Host launchers
# ---------------------------------------------------------------------------


@cute.jit
def _fwd_host(
    x: cute.Tensor,
    w: cute.Tensor,
    y: cute.Tensor,
    rstd: cute.Tensor,
    eps: cutlass.Float32,
    nctas: cutlass.Int32,
    stream,
    N: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    VPT: cutlass.Constexpr,
    ROWS: cutlass.Constexpr,
    CTAS_PER_SM: cutlass.Constexpr,
    ZCG: cutlass.Constexpr,
) -> None:
    _fwd_kernel(x, w, y, rstd, eps, N, THREADS, VPT, ROWS, ZCG).launch(
        grid=(nctas, 1, 1), block=(THREADS, 1, 1), min_blocks_per_mp=CTAS_PER_SM, stream=stream
    )


@cute.jit
def _bwd_host(
    dz: cute.Tensor,
    x: cute.Tensor,
    rstd: cute.Tensor,
    w: cute.Tensor,
    dx: cute.Tensor,
    dwp: cute.Tensor,
    nctas: cutlass.Int32,
    stream,
    N: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    VPT: cutlass.Constexpr,
    ROWS: cutlass.Constexpr,
    CTAS_PER_SM: cutlass.Constexpr,
    ZCG: cutlass.Constexpr,
) -> None:
    _bwd_kernel(dz, x, rstd, w, dx, dwp, N, THREADS, VPT, ROWS, ZCG).launch(
        grid=(nctas, 1, 1), block=(THREADS, 1, 1), min_blocks_per_mp=CTAS_PER_SM, stream=stream
    )


@cute.jit
def _fin_host(
    dwp: cute.Tensor, dw: cute.Tensor, stream, N: cutlass.Constexpr, OUT_DTYPE: cutlass.Constexpr
) -> None:
    _fin_kernel(dwp, dw, N, OUT_DTYPE).launch(
        grid=(N // (_WARP * _FIN_VEC), 1, 1), block=(_FIN_WARPS * _WARP, 1, 1), stream=stream
    )


# ---------------------------------------------------------------------------
# Launch configurations: (THREADS, ROWS per iteration, CTAS_PER_SM) per width
# ---------------------------------------------------------------------------

# Chosen by a one-GPU sweep on GB300 at sm_margin 40 (kernel time via kineto):
# fwd 10240 60.9 us vs TE 386.8 us (copy roofline 51.3 us); bwd 10240 123.0 us vs
# TE 473.4 us; fwd 3072 13.4 us vs TE 71.3 us; bwd 3072 40.1 us vs TE 110.6 us.
# The backward grids keep the dgamma partial buffer at or below TE's workspace.
CONFIG: dict[tuple[str, int], tuple[int, int, int]] = {
    ("fwd", 10240): (128, 2, 2),
    ("fwd", 3072): (192, 4, 4),
    ("bwd", 10240): (256, 2, 1),
    ("bwd", 3072): (192, 2, 2),
}


def config(kind: str, n: int, rows: int) -> tuple[int, int, int]:
    """Return ``(THREADS, ROWS, CTAS_PER_SM)`` for a launch over ``rows`` rows."""
    threads, nrows, ctas = CONFIG.get((kind, n), (*row_layout(n)[:1], 1, 2))
    if rows % nrows != 0:
        nrows = 1
    return threads, nrows, ctas


# ---------------------------------------------------------------------------
# Compile factories (one binary per width / weight dtype / gamma mode / config)
# ---------------------------------------------------------------------------


def _rows(dtype, n: int, sym_m):
    return make_fake_compact_tensor(dtype, (sym_m, n), stride_order=(1, 0), assumed_align=16)


def _vec(dtype, n):
    return make_fake_compact_tensor(dtype, (n,), assumed_align=16)


@lru_cache(maxsize=None)
def compile_fwd(
    N: int = 10240,
    W_DTYPE: type = cutlass.BFloat16,
    ZCG: bool = False,
    THREADS: int = 256,
    ROWS: int = 1,
    CTAS_PER_SM: int = 4,
) -> Callable:
    """Compile the forward kernel for width ``N``."""
    sym_m = cute.sym_int64(divisibility=ROWS)
    return cute.compile(
        _fwd_host,
        _rows(cutlass.BFloat16, N, sym_m),
        _vec(W_DTYPE, N),
        _rows(cutlass.BFloat16, N, sym_m),
        make_fake_compact_tensor(cutlass.Float32, (sym_m,), assumed_align=16),
        cutlass.Float32(1e-5),
        cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        N,
        THREADS,
        N // (_VEC * THREADS),
        ROWS,
        CTAS_PER_SM,
        ZCG,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def compile_bwd(
    N: int = 10240,
    W_DTYPE: type = cutlass.BFloat16,
    ZCG: bool = False,
    THREADS: int = 256,
    ROWS: int = 1,
    CTAS_PER_SM: int = 2,
) -> Callable:
    """Compile the backward kernel for width ``N``."""
    sym_m = cute.sym_int64(divisibility=ROWS)
    sym_g = cute.sym_int64()
    return cute.compile(
        _bwd_host,
        _rows(cutlass.BFloat16, N, sym_m),
        _rows(cutlass.BFloat16, N, sym_m),
        make_fake_compact_tensor(cutlass.Float32, (sym_m,), assumed_align=16),
        _vec(W_DTYPE, N),
        _rows(cutlass.BFloat16, N, sym_m),
        _rows(cutlass.Float32, N, sym_g),
        cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        N,
        THREADS,
        N // (_VEC * THREADS),
        ROWS,
        CTAS_PER_SM,
        ZCG,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def compile_fin(N: int = 10240, W_DTYPE: type = cutlass.BFloat16) -> Callable:
    """Compile the dgamma finalize kernel for width ``N``."""
    return cute.compile(
        _fin_host,
        _rows(cutlass.Float32, N, cute.sym_int64()),
        _vec(W_DTYPE, N),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        N,
        W_DTYPE,
        options="--enable-tvm-ffi",
    )


# ---------------------------------------------------------------------------
# torch.library registration
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _grid(rows: int, device: torch.device, sm_margin: int, ctas_per_sm: int, nrows: int) -> int:
    sms = max(1, _num_sms(device.index) - sm_margin)
    return max(1, min(rows // nrows, sms * ctas_per_sm))


def supports(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Whether the kernels cover this (x, gamma) pair.

    Args:
        x: The norm input, ``[..., N]``.
        w: The norm weight, ``[N]``.

    Returns:
        True for bf16 CUDA ``x`` with a bf16 or fp32 weight, a width ``row_layout`` takes and
        16-byte aligned bases.
    """
    n = w.numel()
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and w.dtype in _TORCH_TO_CUTLASS
        and x.numel() % max(n, 1) == 0
        and x.shape[-1] == n
        and row_layout(n) is not None
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
    )


def _fwd_cuda(x, w, eps, sm_margin, zero_centered_gamma):
    n = w.numel()
    x2 = x.reshape(-1, n)
    w1 = w.reshape(n)
    y = torch.empty_like(x2)
    rows = x2.shape[0]
    rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
    if rows > 0:
        threads, nrows, ctas = config("fwd", n, rows)
        fn = compile_fwd(
            n, _TORCH_TO_CUTLASS[w.dtype], bool(zero_centered_gamma), threads, nrows, ctas
        )
        fn(x2, w1, y, rstd, eps, _grid(rows, x.device, sm_margin, ctas, nrows))
    return y.view(x.shape), rstd


def _fwd_meta(x, w, eps, sm_margin, zero_centered_gamma):
    rows = x.numel() // w.numel()
    return torch.empty_like(x), x.new_empty((rows,), dtype=torch.float32)


def _bwd_cuda(dz, x, rstd, w, sm_margin, zero_centered_gamma):
    n = w.numel()
    x2 = x.reshape(-1, n)
    dz2 = dz.reshape(-1, n)
    w1 = w.reshape(n)
    dx = torch.empty_like(x2)
    dw = torch.empty_like(w1)
    rows = x2.shape[0]
    wdt = _TORCH_TO_CUTLASS[w.dtype]
    if rows > 0:
        threads, nrows, ctas = config("bwd", n, rows)
        nctas = _grid(rows, x.device, sm_margin, ctas, nrows)
        dwp = torch.empty((nctas, n), dtype=torch.float32, device=x.device)
        compile_bwd(n, wdt, bool(zero_centered_gamma), threads, nrows, ctas)(
            dz2, x2, rstd, w1, dx, dwp, nctas
        )
    else:
        dwp = torch.zeros((1, n), dtype=torch.float32, device=x.device)
    compile_fin(n, wdt)(dwp, dw)
    return dx.view(x.shape), dw.view(w.shape)


def _bwd_meta(dz, x, rstd, w, sm_margin, zero_centered_gamma):
    return torch.empty_like(x), torch.empty_like(w)


_LIB = torch.library.Library("megatron_rmsnorm", "DEF")
_LIB.define(
    "fwd(Tensor x, Tensor w, float eps, int sm_margin, "
    "bool zero_centered_gamma) -> (Tensor, Tensor)"
)
_LIB.define(
    "bwd(Tensor dz, Tensor x, Tensor rstd, Tensor w, int sm_margin, "
    "bool zero_centered_gamma) -> (Tensor, Tensor)"
)
_LIB.impl("fwd", _fwd_cuda, "CUDA")
_LIB.impl("fwd", _fwd_meta, "Meta")
_LIB.impl("bwd", _bwd_cuda, "CUDA")
_LIB.impl("bwd", _bwd_meta, "Meta")

rmsnorm_fwd = torch.ops.megatron_rmsnorm.fwd
"""``(x [..., N] bf16, gamma [N], eps, sm_margin, zero_centered_gamma)``
-> ``(y bf16, rstd [rows] fp32)``."""

rmsnorm_bwd = torch.ops.megatron_rmsnorm.bwd
"""``(dz, x, rstd, gamma, sm_margin, zero_centered_gamma) -> (dx bf16, dgamma weight dtype)``."""
