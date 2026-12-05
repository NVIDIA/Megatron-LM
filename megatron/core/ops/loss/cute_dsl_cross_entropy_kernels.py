# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Single-pass fp32 vocab-parallel cross-entropy forward and backward kernels in CuTe DSL.

They replace the vocab-sized passes of the native fused cross entropy (the row max, the
in-place ``exp(x - max)``, its row sum, the in-place division by that sum and the in-place
scaling by ``grad_output``) with one read of the logits in the forward and one read and
write in the backward.

* Forward: one read of the fp32 logits row. Per row it returns the local row max ``m``,
  ``s = sum(exp(x - m))`` (online, rescaled as the max moves) and the logit at the local
  target column ``x[t]``. The logits are not modified; the caller forms the loss from these
  ``[rows]`` vectors after the tensor-parallel reductions.
* Backward: one read and one write of the row, in place: ``x <- exp(x - lse) * g`` and then
  ``x[t] -= c``, with ``c = g`` for a target this rank owns and 0 otherwise, i.e.
  ``(softmax - onehot) * grad_output``.

Terms and dtypes follow ``VocabParallelCrossEntropy`` (fp32 throughout); only the summation
order and the exp rounding (``ex2.approx`` after a ``log2(e)`` scale) differ, so results are
close to, not bitwise equal with, the native path. Each row is reduced in a fixed order
without atomics, so results are deterministic.

One CTA per row; each thread streams 16-byte vectors at a ``THREADS`` stride with ``U``
loads in flight per iteration. Launch configuration (512 threads, 4 loads in flight) from a
one-GPU sweep on GB300 at ``[8192, 262272]`` (flat within 2% over 256 to 1024 threads and 4
or 8 loads): forward 1.15 ms (a read-only ``amax`` takes 1.34 ms), backward 2.50 ms (a
read+write copy takes 2.52 ms).

Registered as ``torch.ops.megatron_cross_entropy.fwd_stats`` and
``torch.ops.megatron_cross_entropy.bwd_`` (in place on ``x``).
"""

import math
from functools import lru_cache
from typing import Callable, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.experimental import primitives as prims

_VEC = 4  # fp32 elements per 16-byte vector
_WARP = 32
_L2E = math.log2(math.e)
_F32 = cutlass.Float32
_F32_LOWEST = -3.4028234663852886e38

THREADS = 512
"""Threads per CTA (one CTA per row)."""
UNROLL = 4
"""16-byte loads in flight per thread."""


def _merge(m, s, mo, so):
    """Merge two (max, sum of exp relative to that max) pairs."""
    mn = cute.math.max(m, mo)
    l2 = _F32(_L2E)
    s = s * cute.math.exp2((m - mn) * l2, fastmath=True) + so * cute.math.exp2(
        (mo - mn) * l2, fastmath=True
    )
    return mn, s


@cute.kernel
def _fwd_kernel(
    x: cute.Tensor,  # [M, V] fp32
    t: cute.Tensor,  # [M] int32 local target column
    mx: cute.Tensor,  # [M] fp32 row max
    se: cute.Tensor,  # [M] fp32 sum exp(x - max)
    xt: cute.Tensor,  # [M] fp32 x[row, t]
    V: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    U: cutlass.Constexpr,
) -> None:
    NW = THREADS // _WARP
    NVEC = V // _VEC
    CH = THREADS * U
    NFULL = NVEC // CH
    NTAIL = (NVEC - NFULL * CH + THREADS - 1) // THREADS
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    warp = tid // _WARP
    lane = tid % _WARP
    red = cutlass.Array(_F32, 2 * NW, space=cutlass.AddressSpace.smem)
    rp = red.data_ptr()
    xp = x.iterator.raw_ptr() + cutlass.Int64(row) * V
    l2 = _F32(_L2E)

    # The lowest finite value, not -inf: a thread that reads no vector (V < 4 * THREADS)
    # merges (m, 0) pairs, and -inf - -inf would make the merged sum NaN.
    m = _F32(_F32_LOWEST)
    s = _F32(0.0)
    for c in cutlass.range(NFULL, unroll=1):
        vs = []
        for u in cutlass.range_constexpr(U):
            off = (c * CH + u * THREADS + tid) * _VEC
            vs.append((xp + off).load(count=_VEC, alignment=16))
        cm = vs[0].reduce("max")
        for u in cutlass.range_constexpr(1, U):
            cm = cute.math.max(cm, vs[u].reduce("max"))
        mn = cute.math.max(m, cm)
        nml = mn * l2
        acc = s * cute.math.exp2(m * l2 - nml, fastmath=True)
        for u in cutlass.range_constexpr(U):
            acc = acc + cute.math.exp2(vs[u] * l2 - nml, fastmath=True).reduce("add")
        m = mn
        s = acc
    for u in cutlass.range_constexpr(NTAIL):
        i = NFULL * CH + u * THREADS + tid
        if i < NVEC:
            v = (xp + i * _VEC).load(count=_VEC, alignment=16)
            mn = cute.math.max(m, v.reduce("max"))
            nml = mn * l2
            s = s * cute.math.exp2(m * l2 - nml, fastmath=True) + cute.math.exp2(
                v * l2 - nml, fastmath=True
            ).reduce("add")
            m = mn

    for sh in [16, 8, 4, 2, 1]:
        mo = cute.arch.shuffle_sync_bfly(m, sh)
        so = cute.arch.shuffle_sync_bfly(s, sh)
        m, s = _merge(m, s, mo, so)
    if lane == 0:
        (rp + warp).store(m)
        (rp + NW + warp).store(s)
    prims.barrier_cta_sync(0)
    if tid == 0:
        m = (rp + 0).load()
        s = (rp + NW).load()
        for wi in cutlass.range_constexpr(1, NW):
            m, s = _merge(m, s, (rp + wi).load(), (rp + NW + wi).load())
        (mx.iterator.raw_ptr() + row).store(m)
        (se.iterator.raw_ptr() + row).store(s)
        tc = (t.iterator.raw_ptr() + row).load()
        (xt.iterator.raw_ptr() + row).store((xp + tc).load())


@cute.kernel
def _bwd_kernel(
    x: cute.Tensor,  # [M, V] fp32, overwritten with the gradient
    lse: cute.Tensor,  # [M] fp32 log-sum-exp
    g: cute.Tensor,  # [M] fp32 grad_output
    t: cute.Tensor,  # [M] int32 local target column
    cf: cute.Tensor,  # [M] fp32 one-hot coefficient (g, or 0 for a target on another rank)
    V: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    U: cutlass.Constexpr,
) -> None:
    NVEC = V // _VEC
    CH = THREADS * U
    NFULL = NVEC // CH
    NTAIL = (NVEC - NFULL * CH + THREADS - 1) // THREADS
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    xp = x.iterator.raw_ptr() + cutlass.Int64(row) * V
    l2 = _F32(_L2E)
    nl = (lse.iterator.raw_ptr() + row).load() * l2
    gv = (g.iterator.raw_ptr() + row).load()

    for c in cutlass.range(NFULL, unroll=1):
        vs = []
        for u in cutlass.range_constexpr(U):
            off = (c * CH + u * THREADS + tid) * _VEC
            vs.append((xp + off).load(count=_VEC, alignment=16))
        for u in cutlass.range_constexpr(U):
            off = (c * CH + u * THREADS + tid) * _VEC
            p = cute.math.exp2(vs[u] * l2 - nl, fastmath=True) * gv
            (xp + off).store(p, alignment=16)
    for u in cutlass.range_constexpr(NTAIL):
        i = NFULL * CH + u * THREADS + tid
        if i < NVEC:
            v = (xp + i * _VEC).load(count=_VEC, alignment=16)
            (xp + i * _VEC).store(cute.math.exp2(v * l2 - nl, fastmath=True) * gv, alignment=16)
    prims.barrier_cta_sync(0)
    if tid == 0:
        tp = xp + (t.iterator.raw_ptr() + row).load()
        tp.store(tp.load() - (cf.iterator.raw_ptr() + row).load())


@cute.jit
def _fwd_host(
    x: cute.Tensor,
    t: cute.Tensor,
    mx: cute.Tensor,
    se: cute.Tensor,
    xt: cute.Tensor,
    rows: cutlass.Int32,
    stream,
    V: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    U: cutlass.Constexpr,
) -> None:
    _fwd_kernel(x, t, mx, se, xt, V, THREADS, U).launch(
        grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


@cute.jit
def _bwd_host(
    x: cute.Tensor,
    lse: cute.Tensor,
    g: cute.Tensor,
    t: cute.Tensor,
    cf: cute.Tensor,
    rows: cutlass.Int32,
    stream,
    V: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    U: cutlass.Constexpr,
) -> None:
    _bwd_kernel(x, lse, g, t, cf, V, THREADS, U).launch(
        grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


def _rows(dtype, v: int, sym_m):
    return make_fake_compact_tensor(dtype, (sym_m, v), stride_order=(1, 0), assumed_align=16)


def _col(dtype, sym_m):
    return make_fake_compact_tensor(dtype, (sym_m,), assumed_align=4)


@lru_cache(maxsize=None)
def _compile_fwd(v: int) -> Callable:
    m = cute.sym_int64()
    return cute.compile(
        _fwd_host,
        _rows(_F32, v, m),
        _col(cutlass.Int32, m),
        _col(_F32, m),
        _col(_F32, m),
        _col(_F32, m),
        cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        v,
        THREADS,
        UNROLL,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def _compile_bwd(v: int) -> Callable:
    m = cute.sym_int64()
    return cute.compile(
        _bwd_host,
        _rows(_F32, v, m),
        _col(_F32, m),
        _col(_F32, m),
        _col(cutlass.Int32, m),
        _col(_F32, m),
        cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        v,
        THREADS,
        UNROLL,
        options="--enable-tvm-ffi",
    )


def unsupported_reason(x: torch.Tensor) -> str | None:
    """Why the kernels cannot take these logits, or None when they can.

    Args:
        x: The vocab-parallel logits, ``[..., V]``.

    Returns:
        None for fp32 CUDA logits whose rows are 16-byte vectors (``V`` a multiple of 4; a
        contiguous tensor also needs a 16-byte aligned base), else a short reason.
    """
    if not x.is_cuda:
        return "the logits are not on a CUDA device"
    if x.dtype != torch.float32:
        return f"the logits are {x.dtype}, not torch.float32"
    if x.shape[-1] % _VEC or (x.is_contiguous() and x.data_ptr() % 16):
        return "the logits rows are not 16-byte aligned"
    return None


def _fwd_cuda(x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    v = x.shape[-1]
    x2 = x.view(-1, v)
    rows = x2.shape[0]
    out = torch.empty((3, rows), dtype=torch.float32, device=x.device)
    if rows > 0:
        _compile_fwd(v)(x2, t, out[0], out[1], out[2], rows)
    return out[0], out[1], out[2]


def _fwd_meta(x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x.numel() // x.shape[-1]
    return tuple(x.new_empty((rows,)) for _ in range(3))


def _bwd_cuda(
    x: torch.Tensor, lse: torch.Tensor, g: torch.Tensor, t: torch.Tensor, cf: torch.Tensor
) -> None:
    v = x.shape[-1]
    x2 = x.view(-1, v)
    rows = x2.shape[0]
    if rows > 0:
        _compile_bwd(v)(x2, lse, g, t, cf, rows)


def _bwd_meta(
    x: torch.Tensor, lse: torch.Tensor, g: torch.Tensor, t: torch.Tensor, cf: torch.Tensor
) -> None:
    return None


_LIB = torch.library.Library("megatron_cross_entropy", "DEF")
_LIB.define("fwd_stats(Tensor x, Tensor t) -> (Tensor, Tensor, Tensor)")
_LIB.define("bwd_(Tensor(a!) x, Tensor lse, Tensor g, Tensor t, Tensor cf) -> ()")
_LIB.impl("fwd_stats", _fwd_cuda, "CUDA")
_LIB.impl("fwd_stats", _fwd_meta, "Meta")
_LIB.impl("bwd_", _bwd_cuda, "CUDA")
_LIB.impl("bwd_", _bwd_meta, "Meta")

fwd_stats = torch.ops.megatron_cross_entropy.fwd_stats
"""``(x [..., V] fp32, t [rows] int32) -> (row max, sum exp(x - max), x[t])``, each [rows]."""

bwd_ = torch.ops.megatron_cross_entropy.bwd_
"""In place: ``x <- exp(x - lse) * g``, then ``x[t] -= cf``; ``lse``, ``g``, ``cf`` [rows]."""
