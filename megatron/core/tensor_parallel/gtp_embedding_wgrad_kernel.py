# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""GTP embedding weight-gradient kernel, written in CuTe DSL: the gathered table's gradient
written straight into its reduce-scatter send buffer in one pass.

With GTP_remat the embedding forward looks token ids up in the all-gathered table
``[V, H]``. Its backward used to build the dense table gradient with ATen's
``embedding_dense_backward`` (a zero fill, a sort, a segmented sum and a scatter) and then copy
it into the weight's reduce-scatter send buffer. ``write_rows_(src, perm, offs, dst)`` writes
every row ``r`` of ``dst [V, H]`` (the send buffer, which holds stale rows) once:

* ``dst[r] = cast(s)`` where ``s`` sums the token row gradients ``src [n, H]`` of the tokens
  with id ``r``, in token order: ``s = ((0 + p_0) + p_1) + ...`` over partial sums
  ``p_k = ((0 + x_{10k}) + x_{10k+1}) + ... + x_{10k+9}``, all in fp32, each ``x`` widened
  exactly from its storage dtype. These are the terms and the order of ATen's sorting
  ``embedding_dense_backward`` (``NROWS_PER_THREAD`` = 10 rows per partial sum, partials added in
  order), so the result is bitwise the same as that grad. ``cast`` rounds to nearest even.
* ``dst[r] = 0`` where no token has id ``r``, written with streaming stores.

``perm`` (the stable sort of the ids) and ``offs`` (the exclusive cumsum of the per-id counts,
``[V + 1]``) come from ``segments``.

Layout: a persistent grid of CTAs strides over the table rows, ``ROWS_PER_ITER`` consecutive
rows per iteration (their bounds load together); each row is one CTA-wide pass of
``THREADS x VPT`` 16-byte vectors.

Requirements (``supported``; the caller uses ATen otherwise): CUDA bf16 / fp32 rows,
contiguous, 16-byte aligned, ``H`` a multiple of 8 that ``_cover`` can split.

Registered as ``torch.ops.megatron_gtp_embedding.write_rows_(Tensor src, Tensor perm,
Tensor offs, Tensor(a!) dst) -> ()``.
"""

from functools import lru_cache
from typing import Callable, Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

VEC = 8
"""Elements per 16-byte vector access of bf16 (fp32 rows use two per 8 columns)."""
MAX_THREADS = 1024
ROWS_PER_PARTIAL = 10
"""Rows per fp32 partial sum: ATen's ``NROWS_PER_THREAD`` in ``embedding_dense_backward``."""
CONFIG = {10240: (320, 4)}
"""Row width -> (THREADS, VPT); other widths take ``_cover``."""
CTAS_PER_SM = 2
ROWS_PER_ITER = 2
"""Table rows one CTA handles per iteration (when it divides the row count, else 1). Swept on
GB300 at [262272, 10240] bf16 over CTAs/SM {1,2,3,4,6,8} x rows {1,2,3,4,8}: 2 x 2 writes
7.2 TB/s (93% of DRAM peak by ncu), the driver memset of the same bytes 7.6 TB/s."""

_F32 = cutlass.Float32
_I64 = cutlass.Int64
_DTYPES = {torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32}


def _cover(cols: int, vpt_pref=(4, 2, 5, 1, 8, 10, 16)) -> Optional[tuple]:
    """``(THREADS, VPT)`` with ``THREADS * VPT * VEC == cols``; None if none."""
    if cols % VEC:
        return None
    nv = cols // VEC
    for vpt in vpt_pref:
        if nv % vpt == 0 and 32 <= nv // vpt <= MAX_THREADS:
            return nv // vpt, vpt
    for vpt in range(1, 17):
        if nv % vpt == 0 and nv // vpt <= MAX_THREADS:
            return nv // vpt, vpt
    return None


def config(h: int) -> Optional[tuple]:
    """``(THREADS, VPT)`` for row width ``h``, or None when the kernel does not cover it."""
    return CONFIG.get(h) or _cover(h)


def _cast_store(dptr, s, DST) -> None:
    """``*dptr = cast(s)`` for one vector (a plain helper, so the dtype test stays a
    trace-time branch)."""
    if DST is _F32:
        dptr.store(s, alignment=16)
    else:
        dptr.store(s.to(DST), alignment=16)


@cute.kernel
def _write_rows_kernel(
    src: cutlass.Int64,  # token row grads [n, H]
    perm: cutlass.Int64,  # int64 [n]: segment position -> token row
    offs: cute.Tensor,  # int32 [V + 1]: segment bounds per table row
    dst: cutlass.Int64,  # table grad [V, H]
    H: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    VPT: cutlass.Constexpr,
    ROWS: cutlass.Constexpr,
    SRC: cutlass.Constexpr,
    DST: cutlass.Constexpr,
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    nctas, _, _ = cute.arch.grid_dim()
    sp = cute.make_ptr(SRC, src, cute.AddressSpace.gmem, assumed_align=16).raw_ptr()
    pp = cute.make_ptr(cutlass.Int64, perm, cute.AddressSpace.gmem, assumed_align=8).raw_ptr()
    op = offs.iterator.raw_ptr()
    dp = cute.make_ptr(DST, dst, cute.AddressSpace.gmem, assumed_align=16).raw_ptr()
    rows = offs.shape[0] - 1
    zero = cutlass.Array(DST, VEC, space=cutlass.AddressSpace.rmem)
    for k in cutlass.range_constexpr(VEC):
        zero[k] = DST(0.0)
    for r0 in range(bid * ROWS, rows, nctas * ROWS):
        bounds = [(op + (r0 + i)).load() for i in range(ROWS + 1)]
        for i in cutlass.range_constexpr(ROWS):
            lo = bounds[i]
            hi = bounds[i + 1]
            dr = dp + _I64(r0 + i) * H
            if lo < hi:
                total = cutlass.Array(_F32, VPT * VEC, space=cutlass.AddressSpace.rmem)
                part = cutlass.Array(_F32, VPT * VEC, space=cutlass.AddressSpace.rmem)
                for k in cutlass.range_constexpr(VPT * VEC):
                    total[k] = _F32(0.0)
                for c0 in range(lo, hi, ROWS_PER_PARTIAL):
                    for k in cutlass.range_constexpr(VPT * VEC):
                        part[k] = _F32(0.0)
                    for j in range(c0, c0 + ROWS_PER_PARTIAL):
                        if j < hi:
                            xr = sp + (pp + j).load() * H
                            for u in cutlass.range_constexpr(VPT):
                                x = (xr + (u * THREADS + tid) * VEC).load(count=VEC, alignment=16)
                                x = x.to(_F32)
                                for k in cutlass.range_constexpr(VEC):
                                    part[u * VEC + k] = part[u * VEC + k] + x[k]
                    for k in cutlass.range_constexpr(VPT * VEC):
                        total[k] = total[k] + part[k]
                for u in cutlass.range_constexpr(VPT):
                    s = (total.data_ptr() + u * VEC).load(count=VEC)
                    _cast_store(dr + (u * THREADS + tid) * VEC, s, DST)
            else:
                z = zero.data_ptr().load(count=VEC)
                for u in cutlass.range_constexpr(VPT):
                    # Streaming stores: the zero rows are not read back by this kernel.
                    (dr + (u * THREADS + tid) * VEC).nvvm_store_ext(z, cache_modifier="cs")


@cute.jit
def _write_rows_host(
    src: cutlass.Int64,
    perm: cutlass.Int64,
    offs: cute.Tensor,
    dst: cutlass.Int64,
    nctas: cutlass.Int32,
    stream,
    H: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    VPT: cutlass.Constexpr,
    ROWS: cutlass.Constexpr,
    SRC: cutlass.Constexpr,
    DST: cutlass.Constexpr,
) -> None:
    _write_rows_kernel(src, perm, offs, dst, H, THREADS, VPT, ROWS, SRC, DST).launch(
        grid=(nctas, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


@lru_cache(maxsize=None)
def compile_write_rows(
    h: int, src: torch.dtype, dst: torch.dtype, threads: int, vpt: int, rows: int
) -> Callable:
    """Compile ``write_rows_`` for row width ``h``, dtypes, ``(threads, vpt)`` and ``rows``
    table rows per iteration."""
    a = cutlass.Int64(0)
    return cute.compile(
        _write_rows_host,
        a,
        a,
        make_fake_compact_tensor(cutlass.Int32, (cute.sym_int64(),), assumed_align=4),
        a,
        cutlass.Int32(0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        h,
        threads,
        vpt,
        rows,
        _DTYPES[src],
        _DTYPES[dst],
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _aligned(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype in _DTYPES and t.is_contiguous() and t.data_ptr() % 16 == 0


def supported(src: torch.Tensor, dst: torch.Tensor) -> bool:
    """Whether ``write_rows_`` covers token row grads ``src [n, H]`` into ``dst [V, H]``."""
    return (
        _aligned(src)
        and _aligned(dst)
        and src.device == dst.device
        and src.dim() == 2
        and dst.dim() == 2
        and src.shape[1] == dst.shape[1]
        and config(dst.shape[1]) is not None
        and src.shape[0] < 2**31 - 1
        and dst.shape[0] < 2**31 - 1
    )


def _write_rows_cuda(
    src: torch.Tensor, perm: torch.Tensor, offs: torch.Tensor, dst: torch.Tensor
) -> None:
    assert supported(src, dst), (src.shape, src.dtype, dst.shape, dst.dtype)
    assert perm.dtype is torch.int64 and perm.is_contiguous(), perm.dtype
    assert offs.dtype is torch.int32 and offs.is_contiguous(), offs.dtype
    assert perm.numel() == src.shape[0], (perm.shape, src.shape)
    assert offs.numel() == dst.shape[0] + 1, (offs.shape, dst.shape)
    rows = dst.shape[0]
    if rows == 0:
        return
    threads, vpt = config(dst.shape[1])
    per_iter = ROWS_PER_ITER if rows % ROWS_PER_ITER == 0 else 1
    compile_write_rows(dst.shape[1], src.dtype, dst.dtype, threads, vpt, per_iter)(
        src.data_ptr(),
        perm.data_ptr(),
        offs,
        dst.data_ptr(),
        min(rows // per_iter, _num_sms(dst.device.index) * CTAS_PER_SM),
    )


_LIB = torch.library.Library("megatron_gtp_embedding", "DEF")
_LIB.define("write_rows_(Tensor src, Tensor perm, Tensor offs, Tensor(a!) dst) -> ()")
_LIB.impl("write_rows_", _write_rows_cuda, "CUDA")


def write_rows_(src: torch.Tensor, perm: torch.Tensor, offs: torch.Tensor, dst: torch.Tensor):
    """Write every row of ``dst`` (see the module docstring): the in-order fp32 sum of the
    rows of ``src`` in its segment, zeros where the segment is empty.

    Args:
        src: Token row gradients ``[n, H]``.
        perm: ``[n]`` int64, the stable sort of the token ids (``segments``).
        offs: ``[V + 1]`` int32, the segment bounds per table row (``segments``).
        dst: The table gradient ``[V, H]``, written in place.
    """
    torch.ops.megatron_gtp_embedding.write_rows_(src, perm, offs, dst)


def segments(ids: torch.Tensor, num_rows: int) -> tuple:
    """Return ``(perm, offs)`` for token ids ``ids [n]`` over a table of ``num_rows`` rows.

    Args:
        ids: The token ids, int64.
        num_rows: The table's row count ``V``.

    Returns:
        ``perm`` (``[n]`` int64), the stable order of ``ids``, and ``offs`` (``[V + 1]``
        int32), the exclusive cumsum of the per-id counts.
    """
    perm = torch.sort(ids, stable=True).indices
    counts = torch.zeros(num_rows, dtype=torch.int32, device=ids.device)
    counts.index_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
    offs = torch.zeros(num_rows + 1, dtype=torch.int32, device=ids.device)
    torch.cumsum(counts, 0, out=offs[1:])
    return perm, offs


__all__ = ["config", "segments", "supported", "write_rows_"]
