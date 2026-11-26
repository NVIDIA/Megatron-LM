# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""GTP reduce-scatter fold kernel, written in CuTe DSL: shard sum, main_grad write and
non-finite flag in one pass.

Replaces, for one GTP reduce-scatter (one weight, or one routed-expert weight list), the chain
that runs after the collective:

* the fp32-accumulating reduce-scatter's local sum ``torch.sum(a2a.view(K, -1), dim=0,
  dtype=float32)`` and its copy into the fp32 reduce-scatter output;
* the fold into ``main_grad``: ``main_grad.copy_(rs_out)`` on the step's first write,
  ``main_grad.add_(rs_out)`` afterwards;
* the per-wgrad non-finite flag record.

with one launch per (call, K, dtypes, mode) that reads the ``K`` received shards once, writes
``main_grad`` once and sets the weight's int32 flag slot when the reduced shard holds a NaN or
an Inf.

Terms and order (bitwise the same as the ATen chain):

* ``K > 1``: ``s = (((0 + x_0) + x_1) + ...) + x_{K-1}`` in fp32, each ``x_k`` widened exactly
  from its storage dtype. That is ATen's ``reduce_kernel`` for a column sum of up to four rows
  (one thread per output, accumulators seeded with 0, combined left to right), including
  ``0 + (-0) = +0``.
* ``K == 1`` (a plain reduce-scatter output): ``s = x_0`` (``copy_`` keeps ``-0``).
* copy mode: ``main_grad = cast(s)``; add mode: ``main_grad = cast(float(main_grad) + s)``
  (ATen ``add_`` opmath with ``alpha = 1``). ``cast`` rounds to nearest even.
* flag: ``flags[slot] = 1`` when any element of ``s`` is NaN or +-Inf (ordered compares against
  +-Inf); a flag is never cleared here. ``slot < 0`` records nothing.

Layout: grid ``(GX, T)``: ``blockIdx.y`` picks the call's entry, ``GX`` CTAs stride over its
8-element vectors (16 B of bf16 per shard row). Up to ``MAXT`` entries reach the kernel as
scalar launch arguments (shard address, row stride, main_grad address, element count, slot):
no pointer table, no host-to-device copy. An entry larger than ``PIECE`` elements is split into
pieces sharing its slot, so 32-bit element indexing never overflows.

Requirements (``supported``; the caller uses ATen otherwise): CUDA bf16 / fp32 shards and
main_grad, contiguous, 16-byte aligned, element count a multiple of 8, shard row size equal to
the main_grad size, at most ``MAX_ROWS`` shards.

Registered as ``torch.ops.megatron_gtp_fold.fold_(Tensor[] shards, Tensor(a!)[] dsts,
int[] rows, int[] slots, bool add, Tensor(b!) flags) -> ()``.
"""

from functools import lru_cache
from typing import Callable

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

MAXT = 8
"""Entries per launch (scalar launch arguments)."""
THREADS = 256
CTAS_PER_SM = 4
VEC = 8
"""Elements per vector access (16 bytes of bf16)."""
MAX_ROWS = 4
"""Most shards summed: up to four, ATen's column sum adds the rows in this order too."""
PIECE = 1 << 30
"""Most elements one launch entry covers (a multiple of ``VEC``)."""

_F32 = cutlass.Float32
_I32 = cutlass.Int32
_INF = float("inf")
_DTYPES = {torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32}


def _unroll(K: int) -> int:
    """Vectors per thread per block step: about 8 shard loads in flight."""
    return 2 if K > 1 else 4


def _nonfinite(v):
    """1 if the fp32 scalar ``v`` is NaN or +-Inf, else 0 (ordered compares)."""
    return _I32(1) - (_I32(v < _F32(_INF)) & _I32(v > _F32(-_INF)))


def _row_ptrs(xp, rs, K: int) -> list:
    """Pointers to the ``K`` shard rows (row stride ``rs`` elements, 64-bit)."""
    return [xp + rs * k for k in range(K)]


def _fold_vec(rows, dp, off, K: int, ADD: bool, DST) -> object:
    """Fold the vector at element offset ``off`` (traced inline); returns its non-finite bit."""
    xs = [(rows[k] + off).load(count=VEC, alignment=16).to(_F32) for k in range(K)]
    if K == 1:
        s = xs[0]
    else:
        s = cutlass.full_like(xs[0], 0.0)
        for k in range(K):
            s = s + xs[k]
    bad = _I32(0)
    for i in range(VEC):
        bad = bad | _nonfinite(s[i])
    o = s
    if ADD:
        o = (dp + off).load(count=VEC, alignment=16).to(_F32) + s
    if DST is _F32:
        (dp + off).store(o, alignment=16)
    else:
        (dp + off).store(o.to(DST), alignment=16)
    return bad


@cute.kernel
def _fold_kernel(
    flags: cute.Tensor,  # int32 [num_slots]
    a0: cutlass.Int64,
    a1: cutlass.Int64,
    a2: cutlass.Int64,
    a3: cutlass.Int64,
    a4: cutlass.Int64,
    a5: cutlass.Int64,
    a6: cutlass.Int64,
    a7: cutlass.Int64,
    d0: cutlass.Int64,
    d1: cutlass.Int64,
    d2: cutlass.Int64,
    d3: cutlass.Int64,
    d4: cutlass.Int64,
    d5: cutlass.Int64,
    d6: cutlass.Int64,
    d7: cutlass.Int64,
    n0: cutlass.Int32,
    n1: cutlass.Int32,
    n2: cutlass.Int32,
    n3: cutlass.Int32,
    n4: cutlass.Int32,
    n5: cutlass.Int32,
    n6: cutlass.Int32,
    n7: cutlass.Int32,
    r0: cutlass.Int64,
    r1: cutlass.Int64,
    r2: cutlass.Int64,
    r3: cutlass.Int64,
    r4: cutlass.Int64,
    r5: cutlass.Int64,
    r6: cutlass.Int64,
    r7: cutlass.Int64,
    s0: cutlass.Int32,
    s1: cutlass.Int32,
    s2: cutlass.Int32,
    s3: cutlass.Int32,
    s4: cutlass.Int32,
    s5: cutlass.Int32,
    s6: cutlass.Int32,
    s7: cutlass.Int32,
    K: cutlass.Constexpr,
    SRC: cutlass.Constexpr,
    DST: cutlass.Constexpr,
    ADD: cutlass.Constexpr,
) -> None:
    UNROLL = _unroll(K)
    BLK = THREADS * UNROLL
    tid, _, _ = cute.arch.thread_idx()
    bx, ty, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()

    # This CTA's entry: shard address, main_grad address, elements, row stride, flag slot.
    addr = a0
    dst = d0
    n = n0
    rs = r0
    slot = s0
    if ty == 1:
        addr = a1
        dst = d1
        n = n1
        rs = r1
        slot = s1
    if ty == 2:
        addr = a2
        dst = d2
        n = n2
        rs = r2
        slot = s2
    if ty == 3:
        addr = a3
        dst = d3
        n = n3
        rs = r3
        slot = s3
    if ty == 4:
        addr = a4
        dst = d4
        n = n4
        rs = r4
        slot = s4
    if ty == 5:
        addr = a5
        dst = d5
        n = n5
        rs = r5
        slot = s5
    if ty == 6:
        addr = a6
        dst = d6
        n = n6
        rs = r6
        slot = s6
    if ty == 7:
        addr = a7
        dst = d7
        n = n7
        rs = r7
        slot = s7

    xp = cute.make_ptr(SRC, addr, cute.AddressSpace.gmem, assumed_align=16).raw_ptr()
    dp = cute.make_ptr(DST, dst, cute.AddressSpace.gmem, assumed_align=16).raw_ptr()
    rows = _row_ptrs(xp, rs, K)
    nv = n // VEC
    nblk = nv // BLK
    bad = _I32(0)
    for b in range(bx, nblk, gx):
        for u in cutlass.range_constexpr(UNROLL):
            off = ((b * UNROLL + u) * THREADS + tid) * VEC
            bad = bad | _fold_vec(rows, dp, off, K, ADD, DST)
    for v in range(nblk * BLK + bx * THREADS + tid, nv, gx * THREADS):
        bad = bad | _fold_vec(rows, dp, v * VEC, K, ADD, DST)
    if bad != 0:
        if slot >= 0:
            (flags.iterator.raw_ptr() + slot).store(_I32(1))


@cute.jit
def _fold_host(
    flags: cute.Tensor,
    a0: cutlass.Int64,
    a1: cutlass.Int64,
    a2: cutlass.Int64,
    a3: cutlass.Int64,
    a4: cutlass.Int64,
    a5: cutlass.Int64,
    a6: cutlass.Int64,
    a7: cutlass.Int64,
    d0: cutlass.Int64,
    d1: cutlass.Int64,
    d2: cutlass.Int64,
    d3: cutlass.Int64,
    d4: cutlass.Int64,
    d5: cutlass.Int64,
    d6: cutlass.Int64,
    d7: cutlass.Int64,
    n0: cutlass.Int32,
    n1: cutlass.Int32,
    n2: cutlass.Int32,
    n3: cutlass.Int32,
    n4: cutlass.Int32,
    n5: cutlass.Int32,
    n6: cutlass.Int32,
    n7: cutlass.Int32,
    r0: cutlass.Int64,
    r1: cutlass.Int64,
    r2: cutlass.Int64,
    r3: cutlass.Int64,
    r4: cutlass.Int64,
    r5: cutlass.Int64,
    r6: cutlass.Int64,
    r7: cutlass.Int64,
    s0: cutlass.Int32,
    s1: cutlass.Int32,
    s2: cutlass.Int32,
    s3: cutlass.Int32,
    s4: cutlass.Int32,
    s5: cutlass.Int32,
    s6: cutlass.Int32,
    s7: cutlass.Int32,
    gx: cutlass.Int32,
    gy: cutlass.Int32,
    stream,
    K: cutlass.Constexpr,
    SRC: cutlass.Constexpr,
    DST: cutlass.Constexpr,
    ADD: cutlass.Constexpr,
) -> None:
    _fold_kernel(
        flags,
        a0,
        a1,
        a2,
        a3,
        a4,
        a5,
        a6,
        a7,
        d0,
        d1,
        d2,
        d3,
        d4,
        d5,
        d6,
        d7,
        n0,
        n1,
        n2,
        n3,
        n4,
        n5,
        n6,
        n7,
        r0,
        r1,
        r2,
        r3,
        r4,
        r5,
        r6,
        r7,
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s6,
        s7,
        K,
        SRC,
        DST,
        ADD,
    ).launch(grid=(gx, gy, 1), block=(THREADS, 1, 1), min_blocks_per_mp=CTAS_PER_SM, stream=stream)


@lru_cache(maxsize=None)
def compile_fold(K: int, src: torch.dtype, dst: torch.dtype, add: bool) -> Callable:
    """Compile the fold for ``K`` shards, shard / main_grad dtypes and copy / add mode."""
    a = cutlass.Int64(0)
    i = cutlass.Int32(0)
    return cute.compile(
        _fold_host,
        make_fake_compact_tensor(cutlass.Int32, (cute.sym_int64(),), assumed_align=4),
        *([a] * MAXT),
        *([a] * MAXT),
        *([i] * MAXT),
        *([a] * MAXT),
        *([i] * MAXT),
        i,
        i,
        make_fake_stream(use_tvm_ffi_env_stream=True),
        K,
        _DTYPES[src],
        _DTYPES[dst],
        add,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _aligned(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype in _DTYPES and t.is_contiguous() and t.data_ptr() % 16 == 0


def supported(shards: torch.Tensor, rows: int, dst: torch.Tensor) -> bool:
    """Whether ``fold_`` covers ``rows`` shards stored row-major in ``shards`` into ``dst``."""
    n = dst.numel()
    return (
        _aligned(shards)
        and _aligned(dst)
        and shards.device == dst.device
        and 1 <= rows <= MAX_ROWS
        and n % VEC == 0
        and shards.numel() == rows * n
    )


# ---------------------------------------------------------------------------
# torch.library registration
# ---------------------------------------------------------------------------


def _launch(flags: torch.Tensor, key: tuple, entries: list) -> None:
    """One launch over ``entries`` = [(shard addr, dst addr, elements, row stride, slot)]."""
    t = len(entries)
    pad = [(0, 0, 0, 0, -1)] * (MAXT - t)
    addrs, dsts, counts, strides, slots = zip(*(entries + pad))
    nvmax = max(counts) // VEC
    target = _num_sms(flags.device.index) * CTAS_PER_SM
    gx = max(1, min(-(-nvmax // (THREADS * _unroll(key[0]))), -(-target // t)))
    compile_fold(*key)(flags, *addrs, *dsts, *counts, *strides, *slots, gx, t)


def _fold_cuda(
    shards: list, dsts: list, rows: list, slots: list, add: bool, flags: torch.Tensor
) -> None:
    assert len(shards) == len(dsts) == len(rows) == len(slots), (len(shards), len(dsts))
    assert flags.dtype is torch.int32 and flags.is_contiguous(), flags
    groups: dict[tuple, list] = {}
    for x, d, k, s in zip(shards, dsts, rows, slots):
        assert supported(x, k, d) and d.device == flags.device, (x.shape, d.shape, k)
        assert s < flags.numel(), (s, flags.numel())
        n = d.numel()
        key = (k, x.dtype, d.dtype, bool(add))
        for off in range(0, n, PIECE):
            groups.setdefault(key, []).append(
                (
                    x.data_ptr() + off * x.element_size(),
                    d.data_ptr() + off * d.element_size(),
                    min(PIECE, n - off),
                    n,
                    s,
                )
            )
    for key, entries in groups.items():
        for i in range(0, len(entries), MAXT):
            _launch(flags, key, entries[i : i + MAXT])


_LIB = torch.library.Library("megatron_gtp_fold", "DEF")
_LIB.define(
    "fold_(Tensor[] shards, Tensor(a!)[] dsts, int[] rows, int[] slots, bool add, "
    "Tensor(b!) flags) -> ()"
)
_LIB.impl("fold_", _fold_cuda, "CUDA")


def fold_(shards: list, dsts: list, rows: list, slots: list, add: bool, flags) -> None:
    """``dsts[i] (+)= sum_k shards[i].view(rows[i], -1)[k]``; flag ``slots[i]`` if non-finite."""
    torch.ops.megatron_gtp_fold.fold_(
        list(shards), list(dsts), list(rows), list(slots), bool(add), flags
    )
