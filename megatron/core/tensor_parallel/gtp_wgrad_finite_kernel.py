# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Multi-tensor non-finite flag kernel, written in CuTe DSL, for GTP's wgrad NaN/Inf check.

Replaces the ATen chain of ``GTPNonFiniteWgradTracker.record`` (``_foreach_norm``, ``stack``,
``isfinite``, an int32 cast and ``index_add_``: several launches per reduce-scatter) with one
launch per call that reads every wgrad of the call once and writes the call's int32 flag slots.

Semantics: for each wgrad ``w_i`` and its slot ``s_i``, ``flags[s_i] = 1`` when ``w_i`` holds a
NaN or an Inf; a flag is never cleared here (the check clears it after naming the weight), so a
weight recorded twice in a step keeps a flag set by its first record. The test reads the IEEE
exponent field, which is all ones exactly for +-Inf and NaN:

* fp32 word ``w``: non-finite iff ``w & 0x7F800000 == 0x7F800000``;
* bf16 pair packed in a 32-bit word: the high element as fp32 above, the low element iff
  ``w & 0x7F80 == 0x7F80``.

Unlike the L2 norm it replaces, a finite wgrad whose squares overflow fp32 is not flagged.

Layout: every wgrad is read as 32-bit words with 16-byte vector loads (``VEC`` = 4 words);
grid ``(GX, T)``: ``blockIdx.y`` picks the call's tensor, ``GX`` CTAs stride over its 16-byte
vectors, and a scalar tail covers the last ``< VEC`` words. A thread that saw a non-finite
element stores 1 into the tensor's slot; there is no reduction and no store on the finite path.
Up to ``MAXT`` tensors per launch reach the kernel as scalar launch arguments (address, word
count, slot), so a call needs no device-side pointer table and no host-to-device copy. Calls
with more tensors issue ``ceil(T / MAXT)`` launches.

Requirements (``supported``; the caller uses ATen otherwise): contiguous CUDA bf16 / fp32,
16-byte aligned address, an even element count for bf16. A wgrad of more than ``PIECE`` words
is passed as several ``PIECE``-word entries with the same slot, so the kernel's 32-bit indexing
never overflows.

Registered as ``torch.ops.megatron_gtp.finite_flags(Tensor[] wgrads, int[] slots,
Tensor(a!) flags) -> ()``.
"""

from functools import lru_cache
from typing import Callable

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

MAXT = 8
"""Tensors per launch (scalar launch arguments)."""
THREADS = 512
CTAS_PER_SM = 2
VEC = 4
"""32-bit words per vector access (16 bytes)."""
UNROLL = 8
"""Vector loads in flight per thread per block step."""
BLK = THREADS * UNROLL
"""Vectors per CTA block step."""
PIECE = 1 << 30
"""Most 32-bit words one launch entry covers (a multiple of ``VEC``)."""

_HI = 0x7F800000
_LO = 0x7F80
_KINDS = {torch.float32: 0, torch.bfloat16: 1}


@cute.jit
def _bad(w, KIND: cutlass.Constexpr):
    """1 if the 32-bit word ``w`` holds a non-finite element of ``KIND``, else 0."""
    b = cutlass.Int32((w & _HI) == _HI)
    if cutlass.const_expr(KIND == 1):
        b = b | cutlass.Int32((w & _LO) == _LO)
    return b


@cute.kernel
def _finite_kernel(
    flags: cute.Tensor,  # int32 [num_slots]
    a0: cutlass.Int64,
    a1: cutlass.Int64,
    a2: cutlass.Int64,
    a3: cutlass.Int64,
    a4: cutlass.Int64,
    a5: cutlass.Int64,
    a6: cutlass.Int64,
    a7: cutlass.Int64,
    n0: cutlass.Int32,
    n1: cutlass.Int32,
    n2: cutlass.Int32,
    n3: cutlass.Int32,
    n4: cutlass.Int32,
    n5: cutlass.Int32,
    n6: cutlass.Int32,
    n7: cutlass.Int32,
    s0: cutlass.Int32,
    s1: cutlass.Int32,
    s2: cutlass.Int32,
    s3: cutlass.Int32,
    s4: cutlass.Int32,
    s5: cutlass.Int32,
    s6: cutlass.Int32,
    s7: cutlass.Int32,
    KIND: cutlass.Constexpr,
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    bx, ty, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()

    # This CTA's tensor: its address, 32-bit word count and flag slot.
    addr = a0
    n = n0
    slot = s0
    if ty == 1:
        addr = a1
        n = n1
        slot = s1
    if ty == 2:
        addr = a2
        n = n2
        slot = s2
    if ty == 3:
        addr = a3
        n = n3
        slot = s3
    if ty == 4:
        addr = a4
        n = n4
        slot = s4
    if ty == 5:
        addr = a5
        n = n5
        slot = s5
    if ty == 6:
        addr = a6
        n = n6
        slot = s6
    if ty == 7:
        addr = a7
        n = n7
        slot = s7

    xp = cute.make_ptr(cutlass.Int32, addr, cute.AddressSpace.gmem, assumed_align=4 * VEC).raw_ptr()
    nv = n // VEC
    nblk = nv // BLK
    bad = cutlass.Int32(0)
    for b in range(bx, nblk, gx):
        ws = []
        for u in cutlass.range_constexpr(UNROLL):
            idx = ((b * UNROLL + u) * THREADS + tid) * VEC
            ws.append((xp + idx).load(count=VEC, alignment=4 * VEC))
        for u in cutlass.range_constexpr(UNROLL):
            for i in cutlass.range_constexpr(VEC):
                bad = bad | _bad(ws[u][i], KIND)
    for v in range(nblk * BLK + bx * THREADS + tid, nv, gx * THREADS):
        w = (xp + v * VEC).load(count=VEC, alignment=4 * VEC)
        for i in cutlass.range_constexpr(VEC):
            bad = bad | _bad(w[i], KIND)
    if bx == 0:
        if tid < n - nv * VEC:
            w1 = (xp + nv * VEC + tid).load(count=1, alignment=4)
            bad = bad | _bad(w1[0], KIND)
    if bad != 0:
        (flags.iterator.raw_ptr() + slot).store(cutlass.Int32(1))


@cute.jit
def _finite_host(
    flags: cute.Tensor,
    a0: cutlass.Int64,
    a1: cutlass.Int64,
    a2: cutlass.Int64,
    a3: cutlass.Int64,
    a4: cutlass.Int64,
    a5: cutlass.Int64,
    a6: cutlass.Int64,
    a7: cutlass.Int64,
    n0: cutlass.Int32,
    n1: cutlass.Int32,
    n2: cutlass.Int32,
    n3: cutlass.Int32,
    n4: cutlass.Int32,
    n5: cutlass.Int32,
    n6: cutlass.Int32,
    n7: cutlass.Int32,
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
    KIND: cutlass.Constexpr,
) -> None:
    _finite_kernel(
        flags,
        a0,
        a1,
        a2,
        a3,
        a4,
        a5,
        a6,
        a7,
        n0,
        n1,
        n2,
        n3,
        n4,
        n5,
        n6,
        n7,
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s6,
        s7,
        KIND,
    ).launch(grid=(gx, gy, 1), block=(THREADS, 1, 1), min_blocks_per_mp=CTAS_PER_SM, stream=stream)


@lru_cache(maxsize=None)
def compile_finite(KIND: int) -> Callable:
    """Compile the flag kernel for ``KIND`` (0 fp32, 1 bf16)."""
    a = cutlass.Int64(0)
    i = cutlass.Int32(0)
    return cute.compile(
        _finite_host,
        make_fake_compact_tensor(cutlass.Int32, (cute.sym_int64(),), assumed_align=4),
        *([a] * MAXT),
        *([i] * MAXT),
        *([i] * MAXT),
        i,
        i,
        make_fake_stream(use_tvm_ffi_env_stream=True),
        KIND,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def supported(t: torch.Tensor) -> bool:
    """Whether ``finite_flags`` covers ``t`` (the caller checks the rest with ATen)."""
    return (
        t.is_cuda
        and t.dtype in _KINDS
        and t.is_contiguous()
        and t.data_ptr() % (4 * VEC) == 0
        and (t.dtype is not torch.bfloat16 or t.numel() % 2 == 0)
    )


# ---------------------------------------------------------------------------
# torch.library registration
# ---------------------------------------------------------------------------


def _launch(flags: torch.Tensor, kind: int, entries: list) -> None:
    """One launch over ``entries`` = [(address, words, slot)] (at most ``MAXT``)."""
    t = len(entries)
    pad = [(0, 0, 0)] * (MAXT - t)
    addrs, words, slots = zip(*(entries + pad))
    nvmax = max(words) // VEC
    target = _num_sms(flags.device.index) * CTAS_PER_SM
    gx = max(1, min(-(-nvmax // BLK), -(-target // t)))
    compile_finite(kind)(flags, *addrs, *words, *slots, gx, t)


def _finite_flags_cuda(wgrads: list, slots: list, flags: torch.Tensor) -> None:
    assert len(wgrads) == len(slots), (len(wgrads), len(slots))
    assert flags.dtype is torch.int32 and flags.is_contiguous(), flags
    groups: dict[int, list] = {}
    for w, s in zip(wgrads, slots):
        assert supported(w) and w.device == flags.device, (w.dtype, w.shape, w.device)
        assert 0 <= s < flags.numel(), (s, flags.numel())
        words = w.numel() * w.element_size() // 4
        for off in range(0, words, PIECE):
            groups.setdefault(_KINDS[w.dtype], []).append(
                (w.data_ptr() + 4 * off, min(PIECE, words - off), s)
            )
    for kind, entries in groups.items():
        for i in range(0, len(entries), MAXT):
            _launch(flags, kind, entries[i : i + MAXT])


_LIB = torch.library.Library("megatron_gtp", "DEF")
_LIB.define("finite_flags(Tensor[] wgrads, int[] slots, Tensor(a!) flags) -> ()")
_LIB.impl("finite_flags", _finite_flags_cuda, "CUDA")


def finite_flags(wgrads: list, slots, flags: torch.Tensor) -> None:
    """Set ``flags[slots[i]] = 1`` for every ``wgrads[i]`` holding a NaN or Inf."""
    torch.ops.megatron_gtp.finite_flags(list(wgrads), list(slots), flags)
