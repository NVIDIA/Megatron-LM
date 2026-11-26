# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Persistent-grid multi-tensor Adam, L2-norm and zero-count kernels written in CuTe DSL.

They replace Transformer Engine's ``multi_tensor_adam`` (``AdamFunctor<float, float,
float, float>``) and ``multi_tensor_l2norm`` (``L2NormFunctor<float>`` + ``cleanup``) for
fp32 main params, grads and Adam moments. TE's ``multi_tensor_apply`` caps a launch at 320
blocks of one 65,536-element chunk each, so one optimizer call over a few billion elements
issues hundreds of launches. Here one launch covers a whole tensor list: a persistent grid
of ``CTAS_PER_SM x SMs`` CTAs pulls chunks from a global atomic counter until the list is
exhausted.

Terms and dtypes follow TE (``adam.cu``, ``l2norm.cu``):

* Adam (``ADAM_MODE_1``, decoupled weight decay), fp32 g / p / m / v::

      m = beta1 * m + (1 - beta1) * g
      v = beta2 * v + (1 - beta2) * g * g
      p = p - lr * ((m / bc1) / (sqrt(v / bc2) + eps) + wd * p)

  with ``bc1 = 1 - beta1**step``, ``bc2 = 1 - beta2**step`` computed on the host in double
  from the fp32 betas and rounded to fp32, as TE's launcher does. ``g`` is first multiplied
  by ``gscale``, an fp32 device scalar (1 when the caller passes none), in fp32 registers:
  the product a separate ``multi_tensor_scale`` pass over the grads would have stored, so a
  caller can hand Adam its grad clip coefficient instead of running that pass. The grads in
  memory are left unscaled.
* L2 norm of fp32 tensors: fp32 per-chunk partial sums of squares, then one reduction of
  the partials and ``sqrt``; the no-op flag is set when the norm is not finite. The
  partials are reduced in chunk order by the last CTA to finish, so the result is
  deterministic. Only the fp32 summation order differs from TE.

  A list holding bf16 tensors (the distributed optimizer's clip norm read straight from
  its bf16 grad buffers) runs a second kernel that reads each bf16 element once,
  upconverts it exactly in registers and accumulates the same fp32 terms in the fp32
  kernel's per-thread element order, so on equally aligned lists it returns the norm of
  the fp32 copies bit for bit.

Fused Adam (the distributed optimizer's per-bucket-group shares): the same Adam terms over
a table whose grads are fp32 or bf16 (a bf16 grad-buffer view read in place and upconverted
exactly in registers, the value its fp32 cast held; on such grads the compiler contracts the
fp32 terms into FMAs differently from the fp32-grad code, so the moments and params can differ
from the cast-then-Adam path in the last bit), whose updated params are optionally
stored as bf16 to a staging address (the param-buffer shard, ``Tensor.copy_``'s rounding),
and which writes per chunk the fp32 sum of squares of the updated params below each tensor's
norm limit, in ``_l2norm_kernel``'s per-thread element order and block reduction. A gathered
list of those partials reduced by ``gather_norms`` (``_l2norm_kernel``'s final reduction) is
the L2 norm of the updated params of that list's tensors, the ``--log-params-norm`` pass this
replaces. The mixed L2 norm optionally counts the nonzero elements it reads
(``multi_tensor_l2norm_nonzeros``), the ``--log-num-zeros-in-grad`` count of the same grads.

The tensor list reaches the kernel as an int64 table: per tensor the addresses of its
``D`` lists and its numel, then per chunk ``(tensor << 32) | chunk``. The table stays on
the device between calls: Adam's is keyed by the identity of its moment tensors (whose
addresses it keeps), the L2 norm's by the numels, and each call re-reads and uploads only
the other lists' addresses.

Registered as ``torch.ops.megatron_multi_tensor.adam_table``,
``torch.ops.megatron_multi_tensor.fused_adam_table``,
``torch.ops.megatron_multi_tensor.l2norm_table``,
``torch.ops.megatron_multi_tensor.l2norm_mixed_table``,
``torch.ops.megatron_multi_tensor.l2norm_nonzeros_table`` and
``torch.ops.megatron_multi_tensor.gather_norm_table``; ``multi_tensor_adam`` and
``multi_tensor_l2norm`` build the table from tensor lists and call them. The mixed table has
one more row, the dtype kind of every tensor (0 fp32, 1 bf16).

Launch configuration (512 threads, 2 CTAs/SM, 2 vectors in flight per thread) from a
one-GPU sweep on GB300 over 20k chunks / 1.29 G fp32 elements: Adam 5.30 ms (6.8 TB/s)
vs TE 6.52 ms; L2 norm 0.735 ms (7.0 TB/s) vs TE 1.60 ms.

Zero count: ``base`` minus the nonzero elements of a list of contiguous bf16 / fp16 / fp32
tensors (the grad-buffer regions and separate fp32 main grads the distributed optimizer's
``--log-num-zeros-in-grad`` count covers), as an int64 tensor. One launch per dtype present;
each element is read once (2 B for bf16) and tested ``!= 0`` after an exact cast to fp32, so
NaN counts as nonzero and -0 as zero, as ``torch.count_nonzero``. Chunks of ``COUNT_CHUNK``
elements give int32 per-chunk counts; the last CTA sums them in int64 (exact,
deterministic). The table layout is the L2 norm's with ``COUNT_CHUNK``. Registered as
``torch.ops.megatron_multi_tensor.count_zeros_table``; ``multi_tensor_count_zeros`` builds
the tables and calls it.
"""

import itertools
import weakref
from functools import lru_cache
from typing import Callable

import cutlass
import cutlass.cute as cute
import numpy as np
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.experimental import primitives as prims

CHUNK = 65536
"""Elements per chunk (TE's ``multi_tensor_applier`` chunk size)."""
THREADS = 512
CTAS_PER_SM = 2
UNROLL = 2
_WARP = 32
_NW = THREADS // _WARP


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------


@cute.jit
def _chunk_base(
    mp, num_tensors, c, D: cutlass.Constexpr, d: cutlass.Constexpr, VEC: cutlass.Constexpr
):
    """Return (pointer to chunk ``c`` of list ``d``, elements in the chunk)."""
    packed = (mp + (D + 1) * num_tensors + c).load()
    t = cutlass.Int32(packed >> 32)
    lc = packed & cutlass.Int64(0xFFFFFFFF)
    off = lc * CHUNK
    n = (mp + D * num_tensors + t).load() - off
    if n > CHUNK:
        n = cutlass.Int64(CHUNK)
    addr = (mp + d * num_tensors + t).load() + off * 4
    ptr = cute.make_ptr(cutlass.Float32, addr, cute.AddressSpace.gmem, assumed_align=4 * VEC)
    return ptr.raw_ptr(), cutlass.Int32(n)


# ---------------------------------------------------------------------------
# Adam
# ---------------------------------------------------------------------------


@cute.jit
def _adam_vec(
    gp, pp, mp_, vp, idx, gs, lr, b1, b2, omb1, omb2, bc1, bc2, eps, wd, VEC: cutlass.Constexpr
):
    g = (gp + idx).load(count=VEC, alignment=4 * VEC) * gs
    p = (pp + idx).load(count=VEC, alignment=4 * VEC)
    m = (mp_ + idx).load(count=VEC, alignment=4 * VEC)
    v = (vp + idx).load(count=VEC, alignment=4 * VEC)
    m = m * b1 + g * omb1
    v = v * b2 + g * omb2 * g
    denom = cute.math.sqrt(v / bc2) + eps
    upd = (m / bc1) / denom + p * wd
    p = p - upd * lr
    (pp + idx).store(p, alignment=4 * VEC)
    (mp_ + idx).store(m, alignment=4 * VEC)
    (vp + idx).store(v, alignment=4 * VEC)


@cute.kernel
def _adam_kernel(
    meta: cute.Tensor,  # int64 table
    ws: cute.Tensor,  # int32 [2]: chunk counter, done counter (zero between launches)
    gscale: cute.Tensor,  # fp32 [1]: grad scale
    num_tensors: cutlass.Int32,
    num_chunks: cutlass.Int32,
    lr: cutlass.Float32,
    b1: cutlass.Float32,
    b2: cutlass.Float32,
    bc1: cutlass.Float32,
    bc2: cutlass.Float32,
    eps: cutlass.Float32,
    wd: cutlass.Float32,
    VEC: cutlass.Constexpr,
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    nctas, _, _ = cute.arch.grid_dim()
    slot = cutlass.Array(cutlass.Int32, 2, space=cutlass.AddressSpace.smem)
    sp = slot.data_ptr()
    mp = meta.iterator.raw_ptr()
    wsp = ws.iterator.raw_ptr()
    omb1 = cutlass.Float32(1.0) - b1
    omb2 = cutlass.Float32(1.0) - b2
    gs = gscale.iterator.raw_ptr().load()

    if tid == 0:
        sp.store(cute.arch.atomic_add(wsp, cutlass.Int32(1), scope="gpu"))
    prims.barrier_cta_sync(0)
    parity = cutlass.Int32(0)
    c = sp.load()
    while c < num_chunks:
        if tid == 0:
            (sp + 1 - parity).store(cute.arch.atomic_add(wsp, cutlass.Int32(1), scope="gpu"))
        gp, n = _chunk_base(mp, num_tensors, c, 4, 0, VEC)
        pp, _ = _chunk_base(mp, num_tensors, c, 4, 1, VEC)
        mmp, _ = _chunk_base(mp, num_tensors, c, 4, 2, VEC)
        vp, _ = _chunk_base(mp, num_tensors, c, 4, 3, VEC)
        nv = n // VEC
        groups = nv // (UNROLL * THREADS)
        for gi in range(groups):
            for u in cutlass.range_constexpr(UNROLL):
                idx = ((gi * UNROLL + u) * THREADS + tid) * VEC
                _adam_vec(gp, pp, mmp, vp, idx, gs, lr, b1, b2, omb1, omb2, bc1, bc2, eps, wd, VEC)
        for i in range(groups * UNROLL * THREADS + tid, nv, THREADS):
            _adam_vec(gp, pp, mmp, vp, i * VEC, gs, lr, b1, b2, omb1, omb2, bc1, bc2, eps, wd, VEC)
        if cutlass.const_expr(VEC > 1):
            if tid < n - nv * VEC:
                _adam_vec(
                    gp,
                    pp,
                    mmp,
                    vp,
                    nv * VEC + tid,
                    gs,
                    lr,
                    b1,
                    b2,
                    omb1,
                    omb2,
                    bc1,
                    bc2,
                    eps,
                    wd,
                    1,
                )
        prims.barrier_cta_sync(0)
        parity = 1 - parity
        c = (sp + parity).load()

    if tid == 0:
        done = cute.arch.atomic_add(wsp + 1, cutlass.Int32(1), sem="acq_rel", scope="gpu")
        if done == nctas - 1:
            wsp.store(cutlass.Int32(0))
            (wsp + 1).store(cutlass.Int32(0))


@cute.jit
def _adam_host(
    meta: cute.Tensor,
    ws: cute.Tensor,
    gscale: cute.Tensor,
    num_tensors: cutlass.Int32,
    num_chunks: cutlass.Int32,
    lr: cutlass.Float32,
    b1: cutlass.Float32,
    b2: cutlass.Float32,
    bc1: cutlass.Float32,
    bc2: cutlass.Float32,
    eps: cutlass.Float32,
    wd: cutlass.Float32,
    nctas: cutlass.Int32,
    stream,
    VEC: cutlass.Constexpr,
) -> None:
    _adam_kernel(
        meta, ws, gscale, num_tensors, num_chunks, lr, b1, b2, bc1, bc2, eps, wd, VEC
    ).launch(
        grid=(nctas, 1, 1), block=(THREADS, 1, 1), min_blocks_per_mp=CTAS_PER_SM, stream=stream
    )


# ---------------------------------------------------------------------------
# Fused Adam: bf16 grads read in place, bf16 param staging, params-norm partials
# ---------------------------------------------------------------------------

_FR = 8
"""Rows of a fused Adam table before its chunk map: the g / p / m / v addresses, the numels,
the grad kinds (0 fp32, 1 bf16), the bf16 staging addresses (0: none) and the norm limits."""


@cute.jit
def _fused_adam_vec(
    gp,
    pp,
    mp_,
    vp,
    dp,
    idx,
    nl,
    s,
    gs,
    lr,
    b1,
    b2,
    omb1,
    omb2,
    bc1,
    bc2,
    eps,
    wd,
    GK: cutlass.Constexpr,
    ST: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
):
    """``_adam_vec`` on a grad of kind ``GK`` upconverted in registers; the updated params are
    stored as bf16 at ``dp`` when ``ST``, and their squares below ``nl`` added to ``s`` in
    ``_l2norm_kernel``'s per-thread order."""
    g = _load_f32(gp, idx, GK, VEC) * gs
    p = (pp + idx).load(count=VEC, alignment=4 * VEC)
    m = (mp_ + idx).load(count=VEC, alignment=4 * VEC)
    v = (vp + idx).load(count=VEC, alignment=4 * VEC)
    m = m * b1 + g * omb1
    v = v * b2 + g * omb2 * g
    denom = cute.math.sqrt(v / bc2) + eps
    upd = (m / bc1) / denom + p * wd
    p = p - upd * lr
    (pp + idx).store(p, alignment=4 * VEC)
    (mp_ + idx).store(m, alignment=4 * VEC)
    (vp + idx).store(v, alignment=4 * VEC)
    if cutlass.const_expr(ST):
        (dp + idx).store(p.to(cutlass.BFloat16), alignment=2 * VEC)
    if idx + VEC <= nl:
        s = s + (p * p).reduce("add")
    else:
        for i in cutlass.range_constexpr(VEC):
            if idx + i < nl:
                s = s + p[i] * p[i]
    return s


@cute.jit
def _fused_adam_chunk(
    mp,
    num_tensors,
    c,
    tid,
    gs,
    lr,
    b1,
    b2,
    omb1,
    omb2,
    bc1,
    bc2,
    eps,
    wd,
    GK: cutlass.Constexpr,
    ST: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
):
    """Adam over chunk ``c`` of a fused table; returns this thread's params-norm partial."""
    packed = (mp + _FR * num_tensors + c).load()
    t = cutlass.Int32(packed >> 32)
    off = (packed & cutlass.Int64(0xFFFFFFFF)) * CHUNK
    n = (mp + 4 * num_tensors + t).load() - off
    if n > CHUNK:
        n = cutlass.Int64(CHUNK)
    nl64 = (mp + 7 * num_tensors + t).load() - off
    if nl64 > CHUNK:
        nl64 = cutlass.Int64(CHUNK)
    nl = cutlass.Int32(nl64)
    gp = cute.make_ptr(
        _L2_TYPES[GK],
        (mp + t).load() + off * _L2_BYTES[GK],
        cute.AddressSpace.gmem,
        assumed_align=_L2_BYTES[GK] * VEC,
    ).raw_ptr()
    pp = cute.make_ptr(
        cutlass.Float32,
        (mp + num_tensors + t).load() + off * 4,
        cute.AddressSpace.gmem,
        assumed_align=4 * VEC,
    ).raw_ptr()
    mmp = cute.make_ptr(
        cutlass.Float32,
        (mp + 2 * num_tensors + t).load() + off * 4,
        cute.AddressSpace.gmem,
        assumed_align=4 * VEC,
    ).raw_ptr()
    vp = cute.make_ptr(
        cutlass.Float32,
        (mp + 3 * num_tensors + t).load() + off * 4,
        cute.AddressSpace.gmem,
        assumed_align=4 * VEC,
    ).raw_ptr()
    dp = cute.make_ptr(
        cutlass.BFloat16,
        (mp + 6 * num_tensors + t).load() + off * 2,
        cute.AddressSpace.gmem,
        assumed_align=2 * VEC,
    ).raw_ptr()
    n32 = cutlass.Int32(n)
    nv = n32 // VEC
    groups = nv // (UNROLL * THREADS)
    s = cutlass.Float32(0.0)
    for gi in range(groups):
        for u in cutlass.range_constexpr(UNROLL):
            idx = ((gi * UNROLL + u) * THREADS + tid) * VEC
            s = _fused_adam_vec(
                gp,
                pp,
                mmp,
                vp,
                dp,
                idx,
                nl,
                s,
                gs,
                lr,
                b1,
                b2,
                omb1,
                omb2,
                bc1,
                bc2,
                eps,
                wd,
                GK,
                ST,
                VEC,
            )
    for i in range(groups * UNROLL * THREADS + tid, nv, THREADS):
        s = _fused_adam_vec(
            gp,
            pp,
            mmp,
            vp,
            dp,
            i * VEC,
            nl,
            s,
            gs,
            lr,
            b1,
            b2,
            omb1,
            omb2,
            bc1,
            bc2,
            eps,
            wd,
            GK,
            ST,
            VEC,
        )
    if cutlass.const_expr(VEC > 1):
        if tid < n32 - nv * VEC:
            s = _fused_adam_vec(
                gp,
                pp,
                mmp,
                vp,
                dp,
                nv * VEC + tid,
                nl,
                s,
                gs,
                lr,
                b1,
                b2,
                omb1,
                omb2,
                bc1,
                bc2,
                eps,
                wd,
                GK,
                ST,
                1,
            )
    return s


@cute.kernel
def _fused_adam_kernel(
    meta: cute.Tensor,  # int64 fused table (_FR rows, then the chunk map)
    ws: cute.Tensor,  # int32 [2]: chunk counter, done counter (zero between launches)
    gscale: cute.Tensor,  # fp32 [1]: grad scale
    skip: cute.Tensor,  # int32 [1]: nonzero: the launch updates nothing (a withheld step)
    partial: cute.Tensor,  # fp32: params-norm partial of chunk c at partial_base + c
    partial_base: cutlass.Int32,
    stage: cutlass.Int32,  # nonzero: write the bf16 staging of tensors that have one
    num_tensors: cutlass.Int32,
    num_chunks: cutlass.Int32,
    lr: cutlass.Float32,
    b1: cutlass.Float32,
    b2: cutlass.Float32,
    bc1: cutlass.Float32,
    bc2: cutlass.Float32,
    eps: cutlass.Float32,
    wd: cutlass.Float32,
    VEC: cutlass.Constexpr,
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    nctas, _, _ = cute.arch.grid_dim()
    slot = cutlass.Array(cutlass.Int32, 2, space=cutlass.AddressSpace.smem)
    red = cutlass.Array(cutlass.Float32, 2 * _NW, space=cutlass.AddressSpace.smem)
    sp = slot.data_ptr()
    rp = red.data_ptr()
    mp = meta.iterator.raw_ptr()
    wsp = ws.iterator.raw_ptr()
    pp = partial.iterator.raw_ptr()
    omb1 = cutlass.Float32(1.0) - b1
    omb2 = cutlass.Float32(1.0) - b2
    gs = gscale.iterator.raw_ptr().load()
    # A withheld step: no CTA takes a chunk or touches the counters, so the params, moments,
    # staging and params-norm partials keep the last applied update and the counters stay zero.
    withheld = skip.iterator.raw_ptr().load()

    if withheld == 0:
        if tid == 0:
            sp.store(cute.arch.atomic_add(wsp, cutlass.Int32(1), scope="gpu"))
        prims.barrier_cta_sync(0)
        parity = cutlass.Int32(0)
        c = sp.load()
        while c < num_chunks:
            if tid == 0:
                (sp + 1 - parity).store(cute.arch.atomic_add(wsp, cutlass.Int32(1), scope="gpu"))
            t = cutlass.Int32((mp + _FR * num_tensors + c).load() >> 32)
            kind = (mp + 5 * num_tensors + t).load()
            staged = cutlass.Int32(stage != 0) * cutlass.Int32(
                (mp + 6 * num_tensors + t).load() != 0
            )
            s = cutlass.Float32(0.0)
            if kind == 0:
                if staged != 0:
                    s = _fused_adam_chunk(
                        mp,
                        num_tensors,
                        c,
                        tid,
                        gs,
                        lr,
                        b1,
                        b2,
                        omb1,
                        omb2,
                        bc1,
                        bc2,
                        eps,
                        wd,
                        0,
                        True,
                        VEC,
                    )
                else:
                    s = _fused_adam_chunk(
                        mp,
                        num_tensors,
                        c,
                        tid,
                        gs,
                        lr,
                        b1,
                        b2,
                        omb1,
                        omb2,
                        bc1,
                        bc2,
                        eps,
                        wd,
                        0,
                        False,
                        VEC,
                    )
            else:
                if staged != 0:
                    s = _fused_adam_chunk(
                        mp,
                        num_tensors,
                        c,
                        tid,
                        gs,
                        lr,
                        b1,
                        b2,
                        omb1,
                        omb2,
                        bc1,
                        bc2,
                        eps,
                        wd,
                        1,
                        True,
                        VEC,
                    )
                else:
                    s = _fused_adam_chunk(
                        mp,
                        num_tensors,
                        c,
                        tid,
                        gs,
                        lr,
                        b1,
                        b2,
                        omb1,
                        omb2,
                        bc1,
                        bc2,
                        eps,
                        wd,
                        1,
                        False,
                        VEC,
                    )
            _block_sum(s, rp + parity * _NW, tid)
            prims.barrier_cta_sync(0)
            if tid == 0:
                tot = cutlass.Float32(0.0)
                for w in cutlass.range_constexpr(_NW):
                    tot = tot + (rp + parity * _NW + w).load()
                (pp + partial_base + c).store(tot)
            parity = 1 - parity
            c = (sp + parity).load()

        if tid == 0:
            done = cute.arch.atomic_add(wsp + 1, cutlass.Int32(1), sem="acq_rel", scope="gpu")
            if done == nctas - 1:
                wsp.store(cutlass.Int32(0))
                (wsp + 1).store(cutlass.Int32(0))


@cute.jit
def _fused_adam_host(
    meta: cute.Tensor,
    ws: cute.Tensor,
    gscale: cute.Tensor,
    skip: cute.Tensor,
    partial: cute.Tensor,
    partial_base: cutlass.Int32,
    stage: cutlass.Int32,
    num_tensors: cutlass.Int32,
    num_chunks: cutlass.Int32,
    lr: cutlass.Float32,
    b1: cutlass.Float32,
    b2: cutlass.Float32,
    bc1: cutlass.Float32,
    bc2: cutlass.Float32,
    eps: cutlass.Float32,
    wd: cutlass.Float32,
    nctas: cutlass.Int32,
    stream,
    VEC: cutlass.Constexpr,
) -> None:
    _fused_adam_kernel(
        meta,
        ws,
        gscale,
        skip,
        partial,
        partial_base,
        stage,
        num_tensors,
        num_chunks,
        lr,
        b1,
        b2,
        bc1,
        bc2,
        eps,
        wd,
        VEC,
    ).launch(
        grid=(nctas, 1, 1), block=(THREADS, 1, 1), min_blocks_per_mp=CTAS_PER_SM, stream=stream
    )


# ---------------------------------------------------------------------------
# L2 norm
# ---------------------------------------------------------------------------


@cute.jit
def _block_sum(val, red_ptr, tid):
    """Sum ``val`` over the CTA into thread 0 (needs a barrier before red reuse)."""
    for sh in [16, 8, 4, 2, 1]:
        val = val + cute.arch.shuffle_sync_bfly(val, sh)
    if tid % _WARP == 0:
        (red_ptr + tid // _WARP).store(val)


@cute.kernel
def _l2norm_kernel(
    meta: cute.Tensor,  # int64 table
    ws: cute.Tensor,  # int32 [2]
    partial: cute.Tensor,  # fp32 [num_chunks]
    ret: cute.Tensor,  # fp32 [1]
    noop: cute.Tensor,  # int32 [1]
    num_tensors: cutlass.Int32,
    num_chunks: cutlass.Int32,
    VEC: cutlass.Constexpr,
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    nctas, _, _ = cute.arch.grid_dim()
    slot = cutlass.Array(cutlass.Int32, 3, space=cutlass.AddressSpace.smem)
    red = cutlass.Array(cutlass.Float32, 2 * _NW, space=cutlass.AddressSpace.smem)
    sp = slot.data_ptr()
    rp = red.data_ptr()
    mp = meta.iterator.raw_ptr()
    wsp = ws.iterator.raw_ptr()
    pp = partial.iterator.raw_ptr()

    if tid == 0:
        sp.store(cute.arch.atomic_add(wsp, cutlass.Int32(1), scope="gpu"))
    prims.barrier_cta_sync(0)
    parity = cutlass.Int32(0)
    c = sp.load()
    while c < num_chunks:
        if tid == 0:
            (sp + 1 - parity).store(cute.arch.atomic_add(wsp, cutlass.Int32(1), scope="gpu"))
        xp, n = _chunk_base(mp, num_tensors, c, 1, 0, VEC)
        nv = n // VEC
        groups = nv // (UNROLL * THREADS)
        s = cutlass.Float32(0.0)
        for gi in range(groups):
            xs = []
            for u in cutlass.range_constexpr(UNROLL):
                idx = ((gi * UNROLL + u) * THREADS + tid) * VEC
                xs.append((xp + idx).load(count=VEC, alignment=4 * VEC))
            for u in cutlass.range_constexpr(UNROLL):
                s = s + (xs[u] * xs[u]).reduce("add")
        for i in range(groups * UNROLL * THREADS + tid, nv, THREADS):
            x = (xp + i * VEC).load(count=VEC, alignment=4 * VEC)
            s = s + (x * x).reduce("add")
        if cutlass.const_expr(VEC > 1):
            if tid < n - nv * VEC:
                x1 = (xp + nv * VEC + tid).load()
                s = s + x1 * x1
        _block_sum(s, rp + parity * _NW, tid)
        prims.barrier_cta_sync(0)
        if tid == 0:
            tot = cutlass.Float32(0.0)
            for w in cutlass.range_constexpr(_NW):
                tot = tot + (rp + parity * _NW + w).load()
            (pp + c).store(tot)
        parity = 1 - parity
        c = (sp + parity).load()

    if tid == 0:
        done = cute.arch.atomic_add(wsp + 1, cutlass.Int32(1), sem="acq_rel", scope="gpu")
        (sp + 2).store(cutlass.Int32(done == nctas - 1))
    prims.barrier_cta_sync(0)
    if (sp + 2).load() != 0:
        s = cutlass.Float32(0.0)
        for i in range(tid, num_chunks, THREADS):
            s = s + (pp + i).load()
        _block_sum(s, rp, tid)
        prims.barrier_cta_sync(0)
        if tid == 0:
            tot = cutlass.Float32(0.0)
            for w in cutlass.range_constexpr(_NW):
                tot = tot + (rp + w).load()
            ret.iterator.raw_ptr().store(cute.math.sqrt(tot))
            if cutlass.Int32(tot < cutlass.Float32(float("inf"))) == 0:
                noop.iterator.raw_ptr().store(cutlass.Int32(1))
            wsp.store(cutlass.Int32(0))
            (wsp + 1).store(cutlass.Int32(0))


@cute.jit
def _l2norm_host(
    meta: cute.Tensor,
    ws: cute.Tensor,
    partial: cute.Tensor,
    ret: cute.Tensor,
    noop: cute.Tensor,
    num_tensors: cutlass.Int32,
    num_chunks: cutlass.Int32,
    nctas: cutlass.Int32,
    stream,
    VEC: cutlass.Constexpr,
) -> None:
    _l2norm_kernel(meta, ws, partial, ret, noop, num_tensors, num_chunks, VEC).launch(
        grid=(nctas, 1, 1), block=(THREADS, 1, 1), min_blocks_per_mp=CTAS_PER_SM, stream=stream
    )


# ---------------------------------------------------------------------------
# L2 norm of a list mixing bf16 and fp32 tensors
# ---------------------------------------------------------------------------

_L2_KINDS = {torch.float32: 0, torch.bfloat16: 1}
_L2_TYPES = (cutlass.Float32, cutlass.BFloat16)
_L2_BYTES = (4, 2)


@cute.jit
def _mixed_chunk(mp, num_tensors, c, KIND: cutlass.Constexpr, VEC: cutlass.Constexpr):
    """Return (pointer to chunk ``c``, elements in the chunk) of a mixed L2-norm table (rows:
    addresses, kinds, numels, chunk map) for a chunk of a ``_L2_TYPES[KIND]`` tensor."""
    packed = (mp + 3 * num_tensors + c).load()
    t = cutlass.Int32(packed >> 32)
    lc = packed & cutlass.Int64(0xFFFFFFFF)
    off = lc * CHUNK
    n = (mp + 2 * num_tensors + t).load() - off
    if n > CHUNK:
        n = cutlass.Int64(CHUNK)
    addr = (mp + t).load() + off * _L2_BYTES[KIND]
    ptr = cute.make_ptr(
        _L2_TYPES[KIND], addr, cute.AddressSpace.gmem, assumed_align=_L2_BYTES[KIND] * VEC
    )
    return ptr.raw_ptr(), cutlass.Int32(n)


@cute.jit
def _load_f32(xp, idx, KIND: cutlass.Constexpr, VEC: cutlass.Constexpr):
    """``VEC`` elements at ``xp + idx`` as fp32 (a bf16 element upconverts exactly)."""
    v = (xp + idx).load(count=VEC, alignment=_L2_BYTES[KIND] * VEC)
    if cutlass.const_expr(KIND == 0):
        return v
    return v.to(cutlass.Float32)


@cute.jit
def _chunk_sumsq(xp, n, tid, KIND: cutlass.Constexpr, VEC: cutlass.Constexpr):
    """This thread's fp32 sum of squares over a chunk, in ``_l2norm_kernel``'s element order."""
    nv = n // VEC
    groups = nv // (UNROLL * THREADS)
    s = cutlass.Float32(0.0)
    for gi in range(groups):
        xs = []
        for u in cutlass.range_constexpr(UNROLL):
            idx = ((gi * UNROLL + u) * THREADS + tid) * VEC
            xs.append(_load_f32(xp, idx, KIND, VEC))
        for u in cutlass.range_constexpr(UNROLL):
            s = s + (xs[u] * xs[u]).reduce("add")
    for i in range(groups * UNROLL * THREADS + tid, nv, THREADS):
        x = _load_f32(xp, i * VEC, KIND, VEC)
        s = s + (x * x).reduce("add")
    if cutlass.const_expr(VEC > 1):
        if tid < n - nv * VEC:
            x1 = _load_f32(xp, nv * VEC + tid, KIND, 1)
            s = s + x1[0] * x1[0]
    return s


@cute.jit
def _nonfinite(f, VEC: cutlass.Constexpr):
    """Lanes of an fp32 vector that are NaN or +-Inf (not strictly between -Inf and +Inf)."""
    pos = cutlass.Float32(float("inf"))
    neg = cutlass.Float32(float("-inf"))
    b = cutlass.Int32(0)
    for i in cutlass.range_constexpr(VEC):
        b = b + cutlass.Int32(1) - cutlass.Int32(f[i] < pos) * cutlass.Int32(f[i] > neg)
    return b


@cute.jit
def _chunk_sumsq_nonzeros(xp, n, tid, KIND: cutlass.Constexpr, VEC: cutlass.Constexpr):
    """``_chunk_sumsq`` (the same fp32 terms in the same order), this thread's count of the
    chunk's nonzero elements, tested as ``_count_kernel`` does on the exact fp32 values, and its
    count of the chunk's non-finite (NaN / Inf) elements, tested on the same values."""
    nv = n // VEC
    groups = nv // (UNROLL * THREADS)
    s = cutlass.Float32(0.0)
    k = cutlass.Int32(0)
    b = cutlass.Int32(0)
    for gi in range(groups):
        xs = []
        for u in cutlass.range_constexpr(UNROLL):
            idx = ((gi * UNROLL + u) * THREADS + tid) * VEC
            xs.append(_load_f32(xp, idx, KIND, VEC))
        for u in cutlass.range_constexpr(UNROLL):
            s = s + (xs[u] * xs[u]).reduce("add")
            k = k + _nonzeros(xs[u], VEC)
    for i in range(groups * UNROLL * THREADS + tid, nv, THREADS):
        x = _load_f32(xp, i * VEC, KIND, VEC)
        s = s + (x * x).reduce("add")
        k = k + _nonzeros(x, VEC)
    if cutlass.const_expr(VEC > 1):
        if tid < n - nv * VEC:
            x1 = _load_f32(xp, nv * VEC + tid, KIND, 1)
            s = s + x1[0] * x1[0]
            k = k + _nonzeros(x1, 1)
    # A NaN / Inf element makes this thread's partial non-finite. Only then (or on an fp32
    # overflow of finite squares) rescan this thread's elements with the exact element test.
    if cutlass.Int32(s < cutlass.Float32(float("inf"))) == 0:
        for i in range(tid, nv, THREADS):
            b = b + _nonfinite(_load_f32(xp, i * VEC, KIND, VEC), VEC)
        if cutlass.const_expr(VEC > 1):
            if tid < n - nv * VEC:
                b = b + _nonfinite(_load_f32(xp, nv * VEC + tid, KIND, 1), 1)
    return s, k, b


@cute.kernel
def _l2norm_mixed_kernel(
    meta: cute.Tensor,  # int64 table: addresses, kinds (0 fp32, 1 bf16), numels, chunk map
    ws: cute.Tensor,  # int32 [2]
    partial: cute.Tensor,  # fp32 [num_chunks]
    ret: cute.Tensor,  # fp32 [1]
    noop: cute.Tensor,  # int32 [1]
    cpart: cute.Tensor,  # int32 [num_chunks]: nonzeros per chunk (COUNT)
    nonzeros: cute.Tensor,  # int64 [1]: nonzero elements of the list (COUNT)
    nonfinite: cute.Tensor,  # int32 [1]: 1 if any element is NaN / Inf, else 0 (COUNT)
    num_tensors: cutlass.Int32,
    num_chunks: cutlass.Int32,
    COUNT: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    nctas, _, _ = cute.arch.grid_dim()
    slot = cutlass.Array(cutlass.Int32, 3, space=cutlass.AddressSpace.smem)
    red = cutlass.Array(cutlass.Float32, 2 * _NW, space=cutlass.AddressSpace.smem)
    ired = cutlass.Array(cutlass.Int32, 2 * _NW, space=cutlass.AddressSpace.smem)
    bred = cutlass.Array(cutlass.Int32, _NW, space=cutlass.AddressSpace.smem)
    wide = cutlass.Array(cutlass.Int64, THREADS, space=cutlass.AddressSpace.smem)
    sp = slot.data_ptr()
    rp = red.data_ptr()
    ip = ired.data_ptr()
    bp = bred.data_ptr()
    wp = wide.data_ptr()
    mp = meta.iterator.raw_ptr()
    wsp = ws.iterator.raw_ptr()
    pp = partial.iterator.raw_ptr()
    cp = cpart.iterator.raw_ptr()

    if tid == 0:
        sp.store(cute.arch.atomic_add(wsp, cutlass.Int32(1), scope="gpu"))
    prims.barrier_cta_sync(0)
    parity = cutlass.Int32(0)
    c = sp.load()
    bt = cutlass.Int32(0)  # this thread's non-finite elements over its chunks (COUNT)
    while c < num_chunks:
        if tid == 0:
            (sp + 1 - parity).store(cute.arch.atomic_add(wsp, cutlass.Int32(1), scope="gpu"))
        packed = (mp + 3 * num_tensors + c).load()
        kind = (mp + num_tensors + cutlass.Int32(packed >> 32)).load()
        s = cutlass.Float32(0.0)
        k = cutlass.Int32(0)
        b = cutlass.Int32(0)
        if kind == 0:
            xp, n = _mixed_chunk(mp, num_tensors, c, 0, VEC)
            if cutlass.const_expr(COUNT):
                s, k, b = _chunk_sumsq_nonzeros(xp, n, tid, 0, VEC)
            else:
                s = _chunk_sumsq(xp, n, tid, 0, VEC)
        else:
            xb, nb = _mixed_chunk(mp, num_tensors, c, 1, VEC)
            if cutlass.const_expr(COUNT):
                s, k, b = _chunk_sumsq_nonzeros(xb, nb, tid, 1, VEC)
            else:
                s = _chunk_sumsq(xb, nb, tid, 1, VEC)
        bt = bt + b
        _block_sum(s, rp + parity * _NW, tid)
        if cutlass.const_expr(COUNT):
            _block_sum(k, ip + parity * _NW, tid)
        prims.barrier_cta_sync(0)
        if tid == 0:
            tot = cutlass.Float32(0.0)
            for w in cutlass.range_constexpr(_NW):
                tot = tot + (rp + parity * _NW + w).load()
            (pp + c).store(tot)
            if cutlass.const_expr(COUNT):
                cnt = cutlass.Int32(0)
                for w in cutlass.range_constexpr(_NW):
                    cnt = cnt + (ip + parity * _NW + w).load()
                (cp + c).store(cnt)
        parity = 1 - parity
        c = (sp + parity).load()

    if cutlass.const_expr(COUNT):
        # The CTA's non-finite count joins ws[2] before its done-count release; the last CTA
        # reads it after the acquire, writes the flag and re-arms ws[2].
        _block_sum(bt, bp, tid)
        prims.barrier_cta_sync(0)
        if tid == 0:
            bsum = cutlass.Int32(0)
            for w in cutlass.range_constexpr(_NW):
                bsum = bsum + (bp + w).load()
            if bsum != 0:
                cute.arch.atomic_add(wsp + 2, bsum, scope="gpu")
    if tid == 0:
        done = cute.arch.atomic_add(wsp + 1, cutlass.Int32(1), sem="acq_rel", scope="gpu")
        (sp + 2).store(cutlass.Int32(done == nctas - 1))
    prims.barrier_cta_sync(0)
    if (sp + 2).load() != 0:
        s = cutlass.Float32(0.0)
        for i in range(tid, num_chunks, THREADS):
            s = s + (pp + i).load()
        _block_sum(s, rp, tid)
        prims.barrier_cta_sync(0)
        if tid == 0:
            tot = cutlass.Float32(0.0)
            for w in cutlass.range_constexpr(_NW):
                tot = tot + (rp + w).load()
            ret.iterator.raw_ptr().store(cute.math.sqrt(tot))
            if cutlass.Int32(tot < cutlass.Float32(float("inf"))) == 0:
                noop.iterator.raw_ptr().store(cutlass.Int32(1))
            if cutlass.const_expr(COUNT):
                bad = cute.arch.atomic_add(wsp + 2, cutlass.Int32(0), scope="gpu")
                nonfinite.iterator.raw_ptr().store(cutlass.Int32(bad != 0))
                (wsp + 2).store(cutlass.Int32(0))
        if cutlass.const_expr(COUNT):
            # The chunk counts in int64, as _count_kernel sums them (exact, deterministic).
            n64 = cutlass.Int64(0)
            for i in range(tid, num_chunks, THREADS):
                n64 = n64 + cutlass.Int64((cp + i).load())
            (wp + tid).store(n64)
            prims.barrier_cta_sync(0)
            if tid == 0:
                total = cutlass.Int64(0)
                for w in range(THREADS):
                    total = total + (wp + w).load()
                nonzeros.iterator.raw_ptr().store(total)
        if tid == 0:
            wsp.store(cutlass.Int32(0))
            (wsp + 1).store(cutlass.Int32(0))


@cute.jit
def _l2norm_mixed_host(
    meta: cute.Tensor,
    ws: cute.Tensor,
    partial: cute.Tensor,
    ret: cute.Tensor,
    noop: cute.Tensor,
    cpart: cute.Tensor,
    nonzeros: cute.Tensor,
    nonfinite: cute.Tensor,
    num_tensors: cutlass.Int32,
    num_chunks: cutlass.Int32,
    nctas: cutlass.Int32,
    stream,
    COUNT: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
) -> None:
    _l2norm_mixed_kernel(
        meta,
        ws,
        partial,
        ret,
        noop,
        cpart,
        nonzeros,
        nonfinite,
        num_tensors,
        num_chunks,
        COUNT,
        VEC,
    ).launch(
        grid=(nctas, 1, 1), block=(THREADS, 1, 1), min_blocks_per_mp=CTAS_PER_SM, stream=stream
    )


# ---------------------------------------------------------------------------
# Norms from gathered per-chunk partials
# ---------------------------------------------------------------------------


@cute.kernel
def _gather_norm_kernel(
    addrs: cute.Tensor,  # int64: addresses of fp32 partials, list after list
    seg: cute.Tensor,  # int64 [lists + 1]: list k's partials are addrs[seg[k]:seg[k + 1]]
    out: cute.Tensor,  # fp32 [lists]: sqrt of each list's sum
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    k, _, _ = cute.arch.block_idx()
    red = cutlass.Array(cutlass.Float32, _NW, space=cutlass.AddressSpace.smem)
    rp = red.data_ptr()
    ap = addrs.iterator.raw_ptr()
    gp = seg.iterator.raw_ptr()
    lo = cutlass.Int32((gp + k).load())
    hi = cutlass.Int32((gp + k + 1).load())
    s = cutlass.Float32(0.0)
    # _l2norm_kernel's final reduction, over this list's partials in its chunk order.
    for i in range(lo + tid, hi, THREADS):
        x = cute.make_ptr(cutlass.Float32, (ap + i).load(), cute.AddressSpace.gmem, assumed_align=4)
        s = s + x.raw_ptr().load()
    _block_sum(s, rp, tid)
    prims.barrier_cta_sync(0)
    if tid == 0:
        tot = cutlass.Float32(0.0)
        for w in cutlass.range_constexpr(_NW):
            tot = tot + (rp + w).load()
        (out.iterator.raw_ptr() + k).store(cute.math.sqrt(tot))


@cute.jit
def _gather_norm_host(
    addrs: cute.Tensor, seg: cute.Tensor, out: cute.Tensor, lists: cutlass.Int32, stream
) -> None:
    _gather_norm_kernel(addrs, seg, out).launch(
        grid=(lists, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


# ---------------------------------------------------------------------------
# Zero count
# ---------------------------------------------------------------------------

COUNT_CHUNK = 1 << 18
"""Elements per chunk of the zero count (a chunk's count fits int32)."""
_COUNT_KINDS = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}
_COUNT_TYPES = (cutlass.BFloat16, cutlass.Float16, cutlass.Float32)
_COUNT_BYTES = (2, 2, 4)


@cute.jit
def _count_chunk(mp, num_tensors, c, KIND: cutlass.Constexpr, VEC: cutlass.Constexpr):
    """Return (pointer to chunk ``c``, elements in the chunk) of a count table."""
    packed = (mp + 2 * num_tensors + c).load()
    t = cutlass.Int32(packed >> 32)
    lc = packed & cutlass.Int64(0xFFFFFFFF)
    off = lc * COUNT_CHUNK
    n = (mp + num_tensors + t).load() - off
    if n > COUNT_CHUNK:
        n = cutlass.Int64(COUNT_CHUNK)
    addr = (mp + t).load() + off * _COUNT_BYTES[KIND]
    ptr = cute.make_ptr(
        _COUNT_TYPES[KIND], addr, cute.AddressSpace.gmem, assumed_align=_COUNT_BYTES[KIND] * VEC
    )
    return ptr.raw_ptr(), cutlass.Int32(n)


@cute.jit
def _nonzeros(v, VEC: cutlass.Constexpr):
    """Nonzero lanes of a loaded vector, tested ``!= 0`` after an exact fp32 cast."""
    f = v.to(cutlass.Float32)
    k = cutlass.Int32(0)
    for i in cutlass.range_constexpr(VEC):
        k = k + cutlass.Int32(f[i] != cutlass.Float32(0.0))
    return k


@cute.kernel
def _count_kernel(
    meta: cute.Tensor,  # int64 table: addresses, numels, chunk map
    ws: cute.Tensor,  # int32 [2]
    partial: cute.Tensor,  # int32 [num_chunks]
    out: cute.Tensor,  # int64 [1]
    num_tensors: cutlass.Int32,
    num_chunks: cutlass.Int32,
    base: cutlass.Int64,
    first: cutlass.Int32,
    KIND: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    nctas, _, _ = cute.arch.grid_dim()
    slot = cutlass.Array(cutlass.Int32, 3, space=cutlass.AddressSpace.smem)
    red = cutlass.Array(cutlass.Int32, 2 * _NW, space=cutlass.AddressSpace.smem)
    wide = cutlass.Array(cutlass.Int64, THREADS, space=cutlass.AddressSpace.smem)
    sp = slot.data_ptr()
    rp = red.data_ptr()
    wp = wide.data_ptr()
    mp = meta.iterator.raw_ptr()
    wsp = ws.iterator.raw_ptr()
    pp = partial.iterator.raw_ptr()
    esize = _COUNT_BYTES[KIND]

    if tid == 0:
        sp.store(cute.arch.atomic_add(wsp, cutlass.Int32(1), scope="gpu"))
    prims.barrier_cta_sync(0)
    parity = cutlass.Int32(0)
    c = sp.load()
    while c < num_chunks:
        if tid == 0:
            (sp + 1 - parity).store(cute.arch.atomic_add(wsp, cutlass.Int32(1), scope="gpu"))
        xp, n = _count_chunk(mp, num_tensors, c, KIND, VEC)
        nv = n // VEC
        groups = nv // (UNROLL * THREADS)
        k = cutlass.Int32(0)
        for gi in range(groups):
            xs = []
            for u in cutlass.range_constexpr(UNROLL):
                idx = ((gi * UNROLL + u) * THREADS + tid) * VEC
                xs.append((xp + idx).load(count=VEC, alignment=esize * VEC))
            for u in cutlass.range_constexpr(UNROLL):
                k = k + _nonzeros(xs[u], VEC)
        for i in range(groups * UNROLL * THREADS + tid, nv, THREADS):
            k = k + _nonzeros((xp + i * VEC).load(count=VEC, alignment=esize * VEC), VEC)
        if cutlass.const_expr(VEC > 1):
            if tid < n - nv * VEC:
                k = k + _nonzeros((xp + nv * VEC + tid).load(count=1, alignment=esize), 1)
        _block_sum(k, rp + parity * _NW, tid)
        prims.barrier_cta_sync(0)
        if tid == 0:
            tot = cutlass.Int32(0)
            for w in cutlass.range_constexpr(_NW):
                tot = tot + (rp + parity * _NW + w).load()
            (pp + c).store(tot)
        parity = 1 - parity
        c = (sp + parity).load()

    if tid == 0:
        done = cute.arch.atomic_add(wsp + 1, cutlass.Int32(1), sem="acq_rel", scope="gpu")
        (sp + 2).store(cutlass.Int32(done == nctas - 1))
    prims.barrier_cta_sync(0)
    if (sp + 2).load() != 0:
        s = cutlass.Int64(0)
        for i in range(tid, num_chunks, THREADS):
            s = s + cutlass.Int64((pp + i).load())
        (wp + tid).store(s)
        prims.barrier_cta_sync(0)
        if tid == 0:
            nonzeros = cutlass.Int64(0)
            for w in range(THREADS):
                nonzeros = nonzeros + (wp + w).load()
            op = out.iterator.raw_ptr()
            res = base - nonzeros
            if first == 0:
                res = op.load() - nonzeros
            op.store(res)
            wsp.store(cutlass.Int32(0))
            (wsp + 1).store(cutlass.Int32(0))


@cute.jit
def _count_host(
    meta: cute.Tensor,
    ws: cute.Tensor,
    partial: cute.Tensor,
    out: cute.Tensor,
    num_tensors: cutlass.Int32,
    num_chunks: cutlass.Int32,
    base: cutlass.Int64,
    first: cutlass.Int32,
    nctas: cutlass.Int32,
    stream,
    KIND: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
) -> None:
    _count_kernel(meta, ws, partial, out, num_tensors, num_chunks, base, first, KIND, VEC).launch(
        grid=(nctas, 1, 1), block=(THREADS, 1, 1), min_blocks_per_mp=CTAS_PER_SM, stream=stream
    )


# ---------------------------------------------------------------------------
# Compile factories
# ---------------------------------------------------------------------------


def _fake(dtype, align=16):
    return make_fake_compact_tensor(dtype, (cute.sym_int64(),), assumed_align=align)


@lru_cache(maxsize=None)
def compile_adam(VEC: int = 4) -> Callable:
    """Compile the persistent Adam kernel (``VEC`` fp32 per access)."""
    f = cutlass.Float32(0.0)
    return cute.compile(
        _adam_host,
        _fake(cutlass.Int64),
        _fake(cutlass.Int32, 4),
        _fake(cutlass.Float32, 4),
        cutlass.Int32(1),
        cutlass.Int32(1),
        f,
        f,
        f,
        f,
        f,
        f,
        f,
        cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        VEC,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def compile_l2norm(VEC: int = 4) -> Callable:
    """Compile the persistent L2-norm kernel (``VEC`` fp32 per access)."""
    return cute.compile(
        _l2norm_host,
        _fake(cutlass.Int64),
        _fake(cutlass.Int32, 4),
        _fake(cutlass.Float32, 4),
        _fake(cutlass.Float32, 4),
        _fake(cutlass.Int32, 4),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        VEC,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def compile_fused_adam(VEC: int = 4) -> Callable:
    """Compile the fused Adam kernel (``VEC`` elements per access)."""
    f = cutlass.Float32(0.0)
    return cute.compile(
        _fused_adam_host,
        _fake(cutlass.Int64),
        _fake(cutlass.Int32, 4),
        _fake(cutlass.Float32, 4),
        _fake(cutlass.Int32, 4),
        _fake(cutlass.Float32, 4),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        f,
        f,
        f,
        f,
        f,
        f,
        f,
        cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        VEC,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def compile_l2norm_mixed(COUNT: bool = False, VEC: int = 4) -> Callable:
    """Compile the mixed bf16 / fp32 L2-norm kernel (``VEC`` elements per access), counting
    the nonzero elements too when ``COUNT``."""
    return cute.compile(
        _l2norm_mixed_host,
        _fake(cutlass.Int64),
        _fake(cutlass.Int32, 4),
        _fake(cutlass.Float32, 4),
        _fake(cutlass.Float32, 4),
        _fake(cutlass.Int32, 4),
        _fake(cutlass.Int32, 4),
        _fake(cutlass.Int64, 8),
        _fake(cutlass.Int32, 4),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        COUNT,
        VEC,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def compile_gather_norm() -> Callable:
    """Compile the gathered-partials norm kernel."""
    return cute.compile(
        _gather_norm_host,
        _fake(cutlass.Int64, 8),
        _fake(cutlass.Int64, 8),
        _fake(cutlass.Float32, 4),
        cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def compile_count(KIND: int, VEC: int) -> Callable:
    """Compile the persistent zero count (dtype ``_COUNT_TYPES[KIND]``, ``VEC`` per access)."""
    return cute.compile(
        _count_host,
        _fake(cutlass.Int64),
        _fake(cutlass.Int32, 4),
        _fake(cutlass.Int32, 4),
        _fake(cutlass.Int64, 8),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int64(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        KIND,
        VEC,
        options="--enable-tvm-ffi",
    )


# ---------------------------------------------------------------------------
# Host-side tensor table
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


_WS: dict[tuple[int, int], torch.Tensor] = {}


def _workspace(device: torch.device, stream: int) -> torch.Tensor:
    """Zeroed int32 [3] counters for ``stream`` (chunk, done, the counted L2 norm's non-finite
    elements); kernels leave them zeroed."""
    key = (device.index, stream)
    ws = _WS.get(key)
    if ws is None:
        ws = torch.zeros(3, dtype=torch.int32, device=device)
        _WS[key] = ws
    return ws


class _Table:
    """A tensor list's device table, reused by every call with the same key.

    ``meta`` holds the full table. The chunk map, the numels and the addresses
    of the ``fixed`` trailing lists are written once; the addresses of the other
    (fresh) lists are re-read on every call and copied into the head of ``meta``
    on the stream that then runs the kernel.
    """

    __slots__ = (
        "meta",
        "num_tensors",
        "num_chunks",
        "fixed_aligned",
        "probes",
        "watch",
        "__weakref__",
    )


_TABLES: dict[tuple, _Table] = {}
_MAX_TABLES = 64


def _f32(lst: list[torch.Tensor]) -> bool:
    return all(t.dtype is torch.float32 for t in lst)


def _evict(key: tuple, entry_ref: weakref.ref) -> Callable:
    def cb(_):
        if _TABLES.get(key) is entry_ref():
            del _TABLES[key]

    return cb


def _host_table(first: list[torch.Tensor], lists: int) -> tuple[np.ndarray, int]:
    """A ``lists``-list table for tensors shaped like ``first``, addresses still zero.

    Returns the host table (``lists`` address rows, the numels, then the chunk map) and its
    chunk count.
    """
    n = len(first)
    numel = np.array([t.numel() for t in first], dtype=np.int64)
    chunks = (numel + CHUNK - 1) // CHUNK
    num_chunks = int(chunks.sum())
    h = np.zeros((lists + 1) * n + num_chunks, dtype=np.int64)
    h[lists * n : (lists + 1) * n] = numel
    starts = np.cumsum(chunks) - chunks
    tensor_of_chunk = np.repeat(np.arange(n, dtype=np.int64), chunks)
    local = np.arange(num_chunks, dtype=np.int64) - np.repeat(starts, chunks)
    h[(lists + 1) * n :] = (tensor_of_chunk << 32) | local
    return h, num_chunks


def _build(key, tensor_lists, fixed: int, dev: torch.device) -> _Table | None:
    first = tensor_lists[0]
    n = len(first)
    lists = len(tensor_lists)
    fixed_lists = tensor_lists[lists - fixed :]
    if not all(_f32(lst) for lst in fixed_lists):
        return None
    h, num_chunks = _host_table(first, lists)
    for d in range(lists - fixed, lists):
        h[d * n : (d + 1) * n] = [t.data_ptr() for t in tensor_lists[d]]
    e = _Table()
    e.meta = torch.from_numpy(h).to(dev)
    e.num_tensors = n
    e.num_chunks = num_chunks
    e.fixed_aligned = not np.any(h[(lists - fixed) * n : lists * n] % 16)
    # A fixed list is keyed by its tensors' identity, so the entry dies with any of
    # them (an id is unique only while its object lives); the first and last
    # addresses are re-checked on every call.
    e.probes = [(lst[0].data_ptr(), lst[-1].data_ptr()) for lst in fixed_lists]
    cb = _evict(key, weakref.ref(e))
    e.watch = [weakref.ref(t, cb) for lst in fixed_lists for t in lst]
    if len(_TABLES) >= _MAX_TABLES:
        _TABLES.clear()
    _TABLES[key] = e
    return e


def table(tensor_lists: list[list[torch.Tensor]], fixed: int = 0):
    """Return the kernel's int64 tensor table on the lists' device.

    The last ``fixed`` lists must be the same tensor objects, with the same
    storage, on every call that passes them (FusedAdam's fp32 moments): their
    addresses are cached, keyed by object identity. The other lists' addresses are
    re-read on every call; with ``fixed == 0`` the table is keyed by the numels.

    Returns ``(meta, num_tensors, num_chunks, vec, stream)``, or None when a tensor
    is not fp32 or the lists are not on one CUDA device (the caller then falls
    back). Like TE's ``multi_tensor_apply``, a tensor is read as ``numel``
    contiguous elements from its data pointer.
    """
    first = tensor_lists[0]
    n = len(first)
    dev = first[0].device
    if dev.type != "cuda":
        return None
    for lst in tensor_lists:
        if len(lst) != n or lst[0].device != dev:
            return None
    lists = len(tensor_lists)
    fresh = lists - fixed
    for lst in tensor_lists[:fresh]:
        if not _f32(lst):
            return None
    stream = torch.cuda.current_stream(dev).cuda_stream
    if fixed:
        ids = tuple(map(id, itertools.chain.from_iterable(tensor_lists[fresh:])))
        key = (dev.index, stream, lists, ids)
    else:
        key = (dev.index, stream, lists, tuple(t.numel() for t in first))
    e = _TABLES.get(key)
    if e is not None and not all(
        lst[0].data_ptr() == pa and lst[-1].data_ptr() == pb
        for (pa, pb), lst in zip(e.probes, tensor_lists[fresh:])
    ):
        del _TABLES[key]
        e = None
    if e is None:
        e = _build(key, tensor_lists, fixed, dev)
        if e is None:
            return None
    # A fresh pinned block per call: torch's host allocator recycles it only after
    # its copy has run, so the host never waits on the stream.
    host = torch.empty(fresh * n, dtype=torch.int64, pin_memory=True)
    h = host.numpy()
    for d in range(fresh):
        h[d * n : (d + 1) * n] = [t.data_ptr() for t in tensor_lists[d]]
    vec = 4 if e.fixed_aligned and not np.any(h % 16) else 1
    e.meta[: fresh * n].copy_(host, non_blocking=True)
    return e.meta, n, e.num_chunks, vec, stream


def _mixed_l2norm_table(x: list[torch.Tensor], dev: torch.device, stream: int):
    """Return ``(meta, num_tensors, num_chunks, vec)`` for an L2 norm of bf16 / fp32 tensors.

    Keyed by the numels and dtypes; the addresses are uploaded on every call from a fresh
    pinned block. ``vec`` is 4 when every tensor starts on a 4-element boundary.
    """
    n = len(x)
    kinds = tuple(_L2_KINDS[t.dtype] for t in x)
    key = (dev.index, stream, "l2mixed", kinds, tuple(t.numel() for t in x))
    e = _TABLES.get(key)
    if e is None:
        h, num_chunks = _host_table(x, 2)
        h[n : 2 * n] = kinds
        e = _Table()
        e.meta = torch.from_numpy(h).to(dev)
        e.num_tensors = n
        e.num_chunks = num_chunks
        if len(_TABLES) >= _MAX_TABLES:
            _TABLES.clear()
        _TABLES[key] = e
    host = torch.empty(n, dtype=torch.int64, pin_memory=True)
    h = host.numpy()
    h[:] = [t.data_ptr() for t in x]
    vec = 4 if not np.any(h % (4 * np.array([_L2_BYTES[k] for k in kinds]))) else 1
    e.meta[:n].copy_(host, non_blocking=True)
    return e.meta, n, e.num_chunks, vec


def _count_table(kind: int, tensors: list[torch.Tensor], dev: torch.device, stream: int):
    """Return ``(meta, num_tensors, num_chunks, vec)`` for a zero count of ``tensors``.

    Keyed by the numels like the L2 norm's table; the addresses are uploaded on every
    call from a fresh pinned block.
    """
    n = len(tensors)
    numels = tuple(t.numel() for t in tensors)
    key = (dev.index, stream, "count", kind, numels)
    e = _TABLES.get(key)
    if e is None:
        numel = np.array(numels, dtype=np.int64)
        chunks = (numel + COUNT_CHUNK - 1) // COUNT_CHUNK
        num_chunks = int(chunks.sum())
        h = np.zeros(2 * n + num_chunks, dtype=np.int64)
        h[n : 2 * n] = numel
        starts = np.cumsum(chunks) - chunks
        tensor_of_chunk = np.repeat(np.arange(n, dtype=np.int64), chunks)
        local = np.arange(num_chunks, dtype=np.int64) - np.repeat(starts, chunks)
        h[2 * n :] = (tensor_of_chunk << 32) | local
        e = _Table()
        e.meta = torch.from_numpy(h).to(dev)
        e.num_tensors = n
        e.num_chunks = num_chunks
        if len(_TABLES) >= _MAX_TABLES:
            _TABLES.clear()
        _TABLES[key] = e
    host = torch.empty(n, dtype=torch.int64, pin_memory=True)
    h = host.numpy()
    h[:] = [t.data_ptr() for t in tensors]
    vec = 16 // _COUNT_BYTES[kind] if not np.any(h % 16) else 1
    e.meta[:n].copy_(host, non_blocking=True)
    return e.meta, n, e.num_chunks, vec


# ---------------------------------------------------------------------------
# torch.library registration
#
# The ops take the tensor table, not the tensor lists: boxing thousands of tensors
# through the dispatcher costs more host time than the launch it replaces. The Adam
# op updates in place the p / m / v tensors whose addresses the table holds.
# ---------------------------------------------------------------------------


def _nctas(nc: int, dev: torch.device) -> int:
    return max(1, min(nc, _num_sms(dev.index) * CTAS_PER_SM))


def _adam_table_cuda(
    meta, ws, gscale, num_tensors, num_chunks, vec, lr, beta1, beta2, bc1, bc2, eps, wd
):
    compile_adam(vec)(
        meta,
        ws,
        gscale,
        num_tensors,
        num_chunks,
        lr,
        beta1,
        beta2,
        bc1,
        bc2,
        eps,
        wd,
        _nctas(num_chunks, meta.device),
    )


def _l2norm_table_cuda(meta, ws, noop, num_tensors, num_chunks, vec):
    ret = torch.empty(1, dtype=torch.float32, device=meta.device)
    partial = torch.empty(num_chunks, dtype=torch.float32, device=meta.device)
    compile_l2norm(vec)(
        meta, ws, partial, ret, noop, num_tensors, num_chunks, _nctas(num_chunks, meta.device)
    )
    return ret


def _l2norm_table_meta(meta, ws, noop, num_tensors, num_chunks, vec):
    return meta.new_empty((1,), dtype=torch.float32)


def _fused_adam_table_cuda(
    meta,
    ws,
    gscale,
    skip,
    partial,
    partial_base,
    stage,
    num_tensors,
    num_chunks,
    vec,
    lr,
    beta1,
    beta2,
    bc1,
    bc2,
    eps,
    wd,
):
    compile_fused_adam(vec)(
        meta,
        ws,
        gscale,
        skip,
        partial,
        partial_base,
        int(stage),
        num_tensors,
        num_chunks,
        lr,
        beta1,
        beta2,
        bc1,
        bc2,
        eps,
        wd,
        _nctas(num_chunks, meta.device),
    )


_UNUSED: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _l2norm_mixed_table_cuda(meta, ws, noop, num_tensors, num_chunks, vec):
    ret = torch.empty(1, dtype=torch.float32, device=meta.device)
    partial = torch.empty(num_chunks, dtype=torch.float32, device=meta.device)
    # The count arguments are unread without COUNT.
    unused = _UNUSED.get(meta.device.index)
    if unused is None:
        unused = _UNUSED[meta.device.index] = (
            torch.zeros(1, dtype=torch.int32, device=meta.device),
            torch.zeros(1, dtype=torch.int64, device=meta.device),
            torch.zeros(1, dtype=torch.int32, device=meta.device),
        )
    compile_l2norm_mixed(False, vec)(
        meta,
        ws,
        partial,
        ret,
        noop,
        *unused,
        num_tensors,
        num_chunks,
        _nctas(num_chunks, meta.device),
    )
    return ret


def _l2norm_nonzeros_table_cuda(meta, ws, noop, num_tensors, num_chunks, vec):
    ret = torch.empty(1, dtype=torch.float32, device=meta.device)
    nonzeros = torch.empty(1, dtype=torch.int64, device=meta.device)
    nonfinite = torch.empty(1, dtype=torch.int32, device=meta.device)
    partial = torch.empty(num_chunks, dtype=torch.float32, device=meta.device)
    cpart = torch.empty(num_chunks, dtype=torch.int32, device=meta.device)
    compile_l2norm_mixed(True, vec)(
        meta,
        ws,
        partial,
        ret,
        noop,
        cpart,
        nonzeros,
        nonfinite,
        num_tensors,
        num_chunks,
        _nctas(num_chunks, meta.device),
    )
    return ret, nonzeros, nonfinite


def _l2norm_nonzeros_table_meta(meta, ws, noop, num_tensors, num_chunks, vec):
    return (
        meta.new_empty((1,), dtype=torch.float32),
        meta.new_empty((1,), dtype=torch.int64),
        meta.new_empty((1,), dtype=torch.int32),
    )


def _gather_norm_table_cuda(addrs, seg, lists):
    out = torch.empty(lists, dtype=torch.float32, device=addrs.device)
    compile_gather_norm()(addrs, seg, out, lists)
    return out


def _gather_norm_table_meta(addrs, seg, lists):
    return addrs.new_empty((lists,), dtype=torch.float32)


def _count_zeros_table_cuda(meta, ws, out, num_tensors, num_chunks, kind, vec, base, first):
    partial = torch.empty(num_chunks, dtype=torch.int32, device=meta.device)
    compile_count(kind, vec)(
        meta,
        ws,
        partial,
        out,
        num_tensors,
        num_chunks,
        base,
        int(first),
        _nctas(num_chunks, meta.device),
    )


_LIB = torch.library.Library("megatron_multi_tensor", "DEF")
_LIB.define(
    "adam_table(Tensor meta, Tensor(a!) ws, Tensor gscale, int num_tensors, int num_chunks, "
    "int vec, float lr, float beta1, float beta2, float bc1, float bc2, float eps, "
    "float weight_decay) -> ()"
)
_LIB.define(
    "l2norm_table(Tensor meta, Tensor(a!) ws, Tensor(b!) noop, int num_tensors, "
    "int num_chunks, int vec) -> Tensor"
)
_LIB.define(
    "l2norm_mixed_table(Tensor meta, Tensor(a!) ws, Tensor(b!) noop, int num_tensors, "
    "int num_chunks, int vec) -> Tensor"
)
_LIB.define(
    "count_zeros_table(Tensor meta, Tensor(a!) ws, Tensor(b!) out, int num_tensors, "
    "int num_chunks, int kind, int vec, int base, bool first) -> ()"
)
_LIB.define(
    "fused_adam_table(Tensor meta, Tensor(a!) ws, Tensor gscale, Tensor skip, "
    "Tensor(b!) partial, int partial_base, bool stage, int num_tensors, int num_chunks, "
    "int vec, float lr, float beta1, float beta2, float bc1, float bc2, float eps, "
    "float weight_decay) -> ()"
)
_LIB.define(
    "l2norm_nonzeros_table(Tensor meta, Tensor(a!) ws, Tensor(b!) noop, int num_tensors, "
    "int num_chunks, int vec) -> (Tensor, Tensor, Tensor)"
)
_LIB.define("gather_norm_table(Tensor addrs, Tensor seg, int lists) -> Tensor")
_LIB.impl("adam_table", _adam_table_cuda, "CUDA")
_LIB.impl("l2norm_table", _l2norm_table_cuda, "CUDA")
_LIB.impl("l2norm_table", _l2norm_table_meta, "Meta")
_LIB.impl("l2norm_mixed_table", _l2norm_mixed_table_cuda, "CUDA")
_LIB.impl("l2norm_mixed_table", _l2norm_table_meta, "Meta")
_LIB.impl("count_zeros_table", _count_zeros_table_cuda, "CUDA")
_LIB.impl("fused_adam_table", _fused_adam_table_cuda, "CUDA")
_LIB.impl("l2norm_nonzeros_table", _l2norm_nonzeros_table_cuda, "CUDA")
_LIB.impl("l2norm_nonzeros_table", _l2norm_nonzeros_table_meta, "Meta")
_LIB.impl("gather_norm_table", _gather_norm_table_cuda, "CUDA")
_LIB.impl("gather_norm_table", _gather_norm_table_meta, "Meta")


_ONES: dict[int, torch.Tensor] = {}


def _grad_scale(device: torch.device, grad_scale) -> torch.Tensor:
    """The fp32 [1] grad scale the Adam kernel reads: ``grad_scale``, or a cached 1."""
    if grad_scale is not None:
        assert grad_scale.dtype is torch.float32 and grad_scale.numel() == 1, grad_scale
        assert grad_scale.device == device, (grad_scale.device, device)
        return grad_scale.reshape(1)
    one = _ONES.get(device.index)
    if one is None:
        one = _ONES[device.index] = torch.ones(1, dtype=torch.float32, device=device)
    return one


def _adam_scalars(beta1, beta2, step, bias_correction) -> tuple[float, float, float, float]:
    """The betas and bias corrections as the kernel takes them (fp32-rounded, like TE)."""
    b1 = float(np.float32(beta1))
    b2 = float(np.float32(beta2))
    bc1 = float(np.float32(1.0 - b1**step)) if bias_correction else 1.0
    bc2 = float(np.float32(1.0 - b2**step)) if bias_correction else 1.0
    return b1, b2, bc1, bc2


_ZEROS: dict[int, torch.Tensor] = {}


def _skip_flag(device: torch.device, skip) -> torch.Tensor:
    """The int32 [1] flag the fused Adam reads (nonzero: update nothing): ``skip``, or a cached
    0."""
    if skip is not None:
        assert skip.dtype is torch.int32 and skip.numel() == 1, skip
        assert skip.device == device, (skip.device, device)
        return skip.reshape(1)
    zero = _ZEROS.get(device.index)
    if zero is None:
        zero = _ZEROS[device.index] = torch.zeros(1, dtype=torch.int32, device=device)
    return zero


def multi_tensor_adam(g, p, m, v, lr, beta1, beta2, eps, step, mode, bias_correction, weight_decay):
    """TE ``multi_tensor_adam`` over fp32 lists in one launch; False if not covered."""
    if mode != 1:
        return False
    tab = table([g, p, m, v], fixed=2)
    if tab is None:
        return False
    meta, nt, nc, vec, stream = tab
    b1, b2, bc1, bc2 = _adam_scalars(beta1, beta2, step, bias_correction)
    torch.ops.megatron_multi_tensor.adam_table(
        meta,
        _workspace(meta.device, stream),
        _grad_scale(meta.device, None),
        nt,
        nc,
        vec,
        lr,
        b1,
        b2,
        bc1,
        bc2,
        eps,
        weight_decay,
    )
    return True


class PreparedFusedAdam:
    """``multi_tensor_adam`` (AdamW mode) over fixed tensor lists in one launch per call, with
    the grads read in place as fp32 or bf16, the updated params optionally staged as bf16, and
    each chunk's params-norm partial written.

    The table is built once from the tensors' addresses: the caller keeps every tensor alive and
    in place for as long as it calls it. A bf16 grad upconverts exactly in registers, so the Adam
    terms are those of its fp32 copy (contracted into FMAs differently: last-bit differences); a
    staging tensor receives the bf16 rounding of the updated
    param (``Tensor.copy_``'s); a norm limit ``l`` makes chunk ``c``'s partial the fp32 sum of
    squares of the updated param's elements below ``l`` in that chunk, in ``_l2norm_kernel``'s
    per-thread order.
    """

    __slots__ = ("meta", "num_tensors", "num_chunks", "vec", "chunk_tensors")

    def __init__(self, g, p, m, v, staging, norm_limits):
        n = len(g)
        h, self.num_chunks = _host_table(g, _FR - 1)
        for d, lst in enumerate((g, p, m, v)):
            h[d * n : (d + 1) * n] = [t.data_ptr() for t in lst]
        h[4 * n : 5 * n] = [t.numel() for t in g]
        h[5 * n : 6 * n] = [_L2_KINDS[t.dtype] for t in g]
        h[6 * n : 7 * n] = [0 if t is None else t.data_ptr() for t in staging]
        h[7 * n : 8 * n] = norm_limits
        self.meta = torch.from_numpy(h).to(g[0].device)
        self.num_tensors = n
        self.chunk_tensors = (h[_FR * n :] >> 32).astype(np.int64)
        aligned = not np.any(h[n : 4 * n] % 16)
        aligned &= all(t.data_ptr() % (4 * t.element_size()) == 0 for t in g)
        aligned &= all(t is None or t.data_ptr() % 8 == 0 for t in staging)
        self.vec = 4 if aligned else 1

    def __call__(
        self,
        lr,
        beta1,
        beta2,
        eps,
        step,
        bias_correction,
        weight_decay,
        grad_scale,
        partial,
        partial_base,
        stage,
        skip=None,
    ) -> None:
        """One launch on the current stream with ``multi_tensor_adam``'s scalars.

        ``grad_scale``: a one-element fp32 tensor on the table's device (None for 1) that every
        grad is multiplied by in fp32 registers before the Adam terms; the grads are not
        written. Chunk ``c``'s params-norm partial goes to ``partial[partial_base + c]``. The
        staging is written only when ``stage``. ``skip``: a one-element int32 tensor on the
        table's device (None for 0), read by the kernel; nonzero, the launch writes nothing.
        """
        b1, b2, bc1, bc2 = _adam_scalars(beta1, beta2, step, bias_correction)
        dev = self.meta.device
        stream = torch.cuda.current_stream(dev).cuda_stream
        torch.ops.megatron_multi_tensor.fused_adam_table(
            self.meta,
            _workspace(dev, stream),
            _grad_scale(dev, grad_scale),
            _skip_flag(dev, skip),
            partial,
            partial_base,
            stage,
            self.num_tensors,
            self.num_chunks,
            self.vec,
            lr,
            b1,
            b2,
            bc1,
            bc2,
            eps,
            weight_decay,
        )


def prepare_fused_adam(g, p, m, v, staging, norm_limits) -> PreparedFusedAdam | None:
    """A ``PreparedFusedAdam`` over equal-length lists on one CUDA device: contiguous fp32 p / m
    / v, fp32 or bf16 grads and bf16 staging tensors (None: not staged) of each param's numel,
    and integer norm limits; None for lists it does not cover."""
    n = len(g)
    if not n or g[0].device.type != "cuda":
        return None
    dev = g[0].device
    if any(len(lst) != n for lst in (p, m, v, staging, norm_limits)):
        return None
    for lst in (p, m, v):
        if not _f32(lst) or any(t.device != dev or not t.is_contiguous() for t in lst):
            return None
    for gt, pt, st in zip(g, p, staging):
        if gt.dtype not in _L2_KINDS or gt.device != dev or not gt.is_contiguous():
            return None
        if gt.numel() != pt.numel():
            return None
        if st is not None and (
            st.dtype is not torch.bfloat16
            or st.device != dev
            or not st.is_contiguous()
            or st.numel() != pt.numel()
        ):
            return None
    return PreparedFusedAdam(g, p, m, v, staging, norm_limits)


def gather_norms(addrs: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
    """fp32 [len(seg) - 1]: entry ``k`` is the square root of the sum of the fp32 values at the
    addresses ``addrs[seg[k]:seg[k + 1]]`` (int64 device tensors), reduced as
    ``_l2norm_kernel`` reduces its chunk partials, in that order."""
    return torch.ops.megatron_multi_tensor.gather_norm_table(addrs, seg, seg.numel() - 1)


def multi_tensor_l2norm(x, noop):
    """TE ``multi_tensor_l2norm`` (global norm) of fp32 tensors, or of a list of bf16 and fp32
    tensors on one CUDA device read in place; None if not covered."""
    if x and not _f32(x):
        dev = x[0].device
        if dev.type != "cuda" or any(t.dtype not in _L2_KINDS or t.device != dev for t in x):
            return None
        stream = torch.cuda.current_stream(dev).cuda_stream
        meta, nt, nc, vec = _mixed_l2norm_table(x, dev, stream)
        return torch.ops.megatron_multi_tensor.l2norm_mixed_table(
            meta, _workspace(dev, stream), noop, nt, nc, vec
        )
    tab = table([x])
    if tab is None:
        return None
    meta, nt, nc, vec, stream = tab
    return torch.ops.megatron_multi_tensor.l2norm_table(
        meta, _workspace(meta.device, stream), noop, nt, nc, vec
    )


def multi_tensor_l2norm_nonzeros(x, noop):
    """``(norm, nonzeros, nonfinite)``: the global L2 norm of a list of bf16 / fp32 tensors on
    one CUDA device read in place (``multi_tensor_l2norm``'s bf16 path, the same value), its
    count of nonzero elements as an int64 [1] and, as an int32 [1], 1 if any element is NaN or
    Inf (else 0), from the same read; None if not covered."""
    if not x:
        return None
    dev = x[0].device
    if dev.type != "cuda" or any(t.dtype not in _L2_KINDS or t.device != dev for t in x):
        return None
    stream = torch.cuda.current_stream(dev).cuda_stream
    meta, nt, nc, vec = _mixed_l2norm_table(x, dev, stream)
    return torch.ops.megatron_multi_tensor.l2norm_nonzeros_table(
        meta, _workspace(dev, stream), noop, nt, nc, vec
    )


def multi_tensor_count_zeros(tensors, base):
    """``base`` minus the nonzero elements of ``tensors``, as a 0-d int64 tensor.

    One launch per dtype present. None (the caller falls back) for an empty list, a
    tensor that is not a contiguous bf16 / fp16 / fp32 CUDA tensor, or tensors on
    more than one device.
    """
    if not tensors:
        return None
    dev = tensors[0].device
    if dev.type != "cuda":
        return None
    groups: dict[int, list[torch.Tensor]] = {}
    for t in tensors:
        kind = _COUNT_KINDS.get(t.dtype)
        if kind is None or t.device != dev or not t.is_contiguous():
            return None
        if t.numel():
            groups.setdefault(kind, []).append(t)
    out = torch.empty(1, dtype=torch.int64, device=dev)
    if not groups:
        return out.fill_(base)[0]
    stream = torch.cuda.current_stream(dev).cuda_stream
    ws = _workspace(dev, stream)
    for i, kind in enumerate(sorted(groups)):
        meta, nt, nc, vec = _count_table(kind, groups[kind], dev, stream)
        torch.ops.megatron_multi_tensor.count_zeros_table(
            meta, ws, out, nt, nc, kind, vec, base, i == 0
        )
    return out[0]
