# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Table-driven multi-tensor CuTe DSL kernels: MXFP8 cast, dtype copy and add, one launch per list.

The run issues three families of small per-tensor launches that each cover a list of
tensors known together: the MXFP8 re-quantize of a DDP param bucket after its all-gather
(one ``quantize_mxfp8_kernel_cast_only`` per param), the distributed optimizer's
bf16 -> fp32 grad casts and fp32 -> bf16 param staging (``_foreach_copy_``, split by
``multi_tensor_apply``'s 320-block cap) and the per-layer adds of small parameter-vector
grads into their main grads (one ``add_`` per param). Each kernel here takes the list as
an int64 tensor table, as the multi-tensor Adam's ``adam_table`` does, and covers it in one
launch.

MXFP8 cast (``mxfp8_cast_table``), bf16 ``[M, N]`` (M, N multiples of 32) -> E4M3 data
and E8M0 scales, written into each tensor's own buffers (any mix of shapes in one launch).
Terms are Transformer Engine's ``quantize_mxfp8``: block amax of the bf16 values, scale
``cvt.rp.satfinite.ue8m0(amax * (1/448))``, data
``cvt.rn.satfinite.e4m3(x * 2^-(scale-127))``; -0 is written as +0 rowwise, and
columnwise when both usages are on. Rowwise blocks are 32 columns of a row, columnwise
blocks 32 rows of a column. Scales are compact (``[roundup(M,128), roundup(N/32,4)]``
rowwise, ``[roundup(M/32,4), roundup(N,128)]`` columnwise) or in TE's GEMM-swizzled layout
(``gemm_swizzled_scale_idx``); a padded scale buffer is zeroed once when its table is built
and its padding never written again (TE zero-fills padded swizzled scales on every cast; its
compact-layout padding bytes are not specified, some are smem leftovers). Usage (rowwise /
columnwise) and layout are per launch. A warp owns a 32-row x 64-column unit; each lane loads 8 rows
x 8 columns (16-byte loads) and reduces the block amaxes with warp shuffles.

Copy (``copy_table``): ``dst = src`` or ``dst += src`` over a list of contiguous
tensors, fp32 / bf16 on either side, computed in fp32 and rounded to the destination
(round-to-nearest-even) as ATen's ``copy_`` / ``add_`` do: the results are bit-identical.
A destination address may be an offset from a base passed per launch (the optimizer's
grad casts go into a fresh allocation each step). One CTA per 65,536-element chunk.

Table layouts (int64): MXFP8, per tensor the rows ``src, rowwise data, rowwise scale,
columnwise data, columnwise scale, M, N, rowwise scale stride (or swizzle tiles),
columnwise scale stride (or swizzle tiles)``, then per unit ``(tensor << 32) | unit``;
copy, per tensor ``src, dst, numel``, then per chunk ``(tensor << 32) | chunk``.

Sample inputs: a param bucket of 18-27 bf16 weights of mixed shapes (``[128, 10240]``,
``[3072, 10240]``, ``[10240, 3072]``, ...) with both usages; grad casts of 1-3 bf16
grad-buffer ranges of 10^7-10^8 elements into fp32; param staging of tens of fp32 main
params into bf16 param-buffer shards; per layer 2-6 grads of ``[128]`` / ``[3072]`` /
``[10240]`` added into bf16 or fp32 main grads.

A list of up to ``SLOTS`` tensors passes its addresses as kernel arguments instead
(``copy_slots``: no table upload, the host cost of one launch).

Registered as ``torch.ops.megatron_multi_tensor_cast.mxfp8_cast_table``,
``torch.ops.megatron_multi_tensor_cast.copy_table`` and
``torch.ops.megatron_multi_tensor_cast.copy_slots``.
"""

from functools import lru_cache
from typing import Callable, Optional

import cutlass
import cutlass.cute as cute
import numpy as np
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op

_WARP = 32
_BLK = 32  # MXFP8 block (rows of a unit, columns of a rowwise scale)
_LANE_COLS = 8  # bf16 columns per lane: one 16-byte load
_CG = 8  # lanes across a unit's columns
_ROWS = _BLK * _CG // _WARP  # 8 rows per lane
_UNIT_COLS = _CG * _LANE_COLS  # 64
MX_WARPS = 8  # units (warps) per CTA
MX_CTAS_PER_SM = 3  # register cap (85 per thread) for 24 resident warps
_MX_ROWS = 9  # table rows per tensor
_E4M3_MAX_RCP = 1.0 / 448.0  # TE Quantized_Limits<fp8e4m3>::max_norm_rcp

CHUNK = 65536
"""Elements per copy chunk (one CTA)."""
CP_THREADS = 512
CP_UNROLL = 4
_CP_ROWS = 3
SLOTS = 8
"""Lists of up to this many tensors pass their addresses as kernel arguments (no table upload)."""

_KINDS = {torch.float32: 0, torch.bfloat16: 1}
_KIND_TYPES = (cutlass.Float32, cutlass.BFloat16)
_KIND_BYTES = (4, 2)


# ---------------------------------------------------------------------------
# PTX helpers (TE ptx::float_to_e8m0 / exp2f_rcp / cvt e4m3x2)
# ---------------------------------------------------------------------------


@dsl_user_op
def _ue8m0_rp(v: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Int32:
    """E8M0 biased exponent of ``v`` rounded up (TE ``ptx::float_to_e8m0`` on sm_100)."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Float32(v).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 t;\n\t"
            "cvt.rp.satfinite.ue8m0x2.f32 t, 0f00000000, $1;\n\t"
            "cvt.u32.u16 $0, t;\n\t}",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _exp2_rcp(e: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Float32:
    """``2^-(e - 127)`` as fp32 (TE ``ptx::exp2f_rcp<float>``)."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Int32(e).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p0, p1;\n\t.reg .b32 t;\n\t"
            "sub.s32 t, 254, $1;\n\t"
            "shl.b32 t, t, 23;\n\t"
            "setp.eq.s32 p0, $1, 254;\n\t"
            "setp.eq.s32 p1, $1, 255;\n\t"
            "selp.b32 t, 4194304, t, p0;\n\t"
            "selp.b32 t, 2147483647, t, p1;\n\t"
            "mov.b32 $0, t;\n\t}",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def _swizzled(i, j, num_tiles_x):
    """TE ``gemm_swizzled_scale_idx``: compact scale (i, j) -> cuBLAS block-scaling layout."""
    return ((i // 128) * num_tiles_x + j // 4) * 512 + (i % 32) * 16 + ((i % 128) // 32) * 4 + j % 4


@cute.jit
def _gptr(
    mp, num_tensors, t, row: cutlass.Constexpr, DT: cutlass.Constexpr, align: cutlass.Constexpr
):
    """Global pointer of element type ``DT`` at table row ``row`` of tensor ``t``."""
    addr = (mp + row * num_tensors + t).load()
    return cute.make_ptr(DT, addr, cute.AddressSpace.gmem, assumed_align=align).raw_ptr()


# ---------------------------------------------------------------------------
# MXFP8 cast
# ---------------------------------------------------------------------------


@dsl_user_op
def _e4m3x8(*vals, loc=None, ip=None) -> cutlass.Int64:
    """Pack ``e4m3(vals[k])`` (RN, satfinite) into byte ``k`` of an int64 (k = 0..7)."""
    return cutlass.Int64(
        llvm.inline_asm(
            cutlass.Int64.mlir_type,
            [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in vals],
            "{\n\t.reg .b16 a, b, c, d;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 a, $2, $1;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 b, $4, $3;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 c, $6, $5;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 d, $8, $7;\n\t"
            "mov.b64 $0, {a, b, c, d};\n\t}",
            "=l,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def _bytes8(vals) -> cutlass.Int64:
    """Pack eight 0..255 Int32 values into the bytes of an int64 (value k in byte k)."""
    out = cutlass.Int64(vals[0])
    for k in range(1, 8):
        out = out | (cutlass.Int64(vals[k]) << (8 * k))
    return out


@cute.kernel
def _mxfp8_kernel(
    meta: cute.Tensor,
    num_tensors: cutlass.Int32,
    num_units: cutlass.Int32,
    ROWQ: cutlass.Constexpr,
    COLQ: cutlass.Constexpr,
    SWZ: cutlass.Constexpr,
) -> None:
    # A warp owns a 32-row x 64-column unit. Lane = 8 * rg + cg holds rows rg * 8 .. + 7 and
    # columns cg * 8 .. + 7 of it (eight 16-byte loads): a rowwise block (32 columns) is four
    # lanes of one rg, a columnwise block (32 rows) the four lanes of one cg. Element indices
    # fit int32 (a tensor has fewer than 2^31 elements); addresses are 64-bit pointers.
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = tid // _WARP
    lane = tid % _WARP
    rg = lane // _CG
    cg = lane % _CG
    u = bid * MX_WARPS + warp
    if u < num_units:
        mp = meta.iterator.raw_ptr()
        nt = num_tensors
        packed = (mp + _MX_ROWS * nt + u).load()
        t = cutlass.Int32(packed >> 32)
        local = cutlass.Int32(packed & cutlass.Int64(0xFFFFFFFF))
        N = cutlass.Int32((mp + 6 * nt + t).load())
        rstr = cutlass.Int32((mp + 7 * nt + t).load())
        cstr = cutlass.Int32((mp + 8 * nt + t).load())
        ncb = (N + (_UNIT_COLS - 1)) // _UNIT_COLS
        rb = local // ncb
        cb = local - rb * ncb
        row0 = rb * _BLK + rg * _ROWS
        col = cb * _UNIT_COLS + cg * _LANE_COLS
        # Lanes past N (whole 32-column groups: N % 32 == 0) load the last 8 columns and
        # store nothing; every shuffle partner of theirs is past N too.
        valid = col < N
        lcol = col
        if not valid:
            lcol = N - _LANE_COLS
        xp = _gptr(mp, nt, t, 0, cutlass.BFloat16, 16) + (row0 * N + lcol)
        qrcp = cutlass.Float32(_E4M3_MAX_RCP)
        v = []
        for r in cutlass.range_constexpr(_ROWS):
            v.append((xp + r * N).load(count=_LANE_COLS, alignment=16))
        n8 = N // _LANE_COLS  # int64 words per row of e4m3 data
        doff = (row0 * N + col) // _LANE_COLS
        camax = [cutlass.Float32(0.0)] * _LANE_COLS
        if cutlass.const_expr(ROWQ):
            zero = cutlass.Float32(0.0)
            if cutlass.const_expr(not COLQ):
                if cstr != 0:
                    zero = cutlass.Float32(-0.0)
            rdp = _gptr(mp, nt, t, 1, cutlass.Int64, 8) + doff
            j = col // _BLK
            sstep = rstr
            sidx = row0 * rstr + j
            if cutlass.const_expr(SWZ):
                # Rows row0 .. row0 + 7 lie in one 32-row group of one 128-row tile.
                sstep = 16
                sidx = _swizzled(row0, j, rstr)
            rsp = _gptr(mp, nt, t, 2, cutlass.Uint8, 1) + sidx
        for r in cutlass.range_constexpr(_ROWS):
            yf = v[r].to(cutlass.Float32)
            ab = [cute.math.absf(yf[e]) for e in range(_LANE_COLS)]
            if cutlass.const_expr(COLQ):
                camax = [cute.arch.fmax(camax[e], ab[e]) for e in range(_LANE_COLS)]
            if cutlass.const_expr(ROWQ):
                am = cute.arch.fmax(
                    cute.arch.fmax(cute.arch.fmax(ab[0], ab[1]), cute.arch.fmax(ab[2], ab[3])),
                    cute.arch.fmax(cute.arch.fmax(ab[4], ab[5]), cute.arch.fmax(ab[6], ab[7])),
                )
                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 1))
                am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 2))
                se = _ue8m0_rp(am * qrcp)
                sinv = _exp2_rcp(se)
                # TE's rowwise cast writes +0 for a -0 input ("+ 0.0" does the same), except its
                # generic rowwise-only kernel, which keeps -0 ("+ -0.0" changes nothing).
                rq = _e4m3x8(*[yf[e] * sinv + zero for e in range(_LANE_COLS)])
                if valid:
                    (rdp + r * n8).store(rq)
                    if cg % 4 == 0:
                        (rsp + r * sstep).store(cutlass.Uint8(se))
        if cutlass.const_expr(COLQ):
            for o in [_CG, 2 * _CG]:
                camax = [
                    cute.arch.fmax(camax[e], cute.arch.shuffle_sync_bfly(camax[e], o))
                    for e in range(_LANE_COLS)
                ]
            ce = [_ue8m0_rp(camax[e] * qrcp) for e in range(_LANE_COLS)]
            cinv = [_exp2_rcp(ce[e]) for e in range(_LANE_COLS)]
            cdp = _gptr(mp, nt, t, 3, cutlass.Int64, 8) + doff
            cq = []
            for r in cutlass.range_constexpr(_ROWS):
                yf = v[r].to(cutlass.Float32)
                if cutlass.const_expr(ROWQ):
                    # TE's bidimensional cast also writes +0 for -0 in the columnwise data;
                    # its columnwise-only cast keeps -0.
                    cq.append(
                        _e4m3x8(
                            *[yf[e] * cinv[e] + cutlass.Float32(0.0) for e in range(_LANE_COLS)]
                        )
                    )
                else:
                    cq.append(_e4m3x8(*[yf[e] * cinv[e] for e in range(_LANE_COLS)]))
            if valid:
                if rg == 0:
                    if cutlass.const_expr(SWZ):
                        csp = _gptr(mp, nt, t, 4, cutlass.Uint8, 1)
                        cbase = _swizzled(col, rb, cstr)
                        # Consecutive columns are consecutive swizzle rows: + 16 bytes each
                        # within a 32-row group (col % 8 == 0 keeps all eight in one group).
                        for e in cutlass.range_constexpr(_LANE_COLS):
                            (csp + cbase + e * 16).store(cutlass.Uint8(ce[e]))
                    else:
                        csp8 = _gptr(mp, nt, t, 4, cutlass.Int64, 8)
                        (csp8 + (rb * cstr + col) // 8).store(_bytes8(ce))
                for r in cutlass.range_constexpr(_ROWS):
                    (cdp + r * n8).store(cq[r])


@cute.jit
def _mxfp8_host(
    meta: cute.Tensor,
    num_tensors: cutlass.Int32,
    num_units: cutlass.Int32,
    nctas: cutlass.Int32,
    stream,
    ROWQ: cutlass.Constexpr,
    COLQ: cutlass.Constexpr,
    SWZ: cutlass.Constexpr,
) -> None:
    _mxfp8_kernel(meta, num_tensors, num_units, ROWQ, COLQ, SWZ).launch(
        grid=(nctas, 1, 1),
        block=(MX_WARPS * _WARP, 1, 1),
        min_blocks_per_mp=MX_CTAS_PER_SM,
        stream=stream,
    )


# ---------------------------------------------------------------------------
# Copy / add
# ---------------------------------------------------------------------------


def _copy_vec(sp, dp, idx, VEC, SB, D, DB, ADD):
    """``dst[idx:idx+VEC] (+)= src[idx:idx+VEC]`` in fp32, rounded to ``D``."""
    x = (sp + idx).load(count=VEC, alignment=min(16, VEC * SB)).to(cutlass.Float32)
    if cutlass.const_expr(ADD):
        x = (dp + idx).load(count=VEC, alignment=min(16, VEC * DB)).to(cutlass.Float32) + x
    (dp + idx).store(x.to(D), alignment=min(16, VEC * DB))


@cute.kernel
def _copy_kernel(
    meta: cute.Tensor,
    num_tensors: cutlass.Int32,
    base: cutlass.Int64,
    S: cutlass.Constexpr,
    SB: cutlass.Constexpr,
    D: cutlass.Constexpr,
    DB: cutlass.Constexpr,
    ADD: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    c, _, _ = cute.arch.block_idx()
    mp = meta.iterator.raw_ptr()
    nt = num_tensors
    packed = (mp + _CP_ROWS * nt + c).load()
    t = cutlass.Int32(packed >> 32)
    off = (packed & cutlass.Int64(0xFFFFFFFF)) * CHUNK
    n = (mp + 2 * nt + t).load() - off
    if n > CHUNK:
        n = cutlass.Int64(CHUNK)
    sa = (mp + t).load() + off * SB
    da = base + (mp + nt + t).load() + off * DB
    sp = cute.make_ptr(S, sa, cute.AddressSpace.gmem, assumed_align=min(16, VEC * SB)).raw_ptr()
    dp = cute.make_ptr(D, da, cute.AddressSpace.gmem, assumed_align=min(16, VEC * DB)).raw_ptr()
    n32 = cutlass.Int32(n)
    nv = n32 // VEC
    groups = nv // (CP_UNROLL * CP_THREADS)
    for gi in range(groups):
        for k in cutlass.range_constexpr(CP_UNROLL):
            _copy_vec(sp, dp, ((gi * CP_UNROLL + k) * CP_THREADS + tid) * VEC, VEC, SB, D, DB, ADD)
    for i in range(groups * CP_UNROLL * CP_THREADS + tid, nv, CP_THREADS):
        _copy_vec(sp, dp, i * VEC, VEC, SB, D, DB, ADD)
    if cutlass.const_expr(VEC > 1):
        if tid < n32 - nv * VEC:
            _copy_vec(sp, dp, nv * VEC + tid, 1, SB, D, DB, ADD)


@cute.jit
def _copy_host(
    meta: cute.Tensor,
    num_tensors: cutlass.Int32,
    num_chunks: cutlass.Int32,
    base: cutlass.Int64,
    stream,
    S: cutlass.Constexpr,
    SB: cutlass.Constexpr,
    D: cutlass.Constexpr,
    DB: cutlass.Constexpr,
    ADD: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
) -> None:
    _copy_kernel(meta, num_tensors, base, S, SB, D, DB, ADD, VEC).launch(
        grid=(num_chunks, 1, 1), block=(CP_THREADS, 1, 1), stream=stream
    )


@cute.kernel
def _slots_kernel(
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
    S: cutlass.Constexpr,
    SB: cutlass.Constexpr,
    D: cutlass.Constexpr,
    DB: cutlass.Constexpr,
    ADD: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
) -> None:
    # blockIdx.y = the slot (tensor); its CTAs grid-stride over its vectors.
    tid, _, _ = cute.arch.thread_idx()
    bx, ty, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    sa = a0
    da = d0
    n = n0
    if ty == 1:
        sa = a1
        da = d1
        n = n1
    if ty == 2:
        sa = a2
        da = d2
        n = n2
    if ty == 3:
        sa = a3
        da = d3
        n = n3
    if ty == 4:
        sa = a4
        da = d4
        n = n4
    if ty == 5:
        sa = a5
        da = d5
        n = n5
    if ty == 6:
        sa = a6
        da = d6
        n = n6
    if ty == 7:
        sa = a7
        da = d7
        n = n7
    sp = cute.make_ptr(S, sa, cute.AddressSpace.gmem, assumed_align=min(16, VEC * SB)).raw_ptr()
    dp = cute.make_ptr(D, da, cute.AddressSpace.gmem, assumed_align=min(16, VEC * DB)).raw_ptr()
    nv = n // VEC
    for i in range(bx * CP_THREADS + tid, nv, gx * CP_THREADS):
        _copy_vec(sp, dp, i * VEC, VEC, SB, D, DB, ADD)
    if cutlass.const_expr(VEC > 1):
        if bx == 0:
            if tid < n - nv * VEC:
                _copy_vec(sp, dp, nv * VEC + tid, 1, SB, D, DB, ADD)


@cute.jit
def _slots_host(
    dev: cute.Tensor,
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
    gx: cutlass.Int32,
    gy: cutlass.Int32,
    stream,
    S: cutlass.Constexpr,
    SB: cutlass.Constexpr,
    D: cutlass.Constexpr,
    DB: cutlass.Constexpr,
    ADD: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
) -> None:
    _slots_kernel(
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
        S,
        SB,
        D,
        DB,
        ADD,
        VEC,
    ).launch(grid=(gx, gy, 1), block=(CP_THREADS, 1, 1), stream=stream)


# ---------------------------------------------------------------------------
# Compile
# ---------------------------------------------------------------------------


def _fake_table():
    return make_fake_compact_tensor(cutlass.Int64, (cute.sym_int64(),), assumed_align=16)


@lru_cache(maxsize=None)
def compile_mxfp8(rowwise: bool, colwise: bool, swizzled: bool) -> Callable:
    """Compile the MXFP8 table cast for one usage / scale-layout combination."""
    i = cutlass.Int32(1)
    return cute.compile(
        _mxfp8_host,
        _fake_table(),
        i,
        i,
        i,
        make_fake_stream(use_tvm_ffi_env_stream=True),
        bool(rowwise),
        bool(colwise),
        bool(swizzled),
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def compile_copy(src_kind: int, dst_kind: int, add: bool, vec: int) -> Callable:
    """Compile the table copy / add for a (source, destination) dtype pair."""
    i = cutlass.Int32(1)
    return cute.compile(
        _copy_host,
        _fake_table(),
        i,
        i,
        cutlass.Int64(0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        _KIND_TYPES[src_kind],
        _KIND_BYTES[src_kind],
        _KIND_TYPES[dst_kind],
        _KIND_BYTES[dst_kind],
        bool(add),
        vec,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=None)
def compile_slots(src_kind: int, dst_kind: int, add: bool, vec: int) -> Callable:
    """Compile the up-to-``SLOTS``-tensor copy / add (addresses as kernel arguments)."""
    a = cutlass.Int64(0)
    i = cutlass.Int32(1)
    return cute.compile(
        _slots_host,
        make_fake_compact_tensor(cutlass.Int32, (cute.sym_int64(),), assumed_align=4),
        *([a] * (2 * SLOTS)),
        *([i] * SLOTS),
        i,
        i,
        make_fake_stream(use_tvm_ffi_env_stream=True),
        _KIND_TYPES[src_kind],
        _KIND_BYTES[src_kind],
        _KIND_TYPES[dst_kind],
        _KIND_BYTES[dst_kind],
        bool(add),
        vec,
        options="--enable-tvm-ffi",
    )


# ---------------------------------------------------------------------------
# torch.library registration
#
# The ops take the tensor table, not the tensor lists: the buffers they write are the
# ones the table addresses (as the multi-tensor Adam's adam_table).
# ---------------------------------------------------------------------------


def _mxfp8_cast_table_cuda(meta, num_tensors, num_units, rowwise, colwise, swizzled):
    compile_mxfp8(rowwise, colwise, swizzled)(
        meta, num_tensors, num_units, -(-num_units // MX_WARPS)
    )


def _copy_table_cuda(meta, num_tensors, num_chunks, base, src_kind, dst_kind, add, vec):
    compile_copy(src_kind, dst_kind, add, vec)(meta, num_tensors, num_chunks, base)


def _copy_slots_cuda(dev, srcs, dsts, numels, src_kind, dst_kind, add, vec):
    t = len(srcs)
    assert 0 < t <= SLOTS and len(dsts) == t and len(numels) == t, (t, len(dsts), len(numels))
    pad = [0] * (SLOTS - t)
    gx = max(1, min(-(-max(numels) // (CP_THREADS * vec)), 64))
    compile_slots(src_kind, dst_kind, add, vec)(dev, *srcs, *pad, *dsts, *pad, *numels, *pad, gx, t)


_LIB = torch.library.Library("megatron_multi_tensor_cast", "DEF")
_LIB.define(
    "mxfp8_cast_table(Tensor meta, int num_tensors, int num_units, bool rowwise, "
    "bool colwise, bool swizzled) -> ()"
)
_LIB.define(
    "copy_table(Tensor meta, int num_tensors, int num_chunks, int base, int src_kind, "
    "int dst_kind, bool add, int vec) -> ()"
)
_LIB.define(
    "copy_slots(Tensor dev, int[] srcs, int[] dsts, int[] numels, int src_kind, int dst_kind, "
    "bool add, int vec) -> ()"
)
_LIB.impl("mxfp8_cast_table", _mxfp8_cast_table_cuda, "CUDA")
_LIB.impl("copy_table", _copy_table_cuda, "CUDA")
# copy_slots' ``dev`` is an int32 tensor on the target device (it carries the device and stream).
_LIB.impl("copy_slots", _copy_slots_cuda, "CUDA")


# ---------------------------------------------------------------------------
# Host-side tables
# ---------------------------------------------------------------------------


class PreparedMXFP8Cast:
    """One MXFP8 cast launch over fixed buffers, its table built once.

    ``items`` are ``(src, rowwise_data, rowwise_scale, columnwise_data, columnwise_scale)``
    with the unused usage's two buffers None; every item has the same usages. The caller
    keeps every buffer alive, in place, for as long as it calls this.
    """

    __slots__ = ("meta", "num_tensors", "num_units", "rowwise", "colwise", "swizzled")

    def __init__(self, items, rowwise: bool, colwise: bool, swizzled: bool):
        n = len(items)
        units = []
        h = np.zeros(_MX_ROWS * n, dtype=np.int64)
        for k, (src, rd, rs, cd, cs) in enumerate(items):
            m = src.numel() // src.shape[-1]
            w = src.shape[-1]
            h[0 * n + k] = src.data_ptr()
            if rowwise:
                h[1 * n + k] = rd.data_ptr()
                h[2 * n + k] = rs.data_ptr()
                h[7 * n + k] = -(-w // 128) if swizzled else rs.shape[-1]
            if colwise:
                h[3 * n + k] = cd.data_ptr()
                h[4 * n + k] = cs.data_ptr()
                h[8 * n + k] = -(-m // 128) if swizzled else cs.shape[-1]
            else:
                # Rowwise only: TE casts N % 128 == 0 with its specialized kernel (-0 -> +0)
                # and other widths with its generic one (-0 kept): the kernel adds this zero.
                h[8 * n + k] = 1 if w % 128 else 0
            h[5 * n + k] = m
            h[6 * n + k] = w
            units.append((m // _BLK) * (-(-w // _UNIT_COLS)))
        # Scale padding (rows / columns past the valid blocks) is never written by the kernel:
        # zero it once here, as TE zero-fills a padded swizzled scale buffer before each cast.
        for k, (src, rd, rs, cd, cs) in enumerate(items):
            m = src.numel() // src.shape[-1]
            w = src.shape[-1]
            if rowwise and rs.numel() != m * (w // _BLK):
                rs.zero_()
            if colwise and cs.numel() != (m // _BLK) * w:
                cs.zero_()
        units = np.array(units, dtype=np.int64)
        local = np.arange(int(units.sum()), dtype=np.int64) - np.repeat(
            np.cumsum(units) - units, units
        )
        unit_map = (np.repeat(np.arange(n, dtype=np.int64), units) << 32) | local
        self.meta = torch.from_numpy(np.concatenate([h, unit_map])).to(items[0][0].device)
        self.num_tensors = n
        self.num_units = int(units.sum())
        self.rowwise, self.colwise, self.swizzled = bool(rowwise), bool(colwise), bool(swizzled)

    def __call__(self) -> None:
        """Launch on the current stream."""
        torch.ops.megatron_multi_tensor_cast.mxfp8_cast_table(
            self.meta, self.num_tensors, self.num_units, self.rowwise, self.colwise, self.swizzled
        )


def mxfp8_supported(src: torch.Tensor) -> bool:
    """Whether the MXFP8 cast covers ``src`` (contiguous bf16 CUDA, 16-byte aligned, M and N
    multiples of 32)."""
    if src.dim() < 1 or not src.is_cuda or src.dtype is not torch.bfloat16:
        return False
    w = src.shape[-1]
    return (
        src.is_contiguous()
        and w % _BLK == 0
        and src.numel() % (_BLK * max(w, 1)) == 0
        and src.numel() > 0
        and src.data_ptr() % 16 == 0
    )


def _chunk_table(numels: list[int]) -> tuple[np.ndarray, int]:
    """Copy table with zero addresses: rows src, dst, numel, then the chunk map."""
    n = len(numels)
    numel = np.array(numels, dtype=np.int64)
    chunks = (numel + CHUNK - 1) // CHUNK
    num_chunks = int(chunks.sum())
    h = np.zeros(_CP_ROWS * n + num_chunks, dtype=np.int64)
    h[2 * n : 3 * n] = numel
    local = np.arange(num_chunks, dtype=np.int64) - np.repeat(np.cumsum(chunks) - chunks, chunks)
    h[3 * n :] = (np.repeat(np.arange(n, dtype=np.int64), chunks) << 32) | local
    return h, num_chunks


def copy_supported(t: torch.Tensor) -> bool:
    """Whether a copy / add covers ``t`` (contiguous fp32 / bf16 CUDA tensor)."""
    return t.is_cuda and t.dtype in _KINDS and t.is_contiguous()


class PreparedCopy:
    """``dst (+)= src`` over fixed lists of one (source, destination) dtype pair, its table
    built once. Destinations are addresses, or byte offsets from the ``base`` each call passes.
    """

    __slots__ = ("meta", "num_tensors", "num_chunks", "src_kind", "dst_kind", "add", "vec")

    def __init__(self, srcs, dsts=None, dst_offsets=None, dst_dtype=None, add=False):
        n = len(srcs)
        h, self.num_chunks = _chunk_table([s.numel() for s in srcs])
        h[:n] = [s.data_ptr() for s in srcs]
        h[n : 2 * n] = [d.data_ptr() for d in dsts] if dsts is not None else dst_offsets
        self.src_kind = _KINDS[srcs[0].dtype]
        self.dst_kind = _KINDS[dsts[0].dtype if dsts is not None else dst_dtype]
        self.meta = torch.from_numpy(h).to(srcs[0].device)
        self.num_tensors = n
        self.add = bool(add)
        self.vec = _vec(h[:n], h[n : 2 * n], self.src_kind, self.dst_kind)

    def __call__(self, base: int = 0) -> None:
        """Launch on the current stream (offset destinations are relative to ``base``)."""
        vec = self.vec if base % 16 == 0 else 1
        torch.ops.megatron_multi_tensor_cast.copy_table(
            self.meta,
            self.num_tensors,
            self.num_chunks,
            base,
            self.src_kind,
            self.dst_kind,
            self.add,
            vec,
        )


def _aligned(addrs, align: int) -> bool:
    return all(a % align == 0 for a in addrs)


def _vec(src_addrs, dst_addrs, sk: int, dk: int) -> int:
    """8 elements per access when every address is 16-byte aligned, else 4 when 4-element
    aligned, else 1 (the chunk and tail logic handles any numel)."""
    for vec in (8, 4):
        if _aligned(src_addrs, min(16, vec * _KIND_BYTES[sk])) and _aligned(
            dst_addrs, min(16, vec * _KIND_BYTES[dk])
        ):
            return vec
    return 1


_DEV: dict[int, torch.Tensor] = {}


def _dev_tensor(device: torch.device) -> torch.Tensor:
    """A cached int32 [1] tensor on ``device`` (``copy_slots``' device / stream carrier)."""
    t = _DEV.get(device.index)
    if t is None:
        t = _DEV[device.index] = torch.zeros(1, dtype=torch.int32, device=device)
    return t


def _copy_slots(pairs, sk: int, dk: int, add: bool) -> None:
    """One launch over up to ``SLOTS`` (src, dst) pairs, addresses as kernel arguments."""
    srcs = [s.data_ptr() for s, _ in pairs]
    dsts = [d.data_ptr() for _, d in pairs]
    torch.ops.megatron_multi_tensor_cast.copy_slots(
        _dev_tensor(pairs[0][1].device),
        srcs,
        dsts,
        [s.numel() for s, _ in pairs],
        sk,
        dk,
        bool(add),
        _vec(srcs, dsts, sk, dk),
    )


def add_slots_(dsts, srcs) -> None:
    """``dsts[i] += srcs[i]`` for up to ``SLOTS`` pairs the caller has checked (contiguous fp32 /
    bf16 on one CUDA device, equal numels, one dtype per side): one launch, no table."""
    _copy_slots(list(zip(srcs, dsts)), _KINDS[srcs[0].dtype], _KINDS[dsts[0].dtype], True)


def prepare_copy(
    srcs, dsts=None, dst_offsets=None, dst_dtype=None, add=False
) -> Optional[PreparedCopy]:
    """A ``PreparedCopy`` over contiguous fp32 / bf16 tensors on one CUDA device, all sources of
    one dtype and all destinations of one dtype; None otherwise."""
    if not srcs:
        return None
    dev = srcs[0].device
    if any(not copy_supported(s) or s.device != dev or s.dtype != srcs[0].dtype for s in srcs):
        return None
    if dsts is not None:
        if len(dsts) != len(srcs) or any(
            not copy_supported(d)
            or d.device != dev
            or d.dtype != dsts[0].dtype
            or d.numel() != s.numel()
            for d, s in zip(dsts, srcs)
        ):
            return None
    elif dst_dtype not in _KINDS or len(dst_offsets) != len(srcs):
        return None
    return PreparedCopy(srcs, dsts, dst_offsets, dst_dtype, add)


_TABLES: dict[tuple, torch.Tensor] = {}
_MAX_TABLES = 256


def copy_(dsts, srcs, add: bool = False) -> bool:
    """``dsts[i] (+)= srcs[i]`` in one launch per (source, destination) dtype pair, the table
    keyed by the numels and its addresses uploaded per call from a fresh pinned block. False
    (nothing done) when a tensor is not a contiguous fp32 / bf16 tensor on one CUDA device or a
    pair's numels differ."""
    if not srcs or len(dsts) != len(srcs):
        return False
    dev = dsts[0].device
    groups: dict[tuple, list] = {}
    for d, s in zip(dsts, srcs):
        if not (copy_supported(d) and copy_supported(s)) or d.device != dev or s.device != dev:
            return False
        if d.numel() != s.numel():
            return False
        if d.numel():
            groups.setdefault((_KINDS[s.dtype], _KINDS[d.dtype]), []).append((s, d))
    for (sk, dk), pairs in groups.items():
        n = len(pairs)
        if n <= SLOTS:
            _copy_slots(pairs, sk, dk, add)
            continue
        numels = tuple(s.numel() for s, _ in pairs)
        key = (dev.index, numels)
        entry = _TABLES.get(key)
        if entry is None:
            h, num_chunks = _chunk_table(list(numels))
            if len(_TABLES) >= _MAX_TABLES:
                _TABLES.clear()
            entry = _TABLES[key] = (torch.from_numpy(h).to(dev), num_chunks)
        meta, num_chunks = entry
        host = torch.empty(2 * n, dtype=torch.int64, pin_memory=True)
        h = host.numpy()
        h[:n] = [s.data_ptr() for s, _ in pairs]
        h[n:] = [d.data_ptr() for _, d in pairs]
        vec = _vec(h[:n], h[n:], sk, dk)
        meta[: 2 * n].copy_(host, non_blocking=True)
        torch.ops.megatron_multi_tensor_cast.copy_table(
            meta, n, num_chunks, 0, sk, dk, bool(add), vec
        )
    return True
