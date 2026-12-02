"""MXFP8 GEMMs with the tanh-clamped squared-ReLU and the MXFP8 quantize in the epilogue.

CuTe DSL kernels (``cutlass.experimental`` primitives) for non-gated MLPs that run
fc1 -> tanh-clamped squared-ReLU -> fc2 in MXFP8 (shared experts and dense MLPs):

* ``fc1_fwd``: ``h = bf16(x @ w1^T)`` (written, saved for the backward as today) and
  ``a = bf16((s * tanh(relu(h) / s)) ** 2)`` (``clamped_squared_relu``,
  megatron/core/fusions/fused_weighted_squared_relu.py) quantized to MXFP8 row- and
  column-wise, the operand fc2 consumes. The bf16 ``a`` is never written.
* ``fc2_dgrad``: ``g = bf16(dy @ w2)`` and
  ``dh = bf16((1 - t^2) * (2 * s * t) * g)`` with ``t = tanh(relu(h) / s)``
  (``clamped_squared_relu_back``) quantized to MXFP8 row- and column-wise, the grad_output
  fc1's backward consumes. Neither ``g`` nor ``dh`` is written in bf16.

Terms and dtypes are the unfused path's: the GEMM accumulates in fp32 and rounds to bf16
(as cuBLAS's bf16 output), the activation is evaluated in fp32 from that bf16 value and
rounded to bf16 once (as the torch-compiled activation), and the quantize is Transformer
Engine's ``quantize_mxfp8`` of that bf16 tensor: 32-element blocks, block amax, scale
``cvt.rp.satfinite.ue8m0(amax / 448)``, data ``cvt.rn.satfinite.e4m3(v * 2^-(scale - 127))``
(-0 written as +0, TE's cast with both usages). Rowwise blocks are 32 columns of a row,
columnwise blocks 32 rows of a column; the scales are written compact (``[M, N/32]`` and
``[M/32, N]``) or in the GEMM-swizzled layout, as the consumer's quantizer asks. Only the
GEMM's summation order (block-scaled tcgen05 MMA vs cuBLAS) and the tanh implementation
(libdevice ``tanhf``, as the triton kernel) can differ from the unfused path.

GEMM: persistent warp-specialized 2-CTA ``tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale``
on a 256 x 256 x 128 collective tile over a (2, 1) cluster (after the CuTe DSL Blackwell
``mxfp8_blockscaled_gemm`` example): a TMA warp feeding a ``NUM_STAGE``-deep SMEM ring, an
MMA warp, and four epilogue warps draining a double-buffered TMEM accumulator, so tile t's
epilogue overlaps tile t+1's main loop. Tiles are handed out by Cluster Launch Control: the
grid holds one cluster per tile, and a running cluster takes its next tile by cancelling the
launch of a cluster that has not started (``clusterlaunchcontrol.try_cancel``; the tile id
reaches both CTAs through a shared-memory ring). A cancel fails while a higher-priority kernel
waits for SMs, so the cluster exits and the EP/GTP communication kernels (high-priority
streams) get SMs as soon as under a non-persistent grid, while the prologue and the last
epilogue are paid once per resident cluster instead of once per tile. Operands: A ``[M, K]``
e4m3 K-major; B ``[N, K]`` K-major (fc1: w1 rowwise) or ``[K, N]`` N-major (fc2 dgrad: w2's
columnwise data), with E8M0 scales in TE's GEMM-swizzled layout (``[R/128, K/128, 512]``).

Sample inputs (one micro-batch of a 10240-hidden hybrid Mamba/MoE model):

* shared expert (34 calls / iteration): fc1 fwd ``x [8192, 10240]`` e4m3 x ``w1 [10240, 10240]``
  e4m3 -> ``h [8192, 10240]`` bf16 + ``a`` MXFP8 ``[8192, 10240]``; fc2 dgrad
  ``dy [8192, 10240]`` e4m3 x ``w2`` columnwise ``[10240, 10240]`` e4m3, ``h [8192, 10240]``
  bf16 -> ``dh`` MXFP8 ``[8192, 10240]``.
* dense MLP (2 calls / iteration): the same with ffn width 40960 (``w1 [40960, 10240]``,
  ``w2`` columnwise ``[10240, 40960]``, ``h [8192, 40960]``).

Registered as ``torch.ops.megatron_squared_relu_gemm.fc1_fwd`` and
``torch.ops.megatron_squared_relu_gemm.fc2_dgrad``.
"""

import gc
import math
from functools import lru_cache
from typing import Callable

import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

# Collective tile: 2 CTAs x 128 rows, 256 columns, K step 128 (4 E8M0 blocks of 32).
_M_CLUSTER = 256
_M_CTA = 128
_N_TILE = 256
_N_CTA = 128
_K_TILE = 128
_SF_VEC = 32
_KBLOCKS = _K_TILE // _SF_VEC
_SFA_BYTES = 512  # one SF atom: 128 rows x 4 K-blocks
_SFB_BYTES = 1024  # two SF atoms: the full 256 N
_TILE_A = _M_CTA * _K_TILE
_TILE_B = _N_CTA * _K_TILE
# Warp roles: 0-3 epilogue, 4 MMA, 5 TMA (and, in the leader CTA, the CLC tile scheduler).
_THREADS = 192
_MMA_WARP = 4
_TMA_WARP = 5
_EPI_BAR_ID = 3
_EPI_THREADS = 128
# TMEM plan (512 columns): two accumulators of 256 columns overlapping by one 32-column
# subtile (base 0 and 224), the SF staging at [500, 512).
_TMEM_COLS = 512
_SF_ATOM_COLS = 4
_SFA_TMEM_COL = _TMEM_COLS - 12
_SFB_TMEM_COL = _SFA_TMEM_COL + _SF_ATOM_COLS
_EPI_N = 32
_EPI_SUBTILES = _N_TILE // _EPI_N
_ACC_STAGE_OFF = _N_TILE - _EPI_N
_C_STAGE_ELTS = _M_CTA * _EPI_N
# Tile-scheduler ring: tile ids broadcast from the leader's TMA warp to every consumer.
_SCHED_STAGES = 4
# Consumers of one ring slot: the peer CTA's TMA warp, the leader's MMA warp and the
# 4 + 4 epilogue warps of the two CTAs (one elected lane each).
_SCHED_CONSUMERS = 10
# MN-major B (the dgrad's w2 columnwise data) SMEM strides.
_B_MN_LBO = _K_TILE * _N_CTA
_B_MN_SBO = 8 * _N_CTA
_B_MN_K_STEP = _SF_VEC * _N_CTA
# Raster: tiles are ordered in groups of _GROUP_M M-tiles, N fastest inside a group, so the
# concurrently running clusters share A rows and B columns in L2.
_GROUP_M = 8

_E4M3_MAX_RCP = 1.0 / 448.0  # TE Quantized_Limits<fp8e4m3>::max_norm_rcp
_I32 = cutlass.Int32
_F32 = cutlass.Float32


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


@dsl_user_op
def _e4m3x4(a, b, c, d, *, loc=None, ip=None) -> cutlass.Int32:
    """Pack ``e4m3(a), e4m3(b), e4m3(c), e4m3(d)`` (RN, satfinite) into bytes 0..3."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
            "{\n\t.reg .b16 lo, hi;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\t"
            "mov.b32 $0, {lo, hi};\n\t}",
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _bf16_round(v: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """``float(bf16(v))``: round to nearest even bf16, back to fp32."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(v).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _st_cluster(addr, v, *, loc=None, ip=None) -> None:
    """``st.shared::cluster.b32 [addr], v`` (addr: a 32-bit shared::cluster address)."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(v).ir_value(loc=loc, ip=ip)],
        "st.shared::cluster.b32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _selp(c: cutlass.Int32, a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None):
    """``a if c != 0 else b`` (fp32)."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                cutlass.Int32(c).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\tselp.f32 $0, $1, $2, p;\n\t}",
            "=f,f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def _swizzled(i, j, num_tiles_x):
    """TE ``gemm_swizzled_scale_idx``: compact scale (i, j) -> cuBLAS block-scaling layout."""
    return ((i // 128) * num_tiles_x + j // 4) * 512 + (i % 32) * 16 + ((i % 128) // 32) * 4 + j % 4


def _tile_coords(tile, rest_m, rest_n):
    """Grouped raster: ``_GROUP_M`` M-tiles per group, N fastest within a group."""
    per_group = _GROUP_M * rest_n
    group = tile // per_group
    first_m = group * _GROUP_M
    rows = cutlass.min(rest_m - first_m, _GROUP_M)
    within = tile - group * per_group
    return first_m + within % rows, within // rows


@cute.jit
def _wait(mbar, phase):
    while not prims.mbarrier_try_wait_parity(mbar, phase, time_limit=10_000_000):
        pass


@cute.kernel
def _kernel(
    tma_a: cutlass.GridConstant[cuda.TensorMap],
    tma_b: cutlass.GridConstant[cuda.TensorMap],
    tma_sfa: cutlass.GridConstant[cuda.TensorMap],
    tma_sfb: cutlass.GridConstant[cuda.TensorMap],
    tma_c: cutlass.GridConstant[cuda.TensorMap],
    h: cute.Tensor,  # [M, N] bf16: read by the dgrad epilogue (unused by fc1_fwd)
    qr: cute.Tensor,  # [M * N / 4] int32 view of the rowwise e4m3 data
    qrs: cute.Tensor,  # rowwise E8M0 scales (u8)
    qc: cute.Tensor,  # [M * N / 4] int32 view of the columnwise e4m3 data
    qcs: cute.Tensor,  # columnwise E8M0 scales (u8)
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    clamp_scale: cutlass.Float32,
    inv_clamp_scale: cutlass.Float32,
    B_KMAJOR: cutlass.Constexpr,
    BWD: cutlass.Constexpr,
    SWZ: cutlass.Constexpr,
    NUM_STAGE: cutlass.Constexpr,
    NUM_C_STAGE: cutlass.Constexpr,
) -> None:
    k_steps = K // _K_TILE
    rest_m = M // _M_CLUSTER
    rest_n = N // _N_TILE

    warp_idx = cute.arch.warp_idx()
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    cta_rank = cute.arch.block_idx_in_cluster()
    is_leader = cta_rank == 0

    smem_a = cutlass.Array(
        cutlass.Float8E4M3FN, _TILE_A * NUM_STAGE, space=cutlass.AddressSpace.smem, alignment=1024
    )
    smem_b = cutlass.Array(
        cutlass.Float8E4M3FN, _TILE_B * NUM_STAGE, space=cutlass.AddressSpace.smem, alignment=1024
    )
    smem_sfa = cutlass.Array(
        cutlass.Int8, _SFA_BYTES * NUM_STAGE, space=cutlass.AddressSpace.smem, alignment=1024
    )
    smem_sfb = cutlass.Array(
        cutlass.Int8, _SFB_BYTES * NUM_STAGE, space=cutlass.AddressSpace.smem, alignment=1024
    )
    smem_c = cutlass.Array(
        cutlass.BFloat16,
        _C_STAGE_ELTS * NUM_C_STAGE,
        space=cutlass.AddressSpace.smem,
        alignment=1024,
    )
    full_mbar = cutlass.Array(
        cutlass.Int64, NUM_STAGE, space=cutlass.AddressSpace.smem, alignment=8
    )
    empty_mbar = cutlass.Array(
        cutlass.Int64, NUM_STAGE, space=cutlass.AddressSpace.smem, alignment=8
    )
    acc_full_mbar = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    acc_empty_mbar = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    sched_full = cutlass.Array(
        cutlass.Int64, _SCHED_STAGES, space=cutlass.AddressSpace.smem, alignment=8
    )
    sched_empty = cutlass.Array(
        cutlass.Int64, _SCHED_STAGES, space=cutlass.AddressSpace.smem, alignment=8
    )
    sched_tile = cutlass.Array(
        cutlass.Int32, _SCHED_STAGES, space=cutlass.AddressSpace.smem, alignment=16
    )
    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=4)
    # CLC: the try_cancel response (16 bytes) and its completion barrier.
    clc_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    clc_resp = cutlass.Array(cutlass.Int128, 1, space=cutlass.AddressSpace.smem, alignment=16)

    b_smem_swizzle: cutlass.Constexpr = tma_b.swizzle.to(prims.Tcgen05SmemSwizzle)
    a_smem_swizzle: cutlass.Constexpr = tma_a.swizzle.to(prims.Tcgen05SmemSwizzle)
    idesc = prims.Tcgen05MxInstrDesc.build(
        a_dtype=cutlass.Float8E4M3FN,
        b_dtype=cutlass.Float8E4M3FN,
        scale_format=int(prims.MxScaleFormat.E8M0),
        n_dim=_N_TILE,
        m_dim=_M_CLUSTER,
        a_major=0,
        b_major=0 if B_KMAJOR else 1,
    )

    if warp_idx == 0:
        if prims.elect_sync():
            for s in cutlass.range_constexpr(NUM_STAGE):
                prims.mbarrier_init(full_mbar.subview(s), 1)
                prims.mbarrier_init(empty_mbar.subview(s), 1)
            for s in cutlass.range_constexpr(2):
                prims.mbarrier_init(acc_full_mbar.subview(s), 1)
                prims.mbarrier_init(acc_empty_mbar.subview(s), 2)
            for s in cutlass.range_constexpr(_SCHED_STAGES):
                prims.mbarrier_init(sched_full.subview(s), 1)
                prims.mbarrier_init(sched_empty.subview(s), _SCHED_CONSUMERS)
            prims.mbarrier_init(clc_full.data_ptr(), 1)
    prims.fence_mbarrier_init()
    prims.barrier_cluster_arrive_relaxed()
    prims.barrier_cluster_wait()

    if warp_idx == _MMA_WARP:
        prims.tcgen05_alloc(tmem_ptr_i32, _TMEM_COLS, group="cta_2")
        prims.tcgen05_relinquish_alloc_permit(group="cta_2")
    prims.barrier_cta_sync(0)
    tmem_raw = tmem_ptr_i32.load()
    base_col = tmem_raw & 0xFFFF
    base_row = tmem_raw >> 16

    # ------------------------------------------------------------------
    # TMA warp. The leader's elected lane also runs the tile scheduler: its first tile is its
    # own cluster's; each next one is the cluster a try_cancel took (issued one tile ahead), or
    # -1 when the cancel failed. It writes the tile id into the scheduler ring of both CTAs,
    # arriving on both CTAs' sched_full. The peer's TMA warp reads it.
    # ------------------------------------------------------------------
    if warp_idx == _TMA_WARP:
        mcast_mask = cutlass.Int16(1) << cutlass.Int16(cta_rank)
        tma_bytes = (
            tma_a.global_tx_bytes()
            + tma_b.global_tx_bytes()
            + tma_sfa.global_tx_bytes()
            + tma_sfb.global_tx_bytes()
        ) * 2
        if prims.elect_sync():
            t = cutlass.Int32(0)
            it = cutlass.Int32(0)
            more = cutlass.Int32(1)
            while more != 0:
                slot = t % _SCHED_STAGES
                sphase = (t // _SCHED_STAGES) % 2
                if is_leader:
                    if t >= _SCHED_STAGES:
                        _wait(sched_empty.subview(slot), 1 - sphase)
                    tile = cutlass.Int32(-1)
                    if t == 0:
                        tile = cute.arch.block_idx()[0] // 2
                    else:
                        _wait(clc_full.data_ptr(), (t - 1) % 2)
                        resp = prims.load_ext(clc_resp.data_ptr(), dtype=cutlass.Int128)
                        taken = prims.clusterlaunchcontrol_query_cancel(
                            prims.ClusterLaunchControlQueryType.IS_CANCELED, resp
                        )
                        first_cta = prims.clusterlaunchcontrol_query_cancel(
                            prims.ClusterLaunchControlQueryType.GET_FIRST_CTA_ID_X, resp
                        )
                        # The response is read; the next try_cancel may overwrite it.
                        prims.fence_proxy(
                            prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta
                        )
                        if cutlass.Int32(taken) != 0:
                            tile = cutlass.Int32(first_cta) // 2
                    if tile >= 0:
                        # Take the next tile while this one runs.
                        prims.mbarrier_arrive_expect_tx(clc_full.data_ptr(), 16)
                        prims.clusterlaunchcontrol_try_cancel(
                            smem_address=clc_resp.data_ptr().llvm_ptr,
                            mbarrier=clc_full.data_ptr().llvm_ptr,
                        )
                    for peer in cutlass.range_constexpr(2):
                        _st_cluster(prims.mapa(sched_tile.data_ptr() + slot, peer).toint(), tile)
                        prims.mbarrier_arrive(
                            prims.mapa(sched_full.subview(slot), peer),
                            count=1,
                            scope=prims.MemScope.CLUSTER,
                        )
                _wait(sched_full.subview(slot), sphase)
                tile = (sched_tile.data_ptr() + slot).load()
                if not is_leader:
                    prims.mbarrier_arrive(
                        prims.mapa(sched_empty.subview(slot), 0),
                        count=1,
                        scope=prims.MemScope.CLUSTER,
                    )
                if tile < 0:
                    more = cutlass.Int32(0)
                else:
                    tile_m, tile_n = _tile_coords(tile, rest_m, rest_n)
                    coord_m = tile_m * _M_CLUSTER + cta_rank * _M_CTA
                    coord_n = tile_n * _N_TILE + cta_rank * _N_CTA
                    coord_m_sf = coord_m // 128
                    coord_n_sf = tile_n * _N_TILE // 128
                    for k_step in cutlass.range(k_steps):
                        stage = it % NUM_STAGE
                        if it >= NUM_STAGE:
                            _wait(empty_mbar.subview(stage), ((it // NUM_STAGE) - 1) % 2)
                        if is_leader:
                            prims.mbarrier_arrive_expect_tx(full_mbar.subview(stage), tma_bytes)
                        coord_k = k_step * _K_TILE
                        prims.cp_async_bulk_tensor_shared_cluster_global(
                            smem_a.subview(stage * _TILE_A),
                            tma_a.get_ptr(),
                            (coord_k, coord_m),
                            full_mbar.subview(stage),
                            [],
                            multicast_mask=mcast_mask,
                            group=prims.CTAGroup.CTA_2,
                        )
                        if cutlass.const_expr(B_KMAJOR):
                            b_coord = (coord_k, coord_n)
                        else:
                            b_coord = (coord_n, coord_k)
                        prims.cp_async_bulk_tensor_shared_cluster_global(
                            smem_b.subview(stage * _TILE_B),
                            tma_b.get_ptr(),
                            b_coord,
                            full_mbar.subview(stage),
                            [],
                            multicast_mask=mcast_mask,
                            group=prims.CTAGroup.CTA_2,
                        )
                        prims.cp_async_bulk_tensor_shared_cluster_global(
                            smem_sfa.subview(stage * _SFA_BYTES),
                            tma_sfa.get_ptr(),
                            (0, k_step, coord_m_sf),
                            full_mbar.subview(stage),
                            [],
                            multicast_mask=mcast_mask,
                            group=prims.CTAGroup.CTA_2,
                        )
                        prims.cp_async_bulk_tensor_shared_cluster_global(
                            smem_sfb.subview(stage * _SFB_BYTES),
                            tma_sfb.get_ptr(),
                            (0, k_step, coord_n_sf),
                            full_mbar.subview(stage),
                            [],
                            multicast_mask=mcast_mask,
                            group=prims.CTAGroup.CTA_2,
                        )
                        it = it + 1
                    t = t + 1

    # ------------------------------------------------------------------
    # MMA warp (leader only): block-scaled 2-CTA MMA into accumulator t % 2 (TMEM base column
    # 0 or 224). Tile t waits for the epilogue of tile t - 1 (both CTAs) to release the
    # columns the two accumulators share.
    # ------------------------------------------------------------------
    if warp_idx == _MMA_WARP:
        if is_leader:
            sfa_tmem = prims.make_tmem_ptr(
                (base_row << 16) | (base_col + _SFA_TMEM_COL), cutlass.Int32
            )
            sfb_tmem = prims.make_tmem_ptr(
                (base_row << 16) | (base_col + _SFB_TMEM_COL), cutlass.Int32
            )
            sf_s2t_shape, sf_s2t_multicast = prims.S2TCopyMode.S2T_32x128b_WARPX4
            if prims.elect_sync():
                t = cutlass.Int32(0)
                it = cutlass.Int32(0)
                more = cutlass.Int32(1)
                while more != 0:
                    slot = t % _SCHED_STAGES
                    _wait(sched_full.subview(slot), (t // _SCHED_STAGES) % 2)
                    tile = (sched_tile.data_ptr() + slot).load()
                    prims.mbarrier_arrive(sched_empty.subview(slot), count=1)
                    if tile < 0:
                        more = cutlass.Int32(0)
                    else:
                        if t != 0:
                            _wait(acc_empty_mbar.subview((t - 1) % 2), ((t - 1) // 2) % 2)
                        acc_tmem = prims.make_tmem_ptr(
                            (base_row << 16) | (base_col + (t % 2) * _ACC_STAGE_OFF),
                            cutlass.Float32,
                        )
                        for k_step in cutlass.range(k_steps):
                            stage = it % NUM_STAGE
                            _wait(full_mbar.subview(stage), (it // NUM_STAGE) % 2)
                            desc_sfa = prims.Tcgen05SmemDesc.build(
                                smem_sfa.subview(stage * _SFA_BYTES),
                                leading_byte_offset=16,
                                stride_byte_offset=128,
                                layout=0,
                            )
                            prims.tcgen05_cp(
                                sf_s2t_shape,
                                sfa_tmem,
                                desc_sfa,
                                group=prims.CTAGroup.CTA_2,
                                multicast=sf_s2t_multicast,
                            )
                            desc_sfb = prims.Tcgen05SmemDesc.build(
                                smem_sfb.subview(stage * _SFB_BYTES),
                                leading_byte_offset=16,
                                stride_byte_offset=128,
                                layout=0,
                            )
                            for na in cutlass.range_constexpr(_N_TILE // 128):
                                prims.tcgen05_cp(
                                    sf_s2t_shape,
                                    prims.make_tmem_ptr(
                                        (base_row << 16)
                                        | (base_col + _SFB_TMEM_COL + na * _SF_ATOM_COLS),
                                        cutlass.Int32,
                                    ),
                                    desc_sfb + 32 * na,
                                    group=prims.CTAGroup.CTA_2,
                                    multicast=sf_s2t_multicast,
                                )
                            desc_a = prims.Tcgen05SmemDesc.build(
                                smem_a.subview(stage * _TILE_A),
                                leading_byte_offset=16,
                                stride_byte_offset=8 * _K_TILE,
                                layout=a_smem_swizzle,
                            )
                            if cutlass.const_expr(B_KMAJOR):
                                desc_b = prims.Tcgen05SmemDesc.build(
                                    smem_b.subview(stage * _TILE_B),
                                    leading_byte_offset=16,
                                    stride_byte_offset=8 * _K_TILE,
                                    layout=b_smem_swizzle,
                                )
                            else:
                                desc_b = prims.Tcgen05SmemDesc.build(
                                    smem_b.subview(stage * _TILE_B),
                                    leading_byte_offset=_B_MN_LBO,
                                    stride_byte_offset=_B_MN_SBO,
                                    layout=b_smem_swizzle,
                                )
                            for kblock in cutlass.range_constexpr(_KBLOCKS):
                                if cutlass.const_expr(B_KMAJOR):
                                    desc_b_k = desc_b.advance_start_address(kblock * _SF_VEC)
                                else:
                                    desc_b_k = desc_b.advance_start_address(kblock * _B_MN_K_STEP)
                                prims.tcgen05_mma_block_scale(
                                    prims.MMABlockScaleKind.MXF8F6F4,
                                    prims.CTAGroup.CTA_2,
                                    acc_tmem,
                                    desc_a.advance_start_address(kblock * _SF_VEC),
                                    desc_b_k,
                                    idesc.set_sf_ids(a_sf_id=kblock, b_sf_id=kblock),
                                    (k_step != 0) or (kblock != 0),
                                    sfa_tmem,
                                    sfb_tmem,
                                )
                            prims.tcgen05_commit(
                                empty_mbar.subview(stage),
                                multicast_mask=cutlass.Int16(3),
                                group=prims.CTAGroup.CTA_2,
                            )
                            it = it + 1
                        prims.tcgen05_commit(
                            acc_full_mbar.subview(t % 2),
                            multicast_mask=cutlass.Int16(3),
                            group=prims.CTAGroup.CTA_2,
                        )
                        t = t + 1

    # ------------------------------------------------------------------
    # Epilogue warps 0-3 of both CTAs: each CTA drains its 128 rows x 256 columns in 8
    # subtiles of 128 x 32 (thread = row, 32 fp32 columns per tcgen05.ld), the shared
    # subtile first so the accumulator is released early.
    # ------------------------------------------------------------------
    if warp_idx < 4:
        crow = warp_idx * 32 + lane
        warp_row = base_row + warp_idx * 32
        qrcp = _F32(_E4M3_MAX_RCP)
        hp = h.iterator.raw_ptr()
        qrp = qr.iterator.raw_ptr()
        qcp = qc.iterator.raw_ptr()
        qrsp = qrs.iterator.raw_ptr()
        qcsp = qcs.iterator.raw_ptr()
        n4 = N // 4
        if cutlass.const_expr(not BWD):
            _epi_tile = sm100_utils.compute_epilogue_tile_shape(
                (_M_CTA, _N_TILE, _K_TILE),
                True,
                cutlass.tensor_utils.LayoutEnum.ROW_MAJOR,
                cutlass.BFloat16,
            )
            _c_epi_layout = sm100_utils.make_smem_layout_epi(
                cutlass.BFloat16, cutlass.tensor_utils.LayoutEnum.ROW_MAJOR, _epi_tile, NUM_C_STAGE
            )
            c_smem_ptr = cute.make_ptr(
                cutlass.BFloat16,
                smem_c.data_ptr(),
                cutlass.AddressSpace.smem,
                assumed_align=1024,
                swizzle_=_c_epi_layout.inner,
            )
            sC = cute.make_tensor(c_smem_ptr, _c_epi_layout.outer)

        t = cutlass.Int32(0)
        more = cutlass.Int32(1)
        c_iter = cutlass.Int32(0)
        while more != 0:
            slot = t % _SCHED_STAGES
            _wait(sched_full.subview(slot), (t // _SCHED_STAGES) % 2)
            tile = (sched_tile.data_ptr() + slot).load()
            cute.arch.sync_warp()
            if lane == 0:
                prims.mbarrier_arrive(
                    prims.mapa(sched_empty.subview(slot), 0), count=1, scope=prims.MemScope.CLUSTER
                )
            if tile < 0:
                more = cutlass.Int32(0)
            else:
                tile_m, tile_n = _tile_coords(tile, rest_m, rest_n)
                row = tile_m * _M_CLUSTER + cta_rank * _M_CTA + crow
                coord_n = tile_n * _N_TILE
                mblk = (tile_m * _M_CLUSTER + cta_rank * _M_CTA) // 32 + warp_idx
                acc_phase = t % 2
                _wait(acc_full_mbar.subview(acc_phase), (t // 2) % 2)
                acc_base_col = acc_phase * _ACC_STAGE_OFF
                rsw = cutlass.Int32(0)
                for sub in cutlass.range(_EPI_SUBTILES, unroll=1):
                    real_sub = acc_phase * sub + (1 - acc_phase) * (_EPI_SUBTILES - 1 - sub)
                    col0 = coord_n + real_sub * _EPI_N
                    if cutlass.const_expr(BWD):
                        # h[row, col0 : col0 + 32]: issued before the TMEM read lands.
                        hrow = hp + cutlass.Int64(row) * cutlass.Int64(N) + col0
                        hw = [
                            (hrow + 8 * q).load(count=8, alignment=16).to(cutlass.Float32)
                            for q in range(4)
                        ]
                    c_vec = prims.tcgen05_ld(
                        prims.Tcgen05LdStShape.SHAPE_32X32B,
                        prims.make_tmem_ptr(
                            (warp_row << 16) | (base_col + acc_base_col + real_sub * _EPI_N),
                            cutlass.Float32,
                        ),
                        num=32,
                    )
                    prims.tcgen05_wait("load")
                    if sub == 0:
                        # Release the shared subtile's columns to the next tile's MMA.
                        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                        prims.barrier_cta_sync(_EPI_BAR_ID, thread_count=_EPI_THREADS)
                        if warp_idx == 0:
                            if lane == 0:
                                prims.mbarrier_arrive(
                                    prims.mapa(acc_empty_mbar.subview(acc_phase), 0),
                                    count=1,
                                    scope=prims.MemScope.CLUSTER,
                                )
                    ssa = cute.TensorSSA(c_vec, (32,), cutlass.Float32)
                    gb = ssa.to(cutlass.BFloat16)
                    if cutlass.const_expr(not BWD):
                        c_buffer = c_iter % NUM_C_STAGE
                        sC[(crow, (None, 0), c_buffer)].store(gb)
                        prims.fence_proxy(
                            prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta
                        )
                        prims.barrier_cta_sync(_EPI_BAR_ID, thread_count=_EPI_THREADS)
                        if warp_idx == 0:
                            if prims.elect_sync():
                                prims.cp_async_bulk_tensor_global_shared_cta(
                                    tma_c.get_ptr(),
                                    smem_c.subview(c_buffer * _C_STAGE_ELTS),
                                    [col0, tile_m * _M_CLUSTER + cta_rank * _M_CTA],
                                )
                                prims.cp_async_bulk_commit_group()
                                prims.cp_async_bulk_wait_group(NUM_C_STAGE - 1)
                    gf = gb.to(cutlass.Float32)
                    v = []
                    for e in cutlass.range_constexpr(32):
                        if cutlass.const_expr(BWD):
                            hv = hw[e // 8][e % 8]
                            tv = cute.math.tanh(cute.arch.fmax(hv, _F32(0.0)) * inv_clamp_scale)
                            cv = clamp_scale * tv
                            v.append(
                                _bf16_round(((_F32(1.0) - tv * tv) * (_F32(2.0) * cv)) * gf[e])
                            )
                        else:
                            tv = cute.math.tanh(cute.arch.fmax(gf[e], _F32(0.0)) * inv_clamp_scale)
                            cv = clamp_scale * tv
                            v.append(_bf16_round(cv * cv))
                    # Rowwise: this thread's 32 values are one block.
                    am = cute.math.absf(v[0])
                    for e in cutlass.range_constexpr(1, 32):
                        am = cute.arch.fmax(am, cute.math.absf(v[e]))
                    se = _ue8m0_rp(am * qrcp)
                    sinv = _exp2_rcp(se)
                    rw = [
                        _e4m3x4(
                            v[4 * q] * sinv + _F32(0.0),
                            v[4 * q + 1] * sinv + _F32(0.0),
                            v[4 * q + 2] * sinv + _F32(0.0),
                            v[4 * q + 3] * sinv + _F32(0.0),
                        )
                        for q in range(8)
                    ]
                    qoff = (cutlass.Int64(row) * cutlass.Int64(N) + col0) // 4
                    for half in cutlass.range_constexpr(2):
                        (qrp + qoff + 4 * half).nvvm_store_ext(
                            cutlass.Vector.from_elements(
                                tuple(rw[4 * half + q] for q in range(4)), cutlass.Int32
                            )
                        )
                    rsw = rsw | (se << ((real_sub % 4) * 8))
                    if sub % 4 == 3:
                        jb = (coord_n + (real_sub // 4) * 128) // 32
                        if cutlass.const_expr(SWZ):
                            roff = cutlass.Int64(_swizzled(row, jb, N // 128))
                        else:
                            roff = cutlass.Int64(row) * cutlass.Int64(N // 32) + jb
                        cutlass.inttoptr((qrsp + roff).toint(), 1, cutlass.Int32).nvvm_store_ext(
                            rsw
                        )
                        rsw = cutlass.Int32(0)
                    # Columnwise: column e's block is the warp's 32 rows.
                    # Transpose-reduce: after 31 shuffles lane l holds column l's amax.
                    red = [cute.math.absf(v[e]) for e in range(32)]
                    for o in [16, 8, 4, 2, 1]:
                        half = len(red) // 2
                        upper = lane & o
                        nred = []
                        for i in cutlass.range_constexpr(half):
                            keep = _selp(upper, red[i + half], red[i])
                            send = _selp(upper, red[i], red[i + half])
                            nred.append(cute.arch.fmax(keep, cute.arch.shuffle_sync_bfly(send, o)))
                        red = nred
                    cs = _ue8m0_rp(red[0] * qrcp)
                    cinv = _exp2_rcp(cs)
                    cw = []
                    for q in cutlass.range_constexpr(8):
                        sc = [
                            v[e] * cute.arch.shuffle_sync(cinv, e) + _F32(0.0)
                            for e in range(4 * q, 4 * q + 4)
                        ]
                        cw.append(_e4m3x4(sc[0], sc[1], sc[2], sc[3]))
                    for half in cutlass.range_constexpr(2):
                        (qcp + qoff + 4 * half).nvvm_store_ext(
                            cutlass.Vector.from_elements(
                                tuple(cw[4 * half + q] for q in range(4)), cutlass.Int32
                            )
                        )
                    if cutlass.const_expr(SWZ):
                        coff = cutlass.Int64(_swizzled(col0 + lane, mblk, M // 128))
                    else:
                        coff = cutlass.Int64(mblk) * cutlass.Int64(N) + col0 + lane
                    (qcsp + coff).store(qcsp._dtype(cs))
                    if cutlass.const_expr(not BWD):
                        c_iter = c_iter + 1
                        prims.barrier_cta_sync(_EPI_BAR_ID, thread_count=_EPI_THREADS)
                t = t + 1

        if cutlass.const_expr(not BWD):
            prims.barrier_cta_sync(_EPI_BAR_ID, thread_count=_EPI_THREADS)
            if warp_idx == 0:
                if prims.elect_sync():
                    prims.cp_async_bulk_wait_group(0)

    prims.barrier_cluster_arrive_relaxed()
    prims.barrier_cluster_wait()
    if warp_idx == _MMA_WARP:
        if prims.elect_sync():
            prims.tcgen05_dealloc(
                cutlass.inttoptr(tmem_raw, 6, cutlass.Int8), _TMEM_COLS, group="cta_2"
            )


@cute.jit
def _host(
    a: cute.Tensor,  # [M, K] e4m3, K-contiguous
    b: cute.Tensor,  # [N, K] (B_KMAJOR) or [K, N] e4m3
    sfa: cute.Tensor,  # [M/128, K/128, 512] E8M0, GEMM-swizzled
    sfb: cute.Tensor,  # [N/128, K/128, 512] E8M0, GEMM-swizzled
    h: cute.Tensor,  # [M, N] bf16 (fc1_fwd: written; fc2_dgrad: read)
    qr: cute.Tensor,
    qrs: cute.Tensor,
    qc: cute.Tensor,
    qcs: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    clamp_scale: cutlass.Float32,
    inv_clamp_scale: cutlass.Float32,
    num_ctas: cutlass.Int32,
    stream,
    B_KMAJOR: cutlass.Constexpr,
    BWD: cutlass.Constexpr,
    SWZ: cutlass.Constexpr,
    NUM_STAGE: cutlass.Constexpr,
    NUM_C_STAGE: cutlass.Constexpr,
) -> None:
    k_steps = K // _K_TILE
    tma_a = cuda.create_tensor_map_tiled_from_view(
        cute.make_tensor(a.iterator, cute.make_layout((M, K), stride=(K, 1))),
        box_dims=(_M_CTA, _K_TILE),
        stride_order=(1, 0),
        swizzle=cuda.TensorMapSwizzle.s128b,
    )
    if cutlass.const_expr(B_KMAJOR):
        tma_b = cuda.create_tensor_map_tiled_from_view(
            cute.make_tensor(b.iterator, cute.make_layout((N, K), stride=(K, 1))),
            box_dims=(_N_CTA, _K_TILE),
            stride_order=(1, 0),
            swizzle=cuda.TensorMapSwizzle.s128b,
        )
    else:
        tma_b = cuda.create_tensor_map_tiled(
            global_address=b.iterator.toint(),
            dtype=b.element_type,
            global_dims=[N, K],
            global_strides=[N // 16],
            box_dims=[_N_CTA, _K_TILE],
            swizzle=cuda.TensorMapSwizzle.s128b,
        )
    sf_u16 = 256
    sfa_view = cute.make_tensor(
        sfa.iterator,
        cute.make_layout(
            (sf_u16 * 2, k_steps, M // 128), stride=(1, sf_u16 * 2, sf_u16 * 2 * k_steps)
        ),
    )
    sfb_view = cute.make_tensor(
        sfb.iterator,
        cute.make_layout(
            (sf_u16 * 2, k_steps, N // 128), stride=(1, sf_u16 * 2, sf_u16 * 2 * k_steps)
        ),
    )
    tma_sfa = cuda.create_tensor_map_tiled_from_view(
        cute.recast_tensor(sfa_view, cutlass.Uint16),
        box_dims=(sf_u16, 1, 1),
        stride_order=(0, 1, 2),
        swizzle=cuda.TensorMapSwizzle.none,
    )
    tma_sfb = cuda.create_tensor_map_tiled_from_view(
        cute.recast_tensor(sfb_view, cutlass.Uint16),
        box_dims=(sf_u16, 1, 2),
        stride_order=(0, 1, 2),
        swizzle=cuda.TensorMapSwizzle.none,
    )
    tma_c = cuda.create_tensor_map_tiled_from_view(
        cute.make_tensor(h.iterator, cute.make_layout((M, N), stride=(N, 1))),
        box_dims=(_M_CTA, _EPI_N),
        stride_order=(1, 0),
        swizzle=cuda.TensorMapSwizzle.s64b,
    )
    _kernel(
        tma_a,
        tma_b,
        tma_sfa,
        tma_sfb,
        tma_c,
        h,
        qr,
        qrs,
        qc,
        qcs,
        M,
        N,
        K,
        clamp_scale,
        inv_clamp_scale,
        B_KMAJOR,
        BWD,
        SWZ,
        NUM_STAGE,
        NUM_C_STAGE,
    ).launch(grid=(num_ctas, 1, 1), block=(_THREADS, 1, 1), cluster=(2, 1, 1), stream=stream)


CONFIG = {
    # (A/B SMEM stages, bf16 C staging stages)
    "fwd": (6, 3),
    "bwd": (6, 1),
}


@lru_cache(maxsize=None)
def _compile(b_kmajor: bool, bwd: bool, swz: bool) -> Callable:
    m = cute.sym_int32(divisibility=_M_CLUSTER)
    n = cute.sym_int32(divisibility=_N_TILE)
    k = cute.sym_int32(divisibility=_K_TILE)
    e4 = cutlass.Float8E4M3FN
    fake_a = make_fake_compact_tensor(e4, (m, k), stride_order=(1, 0), assumed_align=16)
    if b_kmajor:
        fake_b = make_fake_compact_tensor(e4, (n, k), stride_order=(1, 0), assumed_align=16)
    else:
        fake_b = make_fake_compact_tensor(e4, (k, n), stride_order=(1, 0), assumed_align=16)

    def flat(dtype, align=16):
        return make_fake_compact_tensor(dtype, (cute.sym_int32(),), assumed_align=align)

    stages, c_stages = CONFIG["bwd" if bwd else "fwd"]
    fn = cute.compile(
        _host,
        fake_a,
        fake_b,
        flat(cutlass.Float8E8M0FNU),
        flat(cutlass.Float8E8M0FNU),
        make_fake_compact_tensor(cutlass.BFloat16, (m, n), stride_order=(1, 0), assumed_align=16),
        flat(cutlass.Int32),
        flat(cutlass.Uint8, 4),
        flat(cutlass.Int32),
        flat(cutlass.Uint8, 4),
        cutlass.Int32(256),
        cutlass.Int32(256),
        cutlass.Int32(128),
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        cutlass.Int32(2),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        b_kmajor,
        bwd,
        swz,
        stages,
        c_stages,
        options="--enable-tvm-ffi",
    )
    # The compiler handles exceptions internally; their tracebacks form cycles with frames
    # whose f_back chain reaches the caller's (a training step's tensors and autograd graph).
    # Under --manual-gc those would live until the next collection, so collect them now.
    gc.collect()
    return fn


def supports(m: int, n: int, k: int) -> bool:
    """Whether the kernels cover an ``[m, k] x [k, n]`` problem."""
    return m % _M_CLUSTER == 0 and n % _N_TILE == 0 and k % _K_TILE == 0 and m > 0


def _launch(a, sfa, b, sfb, h, qr, qrs, qc, qcs, clamp_scale, swizzled, b_kmajor, bwd):
    m, k = a.shape
    n = b.shape[0] if b_kmajor else b.shape[1]
    if not supports(m, n, k):
        raise ValueError(f"srelu_mxfp8_gemm: unsupported shape M={m} N={n} K={k}")
    s = float(clamp_scale)
    if s <= 0 or 2.0 ** round(math.log2(s)) != s:
        raise ValueError(f"srelu_mxfp8_gemm: clamp scale {s} is not a power of two")
    n_tiles = (m // _M_CLUSTER) * (n // _N_TILE)
    num_ctas = 2 * n_tiles  # one 2-CTA cluster per tile; CLC hands the rest out
    e4 = torch.float8_e4m3fn
    e8 = torch.float8_e8m0fnu
    _compile(bool(b_kmajor), bool(bwd), bool(swizzled))(
        a.view(e4),
        b.view(e4),
        sfa.reshape(-1).view(e8),
        sfb.reshape(-1).view(e8),
        h,
        qr.view(torch.int32).reshape(-1),
        qrs.reshape(-1).view(torch.uint8),
        qc.view(torch.int32).reshape(-1),
        qcs.reshape(-1).view(torch.uint8),
        m,
        n,
        k,
        s,
        1.0 / s,
        num_ctas,
    )


def _fc1_fwd_cuda(x, sfx, w, sfw, clamp_scale, swizzled, h, qr, qrs, qc, qcs) -> None:
    """``h = bf16(x @ w^T)``; ``a = clamped_squared_relu(h)`` as MXFP8 (qr/qrs, qc/qcs).

    x ``[M, K]`` / w ``[N, K]`` e4m3 (uint8 storage) with GEMM-swizzled E8M0 scales."""
    _launch(x, sfx, w, sfw, h, qr, qrs, qc, qcs, clamp_scale, swizzled, True, False)


def _fc2_dgrad_cuda(dy, sfdy, w_col, sfw_col, h, clamp_scale, swizzled, qr, qrs, qc, qcs):
    """``dh = clamped_squared_relu_back(bf16(dy @ w), h)`` as MXFP8 (qr/qrs, qc/qcs).

    dy ``[M, K]`` e4m3, w_col ``[K, N]`` e4m3 (w's columnwise data), GEMM-swizzled scales;
    h ``[M, N]`` bf16."""
    _launch(dy, sfdy, w_col, sfw_col, h, qr, qrs, qc, qcs, clamp_scale, swizzled, False, True)


def _noop(*args) -> None:
    return None


_LIB = torch.library.Library("megatron_squared_relu_gemm", "DEF")
_LIB.define(
    "fc1_fwd(Tensor x, Tensor sfx, Tensor w, Tensor sfw, float clamp_scale, bool swizzled, "
    "Tensor(a!) h, Tensor(b!) qr, Tensor(c!) qrs, Tensor(d!) qc, Tensor(e!) qcs) -> ()"
)
_LIB.define(
    "fc2_dgrad(Tensor dy, Tensor sfdy, Tensor w_col, Tensor sfw_col, Tensor h, "
    "float clamp_scale, bool swizzled, Tensor(a!) qr, Tensor(b!) qrs, Tensor(c!) qc, "
    "Tensor(d!) qcs) -> ()"
)
_LIB.impl("fc1_fwd", _fc1_fwd_cuda, "CUDA")
_LIB.impl("fc1_fwd", _noop, "Meta")
_LIB.impl("fc2_dgrad", _fc2_dgrad_cuda, "CUDA")
_LIB.impl("fc2_dgrad", _noop, "Meta")
fc1_fwd = torch.ops.megatron_squared_relu_gemm.fc1_fwd
fc2_dgrad = torch.ops.megatron_squared_relu_gemm.fc2_dgrad
