# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# This kernel is derived from cuDNN, NVIDIA Corporation.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from nvidia-cudnn-frontend 1.32.0, kda_bprop_summary_f16.py.
# https://pypi.org/project/nvidia-cudnn-frontend/1.32.0/ (Apache-2.0)
# Split the gate prefix scan from Q/K preparation for the CP boundary.

"""Reverse KDA state propagation for 128-channel BF16 CP boundaries.

The stock summary leaves warps 8-11 idle. Here they build the in-place
gate prefix concurrently with Q/K normalization in warps 0-3. A separate
barrier per raw slot hands the result to the projection group. Other
warps, including the recurrent dState update, come from cuDNN Frontend.
"""

import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm
from cudnn.linear_attention.frost.kernel.kda_bprop_summary_f16 import (
    L2_NORM_EPS,
    LOG2_E,
    TENSOR_MAP_QWORDS,
    MBarrier,
    PipelineState,
    Producer,
    SmemTile,
    compute1_warp_group,
    decode_work_item,
    epilogue_warp,
    ffma2,
    fmul2,
    fp32_to_fp16,
    gate_scale,
    make_bars,
    opaque_f32_zero,
    register_mma_warp,
    scheduler_next_tile,
    swizzle_xor_128b,
    tcgen05_mma_warp,
    tmaldg_warp,
)


@cute.jit
def gate_group(
    cfg,
    bidx,
    mWorkItems,
    lane_idx,
    warp_idx,
    mA_log,
    mDt_bias,
    sGate_raw,
    sGate_load_ptr,
    sDecay_scale_raw,
    gate_ready,
    bars,
) -> None:
    """Warps 8-11. Process just the CTA's single work item."""
    gate_warp = warp_idx - 8
    channel_dim = gate_warp * 32 + lane_idx
    # By construction, each CTA gets one private work item. Only the original
    # scheduler participants consume the end-of-stream ticket.
    _, head_idx, _, _, batch_seqlen, _, write_start, _, _, compute_end = decode_work_item(
        cfg, bidx, mWorkItems
    )
    num_compute_chunks = compute_end - write_start
    gate_gain = cute.math.exp2(mA_log[head_idx].to(cutlass.Float32) * LOG2_E, fastmath=True)
    gate_bias = mDt_bias[head_idx, channel_dim].to(cutlass.Float32)
    for rev_idx in cutlass.range(num_compute_chunks, unroll=1):
        chunk_idx = compute_end - cutlass.Int32(1) - rev_idx
        chunk_serial = rev_idx
        decay_stage = chunk_serial % cfg.smem_decay_stages
        raw_stage = chunk_serial % cfg.smem_raw_stages
        sGate_ptr = sGate_load_ptr + raw_stage * cfg.gate_stage_elems
        sGate_exchange_ptr = sGate_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
        sDecay_scale_ptr = sDecay_scale_raw.data_ptr() + decay_stage * cfg.d_k

        bars.mb_raw_ready[raw_stage].wait((chunk_serial // cfg.smem_raw_stages) % 2)
        # ---- Gate prefix scan: cumulative log-gate per key channel ---------------
        f32_segment = channel_dim // 32
        f32_segment_dim = channel_dim - f32_segment * 32
        raw_segment = channel_dim // 64
        raw_seg_base = raw_segment * (cfg.b_t * 64)
        raw_col = channel_dim - raw_segment * 64
        gate_raw = cutlass.Array(cutlass.Float32, cfg.b_t, alignment=16)
        prefix_acc = cutlass.Float32(0.0)
        exp_g_last = cutlass.Float32(0.0)
        for row_pair in cutlass.range_constexpr(cfg.b_t // 2):
            row0 = row_pair * 2
            row1 = row0 + 1
            raw_idx0 = raw_seg_base + swizzle_xor_128b(row0, row0 * 64 + raw_col, elem_bytes=2)
            raw_idx1 = raw_seg_base + swizzle_xor_128b(row1, row1 * 64 + raw_col, elem_bytes=2)
            gate0 = (sGate_ptr + raw_idx0).load().to(cutlass.Float32)
            gate1 = (sGate_ptr + raw_idx1).load().to(cutlass.Float32)
            token_idx0 = chunk_idx * cutlass.Int32(cfg.b_t) + row0
            token_idx1 = chunk_idx * cutlass.Int32(cfg.b_t) + row1
            if token_idx0 < batch_seqlen:
                gate0 = gate_scale(cfg, gate_gain * (gate0 + gate_bias))
            else:
                gate0 = cutlass.Float32(0.0)
            if token_idx1 < batch_seqlen:
                gate1 = gate_scale(cfg, gate_gain * (gate1 + gate_bias))
            else:
                gate1 = cutlass.Float32(0.0)
            gate_raw[row0] = gate0
            gate_raw[row1] = gate1

        # sGate_ptr and sGate_exchange_ptr alias.  Finish every lane's
        # input loads before any lane writes the in-place swizzled prefix.
        nvvm.barrier_cta_sync(cfg.cg0_sync_barrier_id, thread_count=cfg.cg0_threads)
        for row_pair in cutlass.range_constexpr(cfg.b_t // 2):
            row0 = row_pair * 2
            row1 = row0 + 1
            prefix_idx0 = (
                f32_segment * (cfg.b_t * 32)
                + row0 * 32
                + swizzle_xor_128b(row0 ^ f32_segment, f32_segment_dim, elem_bytes=4)
            )
            prefix_idx1 = (
                f32_segment * (cfg.b_t * 32)
                + row1 * 32
                + swizzle_xor_128b(row1 ^ f32_segment, f32_segment_dim, elem_bytes=4)
            )
            gate0 = gate_raw[row0]
            gate1 = gate_raw[row1]
            pair_vec = nvvm.add_packed_f32x2(
                cutlass.Vector.from_elements((prefix_acc, gate0), cutlass.Float32),
                cutlass.Vector.from_elements((gate0, gate1), cutlass.Float32),
                ftz=False,
                rnd="rn",
            )
            prefix0, row_pair_sum = cutlass.Float32(pair_vec[0]), cutlass.Float32(pair_vec[1])
            prefix1 = prefix_acc + row_pair_sum
            exp_g0 = cute.math.exp2(prefix0, fastmath=True)
            exp_g1 = cute.math.exp2(prefix1, fastmath=True)
            (sGate_exchange_ptr + prefix_idx0).store(exp_g0)
            (sGate_exchange_ptr + prefix_idx1).store(exp_g1)
            prefix_acc = prefix1
            exp_g_last = exp_g1

        # ---- decay-slot guard ----------------------------------------------------
        operand_done_phase = ((chunk_serial // cfg.smem_decay_stages) + 1) % 2
        bars.mb_decay_scale_done[decay_stage].wait(operand_done_phase)

        # ---- decay scale: exp2(g last) per key channel ---------------------------
        (sDecay_scale_ptr + channel_dim).store(exp_g_last)
        bars.mb_decay_scale_ready[decay_stage].arrive()

        gate_ready[raw_stage].arrive()


@cute.jit
def compute0_warp_group(
    cfg,
    total_tiles,
    bidx,
    mWorkItems,
    sScheduler,
    lane_idx,
    warp_idx,
    scale,
    mBeta,
    sBeta_raw,
    sK_inv_raw,
    sGate_raw,
    sK_raw,
    sQ_raw,
    sK_decay_raw,
    sQ_decay_raw,
    gate_ready,
    bars,
) -> None:
    """Warps 0-3. Overlap Q/K normalization with the per-channel scan."""
    nvvm.setmaxregister(
        cfg.num_regs_compute_group_0,
        (
            nvvm.SetMaxRegisterAction.INCREASE
            if cfg.num_regs_compute_group_0 >= 65536 // cfg.threads_per_cta
            else nvvm.SetMaxRegisterAction.DECREASE
        ),
    )
    elect_one = nvvm.elect_sync()
    cg0_warp = warp_idx - cfg.compute_group_0_warp_ids[0]
    dk_halves = cutlass.const_expr(cfg.d_k // 64)
    chunk_serial_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        (
            batch_idx,
            head_idx,
            batch_start,
            batch_end,
            batch_seqlen,
            batch_num_chunks,
            write_start,
            write_end,
            compute_start,
            compute_end,
        ) = decode_work_item(cfg, tile_idx, mWorkItems)
        num_compute_chunks = compute_end - write_start
        for rev_idx in cutlass.range(num_compute_chunks, unroll=1):
            chunk_idx = compute_end - cutlass.Int32(1) - rev_idx
            chunk_serial = chunk_serial_base + rev_idx
            chunk_start = chunk_idx * cfg.b_t
            decay_stage = chunk_serial % cfg.smem_decay_stages
            raw_stage = chunk_serial % cfg.smem_raw_stages
            sQ_ptr = sQ_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
            sK_ptr = sK_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
            sGate_exchange_ptr = sGate_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
            sK_inv_ptr = sK_inv_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
            sK_decay_ptr = sK_decay_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t)
            sQ_decay_ptr = sQ_decay_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t)

            # ---- Beta scalars --------------------------------------------------------
            if cg0_warp == 0:
                beta_stage = chunk_serial % cfg.smem_beta_stages
                bars.mb_beta_done[beta_stage].wait(((chunk_serial // cfg.smem_beta_stages) + 1) % 2)
                if lane_idx < cfg.b_t:
                    token_idx = chunk_start + lane_idx
                    beta_value = cutlass.Float32(0.0)
                    if token_idx < batch_seqlen:
                        beta_value = mBeta[batch_start + token_idx, head_idx].to(cutlass.Float32)
                    sBeta_raw[beta_stage * cfg.b_t + lane_idx] = beta_value
                bars.mb_beta_ready[beta_stage].arrive()

            bars.mb_raw_ready[raw_stage].wait((chunk_serial // cfg.smem_raw_stages) % 2)

            row_group_start = cg0_warp * (cfg.b_t // len(cfg.compute_group_0_warp_ids))
            lane_row_group = lane_idx // 8
            lane_in_row_group = lane_idx - lane_row_group * 8
            decay_row = row_group_start + lane_row_group

            k_inv_pack = cutlass.Array(cutlass.Int32, dk_halves * 4, alignment=16)
            raw_q_regs = cutlass.Array(cutlass.Float32, dk_halves * 8, alignment=16)
            raw_k_regs = cutlass.Array(cutlass.Float32, dk_halves * 8, alignment=16)

            # ---- optional Q/K L2-norm ------------------------------------------------
            if cutlass.const_expr(cfg.l2norm):
                qk0_lo = opaque_f32_zero()
                qk0_hi = opaque_f32_zero()
                qk1_lo = opaque_f32_zero()
                qk1_hi = opaque_f32_zero()
            for dim_half in cutlass.range_constexpr(dk_halves):
                dim_base = dim_half * 64 + lane_in_row_group * 8
                reg_base = dim_half * 8
                f16_segment = dim_base // 64
                f16_segment_dim = dim_base - f16_segment * 64
                raw_f16_idx = (
                    f16_segment * (cfg.b_t * 64)
                    + decay_row * 64
                    + swizzle_xor_128b(decay_row, f16_segment_dim, elem_bytes=2)
                )
                raw_q_frag = (sQ_ptr + raw_f16_idx).load(count=8, alignment=16)
                raw_k_frag = (sK_ptr + raw_f16_idx).load(count=8, alignment=16)
                raw_q_frag_f32 = raw_q_frag.to(cutlass.Float32)
                raw_k_frag_f32 = raw_k_frag.to(cutlass.Float32)
                for dim_offset in cutlass.range_constexpr(8):
                    q_val = raw_q_frag_f32[dim_offset]
                    k_val = raw_k_frag_f32[dim_offset]
                    raw_q_regs[reg_base + dim_offset] = q_val
                    raw_k_regs[reg_base + dim_offset] = k_val
                    if cutlass.const_expr(cfg.l2norm):
                        if cutlass.const_expr(dim_offset % 2 == 0):
                            qk0_lo, qk0_hi = ffma2(q_val, k_val, q_val, k_val, qk0_lo, qk0_hi)
                        else:
                            qk1_lo, qk1_hi = ffma2(q_val, k_val, q_val, k_val, qk1_lo, qk1_hi)

            nvvm.fence_proxy("async.shared", space="cta")

            q_inv_norm = opaque_f32_zero() + cutlass.Float32(1.0)
            k_inv_norm = opaque_f32_zero() + cutlass.Float32(1.0)
            if cutlass.const_expr(cfg.l2norm):
                q_sum_sq = qk0_lo + qk1_lo
                k_sum_sq = qk0_hi + qk1_hi
                q_sum_sq = q_sum_sq + cutlass.Float32(
                    nvvm.shfl_sync(0xFFFFFFFF, q_sum_sq, 4, 31, kind=nvvm.Shfl.BFLY)
                )
                q_sum_sq = q_sum_sq + cutlass.Float32(
                    nvvm.shfl_sync(0xFFFFFFFF, q_sum_sq, 2, 31, kind=nvvm.Shfl.BFLY)
                )
                q_sum_sq = q_sum_sq + cutlass.Float32(
                    nvvm.shfl_sync(0xFFFFFFFF, q_sum_sq, 1, 31, kind=nvvm.Shfl.BFLY)
                )
                k_sum_sq = k_sum_sq + cutlass.Float32(
                    nvvm.shfl_sync(0xFFFFFFFF, k_sum_sq, 4, 31, kind=nvvm.Shfl.BFLY)
                )
                k_sum_sq = k_sum_sq + cutlass.Float32(
                    nvvm.shfl_sync(0xFFFFFFFF, k_sum_sq, 2, 31, kind=nvvm.Shfl.BFLY)
                )
                k_sum_sq = k_sum_sq + cutlass.Float32(
                    nvvm.shfl_sync(0xFFFFFFFF, k_sum_sq, 1, 31, kind=nvvm.Shfl.BFLY)
                )
                q_inv_norm = cute.math.rsqrt(q_sum_sq + cutlass.Float32(L2_NORM_EPS), fastmath=True)
                k_inv_norm = cute.math.rsqrt(k_sum_sq + cutlass.Float32(L2_NORM_EPS), fastmath=True)
            q_stage_norm = q_inv_norm * scale

            gate_ready[raw_stage].wait((chunk_serial // cfg.smem_raw_stages) % 2)
            operand_done_phase = ((chunk_serial // cfg.smem_decay_stages) + 1) % 2
            bars.mb_decay_done[decay_stage].wait(operand_done_phase)
            # ---- decay operands: exp2(+-g) applied per key channel -------------------
            exp_g_regs = cutlass.Array(cutlass.Float32, dk_halves * 8, alignment=16)
            for dim_half in cutlass.range_constexpr(dk_halves):
                dim_base = dim_half * 64 + lane_in_row_group * 8
                reg_base = dim_half * 8
                for f32_group in cutlass.range_constexpr(2):
                    f32_dim_base = dim_base + f32_group * 4
                    f32_segment = f32_dim_base // 32
                    f32_segment_dim = f32_dim_base - f32_segment * 32
                    g_prefix_idx = (
                        f32_segment * (cfg.b_t * 32)
                        + decay_row * 32
                        + swizzle_xor_128b(decay_row ^ f32_segment, f32_segment_dim, elem_bytes=4)
                    )
                    exp_g_frag = (sGate_exchange_ptr + g_prefix_idx).load(count=4, alignment=16)
                    f32_reg_base = reg_base + f32_group * 4
                    exp_g_regs[f32_reg_base] = exp_g_frag[0]
                    exp_g_regs[f32_reg_base + 1] = exp_g_frag[1]
                    exp_g_regs[f32_reg_base + 2] = exp_g_frag[2]
                    exp_g_regs[f32_reg_base + 3] = exp_g_frag[3]
            nvvm.fence_proxy("async.shared", space="cta")
            bars.mb_raw_done[raw_stage].arrive()

            for dim_half in cutlass.range_constexpr(dk_halves):
                dim_base = dim_half * 64 + lane_in_row_group * 8
                reg_base = dim_half * 8

                # ---- K decay + K inv operands: exp2(+g) * K, exp2(-g) * K ------------
                k_decay_pack = cutlass.Array(cutlass.Int32, 4, alignment=16)
                for pair_idx in cutlass.range_constexpr(4):
                    dim0 = pair_idx * 2
                    dim1 = dim0 + 1
                    raw_reg_idx0 = reg_base + dim0
                    raw_reg_idx1 = reg_base + dim1
                    k_value0, k_value1 = fmul2(
                        raw_k_regs[raw_reg_idx0], raw_k_regs[raw_reg_idx1], k_inv_norm, k_inv_norm
                    )
                    k_decay0, k_decay1 = fmul2(
                        k_value0, k_value1, exp_g_regs[raw_reg_idx0], exp_g_regs[raw_reg_idx1]
                    )
                    k_decay_pack[pair_idx] = fp32_to_fp16(k_decay0, k_decay1, dtype=cfg.io_dtype)
                    exp_neg_g0 = cute.math.rcp(exp_g_regs[raw_reg_idx0], approx=True, ftz=True)
                    exp_neg_g1 = cute.math.rcp(exp_g_regs[raw_reg_idx1], approx=True, ftz=True)
                    k_inv0, k_inv1 = fmul2(k_value0, k_value1, exp_neg_g0, exp_neg_g1)
                    k_inv_pack[dim_half * 4 + pair_idx] = fp32_to_fp16(
                        k_inv0, k_inv1, dtype=cfg.io_dtype
                    )

                k_inv_vec = cutlass.Vector.from_elements(
                    (
                        k_inv_pack[dim_half * 4],
                        k_inv_pack[dim_half * 4 + 1],
                        k_inv_pack[dim_half * 4 + 2],
                        k_inv_pack[dim_half * 4 + 3],
                    ),
                    cutlass.Int32,
                ).bitcast(cfg.io_dtype)
                k_decay_vec = cutlass.Vector.from_elements(
                    (k_decay_pack[0], k_decay_pack[1], k_decay_pack[2], k_decay_pack[3]),
                    cutlass.Int32,
                ).bitcast(cfg.io_dtype)
                f16_segment = dim_base // 64
                f16_segment_dim = dim_base - f16_segment * 64
                op_idx = (
                    f16_segment * (cfg.b_t * 64)
                    + decay_row * 64
                    + swizzle_xor_128b(decay_row, f16_segment_dim, elem_bytes=2)
                )
                (sK_inv_ptr + op_idx).store(k_inv_vec, alignment=16)
                (sK_decay_ptr + op_idx).store(k_decay_vec, alignment=16)
            nvvm.fence_proxy("async.shared", space="cta")
            bars.mb_k_decay_inv_ready[decay_stage].arrive()

            # ---- Q decay operand -----------------------------------------------------
            for dim_half in cutlass.range_constexpr(dk_halves):
                dim_base = dim_half * 64 + lane_in_row_group * 8
                reg_base = dim_half * 8
                q_decay_pack = cutlass.Array(cutlass.Int32, 4, alignment=16)
                for pair_idx in cutlass.range_constexpr(4):
                    dim0 = pair_idx * 2
                    dim1 = dim0 + 1
                    raw_reg_idx0 = reg_base + dim0
                    raw_reg_idx1 = reg_base + dim1
                    q_value0, q_value1 = fmul2(
                        raw_q_regs[raw_reg_idx0],
                        raw_q_regs[raw_reg_idx1],
                        q_stage_norm,
                        q_stage_norm,
                    )
                    q_decay0, q_decay1 = fmul2(
                        q_value0, q_value1, exp_g_regs[raw_reg_idx0], exp_g_regs[raw_reg_idx1]
                    )
                    q_decay_pack[pair_idx] = fp32_to_fp16(q_decay0, q_decay1, dtype=cfg.io_dtype)

                q_decay_vec = cutlass.Vector.from_elements(
                    (q_decay_pack[0], q_decay_pack[1], q_decay_pack[2], q_decay_pack[3]),
                    cutlass.Int32,
                ).bitcast(cfg.io_dtype)
                f16_segment = dim_base // 64
                f16_segment_dim = dim_base - f16_segment * 64
                op_idx = (
                    f16_segment * (cfg.b_t * 64)
                    + decay_row * 64
                    + swizzle_xor_128b(decay_row, f16_segment_dim, elem_bytes=2)
                )
                (sQ_decay_ptr + op_idx).store(q_decay_vec, alignment=16)
            nvvm.fence_proxy("async.shared", space="cta")
            bars.mb_q_decay_ready[decay_stage].arrive()
        chunk_serial_base += num_compute_chunks
        tile_idx, scheduler_state = scheduler_next_tile(
            cfg, bars, sScheduler, scheduler_state, elect_one
        )


@cute.jit
def frost_kda_bprop_summary(
    cfg: cutlass.Constexpr,
    q_ratio: cute.FastDivmodDivisorV2,
    k_ratio: cute.FastDivmodDivisorV2,
    tensormap_workspace: cute.Tensor,
    n_desc: cutlass.Int32,
    mA_log: cute.Tensor | None,
    mDt_bias: cute.Tensor | None,
    mBeta: cute.Tensor,
    cu_seqlens: cute.Tensor,
    mDstate0: cute.Tensor,
    mDstate_in: cute.Tensor | None,
    mWorkItems: cute.Tensor,
    mCount: cute.Tensor,
    mScheduler: cute.Tensor,
    scale: cutlass.Float32,
) -> None:
    """Run one reverse boundary CTA with four cooperating warp groups."""
    assert cfg.d_k == cfg.d_v == 128 and cfg.gate_dtype == cutlass.BFloat16
    assert cfg.safe_gate and not cfg.beta_sigmoid
    tidx, _, _ = cute.arch.thread_idx()
    bidx = cute.arch.block_idx()[0]
    num_ctas = cute.arch.grid_dim()[0]
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane_idx = tidx % cfg.threads_per_warp

    total_tiles = mCount[0]
    desc_base_words = tensormap_workspace.iterator.raw_ptr()
    arr_words = n_desc * cutlass.Int32(TENSOR_MAP_QWORDS)
    desc_q_base = desc_base_words
    desc_k_base = desc_base_words + arr_words
    desc_gate_base = desc_base_words + cutlass.Int32(2) * arr_words
    desc_do_base = desc_base_words + cutlass.Int32(3) * arr_words

    SMEM = cutlass.AddressSpace.smem
    bars = make_bars(cfg)
    # The gate group overwrites the raw BF16 tile with FP32 prefix factors.
    # CG0 waits here only when its normalized Q/K fragments are ready. Its
    # existing raw_done signal protects both groups from the next TMA load.
    gate_ready = MBarrier(
        cutlass.Array(cutlass.Int64, cfg.smem_raw_stages, space=SMEM, alignment=8),
        try_wait=True,
        stages=cfg.smem_raw_stages,
        init_count=128,
        producer=Producer.THREAD,
    )
    tmem_base_holder = cutlass.Array(cutlass.Int32, 1, space=SMEM, alignment=4)
    sScheduler = cutlass.Array(cutlass.Int32, cfg.scheduler_stages, space=SMEM, alignment=16)
    bytes_per_element = cfg.io_dtype.width // 8
    SWZ = 2
    LEAD = 16
    STRIDE = 8 * 128

    sBeta_raw = cutlass.Array(
        cutlass.Float32, cfg.smem_beta_stages * cfg.b_t, space=SMEM, alignment=64
    )
    sK_decay_raw = cutlass.Array(
        cfg.io_dtype, cfg.operand_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sK_inv_raw = cutlass.Array(
        cfg.io_dtype, cfg.operand_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sQ_decay_raw = cutlass.Array(
        cfg.io_dtype, cfg.operand_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sDecay_scale_raw = cutlass.Array(
        cutlass.Float32, cfg.decay_scale_cosize, space=SMEM, alignment=16
    )
    sIntermediate_raw = cutlass.Array(
        cfg.io_dtype, cfg.intermediate_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sDo_raw = cutlass.Array(
        cfg.io_dtype, cfg.raw_v_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sQ_raw = cutlass.Array(
        cfg.io_dtype, cfg.raw_qk_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sK_raw = cutlass.Array(
        cfg.io_dtype, cfg.raw_qk_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sGate_raw = cutlass.Array(cutlass.Float32, cfg.raw_gate_cosize, space=SMEM, alignment=1024)
    sGate_load_ptr = cute.make_ptr(
        cfg.gate_dtype, sGate_raw.data_ptr().toint(), mem_space=SMEM, assumed_align=1024
    )

    sK_decay = SmemTile(
        base=sK_decay_raw.data_ptr().toint(),
        elems_per_stage=((cfg.operand_cosize) // (cfg.smem_decay_stages)) * bytes_per_element,
        stages=cfg.smem_decay_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sK_inv = SmemTile(
        base=sK_inv_raw.data_ptr().toint(),
        elems_per_stage=((cfg.operand_cosize) // (cfg.smem_decay_stages)) * bytes_per_element,
        stages=cfg.smem_decay_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sDo = SmemTile(
        base=sDo_raw.data_ptr().toint(),
        elems_per_stage=((cfg.raw_v_cosize) // (cfg.smem_raw_stages)) * bytes_per_element,
        stages=cfg.smem_raw_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sDo_trans = SmemTile(
        base=sDo_raw.data_ptr().toint(),
        elems_per_stage=((cfg.raw_v_cosize) // (cfg.smem_raw_stages)) * bytes_per_element,
        stages=cfg.smem_raw_stages,
        leading_byte_offset=cfg.b_t * 128,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )

    sQ_decay_trans = SmemTile(
        base=sQ_decay_raw.data_ptr().toint(),
        elems_per_stage=((cfg.operand_cosize) // (cfg.smem_decay_stages)) * bytes_per_element,
        stages=cfg.smem_decay_stages,
        leading_byte_offset=cfg.b_t * 128,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sK_inv_trans = SmemTile(
        base=sK_inv_raw.data_ptr().toint(),
        elems_per_stage=((cfg.operand_cosize) // (cfg.smem_decay_stages)) * bytes_per_element,
        stages=cfg.smem_decay_stages,
        leading_byte_offset=cfg.b_t * 128,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sK_decay_trans = SmemTile(
        base=sK_decay_raw.data_ptr().toint(),
        elems_per_stage=((cfg.operand_cosize) // (cfg.smem_decay_stages)) * bytes_per_element,
        stages=cfg.smem_decay_stages,
        leading_byte_offset=cfg.b_t * 128,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sIntermediate = SmemTile(
        base=sIntermediate_raw,
        elems_per_stage=(cfg.intermediate_tiles * cfg.b_t * cfg.b_t),
        stages=cfg.smem_intermediate_stages,
        leading_byte_offset=16,
        stride_byte_offset=(8 * cfg.b_t * 2),
        layout=nvvm.Tcgen05SmemSwizzle.SWIZZLE_32B,
    )

    elect_one = nvvm.elect_sync()

    # ---- mbarrier init (one lane per owning role) ------------------------------------
    if warp_idx == cfg.tma_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.smem_raw_stages):
                bars.mb_raw_ready[stage].init()
                gate_ready[stage].init()
                bars.mb_raw_done[stage].init()
                bars.mb_do_ready[stage].init()
                bars.mb_do_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_beta_stages):
                bars.mb_beta_ready[stage].init()
                bars.mb_beta_done[stage].init()
    elif warp_idx == cfg.tcgen05_mma_warp_id:
        if elect_one:
            bars.mb_du_acc_ready.init()
            bars.mb_du_input_ready.init()
            bars.mb_dy_acc_ready.init()
            bars.mb_neg_beta_dy_input_ready.init()
            bars.mb_dstate_acc_ready.init()
            bars.mb_dstate_input_ready.init()
            bars.mb_dstate0_acc_stored.init()
            bars.mb_tmem_done[0].init()
    elif warp_idx == cfg.register_mma_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                bars.mb_k_decay_inv_ready[stage].init()
                bars.mb_q_decay_ready[stage].init()
                bars.mb_decay_done[stage].init()
                bars.mb_decay_scale_ready[stage].init()
                bars.mb_decay_scale_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_intermediate_stages):
                bars.mb_t_inv_ready[stage].init()
                bars.mb_a_ready[stage].init()
                bars.mb_a_done[stage].init()
                bars.mb_t_inv_done[stage].init()
    elif warp_idx == cfg.epilogue_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.scheduler_stages):
                bars.mb_scheduler_ready[stage].init()
                bars.mb_scheduler_done[stage].init()
    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync(0, thread_count=cfg.threads_per_cta)

    # ---- warp specialization ---------------------------------------------------------
    if warp_idx == cfg.tma_warp_id:
        tmaldg_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            mScheduler,
            sScheduler,
            lane_idx,
            sQ_raw,
            sK_raw,
            sGate_raw,
            sDo_raw,
            desc_q_base,
            desc_k_base,
            desc_gate_base,
            desc_do_base,
            bars,
            q_ratio=q_ratio,
            k_ratio=k_ratio,
        )
    elif warp_idx == cfg.register_mma_warp_id:
        register_mma_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sScheduler,
            lane_idx,
            sK_decay_raw,
            sK_inv_raw,
            sIntermediate_raw,
            sBeta_raw,
            bars,
        )
    elif warp_idx == cfg.tcgen05_mma_warp_id:
        tcgen05_mma_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sScheduler,
            tmem_base_holder,
            sK_decay,
            sK_inv,
            sK_inv_trans,
            sDo,
            sDo_trans,
            sQ_decay_trans,
            sK_decay_trans,
            sIntermediate,
            bars,
        )
    elif warp_idx == cfg.epilogue_warp_id:
        epilogue_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sScheduler,
            lane_idx,
            sK_inv_raw,
            sQ_decay_raw,
            sIntermediate_raw,
            bars,
        )
    elif (
        warp_idx >= cfg.compute_group_0_warp_ids[0] and warp_idx <= cfg.compute_group_0_warp_ids[-1]
    ):
        compute0_warp_group(
            cfg,
            total_tiles,
            bidx,
            mWorkItems,
            sScheduler,
            lane_idx,
            warp_idx,
            scale,
            mBeta,
            sBeta_raw,
            sK_inv_raw,
            sGate_raw,
            sK_raw,
            sQ_raw,
            sK_decay_raw,
            sQ_decay_raw,
            gate_ready,
            bars,
        )
    elif warp_idx >= 8 and warp_idx < 12:
        gate_group(
            cfg,
            bidx,
            mWorkItems,
            lane_idx,
            warp_idx,
            mA_log,
            mDt_bias,
            sGate_raw,
            sGate_load_ptr,
            sDecay_scale_raw,
            gate_ready,
            bars,
        )
    elif (
        warp_idx >= cfg.compute_group_1_warp_ids[0] and warp_idx <= cfg.compute_group_1_warp_ids[-1]
    ):
        compute1_warp_group(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sScheduler,
            lane_idx,
            tmem_base_holder,
            warp_idx,
            mDstate0,
            mDstate_in,
            sBeta_raw,
            sDecay_scale_raw,
            bars,
        )
