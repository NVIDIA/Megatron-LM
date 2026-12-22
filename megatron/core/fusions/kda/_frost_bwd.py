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

# Adapted from nvidia-cudnn-frontend 1.32.0, kda_bprop_f16.py.
# https://pypi.org/project/nvidia-cudnn-frontend/1.32.0/ (Apache-2.0)
# Changes: double-buffer checkpoints, select the state descriptor per
# stage and specialize the GEMM descriptors for 128-channel BF16 KDA.

"""Double-buffered KDA backward in the persistent scan.

The stock FROST MMA warp assumes the same shared-memory address for
every checkpoint. Its dispatcher binds the warp at compile time. Keep
the dispatcher and MMA warp local so the producer can load the next
checkpoint while both consumers are reading the current one. Reuse
the frontend's transfer, compute, reduction and epilogue warps.
"""

import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm
from cudnn.linear_attention.frost.kernel.kda_bprop_f16 import (
    TENSOR_MAP_QWORDS,
    MmaDesc,
    PipelineState,
    SmemTile,
    advance,
    compute0_warp_group,
    compute1_warp_group,
    compute2_warp_group,
    decode_work_item,
    desc_opaque,
    epilogue_warp,
    make_bars,
    mma_ss,
    mma_ts_step,
    register_mma_warp,
    scheduler_next_tile,
    tmaldg_warp,
)


def _mma_desc(cfg, n, k, trans_a=False, trans_b=False):
    # All GEMMs in this specialization have M=128. Transposed operands
    # use MN-major addressing both in the instruction and the tile walk.
    instr = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=n,
        m_dim=cfg.d_v,
        a_major=int(trans_a),
        b_major=int(trans_b),
    )
    return MmaDesc(
        M=cfg.d_v,
        N=n,
        K=k,
        bpe_a=cfg.io_dtype.width // 8,
        bpe_b=cfg.io_dtype.width // 8,
        tile_k_hw=16,
        btranspose=trans_b,
        atranspose=trans_a,
        cta_group=1,
        idesc=instr,
        kind=nvvm.Tcgen05MMAKind.F16,
    )


@cute.jit
def tcgen05_mma_warp(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    sScheduler,
    tmem_base_holder,
    sState,
    sK_decay,
    sK_inv,
    sK_inv_trans,
    sDo,
    sDo_trans,
    sQ_decay_trans,
    sK_decay_trans,
    sU,
    sDv,
    sDstate_trans,
    sIntermediate,
    bars,
) -> None:
    """tcgen05-MMA warp role (warp 13): issues every tcgen05 GEMM and owns
    the TMEM lifecycle."""
    elect_one = nvvm.elect_sync()

    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    nvvm.tcgen05_alloc(tmem_base_holder, cutlass.Int32(512), group=nvvm.CTAGroup.CTA_1)
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = tmem_base_holder.load()
    assert cfg.d_k == 128 and cfg.d_v == 128 and cfg.b_t == 16
    bmm_state_k_decay_desc = _mma_desc(cfg, cfg.b_t, cfg.d_k)
    bmm_dstate_k_inv_desc = bmm_state_k_decay_desc
    bmm_do_a_desc = _mma_desc(cfg, cfg.b_t, cfg.b_t, True, True)
    bmm_do_q_decay_desc = _mma_desc(cfg, cfg.d_k, cfg.b_t, True, True)
    bmm_y_t_inv_desc = _mma_desc(cfg, cfg.b_t, cfg.b_t)
    bmm_du_t_inv_trans_desc = _mma_desc(cfg, cfg.b_t, cfg.b_t, False, True)
    bmm_dy_k_decay_desc = _mma_desc(cfg, cfg.d_k, cfg.b_t, False, True)
    bmm_state_dy_desc = bmm_state_k_decay_desc
    bmm_state_do_desc = bmm_state_k_decay_desc
    bmm_dstate_u_desc = _mma_desc(cfg, cfg.b_t, cfg.d_v, True)
    bmm_k_inv_dm_desc = _mma_desc(cfg, cfg.b_t, cfg.b_t, True)
    bmm_k_inv_da_desc = bmm_k_inv_dm_desc
    bmm_k_decay_dm_desc = bmm_do_a_desc
    bmm_q_decay_da_desc = bmm_do_a_desc

    state_index = PipelineState.start(phase=0)
    y_input_index = PipelineState.start(phase=0)
    dstate_input_index = PipelineState.start(phase=0)
    du_input_index = PipelineState.start(phase=0)
    neg_beta_dy_index = PipelineState.start(phase=0)
    u_smem_index = PipelineState.start(phase=0)
    dstate_smem_index = PipelineState.start(phase=0)
    parts_done_index = PipelineState.start(phase=1)

    do_seg = (cfg.b_t * cfg.d_v * (cfg.io_dtype.width // 8)) >> 4
    op_seg = (cfg.b_t * cfg.d_k * (cfg.io_dtype.width // 8)) >> 4
    intermediate_seg = (cfg.intermediate_tiles * cfg.b_t * cfg.b_t * (cfg.io_dtype.width // 8)) >> 4
    intermediate_slot = (cfg.b_t * cfg.b_t * (cfg.io_dtype.width // 8)) >> 4
    dv_seg = (cfg.b_t * cfg.d_v * (cfg.io_dtype.width // 8)) >> 4
    d_do_trans0 = sDo_trans[0].desc()
    d_qd_trans0 = sQ_decay_trans[0].desc()
    d_kd_trans0 = sK_decay_trans[0].desc()
    d_ki_trans0 = sK_inv_trans[0].desc()
    d_int0 = sIntermediate[0].desc()
    d_kd0 = sK_decay[0].desc()
    d_do0 = sDo[0].desc()
    d_ki0 = sK_inv[0].desc()
    d_dv0 = sDv[0].desc()
    d_dstate_trans0 = sDstate_trans[0].desc()
    d_u0 = sU[0].desc()
    assert cfg.smem_state_stages in (1, 2)
    # The descriptor address is in 16-byte units. Load and MMA use the
    # same slot until both readers have released that checkpoint.
    state_seg = (cfg.d_k * cfg.d_v * (cfg.io_dtype.width // 8)) >> 4

    d_state0 = sState[0].desc()
    dstate0_index = PipelineState.start(phase=0)

    chunk_serial_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    FIRST_STATE_CHUNK = 0 if cfg.use_initial_state else 1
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
            chunk_serial = chunk_serial_base + rev_idx
            decay_stage = chunk_serial % cfg.smem_decay_stages
            intermediate_stage = chunk_serial % cfg.smem_intermediate_stages
            decay_phase = (chunk_serial // cfg.smem_decay_stages) % 2
            intermediate_phase = (chunk_serial // cfg.smem_intermediate_stages) % 2
            has_dstate = cutlass.Boolean(rev_idx > 0)
            if cutlass.const_expr(cfg.use_dstate_in):
                has_dstate = cutlass.Boolean(True)
            raw_stage_idx = chunk_serial % cfg.smem_raw_stages

            # ---- stage-derived operand descriptors -----------------------------------
            decay_op_off = decay_stage * op_seg
            d_do_trans = d_do_trans0 + raw_stage_idx * do_seg
            d_qd_trans = d_qd_trans0 + decay_op_off
            d_kd_trans = d_kd_trans0 + decay_op_off
            d_ki_trans = d_ki_trans0 + decay_op_off
            d_int = d_int0 + intermediate_stage * intermediate_seg
            d_int_tinv = d_int + intermediate_slot
            d_int_da = d_int + 2 * intermediate_slot
            d_int_dm = d_int + 3 * intermediate_slot
            d_int_ndm = d_int + 4 * intermediate_slot
            d_state = desc_opaque(d_state0 + state_index.idx * state_seg)
            d_dstate_trans = desc_opaque(d_dstate_trans0)
            d_u = desc_opaque(d_u0)
            chunk_idx = compute_end - cutlass.Int32(1) - rev_idx

            # ---- k state = state(S) @ K decay^T --------------------------------------
            bars.mb_k_decay_inv_ready[decay_stage].wait(decay_phase)
            if chunk_idx >= FIRST_STATE_CHUNK:
                bars.mb_state_ready[state_index.idx].wait(state_index.phase)
                mma_ss(
                    bmm_state_k_decay_desc,
                    d_state,
                    d_kd0 + decay_op_off,
                    nvvm.make_tmem_ptr((tmem_base + cfg.tmem_state_k_acc_offset), cutlass.Float32),
                    accumulate=False,
                )
                if elect_one:
                    bars.mb_state_k_acc_ready.arrive(cta_group=1)
                    bars.mb_state_done[state_index.idx].arrive(cta_group=1)
                state_index = advance(state_index, cfg.smem_state_stages)

            # ---- dU inter = dstate input(T) @ K inv ----------------------------------
            if has_dstate:
                bars.mb_dstate_input_ready.wait(dstate_input_index.phase)
                a_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dstate_input_offset), cutlass.Int8)
                b_desc = d_ki0 + decay_op_off
                c_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_du_acc_offset), cutlass.Float32)
                for i in cutlass.range_constexpr(bmm_dstate_k_inv_desc.num_subtiles_B):
                    for k in cutlass.range_constexpr(bmm_dstate_k_inv_desc.sps_B):
                        mma_ts_step(
                            bmm_dstate_k_inv_desc,
                            a_ptr.subview(
                                i
                                * bmm_dstate_k_inv_desc.sps_B
                                * bmm_dstate_k_inv_desc.tmem_advance_A
                            ),
                            b_desc + i * (bmm_dstate_k_inv_desc.smem_subtile_B >> 4),
                            c_ptr,
                            k,
                            cutlass.Boolean(i + k > 0),
                        )
                dstate_input_index = advance(dstate_input_index, 1)

            # ---- dU intra += dO^T(S) @ A ---------------------------------------------
            bars.mb_do_ready[raw_stage_idx].wait((chunk_serial // cfg.smem_raw_stages) % 2)
            bars.mb_a_ready[intermediate_stage].wait(intermediate_phase)
            mma_ss(
                bmm_do_a_desc,
                d_do_trans,
                d_int,
                nvvm.make_tmem_ptr((tmem_base + cfg.tmem_du_acc_offset), cutlass.Float32),
                accumulate=has_dstate,
            )
            if elect_one:
                bars.mb_du_acc_ready.arrive(cta_group=1)
                bars.mb_a_done[intermediate_stage].arrive(cta_group=1)

            # ---- dstate Q-term += dO^T(S) @ Q decay ----------------------------------
            bars.mb_q_decay_ready[decay_stage].wait(decay_phase)
            mma_ss(
                bmm_do_q_decay_desc,
                d_do_trans,
                d_qd_trans,
                nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dstate_acc_offset), cutlass.Float32),
                accumulate=has_dstate,
            )

            # ---- U = Y(T) @ T^-1 -----------------------------------------------------
            bars.mb_t_inv_ready[intermediate_stage].wait(intermediate_phase)
            bars.mb_y_input_ready.wait(y_input_index.phase)
            y_input_index = advance(y_input_index, 1)
            a_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_y_input_offset), cutlass.Int8)
            b_desc = d_int_tinv
            c_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_u_acc_offset), cutlass.Float32)
            for i in cutlass.range_constexpr(bmm_y_t_inv_desc.num_subtiles_B):
                for k in cutlass.range_constexpr(bmm_y_t_inv_desc.sps_B):
                    mma_ts_step(
                        bmm_y_t_inv_desc,
                        a_ptr.subview(i * bmm_y_t_inv_desc.sps_B * bmm_y_t_inv_desc.tmem_advance_A),
                        b_desc + i * (bmm_y_t_inv_desc.smem_subtile_B >> 4),
                        c_ptr,
                        k,
                        cutlass.Boolean(i + k > 0),
                    )
            if elect_one:
                bars.mb_u_acc_ready.arrive(cta_group=1)

            # ---- dY = dU(T) @ T^-1 ---------------------------------------------------
            bars.mb_du_input_ready.wait(du_input_index.phase)
            du_input_index = advance(du_input_index, 1)
            a_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_du_input_offset), cutlass.Int8)
            dy_b_desc = d_int_tinv
            c_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dy_acc_offset), cutlass.Float32)
            for i in cutlass.range_constexpr(bmm_du_t_inv_trans_desc.num_subtiles_B):
                for k in cutlass.range_constexpr(bmm_du_t_inv_trans_desc.sps_B):
                    mma_ts_step(
                        bmm_du_t_inv_trans_desc,
                        a_ptr.subview(
                            i
                            * bmm_du_t_inv_trans_desc.sps_B
                            * bmm_du_t_inv_trans_desc.tmem_advance_A
                        ),
                        dy_b_desc + i * (bmm_du_t_inv_trans_desc.smem_subtile_B >> 4),
                        c_ptr,
                        k,
                        cutlass.Boolean(i + k > 0),
                    )
            if elect_one:
                bars.mb_dy_acc_ready.arrive(cta_group=1)
                bars.mb_t_inv_done[intermediate_stage].arrive(cta_group=1)

            # ---- dQ inter = state(T) @ dO^T ------------------------------------------
            bars.mb_dqk_acc_done.wait(parts_done_index.phase)
            parts_done_index = advance(parts_done_index, 1)
            bars.mb_state_input_ready[chunk_serial % 2].wait((chunk_serial // 2) % 2)
            if chunk_idx >= FIRST_STATE_CHUNK:
                a_ptr = nvvm.make_tmem_ptr(
                    (tmem_base + cfg.tmem_state_input_offset + (chunk_serial % 2) * (cfg.d_v // 2)),
                    cutlass.Int8,
                )
                b_desc = d_do0 + raw_stage_idx * do_seg
                c_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dq_acc_offset), cutlass.Float32)
                for i in cutlass.range_constexpr(bmm_state_do_desc.num_subtiles_B):
                    for k in cutlass.range_constexpr(bmm_state_do_desc.sps_B):
                        mma_ts_step(
                            bmm_state_do_desc,
                            a_ptr.subview(
                                i * bmm_state_do_desc.sps_B * bmm_state_do_desc.tmem_advance_A
                            ),
                            b_desc + i * (bmm_state_do_desc.smem_subtile_B >> 4),
                            c_ptr,
                            k,
                            cutlass.Boolean(i + k > 0),
                        )

            # ---- dK restore part = dstate(S) @ U^T -----------------------------------
            bars.mb_u_smem_ready.wait(u_smem_index.phase)
            u_smem_index = advance(u_smem_index, 1)
            if has_dstate:
                bars.mb_dstate_smem_ready.wait(dstate_smem_index.phase)
                dstate_smem_index = advance(dstate_smem_index, 1)
                mma_ss(
                    bmm_dstate_u_desc,
                    d_dstate_trans,
                    d_u,
                    nvvm.make_tmem_ptr(
                        (tmem_base + cfg.tmem_dk_restore_acc_offset), cutlass.Float32
                    ),
                    accumulate=False,
                )
                if elect_one:
                    bars.mb_dk_restore_part_acc_ready.arrive(cta_group=1)
                    bars.mb_dstate_smem_done.arrive(cta_group=1)

            # ---- dstate K-term += -Beta.dY(T) @ K decay ------------------------------
            bars.mb_neg_beta_dy_input_ready.wait(neg_beta_dy_index.phase)
            neg_beta_dy_index = advance(neg_beta_dy_index, 1)
            a_ptr = nvvm.make_tmem_ptr(
                (tmem_base + cfg.tmem_neg_beta_dy_input_offset), cutlass.Int8
            )
            b_desc = d_kd_trans
            c_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dstate_acc_offset), cutlass.Float32)
            for i in cutlass.range_constexpr(bmm_dy_k_decay_desc.num_subtiles_B):
                for k in cutlass.range_constexpr(bmm_dy_k_decay_desc.sps_B):
                    mma_ts_step(
                        bmm_dy_k_decay_desc,
                        a_ptr.subview(
                            i * bmm_dy_k_decay_desc.sps_B * bmm_dy_k_decay_desc.tmem_advance_A
                        ),
                        b_desc + i * (bmm_dy_k_decay_desc.smem_subtile_B >> 4),
                        c_ptr,
                        k,
                        cutlass.Boolean(True),
                    )
            if elect_one:
                bars.mb_dstate_acc_ready.arrive(cta_group=1)

            # ---- dK inv part = scale.Q decay^T(S) @ dA -------------------------------
            bars.mb_da_ready[intermediate_stage].wait(intermediate_phase)
            mma_ss(
                bmm_q_decay_da_desc,
                d_qd_trans,
                d_int_da,
                nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dk_inv_acc_offset), cutlass.Float32),
                accumulate=False,
            )

            # ---- dQ attn += K inv^T(S) @ dA^T ----------------------------------------
            if chunk_idx >= FIRST_STATE_CHUNK:
                mma_ss(
                    bmm_k_inv_da_desc,
                    d_ki_trans,
                    d_int_da,
                    nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dq_acc_offset), cutlass.Float32),
                    accumulate=True,
                )
            if chunk_idx < FIRST_STATE_CHUNK:
                mma_ss(
                    bmm_k_inv_da_desc,
                    d_ki_trans,
                    d_int_da,
                    nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dq_acc_offset), cutlass.Float32),
                    accumulate=False,
                )
            if elect_one:
                bars.mb_dq_acc_ready.arrive(cta_group=1)
                bars.mb_da_done[intermediate_stage].arrive(cta_group=1)

            # ---- dK decay part = state(T) @ (Beta.dY)^T ------------------------------
            bars.mb_dv_tmastg_ready[chunk_serial % cfg.smem_dv_stages].wait(
                (chunk_serial // cfg.smem_dv_stages) % 2
            )
            if chunk_idx >= FIRST_STATE_CHUNK:
                a_ptr = nvvm.make_tmem_ptr(
                    (tmem_base + cfg.tmem_state_input_offset + (chunk_serial % 2) * (cfg.d_v // 2)),
                    cutlass.Int8,
                )
                b_desc = d_dv0 + (chunk_serial % cfg.smem_dv_stages) * dv_seg
                c_ptr = nvvm.make_tmem_ptr(
                    (tmem_base + cfg.tmem_dk_decay_acc_offset), cutlass.Float32
                )
                for i in cutlass.range_constexpr(bmm_state_dy_desc.num_subtiles_B):
                    for k in cutlass.range_constexpr(bmm_state_dy_desc.sps_B):
                        mma_ts_step(
                            bmm_state_dy_desc,
                            a_ptr.subview(
                                i * bmm_state_dy_desc.sps_B * bmm_state_dy_desc.tmem_advance_A
                            ),
                            b_desc + i * (bmm_state_dy_desc.smem_subtile_B >> 4),
                            c_ptr,
                            k,
                            cutlass.Boolean(i + k > 0),
                        )
            if elect_one:
                bars.mb_state_input_done[chunk_serial % 2].arrive(cta_group=1)

            # ---- dK inv part += K decay^T(S) @ -dM strict ----------------------------
            bars.mb_dm_ready[intermediate_stage].wait(intermediate_phase)
            mma_ss(
                bmm_k_decay_dm_desc,
                d_kd_trans,
                d_int_ndm,
                nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dk_inv_acc_offset), cutlass.Float32),
                accumulate=True,
            )
            if elect_one:
                bars.mb_dk_inv_part_acc_ready.arrive(cta_group=1)

            # ---- dK decay part += K inv^T(S) @ dM strict^T ---------------------------
            if chunk_idx >= FIRST_STATE_CHUNK:
                mma_ss(
                    bmm_k_inv_dm_desc,
                    d_ki_trans,
                    d_int_dm,
                    nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dk_decay_acc_offset), cutlass.Float32),
                    accumulate=True,
                )
            if chunk_idx < FIRST_STATE_CHUNK:
                mma_ss(
                    bmm_k_inv_dm_desc,
                    d_ki_trans,
                    d_int_dm,
                    nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dk_decay_acc_offset), cutlass.Float32),
                    accumulate=False,
                )
            if elect_one:
                bars.mb_dk_decay_part_acc_ready.arrive(cta_group=1)
                bars.mb_dm_done[intermediate_stage].arrive(cta_group=1)
                bars.mb_decay_done[decay_stage].arrive(cta_group=1)

        # ---- tile end: dstate0 store wait --------------------------------------------
        if num_compute_chunks > 0:
            bars.mb_dstate0_acc_stored.wait(dstate0_index.phase)
            dstate0_index = advance(dstate0_index, 1)
        chunk_serial_base += num_compute_chunks
        tile_idx, scheduler_state = scheduler_next_tile(
            cfg, bars, sScheduler, scheduler_state, elect_one
        )
    bars.mb_tmem_done[0].wait(0)
    nvvm.tcgen05_relinquish_alloc_permit(group=nvvm.CTAGroup.CTA_1)
    nvvm.tcgen05_dealloc(
        nvvm.make_tmem_ptr(tmem_base, cutlass.Int8), cutlass.Int32(512), group=nvvm.CTAGroup.CTA_1
    )


@cute.jit
def frost_kda_bprop(
    cfg: cutlass.Constexpr,
    q_ratio: cute.FastDivmodDivisorV2,
    k_ratio: cute.FastDivmodDivisorV2,
    v_ratio: cute.FastDivmodDivisorV2,
    tensormap_workspace: cute.Tensor,
    n_desc: cutlass.Int32,
    mA_log: cute.Tensor | None,
    mDt_bias: cute.Tensor | None,
    mBeta: cute.Tensor,
    mGate,
    cu_seqlens: cute.Tensor,
    mDgate: cute.Tensor,
    mDbeta: cute.Tensor,
    mDstate0: cute.Tensor | None,
    mDstate_in: cute.Tensor | None,
    mWorkItems: cute.Tensor,
    mCount: cute.Tensor,
    mScheduler: cute.Tensor,
    scale: cutlass.Float32,
) -> None:
    """BT=16 KDA backward kernel (persistent, 16 warps)."""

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
    desc_v_base = desc_base_words + cutlass.Int32(2) * arr_words
    desc_gate_base = desc_base_words + cutlass.Int32(3) * arr_words
    desc_do_base = desc_base_words + cutlass.Int32(4) * arr_words
    desc_dq_base = desc_base_words + cutlass.Int32(5) * arr_words
    desc_dk_base = desc_base_words + cutlass.Int32(6) * arr_words
    desc_dv_base = desc_base_words + cutlass.Int32(7) * arr_words
    desc_dgate_base = desc_base_words + cutlass.Int32(8) * arr_words
    desc_checkpoint_base = desc_base_words + cutlass.Int32(9) * arr_words

    SMEM = cutlass.AddressSpace.smem
    bars = make_bars(cfg)
    tmem_base_holder = cutlass.Array(cutlass.Int32, 1, space=SMEM, alignment=4)
    sScheduler = cutlass.Array(cutlass.Int32, cfg.scheduler_stages, space=SMEM, alignment=16)
    bytes_per_element = cfg.io_dtype.width // 8
    SWZ = 2
    LEAD = 16
    STRIDE = 8 * 128
    STATE_ALT_LEAD = cfg.d_v * 128

    sBeta_raw = cutlass.Array(
        cutlass.Float32, cfg.smem_beta_stages * cfg.b_t, space=SMEM, alignment=64
    )
    sNorm_raw = cutlass.Array(
        cutlass.Float32, cfg.tmem_qk_raw_stages * 2 * cfg.b_t, space=SMEM, alignment=64
    )
    sReduction_raw = cutlass.Array(cutlass.Float32, 4 * cfg.b_t, space=SMEM, alignment=64)
    sRed1_raw = cutlass.Array(cutlass.Float32, 5 * cfg.b_t, space=SMEM, alignment=64)
    sProj_raw = cutlass.Array(
        cutlass.Float32, 2 * cfg.b_t * cfg.cg2_threads, space=SMEM, alignment=64
    )
    sBetaM_raw = cutlass.Array(cutlass.Float32, cfg.b_t, space=SMEM, alignment=64)
    sDaDiag_raw = cutlass.Array(
        cutlass.Float32, cfg.smem_da_diag_stages * cfg.b_t, space=SMEM, alignment=64
    )
    sState_raw = cutlass.Array(
        cfg.io_dtype, cfg.state_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sDstate_raw = cutlass.Array(
        cfg.io_dtype, cfg.d_k * cfg.d_v, space=SMEM, alignment=cfg.buffer_align_bytes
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
    sDv_raw = cutlass.Array(
        cfg.io_dtype, cfg.dv_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sQ_raw = cutlass.Array(
        cfg.io_dtype, cfg.raw_qk_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sK_raw = cutlass.Array(
        cfg.io_dtype, cfg.raw_qk_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sV_raw = cutlass.Array(
        cfg.io_dtype, cfg.raw_v_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sGate_raw = cutlass.Array(cutlass.Float32, cfg.raw_gate_cosize, space=SMEM, alignment=1024)
    sGate_load_ptr = cute.make_ptr(
        cfg.gate_dtype, sGate_raw.data_ptr().toint(), mem_space=SMEM, assumed_align=1024
    )
    sDy_raw = cutlass.Array(
        cfg.io_dtype, cfg.b_t * cfg.d_v, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sU_raw = cutlass.Array(
        cfg.io_dtype, cfg.b_t * cfg.d_v, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sDq_raw = cutlass.Array(
        cfg.io_dtype, cfg.dq_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sDk_raw = cutlass.Array(
        cfg.io_dtype, cfg.dk_cosize, space=SMEM, alignment=cfg.buffer_align_bytes
    )
    sDgate_raw = cutlass.Array(cfg.gate_dtype, cfg.dgate_cosize, space=SMEM, alignment=1024)

    sState = SmemTile(
        base=sState_raw.data_ptr().toint(),
        elems_per_stage=((cfg.state_cosize) // (cfg.smem_state_stages)) * bytes_per_element,
        stages=cfg.smem_state_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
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
    sU = SmemTile(
        base=sU_raw.data_ptr().toint(),
        elems_per_stage=((cfg.b_t * cfg.d_v) // (1)) * bytes_per_element,
        stages=1,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sDv = SmemTile(
        base=sDv_raw.data_ptr().toint(),
        elems_per_stage=((cfg.dv_cosize) // (cfg.smem_dv_stages)) * bytes_per_element,
        stages=cfg.smem_dv_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sDstate_trans = SmemTile(
        base=sDstate_raw.data_ptr().toint(),
        elems_per_stage=((cfg.d_k * cfg.d_v) // (1)) * bytes_per_element,
        stages=1,
        leading_byte_offset=STATE_ALT_LEAD,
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
                bars.mb_raw_done[stage].init()
                bars.mb_do_ready[stage].init()
                bars.mb_do_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_beta_stages):
                bars.mb_beta_ready[stage].init()
                bars.mb_beta_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_state_stages):
                bars.mb_state_ready[stage].init()
                bars.mb_state_done[stage].init()
                bars.mb_state_cg0_done[stage].init()
            for stage in cutlass.range_constexpr(2):
                bars.mb_state_input_ready[stage].init()
                bars.mb_state_input_done[stage].init()
                bars.mb_state_input_cg2_done[stage].init()
    elif warp_idx == cfg.tcgen05_mma_warp_id:
        if elect_one:
            bars.mb_state_k_acc_ready.init()
            bars.mb_y_input_ready.init()
            bars.mb_u_acc_ready.init()
            bars.mb_u_smem_ready.init()
            bars.mb_du_acc_ready.init()
            bars.mb_du_input_ready.init()
            bars.mb_dy_acc_ready.init()
            bars.mb_neg_beta_dy_input_ready.init()
            bars.mb_dy_smem_ready.init()
            bars.mb_dstate_acc_ready.init()
            bars.mb_dstate_input_ready.init()
            bars.mb_dstate_smem_ready.init()
            bars.mb_dstate_smem_done.init()
            bars.mb_dstate_smem_cg2_done.init()
            bars.mb_dq_acc_ready.init()
            bars.mb_dk_decay_part_acc_ready.init()
            bars.mb_dk_inv_part_acc_ready.init()
            bars.mb_dk_restore_part_acc_ready.init()
            bars.mb_dqk_acc_done.init()
            bars.mb_dbeta_m_ready.init()
            bars.mb_dstate0_acc_stored.init()
            bars.mb_tmem_done[0].init()
    elif warp_idx == cfg.register_mma_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                bars.mb_k_decay_inv_ready[stage].init()
                bars.mb_q_decay_ready[stage].init()
                bars.mb_decay_done[stage].init()
                bars.mb_decay_cg2_done[stage].init()
                bars.mb_decay_scale_ready[stage].init()
                bars.mb_decay_scale_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.tmem_qk_raw_stages):
                bars.mb_qk_raw_ready[stage].init()
                bars.mb_qk_raw_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_intermediate_stages):
                bars.mb_t_inv_ready[stage].init()
                bars.mb_a_ready[stage].init()
                bars.mb_da_ready[stage].init()
                bars.mb_dm_ready[stage].init()
                bars.mb_a_done[stage].init()
                bars.mb_t_inv_done[stage].init()
                bars.mb_da_done[stage].init()
                bars.mb_dm_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_da_diag_stages):
                bars.mb_da_diag_ready[stage].init()
                bars.mb_da_diag_done[stage].init()
    elif warp_idx == cfg.epilogue_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.smem_dq_stages):
                bars.mb_dq_tmastg_ready[stage].init()
                bars.mb_dq_tmastg_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_dk_stages):
                bars.mb_dk_tmastg_ready[stage].init()
                bars.mb_dk_tmastg_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_dgate_stages):
                bars.mb_dgate_tmastg_ready[stage].init()
                bars.mb_dgate_tmastg_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_dv_stages):
                bars.mb_dv_tmastg_ready[stage].init()
                bars.mb_dv_tmastg_done[stage].init()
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
            sV_raw,
            sGate_raw,
            sDo_raw,
            sState_raw,
            desc_q_base,
            desc_k_base,
            desc_v_base,
            desc_gate_base,
            desc_do_base,
            desc_checkpoint_base,
            bars,
            q_ratio=q_ratio,
            k_ratio=k_ratio,
            v_ratio=v_ratio,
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
            sU_raw,
            sDy_raw,
            sIntermediate_raw,
            sBeta_raw,
            sBetaM_raw,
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
            sState,
            sK_decay,
            sK_inv,
            sK_inv_trans,
            sDo,
            sDo_trans,
            sQ_decay_trans,
            sK_decay_trans,
            sU,
            sDv,
            sDstate_trans,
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
            sDo_raw,
            sU_raw,
            sIntermediate_raw,
            sDaDiag_raw,
            sDq_raw,
            sDk_raw,
            sDv_raw,
            sDgate_raw,
            desc_dq_base,
            desc_dk_base,
            desc_dv_base,
            desc_dgate_base,
            bars,
        )
    elif (
        warp_idx >= cfg.compute_group_0_warp_ids[0] and warp_idx <= cfg.compute_group_0_warp_ids[-1]
    ):
        compute0_warp_group(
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
            scale,
            mA_log,
            mDt_bias,
            mBeta,
            sBeta_raw,
            sK_inv_raw,
            sGate_raw,
            sGate_load_ptr,
            sK_raw,
            sQ_raw,
            sState_raw,
            sNorm_raw,
            sK_decay_raw,
            sQ_decay_raw,
            sDecay_scale_raw,
            bars,
        )
    elif (
        warp_idx >= cfg.compute_group_2_warp_ids[0] and warp_idx <= cfg.compute_group_2_warp_ids[-1]
    ):
        compute2_warp_group(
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
            mGate,
            sQ_raw,
            sK_raw,
            sGate_raw,
            sNorm_raw,
            sDaDiag_raw,
            sDq_raw,
            sDk_raw,
            sRed1_raw,
            sProj_raw,
            sDstate_raw,
            sDgate_raw,
            scale,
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
            mDbeta,
            mDstate0,
            mDstate_in,
            sV_raw,
            sDo_raw,
            sBeta_raw,
            sU_raw,
            sDy_raw,
            sDv_raw,
            sDstate_raw,
            sReduction_raw,
            sBetaM_raw,
            sDecay_scale_raw,
            bars,
        )
