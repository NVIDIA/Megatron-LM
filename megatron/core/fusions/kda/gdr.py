# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Single-launch KDA for contiguous THD shards in a single NVLink domain.

Each CTA owns a document and head. Only the first and last document on a
rank can cross a shard boundary. When a rank lies entirely inside a longer
document, a second CTA per head computes its affine map before the incoming
state is available. The summary CTA publishes the composed state to the
neighbor. The output CTA independently reads the incoming state. Neither
CTA waits for another block on its GPU.

Backward reverses the direction, reuses the transition matrix transposed,
and produces the boundary gradient in parallel with the local gradients.
The last local CTA for each head folds gate partials in document order.

The FROST implementation is internal to cuDNN Frontend 1.32.0. The device
functions below are inlined into a single CuTe DSL grid per direction.
"""

import functools
import inspect
from typing import Callable

import cuda.bindings.driver as driver
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
import cutlass.experimental.primitives as nvvm
import torch
import torch.distributed._symmetric_memory as symm
from cudnn.frost.tile_dsl.pointwise import sigmoid
from cudnn.linear_attention.frost.kernel import kda_bprop_f16 as bwd
from cudnn.linear_attention.frost.kernel import kda_bprop_summary_f16 as revmap
from cudnn.linear_attention.frost.kernel import kda_prefill_f16 as fwd
from cudnn.linear_attention.frost.kernel import kda_summary_f16 as fmap
from cutlass import BFloat16, Float32, Int32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.arch.nvvm_wrappers import inline_ptx
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

from ._frost_bwd import frost_kda_bprop as _adjoint
from ._frost_summary import frost_kda_bprop_summary as _back_map

# Inline the device bodies. Neither FROST host launcher is invoked.
_prefill = cute.jit(inspect.unwrap(fwd.frost_kda_prefill))


@dsl_user_op
def _read(index, loc=None, ip=None):
    """Re-read the CTA coordinates after the warp-specialized loop to limit live registers."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %" + index + ";",
            "=r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _wait(flags, expected):
    """Wait for a free slot (zero) or a published payload (any positive reader count)."""
    value = Int32(nvvm.atomicrmw("add", flags, Int32(0), mem_order="acquire", syncscope="sys"))
    while (value == 0) != (expected == 0):
        value = Int32(nvvm.atomicrmw("add", flags, Int32(0), mem_order="acquire", syncscope="sys"))


_front_map = cute.jit(inspect.unwrap(fmap.frost_kda_summary))


@cute.jit
def _tf(x):
    # Match the CP reference's TF32 dot, which truncates the low 13 bits.
    # Rounding to nearest here perturbs the seed of every subsequent shard.
    return x.bitcast(Int32) & Int32(-8192)


@cute.jit
def _fold(reverse: cutlass.Constexpr, tid, head, state, transition, offset):
    """Compose S @ M + H (or dS @ M.T + G) with the same TF32 inputs as the CP reference."""
    # One 16x64 output rectangle per warp, divided into m16n8k8 fragments.
    lane = tid % 32
    row = tid // 64 * 16 + lane // 4
    accum = cutlass.Array(Float32, 32)
    # The reference fuses the addend into the dot. Seeding the MMA
    # accumulator with it preserves that order of FP32 operations.
    for tile in cutlass.range_constexpr(8):
        c = (tid // 32 % 2) * 64 + tile * 8 + 2 * (lane % 4)
        accum[tile * 4] = offset[0, head, row, c]
        accum[tile * 4 + 1] = offset[0, head, row, c + 1]
        accum[tile * 4 + 2] = offset[0, head, row + 8, c]
        accum[tile * 4 + 3] = offset[0, head, row + 8, c + 1]
    for j in cutlass.range(16, unroll=2):
        k = j * 8 + lane % 4
        a0 = _tf(state[head * 16384 + row * 128 + k].bitcast(Float32))
        a1 = _tf(state[head * 16384 + (row + 8) * 128 + k].bitcast(Float32))
        a2 = _tf(state[head * 16384 + row * 128 + k + 4].bitcast(Float32))
        a3 = _tf(state[head * 16384 + (row + 8) * 128 + k + 4].bitcast(Float32))
        for tile in cutlass.range_constexpr(8):
            col = (tid // 32 % 2) * 64 + tile * 8 + lane // 4
            if const_expr(reverse):
                b0 = _tf(transition[0, head, col, k])
                b1 = _tf(transition[0, head, col, k + 4])
            else:
                b0 = _tf(transition[0, head, k, col])
                b1 = _tf(transition[0, head, k + 4, col])
            i = tile * 4
            accum[i], accum[i + 1], accum[i + 2], accum[i + 3] = inline_ptx(
                "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                "{$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
                write_only_types=[Float32, Float32, Float32, Float32],
                read_only_args=[
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                    accum[i],
                    accum[i + 1],
                    accum[i + 2],
                    accum[i + 3],
                ],
            )
    for tile in cutlass.range_constexpr(8):
        c = (tid // 32 % 2) * 64 + tile * 8 + 2 * (lane % 4)
        offset[0, head, row, c] = accum[tile * 4]
        offset[0, head, row, c + 1] = accum[tile * 4 + 1]
        offset[0, head, row + 8, c] = accum[tile * 4 + 2]
        offset[0, head, row + 8, c + 1] = accum[tile * 4 + 3]


class _Plan:
    """Build one grid with disjoint shared-memory lifetimes for its two CTA roles."""

    def __init__(self, reverse, h, n, rank, recv, send, bound, l2norm):
        self.bridge = n == 1 and bool(recv and send)
        self.extra = bool(send) if reverse else self.bridge
        # The next rank has a second consumer iff the document extends beyond it.
        self.readers = 2 if send > 1 else 1
        self.tiles = (n + int(self.extra)) * h
        self.reverse = reverse
        self.h = h
        self.n = n
        self.peer = rank + (-1 if reverse else 1)
        self.recv = recv
        self.send = send
        self.bound = bound
        args = dict(
            io_dtype=BFloat16,
            gate_dtype=BFloat16,
            use_initial_state=True,
            l2norm=l2norm,
            safe_gate=True,
            gate_scale_log2=bound * fwd.LOG2_E,
            beta_sigmoid=False,
            allow_neg_eigval=False,
            max_active_clusters=torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count,
            d_k=128,
            d_v=128,
        )
        if reverse:
            self.cfg = bwd.build_cfg(**args, use_dstate_in=True, use_dstate0=False)
            # Each state has two consumers, the K projection and the
            # state copy into tensor memory. TMA can run one tile ahead.
            self.cfg.smem_state_stages = 2
            self.cfg.state_cosize = self.cfg.smem_state_stages * self.cfg.d_k * self.cfg.d_v
            # Register budgets for the three compute groups and the service warps.
            # Four groups of 128 threads share the 65536-register SM budget.
            self.cfg.num_regs_compute_group_0 = 144
            self.cfg.num_regs_compute_group_1 = 144
            self.cfg.num_regs_compute_group_2 = 144
            self.cfg.num_regs_other = 80
        else:
            self.cfg = fwd.build_cfg(
                **args,
                state_dtype=Float32,
                store_final_state=bool(send and not self.extra),
                enable_checkpoints=True,
                checkpoint_dtype=BFloat16,
            )

            # Four slots let the two alternating producer groups use the
            # same phase for the raw inputs, gate exchange and beta.
            cfg = self.cfg
            cfg.smem_raw_stages = cfg.smem_raw_bar_stages = 4
            cfg.q_cosize = cfg.k_cosize = cfg.smem_raw_stages * cfg.d_k * cfg.b_t
            cfg.v_cosize = cfg.smem_raw_stages * cfg.d_v * cfg.b_t
            cfg.gate_cosize = cfg.q_cosize * cfg.gate_dtype.width // 32
            cfg.beta_cosize = cfg.smem_raw_bar_stages * cfg.b_t
            # Keep extra output accumulators in unused tensor memory,
            # shifting the K and update operands past the deeper ring.
            cfg.tmem_q_state_acc_stages = 4
            cfg.tmem_state_k_acc_offset = (
                cfg.tmem_q_state_acc_offset + cfg.tmem_q_state_acc_stages * cfg.b_t
            )
            cfg.tmem_u_acc_offset = cfg.tmem_state_k_acc_offset + cfg.b_t
            cfg.tmem_y_input_offset = cfg.tmem_u_acc_offset + cfg.b_t
            cfg.tmem_u_input_offset = cfg.tmem_y_input_offset + cfg.b_t // 2
            assert cfg.tmem_u_input_offset + cfg.b_t // 2 <= 512

        if self.extra:
            del args["use_initial_state"]
            self.summary = (
                revmap.build_cfg(**args, use_dstate_in=False)
                if reverse
                else fmap.build_cfg(**args, use_initial_state=False)
            )
            if reverse:
                # Keep the gate and normalized operands ahead of the recurrent MMA.
                cfg = self.summary
                cfg.smem_raw_stages = 6
                cfg.smem_decay_stages = 4
                cfg.raw_qk_cosize = cfg.raw_gate_cosize = cfg.smem_raw_stages * cfg.d_k * cfg.b_t
                cfg.raw_v_cosize = cfg.smem_raw_stages * cfg.d_v * cfg.b_t
                cfg.operand_cosize = cfg.smem_decay_stages * cfg.b_t * cfg.d_k
                cfg.decay_scale_cosize = cfg.smem_decay_stages * cfg.d_k

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        g: cute.Tensor,
        beta: cute.Tensor,
        a: cute.Tensor,
        dt: cute.Tensor,
        cu: cute.Tensor,
        do: cute.Tensor,
        dq: cute.Tensor,
        dk: cute.Tensor,
        dv: cute.Tensor,
        dg: cute.Tensor,
        db: cute.Tensor,
        da: cute.Tensor,
        dd: cute.Tensor,
        tape: cute.Tensor,
        seed: cute.Tensor,
        final: cute.Tensor,
        items: cute.Tensor,
        counts: cute.Tensor,
        cursor: cute.Tensor,
        maps: cute.Tensor,
        inbox: cute.Tensor,
        peers: cute.Tensor,
        partial: cute.Tensor,
        transition: cute.Tensor,
        stream: driver.CUstream,
    ):
        # Forward uses the dQ descriptor for the identically laid out output.
        bq, bk, bv, bg, bo, bx, by, bz, bd, bc = bwd.base_descriptors(
            BFloat16, 16, q, k, v, g, do, dq, dk, dv, dg, tape
        )
        ratio = cute.FastDivmodDivisorV2(Int32(1))
        self.kernel(
            bq,
            bk,
            bv,
            bg,
            bo,
            bx,
            by,
            bz,
            bd,
            bc,
            ratio,
            q,
            k,
            v,
            g,
            beta,
            a,
            dt,
            cu,
            do,
            dq,
            dk,
            dv,
            dg,
            db,
            da,
            dd,
            tape,
            seed,
            final,
            items,
            counts,
            cursor,
            maps,
            inbox,
            peers,
            partial,
            transition,
        ).launch(
            grid=(self.tiles, 1, 1),
            block=(512, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
            smem_merge_branch_allocs=True,
        )

    @cute.jit
    def logical_slot(self, bid, cu):
        """Start a long independent suffix before a short outgoing summary."""
        slot = bid
        if const_expr(self.reverse and self.extra and self.n > 1 and not self.recv):
            # Neither block depends on a peer. Prioritizing the suffix lets
            # all its heads enter the first wave when it dominates the shard.
            if cu[self.n - 1] * 2 < cu[self.n]:
                if bid < self.h:
                    slot = bid + self.h
                elif bid < 2 * self.h:
                    slot = bid - self.h

        return slot

    @cute.kernel
    def kernel(
        self,
        bq: cutlass.GridConstant[cuda.tensor_map.TensorMap],
        bk: cutlass.GridConstant[cuda.tensor_map.TensorMap],
        bv: cutlass.GridConstant[cuda.tensor_map.TensorMap],
        bg: cutlass.GridConstant[cuda.tensor_map.TensorMap],
        bo: cutlass.GridConstant[cuda.tensor_map.TensorMap],
        bx: cutlass.GridConstant[cuda.tensor_map.TensorMap],
        by: cutlass.GridConstant[cuda.tensor_map.TensorMap],
        bz: cutlass.GridConstant[cuda.tensor_map.TensorMap],
        bd: cutlass.GridConstant[cuda.tensor_map.TensorMap],
        bc: cutlass.GridConstant[cuda.tensor_map.TensorMap],
        ratio: cute.FastDivmodDivisorV2,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        g: cute.Tensor,
        beta: cute.Tensor,
        a: cute.Tensor,
        dt: cute.Tensor,
        cu: cute.Tensor,
        do: cute.Tensor,
        dq: cute.Tensor,
        dk: cute.Tensor,
        dv: cute.Tensor,
        dg: cute.Tensor,
        db: cute.Tensor,
        da: cute.Tensor,
        dd: cute.Tensor,
        tape: cute.Tensor,
        seed: cute.Tensor,
        final: cute.Tensor,
        items: cute.Tensor,
        counts: cute.Tensor,
        cursor: cute.Tensor,
        maps: cute.Tensor,
        inbox: cute.Tensor,
        peers: cute.Tensor,
        partial: cute.Tensor,
        transition: cute.Tensor,
    ):
        """Run one document tile or a boundary summary, with one CTA per head."""
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        logical = self.logical_slot(bid, cu)
        head = bid % self.h
        # Logical order starts at the sender. In backward the summary
        # precedes the suffix, other independent documents and the prefix.
        # logical_slot can swap the first two groups in physical order.
        doc = logical // self.h % self.n
        if const_expr(not self.reverse):
            doc = self.n - 1 - doc
        elif const_expr(self.extra):
            doc = (self.n - doc) % self.n
        start = Int32(cu[doc])
        end = Int32(cu[doc + 1])
        chunks = (end - start + 15) // 16
        # One private FROST work item and ticket per CTA. A zero initial
        # ticket yields gridDim.x as the first out-of-bounds next tile.
        if tid == 0:
            items[bid, 0] = Int32(0)
            items[bid, 1] = head
            items[bid, 2] = Int32(0)
            items[bid, 3] = chunks
            items[bid, 4] = Int32(0)
            items[bid, 5] = chunks
            items[bid, 6] = start
            items[bid, 7] = end
            dest = Int32(0) if logical < self.h else Int32(-1)
            items[bid, 8] = dest
            items[bid, 9] = dest
            counts[bid] = Int32(self.tiles)
            cursor[bid] = Int32(0)
        n = Int32(1)
        offsets = cute.make_tensor(cu.iterator + doc, cute.make_layout((2,), stride=(1,)))
        # The extra row per document rounds partial chunks independently.
        checkpoints = cute.make_tensor(
            tape.iterator + (start // 16 + doc) * self.h * 16384, tape.layout
        )
        initial = cute.make_tensor(seed.iterator + doc * self.h * 16384, seed.layout)
        step = Int32(16)
        count = cute.make_tensor(counts.iterator + bid, cute.make_layout(1))
        index = cute.make_tensor(cursor.iterator + bid, cute.make_layout(1))
        words = 16 * (10 if const_expr(self.reverse) else 6)
        workspace = cute.make_tensor(maps.iterator + bid * words, cute.make_layout(words))
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        flag = self.h * 16384 + head
        relay = bid < 0
        if const_expr(self.extra):
            relay = logical < self.h
        # Only one branch allocates SMEM at runtime. The branch merge option
        # lets both paths use the entire SM without summing their allocations.
        if relay:
            if const_expr(self.extra):
                if const_expr(self.reverse):
                    revmap.build_descs_body(
                        warp, bq, bk, bg, bo, workspace, offsets, q, k, g, do, n
                    )
                else:
                    fmap.build_descs_body(warp, bk, bv, bg, workspace, offsets, k, v, g, n)
                cute.arch.sync_threads()
                if const_expr(self.reverse):
                    _back_map(
                        self.summary,
                        ratio,
                        ratio,
                        workspace,
                        n,
                        a,
                        dt,
                        beta,
                        cu,
                        final,
                        None,
                        items,
                        count,
                        index,
                        Float32(0.08838834764831845),
                    )
                else:
                    _front_map(
                        self.summary,
                        ratio,
                        ratio,
                        workspace,
                        n,
                        k,
                        v,
                        g,
                        a,
                        dt,
                        beta,
                        cu,
                        None,
                        final,
                        transition,
                        items,
                        count,
                        index,
                    )
                if warp < 12:
                    nvvm.setmaxregister(128, nvvm.SetMaxRegisterAction.DECREASE)
                else:
                    nvvm.setmaxregister(128, nvvm.SetMaxRegisterAction.INCREASE)
                if const_expr(self.bridge):
                    if tid == 0:
                        _wait(inbox.iterator + flag, Int32(1))
                    cute.arch.sync_threads()
                    _fold(self.reverse, tid, head, inbox, transition, final)
                    cute.arch.sync_threads()
                    if tid == 0:
                        nvvm.atomicrmw(
                            "add",
                            inbox.iterator + flag,
                            Int32(-1),
                            mem_order="release",
                            syncscope="sys",
                        )
                else:
                    cute.arch.sync_threads()
                self.publish(tid, head, peers, final)
        else:
            if const_expr(self.reverse):
                bwd.build_descs_body(
                    warp,
                    bq,
                    bk,
                    bv,
                    bg,
                    bo,
                    bx,
                    by,
                    bz,
                    bd,
                    bc,
                    workspace,
                    offsets,
                    q,
                    k,
                    v,
                    g,
                    do,
                    dq,
                    dk,
                    dv,
                    dg,
                    checkpoints,
                    n,
                    step,
                )
            else:
                fwd.build_descs_body(
                    warp,
                    bq,
                    bk,
                    bv,
                    bg,
                    bx,
                    bc,
                    workspace,
                    offsets,
                    q,
                    k,
                    v,
                    g,
                    dq,
                    checkpoints,
                    n,
                    step,
                )
            receive = doc == (self.n - 1 if const_expr(self.reverse) else 0)
            if const_expr(not self.recv):
                receive = bid < 0
            flag = self.h * 16384 + head
            if receive:
                if tid == 0:
                    _wait(inbox.iterator + flag, Int32(1))
            cute.arch.sync_threads()
            for i in cutlass.range(32, unroll=4):
                pos = tid + i * 512
                val = Float32(0.0)
                if receive:
                    val = inbox[head * 16384 + pos].bitcast(Float32)
                seed[doc, head, pos // 128, pos % 128] = val
            cute.arch.sync_threads()
            if receive:
                if tid == 0:
                    nvvm.atomicrmw(
                        "add",
                        inbox.iterator + flag,
                        Int32(-1),
                        mem_order="release",
                        syncscope="sys",
                    )
            scale = Float32(0.08838834764831845)
            if const_expr(self.reverse):
                _adjoint(
                    self.cfg,
                    ratio,
                    ratio,
                    ratio,
                    workspace,
                    n,
                    a,
                    dt,
                    beta,
                    None,
                    cu,
                    dg,
                    db,
                    None,
                    initial,
                    items,
                    count,
                    index,
                    scale,
                )
            else:
                _prefill(
                    self.cfg,
                    ratio,
                    ratio,
                    ratio,
                    workspace,
                    n,
                    q,
                    k,
                    v,
                    g,
                    a,
                    dt,
                    beta,
                    cu,
                    initial,
                    dq,
                    final if const_expr(self.send and not self.extra) else None,
                    None,
                    None,
                    items,
                    count,
                    index,
                    scale,
                    step,
                )
            if warp < 12:
                nvvm.setmaxregister(128, nvvm.SetMaxRegisterAction.DECREASE)
            else:
                nvvm.setmaxregister(128, nvvm.SetMaxRegisterAction.INCREASE)
            if const_expr(self.reverse):
                # FROST only waits for the shared-memory read portion of the stores.
                # The gate epilogue also needs the global writes to be visible.
                nvvm.cp_async_bulk_wait_group(0, read=False)
            cute.arch.sync_threads()
        # Limit live state across FROST, where each warp group has a different register budget.
        post = self.logical_slot(_read("ctaid.x"), cu)
        lane = _read("tid.x")
        h = post % self.h
        if const_expr(self.send and not self.extra):
            if post < self.h:
                self.publish(lane, h, peers, final)
        if const_expr(self.reverse):
            if post >= self.tiles - self.n * self.h:
                seq = post // self.h % self.n
                if const_expr(self.extra):
                    seq = (self.n - seq) % self.n
                self.gate(
                    lane,
                    seq,
                    h,
                    Int32(cu[seq]),
                    Int32(cu[seq + 1]),
                    g,
                    dg,
                    a,
                    dt,
                    da,
                    dd,
                    partial,
                    inbox,
                )

    @cute.jit
    def publish(self, tid, head, peers, final):
        """Wait for all readers of the last payload, then publish after every lane stores."""
        flag = self.h * 16384 + head
        ptr = cute.make_ptr(
            Int32, peers[self.peer], mem_space=cutlass.AddressSpace.gmem, assumed_align=4
        )
        other = cute.make_tensor(ptr, cute.make_layout(self.h * 16385))
        if tid == 0:
            _wait(ptr + flag, Int32(0))
        cute.arch.sync_threads()
        for i in cutlass.range(32, unroll=4):
            pos = tid + i * 512
            other[head * 16384 + pos] = final[0, head, pos // 128, pos % 128].bitcast(Int32)
        cute.arch.sync_threads()
        if tid == 0:
            nvvm.atomicrmw(
                "add", ptr + flag, Int32(self.readers), mem_order="release", syncscope="sys"
            )

    @cute.jit
    def gate(self, tid, doc, head, start, end, g, dg, a, dt, da, dd, partial, inbox):
        """Transform the gate adjoint and reduce FP32 gradients without a grid barrier."""
        channel = tid % 8 * 16
        bias = cutlass.Array(Float32, 16)
        suma = cutlass.Array(Float32, 16)
        sumd = cutlass.Array(Float32, 16)
        for j in cutlass.range_constexpr(16):
            bias[j] = dt[head, channel + j]
            suma[j] = Float32(0)
            sumd[j] = Float32(0)
        mult = cute.math.exp(a[head], fastmath=True)
        # A lane owns a fixed 16-channel slice every 64 rows. Keep the
        # queued inputs in BF16 and consume both before overwriting dg.
        row = start + tid // 8
        if row < end:
            first = cute.assume((row * self.h + head) * 128 + channel, divby=16)
            cached_x = cute.make_rmem_tensor(16, BFloat16)
            cached_d = cute.make_rmem_tensor(16, BFloat16)
            cached_x.store(cute.make_tensor(g.iterator + first, cute.make_layout(16)).load())
            cached_d.store(cute.make_tensor(dg.iterator + first, cute.make_layout(16)).load())
            for t in cutlass.range(row, end, 64, unroll=1):
                offset = cute.assume((t * self.h + head) * 128 + channel, divby=16)
                d = cute.make_tensor(dg.iterator + offset, cute.make_layout(16))
                x = cached_x.load().to(Float32)
                dy = cached_d.load().to(Float32)
                # Repeat the last valid load on the drain iteration to
                # keep the prefetch in bounds without a divergent branch.
                next_row = t + 64 if t + 64 < end else t
                next_offset = cute.assume((next_row * self.h + head) * 128 + channel, divby=16)
                cached_x.store(
                    cute.make_tensor(g.iterator + next_offset, cute.make_layout(16)).load()
                )
                cached_d.store(
                    cute.make_tensor(dg.iterator + next_offset, cute.make_layout(16)).load()
                )
                out = cute.make_rmem_tensor(16, Float32)
                for j in cutlass.range_constexpr(16):
                    z = (x[j] + bias[j]) * mult
                    s = sigmoid(z)
                    w = (dy[j] * Float32(self.bound)) * (s * (Float32(1) - s))
                    raw = w * mult
                    out[j] = raw
                    suma[j] += w * z
                    sumd[j] += raw
                d.store(out.load().to(BFloat16))
        # Four lanes per channel contribute one partial per warp.
        for j in cutlass.range_constexpr(16):
            for step in cutlass.range_constexpr(2):
                suma[j] += cute.arch.shuffle_sync_bfly(suma[j], 8 << step)
                sumd[j] += cute.arch.shuffle_sync_bfly(sumd[j], 8 << step)
        if tid % 32 < 8:
            for j in cutlass.range_constexpr(16):
                partial[doc, head, tid // 32, channel + j, 0] = suma[j]
                partial[doc, head, tid // 32, channel + j, 1] = sumd[j]
        cute.arch.sync_threads()
        # The last CTA observes all earlier partial stores through the
        # acquire/release chain. Only that CTA performs the ordered sum.
        if tid < 32:
            old = Int32(0)
            counter = inbox.iterator + self.h * 16385 + head
            if tid == 0:
                old = Int32(
                    nvvm.atomicrmw("add", counter, Int32(1), mem_order="acq_rel", syncscope="gpu")
                )
            old = cute.arch.shuffle_sync(old, 0)
            if old == self.n - 1:
                total = Float32(0)
                for i in cutlass.range_constexpr(4):
                    c = tid + i * 32
                    d = Float32(0)
                    for p in cutlass.range(self.n * 16, unroll=4):
                        total += partial[p // 16, head, p % 16, c, 0]
                        d += partial[p // 16, head, p % 16, c, 1]
                    dd[head, c] = d
                total = cute.arch.warp_reduction_sum(total)
                if tid == 0:
                    da[head] = total
                    nvvm.atomicrmw(
                        "add", counter, Int32(-self.n), mem_order="release", syncscope="gpu"
                    )


@functools.lru_cache(None)
def _window(group, device, h):
    """Collectively initialize two disjoint inboxes and per-head reduction counters."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up persistent KDA before CUDA graph capture.")
    words = 2 * h * 16385 + h
    local = symm.empty(words, device=device, dtype=torch.int32)
    handle = symm.rendezvous(local, group)
    local[h * 16384 : h * 16385].zero_()
    local[h * (16385 + 16384) :].zero_()
    handle.barrier()
    ptrs = torch.tensor(
        [
            [
                handle.get_buffer(i, (words,), torch.int32).data_ptr() + d * h * 16385 * 4
                for i in range(group.size())
            ]
            for d in range(2)
        ],
        dtype=torch.int64,
        device=device,
    )
    return local, handle, ptrs, torch.cuda.current_stream(device)


_cache: dict[tuple, Callable] = {}


def _run(xs, cp, bound, l2norm, tape, transition, do=None):
    q, k, v, g, beta, a, dt, cu = xs
    # Autograd may enter the CUDA driver from a fresh host thread.
    torch.cuda.set_device(q.device)
    _, h, _ = q.shape
    n = len(cu) - 1
    reverse = do is not None
    group = cp.group
    win, _, ptr, stream = _window(group, q.device, h)
    if stream != torch.cuda.current_stream(q.device):
        raise RuntimeError("Use one CUDA stream per CP group.")
    inbox = win[int(reverse) * h * 16385 :]
    peers = ptr[int(reverse)]
    recv, send = int(cp.pre_num_ranks), int(cp.post_num_ranks)
    if reverse:
        recv, send = send, recv
        dq, dk, dv, dg, db, da, dd = [torch.empty_like(x) for x in xs[:7]]
    else:
        dq = torch.empty_like(q)
        do, dk, dv, dg, db, da, dd = q, k, v, g, beta, a, dt
    seed = q.new_empty((n, h, 128, 128), dtype=torch.float32)
    final = seed.new_empty((1, h, 128, 128))
    tiles = (n + int(bool(send) if reverse else transition is not None)) * h
    if transition is None:
        transition = final
    items = q.new_empty((tiles, 10), dtype=torch.int32)
    counts = items.new_empty(tiles)
    cursor = torch.empty_like(counts)
    maps = q.new_empty((tiles * 16 * (10 if reverse else 6),), dtype=torch.int64)
    partial = seed.new_empty((n, h, 16, 128, 2)) if reverse else seed
    args = [
        q,
        k,
        v,
        g,
        beta,
        a,
        dt,
        cu,
        do,
        dq,
        dk,
        dv,
        dg,
        db,
        da,
        dd,
        tape,
        seed,
        final,
        items,
        counts,
        cursor,
        maps,
        inbox,
        peers,
        partial,
        transition,
    ]
    key = (q.device, reverse, h, n, group.rank(), recv, send, bound, l2norm)
    if any(x.data_ptr() % 16 for x in (q, k, v, g, dt, do)):
        raise ValueError("Persistent KDA needs 16-byte aligned TMA inputs and output gradients.")
    spec = (key, tuple((x.shape, x.stride(), x.dtype) for x in args))
    if spec not in _cache:
        plan = _Plan(*key[1:])
        tensors = [
            from_dlpack(
                x.detach(),
                assumed_align=(
                    128
                    if x is maps
                    else 4 if x is cu or x is peers or x is inbox or x is a or x is beta else 16
                ),
                enable_tvm_ffi=True,
            )
            for x in args
        ]
        _cache[spec] = cute.compile(
            plan,
            *tensors,
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
    _cache[spec](*args, driver.CUstream(stream.cuda_stream))
    return (dq, dk, dv, dg, db, da, dd) if reverse else dq


class _Persistent(torch.autograd.Function):
    """Retain a BF16 tape and only the transition matrices needed by backward."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, a, dt, cp, bound, l2norm):
        """Run a forward grid including the boundary transfer."""
        xs = (q, k, v, g, beta, a, dt, cp.cu_seqlens)
        tape = q.new_empty(((q.shape[0] - 1) // 16 + len(xs[-1]) - 1, q.shape[1], 128, 128))
        transition = (
            q.new_empty((1, q.shape[1], 128, 128), dtype=torch.float32)
            if len(xs[-1]) == 2 and cp.pre_num_ranks and cp.post_num_ranks
            else None
        )
        ctx.save_for_backward(*xs, tape, transition)
        ctx.params = (cp, bound, l2norm)
        return _run(xs, cp, bound, l2norm, tape, transition)

    @staticmethod
    def backward(ctx, do):
        """Propagate state adjoints and return all seven gradients."""
        *xs, tape, transition = ctx.saved_tensors
        return (*_run(xs, *ctx.params, tape, transition, do.contiguous()), None, None, None)


def persistent_kda(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    cu_seqlens,
    cp_context,
    lower_bound,
    use_gate_in_kernel,
    safe_gate,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    """Run a packed CP shard with the same call signature as FLA's chunk_kda."""
    cp = cp_context
    if not (
        safe_gate
        and use_gate_in_kernel
        and lower_bound is not None
        and -5 <= lower_bound < 0
        and initial_state is None
        and not output_final_state
    ):
        raise ValueError(
            "Persistent KDA requires safe raw gates and manages its own boundary states."
        )
    if not (
        q.ndim == 4
        and q.shape[0] == 1
        and q.shape[-1] == 128
        and q.shape[1] > 0
        and q.shape[2] > 0
        and cu_seqlens is not None
        and cp is not None
        and cp.group is not None
        and cp.group.size() > 1
        and cp.cu_seqlens_cpu is not None
        and int(cp.cu_seqlens_cpu[-1]) == q.shape[1]
    ):
        raise ValueError("Persistent KDA requires packed chunkwise CP with 128-wide heads.")
    if not (
        q.is_cuda
        and torch.cuda.get_device_capability(q.device)[0] == 10
        and all(
            t is not None and t.device == q.device
            for t in (k, v, g, beta, A_log, dt_bias, cp.cu_seqlens)
        )
        and all(t.shape == q.shape and t.dtype == torch.bfloat16 for t in (q, k, v, g))
        and beta.shape == q.shape[:-1]
        and beta.dtype in (torch.float32, torch.bfloat16)
        and A_log.dtype == dt_bias.dtype == torch.float32
        and A_log.numel() == q.shape[2]
        and dt_bias.numel() == q.shape[2] * 128
    ):
        raise ValueError("Expected BF16 Q/K/V and raw gates with FP32 gate parameters on SM10x.")
    xs = [t.squeeze(0).contiguous() for t in (q, k, v, g, beta)]
    out = _Persistent.apply(
        *xs,
        A_log.contiguous().view(-1),
        dt_bias.contiguous().view(-1, 128),
        cp,
        lower_bound,
        use_qk_l2norm_in_kernel,
    )
    return out.unsqueeze(0), None
