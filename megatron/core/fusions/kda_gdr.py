# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Packed KDA state scans on a single NVLink domain.

A document can enter a contiguous CP shard only at its first token, and
leave only at the last. Scan independent documents once and publish their
outgoing state directly into each consumer's symmetric window. Only shards
strictly inside a document need both the offset and linear map of their
affine recurrence. A second scan folds the maps into its initial state
and finishes the incoming document. The adjoint swaps the two directions
and evaluates the outgoing summary separately to preserve FLA rounding.

The two 128 x 64 state tiles each have one reader. Both readers need both
tiles of a transition matrix. A counter is zero while a slot is free and
otherwise counts the remaining readers. Each rank issues its producers
before its consumers, so a waiting producer can only depend on a consumer
from a previous invocation. The initial rendezvous is collective. There
are no group barriers in the steady-state scan.
"""

import functools

import torch
import torch.distributed._symmetric_memory as symm
import triton
import triton.language as tl
from fla.ops.kda.chunk_bwd import chunk_kda_bwd_dAv, chunk_kda_bwd_wy_dqkg_fused
from fla.ops.kda.chunk_intra import chunk_kda_bwd_intra, chunk_kda_fwd_intra
from fla.ops.kda.gate import kda_gate_bwd, kda_gate_chunk_cumsum
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets


@triton.jit
def _publish(peer, index, flag, value, readers: tl.constexpr):
    address = (peer + flag).to(tl.pointer_type(tl.int32))
    while tl.atomic_add(address, 0, sem="acquire", scope="sys") != 0:
        pass
    tl.debug_barrier()
    tl.store(peer + index, value)
    # All lanes finish the payload before the CTA leader releases this tile.
    tl.debug_barrier()
    tl.atomic_xchg(address, readers, sem="release", scope="sys")


@triton.jit
def _release(inbox, flag):
    tl.debug_barrier()
    address = (inbox + flag).to(tl.pointer_type(tl.int32))
    tl.atomic_add(address, -1, sem="acq_rel", scope="sys")


@triton.jit
def _wait(inbox, flag):
    address = (inbox + flag).to(tl.pointer_type(tl.int32))
    while tl.atomic_add(address, 0, sem="acquire", scope="sys") == 0:
        pass
    tl.debug_barrier()


@triton.jit
def _combine(state, decay, dq, dw, scale, TRANSFER: tl.constexpr):
    # FLA's CP summary contracts both products. Its local adjoint rounds
    # state * decay before adding the update. One FP32 ulp can change
    # the BF16 inputs used by subsequent chunks.
    delta = tl.fma(dq, tl.full((64, 64), scale, tl.float32), -dw)
    if not TRANSFER:
        rounded = tl.inline_asm_elementwise(
            "mul.rn.f32 $0,$1,$2;",
            constraints="=f,f,f",
            args=[state, decay[:, None]],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        return rounded + delta
    return tl.fma(state, tl.broadcast_to(decay[:, None], 64, 64), delta)


@triton.jit
def _state_scan(
    K,
    W,
    U,
    G,
    Q,
    DO,
    States,
    Values,
    Cu,
    Offsets,
    Inbox,
    Peers,
    rank,
    hops,
    nseq,
    world: tl.constexpr,
    scale,
    H: tl.constexpr,
    REVERSE: tl.constexpr,
    RECEIVE: tl.constexpr,
    BRIDGE: tl.constexpr,
    PUBLISH: tl.constexpr,
    BV: tl.constexpr,
):
    # U denotes the local WY values in forward and the local dv in backward.
    tile = tl.program_id(0)
    head = tl.program_id(1)
    doc = tl.program_id(2)
    step: tl.constexpr = -1 if REVERSE else 1
    if RECEIVE:
        seq = nseq - 1 - doc if REVERSE else 0
    else:
        seq = doc if REVERSE else nseq - 1 - doc
    start = tl.load(Cu + seq)
    end = tl.load(Cu + seq + 1)
    base = tl.load(Offsets + seq)
    count = tl.cdiv(end - start, 64)
    row = tl.arange(0, 128)
    col = tile * BV + tl.arange(0, BV)
    pos = row[:, None] * 128 + col[None, :]
    span: tl.constexpr = H * 128 * 128
    stripe = head * 128 * 128
    flags: tl.constexpr = 2 * world * span
    ready = flags + (rank * H + head) * 4
    if BRIDGE:
        if tile >= 128 // BV:
            # Linear part of a multi-hop state transport. Match FLA's
            # float32 accumulator, including the order of reverse products.
            col_m = col - 128
            transform = (row[:, None] == col_m[None, :]).to(tl.float32)
            for i in range(count):
                chunk = count - 1 - i if REVERSE else i
                t = start + chunk * 64 + tl.arange(0, 64)
                off = (t[:, None] * H + head) * 128 + row[None, :]
                k = tl.load(K + off, t[:, None] < end, 0.0)
                w = tl.load(W + off, t[:, None] < end, 0.0)
                last = tl.minimum(start + (chunk + 1) * 64, end) - 1
                decay = tl.exp2(tl.load(G + (last * H + head) * 128 + row))
                if REVERSE:
                    prod = tl.dot(tl.trans(w), k)
                else:
                    prod = tl.dot(tl.trans(k), w)
                mat = tl.where(row[:, None] == row[None, :], decay[:, None], 0.0) - prod
                transform = tl.dot(mat, transform)
            for j in range(hops):
                dest = tl.load(Peers + rank + step * (j + 1)).to(tl.pointer_type(tl.float32))
                _publish(
                    dest, (2 * rank + 1) * span + stripe + pos - 128, ready + tile, transform, 2
                )
            return

    state = tl.full((128, BV), 0.0, tl.float32)
    if RECEIVE and doc == 0 and hops > 0:
        origin = rank - step * hops
        _wait(Inbox, flags + (origin * H + head) * 4 + tile)
        state = tl.load(Inbox + (2 * origin) * span + stripe + pos)
        _release(Inbox, flags + (origin * H + head) * 4 + tile)
        for j in range(1, hops):
            off_in = Inbox + 2 * (origin + step * j) * span + stripe
            remote = flags + ((origin + step * j) * H + head) * 4
            _wait(Inbox, remote + tile)
            _wait(Inbox, remote + 2)
            _wait(Inbox, remote + 3)
            trans = tl.load(off_in + span + row[:, None] * 128 + row[None, :])
            state = tl.dot(trans, state) + tl.load(off_in + pos)
            _release(Inbox, remote + tile)
            _release(Inbox, remote + 2)
            _release(Inbox, remote + 3)
    if REVERSE:
        # Use two 64-row accumulators to keep the reverse scan in registers.
        axis = tl.arange(0, 64)
        top, bottom = tl.split(tl.permute(tl.reshape(state, (2, 64, BV)), (1, 2, 0)))
        index = axis[:, None] * 128 + col[None, :]
        for i in range(count):
            chunk = count - 1 - i
            t = start + chunk * 64 + axis
            off = (t[:, None] * H + head) * 128
            valid = t[:, None] < end
            k0 = tl.load(K + off + axis[None, :], valid, 0.0)
            k1 = tl.load(K + off + 64 + axis[None, :], valid, 0.0)
            h0 = top.to(tl.bfloat16)
            h1 = bottom.to(tl.bfloat16)
            if not PUBLISH:
                ptr = States + (base + chunk) * span + stripe + index
                tl.store(ptr, h0)
                tl.store(ptr + 8192, h1)
            dv = tl.dot(k0, h0) + tl.dot(k1, h1)
            value = (dv + tl.load(U + off + col[None, :], valid, 0.0)).to(tl.bfloat16)
            if not PUBLISH:
                tl.store(Values + off + col[None, :], value, valid)
            last = tl.minimum(start + (chunk + 1) * 64, end) - 1
            gptr = G + (last * H + head) * 128 + axis
            dy = tl.load(DO + off + col[None, :], valid, 0.0)
            q0 = tl.load(Q + off + axis[None, :], valid, 0.0)
            w0 = tl.load(W + off + axis[None, :], valid, 0.0)
            q1 = tl.load(Q + off + 64 + axis[None, :], valid, 0.0)
            w1 = tl.load(W + off + 64 + axis[None, :], valid, 0.0)
            top = _combine(
                top,
                tl.exp2(tl.load(gptr)),
                tl.dot(tl.trans(q0), dy),
                tl.dot(tl.trans(w0), value),
                scale,
                PUBLISH,
            )
            bottom = _combine(
                bottom,
                tl.exp2(tl.load(gptr + 64)),
                tl.dot(tl.trans(q1), dy),
                tl.dot(tl.trans(w1), value),
                scale,
                PUBLISH,
            )
        state = tl.reshape(tl.permute(tl.join(top, bottom), (2, 0, 1)), (128, BV))
    else:
        for i in range(count):
            chunk = i
            t = start + chunk * 64 + tl.arange(0, 64)
            off = (t[:, None] * H + head) * 128
            valid = t[:, None] < end
            k = tl.load(K + off + row[None, :], valid, 0.0)
            w = tl.load(W + off + row[None, :], valid, 0.0)
            u = tl.load(U + off + col[None, :], valid, 0.0)
            last = tl.minimum(start + (chunk + 1) * 64, end) - 1
            decay = tl.exp2(tl.load(G + (last * H + head) * 128 + row))
            h = state.to(tl.bfloat16)
            if not BRIDGE:
                tl.store(States + (base + chunk) * span + stripe + pos, h)
            value = (u - tl.dot(w, h)).to(tl.bfloat16)
            update = tl.dot(tl.trans(k), value)
            if not BRIDGE:
                tl.store(Values + off + col[None, :], value, valid)
            state = state * decay[:, None] + update
    if PUBLISH:
        if doc == 0:
            for j in range(hops):
                dest = tl.load(Peers + rank + step * (j + 1)).to(tl.pointer_type(tl.float32))
                _publish(dest, (2 * rank) * span + stripe + pos, ready + tile, state, 1)


@functools.lru_cache(maxsize=None)
def _mailbox(group, device, heads):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up NVLink KDA eagerly before capturing a CUDA graph.")
    words = group.size() * 2 * heads * 128 * 128
    words += group.size() * heads * 4
    window = symm.empty(words, device=device, dtype=torch.float32)
    handle = symm.rendezvous(window, group)
    window[-group.size() * heads * 4 :].zero_()
    handle.barrier()
    ptrs = [handle.get_buffer(i, (words,), torch.float32).data_ptr() for i in range(group.size())]
    peers = torch.tensor(ptrs, dtype=torch.int64, device=device)
    return window, handle, peers, torch.cuda.current_stream(device)


def _scan(cp, idx, k, w, u, g, q=None, do=None):
    rev = do is not None
    group = cp.group
    n = len(cp.cu_seqlens) - 1
    heads = k.shape[2]
    incoming, outgoing = cp.pre_num_ranks, cp.post_num_ranks
    if rev:
        incoming, outgoing = outgoing, incoming
    bridge = n == 1 and bool(incoming and outgoing)
    free = n - int(incoming > 0)
    states = k.new_empty((1, len(idx), heads, 128, 128))
    values = torch.empty_like(u)
    offsets = prepare_chunk_offsets(cp.cu_seqlens, 64)
    window, _, peers, stream = _mailbox(group, k.device, heads)
    if stream != torch.cuda.current_stream(k.device):
        raise RuntimeError("Use a single CUDA stream per NVLink KDA process group.")
    args = (k, w, u, g, q, do, states, values, cp.cu_seqlens, offsets, window, peers, group.rank())
    bv = 64
    # Forward reuses the outgoing state for the local result when possible.
    # Reverse produces the outgoing summary, then scans all documents with
    # local rounding. Only the last document can have an incoming gradient.
    if (rev and outgoing) or (not rev and (free or bridge)):
        _state_scan[(128 // bv * (1 + int(bridge)), heads, 1 if rev else max(1, free))](
            *args,
            outgoing,
            n,
            group.size(),
            128**-0.5,
            heads,
            rev,
            False,
            bridge,
            bool(outgoing),
            bv,
            num_warps=8 if bridge else 4,
            num_stages=3 if bridge and not rev else 2,
        )
    if incoming or rev:
        _state_scan[(128 // bv, heads, n if rev else 1)](
            *args,
            incoming,
            n,
            group.size(),
            128**-0.5,
            heads,
            rev,
            True,
            False,
            False,
            bv,
            num_warps=4,
            num_stages=2,
        )
    return states, values


@triton.jit
def _output(QG, Values, A, State, Out, Cu, Idx, H: tl.constexpr, SCALE: tl.constexpr):
    chunk, head = tl.program_id(0), tl.program_id(1)
    seq = tl.load(Idx + 2 * chunk)
    start = tl.load(Cu + seq) + 64 * tl.load(Idx + 2 * chunk + 1)
    end = tl.load(Cu + seq + 1)
    row = tl.arange(0, 64)
    k = tl.arange(0, 128)
    t = start + row
    ptr = (t[:, None] * H + head) * 128 + k[None, :]
    valid = t[:, None] < end
    q = tl.load(QG + ptr, valid, 0.0)
    h = tl.load(State + (chunk * H + head) * 16384 + k[:, None] * 128 + k[None, :])
    v = tl.load(Values + ptr, valid, 0.0)
    a = tl.load(
        A + (t[:, None] * H + head) * 64 + row[None, :], valid & (row[:, None] >= row[None, :]), 0.0
    )
    out = tl.dot(q, h) * SCALE + tl.dot(a, v)
    tl.store(Out + ptr, out, valid)


class _PackedKDA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, raw, beta, a, bias, bound, cp):
        """Build WY factors once and retain the states needed by the adjoint."""
        idx = prepare_chunk_indices(cp.cu_seqlens, 64, cu_seqlens_cpu=cp.cu_seqlens_cpu)
        seq = dict(cu_seqlens=cp.cu_seqlens, chunk_indices=idx, chunk_size=64)
        scale = 128**-0.5
        g = kda_gate_chunk_cumsum(raw, a, dt_bias=bias, lower_bound=bound, scale=RCP_LN2, **seq)
        w, u, qg, kg, aq, ak = chunk_kda_fwd_intra(
            q, k, v, g, beta, scale, safe_gate=True, disable_recompute=True, **seq
        )
        h, values = _scan(cp, idx, kg, w, u, g)
        out = torch.empty_like(q)
        _output[(len(idx), q.shape[2])](
            qg, values, aq, h, out, cp.cu_seqlens, idx, q.shape[2], scale, num_warps=4
        )
        ctx.save_for_backward(q, k, v, raw, beta, a, bias, g, w, qg, kg, aq, ak, h, values, idx)
        ctx.cp = cp
        ctx.bound = bound
        return out

    @staticmethod
    def backward(ctx, dy):
        """Propagate through the last local document before differentiating each chunk."""
        q, k, v, raw, beta, a, bias, g, w, qg, kg, aq, ak, h, values, idx = ctx.saved_tensors
        cp = ctx.cp
        dy = dy.contiguous()
        seq = dict(cu_seqlens=cp.cu_seqlens, chunk_indices=idx, chunk_size=64)
        scale = 128**-0.5
        daq, dv = chunk_kda_bwd_dAv(q, k, values, dy, aq, scale, **seq)
        dh, dv = _scan(cp, idx, kg, w, dv, g, qg, dy)
        dq, dk, dv, db, dg, dak = chunk_kda_bwd_wy_dqkg_fused(
            q, k, v, values, g, beta, ak, h, dy, dh, dv, scale, **seq
        )
        dq, dk, db, dg = chunk_kda_bwd_intra(
            q, k, g, beta, daq, dak, dq, dk, db, dg, safe_gate=True, **seq
        )
        dg = chunk_local_cumsum(dg, reverse=True, **seq)
        dg, da, dbias = kda_gate_bwd(raw, a, bias, dg, ctx.bound)
        return dq.to(q), dk.to(k), dv.to(v), dg.to(raw), db.to(beta), da, dbias, None, None


def packed_kda(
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
    *,
    cudnn=False,
    save_states=False,
    persistent=False,
):
    """Run packed BF16 KDA with raw decay gates and optional in-grid QK normalization."""
    if not (
        q.ndim == 4
        and safe_gate
        and use_gate_in_kernel
        and lower_bound is not None
        and -5 <= lower_bound < 0
        and (persistent or not use_qk_l2norm_in_kernel)
        and initial_state is None
        and not output_final_state
        and cp_context is not None
        and cp_context.group is not None
        and cp_context.group.size() > 1
        and cp_context.cu_seqlens_cpu is not None
        and int(cp_context.cu_seqlens_cpu[-1]) == q.shape[1]
        and cu_seqlens is not None
        and q.shape[0] == 1
        and q.shape[-1] == 128
        and q.shape[1] > 0
        and q.shape[2] > 0
        and q.is_cuda
        and torch.cuda.get_device_capability(q.device)[0] == 10
        and all(
            t is not None and t.device == q.device
            for t in (k, v, g, beta, A_log, dt_bias, cp_context.cu_seqlens)
        )
        and beta.dtype in (torch.float32, torch.bfloat16)
        and A_log.dtype == dt_bias.dtype == torch.float32
        and all(t.shape == q.shape and t.dtype == torch.bfloat16 for t in (q, k, v, g))
        and beta.shape == q.shape[:-1]
        and A_log.numel() == q.shape[2]
        and dt_bias.numel() == q.shape[2] * 128
    ):
        raise ValueError(
            "Expected packed chunkwise CP KDA on SM10x with BF16 128-d heads and safe raw gates"
        )
    inputs = [t.contiguous() for t in (q, k, v, g, beta, A_log, dt_bias)]
    if persistent:
        if cudnn or save_states:
            raise ValueError("Persistent KDA always retains its own state tape.")
        from .kda_persistent import persistent_scan

        return persistent_scan(*inputs, cp_context, lower_bound, use_qk_l2norm_in_kernel)
    if cudnn:
        from .kda_scan import cudnn_scan

        return cudnn_scan(*inputs, cp_context, lower_bound, save_states)
    if save_states:
        raise ValueError("Saved states require cuDNN KDA.")
    return _PackedKDA.apply(*inputs, lower_bound, cp_context), None
