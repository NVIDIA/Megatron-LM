# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Distributed cuDNN KDA for contiguous shards of a packed sequence.

Only ranks entirely inside a document transmit a transition M. For the
forward update S -> S @ M + H the adjoint is dS -> dS @ M.T + G. Save M
once on the producing rank and send it with G in backward. Other ranks
only need a state vector per value row. Separate documents never interact.

The sender writes two tiles per matrix and head into each consumer's
symmetric memory. A state tile has one reader. Both row blocks read both
transition tiles. Publish all outgoing tiles before waiting for inputs.
"""

import torch
import triton
import triton.language as tl
from cudnn.linear_attention.ops.kda import (
    kda_bwd,
    kda_fwd,
    kda_summary,
    kimi_delta_attention_summary_bwd,
)

from .kda_gdr import _mailbox, _publish, _release, _wait


@triton.jit
def _send(
    X,
    M,
    Peers,
    rank,
    count,
    H: tl.constexpr,
    N: tl.constexpr,
    REVERSE: tl.constexpr,
    BRIDGE: tl.constexpr,
):
    """Publish one 64 by 128 tile to all ranks sharing the boundary document."""
    tile = tl.program_id(0)
    idx = tile * 8192 + tl.arange(0, 8192)
    if BRIDGE:
        if tile >= 2 * H:
            val = tl.load(M + idx - 16384 * H)
        else:
            val = tl.load(X + idx)
    else:
        val = tl.load(X + idx)
    step: tl.constexpr = -1 if REVERSE else 1
    flag = N * 2 * H * 16384 + rank * 4 * H + tile
    for i in range(count):
        peer = tl.load(Peers + rank + (i + 1) * step).to(tl.pointer_type(tl.float32))
        if tile < 2 * H:
            _publish(peer, rank * 2 * H * 16384 + idx, flag, val, 1)
        else:
            _publish(peer, rank * 2 * H * 16384 + idx, flag, val, 2)


@triton.jit
def _fold(Inbox, Out, rank, count, H: tl.constexpr, N: tl.constexpr, REVERSE: tl.constexpr):
    """Seed with the furthest rank and compose successive maps in recurrence order."""
    tile = tl.program_id(0)
    head = tile // 2
    step: tl.constexpr = -1 if REVERSE else 1
    flags: tl.constexpr = N * 2 * H * 16384
    row = tl.arange(0, 64)
    col = tl.arange(0, 128)
    pos = row[:, None] * 128 + col[None, :]
    offset = tile * 8192 + pos
    first = rank - count * step
    flag = flags + first * 4 * H + tile
    _wait(Inbox, flag)
    state = tl.load(Inbox + first * 2 * H * 16384 + offset)
    _release(Inbox, flag)
    for i in range(1, count):
        source = first + i * step
        base = source * 2 * H * 16384
        f = flags + source * 4 * H
        mf = f + 2 * H + 2 * head
        _wait(Inbox, mf)
        _wait(Inbox, mf + 1)
        m = tl.load(Inbox + base + (H + head) * 16384 + col[:, None] * 128 + col[None, :])
        _release(Inbox, mf)
        _release(Inbox, mf + 1)
        _wait(Inbox, f + tile)
        x = tl.load(Inbox + base + offset)
        _release(Inbox, f + tile)
        if REVERSE:
            state = tl.dot(state, tl.trans(m), input_precision="tf32") + x
        else:
            state = tl.dot(state, m, input_precision="tf32") + x
    tl.store(Out + offset, state)


def _exchange(cp, q, x, m, rev):
    """Return the initial state or terminal gradient, or None for a zero seed."""
    group = cp.group
    pre, post = cp.pre_num_ranks, cp.post_num_ranks
    if rev:
        pre, post = post, pre
    h = q.shape[1]
    inbox, _, peers, stream = _mailbox(group, q.device, h)
    if stream != torch.cuda.current_stream(q.device):
        raise RuntimeError("Run NVLink KDA on one stream per process group")
    if post:
        _send[(h * (4 if m is not None else 2),)](
            x, m, peers, group.rank(), post, h, group.size(), rev, m is not None, num_warps=8
        )
    if pre:
        state = q.new_empty(1, h, 128, 128, dtype=torch.float32)
        _fold[(2 * h,)](
            inbox, state, group.rank(), pre, h, group.size(), rev, num_warps=8, num_stages=1
        )
        return state
    return None


def _pad_state(x, num_docs, reverse=False):
    """cuDNN accepts one state per sequence. Keep only live rows across the autograd edge."""
    if x is None or x.shape[0] == num_docs:
        return x
    state = x.new_zeros((num_docs, *x.shape[1:]))
    state[-1 if reverse else 0].copy_(x[0])
    return state


class _Scan(torch.autograd.Function):
    """Apply cuDNN to each shard with peer-to-peer boundary states."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, a, dt, cp, bound, cache):
        """Calculate each boundary map once. Pass local initial states to cuDNN."""
        cu = cp.cu_seqlens
        flags = dict(a_log=a, dt_bias=dt, safe_gate=True, gate_lower_bound=bound)
        # The suffix starts a new document. Compute it before waiting
        # for the previous rank, and send its final state without a second
        # pass over the tail. Keep the full token extent for plan reuse.
        # Dense checkpoint rows need a single, ordered forward pass.
        # When the leading fragment dominates, the extra copy can cost
        # more than the avoided tail summary.
        prefix = int(cp.cu_seqlens_cpu[1])
        if not cache and cp.pre_num_ranks and len(cu) > 2 and prefix * 2 < q.shape[0]:
            cadence = 0
            transition = check = None
            out, final, _ = kda_fwd(
                q, k, v, g, beta, cu[1:], 128**-0.5, output_final_state=True, **flags
            )[:3]
            state = _exchange(cp, q, final[-1:], None, False)
            front = kda_fwd(q, k, v, g, beta, cu[:2], 128**-0.5, initial_state=state, **flags)[0]
            out[:prefix].copy_(front[:prefix])
        else:
            bridge = len(cp.cu_seqlens) == 2 and bool(cp.pre_num_ranks and cp.post_num_ranks)
            update = transition = None
            if cp.post_num_ranks:
                update, matrix = kda_summary(
                    k, v, g, beta, cu[-2:], output_transition=bridge, **flags
                )
                if bridge:
                    transition = matrix
            state = _exchange(cp, q, update, transition, False)
            cadence = 16 if cache else 0
            out, _, check = kda_fwd(
                q,
                k,
                v,
                g,
                beta,
                cu,
                128**-0.5,
                initial_state=_pad_state(state, len(cu) - 1),
                checkpoint_every_n_tokens=cadence,
                **flags,
            )[:3]
        ctx.save_for_backward(q, k, v, g, beta, a, dt, state, transition, check, cu)
        ctx.params = cp, bound, cadence
        return out

    @staticmethod
    def backward(ctx, do):
        """Apply the transposes of the saved maps without a second transition pass."""
        q, k, v, g, beta, a, dt, state, transition, check, cu = ctx.saved_tensors
        cp, bound, cadence = ctx.params
        flags = dict(a_log=a, dt_bias=dt, safe_gate=True, gate_lower_bound=bound)
        do = do.contiguous()
        update = None
        if cp.pre_num_ranks:
            update = kimi_delta_attention_summary_bwd(
                q, k, g, beta, do, cu[:2], scale=128**-0.5, **flags
            )
        ds = _exchange(cp, q, update, transition, True)
        dq, dk, dv, dg, db, _, da, dd = kda_bwd(
            do,
            q,
            k,
            v,
            g,
            beta,
            cu,
            128**-0.5,
            initial_state=_pad_state(state, len(cu) - 1),
            d_final_state=_pad_state(ds, len(cu) - 1, True),
            state_checkpoints=check if cadence else None,
            checkpoint_every_n_tokens=cadence,
            **flags,
        )
        return dq, dk, dv, dg, db, da, dd, None, None, None


def cudnn_scan(q, k, v, g, beta, A_log, dt_bias, cp, bound, cache):
    """Run cuDNN's packed recurrence with normalized Q/K and channel-wise raw gates."""
    xs = [x.squeeze(0) for x in (q, k, v, g, beta)]
    return (_Scan.apply(*xs, A_log, dt_bias.view(-1, 128), cp, bound, cache).unsqueeze(0), None)
