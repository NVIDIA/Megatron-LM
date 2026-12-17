# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Contiguous packed CSA row ownership, boundary exchange and indexer metadata."""

import math
from typing import Optional, Tuple

import torch
import torch.distributed as dist

from megatron.core.env_flags import env_flag
from megatron.core.fusions.fused_mla_yarn_rope_apply import fused_mla_rope_inplace
from megatron.core.models.common.embeddings.rope_utils import _apply_rotary_pos_emb_bshd

from . import packed_layout
from .packed_sparse_attention import indexer_topk
from .thd_utils import metadata_checks_enabled

# MCORE_DSV4_CP_HALO_ASYNC (read once at import; off by default): DSv4 attention joins its CP
# left-boundary (halo) exchange where the KV projection first reads the halo, instead of right
# after launching it, so that the Q projections overlap the forward SendRecv; the gradient
# exchange starts as soon as the halo's gradient is complete and overlaps the Q projections'
# backward. The SendRecv runs on the CP communicator's NCCL stream either way; only the join
# (an event wait) moves. See exchange_cp_boundary_hidden(async_op=True).
HALO_ASYNC = env_flag("MCORE_DSV4_CP_HALO_ASYNC", False)


def _thd_cp_position_ids(
    cu_seqlens_padded: torch.Tensor, global_start: int, local_rows: int
) -> torch.Tensor:
    """Map a consecutive CP row interval to positions within packed sequences."""
    global_rows = torch.arange(
        int(global_start),
        int(global_start) + int(local_rows),
        dtype=cu_seqlens_padded.dtype,
        device=cu_seqlens_padded.device,
    )
    sequence_ids = torch.bucketize(
        global_rows, cu_seqlens_padded[1:], out_int32=True, right=True
    ).clamp_max(cu_seqlens_padded.shape[0] - 2)
    sequence_starts = cu_seqlens_padded[sequence_ids]
    sequence_ends = cu_seqlens_padded[sequence_ids + 1]
    valid_rows = (global_rows >= sequence_starts) & (global_rows < sequence_ends)
    return torch.where(valid_rows, global_rows - sequence_starts, 0)


def apply_thd_cp_local_rope_fused(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    nope_dim: int,
    pos_dim: int,
    cu_seqlens_padded: torch.Tensor,
    global_start: int,
    inverse: bool = False,
    position_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply fused non-interleaved RoPE to local THD CP rows.

    ``position_ids``: the rows' positions if the caller already has them, equal to
    ``_thd_cp_position_ids(cu_seqlens_padded, global_start, x.shape[0])``, which is computed
    otherwise (MCORE_DSV4_CP_SHARED_ROPE_POSITIONS shares them between layers).
    """
    squeezed_batch = x.ndim == 4 and x.shape[1] == 1
    squeezed_head = x.ndim == 2
    rope_input = x.squeeze(1) if squeezed_batch else x
    rope_input = rope_input.unsqueeze(1) if squeezed_head else rope_input
    if inverse:
        # The fused kernel is in-place, but sparse-attention backward needs its original output.
        rope_input = rope_input.clone()
    if position_ids is None:
        position_ids = _thd_cp_position_ids(cu_seqlens_padded, global_start, x.shape[0])
    output = fused_mla_rope_inplace(
        rope_input,
        cos,
        sin,
        nope_dim,
        pos_dim,
        cu_seqlens_q=cu_seqlens_padded,
        inverse=inverse,
        remove_interleaving=True,
        position_ids=position_ids,
    )
    if squeezed_batch:
        return output.unsqueeze(1)
    if squeezed_head:
        return output.squeeze(1)
    return output


def apply_thd_cp_local_rope_unfused(
    x: torch.Tensor,
    rotary_pos_emb: torch.Tensor,
    nope_dim: int,
    pos_dim: int,
    cu_seqlens_padded: torch.Tensor,
    global_start: int,
    config,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply unfused RoPE to a consecutive interval of packed CP rows."""
    position_ids = _thd_cp_position_ids(cu_seqlens_padded, global_start, x.shape[0])
    freqs = torch.index_select(rotary_pos_emb, 0, position_ids.long())

    squeezed_batch = x.ndim == 4 and x.shape[1] == 1
    squeezed_head = x.ndim == 2
    rope_input = x.squeeze(1) if squeezed_batch else x
    rope_input = rope_input.unsqueeze(1) if squeezed_head else rope_input
    content, rotary = torch.split(rope_input, [nope_dim, pos_dim], dim=-1)
    rotary = _apply_rotary_pos_emb_bshd(
        rotary,
        freqs,
        rotary_interleaved=config.rotary_interleaved,
        mscale=1.0,
        mla_rotary_interleaved=True,
        inverse=inverse,
        mla_output_remove_interleaving=True,
    )
    output = torch.cat((content, rotary), dim=-1)
    if squeezed_batch:
        return output.unsqueeze(1)
    if squeezed_head:
        return output.squeeze(1)
    return output


def _receive_buffer(
    tensor: torch.Tensor, d_window: int, recv: Optional[torch.Tensor]
) -> torch.Tensor:
    """The tensor the left boundary is received into: ``recv`` if the caller provides one
    (MCORE_DSV4_CP_HALO_KV_BUFFER: rows of the KV projection's input buffer, already zero on
    CP rank 0, which receives nothing), else a new zero tensor."""
    shape = (d_window,) + tuple(tensor.shape[1:])
    if recv is None:
        return tensor.new_zeros(shape)
    if (
        tuple(recv.shape) != shape
        or recv.dtype != tensor.dtype
        or recv.device != tensor.device
        or not recv.is_contiguous()
    ):
        raise ValueError(
            f"DSv4 CP boundary receive buffer must be a contiguous {shape} {tensor.dtype} "
            f"tensor on {tensor.device}, got {tuple(recv.shape)} {recv.dtype} on {recv.device}"
        )
    return recv


class _LeftBoundaryExchange(torch.autograd.Function):
    """Exchange fixed left-boundary windows and scatter gradients back to senders."""

    @staticmethod
    def forward(
        ctx,
        tensor: torch.Tensor,
        d_window: int,
        cp_group: torch.distributed.ProcessGroup,
        recv: Optional[torch.Tensor] = None,
    ):
        """Receive fixed left-boundary hidden rows needed by this CP rank (into ``recv``, if
        given; see _receive_buffer)."""
        cp_size = cp_group.size()
        cp_rank = cp_group.rank()
        ctx.cp_group = cp_group
        ctx.d_window = d_window
        ctx.input_shape = tensor.shape
        if cp_size > 1 and tensor.shape[0] < d_window:
            raise RuntimeError(
                "DSv4 CP boundary exchange requires local rows >= D_window: "
                f"local_rows={tensor.shape[0]}, D_window={d_window}."
            )
        boundary = _receive_buffer(tensor, d_window, recv)

        ops = []
        if cp_rank > 0:
            ops.append(
                dist.P2POp(
                    dist.irecv, boundary, dist.get_global_rank(cp_group, cp_rank - 1), cp_group
                )
            )
        if cp_rank + 1 < cp_size:
            send_tail = tensor[-d_window:].contiguous()
            ops.append(
                dist.P2POp(
                    dist.isend, send_tail, dist.get_global_rank(cp_group, cp_rank + 1), cp_group
                )
            )
        for req in dist.batch_isend_irecv(ops) if ops else []:
            req.wait()
        return boundary

    @staticmethod
    def backward(ctx, grad_boundary: torch.Tensor):
        """Send boundary gradients back to ranks that own those hidden rows."""
        cp_group = ctx.cp_group
        cp_size = cp_group.size()
        cp_rank = cp_group.rank()
        d_window = ctx.d_window
        grad_input = grad_boundary.new_zeros(ctx.input_shape)

        ops = []
        if cp_rank > 0:
            send_grad = grad_boundary.contiguous()
            ops.append(
                dist.P2POp(
                    dist.isend, send_grad, dist.get_global_rank(cp_group, cp_rank - 1), cp_group
                )
            )
        if cp_rank + 1 < cp_size:
            recv_grad = grad_boundary.new_empty(grad_boundary.shape)
            ops.append(
                dist.P2POp(
                    dist.irecv, recv_grad, dist.get_global_rank(cp_group, cp_rank + 1), cp_group
                )
            )
        for req in dist.batch_isend_irecv(ops) if ops else []:
            req.wait()
        if cp_rank + 1 < cp_size:
            grad_input[-d_window:] = recv_grad
        return grad_input, None, None, None


class _AsyncBoundaryState:
    """The in-flight SendRecv of one asynchronous boundary exchange, shared by its two nodes.

    ``launch`` starts a batched SendRecv on the CP communicator's NCCL stream without waiting;
    ``wait`` makes the current stream wait for it (an event wait: no host synchronization, so
    it is capturable in CUDA graphs) and releases the tensors kept alive for it.
    """

    def __init__(self, cp_group: torch.distributed.ProcessGroup, d_window: int, input_shape):
        self.cp_group = cp_group
        self.d_window = d_window
        self.input_shape = input_shape
        self._works = None
        self._tensors = ()

    def launch(self, ops, tensors):
        """Start ``ops`` (the same P2P ops, in the same order, as _LeftBoundaryExchange)."""
        if self._works is not None:
            raise RuntimeError("DSv4 CP halo exchange launched again before its wait")
        self._works = dist.batch_isend_irecv(ops) if ops else []
        self._tensors = tensors

    def wait(self):
        """Join the in-flight exchange into the current stream; a no-op when none is in flight."""
        works, self._works, self._tensors = self._works, None, ()
        for work in works or []:
            work.wait()


class _AsyncLeftBoundaryStart(torch.autograd.Function):
    """_LeftBoundaryExchange split in two: this node launches, _AsyncLeftBoundaryWait joins.

    Forward starts the exchange and returns the receive buffer, which holds the boundary rows
    only after _AsyncLeftBoundaryWait. Backward joins the gradient exchange that
    _AsyncLeftBoundaryWait.backward started and scatters the received rows into a zero gradient
    of the full input, as _LeftBoundaryExchange.backward does.
    """

    @staticmethod
    def forward(
        ctx, tensor: torch.Tensor, state: _AsyncBoundaryState, recv: Optional[torch.Tensor] = None
    ):
        """Launch the receive of this rank's left boundary (into ``recv``, if given; see
        _receive_buffer) and the send of its tail rows."""
        cp_group = state.cp_group
        cp_size = cp_group.size()
        cp_rank = cp_group.rank()
        d_window = state.d_window
        ctx.state = state
        if cp_size > 1 and tensor.shape[0] < d_window:
            raise RuntimeError(
                "DSv4 CP boundary exchange requires local rows >= D_window: "
                f"local_rows={tensor.shape[0]}, D_window={d_window}."
            )
        boundary = _receive_buffer(tensor, d_window, recv)

        ops = []
        send_tail = None
        if cp_rank > 0:
            ops.append(
                dist.P2POp(
                    dist.irecv, boundary, dist.get_global_rank(cp_group, cp_rank - 1), cp_group
                )
            )
        if cp_rank + 1 < cp_size:
            send_tail = tensor[-d_window:].contiguous()
            ops.append(
                dist.P2POp(
                    dist.isend, send_tail, dist.get_global_rank(cp_group, cp_rank + 1), cp_group
                )
            )
        state.launch(ops, (boundary, send_tail))
        return boundary

    @staticmethod
    def backward(ctx, grad_received: torch.Tensor):
        """Join the gradient exchange; ``grad_received`` holds the right neighbour's rows."""
        state = ctx.state
        state.wait()
        cp_group = state.cp_group
        grad_input = grad_received.new_zeros(state.input_shape)
        if cp_group.rank() + 1 < cp_group.size():
            grad_input[-state.d_window :] = grad_received
        return grad_input, None, None


class _AsyncLeftBoundaryWait(torch.autograd.Function):
    """Join the exchange that _AsyncLeftBoundaryStart launched; start its gradient exchange.

    Every reader of the boundary rows must read this node's output, so that its backward runs
    once all of them have added their gradients. It then sends the gradient to the left
    neighbour and receives the right neighbour's without waiting, and returns the receive
    buffer as _AsyncLeftBoundaryStart's incoming gradient: autograd runs this node, created
    after the work that overlapped the forward exchange, before that work's backward, which
    then overlaps the gradient exchange up to _AsyncLeftBoundaryStart.backward.
    """

    @staticmethod
    def forward(ctx, boundary: torch.Tensor, state: _AsyncBoundaryState):
        """Make the current stream wait for the boundary rows."""
        state.wait()
        ctx.state = state
        return boundary

    @staticmethod
    def backward(ctx, grad_boundary: torch.Tensor):
        """Launch the gradient exchange of _LeftBoundaryExchange.backward, in the same order."""
        state = ctx.state
        cp_group = state.cp_group
        cp_size = cp_group.size()
        cp_rank = cp_group.rank()

        ops = []
        send_grad = recv_grad = None
        if cp_rank > 0:
            send_grad = grad_boundary.contiguous()
            ops.append(
                dist.P2POp(
                    dist.isend, send_grad, dist.get_global_rank(cp_group, cp_rank - 1), cp_group
                )
            )
        if cp_rank + 1 < cp_size:
            recv_grad = grad_boundary.new_empty(grad_boundary.shape)
            ops.append(
                dist.P2POp(
                    dist.irecv, recv_grad, dist.get_global_rank(cp_group, cp_rank + 1), cp_group
                )
            )
        state.launch(ops, (send_grad, recv_grad))
        # The last rank receives nothing; _AsyncLeftBoundaryStart.backward does not read the
        # gradient it gets then.
        return (grad_boundary if recv_grad is None else recv_grad), None


class PendingCPBoundary:
    """A CP left-boundary exchange in flight (``exchange_cp_boundary_hidden(async_op=True)``).

    ``wait()`` joins the exchange into the current stream (an event wait, capturable in CUDA
    graphs) and returns the boundary rows, shaped as the blocking exchange returns them. The
    first call adds the autograd node whose backward starts the gradient exchange; later calls
    return the same tensor. Every reader of the rows must use ``wait()``'s result: the gradient
    exchange starts once all of them have produced their gradients.
    """

    def __init__(self, pending: torch.Tensor, state: _AsyncBoundaryState, shape):
        self._pending = pending
        self._state = state
        self._shape = shape
        self._boundary = None

    def wait(self) -> torch.Tensor:
        """Return the joined boundary rows."""
        if self._boundary is None:
            boundary = _AsyncLeftBoundaryWait.apply(self._pending, self._state)
            self._boundary = boundary.reshape(self._shape)
            self._pending = None
        return self._boundary


def exchange_cp_boundary_hidden(
    hidden_states: torch.Tensor,
    compress_ratio: int,
    csa_window_size: int,
    cp_group: torch.distributed.ProcessGroup,
    async_op: bool = False,
    recv: Optional[torch.Tensor] = None,
) -> torch.Tensor | PendingCPBoundary:
    """Exchange hidden-state rows immediately left of this rank's token block.

    With ``async_op`` (MCORE_DSV4_CP_HALO_ASYNC), return a PendingCPBoundary instead of
    waiting: the caller joins it where it first reads the rows, and the gradient exchange
    overlaps the backward of the work done in between. The same SendRecvs carry the same
    rows either way. ``recv`` (MCORE_DSV4_CP_HALO_KV_BUFFER): a contiguous tensor of the
    returned shape to receive the rows into, which must hold zeros on CP rank 0; the returned
    rows then share its storage.
    """
    d_comp = 8 if compress_ratio == 4 else compress_ratio if compress_ratio > 1 else 0
    d_window = max(int(csa_window_size), d_comp)
    hidden_flat = hidden_states.view(hidden_states.shape[0], -1)
    shape = (d_window,) + tuple(hidden_states.shape[1:])
    recv_flat = None if recv is None else recv.view(d_window, -1)
    if async_op:
        state = _AsyncBoundaryState(cp_group, d_window, hidden_flat.shape)
        pending = _AsyncLeftBoundaryStart.apply(hidden_flat, state, recv_flat)
        return PendingCPBoundary(pending, state, shape)
    boundary_hidden = _LeftBoundaryExchange.apply(hidden_flat, d_window, cp_group, recv_flat)
    return boundary_hidden.reshape(shape)


def get_cp_compressor_capacity(local_rows: int, ratio: int) -> int:
    """Return the aligned per-rank capacity without reading device prefix contents."""
    halo = 8 if ratio == 4 else ratio
    alignment = 32 // math.gcd(32, ratio)
    capacity = max(1, (local_rows + halo) // ratio)
    return (capacity + alignment - 1) // alignment * alignment


def prepare_cp_compressor_input(
    hidden_local: torch.Tensor,
    boundary_hidden: torch.Tensor,
    cu_seqlens: torch.Tensor,
    global_start: int,
    cp_size: int,
    ratio: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build fixed-capacity compressor input for this rank's token block.

    Returns:
        ``hidden_compact``: rank-local compressor input, shape
            ``(compact_group_capacity * ratio, ...)``.
        ``compressed_group_ids``: original per-sequence compressed group id for each
            compact group, shape ``(compact_group_capacity,)``. For example,
            with ``ratio=4``, ``comp_id=3`` maps to RoPE position ``12``.
        ``compressed_position_ids``: precomputed RoPE positions, with padding
            groups mapped to position zero.
        ``cu_seqlens_compressed``: global sequence-major compressed prefixes.
        ``seq_to_rank_row``: map from global sequence-major compressed rows
            to their canonical rank-major all-gather rows.
            If rank 0 owns ``A0, A1`` and rank 1 owns ``B0, B1``, with four
            slots per rank, logical rows ``[A0, A1, B0, B1]`` are stored as
            ``[A0, A1, pad, pad | B0, B1, pad, pad]`` and map to ``[0, 1, 4, 5]``.
    """
    cp_size = int(cp_size)
    ratio = int(ratio)
    d_comp = 8 if ratio == 4 else ratio
    global_start = int(global_start)
    l_local = hidden_local.shape[0]
    c_cap = get_cp_compressor_capacity(l_local, ratio)
    return packed_layout.compact_compressor_input(
        hidden_local, boundary_hidden, cu_seqlens, global_start, ratio, d_comp, c_cap, cp_size
    )


@torch.compile
def build_cp_indexer_layout(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_compressed: torch.Tensor,
    global_start: int,
    local_rows: int,
    total_k_rows: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the indexer's packed local-Q/full-K metadata."""
    # Each real Q segment intersects its sequence with this rank's row interval,
    # while K keeps the sequence's full compressed segment. The final synthetic
    # segment owns the fixed-capacity K tail so the logical endpoint matches the
    # physical buffer. Causal offsets restore each non-empty local Q segment's
    # position in the original sequence.
    global_end = global_start + local_rows
    zero = torch.zeros((1,), dtype=cu_seqlens_q.dtype, device=cu_seqlens_q.device)
    local_starts = cu_seqlens_q[:-1].clamp_min(global_start)
    local_ends = cu_seqlens_q[1:].clamp_max(global_end)
    q_lens = (local_ends - local_starts).clamp_min(0)
    q_prefix = torch.cumsum(q_lens, dim=0, dtype=torch.int32)
    padding_q = (global_end - cu_seqlens_q[-1].clamp_min(global_start)).clamp_min(0)
    cu_q_topk = torch.cat((zero, q_prefix, (q_prefix[-1] + padding_q).view(1)))
    # The gathered K buffer has fixed CP capacity, which can exceed the number
    # of valid compressed rows. Assign its tail to the synthetic padding
    # segment so cu_k[-1] still matches the physical K tensor length.
    k_capacity_end = cu_seqlens_compressed.new_full((1,), total_k_rows)
    cu_k_topk = torch.cat((cu_seqlens_compressed, k_capacity_end))
    q_causal_offsets = torch.cat(
        (torch.where(q_lens > 0, local_starts - cu_seqlens_q[:-1], 0), zero)
    )
    return cu_q_topk, cu_k_topk, q_causal_offsets


def compute_cp_indexer_topk(
    q_indexer_local: torch.Tensor,
    weights_indexer_local: torch.Tensor,
    k_indexer_seq_major: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_compressed: torch.Tensor,
    global_start: int,
    ratio: int,
    topk_width: int,
    indexer_softmax_scale: float,
    max_seqlen_q: int,
) -> Tuple[Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Return local top-k and its local-Q/full-K packed layout."""
    topk_width = int(topk_width)
    if topk_width == 0 or k_indexer_seq_major.shape[0] == 0:
        return None, None
    max_seqlen_kv = int(max_seqlen_q) // int(ratio)

    global_start = int(global_start)
    l_local = q_indexer_local.shape[0]
    if weights_indexer_local.shape[0] != l_local:
        raise RuntimeError(
            "DSv4 CP indexer top-k expects weights rows to be "
            f"{l_local}, got {weights_indexer_local.shape[0]}."
        )

    cu_q_topk, cu_k_topk, q_causal_offsets = build_cp_indexer_layout(
        cu_seqlens_q, cu_seqlens_compressed, global_start, l_local, k_indexer_seq_major.shape[0]
    )

    if max_seqlen_kv == 0:
        topk = torch.full(
            (l_local, topk_width), -1, device=q_indexer_local.device, dtype=torch.int32
        )
        return topk, (cu_q_topk, cu_k_topk, q_causal_offsets)

    topk, _ = indexer_topk(
        q_indexer_local,
        k_indexer_seq_major,
        weights_indexer_local,
        topk=topk_width,
        ratio=ratio,
        indexer_softmax_scale=indexer_softmax_scale,
        cu_seqlens_q=cu_q_topk,
        cu_seqlens_kv=cu_k_topk,
        max_seqlen_q=int(max_seqlen_q),
        max_seqlen_kv=int(max_seqlen_kv),
        q_causal_offsets=q_causal_offsets,
    )
    return topk, (cu_q_topk, cu_k_topk, q_causal_offsets)


def validate_packed_inputs(packed_seq_params, config, cp_group):
    """Validate the static packed contract without modifying any process group.

    main represents a runtime CP1 microbatch with cp_group=None. Dynamic CP
    transitions are a separate integration; reject them instead of accidentally
    using a stale build-time group during forward or recompute.
    """
    if config.dsa_kernel_backend != "cudnn":
        raise ValueError("Packed DSv4 attention requires dsa_kernel_backend='cudnn'.")
    if config.deterministic_mode:
        raise NotImplementedError(
            "Packed DSv4 attention does not yet support deterministic_mode; "
            "deterministic THD/CP backward is tracked in #7921."
        )
    if packed_seq_params.qkv_format != "thd":
        raise ValueError("DSv4 packed attention requires qkv_format='thd'.")
    if cp_group is None:
        raise ValueError("DSv4 requires an explicit build-time CP process group, including CP1.")
    runtime_size = packed_seq_params.local_cp_size
    runtime_group = packed_seq_params.cp_group
    if runtime_size is not None:
        if runtime_size == 1 and runtime_group is not None:
            raise ValueError("Runtime CP1 metadata must use cp_group=None.")
        if runtime_size > 1 and (runtime_group is None or runtime_group.size() != runtime_size):
            raise ValueError("Runtime CP metadata must provide the matching process group.")
        if runtime_size != cp_group.size() or (runtime_size > 1 and runtime_group is not cp_group):
            raise ValueError(
                "DSv4 currently supports static CP; runtime group transitions are unsupported."
            )
    if cp_group.size() > 1 and config.attention_cp_layout != "contiguous":
        raise ValueError("DSv4 packed CP requires attention_cp_layout='contiguous'.")
    if packed_seq_params.max_seqlen_q is None or packed_seq_params.max_seqlen_kv is None:
        raise ValueError("Packed DSv4 requires host-known maximum query and KV sequence lengths.")
    q = packed_seq_params.cu_seqlens_q
    kv = packed_seq_params.cu_seqlens_kv
    if q is None or kv is None or q.ndim != 1 or q.shape != kv.shape or q.numel() < 2:
        raise ValueError("Packed DSv4 requires query and KV cumulative lengths for self attention.")
    for cu in (
        q,
        kv,
        packed_seq_params.cu_seqlens_q_padded,
        packed_seq_params.cu_seqlens_kv_padded,
    ):
        if cu is not None and (
            cu.shape != q.shape or cu.dtype != torch.int32 or cu.device != q.device
        ):
            raise ValueError(
                "Packed DSv4 cumulative lengths must be matching int32 tensors on one device."
            )

    # Device-side value checks are opt-in (MCORE_CSA2_DEVICE_CHECKS, see thd_utils).
    if metadata_checks_enabled(q.device) and q.data_ptr() != kv.data_ptr():
        torch._assert_async((q == kv).all(), "DSv4 packed CSA supports self attention only.")
    padded_q = packed_seq_params.cu_seqlens_q_padded
    padded_kv = packed_seq_params.cu_seqlens_kv_padded
    physical_q = q if padded_q is None else padded_q
    physical_kv = kv if padded_kv is None else padded_kv
    if metadata_checks_enabled(q.device) and physical_q.data_ptr() != physical_kv.data_ptr():
        torch._assert_async(
            (physical_q == physical_kv).all(),
            "Packed CSA requires matching physical Q/KV document boundaries.",
        )
