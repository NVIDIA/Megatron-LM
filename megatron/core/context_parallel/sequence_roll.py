# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Contiguous packed sequence rolls with explicit groups and differentiable boundary exchange."""

from typing import List, Optional, Sequence

import torch
import torch.distributed as dist


def _continuation_mask(tensor, packed_seq_params, cp_group, dims, sp_group=None):
    """Return the local rows whose next token belongs to the same packed segment."""
    rank = cp_group.rank() if cp_group is not None else 0
    if sp_group is not None:
        rank = rank * sp_group.size() + sp_group.rank()
    length = tensor.shape[dims]
    real = packed_seq_params.cu_seqlens_q.to(device=tensor.device)
    physical = packed_seq_params.cu_seqlens_q_padded
    physical = real if physical is None else physical.to(device=tensor.device)
    rows = torch.arange(rank * length, (rank + 1) * length, device=tensor.device)
    if real.numel() == 1:
        return torch.ones_like(rows, dtype=torch.bool)
    seq = torch.bucketize(rows, physical[1:], right=True)
    in_pack = seq < physical.numel() - 1
    seq = seq.clamp_max(physical.numel() - 2)
    ends = physical[seq] + (real[1:] - real[:-1])[seq]
    valid = ~in_pack | ((rows >= physical[seq]) & (rows + 1 < ends))
    return valid


def exchange_neighbor_tokens(
    tokens: Sequence[torch.Tensor],
    group: Optional[torch.distributed.ProcessGroup],
    directions: Sequence[int],
    *,
    wrap: bool = False,
) -> List[Optional[torch.Tensor]]:
    """Exchange boundary tokens with neighbors, preserving each token's shape and dtype.

    Each direction is -1 (send left, receive right) or +1 (send right, receive left).
    Missing neighbors return None unless wrap is enabled. Callers own boundary fills
    and autograd; this helper only performs communication on the supplied group.

    All tokens go out in one all-to-all on the group instead of batched point-to-point
    sends. Those would be the only P2P ops on the CP communicator, so NCCL would connect
    them lazily inside the first roll, which can deadlock when the group spans nodes.
    Each rank sends only to and receives only from the neighbors its directions name,
    so the buffers hold just the exchanged tokens. Every rank of the group must pass
    the same token shapes and dtypes.

    For example, three ranks, one token each, ``directions=(-1,)`` (send left, receive
    from the right neighbor)::

        rank                    0          1          2
        tokens                 [a]        [b]        [c]
        sends to (rank - 1)    None         0          1
        source (rank + 1)       1          2          3 -> None (no right neighbor)
        returned               [b]        [c]       [None]

    With ``wrap=True`` rank 0 also sends to rank 2, whose source wraps to rank 0, so
    rank 2 returns ``[a]``.

    Several tokens of mixed dtypes share the one all-to-all as raw bytes. A rank's
    message to a peer holds the tokens bound there, in token order; ``all_to_all_single``
    lays messages out by peer rank, and every rank uses the same token order, so each
    received token is found from its source rank and the tokens before it::

        send = [ bytes for rank 0 | bytes for rank 1 | ... ]   # input_split_sizes
        recv = [ bytes from rank 0 | bytes from rank 1 | ... ] # output_split_sizes
        returned[i] = recv[start of sources[i]'s bytes + bytes of the earlier tokens
                      from that source : ... + nbytes_i], viewed back as tokens[i]
    """
    rank = group.rank() if group is not None else 0
    size = group.size() if group is not None else 1

    def neighbor(offset):
        peer = rank + offset
        if wrap:
            peer %= size
        return peer if 0 <= peer < size else None

    destinations = [neighbor(direction) for direction in directions]
    sources = [neighbor(-direction) for direction in directions]
    if size == 1 or not tokens:
        return [
            None if source is None else token.detach().clone(memory_format=torch.contiguous_format)
            for token, source in zip(tokens, sources)
        ]

    # Exchange raw bytes so tokens of different dtypes (bool included) share one collective.
    # Copy into fresh buffers: a size-1 slice can be "contiguous" with a non-unit stride.
    payload = [
        token.detach().clone(memory_format=torch.contiguous_format).view(-1).view(torch.uint8)
        for token in tokens
    ]
    send_splits, recv_splits = [0] * size, [0] * size
    for data, destination, source in zip(payload, destinations, sources):
        if destination is not None:
            send_splits[destination] += data.numel()
        if source is not None:
            recv_splits[source] += data.numel()
    # Sort by destination rank; the stable sort keeps token order within a peer's message.
    outgoing = sorted(
        (index for index, destination in enumerate(destinations) if destination is not None),
        key=lambda index: destinations[index],
    )
    send = torch.cat([payload[index] for index in outgoing]) if outgoing else payload[0][:0]
    recv = send.new_empty(sum(recv_splits))
    dist.all_to_all_single(
        recv, send, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=group
    )
    cursor, start = [], 0
    for split in recv_splits:
        cursor.append(start)
        start += split
    received = []
    for token, source, data in zip(tokens, sources, payload):
        out = None
        if source is not None:
            # Clone first so the dtype view starts at an aligned storage offset.
            out = recv[cursor[source] : cursor[source] + data.numel()].clone()
            out = out.view(token.dtype).view(token.shape)
            cursor[source] += data.numel()
        received.append(out)
    return received


class _RollLeft(torch.autograd.Function):
    """One differentiable left roll, including the reverse neighbor exchange."""

    @staticmethod
    def forward(ctx, tensor, group, dims, sp_group):
        """Shift local values and receive the next rank's first row."""
        ctx.group, ctx.dims, ctx.sp_group = group, dims, sp_group
        result = torch.roll(tensor, -1, dims)
        boundary = tensor.select(dims, 0)
        if sp_group is None or sp_group.rank() == 0:
            (boundary,) = exchange_neighbor_tokens((boundary,), group, (-1,))
            if boundary is None:
                boundary = torch.zeros_like(tensor.select(dims, 0))
        # Owners are ordered CP rank first, then SP rank. Relay the next CP
        # shard's first token from SP rank zero to the last SP rank.
        if sp_group is not None and sp_group.size() > 1:
            (boundary,) = exchange_neighbor_tokens((boundary,), sp_group, (-1,), wrap=True)
        result.select(dims, -1).copy_(boundary)
        return result

    @staticmethod
    def backward(ctx, grad):
        """Return the boundary gradient to its original token owner."""
        group, dims, sp_group = ctx.group, ctx.dims, ctx.sp_group
        result = torch.roll(grad, 1, dims)
        boundary = grad.select(dims, -1)
        if sp_group is not None and sp_group.size() > 1:
            (boundary,) = exchange_neighbor_tokens((boundary,), sp_group, (1,), wrap=True)
        if sp_group is None or sp_group.rank() == 0:
            (boundary,) = exchange_neighbor_tokens((boundary,), group, (1,))
            if boundary is None:
                boundary = torch.zeros_like(grad.select(dims, -1))
        result.select(dims, 0).copy_(boundary)
        return result, None, None, None


def roll_contiguous(tensor, dims, cp_group, packed_seq_params=None, fill_value=0, *, sp_group=None):
    """Roll a contiguous shard by one, preserving real document boundaries.

    With sequence parallelism, each CP shard is further split in SP rank order.
    Both boundary exchanges are differentiable and use the supplied groups.
    Slots after the final physical boundary form a trailing segment.
    """
    if tensor.shape[dims] == 0:
        return tensor.clone()
    cp_size = cp_group.size() if cp_group is not None else 1
    sp_size = sp_group.size() if sp_group is not None else 1
    if cp_size == sp_size == 1:
        result = torch.roll(tensor, -1, dims)
        result.select(dims, -1).fill_(fill_value)
    else:
        result = _RollLeft.apply(tensor, cp_group, dims, sp_group)
        if fill_value != 0:
            last_cp = cp_group is None or cp_group.rank() == cp_size - 1
            last_sp = sp_group is None or sp_group.rank() == sp_size - 1
            if last_cp and last_sp:
                result.select(dims, -1).fill_(fill_value)
    if packed_seq_params is None:
        return result
    valid = _continuation_mask(tensor, packed_seq_params, cp_group, dims, sp_group)
    shape = [1] * tensor.ndim
    shape[dims] = tensor.shape[dims]
    return result.masked_fill_(~valid.view(shape), fill_value)


def roll_contiguous_fields(tensors, cp_group, packed_seq_params=None, fill_values=None):
    """Roll non-differentiable token fields together, preserving each dtype and fill value.

    This batches one depth's IDs/positions/masks; activations continue to use the
    differentiable roll above.
    """
    present = [tensor for tensor in tensors if tensor is not None]
    if not present:
        return tuple(tensors)
    reference = present[0]
    length = reference.shape[-1]
    if any(
        t.requires_grad or t.shape[-1] != length or t.device != reference.device for t in present
    ):
        raise ValueError("Token fields require matching sequence lengths/devices and no gradients.")
    if fill_values is None:
        fill_values = (0,) * len(tensors)
    if len(fill_values) != len(tensors):
        raise ValueError("Each token field needs one fill value.")
    if length == 0:
        return tuple(None if t is None else t.clone() for t in tensors)
    invalid = (
        ~_continuation_mask(reference, packed_seq_params, cp_group, -1)
        if packed_seq_params is not None
        else None
    )
    boundaries = exchange_neighbor_tokens(
        [tensor[..., 0] for tensor in present], cp_group, [-1] * len(present)
    )
    received = iter(boundaries)
    outputs = []
    for tensor, fill in zip(tensors, fill_values):
        if tensor is None:
            outputs.append(None)
            continue
        result = torch.roll(tensor, -1, -1)
        boundary = next(received)
        if boundary is not None:
            result[..., -1].copy_(boundary)
        else:
            result[..., -1].fill_(fill)
        if invalid is not None:
            result.masked_fill_(invalid, fill)
        outputs.append(result)
    return tuple(outputs)
