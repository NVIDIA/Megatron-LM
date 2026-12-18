# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fixed-shape THD context-parallel layout conversion for CUDA graph replay.

The eager zigzag <-> contiguous conversion in ``conversion.py`` exchanges the chunks of every
packed sequence with a variable-split all-to-all whose split sizes are read from ``cu_seqlens``
on the host. A CUDA graph records those splits as constants, so a captured eager conversion is
only right for the pack it was captured with. The graph path here all-gathers the CP shards
instead, which has a fixed shape, and selects this rank's rows of the gathered tensor with a
permutation computed on the device from the live ``cu_seqlens`` buffer. The permutation is
recomputed on every replay, so the captured communication stays valid for every pack that fits
the graph's token capacity; the gather moves ``cp_size`` times the data of the all-to-all, which
is the price of a shape-independent capture.

A rank's zigzag and contiguous shards hold the same number of tokens and both layouts are
permutations of one global token order, so the conversion is a bijection on rows: the backward
applies the inverse permutation to the all-gathered output gradient and needs no reduction.
"""

from typing import Optional, Tuple

import torch

from megatron.core.context_parallel_layout.types import CpPartitionMode
from megatron.core.utils import nvtx_range

_PARTITION_MODES = ("zigzag", "contiguous")


def _packed_layout_indices(
    cu_seqlens: torch.Tensor, local_tokens: int, cp_size: int, cp_rank: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the row permutations that select one rank's zigzag and contiguous shards.

    Both index tensors address the rank-major concatenation (all-gather order) of every rank's
    shard in the *other* layout:

    * ``to_zigzag[p]`` is the row of the gathered contiguous shards, i.e. the global token
      position, held by local zigzag slot ``p``;
    * ``to_contiguous[p]`` is the row ``rank * local_tokens + slot`` of the gathered zigzag shards
      that holds global token ``cp_rank * local_tokens + p``.

    ``cu_seqlens`` holds the global boundaries of the pack, padded with zero-length tail
    sequences (entries equal to the capacity) to a static length. The caller has validated on
    the host that it starts at 0, is non-decreasing, ends at ``cp_size * local_tokens`` and that
    every sequence length is a multiple of ``2 * cp_size``. Only fixed-shape device ops are used,
    so the result follows the live buffer contents when it is recorded in a CUDA graph.
    """
    cu = cu_seqlens.to(torch.long)
    positions = torch.arange(local_tokens, device=cu.device, dtype=torch.long)

    # Zigzag slot -> global position. A zigzag shard lists the sequences in pack order with
    # seq_len / cp_size tokens each, so sequence i starts at local slot cu[i] // cp_size and the
    # scaled boundaries locate the sequence of every slot. The first half of a sequence's local
    # slots is chunk cp_rank, the second half is chunk 2 * cp_size - 1 - cp_rank.
    seq = torch.searchsorted(cu[1:] // cp_size, positions, right=True)
    bos = cu[seq]
    half = (cu[seq + 1] - bos) // (2 * cp_size)
    within = positions - bos // cp_size
    second_half = (within >= half).to(torch.long)
    chunk = cp_rank + second_half * (2 * cp_size - 1 - 2 * cp_rank)
    to_zigzag = bos + chunk * half + within % half

    # Global position -> rank-major zigzag row. Chunk b of a sequence belongs to rank
    # min(b, 2 * cp_size - 1 - b), as its first (b < cp_size) or second half of that sequence's
    # local slots.
    global_positions = positions + cp_rank * local_tokens
    seq = torch.searchsorted(cu[1:], global_positions, right=True)
    bos = cu[seq]
    half = (cu[seq + 1] - bos) // (2 * cp_size)
    offset = global_positions - bos
    chunk = offset // half
    source_rank = torch.minimum(chunk, 2 * cp_size - 1 - chunk)
    source_slot = bos // cp_size + (chunk >= cp_size) * half + offset % half
    to_contiguous = source_rank * local_tokens + source_slot
    return to_zigzag, to_contiguous


def _gather_and_select(
    value: torch.Tensor, indices: torch.Tensor, group: torch.distributed.ProcessGroup
) -> torch.Tensor:
    """All-gather the CP shards of ``value`` along dim 0 and select the rows in ``indices``."""
    value = value.contiguous()
    gathered = value.new_empty((value.shape[0] * group.size(), *value.shape[1:]))
    torch.distributed.all_gather_into_tensor(gathered, value, group=group)
    return gathered.index_select(0, indices)


class _GraphPackedLayout(torch.autograd.Function):
    """Fixed-shape zigzag/contiguous conversion of packed THD rows across a CP group."""

    @staticmethod
    def forward(ctx, value, cu_seqlens, group, to_zigzag):
        """Gather every rank's shard and select this rank's rows of the target layout."""
        zigzag, contiguous = _packed_layout_indices(
            cu_seqlens, value.shape[0], group.size(), group.rank()
        )
        indices, inverse = (zigzag, contiguous) if to_zigzag else (contiguous, zigzag)
        ctx.save_for_backward(inverse)
        ctx.group = group
        return _gather_and_select(value, indices, group)

    @staticmethod
    def backward(ctx, grad_output):
        """Route the output gradient back to the source rows with the inverse permutation."""
        (inverse,) = ctx.saved_tensors
        return _gather_and_select(grad_output, inverse, ctx.group), None, None, None


def convert_graph_packed_layout(
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    group: torch.distributed.ProcessGroup,
    seq_dim: int,
    target_partition_mode: CpPartitionMode,
    *,
    source_partition_mode: Optional[CpPartitionMode] = None,
) -> torch.Tensor:
    """Convert a packed THD tensor between the zigzag and contiguous CP layouts with fixed shapes.

    ``value`` is this rank's shard with the tokens on ``seq_dim``, ``cu_seqlens`` the global
    boundary buffer of the pack (int32 or int64, padded with zero-length tail sequences to its
    static length) and ``group`` the CP group. ``source_partition_mode`` defaults to the layout
    that is not the target; both must be ``"zigzag"`` or ``"contiguous"``. The token count per
    rank is static: every sequence length must be divisible by ``2 * cp_size`` and the pack must
    fill ``cp_size * value.shape[seq_dim]`` tokens, which the caller validates on the host before
    a graph replay (``PackedSeqParams.cu_seqlens_validated``).

    The gather costs more traffic than the eager variable-split all-to-all, but the captured
    communication remains valid for every pack in the graph bank because the row permutation is
    rebuilt from the live ``cu_seqlens`` buffer on every replay. The backward applies the inverse
    permutation, a bijection, so duplicated rows never need to be reduced.
    """
    if target_partition_mode not in _PARTITION_MODES:
        raise ValueError(
            f"Unsupported target CP partition mode {target_partition_mode!r} for the graph-safe "
            f"THD layout conversion; expected one of {_PARTITION_MODES}."
        )
    if source_partition_mode is None:
        source_partition_mode = "contiguous" if target_partition_mode == "zigzag" else "zigzag"
    elif source_partition_mode not in _PARTITION_MODES:
        raise ValueError(
            f"Unsupported source CP partition mode {source_partition_mode!r} for the graph-safe "
            f"THD layout conversion; expected one of {_PARTITION_MODES}."
        )
    if cu_seqlens.dim() != 1:
        raise ValueError(f"cu_seqlens must be 1-D, got shape {tuple(cu_seqlens.shape)}.")
    if source_partition_mode == target_partition_mode or group.size() == 1:
        return value

    conversion_name = f"{source_partition_mode}_to_{target_partition_mode}"
    with nvtx_range(f"cp_layout/thd/graph/{conversion_name}"):
        moved = value.movedim(seq_dim, 0) if seq_dim != 0 else value
        converted = _GraphPackedLayout.apply(
            moved, cu_seqlens, group, target_partition_mode == "zigzag"
        )
        return converted.movedim(0, seq_dim).contiguous() if seq_dim != 0 else converted
