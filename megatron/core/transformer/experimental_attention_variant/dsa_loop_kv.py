# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Top-k metadata for a first-pass sparse MLA bank and a second-pass local bank."""

from typing import NamedTuple

import torch
from torch import Tensor

from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region


def compact_source_topk(
    indices: Tensor,
    lengths: Tensor | None,
    *,
    causal_ends: Tensor,
    causal_starts: Tensor | None = None,
    valid_rows: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Preserve the first pass's support, including its backend's padding convention."""
    if lengths is not None:
        # cuDNN already returns sorted, compacted rows with an explicit valid prefix.
        if valid_rows is not None:
            lengths = lengths.masked_fill(~valid_rows, 0)
            indices = indices.masked_fill(~valid_rows.unsqueeze(-1), -1)
        return indices, lengths
    # The reference and TileLang paths use -1 sentinels, potentially between valid entries.
    valid = (indices >= 0) & (indices < causal_ends.view(1, -1, 1))
    if causal_starts is not None:
        valid &= indices >= causal_starts.view(1, -1, 1)
    if valid_rows is not None:
        valid &= valid_rows.unsqueeze(-1)
    sentinel = torch.iinfo(torch.int32).max
    compacted = indices.int().masked_fill(~valid, sentinel).sort(dim=-1).values
    return compacted.masked_fill_(compacted == sentinel, -1), valid.sum(-1, dtype=torch.int32)


def _support_identity(value):
    if isinstance(value, Tensor):
        # A new view of precisely the same region may be used by a skip layer. Keep
        # the tensor alive in the pass and reject changed versions, offsets or strides.
        base = value if value._base is None else value._base
        return (
            "view",
            id(base),
            value._version,
            tuple(value.shape),
            value.stride(),
            value.storage_offset(),
            value.dtype,
            value.is_conj(),
            value.is_neg(),
        )
    if value is None or isinstance(value, (bool, int, str)):
        return ("value", value)
    return ("object", id(value))


def compact_loop_source_topk(
    loop_pass,
    indices,
    lengths,
    *,
    causal_ends,
    causal_starts=None,
    valid_rows=None,
    packed_layout=None,
):
    """Reuse a source selector's compact support for adjacent physical layers in this visit."""

    def build():
        return compact_source_topk(
            indices,
            lengths,
            causal_ends=causal_ends,
            causal_starts=causal_starts,
            valid_rows=valid_rows,
        )

    if lengths is None or valid_rows is None:
        return build()
    # A causal THD layout is defined by its document offsets, query mapping and row mask.
    # Its derived per-layer bounds are freshly materialized. Other layouts require
    # identity of the actual bounds and mask. No device reads occur during capture.
    geometry = (causal_ends, causal_starts, valid_rows) if packed_layout is None else packed_layout
    owners = (indices, lengths, *geometry)
    if any(
        isinstance(v, Tensor) and (v.layout != torch.strided or v.is_inference()) for v in owners
    ):
        return build()
    signature = tuple(_support_identity(v) for v in owners)
    return loop_pass.compact_source(signature, owners, build)


def two_bank_topk(
    indices: Tensor,
    lengths: Tensor,
    window_size: int,
    *,
    causal_ends: Tensor,
    bank_size: int,
    causal_starts: Tensor | None = None,
    valid_rows: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Join two sorted, disjoint index ranges in one compact prefix per batch/query."""
    batch, rows, k = indices.shape
    width = min(window_size, bank_size)
    if width < 1:
        raise ValueError("Two-bank DSA requires a nonempty sequence and a positive window")
    device = indices.device
    lengths = lengths.to(torch.int32)
    ends = causal_ends.to(torch.int32)
    offsets = torch.arange(width, dtype=torch.int32, device=device)
    window_starts = (ends - width).clamp_min(0)
    if causal_starts is not None:
        window_starts = torch.maximum(window_starts, causal_starts.to(torch.int32))
    local_ids = window_starts[:, None] + offsets
    # Offset the second bank by S: both versions of a token may appear in the softmax.
    local_ids = (local_ids + bank_size).masked_fill(local_ids >= ends[:, None], -1)

    joint = torch.full((batch, rows, k + width), -1, device=device, dtype=torch.int32)
    source_columns = torch.arange(k, dtype=torch.int32, device=device)
    joint[..., :k] = indices.masked_fill(source_columns >= lengths.unsqueeze(-1), -1)
    dest = (lengths.unsqueeze(-1) + offsets).long()
    joint.scatter_(-1, dest, local_ids.expand(batch, -1, -1))
    joint_lengths = lengths + (ends - window_starts).clamp_min(0)
    if valid_rows is not None:
        joint_lengths = joint_lengths.masked_fill(~valid_rows, 0)
        joint = joint.masked_fill(~valid_rows.unsqueeze(-1), -1)
    return joint, joint_lengths


def gather_zigzag_window_kv(key: Tensor, window: int, cp_group) -> Tensor:
    """Pack the two local chunks and their causal halos; backward sums remote tail gradients."""
    chunk = key.size(0) // 2
    halo = window - 1
    if halo == 0:
        return key
    local = key.unflatten(0, (2, chunk))
    tails = local[:, -halo:].reshape(-1, *key.shape[1:]).contiguous()
    size, rank = cp_group.size(), cp_group.rank()
    gathered = gather_from_sequence_parallel_region(tails, group=cp_group)
    gathered = gathered.unflatten(0, (size, 2, halo))
    parts = []
    for side, ordinal in enumerate((rank, 2 * size - 1 - rank)):
        if ordinal > 0:
            prev = ordinal - 1
            owner = min(prev, 2 * size - 1 - prev)
            parts.append(gathered[owner, int(prev >= size)])
        parts.append(local[side])
    return torch.cat(parts, dim=0)


def zigzag_window_positions(
    local_rows: int, cp_size: int, cp_rank: int, window: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Map compact second-bank offsets to global token positions for masking and selection."""
    positions, ends = _zigzag_window_rows(local_rows, cp_size, cp_rank, window, device)
    prefix = torch.arange(local_rows * cp_size, device=device, dtype=torch.int64)
    return torch.cat([prefix, *positions]), torch.cat(ends)


def _zigzag_window_rows(
    local_rows: int, cp_size: int, cp_rank: int, window: int, device: torch.device
) -> tuple[list[Tensor], list[Tensor]]:
    chunk = local_rows // 2
    positions = []
    ends = []
    offset = 0
    for ordinal in (cp_rank, 2 * cp_size - 1 - cp_rank):
        start = ordinal * chunk
        halo = min(start, window - 1)
        positions.append(
            torch.arange(start - halo, start + chunk, device=device, dtype=torch.int64)
        )
        first_end = offset + halo + 1
        ends.append(torch.arange(first_end, first_end + chunk, device=device, dtype=torch.int32))
        offset += halo + chunk
    return positions, ends


class PackedR2KV(NamedTuple):
    """Value-only inputs for reconstructing one packed two-bank attention call."""

    shard: Tensor
    window: Tensor
    reorder: Tensor
    cp_group: torch.distributed.ProcessGroup

    def resident_tensors(self) -> tuple[Tensor, Tensor, Tensor]:
        """Opt only these detached aliases out of fine-grained activation offload."""
        tensors = self.shard.detach(), self.window.detach(), self.reorder.detach()
        for tensor in tensors:
            tensor._do_not_offload = True
        return tensors

    @torch.no_grad()
    def rebuild_flat(self) -> Tensor:
        """Restore the forward order without adding a second gather adjoint."""
        prefix = gather_from_sequence_parallel_region(self.shard, group=self.cp_group)
        prefix = prefix.index_select(0, self.reorder)
        return torch.cat((prefix, self.window), dim=0).view(-1, prefix.size(-1))


def gather_packed_window_kv(key: Tensor, offsets: tuple[int, ...], window: int, cp_group) -> Tensor:
    """Fetch the preceding halo per packed document, with reduce-scatter of its adjoint.

    A short document can span multiple owner chunks within a single window.
    Gather that document in canonical order. The other documents keep their
    two local chunks and only the preceding W-1 tokens of each.
    """
    compact = []
    cp_size = cp_group.size()
    for start, end in zip(offsets, offsets[1:]):
        if end == start:
            continue
        doc = key[start // cp_size : end // cp_size]
        half = doc.size(0) // 2
        if window - 1 <= half:
            compact.append(gather_zigzag_window_kv(doc, window, cp_group))
        else:
            full = gather_from_sequence_parallel_region(doc.contiguous(), group=cp_group)
            pairs = full.unflatten(0, (cp_size, 2, half))
            compact.extend((pairs[:, 0].flatten(0, 1), pairs[:, 1].flip(0).flatten(0, 1)))
    return compact[0] if len(compact) == 1 else torch.cat(compact)


def packed_window_positions(
    offsets: tuple[int, ...], cp_size: int, cp_rank: int, window: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Absolute positions for the sparse+current banks and current-bank ends per local query."""
    positions = [torch.arange(offsets[-1], device=device, dtype=torch.int64)]
    ends = []
    current_offset = 0
    for start, end in zip(offsets, offsets[1:]):
        length = end - start
        if length == 0:
            continue
        local = length // cp_size
        half = local // 2
        if window - 1 <= half:
            rows, doc_ends = _zigzag_window_rows(local, cp_size, cp_rank, window, device)
        else:
            rows = [torch.arange(length, device=device, dtype=torch.int64)]
            doc_ends = [
                torch.arange(i * half + 1, (i + 1) * half + 1, dtype=torch.int32, device=device)
                for i in (cp_rank, 2 * cp_size - 1 - cp_rank)
            ]
        positions.extend(row + start for row in rows)
        ends.extend(doc_end + current_offset for doc_end in doc_ends)
        current_offset += sum(row.numel() for row in rows)
    return torch.cat(positions), torch.cat(ends)
