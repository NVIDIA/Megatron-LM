# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from typing import List, Optional, Tuple

import torch
from torch._utils import _flatten_dense_tensors

from ..fp8_utils import get_high_precision_storage_view, requantize_whole_params_from_high_precision
from ..optimizer.param_layout import ParamShard


def all_gather_v(
    local: torch.Tensor,
    sizes: List[int],
    group: torch.distributed.ProcessGroup,
    *,
    out: Optional[torch.Tensor] = None,
    async_op: bool = False,
) -> Tuple[List[torch.Tensor], Optional[torch.distributed.Work]]:
    """Gather flat tensors of the given per-rank sizes on a group supporting uneven all-gather.

    With a flat receive buffer, return views of its used prefix. Otherwise retain the local
    input and allocate one receive tensor per peer. For an async gather, wait on the returned
    work before using or overwriting the received tensors.
    """
    rank = group.rank()
    assert local.ndim == 1 and len(sizes) == group.size() and local.numel() == sizes[rank]
    if out is None:
        slots = [
            local if owner == rank else local.new_empty((size,)) for owner, size in enumerate(sizes)
        ]
    else:
        total = sum(sizes)
        assert out.ndim == 1 and out.is_contiguous() and out.numel() >= total
        assert out.dtype == local.dtype and out.device == local.device
        slots = list(out[:total].split(sizes))
        if local.numel():
            slots[rank].copy_(local.detach())
    work = torch.distributed.all_gather(slots, slots[rank], group=group, async_op=async_op)
    return slots, work


def _compact_param_gather_uses_grad_buffer(config) -> bool:
    """Whether a compact LayerWise all-gather receives into ``bucket.grad_data``.

    Configuring overlap selects gradient storage for all supported dtypes, even when the
    call is forced synchronous. With overlap off, only the MXFP8 setting selects it.
    """
    return config.overlap_param_gather or config.reuse_grad_buf_for_mxfp8_param_ag


def _layerwise_gather_sources(shards: List[ParamShard], quantized: bool) -> List[torch.Tensor]:
    """Stage exactly the intervals owned by this rank, using BF16 for quantized parents."""
    if not quantized:
        return [shard.select(get_high_precision_storage_view(shard.param)) for shard in shards]
    sources = []
    for shard in shards:
        master = getattr(shard.param, "main_param", None)
        if master is None or master.numel() != shard.numel:
            raise RuntimeError("Quantized gather requires the owner's local FP32 master interval.")
        sources.append(master.to(torch.bfloat16))
    return sources


@torch.no_grad()
def _copy_back_layerwise_gather(
    shards_by_rank: List[List[ParamShard]],
    gather_list: List[torch.Tensor],
    local_rank: int,
    quantized: bool,
) -> None:
    """Assemble gathered intervals, then publish each complete quantized parent once."""
    parent_values = {}
    for rank, shards in enumerate(shards_by_rank):
        offset = 0
        for shard in shards:
            value = gather_list[rank][offset : offset + shard.numel]
            offset += shard.numel
            if quantized:
                parent_values.setdefault(shard.param, []).append((shard.start, value))
            elif rank != local_rank:
                shard.select(get_high_precision_storage_view(shard.param)).copy_(
                    value.view(shard.shape)
                )
    if parent_values:
        params, values = [], []
        for param, parts in parent_values.items():
            parts.sort(key=lambda part: part[0])
            # Parts can be separated by other parents in the rank-major receive buffer.
            # Assemble the high-precision source, never quantized member tensors.
            source = parts[0][1] if len(parts) == 1 else torch.cat([value for _, value in parts])
            params.append(param)
            values.append(source.view(param.shape))
        requantize_whole_params_from_high_precision(params, values)


@torch.no_grad()
def start_layerwise_param_gather(
    shards_by_rank: List[List[ParamShard]],
    sizes: List[int],
    group: torch.distributed.ProcessGroup,
    quantized: bool,
    *,
    grad_buffer: Optional[torch.Tensor] = None,
    async_op: bool = False,
) -> Tuple[Optional[List[torch.Tensor]], Optional[torch.distributed.Work]]:
    """Pack owned intervals and start one gather per bucket or transport dtype."""
    if not any(sizes):
        return None, None
    rank = group.rank()
    if sizes[rank]:
        sources = _layerwise_gather_sources(shards_by_rank[rank], quantized)
        local = _flatten_dense_tensors(sources)
    else:
        first = next(shards[0].param for shards in shards_by_rank if shards)
        dtype = torch.bfloat16 if quantized else first.dtype
        local = torch.empty(0, device=first.device, dtype=dtype)
    out = grad_buffer.view(local.dtype) if grad_buffer is not None else None
    return all_gather_v(local, sizes, group, out=out, async_op=async_op)
