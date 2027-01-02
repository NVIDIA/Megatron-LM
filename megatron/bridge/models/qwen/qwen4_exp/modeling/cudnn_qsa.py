# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""cuDNN indexed QSA for Qwen4. The indexer selects document-local blocks."""

from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version

import torch
from packaging.version import Version
from torch import Tensor

from megatron.bridge.models.qwen.qwen4_exp.modeling.context_parallel import (
    ContextParallelLayout,
    gather_context_parallel,
)
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_kernels import expand_block_ids
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_packed import QueryShard
from megatron.core.context_parallel import (
    build_thd_cp_layout_plan,
    contiguous_to_zigzag,
    zigzag_to_contiguous,
)
from megatron.core.packed_seq_params import PackedSeqParams


@dataclass
class IndexedQSASelection:
    """Complete block IDs per local query and positions of the global keys."""

    block_ids: Tensor
    key_positions: Tensor
    all_selected: bool
    cp_layout: ContextParallelLayout | None
    cp_group: torch.distributed.ProcessGroup | None
    query_shard: QueryShard | None = None


@lru_cache(maxsize=1)
def _indexed_ops():
    # Keep cuDNN optional for the other backends. Older releases expose the
    # same symbols but lack 16Q/2KV and queries behind a longer KV prefix.
    try:
        if Version(version("nvidia-cudnn-frontend")) < Version("1.35.0"):
            raise ImportError
        from cudnn.ops import qsa_indexed_backward, qsa_indexed_forward
    except ImportError as error:
        raise ImportError(
            "cuDNN QSA requires nvidia-cudnn-frontend>=1.35.0 and the CUDA 13 "
            "build of nvidia-cutlass-dsl>=4.8.0."
        ) from error
    return qsa_indexed_forward, qsa_indexed_backward


class _IndexedQSA(torch.autograd.Function):
    """cuDNN's explicit backward consumes the unrounded FP32 output and log-sum-exp."""

    @staticmethod
    def forward(ctx, q, k, v, indices, cu_seqlens, scale, deterministic):
        forward, _ = _indexed_ops()
        out, out_fp32, lse = forward(q, k, v, indices, scale=scale)
        ctx.save_for_backward(q, k, v, out_fp32, lse, indices, cu_seqlens)
        ctx.scale = scale
        ctx.deterministic = deterministic
        return out

    @staticmethod
    def backward(ctx, grad_out):
        _, backward = _indexed_ops()
        q, k, v, out_fp32, lse, indices, cu_seqlens = ctx.saved_tensors
        dq, dk, dv = backward(
            grad_out.contiguous(),
            q,
            k,
            v,
            out_fp32,
            lse,
            indices,
            scale=ctx.scale,
            selection_mode="causal_topk",
            cu_seqlens=cu_seqlens,
            deterministic=ctx.deterministic,
        )
        return dq, dk, dv, None, None, None, None


def _token_indices(block_ids: Tensor, positions: Tensor, prefix_end: int) -> Tensor:
    """Expand each selected block, followed by the incomplete four-token causal tail."""
    rows = torch.arange(
        prefix_end - len(positions), prefix_end, device=positions.device, dtype=torch.int32
    )
    # Origins need not be multiples of four in a packed sequence.
    origins = rows - positions
    starts = (origins[:, None] + block_ids * 4).masked_fill_(block_ids < 0, -1)
    tail = rows + 1 - (positions + 1) % 4
    starts = torch.cat((starts, tail[:, None]), dim=1)
    indices = starts[:, :, None] + torch.arange(4, dtype=torch.int32, device=positions.device)
    # -1 marks unused index slots. No extra keys or values are materialized.
    indices.masked_fill_((starts[:, :, None] < 0) | (indices > rows[:, None, None]), -1)
    return indices.flatten(1)


def _cp_plan(layout: ContextParallelLayout, batch_size: int, group: torch.distributed.ProcessGroup):
    """Map rank-major zigzag rows to global, batch-major token positions."""
    width = layout.owner.numel()
    offsets = torch.arange(batch_size, device=layout.owner.device) * width
    per_rank = layout.gathered_index.argsort().view(layout.cp_size, 1, -1)
    rank_order = (per_rank + offsets[None, :, None]).flatten()
    return build_thd_cp_layout_plan(rank_order, batch_size * width, group)


def cudnn_qsa(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selection: IndexedQSASelection,
    packed_seq_params: PackedSeqParams | None,
    scale: float,
    deterministic: bool,
) -> Tensor:
    """Apply one indexed QSA call to a whole batch or packed CP shard.

    cuDNN infers the causal bound of each query from its row in the KV
    suffix. Zigzag queries must therefore move to contiguous shards, even
    when the selected IDs already refer to global keys.
    """
    if scale != 1 / 16 or selection.block_ids.size(1) != 512:
        raise ValueError("cuDNN QSA requires 512 four-token blocks and softmax scale 1/16.")
    is_thd = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
    group = selection.cp_group
    shard = selection.query_shard
    if selection.cp_layout is not None:
        # SM107 requires equal Q and KV lengths. All ranks must reject this
        # configuration before the first attention collective.
        if torch.cuda.get_device_capability(query.device) == (10, 7):
            raise NotImplementedError("cuDNN QSA with context parallelism requires SM100 or SM103.")
        if shard is not None:
            key = shard.gather(key, group)
            value = shard.gather(value, group)
        else:
            key = gather_context_parallel(key, selection.cp_layout, group)
            value = gather_context_parallel(value, selection.cp_layout, group)

    if is_thd:
        cu = packed_seq_params.cu_seqlens_q_padded
        if cu is None:
            cu = packed_seq_params.cu_seqlens_q
        cu = cu.to(device=query.device, dtype=torch.int32).contiguous()
    else:
        # cuDNN takes THD for both layouts. Flatten the complete batch once.
        length, batch = key.shape[:2]
        cu = torch.arange(batch + 1, device=query.device, dtype=torch.int32) * length
        query, key, value = (x.transpose(0, 1).flatten(0, 1) for x in (query, key, value))

    blocks = selection.block_ids
    start = 0
    end = key.size(0)
    if selection.cp_layout is not None:
        if shard is not None:
            start, end, cu = shard.start, shard.end, shard.cu_seqlens
            query = shard.to_contiguous(query, group)
            blocks = shard.to_contiguous(blocks, group)
        else:
            plan = _cp_plan(selection.cp_layout, selection.key_positions.size(0), group)
            end = (group.rank() + 1) * query.size(0)
            cu = cu.clamp_max(end)
            query = zigzag_to_contiguous(query, group, thd_plan=plan)
            blocks = zigzag_to_contiguous(blocks, group, thd_plan=plan)

    positions = selection.key_positions.flatten()[end - query.size(0) : end]
    indices = expand_block_ids(blocks, positions, end - start) if shard is not None else None
    if indices is None:
        indices = _token_indices(blocks, positions, end - start)
    out = _IndexedQSA.apply(
        query.contiguous(),
        key[start:end].contiguous(),
        value[start:end].contiguous(),
        indices,
        cu,
        scale,
        deterministic,
    )
    if shard is not None:
        out = shard.to_zigzag(out, group)
    elif selection.cp_layout is not None:
        out = contiguous_to_zigzag(out, group, thd_plan=plan)
    out = out.flatten(1)
    return out if is_thd else out.view(batch, -1, out.size(-1)).transpose(0, 1).contiguous()
