# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Head-parallel Context Parallelism for MemT-1.0-Pro memory branches.

All distributed collectives accept an explicit ``torch.distributed.ProcessGroup``
sourced from ``ProcessGroupCollection`` rather than reading global ``parallel_state``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from megatron.bridge.models.memt.modeling.layout import MemTLayout
from megatron.bridge.models.memt.modeling.memory_block import MemTMemoryBlock, MemTMemoryOutput


def _mm_fp32(a: Tensor, b: Tensor) -> Tensor:
    if a.is_cuda and a.dtype in (torch.float16, torch.bfloat16) and b.dtype == a.dtype:
        return torch.mm(a, b, out_dtype=torch.float32)
    dtype = torch.promote_types(a.dtype, torch.float32)
    return a.to(dtype).mm(b.to(dtype))


class _InputGradientAccumulator:
    """Per-forward FP32 accumulator for input gradients across head-sharded projections."""

    def __init__(self) -> None:
        self.value: Tensor | None = None

    def add(self, grad: Tensor) -> None:
        """Accumulate a partial FP32 input gradient tensor."""
        if self.value is None:
            self.value = grad
        else:
            self.value.add_(grad)

    def take(self) -> Tensor | None:
        """Return and clear the accumulated FP32 input gradient."""
        value, self.value = self.value, None
        return value

    def project(self, hidden: Tensor, weights: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        """Run a fused head-sharded linear projection linked to this accumulator."""
        return _ProjectHeadInputs.apply(hidden, self, *weights)


class _ProjectHeadInputs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: Tensor, owner: _InputGradientAccumulator, *weights: Tensor):
        ctx.owner = owner
        ctx.save_for_backward(hidden, *weights)
        fused = F.linear(hidden, torch.cat(weights, dim=0))
        return fused.split(tuple(w.shape[0] for w in weights), dim=-1)

    @staticmethod
    def backward(ctx, *gradients):
        hidden, *weights = ctx.saved_tensors
        flat = hidden.reshape(-1, hidden.shape[-1])
        weight_grads: list[Tensor | None] = []
        input_grads: list[Tensor] = []
        input_weights: list[Tensor] = []
        for idx, (grad, weight) in enumerate(zip(gradients, weights)):
            if grad is None or weight.shape[0] == 0:
                weight_grads.append(None)
                continue
            g = grad.reshape(-1, grad.shape[-1])
            if ctx.needs_input_grad[0]:
                input_grads.append(g)
                input_weights.append(weight)
            weight_grads.append(g.t().mm(flat) if ctx.needs_input_grad[idx + 2] else None)
        if input_grads:
            g_all = input_grads[0] if len(input_grads) == 1 else torch.cat(input_grads, dim=1)
            w_all = input_weights[0] if len(input_weights) == 1 else torch.cat(input_weights, dim=0)
            ctx.owner.add(_mm_fp32(g_all, w_all))
        return None, None, *weight_grads


class _GatherContiguousSequence(torch.autograd.Function):
    """All-gather local ``[T_local, H]`` slices into ``[1, T_real, H]`` with FP32 reduce-scatter."""

    @staticmethod
    def forward(
        ctx,
        local_hidden: Tensor,
        group: dist.ProcessGroup,
        real_tokens: int,
        owner: _InputGradientAccumulator,
    ) -> Tensor:
        local = local_hidden.reshape(-1, local_hidden.shape[-1]).contiguous()
        ctx.group = group
        ctx.owner = owner
        ctx.real_tokens = real_tokens
        ctx.local_shape = local.shape
        ctx.orig_shape = local_hidden.shape
        ctx.dtype = local_hidden.dtype
        ctx.device = local_hidden.device
        ctx.cp_size = dist.get_world_size(group)
        ctx.set_materialize_grads(False)
        full = local.new_empty(local.shape[0] * ctx.cp_size, local.shape[1])
        dist.all_gather_into_tensor(full, local, group=group)
        return full[:real_tokens].unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output: Tensor | None):
        partial = ctx.owner.take()
        acc_dtype = torch.promote_types(ctx.dtype, torch.float32)
        if grad_output is not None:
            direct = grad_output.reshape(ctx.real_tokens, ctx.local_shape[1]).to(acc_dtype)
            partial = direct if partial is None else partial.add_(direct)
        padded = ctx.local_shape[0] * ctx.cp_size
        if partial is None:
            partial = torch.zeros(padded, ctx.local_shape[1], dtype=acc_dtype, device=ctx.device)
        elif padded != ctx.real_tokens:
            partial = F.pad(partial, (0, 0, 0, padded - ctx.real_tokens))
        local = partial.new_empty(ctx.local_shape)
        dist.reduce_scatter_tensor(
            local, partial.contiguous(), op=dist.ReduceOp.SUM, group=ctx.group
        )
        return local.to(ctx.dtype).view(ctx.orig_shape), None, None, None


class _HeadColumnsToContiguousSequence(torch.autograd.Function):
    """All-to-all converting head shard ``[T_real, H_local*D]`` to ``[T_local, H*D]``."""

    @staticmethod
    def forward(ctx, columns: Tensor, group: dist.ProcessGroup, padded_tokens: int) -> Tensor:
        cp_size = dist.get_world_size(group)
        ctx.group = group
        ctx.cp_size = cp_size
        ctx.real_tokens = columns.shape[0]
        send = (
            F.pad(columns, (0, 0, 0, padded_tokens - columns.shape[0])).contiguous()
            if padded_tokens > columns.shape[0]
            else columns.contiguous()
        )
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=group)
        local_tokens = padded_tokens // cp_size
        width = columns.shape[1]
        return recv.view(cp_size, local_tokens, width).permute(1, 0, 2).reshape(local_tokens, -1)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        local_tokens, total_width = grad_output.shape
        shard_width = total_width // ctx.cp_size
        send = (
            grad_output.reshape(local_tokens, ctx.cp_size, shard_width)
            .permute(1, 0, 2)
            .contiguous()
            .view(local_tokens * ctx.cp_size, shard_width)
        )
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=ctx.group)
        return recv[: ctx.real_tokens], None, None


def _zigzag_to_chronological(gathered: Tensor, cp_size: int) -> Tensor:
    """Reorder gathered ``[cp_size, 2, chunk, B, H]`` zigzag halves into ``[S, B, H]``."""
    chunk_len, batch, hidden = gathered.shape[2], gathered.shape[3], gathered.shape[4]
    ordered = gathered.new_empty(2 * cp_size, chunk_len, batch, hidden)
    for rank in range(cp_size):
        ordered[rank] = gathered[rank, 0]
        ordered[2 * cp_size - 1 - rank] = gathered[rank, 1]
    return ordered.reshape(2 * cp_size * chunk_len, batch, hidden)


def _chronological_to_zigzag(full: Tensor, cp_size: int) -> Tensor:
    """Reorder ``[S, B, H]`` into ``[cp_size, S_local, B, H]`` zigzag slices per CP rank."""
    seq_len, batch, hidden = full.shape
    chunk_len = seq_len // (2 * cp_size)
    chunks = full.view(2 * cp_size, chunk_len, batch, hidden)
    by_rank = full.new_empty(cp_size, 2, chunk_len, batch, hidden)
    for rank in range(cp_size):
        by_rank[rank, 0] = chunks[rank]
        by_rank[rank, 1] = chunks[2 * cp_size - 1 - rank]
    return by_rank.reshape(cp_size, 2 * chunk_len, batch, hidden)


class _GatherZigzagSBHD(torch.autograd.Function):
    """Gather zigzag-sharded SBHD ``[S_local, B, H]`` across CP into chronological ``[S, B, H]``."""

    @staticmethod
    def forward(ctx, local_hidden: Tensor, group: dist.ProcessGroup) -> Tensor:
        cp_size = dist.get_world_size(group)
        s_local, batch, hidden = local_hidden.shape
        if s_local % 2 != 0:
            raise ValueError(f"Zigzag SBHD CP requires even local seq_len, got {s_local}.")
        ctx.group = group
        ctx.cp_size = cp_size
        ctx.local_shape = local_hidden.shape
        gathered = local_hidden.new_empty(cp_size, s_local, batch, hidden)
        dist.all_gather_into_tensor(gathered, local_hidden.contiguous(), group=group)
        return _zigzag_to_chronological(
            gathered.view(cp_size, 2, s_local // 2, batch, hidden), cp_size
        )

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        by_rank = _chronological_to_zigzag(grad_output, ctx.cp_size).contiguous()
        local_grad = grad_output.new_empty(ctx.local_shape)
        dist.reduce_scatter_tensor(local_grad, by_rank, op=dist.ReduceOp.SUM, group=ctx.group)
        return local_grad, None


class _HeadColumnsToZigzagSBHD(torch.autograd.Function):
    """All-to-all from chronological ``[S, B, H_local*D]`` to zigzag ``[S_local, B, H*D]``."""

    @staticmethod
    def forward(ctx, full_columns: Tensor, group: dist.ProcessGroup) -> Tensor:
        cp_size = dist.get_world_size(group)
        seq_len, batch, shard_width = full_columns.shape
        s_local = seq_len // cp_size
        ctx.group = group
        ctx.cp_size = cp_size
        ctx.batch = batch
        send = _chronological_to_zigzag(full_columns, cp_size).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=group)
        # recv: [cp_size, s_local, batch, shard_width] -> [s_local, batch, cp_size * shard_width]
        return recv.permute(1, 2, 0, 3).reshape(s_local, batch, cp_size * shard_width)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        s_local, batch, total_width = grad_output.shape
        shard_width = total_width // ctx.cp_size
        send = (
            grad_output.view(s_local, batch, ctx.cp_size, shard_width)
            .permute(2, 0, 1, 3)
            .contiguous()
        )
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=ctx.group)
        return (
            _zigzag_to_chronological(
                recv.view(ctx.cp_size, 2, s_local // 2, batch, shard_width), ctx.cp_size
            ),
            None,
        )


@dataclass(frozen=True)
class MemTHeadParallelContext:
    """Head-parallel Context Parallelism dispatcher for :class:`MemTMemoryBlock`."""

    cp_group: dist.ProcessGroup
    cp_size: int
    cp_rank: int
    head_range: tuple[int, int]

    @classmethod
    def from_memory_block(
        cls, memory_block: MemTMemoryBlock, cp_group: dist.ProcessGroup | None
    ) -> MemTHeadParallelContext | None:
        """Build a head-parallel CP context when ``cp_group`` has size > 1."""
        if cp_group is None:
            return None
        cp_size = dist.get_world_size(cp_group)
        if cp_size <= 1:
            return None
        cp_rank = dist.get_rank(cp_group)
        if memory_block.num_query_heads % cp_size != 0 or memory_block.num_kv_heads % cp_size != 0:
            raise ValueError(
                f"MemT CP (cp_size={cp_size}) requires num_query_heads "
                f"({memory_block.num_query_heads}) and num_kv_heads "
                f"({memory_block.num_kv_heads}) to be divisible by cp_size."
            )
        per_rank = memory_block.num_query_heads // cp_size
        return cls(
            cp_group=cp_group,
            cp_size=cp_size,
            cp_rank=cp_rank,
            head_range=(cp_rank * per_rank, (cp_rank + 1) * per_rank),
        )

    def forward_thd(
        self, memory_block: MemTMemoryBlock, local_hidden: Tensor, layout: MemTLayout
    ) -> MemTMemoryOutput:
        """Run head-sharded memory over contiguous CP-partitioned THD ``[T_local, 1, H]``."""
        if local_hidden.ndim != 3 or local_hidden.shape[1] != 1:
            raise ValueError(
                f"Expected THD [T_local, 1, H] input, got shape {tuple(local_hidden.shape)}."
            )
        padded_tokens = layout.effective_padded_tokens
        if local_hidden.shape[0] * self.cp_size != padded_tokens:
            raise ValueError(
                f"Local THD tokens ({local_hidden.shape[0]}) * cp_size ({self.cp_size}) "
                f"must equal padded_tokens ({padded_tokens})."
            )
        owner = _InputGradientAccumulator()
        full_hidden = _GatherContiguousSequence.apply(
            local_hidden, self.cp_group, layout.total_tokens, owner
        )
        mem_out = memory_block(
            full_hidden,
            sample_offsets=layout.sample_offsets,
            turn_offsets=layout.turn_offsets,
            commit_mask=layout.commit_mask,
            output_final_state=False,
            head_range=self.head_range,
            input_projection=owner.project,
        )
        local_read = _HeadColumnsToContiguousSequence.apply(
            mem_out.output[0], self.cp_group, padded_tokens
        ).unsqueeze(1)

        local_indicator = None
        if mem_out.write_indicator is not None:
            ind_full = mem_out.write_indicator[0, :, 0, 0]
            if padded_tokens > ind_full.numel():
                ind_full = F.pad(ind_full, (0, padded_tokens - ind_full.numel()))
            local_tokens = padded_tokens // self.cp_size
            start = self.cp_rank * local_tokens
            local_indicator = ind_full[start : start + local_tokens].view(local_tokens, 1, 1, 1)

        return MemTMemoryOutput(
            output=local_read, final_state=None, write_indicator=local_indicator
        )

    def forward_sbhd(
        self, memory_block: MemTMemoryBlock, local_hidden: Tensor, layout: MemTLayout
    ) -> MemTMemoryOutput:
        """Run head-sharded memory over zigzag CP-partitioned SBHD ``[S_local, B, H]``."""
        full_sbhd = _GatherZigzagSBHD.apply(local_hidden, self.cp_group)  # [S, B, H]
        full_seq, batch_size, hidden_size = full_sbhd.shape
        packed_in = full_sbhd.transpose(0, 1).reshape(1, batch_size * full_seq, hidden_size)
        mem_out = memory_block(
            packed_in,
            sample_offsets=layout.sample_offsets,
            turn_offsets=layout.turn_offsets,
            commit_mask=layout.commit_mask,
            output_final_state=False,
            head_range=self.head_range,
        )
        full_cols = mem_out.output[0].view(batch_size, full_seq, -1).transpose(0, 1).contiguous()
        local_read = _HeadColumnsToZigzagSBHD.apply(full_cols, self.cp_group)

        local_indicator = None
        if mem_out.write_indicator is not None:
            ind = (
                mem_out.write_indicator[0, :, 0, 0]
                .view(batch_size, full_seq)
                .transpose(0, 1)
                .unsqueeze(-1)
            )
            ind_by_rank = _chronological_to_zigzag(ind, self.cp_size)
            local_indicator = ind_by_rank[self.cp_rank].unsqueeze(-1)

        return MemTMemoryOutput(
            output=local_read, final_state=None, write_indicator=local_indicator
        )
