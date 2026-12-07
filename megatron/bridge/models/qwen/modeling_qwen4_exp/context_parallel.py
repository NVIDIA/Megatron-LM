# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Token ownership for Qwen layers using Core's headwise GDN context layout."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.gated_delta_net.common import _build_thd_cp_a2a_perm


class _GatherRows(torch.autograd.Function):
    """Gather rank-major rows. Every consumer contributes to the owning rank's gradient."""

    @staticmethod
    def forward(ctx, rows, group):
        ctx.group = group
        result = rows.new_empty((group.size() * rows.size(0), *rows.shape[1:]))
        dist.all_gather_into_tensor(result, rows.contiguous(), group=group)
        return result

    @staticmethod
    def backward(ctx, grad):
        group = ctx.group
        result = grad.new_empty((grad.size(0) // group.size(), *grad.shape[1:]))
        dist.reduce_scatter_tensor(result, grad.contiguous(), group=group)
        return result, None


def gather_rows(rows: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """Gather equal-size rows in rank order and sum gradients back to their owners."""
    if group.size() == 1:
        return rows
    return _GatherRows.apply(rows, group)


@dataclass
class ContextParallelLayout:
    """Per-document zigzag permutation, identical to the CP→headwise GDN exchange."""

    group: dist.ProcessGroup
    rank_indices: torch.Tensor
    chronological_indices: torch.Tensor

    @property
    def indices(self) -> torch.Tensor:
        return self.rank_indices[self.group.rank()]

    @classmethod
    def from_global(cls, global_length, cu_seqlens, group, device):
        size = group.size()
        if size == 1:
            rows = torch.arange(global_length, device=device)
            return cls(group, rows.unsqueeze(0), rows)
        if cu_seqlens is None:
            cu_seqlens = torch.tensor((0, global_length), device=device)
        cu = cu_seqlens.reshape(-1)
        lengths = cu.diff()
        if (
            cu.numel() < 2
            or cu[0].item() != 0
            or cu[-1].item() != global_length
            or ((lengths <= 0) | (lengths % (2 * size) != 0)).any().item()
        ):
            raise ValueError("Every physical CP document must be padded to a multiple of 2 * CP.")
        chronological, rank_order = _build_thd_cp_a2a_perm(cu, size, global_length)
        return cls(group, rank_order.view(size, -1), chronological)

    @classmethod
    def from_local(cls, local_length, packed_seq_params: PackedSeqParams | None, group, device):
        cu = None
        if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
            cu = packed_seq_params.cu_seqlens_q_padded
            if cu is None:
                cu = packed_seq_params.cu_seqlens_q
        return cls.from_global(local_length * group.size(), cu, group, device)

    def gather(self, rows: torch.Tensor) -> torch.Tensor:
        """Restore global document order along the leading token dimension."""
        if self.group.size() == 1:
            return rows
        return gather_rows(rows, self.group).index_select(0, self.chronological_indices)
