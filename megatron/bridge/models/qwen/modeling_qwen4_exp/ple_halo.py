# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Differentiable cross-rank reads for the Qwen per-layer embedding convolution."""

from dataclasses import dataclass

import torch
from torch import Tensor

from megatron.bridge.models.qwen.modeling_qwen4_exp.context_parallel import (
    ContextParallelLayout,
    gather_rows,
)


@dataclass
class ConvolutionHalo:
    """Packed send rows and the source row for each dilated tap of the local convolution."""

    send_rows: Tensor
    tap_sources: list[Tensor]

    @classmethod
    def build(
        cls, layout: ContextParallelLayout, positions: Tensor, kernel_size: int, dilation: int
    ):
        """Locate rows consumed across CP boundaries within the same document.

        All ranks derive the same maximum send size from the physical token map.
        This handles short documents, nonadjacent zigzag chunks, and empty halos.
        """
        local_length = layout.indices.numel()
        global_to_rank_major = layout.chronological_indices
        owner = global_to_rank_major // local_length
        send = torch.zeros_like(owner, dtype=torch.bool)
        lags = [(kernel_size - tap - 1) * dilation for tap in range(kernel_size)]
        for lag in lags:
            if 0 < lag < owner.numel():
                send[:-lag] |= (owner[lag:] != owner[:-lag]) & (positions[lag:] >= lag)
        send_by_rank = send[layout.rank_indices]
        width = int(send_by_rank.sum(dim=1).max().item())
        local_rows = send[layout.indices].nonzero(as_tuple=True)[0]
        send_rows = torch.nn.functional.pad(local_rows, (0, width - local_rows.numel()))

        # A source is either one of the local inputs, or one of the gathered halo rows.
        slot = send_by_rank.long().cumsum(dim=1) - 1
        rank = layout.group.rank()
        sources = []
        for lag in lags:
            source = (layout.indices - lag).clamp_min(0)
            rank_major = global_to_rank_major[source]
            remote_row = local_length + owner[source] * width + slot.flatten()[rank_major]
            row = torch.where(owner[source] == rank, rank_major % local_length, remote_row)
            sources.append(torch.where(positions[layout.indices] >= lag, row, 0))
        return cls(send_rows, sources)

    def extend(self, x: Tensor, cp_group) -> Tensor:
        """Append remote halo rows; their gradients return to the source CP rank."""
        if not self.send_rows.numel():
            return x
        halo = gather_rows(x.index_select(0, self.send_rows), cp_group)
        return torch.cat((x, halo), dim=0)
