# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shard already composed Thinker inputs using the Bridge THD layout."""

from dataclasses import dataclass

import torch

from megatron.bridge.utils.packed_seq import get_packed_seq_cp_partition_indices
from megatron.core.packed_seq_params import PackedSeqParams


@dataclass(frozen=True)
class LocalStream:
    """Rank-local data and its indices into the full padded stream."""

    indices: torch.Tensor
    tokens: torch.Tensor
    positions: torch.Tensor
    inputs: torch.Tensor
    visual_mask: torch.Tensor | None
    features: tuple[torch.Tensor, ...] | None


def partition(
    tokens: torch.Tensor,
    positions: torch.Tensor,
    inputs: torch.Tensor,
    visual_mask: torch.Tensor | None,
    features: tuple[torch.Tensor, ...] | None,
    packed: PackedSeqParams,
    group: torch.distributed.ProcessGroup,
) -> LocalStream:
    """Select local mRoPE coordinates, embeddings and sparse DeepStack rows.

    Compose media and shift targets before calling this function. Use the
    returned indices for labels and loss masks, including on boundary ranks.
    """
    if packed.qkv_format != "thd" or tokens.ndim != 2 or tokens.size(0) != 1:
        raise ValueError("Expected one flat THD stream")
    if (
        positions.shape != (3, *tokens.shape)
        or inputs.ndim != 3
        or inputs.shape[:2] != tokens.shape
    ):
        raise ValueError("Expected full-length mRoPE positions and embeddings")
    if (visual_mask is None) != (features is None):
        raise ValueError("Visual positions and DeepStack features must be provided together")

    indices = get_packed_seq_cp_partition_indices(
        packed,
        total_tokens=tokens.size(1),
        cp_size=group.size(),
        cp_rank=group.rank(),
        cp_group=group,
        device=tokens.device,
    )
    mask = rows = None
    if visual_mask is not None:
        if visual_mask.shape != tokens.shape or visual_mask.dtype != torch.bool:
            raise ValueError("Expected one boolean visual flag per token")
        # Assign global feature rows before CP reorders the token stream.
        dense = visual_mask.flatten().nonzero(as_tuple=True)[0]
        if any(v.shape != (dense.numel(), inputs.size(-1)) for v in features):
            raise ValueError("Expected one DeepStack row per global visual token")
        mask = visual_mask.index_select(1, indices)
        local = indices[mask.flatten()]
        sparse = torch.searchsorted(dense, local)
        rows = tuple(v.index_select(0, sparse) for v in features)

    return LocalStream(
        indices,
        tokens.index_select(1, indices),
        positions.index_select(2, indices),
        inputs.index_select(1, indices),
        mask,
        rows,
    )
