# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Token layout of zigzag context parallelism, for modules that read across a whole sequence.

Zigzag context parallelism cuts every sequence -- every packed document in THD -- into
``2 * cp`` equal chunks and gives rank ``r`` chunks ``r`` and ``2 * cp - 1 - r``, in that order.
Core's attention and Gated DeltaNet handle that layout themselves. The QSA indexer, sparse QSA
attention and the per-layer embedding read tokens that other ranks hold; this module maps between
one rank's rows and the rows of the whole sequence, and gathers the latter.

"Global" indexes the whole sequence of one batch row (the packed token row in THD); "local"
indexes the rows one rank holds.
"""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region


class PermuteRows(torch.autograd.Function):
    """Every index occurs once, so backward can gather without a scatter reduction."""

    @staticmethod
    def forward(ctx, x, rows, inverse):
        ctx.save_for_backward(inverse)
        return x.index_select(0, rows)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        return grad.index_select(0, inverse), None, None


@dataclass(frozen=True)
class ContextParallelLayout:
    """Where every token of one batch row lives under zigzag context parallelism.

    Attributes:
        cp_size: Number of context-parallel ranks.
        owner: [T] rank that holds every global token.
        local_index: [T] row of every global token on its owner.
        chunk_start: [T] in-document position of the first token of the token's chunk.
        chunk_len: [T] length of the token's chunk.
        local_to_global: [T // cp_size] global index of this rank's rows.
    """

    cp_size: int
    owner: Tensor
    local_index: Tensor
    chunk_start: Tensor
    chunk_len: Tensor
    local_to_global: Tensor

    @property
    def gathered_index(self) -> Tensor:
        """[T] row of every global token in the rank-major all-gather of the local rows."""
        return self.owner * self.local_to_global.numel() + self.local_index


def build_context_parallel_layout(
    cu_seqlens: Tensor, cp_size: int, cp_rank: int
) -> ContextParallelLayout:
    """Lay out the documents bounded by ``cu_seqlens`` over ``cp_size`` ranks.

    Args:
        cu_seqlens: [n_docs + 1] cumulative document lengths of the whole sequence.
        cp_size: Number of context-parallel ranks.
        cp_rank: This rank.
    """
    cu = cu_seqlens.to(dtype=torch.long)
    lengths = cu[1:] - cu[:-1]
    if bool((lengths % (2 * cp_size) != 0).any()):
        raise ValueError(
            f"Context parallelism over {cp_size} ranks needs every sequence length to be "
            f"divisible by {2 * cp_size}; got lengths {lengths.tolist()}."
        )
    index = torch.arange(int(cu[-1]), device=cu.device)
    doc = torch.searchsorted(cu[1:], index, right=True)
    chunk_len = (lengths // (2 * cp_size))[doc]
    position = index - cu[:-1][doc]
    chunk = position // chunk_len
    second = chunk >= cp_size
    owner = torch.where(second, 2 * cp_size - 1 - chunk, chunk)
    # A rank's rows keep the document order; within a document, its two chunks in order.
    local_index = cu[:-1][doc] // cp_size + position - chunk * chunk_len + second * chunk_len
    mine = owner == cp_rank
    local_to_global = torch.empty(index.numel() // cp_size, dtype=torch.long, device=cu.device)
    local_to_global[local_index[mine]] = index[mine]
    return ContextParallelLayout(
        cp_size=cp_size,
        owner=owner,
        local_index=local_index,
        chunk_start=chunk * chunk_len,
        chunk_len=chunk_len,
        local_to_global=local_to_global,
    )


def context_parallel_layout(
    local_seq_len: int,
    packed_seq_params: Optional[PackedSeqParams],
    cp_group: torch.distributed.ProcessGroup,
    device: torch.device,
) -> ContextParallelLayout:
    """The layout of the batch a module is running on.

    Args:
        local_seq_len: Rows this rank holds of every batch row.
        packed_seq_params: THD packing parameters; their boundaries describe the whole sequence.
        cp_group: Context-parallel group of this microbatch.
        device: Device of the layout tensors.
    """
    cp_size = cp_group.size()
    if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
        cu_seqlens = packed_seq_params.cu_seqlens_q_padded
        if cu_seqlens is None:
            cu_seqlens = packed_seq_params.cu_seqlens_q
        cu_seqlens = cu_seqlens.to(device)
        if int(cu_seqlens[-1]) != local_seq_len * cp_size:
            raise ValueError(
                f"Packed boundaries cover {int(cu_seqlens[-1])} tokens but {cp_size} ranks hold "
                f"{local_seq_len} each."
            )
    else:
        cu_seqlens = torch.tensor([0, local_seq_len * cp_size], device=device)
    return build_context_parallel_layout(cu_seqlens, cp_size, cp_group.rank())


def gather_context_parallel(
    local: Tensor, layout: ContextParallelLayout, cp_group: torch.distributed.ProcessGroup
) -> Tensor:
    """Rows of the whole sequence, in sequence order, from every rank's rows along dim 0.

    Differentiable: the backward pass sums, over the ranks, the gradients of the rows this rank
    holds (a reduce-scatter). Every rank of the group must therefore call this, and reach its
    backward pass, the same number of times.
    """
    gathered = gather_from_sequence_parallel_region(
        local.contiguous(), tensor_parallel_output_grad=True, group=cp_group
    )
    return gathered.index_select(0, layout.gathered_index)


__all__ = [
    "ContextParallelLayout",
    "PermuteRows",
    "build_context_parallel_layout",
    "context_parallel_layout",
    "gather_context_parallel",
]
