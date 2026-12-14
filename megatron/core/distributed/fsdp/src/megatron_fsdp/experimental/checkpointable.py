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

"""Describe Megatron-FSDP's local shards to DCP with PyTorch's ``CheckpointableTensor`` protocol.

A sharded parameter is a plain local tensor: this rank's rows of the logical parameter, viewed
from a packed :class:`~.dbuffer.DBuffer`. Packing makes the shards uneven -- a rank may own
several rows of one parameter and none of the next -- so DCP cannot infer where a shard sits.
The protocol lets a regular tensor say so itself: ``global_shape`` and one ``global_offsets``
entry place it in the logical tensor. DCP then saves and loads the tensor in place.

A parameter's coordinates never change, so the parameter group sets them once when it creates
the sharded parameter. Elementwise optimizer state is laid out like its parameter and takes the
parameter's coordinates at checkpoint time.
"""

from collections.abc import Sequence
from importlib.util import find_spec

import torch

__all__ = [
    "copy_checkpoint_coordinates",
    "require_checkpointable_tensor",
    "set_checkpoint_coordinates",
    "split_checkpointable_tensor",
]


def require_checkpointable_tensor() -> None:
    """Raise unless this PyTorch's DCP understands ``CheckpointableTensor``.

    Without it DCP would save every rank's local shard as the whole tensor.
    """
    if find_spec("torch.distributed.checkpoint.protocol") is None:
        raise RuntimeError(
            "[Megatron-FSDP] Checkpointing requires PyTorch with "
            "torch.distributed.checkpoint.CheckpointableTensor (NGC PyTorch 26.09 or later)."
        )


def set_checkpoint_coordinates(
    tensor: torch.Tensor, global_shape: Sequence[int], row_offset: int
) -> None:
    """Place ``tensor`` at dim-0 row ``row_offset`` of a logical tensor of ``global_shape``.

    An empty shard is described with no chunks, so it writes and reads nothing.
    """
    tensor.global_shape = tuple(global_shape)
    if tensor.numel() == 0:
        tensor.global_offsets = ()
        tensor.local_offsets = ()
        tensor.local_sizes = ()
        return
    tensor.global_offsets = ((row_offset, *(0,) * (len(global_shape) - 1)),)
    tensor.local_offsets = ((0,) * tensor.ndim,)
    tensor.local_sizes = (tuple(tensor.shape),)


def copy_checkpoint_coordinates(parameter: torch.Tensor, tensor: torch.Tensor) -> None:
    """Give ``tensor``, laid out like ``parameter``'s shard, the parameter's coordinates.

    This suits elementwise optimizer state such as Adam's ``exp_avg``. Factored state with a
    different shape has no coordinates in the parameter's layout.
    """
    if tensor.shape != parameter.shape:
        raise ValueError(
            f"[Megatron-FSDP] Expected a tensor shaped like the parameter's local shard "
            f"{tuple(parameter.shape)}, got {tuple(tensor.shape)}."
        )
    tensor.global_shape = parameter.global_shape
    tensor.global_offsets = parameter.global_offsets
    tensor.local_offsets = parameter.local_offsets
    tensor.local_sizes = parameter.local_sizes


def split_checkpointable_tensor(
    tensor: torch.Tensor, split_sizes: Sequence[int], dim: int
) -> list[torch.Tensor]:
    """Split a checkpointable shard into storage-sharing views, one per logical section.

    This exists only for checkpoint compatibility. Megatron-FSDP v2 itself could save a fused
    parameter whole: its coordinates already describe it. But the ``fsdp_dtensor`` checkpoint
    format, shared with Megatron-FSDP v1, stores fused parameters as their logical parts, so
    that a checkpoint loads at a different tensor-parallel size. For example:

    - SwiGLU's ``linear_fc1.weight`` is saved as ``linear_fc1.weight_w`` and
      ``linear_fc1.weight_v``.
    - Gated DeltaNet's ``in_proj.weight`` is saved as its query, key, value, gate, beta and
      alpha projections.

    Splitting the same way lets a v2 run load a v1 checkpoint and vice versa.

    Each view is placed in its own section's coordinates. Take a ``(16, 4)`` ``linear_fc1``
    whose rows 0-7 are ``w`` and rows 8-15 are ``v``, and a rank holding rows 6-10:

    - the ``w`` view is the shard's rows 0-1, with global shape ``(8, 4)`` and offset ``(6, 0)``;
    - the ``v`` view is the shard's rows 2-4, with global shape ``(8, 4)`` and offset ``(0, 0)``.

    A section the shard does not reach gets an empty view. The views alias the shard, so a
    checkpoint load writes straight into the fused parameter.

    Args:
        tensor: A shard annotated by :func:`set_checkpoint_coordinates`.
        split_sizes: Section sizes along ``dim`` of the logical tensor. They must sum to its
            size there.
        dim: The dimension to split.

    Returns:
        One annotated view per section, in order.
    """
    shape = tensor.global_shape
    if sum(split_sizes) != shape[dim]:
        raise ValueError(f"Split sizes {split_sizes} do not cover dimension {dim} of {shape}.")

    offsets = tensor.global_offsets[0] if tensor.global_offsets else (0,) * len(shape)
    shard_start = offsets[dim]
    shard_end = shard_start + tensor.size(dim)
    sections = []
    section_start = 0
    for size in split_sizes:
        start = max(shard_start, section_start)
        stop = max(start, min(shard_end, section_start + size))
        view = tensor.narrow(dim, start - shard_start if stop > start else 0, stop - start)
        section_shape = (*shape[:dim], size, *shape[dim + 1 :])
        view.global_shape = section_shape
        if view.numel() == 0:
            view.global_offsets, view.local_offsets, view.local_sizes = (), (), ()
        else:
            view.global_offsets = ((*offsets[:dim], start - section_start, *offsets[dim + 1 :]),)
            view.local_offsets = ((0,) * view.ndim,)
            view.local_sizes = (tuple(view.shape),)
        sections.append(view)
        section_start += size
    return sections
