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
The protocol lets a regular tensor say so itself, through four attributes:

- ``global_shape``: the shape of the logical tensor.
- ``global_offsets``: where each chunk starts in the logical tensor.
- ``local_offsets``: where each chunk starts in this tensor.
- ``local_sizes``: each chunk's shape.

A shard here is always one chunk, the whole local tensor, even when it is empty. DCP records a
tensor only through its chunks, so a tensor that is empty on every rank would otherwise be missing
from the checkpoint and fail to load. DCP then saves and loads the tensor in place.

An empty chunk sits at the end of the logical tensor, as DTensor places its empty shards. DCP
treats chunks of one tensor at the same offset as copies and keeps one of them, so an empty chunk
at a row where another rank's data starts could replace that data. At the end it can only meet
other empty chunks.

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

    An empty shard is still one chunk, of zero rows, so it writes and reads nothing.
    """
    if tensor.ndim != len(global_shape) or tensor.shape[1:] != tuple(global_shape[1:]):
        raise ValueError(
            f"[Megatron-FSDP] Expected a row shard of a {tuple(global_shape)} tensor, "
            f"got shape {tuple(tensor.shape)}."
        )
    if row_offset < 0 or row_offset + tensor.size(0) > global_shape[0]:
        raise ValueError(
            f"[Megatron-FSDP] Rows [{row_offset}, {row_offset + tensor.size(0)}) are outside "
            f"the {global_shape[0]} rows of a {tuple(global_shape)} tensor."
        )
    if tensor.numel() == 0:
        # When chunks share an offset, DCP keeps an arbitrary one, which may be an empty chunk
        # instead of the data. Put an empty chunk past every chunk with data, as DTensor does.
        row_offset = global_shape[0]
    tensor.global_shape = tuple(global_shape)
    tensor.global_offsets = ((row_offset, *(0,) * (len(global_shape) - 1)),)
    tensor.local_offsets = ((0,) * tensor.ndim,)
    tensor.local_sizes = (tuple(tensor.shape),)


def copy_checkpoint_coordinates(src: torch.Tensor, dst: torch.Tensor) -> None:
    """Give ``dst``, laid out like the shard ``src``, the coordinates of ``src``."""
    if dst.shape != src.shape:
        raise ValueError(
            f"[Megatron-FSDP] Expected a tensor shaped like the shard {tuple(src.shape)}, "
            f"got {tuple(dst.shape)}."
        )
    dst.global_shape = src.global_shape
    dst.global_offsets = src.global_offsets
    dst.local_offsets = src.local_offsets
    dst.local_sizes = src.local_sizes


def split_checkpointable_tensor(
    tensor: torch.Tensor, split_sizes: Sequence[int]
) -> list[torch.Tensor]:
    """Split a checkpointable shard by rows into storage-sharing views, one per logical section.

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

    Sections are always rows: Megatron-FSDP v2 shards rows, and every fused parameter it
    splits is fused along dim 0.

    Args:
        tensor: A shard annotated by :func:`set_checkpoint_coordinates`.
        split_sizes: Section sizes in rows of the logical tensor. They must sum to its rows.

    Returns:
        One annotated view per section, in order.
    """
    shape = tensor.global_shape
    if sum(split_sizes) != shape[0]:
        raise ValueError(f"Split sizes {split_sizes} do not cover the {shape[0]} rows of {shape}.")

    shard_start = tensor.global_offsets[0][0]
    shard_end = shard_start + tensor.size(0)
    sections = []
    section_start = 0
    for size in split_sizes:
        section_end = section_start + size
        start = max(shard_start, section_start)
        stop = max(start, min(shard_end, section_end))
        view = tensor[start - shard_start : stop - shard_start]
        # A shard past this section leaves an empty view; keep its offset inside the section.
        set_checkpoint_coordinates(
            view, (size, *shape[1:]), min(start, section_end) - section_start
        )
        sections.append(view)
        section_start = section_end
    return sections
