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

"""Distributed-checkpoint chunk metadata for Megatron-FSDP's packed parameter buffers.

An :class:`~.parameter_group.FsdpParameterGroup` packs several parameters into one flat
:class:`~.dbuffer.DBuffer` with least-common-multiple row padding, so a parameter's per-rank shard
does not tile the way torch's canonical ``Shard(0)`` does: a rank may own several rows of one
parameter and none of the next. :meth:`~.dbuffer.DBuffer.get_dtensor` presents each parameter as a
plain ``Shard(0)`` DTensor, which cannot express those offsets, so DCP's default planner would
mis-place every packed shard and silently corrupt the checkpoint.

This module derives each shard's true position from the :class:`~.layout.GlobalLayout`.
The layout records each tensor's offset in the packed buffer, and the buffer records the rank's
owned range. The coordinate calculation is local. Training checkpoints pass the resulting
coordinates to DCP through ``CheckpointableTensor``; the standalone checkpoint API can attach them
through DTensor's DCP hooks.

The same packing means a sharded parameter cannot be gathered with ``DTensor.full_tensor()``.
:func:`uneven_dtensor_to_full_tensor` gathers it through the buffer that backs it instead.
"""

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch.distributed.checkpoint.metadata import (
    ChunkStorageMetadata,
    MetadataIndex,
    TensorProperties,
)
from torch.distributed.checkpoint.planner import TensorWriteData, WriteItem, WriteItemType
from torch.distributed.tensor import DTensor, Replicate

from .dbuffer import DBuffer
from .layout import non_leading_numel
from .module import FsdpModule
from .parameter_group import get_containing_parameter_group

__all__ = [
    "attach_uneven_dtensor_metadata",
    "chunk_metadata_by_fqn",
    "uneven_dtensor_to_full_tensor",
]

# Key of the per-parameter optimizer state in a torch DCP optimizer state dict.
_OPTIMIZER_STATE_KEY = "state"


def _dbuffer_chunk_metadata(buffer: DBuffer, index: int) -> ChunkStorageMetadata:
    """Return the chunk of logical tensor ``index`` this rank holds in ``buffer``.

    RowAtomic placements shard the flat buffer, and every logical tensor is row-aligned
    within it, so a rank always owns whole dim-0 rows and the chunk is a dim-0 range of the
    global tensor.

    Args:
        buffer: Buffer holding the logical tensor.
        index: Index of the logical tensor within ``buffer``.

    Returns:
        This rank's chunk offset and size, in global tensor coordinates.
    """
    shape = buffer.layout.tensor_shapes[index]
    row_size = non_leading_numel(shape)
    owned_range = buffer._get_owned_range(index)
    if owned_range is None:
        # This rank's buffer range lies entirely before or entirely after the tensor, so the empty
        # chunk sits at whichever end it fell off. DCP ignores the offset either way -- a zero-size
        # chunk neither writes nor reads anything -- but reporting the end it fell off keeps it
        # equal to what a gather of all shard sizes would produce.
        rows = shape.numel() // row_size
        row_offset = 0 if buffer.offset < buffer.layout.tensor_to_offset[index] else rows
        return _build_chunk_metadata(row_offset=row_offset, rows=0, shape=shape)

    return _build_chunk_metadata(
        row_offset=owned_range.tensor_relative_offset // row_size,
        rows=owned_range.numel // row_size,
        shape=shape,
    )


def chunk_metadata_by_fqn(model: nn.Module) -> dict[str, ChunkStorageMetadata]:
    """Return this rank's chunk of every Megatron-FSDP parameter in ``model``, keyed by FQN.

    The keys are the parameter FQNs that torch's DCP state-dict helpers use for both the model
    state dict and the per-parameter entries of the optimizer state dict.

    Args:
        model: A module tree that has been sharded with :func:`~.fully_shard.fully_shard`.

    Returns:
        Chunk metadata for each sharded parameter, and nothing for parameters FSDP does not own.
        Tied parameters appear once per FQN, all sharing the one chunk of the buffer entry that
        backs them.
    """
    metadata_by_parameter = chunk_metadata_by_parameter(model)
    # Tied parameters share one nn.Parameter under several FQNs, and the state dict carries an
    # entry for each of them, so iterate without deduplicating.
    return {
        fqn: metadata_by_parameter[parameter]
        for fqn, parameter in model.named_parameters(remove_duplicate=False)
        if parameter in metadata_by_parameter
    }


def chunk_metadata_by_parameter(model: nn.Module) -> dict[nn.Parameter, ChunkStorageMetadata]:
    """Return each resting parameter's owned chunk directly from its main-weight buffer."""
    return {
        parameter.sharded: _dbuffer_chunk_metadata(group.main_weight, index)
        for module in model.modules()
        if isinstance(module, FsdpModule)
        for group in module.parameter_groups
        for index, parameter in enumerate(group.fsdp_parameters)
    }


def _annotate_checkpointable_tensor(
    local: torch.Tensor, global_shape: Sequence[int], global_offset: Sequence[int]
) -> torch.Tensor:
    local.global_shape = tuple(global_shape)
    local.global_offsets = (tuple(global_offset),) if local.numel() else ()
    local.local_offsets = ((0,) * local.ndim,) if local.numel() else ()
    local.local_sizes = (tuple(local.shape),) if local.numel() else ()
    return local


def checkpointable_tensor(tensor: DTensor, chunk: ChunkStorageMetadata) -> torch.Tensor:
    """Expose a DTensor's local storage with the shard coordinates from its owning buffer."""
    local = tensor.to_local().detach()
    if tuple(local.shape) != tuple(chunk.sizes):
        raise ValueError(
            f"Local shard shape {tuple(local.shape)} does not match buffer chunk {chunk.sizes}."
        )
    return _annotate_checkpointable_tensor(local, tensor.shape, chunk.offsets)


def split_checkpointable_tensor(
    local: torch.Tensor, split_sizes: Sequence[int], dim: int
) -> list[torch.Tensor]:
    """Split a v2 shard into storage-sharing views in each section's coordinates."""
    shape = local.global_shape
    if sum(split_sizes) != shape[dim]:
        raise ValueError(f"Split sizes {split_sizes} do not cover dimension {dim} of {shape}.")

    sections = []
    section_start = 0
    offsets = local.global_offsets[0] if local.global_offsets else (0,) * local.ndim
    shard_start = offsets[dim]
    shard_end = shard_start + local.size(dim)
    for size in split_sizes:
        start = max(shard_start, section_start)
        stop = min(shard_end, section_start + size)
        if start < stop:
            view = local.narrow(dim, start - shard_start, stop - start)
        else:
            view = local.narrow(dim, 0, 0)
        section_shape = (*shape[:dim], size, *shape[dim + 1 :])
        section_offset = (*offsets[:dim], start - section_start, *offsets[dim + 1 :])
        sections.append(_annotate_checkpointable_tensor(view, section_shape, section_offset))
        section_start += size
    return sections


def attach_uneven_dtensor_metadata(
    model: nn.Module, model_state_dict: dict[str, Any], optimizer_state_dict: dict[str, Any]
) -> None:
    """Attach Megatron-FSDP chunk metadata to the sharded DTensors DCP will save or load.

    Optimizer state is allocated as ``zeros_like`` of a sharded parameter, so it shares that
    parameter's chunk.

    Args:
        model: The sharded module tree the state dicts were taken from.
        model_state_dict: Model state dict from
            :func:`~torch.distributed.checkpoint.state_dict.get_model_state_dict`.
        optimizer_state_dict: Optimizer state dict from
            :func:`~torch.distributed.checkpoint.state_dict.get_optimizer_state_dict`.
    """
    metadata_by_fqn = chunk_metadata_by_fqn(model)
    _attach_by_fqn(model_state_dict, metadata_by_fqn)
    _attach_by_fqn(optimizer_state_dict[_OPTIMIZER_STATE_KEY], metadata_by_fqn)


def uneven_dtensor_to_full_tensor(dtensor: DTensor) -> torch.Tensor:
    """Gather a Megatron-FSDP sharded parameter into a full tensor.

    Drop-in counterpart of the Megatron-FSDP v1 function of the same name, for parameters
    sharded by :func:`~.fully_shard.fully_shard`. Each sharded parameter is a view of its
    group's ``main_weight`` buffer, so this all-gathers that buffer and copies the parameter
    out of it. The copy releases the gathered buffer, which holds the whole parameter group,
    as soon as this function returns.

    This is a collective: every rank of the parameter's device mesh must call it, and every
    rank receives the full tensor.

    Args:
        dtensor: A sharded parameter of a module sharded with ``fully_shard``, as bound on the
            module between steps.

    Returns:
        The full parameter, with the dtype of the group's optimizer weights (``main_weight``),
        which may differ from the compute dtype.

    Raises:
        TypeError: If ``dtensor`` is not a sharded parameter owned by Megatron-FSDP.
    """
    if not isinstance(dtensor, DTensor):
        raise TypeError(f"Input must be a DTensor, got {type(dtensor).__name__}.")
    parameter_group = get_containing_parameter_group(dtensor)
    if parameter_group is None:
        raise TypeError(
            "[Megatron-FSDP] uneven_dtensor_to_full_tensor() expects a sharded parameter owned "
            "by Megatron-FSDP."
        )
    index = next(
        (
            index
            for index, fsdp_parameter in enumerate(parameter_group.fsdp_parameters)
            if fsdp_parameter.sharded is dtensor
        ),
        None,
    )
    if index is None:
        raise TypeError(
            "[Megatron-FSDP] uneven_dtensor_to_full_tensor() expects the sharded parameter, "
            "not another tensor of its parameter group."
        )

    main_weight = parameter_group.main_weight
    # TODO: All-gather only this parameter, not the whole buffer, to avoid redundant communication
    # when gathering every parameter of a group.
    replicated = main_weight.redistribute((Replicate(),) * main_weight.mesh.ndim)
    return replicated.get_tensor_view(index).clone()


def _build_chunk_metadata(row_offset: int, rows: int, shape: torch.Size) -> ChunkStorageMetadata:
    """Build chunk metadata for a dim-0 row range of a tensor of shape ``shape``."""
    # RowAtomic placements only shard dim 0, so every other dimension is fully owned from offset 0.
    return ChunkStorageMetadata(
        offsets=(row_offset, *(0,) * (len(shape) - 1)), sizes=(rows, *shape[1:])
    )


def _attach_by_fqn(
    state_dict: dict[str, Any], metadata_by_fqn: dict[str, ChunkStorageMetadata]
) -> None:
    """Attach chunk metadata to the DTensors of a parameter-FQN-keyed state dict.

    Each value is either a parameter's tensor, as in a model state dict, or a mapping of that
    parameter's state tensors, as in the per-parameter entries of an optimizer state dict.
    """
    for fqn, value in state_dict.items():
        tensors = value.values() if isinstance(value, dict) else (value,)
        for tensor in tensors:
            if not isinstance(tensor, DTensor):
                continue
            if fqn not in metadata_by_fqn:
                raise KeyError(
                    f"[Megatron-FSDP] No chunk metadata for DTensor {fqn!r}. Distributed "
                    "checkpointing supports DTensors sharded by Megatron-FSDP only."
                )
            _attach_dcp_hooks(tensor, metadata_by_fqn[fqn])


def _attach_dcp_hooks(dtensor: DTensor, chunk: ChunkStorageMetadata) -> None:
    """Override a DTensor's DCP placement with ``chunk``."""
    local_shape = tuple(dtensor.to_local().shape)
    if tuple(chunk.sizes) != local_shape:
        raise RuntimeError(
            f"[Megatron-FSDP] Chunk size {tuple(chunk.sizes)} does not match the local shard "
            f"shape {local_shape} of a DTensor with global shape {tuple(dtensor.shape)}."
        )

    def create_chunk_list() -> list[ChunkStorageMetadata]:
        return [chunk]

    def create_write_items(fqn: str, tensor: DTensor) -> list[WriteItem]:
        local_tensor = tensor.to_local()
        if local_tensor.numel() == 0:
            # This rank holds none of the tensor, so it writes nothing.
            return []
        return [
            WriteItem(
                type=WriteItemType.SHARD,
                index=MetadataIndex(fqn, chunk.offsets),
                tensor_data=TensorWriteData(
                    chunk=chunk,
                    properties=TensorProperties.create_from_tensor(local_tensor),
                    size=tensor.size(),
                ),
            )
        ]

    dtensor._local_tensor.__create_chunk_list__ = create_chunk_list
    dtensor._local_tensor.__create_write_items__ = create_write_items
