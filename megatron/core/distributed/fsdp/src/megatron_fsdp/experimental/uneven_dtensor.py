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
owned range. The coordinate calculation is local. Checkpoints pass the resulting
coordinates to DCP through ``CheckpointableTensor``.

The same packing means a sharded parameter cannot be gathered with ``DTensor.full_tensor()``.
:func:`uneven_dtensor_to_full_tensor` gathers it through the buffer that backs it instead.
"""

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch.distributed.tensor import DTensor, Replicate

from .dbuffer import DBuffer
from .layout import non_leading_numel
from .module import FsdpModule
from .parameter_group import get_containing_parameter_group

__all__ = [
    "checkpointable_state_dicts",
    "checkpointable_tensors_by_fqn",
    "uneven_dtensor_to_full_tensor",
]

# Key of the per-parameter optimizer state in a torch DCP optimizer state dict.
_OPTIMIZER_STATE_KEY = "state"


def _dbuffer_row_range(buffer: DBuffer, index: int) -> tuple[int, int]:
    """Return the dim-0 row offset and row count of logical tensor ``index`` this rank holds.

    RowAtomic placements shard the flat buffer, and every logical tensor is row-aligned
    within it, so a rank always owns whole dim-0 rows.

    Args:
        buffer: Buffer holding the logical tensor.
        index: Index of the logical tensor within ``buffer``.

    Returns:
        ``(row_offset, rows)`` in global tensor coordinates.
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
        return (0 if buffer.offset < buffer.layout.tensor_to_offset[index] else rows), 0
    return (owned_range.tensor_relative_offset // row_size, owned_range.numel // row_size)


def _annotate_checkpointable_tensor(
    local: torch.Tensor, global_shape: Sequence[int], global_offset: Sequence[int]
) -> None:
    """Set the CheckpointableTensor coordinates on ``local`` in place."""
    local.global_shape = tuple(global_shape)
    local.global_offsets = (tuple(global_offset),) if local.numel() else ()
    local.local_offsets = ((0,) * local.ndim,) if local.numel() else ()
    local.local_sizes = (tuple(local.shape),) if local.numel() else ()


def get_checkpointable_tensors(buffer: DBuffer) -> list[torch.Tensor]:
    """Return this rank's shard of every logical tensor in ``buffer`` as a CheckpointableTensor.

    Each element is a storage-sharing view of ``buffer`` that carries its global shape and
    offset, derived from the buffer's layout and owned range. The list is indexed like
    ``buffer.layout``.
    """
    tensors = []
    for index, shape in enumerate(buffer.layout.tensor_shapes):
        row_offset, _ = _dbuffer_row_range(buffer, index)
        offset = (row_offset, *(0,) * (len(shape) - 1))
        tensor = buffer.get_tensor_view(index)
        _annotate_checkpointable_tensor(tensor, shape, offset)
        tensors.append(tensor)
    return tensors


def checkpointable_tensors_by_parameter(model: nn.Module) -> dict[nn.Parameter, torch.Tensor]:
    """Return each resting parameter's CheckpointableTensor from its main-weight buffer."""
    return {
        parameter.sharded: shard
        for module in model.modules()
        if isinstance(module, FsdpModule)
        for group in module.parameter_groups
        for parameter, shard in zip(
            group.fsdp_parameters, get_checkpointable_tensors(group.main_weight), strict=True
        )
    }


def checkpointable_like(tensor: DTensor, reference: torch.Tensor) -> torch.Tensor:
    """Expose ``tensor``'s local storage at ``reference``'s coordinates (e.g. optimizer state)."""
    local = tensor.to_local().detach()
    if local.shape != reference.shape:
        raise ValueError(
            f"Local shard shape {tuple(local.shape)} does not match {tuple(reference.shape)}."
        )
    offset = reference.global_offsets[0] if reference.global_offsets else (0,) * local.ndim
    _annotate_checkpointable_tensor(local, reference.global_shape, offset)
    return local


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
        _annotate_checkpointable_tensor(view, section_shape, section_offset)
        sections.append(view)
        section_start += size
    return sections


def checkpointable_tensors_by_fqn(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return each Megatron-FSDP parameter's CheckpointableTensor, keyed by parameter FQN.

    These are the FQNs that torch's DCP state-dict helpers use for the model state dict and the
    per-parameter entries of the optimizer state dict. Tied parameters appear once per FQN.
    """
    shards = checkpointable_tensors_by_parameter(model)
    return {
        fqn: shards[parameter]
        for fqn, parameter in model.named_parameters(remove_duplicate=False)
        if parameter in shards
    }


def checkpointable_state_dicts(
    model: nn.Module, model_state_dict: dict[str, Any], optimizer_state_dict: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the model and optimizer state dicts with DTensors replaced by CheckpointableTensors.

    The returned tensors share storage with the DTensors' local shards, so a DCP load into them
    updates the originals in place. The inputs are not modified.
    """
    shards = checkpointable_tensors_by_fqn(model)

    def convert(fqn: str, tensor: Any) -> Any:
        if not isinstance(tensor, DTensor):
            return tensor
        if fqn not in shards:
            raise KeyError(
                f"[Megatron-FSDP] No buffer layout for DTensor {fqn!r}. Distributed "
                "checkpointing supports DTensors sharded by Megatron-FSDP only."
            )
        return checkpointable_like(tensor, shards[fqn])

    return (
        {fqn: convert(fqn, tensor) for fqn, tensor in model_state_dict.items()},
        {
            **optimizer_state_dict,
            _OPTIMIZER_STATE_KEY: {
                fqn: {key: convert(fqn, tensor) for key, tensor in state.items()}
                for fqn, state in optimizer_state_dict[_OPTIMIZER_STATE_KEY].items()
            },
        },
    )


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
