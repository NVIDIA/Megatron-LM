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

"""PyTorch Distributed Checkpoint (DCP) save/load for the experimental Megatron-FSDP path.

Sharded parameters and optimizer state are plain local tensors. Each sharded parameter carries
its position in the logical parameter through PyTorch's ``CheckpointableTensor`` protocol (see
:mod:`.checkpointable`), and elementwise optimizer state takes its parameter's position, so DCP
saves and loads the runtime tensors themselves, in place.
"""

import os
from typing import Any

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)

from .checkpointable import copy_checkpoint_coordinates, require_checkpointable_tensor
from .optimizer import init_optimizer_state
from .parameter_group import get_containing_parameter_group, sync_model_weights_from_main_weights

__all__ = ["save_checkpoint", "load_checkpoint"]


def annotate_optimizer_state(
    model_state_dict: dict[str, Any], optimizer_state_dict: dict[str, Any]
) -> None:
    """Give optimizer state its parameter's checkpoint coordinates, in place.

    Only ``optimizer_state_dict`` changes. The sharded parameters already carry their
    coordinates, set when they were created, and ``model_state_dict`` is only read to find
    them: it must hold the parameters themselves (``state_dict(keep_vars=True)``), since the
    coordinates live on the parameter objects. ``optimizer_state_dict`` is keyed by the same
    FQNs, as :func:`~torch.distributed.checkpoint.state_dict.get_optimizer_state_dict`
    produces it.
    """
    for fqn, state in optimizer_state_dict["state"].items():
        parameter = model_state_dict.get(fqn)
        if parameter is None or get_containing_parameter_group(parameter) is None:
            continue
        for value in state.values():
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                copy_checkpoint_coordinates(parameter, value)


def save_checkpoint(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, checkpoint_dir: str | os.PathLike
) -> None:
    """Save a ``fully_shard``-wrapped model and its optimizer as a DCP checkpoint.

    Args:
        model: A module tree that has been sharded with :func:`fully_shard`.
        optimizer: Optimizer stepping the sharded parameters.
        checkpoint_dir: Destination directory for the DCP checkpoint.
    """
    require_checkpointable_tensor()
    model_state_dict = model.state_dict(keep_vars=True)
    optimizer_state_dict = get_optimizer_state_dict(model, optimizer)
    annotate_optimizer_state(model_state_dict, optimizer_state_dict)
    dcp.save(
        {"model": model_state_dict, "optimizer": optimizer_state_dict}, checkpoint_id=checkpoint_dir
    )


def load_checkpoint(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, checkpoint_dir: str | os.PathLike
) -> None:
    """Load a DCP checkpoint into a ``fully_shard``-wrapped model and its optimizer.

    The model and optimizer must already be sharded with the same layout used at save time (the same
    module structure and mesh); DCP reshards the on-disk data to this rank's shards.
    The optimizer state is initialized first, so DCP can load into it and into the parameters in
    place. ``load_state_dict`` and ``set_optimizer_state_dict`` then install what DCP could not
    write in place, such as module extra state and param-group hyperparameters, and compute
    weights are refreshed from the loaded main weights.

    Args:
        model: A module tree sharded with :func:`fully_shard`, whose weights receive the load.
        optimizer: Optimizer whose state receives the load.
        checkpoint_dir: Source directory of the DCP checkpoint.
    """
    require_checkpointable_tensor()
    init_optimizer_state(optimizer)
    model_state_dict = model.state_dict(keep_vars=True)
    optimizer_state_dict = get_optimizer_state_dict(model, optimizer)
    annotate_optimizer_state(model_state_dict, optimizer_state_dict)
    dcp.load(
        {"model": model_state_dict, "optimizer": optimizer_state_dict}, checkpoint_id=checkpoint_dir
    )
    model.load_state_dict(model_state_dict)
    set_optimizer_state_dict(model, optimizer, optimizer_state_dict)
    sync_model_weights_from_main_weights(model.parameters())
