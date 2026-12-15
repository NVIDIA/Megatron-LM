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

Runtime parameters and optimizer state are local tensors. Their owning parameter groups
provide DTensor views for checkpointing; loaded views are unwrapped before restoring state.

The one Megatron-FSDP-specific step is :func:`attach_uneven_dtensor_metadata`, which describes each
parameter's true position inside its packed parameter-group buffer. Without it the default planner
assumes canonical ``Shard(0)`` offsets and silently corrupts the checkpoint.
"""

import os
from typing import Any

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_map

from .optimizer import init_optimizer_state
from .parameter_group import (
    as_dtensor,
    get_containing_parameter_group,
    sync_model_weights_from_main_weights,
)
from .uneven_dtensor import attach_uneven_dtensor_metadata

__all__ = ["save_checkpoint", "load_checkpoint"]


def wrap_checkpoint_state(
    model_state_dict: dict[str, Any], optimizer_state_dict: dict[str, Any] | None = None
) -> None:
    """Prepare detached DTensor views for DCP from state collected with ``keep_vars=True``."""
    for key, parameter in model_state_dict.items():
        if not isinstance(parameter, torch.Tensor):
            continue
        if get_containing_parameter_group(parameter) is None:
            model_state_dict[key] = parameter.detach()
            continue
        model_state_dict[key] = as_dtensor(parameter)
        if optimizer_state_dict is not None and key in optimizer_state_dict["state"]:
            optimizer_state_dict["state"][key] = tree_map(
                lambda value: (
                    as_dtensor(parameter, value)
                    if isinstance(value, torch.Tensor) and value.ndim > 0
                    else value
                ),
                optimizer_state_dict["state"][key],
            )


def unwrap_checkpoint_state(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Return local state while preserving module version metadata."""
    result = tree_map(
        lambda value: value.to_local() if isinstance(value, DTensor) else value, state_dict
    )
    # nn.Module.state_dict() records each submodule's _version in the dict's _metadata
    # attribute, and load_state_dict() hands it to _load_from_state_dict() for format
    # upgrades. tree_map() builds a new dict without it, so copy it over, as
    # nn.Module.load_state_dict() does when it copies the dict. We copy rather than
    # unwrap in place so callers' state dicts keep their DTensors.
    if hasattr(state_dict, "_metadata"):
        result._metadata = state_dict._metadata
    return result


def save_checkpoint(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, checkpoint_dir: str | os.PathLike
) -> None:
    """Save a ``fully_shard``-wrapped model and its optimizer as a DCP checkpoint.

    Args:
        model: A module tree that has been sharded with :func:`fully_shard`.
        optimizer: Optimizer stepping the sharded parameters.
        checkpoint_dir: Destination directory for the DCP checkpoint.
    """
    model_state_dict = model.state_dict(keep_vars=True)
    optimizer_state_dict = get_optimizer_state_dict(model, optimizer)
    wrap_checkpoint_state(model_state_dict, optimizer_state_dict)
    attach_uneven_dtensor_metadata(model, model_state_dict, optimizer_state_dict)
    dcp.save(
        {"model": model_state_dict, "optimizer": optimizer_state_dict}, checkpoint_id=checkpoint_dir
    )


def load_checkpoint(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, checkpoint_dir: str | os.PathLike
) -> None:
    """Load a DCP checkpoint into a ``fully_shard``-wrapped model and its optimizer.

    The model and optimizer must already be sharded with the same layout used at save time (the same
    module structure and mesh); DCP reshards the on-disk data to this rank's shards.
    The optimizer state is initialized and wrapped in DTensor views for DCP to load into in place.
    ``load_state_dict`` and ``set_optimizer_state_dict`` then install the loaded state that DCP
    could not write in place, such as module extra state and param-group hyperparameters, and
    compute weights are refreshed from the loaded main weights.

    Args:
        model: A module tree sharded with :func:`fully_shard`, whose weights receive the load.
        optimizer: Optimizer whose state receives the load.
        checkpoint_dir: Source directory of the DCP checkpoint.
    """
    init_optimizer_state(optimizer)
    model_state_dict = model.state_dict(keep_vars=True)
    optimizer_state_dict = get_optimizer_state_dict(model, optimizer)
    wrap_checkpoint_state(model_state_dict, optimizer_state_dict)
    attach_uneven_dtensor_metadata(model, model_state_dict, optimizer_state_dict)
    dcp.load(
        {"model": model_state_dict, "optimizer": optimizer_state_dict}, checkpoint_id=checkpoint_dir
    )
    model.load_state_dict(unwrap_checkpoint_state(model_state_dict))
    set_optimizer_state_dict(model, optimizer, unwrap_checkpoint_state(optimizer_state_dict))
    sync_model_weights_from_main_weights(model.parameters())
