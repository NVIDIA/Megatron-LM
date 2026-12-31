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

"""Gather Megatron-FSDP's unevenly sharded parameters and gradients into full tensors.

An :class:`~.parameter_group.FsdpParameterGroup` packs several parameters into one flat
:class:`~.dbuffer.DBuffer` with least-common-multiple row padding, so a parameter's per-rank shard
does not tile the way torch's canonical ``Shard(0)`` does: a rank may own several rows of one
parameter and none of the next. A shard alone therefore cannot be gathered with an even
all-gather. :func:`parameter_to_full_tensor` and :func:`gradient_to_full_tensor` gather it through
the buffer that backs it instead, and :func:`copy_full_tensor_to_gradient` writes a full gradient
back.
"""

import torch
from torch import nn
from torch.distributed.tensor import Replicate

from .dbuffer import DBuffer
from .parameter_group import FsdpParameterGroup, get_containing_parameter_group

__all__ = ["copy_full_tensor_to_gradient", "gradient_to_full_tensor", "parameter_to_full_tensor"]


def parameter_to_full_tensor(parameter: nn.Parameter) -> torch.Tensor:
    """Gather a Megatron-FSDP sharded parameter into a full tensor.

    Each sharded parameter is a view of its group's ``main_weight`` buffer, so this all-gathers
    that buffer and copies the parameter out of it. The copy releases the gathered buffer, which
    holds the whole parameter group, as soon as this function returns.

    This is a collective: every rank of the parameter's device mesh must call it, and every rank
    receives the full tensor.

    Args:
        parameter: A sharded parameter of a module sharded with ``fully_shard``, as bound on the
            module between steps.

    Returns:
        The full parameter, with the dtype of the group's optimizer weights (``main_weight``),
        which may differ from the compute dtype.

    Raises:
        TypeError: If ``parameter`` is not a sharded parameter owned by Megatron-FSDP.
    """
    parameter_group, index = _locate_in_containing_parameter_group(parameter)
    return _gather(parameter_group.main_weight, index)


def gradient_to_full_tensor(parameter: nn.Parameter) -> torch.Tensor:
    """Gather the finalized gradient of a Megatron-FSDP sharded parameter into a full tensor.

    Once gradients are finalized, the parameter's ``.grad`` is a view of its group's
    ``pre_optimizer_main_grad`` buffer, so this all-gathers that buffer and copies the gradient
    out of it. Call it after the gradients are finalized; before that, the buffer may hold a
    partial or stale gradient.

    This is a collective: every rank of the parameter's device mesh must call it, and every rank
    receives the full tensor.

    Args:
        parameter: A sharded parameter of a module sharded with ``fully_shard``.

    Returns:
        The full gradient, with the dtype of the group's gradient buffer.

    Raises:
        TypeError: If ``parameter`` is not a sharded parameter owned by Megatron-FSDP.
    """
    parameter_group, index = _locate_in_containing_parameter_group(parameter)
    assert parameter_group.pre_optimizer_main_grad is not None
    return _gather(parameter_group.pre_optimizer_main_grad, index)


def copy_full_tensor_to_gradient(parameter: nn.Parameter, full_tensor: torch.Tensor) -> None:
    """Copy this rank's rows of a full gradient into a Megatron-FSDP sharded parameter's gradient.

    The inverse of :func:`gradient_to_full_tensor`: it writes into the group's
    ``pre_optimizer_main_grad`` buffer, which the finalized ``.grad`` views. It is rank-local and
    needs no collective.

    Args:
        parameter: A sharded parameter of a module sharded with ``fully_shard``.
        full_tensor: The full gradient, with the parameter's global shape.

    Raises:
        TypeError: If ``parameter`` is not a sharded parameter owned by Megatron-FSDP.
    """
    parameter_group, index = _locate_in_containing_parameter_group(parameter)
    assert parameter_group.pre_optimizer_main_grad is not None
    parameter_group.pre_optimizer_main_grad.copy_from(index, full_tensor)


def _locate_in_containing_parameter_group(
    parameter: nn.Parameter,
) -> tuple[FsdpParameterGroup, int]:
    """Return the parameter group that owns sharded ``parameter`` and its index there."""
    parameter_group = get_containing_parameter_group(parameter)
    index = None if parameter_group is None else parameter_group.get_index(parameter)
    if parameter_group is None or index is None:
        raise TypeError("[Megatron-FSDP] Expected a sharded parameter owned by Megatron-FSDP.")
    return parameter_group, index


def _gather(buffer: DBuffer, index: int) -> torch.Tensor:
    """All-gather logical tensor ``index`` of ``buffer`` into a full tensor."""
    # TODO: All-gather only this tensor, not the whole buffer, to avoid redundant communication
    # when gathering every tensor of a group.
    replicated = buffer.redistribute((Replicate(),) * buffer.mesh.ndim)
    # The clone does two things. It releases the gathered buffer, which holds the whole group.
    # And when the buffer is already replicated, redistribute() returns it unchanged, so the clone
    # stops callers from aliasing the live parameter or gradient.
    return replicated.get_tensor_view(index).clone()
