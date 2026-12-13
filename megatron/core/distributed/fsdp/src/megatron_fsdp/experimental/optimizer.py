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

"""Optimizer adapter for the minimal Megatron-FSDP path."""

import functools
from itertools import chain
from typing import Any, NamedTuple

import torch
from torch import nn

from .parameter_group import get_containing_parameter_group, sync_model_weights_from_main_weights

__all__ = ["fully_shard_optimizer", "init_optimizer_state"]


def init_optimizer_state(optimizer: torch.optim.Optimizer) -> None:
    """Allocate optimizer state so a DCP load has DTensors to fill.

    :func:`~torch.distributed.checkpoint.state_dict.get_optimizer_state_dict` initializes empty
    optimizer state via torch's ``_init_optim_state``, but that assigns a parameter-dtype gradient.
    A Megatron-FSDP sharded parameter advertises the FSDP gradient dtype through ``grad_dtype``,
    which differs from the (main-weight) parameter dtype under mixed precision, and rejects a
    mismatched gradient. So initialize missing state here with a ``grad_dtype``-matched zero
    gradient while temporarily zeroing ``lr`` and ``weight_decay`` and preserving any pre-existing
    live gradients; the subsequent load overwrites the state. This is a no-op once every parameter
    already has non-empty state.

    TODO: this function becomes unnecessary once torch's ``_init_optim_state`` honors a parameter's
    ``grad_dtype`` when it allocates the placeholder gradient (``torch.zeros_like(param)`` in
    ``torch/distributed/checkpoint/state_dict.py``); an upstream issue is being filed.

    Args:
        optimizer: Optimizer whose missing state should be materialized.
    """
    missing_param_ids = {
        id(param)
        for group in optimizer.param_groups
        for param in group["params"]
        if not optimizer.state.get(param)
    }
    if not missing_param_ids:
        return

    saved_grads: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    saved_hyperparams: list[tuple[dict[str, Any], Any, bool, Any]] = []
    try:
        for group in optimizer.param_groups:
            orig_lr = group["lr"]
            has_wd = "weight_decay" in group
            orig_wd = group.get("weight_decay")
            saved_hyperparams.append((group, orig_lr, has_wd, orig_wd))
            group["lr"] = torch.zeros_like(orig_lr) if isinstance(orig_lr, torch.Tensor) else 0.0
            if has_wd:
                group["weight_decay"] = (
                    torch.zeros_like(orig_wd) if isinstance(orig_wd, torch.Tensor) else 0.0
                )
            for param in group["params"]:
                saved_grads.append((param, param.grad))
                if id(param) in missing_param_ids:
                    grad_dtype = getattr(param, "grad_dtype", None) or param.dtype
                    param.grad = None
                    param.grad = torch.zeros_like(param, dtype=grad_dtype)
                else:
                    # Leave already-initialized parameters untouched by the dummy step.
                    param.grad = None
        optimizer.step()
    finally:
        for group, orig_lr, has_wd, orig_wd in saved_hyperparams:
            group["lr"] = orig_lr
            if has_wd:
                group["weight_decay"] = orig_wd
        for param, orig_grad in saved_grads:
            param.grad = None
            param.grad = orig_grad


def fully_shard_optimizer(
    optimizer: torch.optim.Optimizer, *, precision_aware: bool = False
) -> None:
    """Attach FSDP-aware step hooks to an optimizer instance.

    The adapted optimizer preserves its existing parameter groups, temporarily
    casts gradients around optimizer steps for FSDP sharded parameters whose
    data dtype differs from their grad dtype unless the optimizer is precision
    aware, and refreshes compute weights after each optimizer step.

    Alternatives considered:
        - Monkey-patching optimizer methods directly on the instance. This is
          more invasive and harder to compose than hooks.
        - Generating an FSDP-specific subclass per ``torch.optim.Optimizer``.
          This adds extra class-generation machinery, but would let us
          instrument ``zero_grad`` and ``__init__`` as well as ``step`` if needed.
        - Casting from ``main_grad.dtype`` to ``main_weight.dtype`` after the
          last microbatch and casting back before the first microbatch. This
          should be done from a root post-backward callback if needed later, so
          users do not need to call ``fully_shard_optimizer`` on an existing
          ``torch.optim.Optimizer``.
        - Letting the user set ``main_weight`` and ``main_grad`` to the same
          dtype. This is enough for an FSDP2 drop-in replacement path and lets
          optimizers stay unaware of FSDP precision handling.

    Args:
        optimizer: Optimizer instance to adapt in place.
        precision_aware: Whether the optimizer accepts FSDP's mixed-precision
            gradients without temporary casting.
    """

    class CastedGrad(NamedTuple):
        """Original grad tensor temporarily replaced during an optimizer step."""

        parameter: nn.Parameter
        original_grad: torch.Tensor

    def set_grad(parameter: nn.Parameter, grad: torch.Tensor) -> None:
        """Install a grad with matching grad_dtype on a sharded parameter."""
        # Clear the existing grad before switching grad_dtype; the sharded
        # parameter cannot advertise a new grad dtype while the old grad
        # object with the previous dtype is still attached.
        parameter.grad = None
        parameter.grad_dtype = grad.dtype
        parameter.grad = grad

    casted_grads_stack: list[list[CastedGrad]] = []

    def restore_frame(frame: list[CastedGrad]) -> None:
        while frame:
            parameter, original_grad = frame.pop()
            set_grad(parameter, original_grad)

    def restore_all_casted_grads() -> None:
        while casted_grads_stack:
            restore_frame(casted_grads_stack.pop())

    def step_pre_hook(
        hooked_optimizer: torch.optim.Optimizer, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        closure = kwargs.get("closure")
        if closure is None and len(args) > 1:
            closure = args[1]
        if closure is not None:
            # Step hooks run outside the base optimizer step, but closures run inside it.
            # We need to cast grads after the closure materializes them and before the
            # optimizer consumes them, which this hook-only adapter cannot intercept.
            raise NotImplementedError(
                "fully_shard_optimizer does not support optimizer.step closures."
            )
        frame: list[CastedGrad] = []
        casted_grads_stack.append(frame)
        try:
            for group in hooked_optimizer.param_groups:
                for parameter in group["params"]:
                    if not isinstance(parameter, nn.Parameter):
                        raise TypeError(
                            "fully_shard_optimizer expected optimizer param groups to contain "
                            f"nn.Parameter values, got {type(parameter)!r}."
                        )
                    if precision_aware or get_containing_parameter_group(parameter) is None:
                        continue
                    if parameter.grad is None:
                        continue
                    if parameter.grad.dtype == parameter.dtype:
                        continue

                    frame.append(CastedGrad(parameter, parameter.grad))
                    set_grad(parameter, parameter.grad.to(dtype=parameter.dtype))
        except BaseException:
            restore_frame(casted_grads_stack.pop())
            raise

    def step_post_hook(
        hooked_optimizer: torch.optim.Optimizer, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        del args, kwargs
        if casted_grads_stack:
            restore_frame(casted_grads_stack.pop())

        if not casted_grads_stack:
            sync_model_weights_from_main_weights(
                chain.from_iterable(group["params"] for group in hooked_optimizer.param_groups)
            )

    optimizer.register_step_pre_hook(step_pre_hook)
    optimizer.register_step_post_hook(step_post_hook)

    # PyTorch skips step post-hooks when step() or a subsequent pre-hook raises,
    # so guard step() with a finally block to restore any cast grads and grad_dtype.
    original_step = optimizer.step

    @functools.wraps(original_step)
    def guarded_step(*args: Any, **kwargs: Any) -> Any:
        try:
            return original_step(*args, **kwargs)
        finally:
            restore_all_casted_grads()

    optimizer.step = guarded_step
