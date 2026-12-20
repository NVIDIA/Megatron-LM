# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Helpers shared by the DeepSeek-V4.1 tests."""

from collections.abc import Callable

from torch import nn


def uncalled_parameter_owners(module: nn.Module, run: Callable[[], object]) -> list[str]:
    """Names of the submodules that own a trainable parameter and whose ``forward`` ``run`` skips.

    Megatron's data-parallel wrapper finishes an overlapped parameter all-gather in the forward
    pre-hook of the module that owns the parameter, so a model must read every parameter inside
    its owner's ``forward``.
    """
    called = set()
    handles = [
        submodule.register_forward_pre_hook(lambda owner, *_: called.add(owner))
        for submodule in module.modules()
    ]
    try:
        run()
    finally:
        for handle in handles:
            handle.remove()
    return [
        name
        for name, submodule in module.named_modules()
        if submodule not in called
        and any(parameter.requires_grad for parameter in submodule.parameters(recurse=False))
    ]
