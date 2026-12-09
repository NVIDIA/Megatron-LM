# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Activation memory policies: recompute and offloading of activations.

Layers apply policies in their constructors after building their children.
``ActivationStrategy`` owns binding and cleanup. A policy can wrap a callable or
install PyTorch hooks. ``apply_checkpoint_strategies(strategies=policy, module=child)``
installs the policy on the existing module, including its aliases.
For a function or bound method, assign the callable returned by
``policy.bind_function(function)`` during setup.

The mechanisms behind the strategies live in :mod:`.recompute` and :mod:`.offload`.

Attributes are imported on first use, so importing this package (for example from
``megatron.core.tensor_parallel``, which re-exports the checkpointing primitives) does not import
model code.
"""

import importlib

_EXPORTS = {
    "ActivationStrategy": "strategies",
    "ActivationStrategyHook": "strategies",
    "apply_checkpoint_strategies": "runtime",
    "CheckpointWithOutputStrategy": "strategies",
    "CheckpointWithoutOutputStrategy": "strategies",
    "Strategy": "strategies",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
