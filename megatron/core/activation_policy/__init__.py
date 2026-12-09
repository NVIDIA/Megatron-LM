# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Activation memory policies: recompute and offloading of activations.

Layers apply policies in their constructors after building their children.
``ActivationStrategy`` owns installation and cleanup. Each concrete policy selects its hook
types and ordering and defines what happens during execution.
Calling ``apply_checkpoint_strategies(strategies=policy, module=child)`` installs hooks
on that instance, including its aliases. The layer retains the policy handle for configuring
release events or detaching hooks.
For a function or bound method, assign the callable returned by
``register_activation_strategy_on_function(function, strategy=policy)`` during setup.

The mechanisms behind the strategies live in :mod:`.recompute` and :mod:`.offload`.

Attributes are imported on first use, so importing this package (for example from
``megatron.core.tensor_parallel``, which re-exports the checkpointing primitives) does not import
model code.
"""

import importlib

_EXPORTS = {
    "ActivationStrategy": "runtime",
    "apply_checkpoint_strategies": "runtime",
    "register_activation_strategy_on_function": "runtime",
    "CheckpointWithOutputStrategy": "strategies",
    "CheckpointWithoutOutputStrategy": "strategies",
    "Strategy": "strategies",
    "TensorParallelCheckpointStrategy": "strategies",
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
