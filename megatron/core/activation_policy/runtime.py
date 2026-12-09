# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Install activation policies on existing PyTorch modules."""

from collections.abc import Sequence
from typing import TypeVar

import torch

from megatron.core.activation_policy.strategies import ActivationStrategy

_Strategies = TypeVar("_Strategies", bound=ActivationStrategy | Sequence[ActivationStrategy])


def apply_checkpoint_strategies(*, strategies: _Strategies, module: torch.nn.Module) -> _Strategies:
    """Install configured strategies in order and return the supplied handle or sequence.

    If installation fails, remove the hooks added by this call in reverse order.
    """
    if not isinstance(module, torch.nn.Module):
        raise TypeError("An activation strategy requires a module")
    if isinstance(strategies, ActivationStrategy):
        strategies._attach(module)
        return strategies
    if not isinstance(strategies, Sequence):
        raise TypeError("Expected an activation strategy or a sequence of strategies")

    installed = []
    try:
        for strategy in strategies:
            if not isinstance(strategy, ActivationStrategy):
                raise TypeError("Expected an activation strategy")
            strategy._attach(module)
            installed.append(strategy)
    except BaseException:
        for strategy in reversed(installed):
            strategy.detach()
        raise
    return strategies
