# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Install activation policies on existing PyTorch modules or Python callables."""

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from functools import partial, update_wrapper
from typing import ParamSpec, TypeVar

import torch

_P = ParamSpec("_P")
_R = TypeVar("_R")


class ActivationStrategy:
    """Own an activation policy's binding and its cleanup callbacks."""

    _module: torch.nn.Module | None = None
    _cleanup: list | None = None

    def register_hooks(
        self, module: torch.nn.Module, add_cleanup: Callable[[Callable[[], None]], None]
    ) -> None:
        """Install this policy's hooks. Register each hook's remove method as it is added."""
        raise NotImplementedError

    def __init__(self, module: torch.nn.Module | None = None):
        if module is not None:
            self._attach(module)

    def wrap_function(self, function, add_cleanup):
        """Return a callable implementing this strategy for the supplied function."""
        raise NotImplementedError(f"{type(self).__name__} only supports module hooks")

    @contextmanager
    def _installation(self):
        if self._cleanup is not None:
            raise ValueError("This activation strategy is already installed")
        self._cleanup = []
        try:
            yield self._cleanup
        except BaseException:
            self.detach()
            raise

    def _attach(self, module: torch.nn.Module):
        if not isinstance(module, torch.nn.Module):
            raise TypeError("An activation strategy requires a module")
        with self._installation():
            self._module = module
            self.register_hooks(module, self._cleanup.append)

    def detach(self):
        """Remove hooks and disable a function binding after active calls finish."""
        if self._cleanup is not None:
            for cleanup in reversed(self._cleanup):
                cleanup()
            self._cleanup.clear()
            self._cleanup = None
            self._module = None

    def _call_bound_function(self, installation, wrapped, original, enabled, *args, **kwargs):
        if self._cleanup is installation and (enabled is None or enabled()):
            return wrapped(*args, **kwargs)
        return original(*args, **kwargs)


def register_activation_strategy_on_function(
    function: Callable[_P, _R],
    *,
    strategy: ActivationStrategy,
    enabled: Callable[[], bool] | None = None,
) -> Callable[_P, _R]:
    """Return the callable to assign to the owner. Evaluate an optional predicate on each call."""
    if isinstance(function, torch.nn.Module) or not callable(function):
        raise TypeError("Expected a function or bound method. Use module hooks for nn.Module.")
    with strategy._installation() as installation:
        wrapped = strategy.wrap_function(function, installation.append)
        return update_wrapper(
            partial(strategy._call_bound_function, installation, wrapped, function, enabled),
            function,
        )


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
