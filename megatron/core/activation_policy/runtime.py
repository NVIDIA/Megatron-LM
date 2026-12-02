# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Bind declared policies to their execution and observation points during model setup."""

from __future__ import annotations

import inspect
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import torch

When = Literal["enter", "exit"]


@dataclass(frozen=True)
class Event:
    """Entering or leaving a region of the same owner.

    An enter event observes positional and keyword inputs. An exit event observes outputs.
    """

    region: Any  # a child module, or a method of the owner
    when: When

    @classmethod
    def enter(cls, region: Any) -> Event:
        """Observe the inputs to a call."""
        return cls(region, "enter")

    @classmethod
    def exit(cls, region: Any) -> Event:
        """Observe the outputs of a call."""
        return cls(region, "exit")


class _RegisteredModuleCall(torch.nn.Module):
    """Callable view of a configured child. The original child stays in the module tree."""

    def __init__(self, owner, module, call):
        object.__setattr__(self, "_policy_owner", owner)
        object.__setattr__(self, "_policy_module", module)
        object.__setattr__(self, "_policy_call", call)

    def __call__(self, *args, **kwargs):
        return self._policy_call(*args, **kwargs)

    def __getattribute__(self, name):
        if name in (
            "_policy_owner",
            "_policy_module",
            "_policy_call",
            "__deepcopy__",
            "__reduce_ex__",
        ):
            return object.__getattribute__(self, name)
        return getattr(self._policy_module, name)

    def __setattr__(self, name, value):
        setattr(self._policy_module, name, value)

    def __delattr__(self, name):
        delattr(self._policy_module, name)

    def __hash__(self):
        return hash(self._policy_module)

    def __eq__(self, other):
        return self._policy_module == original_module(other)

    def __deepcopy__(self, memo):
        owner = memo.get(id(self._policy_owner))
        if owner is None:
            return deepcopy(self._policy_module, memo)
        clone = object.__new__(type(self))
        memo[id(self)] = clone
        type(self).__init__(
            clone, owner, deepcopy(self._policy_module, memo), deepcopy(self._policy_call, memo)
        )
        return clone

    def __reduce_ex__(self, protocol):
        return type(self), (self._policy_owner, self._policy_module, self._policy_call)


def original_module(point):
    """Return the child itself when a residual replay manager already owns the checkpoint."""
    return point._policy_module if type(point) is _RegisteredModuleCall else point


def _observed_forward(forward, enter, exit_callbacks, *args, **kwargs):
    for callback in enter:
        callback((args, kwargs))
    output = forward(*args, **kwargs)
    for callback in exit_callbacks:
        callback(output)
    return output


def _original(point):
    if isinstance(point, partial):
        return getattr(point, "_activation_original_method", point)
    return original_module(point)


def _observe_inputs(callback, module, args, kwargs):
    callback((args, kwargs))


def _observe_output(callback, module, args, output):
    callback(output)


class ActivationStrategies:
    """Execution and boundary policies for regions called by one MegatronModule."""

    def __init__(self, owner):
        self.owner = owner
        self.by_region = {}
        self._bindings = {}
        self._observer_hooks = []

    def _slot(self, point):
        if inspect.ismethod(point) and point.__self__ is self.owner:
            return point.__name__
        if isinstance(point, torch.nn.Module) and point is not self.owner:
            for name, child in self.owner._modules.items():
                if child is point:
                    return name
            return None
        raise TypeError("An activation point must be a child module or a method of its owner")

    def register(self, strategy):
        point = _original(strategy.region)
        if self._slot(point) is None:
            raise ValueError("A checkpointed module must be a child of its strategy owner")
        if point in self.by_region or strategy._registry is not None:
            raise ValueError(f"Activation strategy already registered for {point!r}")
        for event, _ in strategy.boundaries():
            self._slot(_original(event.region))
        self.by_region[point] = strategy
        strategy._registry = self
        self.refresh_boundaries()

    def remove(self, strategy):
        point = _original(strategy.region)
        if self.by_region.get(point) is not strategy:
            raise ValueError("This activation strategy is not registered on this module")
        del self.by_region[point]
        strategy._registry = None
        self.refresh_boundaries()

    def refresh_boundaries(self):
        """Bind callables during setup, including when a wrapper amends a release point."""
        enter, exit_callbacks = {}, {}
        for strategy in self.by_region.values():
            for event, callback in strategy.boundaries():
                callbacks = exit_callbacks if event.when == "exit" else enter
                callbacks.setdefault(_original(event.region), []).append(callback)

        bindings = {}
        observers = []
        for point in self.by_region.keys() | enter.keys() | exit_callbacks.keys():
            name = self._slot(point)
            if name is None:
                observers.append(point)
                continue
            forward = point
            if strategy := self.by_region.get(point):
                forward = strategy.get_forward_func(self.owner, forward)
            if point in enter or point in exit_callbacks:
                forward = partial(
                    _observed_forward, forward, enter.get(point, ()), exit_callbacks.get(point, ())
                )
            if inspect.ismethod(point):
                forward = partial(forward)
                forward._activation_original_method = point
            else:
                previous_binding = self._bindings.get(name)
                if previous_binding and original_module(previous_binding[0]) is point:
                    view = previous_binding[0]
                    object.__setattr__(view, "_policy_call", forward)
                else:
                    view = _RegisteredModuleCall(self.owner, point, forward)
                forward = view
            # Preserve instance-level method overrides when a policy is later removed.
            previous = (
                self._bindings[name][1] if name in self._bindings else vars(self.owner).get(name)
            )
            bindings[name] = (forward, previous)
        for name in self._bindings.keys() - bindings.keys():
            installed, previous = self._bindings[name]
            if type(installed) is _RegisteredModuleCall:
                object.__setattr__(installed, "_policy_call", installed._policy_module)
            if vars(self.owner).get(name) is installed:
                if previous is None:
                    del vars(self.owner)[name]
                else:
                    vars(self.owner)[name] = previous
        for name, (forward, _) in bindings.items():
            vars(self.owner)[name] = forward
        self._bindings = bindings
        for hook in self._observer_hooks:
            hook.remove()
        self._observer_hooks = []
        for module in observers:
            for callback in enter.get(module, ()):
                self._observer_hooks.append(
                    module.register_forward_pre_hook(
                        partial(_observe_inputs, callback), with_kwargs=True
                    )
                )
            for callback in exit_callbacks.get(module, ()):
                self._observer_hooks.append(
                    module.register_forward_hook(partial(_observe_output, callback))
                )


def installed_strategy(owner, region):
    registry = owner._activation_strategies
    return registry.by_region.get(_original(region))


def installed_strategies(owner):
    """Return the installed policies grouped by region."""
    return {region: (policy,) for region, policy in owner._activation_strategies.by_region.items()}


def has_strategy(owner, region, strategy_type):
    return isinstance(installed_strategy(owner, region), strategy_type)
