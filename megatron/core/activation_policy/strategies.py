# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Activation strategy bindings and checkpoint policies."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from functools import partial, update_wrapper, wraps
from typing import ParamSpec, TypeVar
from weakref import WeakKeyDictionary

import torch
from torch.utils._pytree import tree_leaves

_P = ParamSpec("_P")
_R = TypeVar("_R")


class ActivationStrategyHook:
    """A module hook whose Python callback runs during capture and can be skipped on replay."""

    def __init__(self, hook):
        update_wrapper(self, hook)

    def __call__(self, *args, **kwargs):
        return self.__wrapped__(*args, **kwargs)


class _FunctionBinding:
    """A detachable callable. Older references pass through after detach."""

    def __init__(self, strategy, function, run):
        update_wrapper(self, function)
        self.strategy = strategy
        self.run = run

    def __call__(self, *args, **kwargs):
        return self.run(*args, **kwargs)

    def disable(self):
        self.run = self.__wrapped__
        self.strategy = None

    def restore_forward(self, module):
        bindings = self._activation_forward_bindings
        bindings.remove(self)
        if module.forward is self:
            if bindings[-1] is None:
                del module.forward
            else:
                module.forward = bindings[-1]


class ActivationStrategy:
    """Install a policy on a function or a module.

    Implement ``wrap_function`` to use the same policy on either target. For a
    hook-only module policy, override ``register_hooks`` and wrap capture-safe
    module hooks in ``ActivationStrategyHook``. Callable bindings
    evaluate ``enabled()`` and ``input_filter(args, kwargs)`` on each call.
    """

    _module: torch.nn.Module | None = None
    _cleanup: list | None = None

    enabled = None
    input_filter = None

    def __init__(self, module=None, *, enabled=None, input_filter=None):
        self.enabled = enabled
        self.input_filter = input_filter
        if module is not None:
            self._attach(module)

    def register_hooks(self, module, add_cleanup):
        """Bind this strategy around forward. Hook-only strategies can override this method."""
        original = module.forward
        bound = self._bind_function(original, add_cleanup)

        # The first entry restores the instance attribute (or the class method).
        # Sharing the list lets policies detach in any order.
        bindings = getattr(original, "_activation_forward_bindings", None)
        if bindings is None or bindings[-1] is not original:
            bindings = [vars(module).get("forward")]
        bindings.append(bound)
        bound._activation_forward_bindings = bindings

        module.forward = bound
        add_cleanup(partial(bound.restore_forward, module))

    def bind_function(
        self, function: Callable[_P, _R], *, enabled: Callable[[], bool] | None = None
    ) -> Callable[_P, _R]:
        """Return a detachable binding. When enabled() is false, call the original function."""
        if isinstance(function, torch.nn.Module) or not callable(function):
            raise TypeError("Expected a function or bound method. Use module hooks for nn.Module.")
        with self._installation() as installation:
            return self._bind_function(function, installation.append, enabled=enabled)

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

    def _bind_function(self, function, add_cleanup, *, enabled=None):
        wrapped = self.wrap_function(function, add_cleanup)
        run = partial(self._call_bound_function, function, wrapped, enabled)

        bound = _FunctionBinding(self, function, run)
        add_cleanup(bound.disable)
        return bound

    def _call_bound_function(self, function, wrapped, enabled, /, *args, **kwargs):
        if enabled is not None and not enabled():
            return function(*args, **kwargs)
        if (self.enabled is not None and not self.enabled()) or (
            self.input_filter is not None and not self.input_filter(args, kwargs)
        ):
            return self._call_unwrapped(function, *args, **kwargs)
        return wrapped(*args, **kwargs)

    def _call_unwrapped(self, function, /, *args, **kwargs):
        return function(*args, **kwargs)


# Keep the public Strategy spelling for existing policy subclasses.
Strategy = ActivationStrategy


class _RecomputeStrategy(ActivationStrategy):
    """Bind the original checkpoint around a function or a module's forward method."""

    def register_hooks(self, module, add_cleanup):
        bindings = getattr(module.forward, "_activation_forward_bindings", ())
        if any(isinstance(binding.strategy, _RecomputeStrategy) for binding in bindings[1:]):
            raise ValueError("This module already has a recompute policy")
        super().register_hooks(module, add_cleanup)

    def wrap_function(self, function, add_cleanup):
        return partial(self._call_function, function, self._checkpoint_function)

    def _call_bound_function(self, function, wrapped, enabled, /, *args, **kwargs):
        from megatron.core.activation_policy.recompute import checkpointing

        managed = checkpointing.managed_checkpoint_function()
        if managed is not None and (
            managed is self._module or getattr(managed, "__wrapped__", managed) is function
        ):
            return function(*args, **kwargs)
        return super()._call_bound_function(function, wrapped, enabled, *args, **kwargs)

    def _call_function(self, function, checkpoint, /, *args, **kwargs):
        from megatron.core.activation_policy.recompute import checkpointing
        from megatron.core.transformer.cuda_graphs import is_graph_capturing, is_graph_warmup

        if (
            not torch.is_grad_enabled()
            or is_graph_warmup()
            or (not self.discard_output and is_graph_capturing())
        ):
            return self._call_unwrapped(function, *args, **kwargs)

        forward, tensors = checkpointing.prepare_checkpoint_call(function, args, kwargs)
        if not any(t.requires_grad for t in tensors):
            return self._call_unwrapped(function, *args, **kwargs)

        def run(*inputs):
            result = forward(*inputs)
            if torch.is_grad_enabled():
                return result
            # A deferred bias can be a live parameter. Give autograd a separate
            # output handle on the value pass and return the original leaf on replay.
            if isinstance(result, tuple):
                return tuple(_checkpoint_output(value) for value in result)
            return _checkpoint_output(result)

        return checkpoint(run, tensors)


def _checkpoint_output(value):
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError("Checkpoint strategies require a tensor or a flat tuple of tensors or None")
    return value.detach() if value.requires_grad else value


class CheckpointWithoutOutputStrategy(_RecomputeStrategy):
    """Discard the output at last use. Each invocation must release before the next starts."""

    discard_output = True

    def __init__(
        self,
        module=None,
        *,
        exit_event=None,
        enter_event=None,
        select_output=None,
        use_te=False,
        enabled=None,
    ):
        if exit_event is not None and enter_event is not None:
            raise ValueError("Specify only one of exit_event or enter_event")
        # A model outlives the expert stages created for individual schedules.
        self._hooks = WeakKeyDictionary()
        self._pending = None
        self.use_te = use_te
        if enter_event is not None:
            self._set_release_hook(enter_event, on_exit=False, selector=select_output)
        elif exit_event is not None:
            self._set_release_hook(exit_event, on_exit=True, selector=select_output)
        super().__init__(module, enabled=enabled)

    def register_hooks(self, module, add_cleanup):
        from megatron.core.ops.norm.fused_layer_norm import FusedLayerNorm

        if isinstance(module, FusedLayerNorm):
            raise TypeError("CheckpointWithoutOutputStrategy on FusedLayerNorm is unsupported")
        super().register_hooks(module, add_cleanup)

    def wrap_function(self, function, add_cleanup):
        add_cleanup(self._remove_release_hooks)
        for module, hooks in self._hooks.items():
            for on_exit, (selector, _) in hooks.items():
                self._set_release_hook(module, on_exit=on_exit, selector=selector)
        return super().wrap_function(function, add_cleanup)

    def _checkpoint_function(self, forward, tensors):
        from megatron.core.activation_policy.recompute import checkpointing

        if self._pending is not None:
            raise RuntimeError(
                "Checkpoint region called again before its previous output was released"
            )
        checkpoint = checkpointing.CheckpointWithoutOutput(
            fp8=self.use_te, retain_input_tensors=True
        )
        result = checkpoint.checkpoint(forward, *tensors)
        if checkpoint.outputs is not None:
            self._pending = checkpoint
        return result

    def _remove_release_hooks(self):
        for hooks in self._hooks.values():
            for on_exit, (selector, handle) in hooks.items():
                if handle is not None:
                    handle.remove()
                    hooks[on_exit] = (selector, None)
        self._pending = None

    def _set_release_hook(self, module, *, on_exit, selector=None):
        """Select backward triggers from the module output on exit or its inputs on entry."""
        if not isinstance(module, torch.nn.Module):
            raise TypeError("A release hook requires a torch.nn.Module")

        def release(value):
            self.clear_output(value if selector is None else selector(value))

        # Each (module, on_exit) slot holds one selector and its hook handle.
        # For example, changing an exit selector from out[0] to out[1] removes
        # the installed hook and registers its replacement, so only out[1]
        # triggers release. Before binding, the handle is None and the change
        # just replaces the selector that binding will install.
        hooks = self._hooks.setdefault(module, {})
        _, previous = hooks.get(on_exit, (None, None))
        if previous is not None:
            previous.remove()
        handle = None
        if self._cleanup is not None:
            if on_exit:
                handle = module.register_forward_hook(
                    ActivationStrategyHook(lambda _, args, output: release(output))
                )
            else:
                handle = module.register_forward_pre_hook(
                    ActivationStrategyHook(lambda _, args, kwargs: release((args, kwargs))),
                    with_kwargs=True,
                )
        hooks[on_exit] = (selector, handle)

    def release_before(self, function, *, select_input):
        """Use a downstream callable's selected input as the backward trigger."""

        @wraps(function)
        def scheduled_call(*args, **kwargs):
            if self._pending is not None:
                self.clear_output(select_input(*args, **kwargs))
            return function(*args, **kwargs)

        return scheduled_call

    def release_after(self, function, *, select_output=None):
        """Bind the last consumer when the schedule executes a standalone callable."""

        @wraps(function)
        def scheduled_call(*args, **kwargs):
            output = function(*args, **kwargs)
            if self._cleanup is not None:
                self.clear_output(output if select_output is None else select_output(output))
            return output

        return scheduled_call

    def clear_output(self, backward_triggers):
        """Release the pending output and rebuild it on the first consumer gradient."""
        from megatron.core.transformer.cuda_graphs import is_graph_warmup

        checkpoint = self._pending
        # A later graph's warmup uses temporary tensors. Keep the pending
        # checkpoint until the actual consumer runs during capture.
        if checkpoint is None or is_graph_warmup():
            return
        triggers = dict.fromkeys(
            t
            for t in tree_leaves(backward_triggers)
            if isinstance(t, torch.Tensor) and t.requires_grad
        )
        if triggers:
            for tensor in triggers:
                checkpoint.discard_output_and_register_recompute(tensor)
            self._pending = None


class CheckpointWithOutputStrategy(_RecomputeStrategy):
    """Keep the region's output and replay its computation in backward."""

    discard_output = False

    def __init__(
        self,
        module=None,
        *,
        use_te=False,
        enabled=None,
        input_filter=None,
        distribute_saved_activations=False,
        tp_group=None,
    ):
        self.distribute_saved_activations = distribute_saved_activations
        self.tp_group = tp_group
        self.use_te = use_te
        super().__init__(module, enabled=enabled, input_filter=input_filter)

    def wrap_function(self, function, add_cleanup):
        tp_group = self.tp_group
        if tp_group is None:
            owner = (
                self._module if self._module is not None else getattr(function, "__self__", None)
            )
            tp_group = getattr(owner, "tp_group", None)
        return partial(self._call_function, function, partial(self._checkpoint_function, tp_group))

    def _checkpoint_function(self, tp_group, forward, tensors):
        from megatron.core.activation_policy.recompute import checkpointing

        return checkpointing.precision_aware_checkpoint(
            forward,
            self.use_te,
            tp_group,
            *tensors,
            distribute_saved_activations=self.distribute_saved_activations,
        )
