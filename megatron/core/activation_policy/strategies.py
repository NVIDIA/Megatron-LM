# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Checkpoint strategies for child modules and bound methods."""

from __future__ import annotations

import functools

import torch

from megatron.core.activation_policy.recompute import checkpointing as _checkpointing
from megatron.core.activation_policy.recompute.checkpointing import precision_aware_checkpoint
from megatron.core.activation_policy.runtime import Event


class Strategy:
    """Execution policy for a registered region."""

    def __init__(self, region):
        self.region = region
        self._registry = None

    def boundaries(self):
        """Yield (event, callback) pairs bound once during model setup."""
        return ()

    def get_forward_func(self, owner, forward):
        """Return the callable to execute for this region."""
        raise NotImplementedError


class CheckpointWithoutOutputStrategy(Strategy):
    """Discard a checkpoint's output at the boundary declared by its owner."""

    def __init__(
        self,
        region,
        *,
        release_event,
        release_on_exit=True,
        recompute_on=None,
        retain_input_tensors=True,
        training_only=False,
    ):
        super().__init__(region)
        self.training_only = training_only
        self.retain_input_tensors = retain_input_tensors
        self.release_on = Event(release_event, "exit" if release_on_exit else "enter")
        self.recompute_on = recompute_on
        self._select_output = None
        self._alternate_exits = {}
        self._checkpoint = None
        self._rebuild_checkpoint = None

    def boundaries(self):
        yield self.release_on, self._release
        if self.recompute_on is not None and self.recompute_on != self.release_on:
            yield self.recompute_on, self._register_rebuild
        for target, select_output in self._alternate_exits.items():
            yield Event.exit(target), functools.partial(self._release_selected, select_output)

    def release_on_exit(self, branch, *, select_output=None):
        """Retarget release when a wrapper replaces the layer's residual add."""
        self.release_on = Event.exit(branch)
        self._select_output = select_output
        if self._registry is not None:
            self._registry.refresh_boundaries()

    def release_on_enter(self, target):
        self.release_on = Event.enter(target)
        self._select_output = None
        if self._registry is not None:
            self._registry.refresh_boundaries()

    def also_release_on_exit(self, target, *, select_output):
        """Handle an alternate execution path. A selector returning None skips this exit."""
        self._alternate_exits[target] = select_output
        if self._registry is not None:
            self._registry.refresh_boundaries()

    def wrap_release(self, function):
        """Bind a schedule-local callable as an alternate release point at schedule construction."""

        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            output = function(*args, **kwargs)
            self.clear_output(output)
            return output

        return wrapped

    def _release_selected(self, select_output, output):
        triggers = select_output(output)
        if triggers is not None:
            self.clear_output(triggers)

    def _release(self, output):
        if self.recompute_on is not None and self.recompute_on != self.release_on:
            checkpoint, self._checkpoint = self._checkpoint, None
            if checkpoint is not None:
                checkpoint.release_outputs()
        elif self._select_output is None:
            self.clear_output(output)
        else:
            self._release_selected(self._select_output, output)

    def _register_rebuild(self, value):
        checkpoint, self._rebuild_checkpoint = self._rebuild_checkpoint, None
        if checkpoint is not None:
            tensors = _grad_tensors(value)
            if not tensors:
                raise ValueError("recompute_on requires a differentiable boundary tensor")
            for tensor in tensors:
                checkpoint.register_recompute_hook(tensor)

    def get_forward_func(self, owner, forward):
        return functools.partial(self._checkpointed_forward, owner, forward)

    def _checkpointed_forward(self, owner, forward, *args, **kwargs):
        if not torch.is_grad_enabled() or (self.training_only and not owner.training):
            return forward(*args, **kwargs)
        checkpoint = _checkpointing.CheckpointWithoutOutput(
            retain_input_tensors=self.retain_input_tensors
        )
        tensors, flat_forward = _checkpoint_call(forward, args, kwargs)
        output = checkpoint.checkpoint(flat_forward, *tensors)
        self._checkpoint = checkpoint if checkpoint.outputs is not None else None
        if self.recompute_on is not None and self.recompute_on != self.release_on:
            self._rebuild_checkpoint = self._checkpoint
        return output

    def clear_output(self, backward_triggers):
        """Release the latest output after its final forward use.

        Supply a downstream tensor on each backward path that can read the output.
        The first gradient to arrive rebuilds it for all consumers.
        """
        checkpoint, self._checkpoint = self._checkpoint, None
        self._rebuild_checkpoint = None
        if checkpoint is not None:
            for tensor in _grad_tensors(backward_triggers):
                checkpoint.discard_output_and_register_recompute(tensor)


def _grad_tensors(value):
    """Unique differentiable tensor leaves at an observed boundary."""
    from torch.utils._pytree import tree_leaves

    return list(
        dict.fromkeys(
            t for t in tree_leaves(value) if isinstance(t, torch.Tensor) and t.requires_grad
        )
    )


def _checkpoint_call(forward, args, kwargs):
    """Pass tensor inputs through autograd and reconstruct the original call on replay."""
    from torch.utils._pytree import tree_flatten, tree_unflatten

    values, spec = tree_flatten((args, kwargs))
    positions = [i for i, value in enumerate(values) if isinstance(value, torch.Tensor)]
    tensors = [values[i] for i in positions]
    for i in positions:
        values[i] = None

    def flat_forward(*flat):
        rebuilt = values.copy()
        for i, tensor in zip(positions, flat):
            rebuilt[i] = tensor
        args, kwargs = tree_unflatten(rebuilt, spec)
        return forward(*args, **kwargs)

    return tensors, flat_forward


class CheckpointStrategy(Strategy):
    """Keep the region's output and replay its computation in backward."""

    def __init__(self, region, *, active_when=None):
        super().__init__(region)
        self.active_when = active_when

    def get_forward_func(self, owner, forward):
        return functools.partial(self._checkpointed_forward, owner, forward)

    def _checkpointed_forward(self, owner, forward, *args, **kwargs):
        if self.active_when is not None and not self.active_when(owner):
            return forward(*args, **kwargs)
        tensors, flat_forward = _checkpoint_call(forward, args, kwargs)
        return precision_aware_checkpoint(
            flat_forward, owner.config, owner.pg_collection.tp, *tensors
        )
