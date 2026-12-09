# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Checkpoint strategies for child modules."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from contextvars import ContextVar
from functools import partial, wraps
from weakref import WeakKeyDictionary, WeakSet

import torch
from torch.utils._pytree import tree_leaves

from megatron.core.activation_policy.recompute import checkpointing
from megatron.core.activation_policy.runtime import ActivationStrategy

# Keep the public Strategy spelling for existing policy subclasses.
Strategy = ActivationStrategy


# Calls can nest or run in separate threads. Only active calls live on these stacks.
_calls = ContextVar("activation_policy_calls", default=())
_replaying = ContextVar("activation_policy_replay", default=(None, 0))
_stage_producers = ContextVar("activation_policy_stage_producers", default=())


def _captured_forward_hook(hook):
    """This hook executes during local CUDA graph capture and needs no Python replay."""
    hook._cuda_graph_captured_forward_hook = True
    return hook


class _ReplayComplete(Exception):
    """The replay reached the exact output boundary of the original checkpoint."""


class _RecomputeStrategy(ActivationStrategy):
    """Checkpoint the module call between the entry and exit hooks."""

    use_te = False
    enabled = None
    first_pass = None
    input_filter = None
    distribute_saved_activations = False
    tp_group = None

    def register_hooks(self, module, add_cleanup):
        # Module aliases share the same hooks even when their owners hold separate handles.
        if any(
            isinstance(getattr(hook, "__self__", None), _RecomputeStrategy)
            for hook in module._forward_pre_hooks.values()
        ):
            raise ValueError("This module already has a recompute policy")
        self._entry = module.register_forward_pre_hook(self._enter, prepend=True, with_kwargs=True)
        add_cleanup(self._entry.remove)
        exit_hook = module.register_forward_hook(self._leave, always_call=True)
        add_cleanup(exit_hook.remove)

    @_captured_forward_hook
    def _enter(self, module, args, kwargs):
        _calls.set((*_calls.get(), (self, None)))
        if _replaying.get()[0] is self or checkpointing.managed_checkpoint_function() is module:
            return
        frame = self._new_frame(self._replay, args, kwargs)
        if frame is None:
            return
        # Replay enters through module.__call__ using the original inputs.
        # An earlier transforming pre-hook would consequently be applied twice.
        if next(iter(module._forward_pre_hooks)) != self._entry.id:
            raise RuntimeError("Recompute must be the first local forward pre-hook")
        frame.enter()
        _calls.set((*_calls.get()[:-1], (self, frame)))

    def _new_frame(self, function, args, kwargs):
        from megatron.core.transformer.cuda_graphs import is_graph_capturing, is_graph_warmup

        if (
            not torch.is_grad_enabled()
            or is_graph_warmup()
            or (self.enabled is not None and not self.enabled())
        ):
            return None
        if self.input_filter is not None and not self.input_filter(args, kwargs):
            return None
        if not self.discard_output and is_graph_capturing():
            return None
        forward, tensors = checkpointing.prepare_checkpoint_call(function, args, kwargs)
        if not any(t.requires_grad for t in tensors):
            return None
        return checkpointing.HookedCheckpoint(
            forward,
            tensors,
            use_te=self.use_te,
            discard_output=self.discard_output,
            distribute_saved_activations=self.distribute_saved_activations,
            tp_group=self.tp_group,
        )

    def wrap_function(self, function, add_cleanup):
        return partial(self._call_function, function)

    def _call_function(self, function, *args, **kwargs):
        managed = checkpointing.managed_checkpoint_function()
        if getattr(managed, "__wrapped__", managed) is function:
            return function(*args, **kwargs)
        first_pass = self.first_pass or function
        frame = self._new_frame(function, args, kwargs)
        if frame is None:
            if self.first_pass is None:
                return function(*args, **kwargs)
            from megatron.core.transformer.cuda_graphs import is_graph_capturing, is_graph_warmup

            # A graph records training gradients directly. A value-only call never
            # builds a graph through the inference kernels, even with frozen inputs.
            if torch.is_grad_enabled() and (is_graph_warmup() or is_graph_capturing()):
                return function(*args, **kwargs)
            with torch.no_grad():
                return first_pass(*args, **kwargs)
        frame.enter()
        try:
            output = first_pass(*args, **kwargs)
        except BaseException:
            frame.finish(None)
            raise
        return self._finish(frame, output)

    def _leave(self, module, args, output):
        calls = _calls.get()
        if not calls or calls[-1][0] is not self:
            return
        _, frame = calls[-1]
        _calls.set(calls[:-1])
        if _replaying.get() == (self, len(calls) - 1) and output is not None:
            raise _ReplayComplete(output)
        if frame is not None:
            return self._finish(frame, output)

    def _finish(self, frame, output):
        return frame.finish(output)

    def _replay(self, *args, **kwargs):
        token = _replaying.set((self, len(_calls.get())))
        try:
            self._module(*args, **kwargs)
            raise RuntimeError("Checkpoint replay did not reach its module boundary")
        except _ReplayComplete as done:
            return done.args[0]
        finally:
            _replaying.reset(token)


class CheckpointWithoutOutputStrategy(_RecomputeStrategy):
    """Release a module's output at its last forward use and rebuild it for backward."""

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
        self._attached = False
        # The output's autograd node owns the invocation lifetime. Values must
        # hold detached storage aliases so an abandoned graph can drop the key.
        self._pending = WeakKeyDictionary()
        self._producer_id = object()
        self.use_te = use_te
        self.enabled = enabled
        if enter_event is not None:
            self.also_release_on_enter(enter_event, select_output=select_output)
        elif exit_event is not None:
            self.also_release_on_exit(exit_event, select_output=select_output)
        super().__init__(module)

    def register_hooks(self, module, add_cleanup):
        from megatron.core.ops.norm.fused_layer_norm import FusedLayerNorm

        if isinstance(module, FusedLayerNorm):
            raise TypeError("CheckpointWithoutOutputStrategy on FusedLayerNorm is unsupported")
        super().register_hooks(module, add_cleanup)
        self._install_release_hooks(add_cleanup)

    def wrap_function(self, function, add_cleanup):
        self._install_release_hooks(add_cleanup)
        return super().wrap_function(function, add_cleanup)

    def _finish(self, frame, output):
        result = frame.finish(output)
        for tensor in tree_leaves(result):
            if isinstance(tensor, torch.Tensor) and tensor.grad_fn is not None:
                node = tensor.grad_fn  # All tensor outputs share this recorded region.
                node._discard_output_producer = self._producer_id
                self._pending[node] = frame
                for policy, nodes in reversed(_stage_producers.get()):
                    if policy is self:
                        nodes.add(node)
                        break
                break
        return result

    def _install_release_hooks(self, add_cleanup):
        add_cleanup(self._remove_release_hooks)
        self._set_attached(True)

    def _remove_release_hooks(self):
        self._set_attached(False)
        self._pending.clear()

    def _set_attached(self, attached):
        self._attached = attached
        for module, hooks in self._hooks.items():
            for on_exit, (selector, _) in hooks.items():
                self._set_release_hook(module, selector, on_exit=on_exit)

    def also_release_on_enter(self, module, *, select_output=None):
        """Use the module's (args, kwargs) as backward triggers."""
        self._set_release_hook(module, select_output, on_exit=False)

    def also_release_on_exit(self, module, *, select_output=None):
        """Use the module's output as backward triggers."""
        self._set_release_hook(module, select_output, on_exit=True)

    def _set_release_hook(self, module, selector, *, on_exit):
        if not isinstance(module, torch.nn.Module):
            raise TypeError("A release hook requires a torch.nn.Module")

        def release(value):
            self.clear_output(value if selector is None else selector(value))

        hooks = self._hooks.setdefault(module, {})
        _, previous = hooks.get(on_exit, (None, None))
        if previous is not None:
            previous.remove()
        handle = None
        if self._attached:
            if on_exit:
                handle = module.register_forward_hook(lambda _, args, output: release(output))
            else:

                @_captured_forward_hook
                def release_on_enter(_, args, kwargs):
                    release((args, kwargs))

                handle = module.register_forward_pre_hook(release_on_enter, with_kwargs=True)
        hooks[on_exit] = (selector, handle)

    def release_after(self, function, *, select_output=None):
        """Bind the last consumer when the schedule executes a standalone callable."""

        @wraps(function)
        def scheduled_call(*args, **kwargs):
            output = function(*args, **kwargs)
            if self._attached:
                self.clear_output(output if select_output is None else select_output(output))
            return output

        return scheduled_call

    def _producer_nodes(self, tensor, pending):
        """Find this producer on each incoming branch, including through views."""
        queue = deque([tensor.grad_fn])
        seen = set()
        if len(pending) == 1:
            # An input cannot depend on its own producer. Stop residual paths
            # here instead of searching the preceding layers of the model.
            producer = next(iter(pending))
            seen.update(parent for parent, _ in producer.next_functions)
        found = set()
        while queue:
            node = queue.popleft()
            if node is None or node in seen:
                continue
            seen.add(node)
            if getattr(node, "_discard_output_producer", None) is self._producer_id:
                # A previous call to the same producer can be upstream of this
                # invocation. Its last-use event is independent of this one.
                if node in pending:
                    found.add(node)
                    if len(found) == len(pending):
                        break
                continue
            queue.extend(parent for parent, _ in node.next_functions)
        return found

    @staticmethod
    def _triggers(value):
        return dict.fromkeys(
            t for t in tree_leaves(value) if isinstance(t, torch.Tensor) and t.requires_grad
        )

    def _release(self, node, triggers):
        frame = self._pending.pop(node, None)
        if frame is not None:
            for tensor in triggers:
                frame.discard_output_and_register_recompute(tensor)

    def clear_output(self, backward_triggers):
        """Release reachable invocations at their last use and rebuild on their gradient paths."""
        if not self._pending:
            return
        pending = set(self._pending)
        matches = {}
        for tensor in self._triggers(backward_triggers):
            for node in self._producer_nodes(tensor, pending):
                matches.setdefault(node, []).append(tensor)
        for node, triggers in matches.items():
            self._release(node, triggers)

    def release_across_stages(self, producer_stage, consumer_stage):
        """Carry producer identities across this schedule plan's detached stage inputs."""
        nodes = WeakSet()

        @wraps(producer_stage)
        def produce(*args, **kwargs):
            nodes.clear()
            token = _stage_producers.set((*_stage_producers.get(), (self, nodes)))
            try:
                return producer_stage(*args, **kwargs)
            finally:
                _stage_producers.reset(token)

        @wraps(consumer_stage)
        def consume(*args, **kwargs):
            result = consumer_stage(*args, **kwargs)
            triggers = self._triggers(result)
            if triggers:
                for node in list(nodes):
                    self._release(node, triggers)
            nodes.clear()
            return result

        return produce, consume


class CheckpointWithOutputStrategy(_RecomputeStrategy):
    """Keep the region's output and replay its computation in backward."""

    discard_output = False

    def __init__(
        self,
        module=None,
        *,
        use_te=False,
        enabled=None,
        first_pass=None,
        input_filter=None,
        distribute_saved_activations=False,
        tp_group=None,
    ):
        self.distribute_saved_activations = distribute_saved_activations
        self.tp_group = tp_group
        self.input_filter = input_filter
        self.first_pass = first_pass
        self.use_te = use_te
        self.enabled = enabled
        super().__init__(module)


class TensorParallelCheckpointStrategy(ActivationStrategy):
    """Checkpoint a callable with the native TP/TE backend and optional input sharding."""

    def __init__(self, config, tp_group, *, context=nullcontext):
        super().__init__()
        self.config = config
        self.tp_group = tp_group
        self.context = context

    def wrap_function(self, function, add_cleanup):
        @wraps(function)
        def run(*args, **kwargs):
            forward, tensors = checkpointing.prepare_checkpoint_call(function, args, kwargs)
            with self.context():
                return checkpointing.precision_aware_checkpoint(
                    forward,
                    self.config,
                    self.tp_group,
                    *tensors,
                    distribute_saved_activations=self.config.distribute_saved_activations,
                )

        return run
