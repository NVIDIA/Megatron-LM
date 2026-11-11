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

"""Module mixin for the minimal Megatron-FSDP path."""

# Postpone annotations so FsdpModule can refer to itself in method signatures.
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import cast
from weakref import ref

import torch
from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Shard
from torch.distributed.tensor.placement_types import Placement

from ..mixed_precision import MixedPrecisionPolicy
from .context import FsdpContext, GradientFinalizationMode
from .countdown import Countdown
from .dbuffer import DBuffer
from .indexed_order import IndexedOrder
from .module_utils import get_parameter_owner
from .parameter_group import FsdpParameterGroup, effective_dtype, get_containing_parameter_group
from .placement import BlockAtomic, RowAtomic
from .schedule import SchedulePolicy


def _is_in_backward() -> bool:
    """Return whether the current thread is executing an autograd GraphTask."""
    return torch._C._current_graph_task_id() != -1


class FsdpContext:
    """Runtime stream and prefetch state shared by FSDP roots constructed together."""

    allgather_stream: torch.cuda.Stream
    reduce_scatter_stream: torch.cuda.Stream
    # HFSDP/HSDP need explicit last-microbatch state. First-microbatch state is
    # unnecessary because each parameter group tracks whether model_weight is stale
    # after syncing from main_weight.
    is_last_microbatch: bool
    use_symmetric_memory: bool
    unify_communication_stream: bool
    # Static orders used to drive all-gather prefetch. We may want to switch to
    # capturing runtime order if static module order proves too fragile. Each
    # FsdpModule tracks its own materialized state via ``FsdpModule._unshard_event``.
    forward_order: IndexedOrder["FsdpModule"]
    backward_order: IndexedOrder["FsdpModule"]
    # The optimizer runs on the current stream and must wait for reductions on
    # this context's reduce-scatter stream. Each context owns its own stream, so
    # independent roots sharing a context need only one completion callback.
    _post_backward_hook_registered: bool
    # Fused-wgrad reduce-scatter inputs whose reductions may still be running. They are dropped
    # only after the current stream has waited for the reduce-scatter stream, so each buffer is
    # freed on the stream that allocated it without record_stream().
    _pending_fused_grad_buffers: list[DBuffer]

    def __init__(
        self,
        device: torch.device,
        use_symmetric_memory: bool = False,
        unify_communication_stream: bool = False,
        parameter_to_owner: dict[nn.Parameter, int] | None = None,
    ) -> None:
        """Create rank-local runtime state for FSDP modules on ``device``.

        Args:
            device: Device on which this context schedules communication.
            use_symmetric_memory: Whether modules constructed in this context allocate
                communication staging buffers from PyTorch's NCCL symmetric-memory pool.
            unify_communication_stream: Whether all-gathers and reduce-scatters share one
                communication stream to reduce peak transient memory.
            parameter_to_owner: Construction-time TensorAtomic owner assignments. See
                ``fully_shard_context``.
        """
        self.is_last_microbatch = True
        self.use_symmetric_memory = use_symmetric_memory
        self.unify_communication_stream = unify_communication_stream
        self.forward_order = IndexedOrder()
        self.backward_order = IndexedOrder()
        self._post_backward_hook_registered = False
        self._pending_fused_grad_buffers = []
        # Construction-only; empty after finalization.
        self._registered_modules: list[FsdpModule] = []
        self.parameter_to_owner = parameter_to_owner
        self._is_finalized = False
        self.allgather_stream = torch.cuda.Stream(device)
        if unify_communication_stream:
            # A unified stream lets an all-gather reuse the storage released by a
            # preceding reduce-scatter.
            self.reduce_scatter_stream = self.allgather_stream
        else:
            self.reduce_scatter_stream = torch.cuda.Stream(device)

    def register_module(self, module: "FsdpModule") -> None:
        """Register a module constructed in this context."""
        if self._is_finalized:
            raise RuntimeError("Cannot register an FSDP module after its context is finalized.")
        self._registered_modules.append(module)

    def finalize(self) -> None:
        """Finalize roots, names, and cross-root prefetch orders."""
        if self._is_finalized:
            raise RuntimeError("FSDP context is already finalized.")

        children: set[FsdpModule] = set()
        for module in self._registered_modules:
            _collect_fsdp_children(cast(nn.Module, module), children)
        # FsdpModules that are not descendants of any other FsdpModule.
        roots = [module for module in self._registered_modules if module not in children]

        for root in roots:
            root._is_root = True
            for name, module in cast(nn.Module, root).named_modules():
                if not isinstance(module, FsdpModule):
                    continue
                module._name = name
                self.forward_order.append(module)

        for root in reversed(roots):
            _collect_backward_order(cast(nn.Module, root), self.backward_order)

        self._registered_modules.clear()
        self.parameter_to_owner = None
        self._is_finalized = True

    def ensure_finalized(self) -> None:
        """Raise if construction has not completed for this context."""
        if not self._is_finalized:
            raise RuntimeError(
                "FSDP context is not finalized. Exit fully_shard_context before running forward."
            )

    def current_stream(self) -> torch.cuda.Stream:
        """Current stream on this context's device."""
        return torch.cuda.current_stream(self.allgather_stream.device)

    def defer_fused_grad_buffer(self, buffer: DBuffer) -> None:
        """Keep a fused gradient buffer alive until its reduce-scatter has completed."""
        self._pending_fused_grad_buffers.append(buffer)

    def release_fused_grad_buffers(self) -> None:
        """Drop deferred fused gradient buffers.

        Callers must first make the current stream wait for the reduce-scatter stream, so the
        compute stream that allocated these buffers can safely reuse their memory.
        """
        self._pending_fused_grad_buffers.clear()

    def post_backward(self) -> None:
        """Order current-stream consumers after this context's gradient reductions."""
        self.current_stream().wait_stream(self.reduce_scatter_stream)
        self.release_fused_grad_buffers()
        self._post_backward_hook_registered = False

    def register_post_backward_hook(self) -> None:
        """Register one context-level final callback for the current backward.

        Multiple FSDP roots can share this context. Waiting for the
        reduce-scatter stream in each root's ``post_backward()`` would prevent
        one root's backward compute from overlapping another root's gradient
        reductions. Wait once at context-level autograd completion instead.
        """

        if self._post_backward_hook_registered:
            return
        self._post_backward_hook_registered = True

        # TODO(wujingyue): Switch to torch.autograd.graph.queue_callback() when Megatron-LM
        # requires a PyTorch version that includes it:
        # https://github.com/pytorch/pytorch/pull/193958
        torch.autograd.Variable._execution_engine.queue_callback(self.post_backward)


class FsdpModule:
    """Mixin attached to modules managed by the minimal FSDP path."""

    _parameter_groups: tuple[FsdpParameterGroup, ...]
    _context: FsdpContext
    _trainable_parameter_countdown: Countdown
    _num_trainable_parameters: int
    _schedule_policy: SchedulePolicy
    # Recorded on the inner reduction stream after the groups' partial_grad for fused wgrads
    # was last allocated and zeroed.
    _partial_grad_event: torch.cuda.Event | None
    # ``phase`` is FORWARD between pre_forward() and post_forward(), BACKWARD
    # between pre_backward() and post_backward(), and RESTING otherwise. The only
    # exception is non-reentrant activation recomputation: it runs between pre_backward()
    # and post_backward(), preserving BACKWARD through its nested forward hooks.
    _phase: Phase

    def __init__(
        self,
        context: FsdpContext,
        mesh: DeviceMesh,
        model_weight_placements: tuple[Placement, ...],
        main_grad_placements: tuple[Placement, ...],
        main_weight_placements: tuple[Placement, ...],
        mixed_precision_policy: MixedPrecisionPolicy,
        grad_scale: float = 1.0,
        schedule_policy: SchedulePolicy = SchedulePolicy(),
        use_symmetric_memory: bool = False,
        shard_layout: ShardLayout = ShardLayout.PADDED,
    ) -> None:
        """Initialize FSDP runtime state on an already-constructed module.

        Args:
            shard_layout: Padded or unpadded rank segments for every parameter group.
                See ``fully_shard``.
        """
        self._context = context
        self._partial_grad_event = None
        self._phase = Phase.RESTING
        self._schedule_policy = schedule_policy
        owned_parameters = _collect_owned_parameters(self)
        if grad_scale <= 0:
            raise ValueError(f"grad_scale must be positive, got {grad_scale}.")
        parameter_groups = []
        for group_parameters in _group_parameters(owned_parameters):
            first_parameter = next(iter(group_parameters.values()))
            group_dtype = effective_dtype(first_parameter)
            parameter_groups.append(
                FsdpParameterGroup(
                    owning_module=self,
                    fqn_to_parameter=group_parameters,
                    mesh=mesh,
                    model_weight_placements=_specialize_placements(
                        model_weight_placements, group_dtype
                    ),
                    main_grad_placements=_specialize_placements(main_grad_placements, group_dtype),
                    main_weight_placements=_specialize_placements(
                        main_weight_placements, group_dtype
                    ),
                    mixed_precision_policy=mixed_precision_policy,
                    grad_scale=grad_scale,
                    use_symmetric_memory=use_symmetric_memory,
                    parameter_to_owner=context.parameter_to_owner,
                    shard_layout=shard_layout,
                )
            )
        self._parameter_groups = tuple(parameter_groups)
        self._trainable_parameter_countdown = Countdown(
            schedule_policy.grad_accumulation_count
            if schedule_policy.grad_accumulation_count is not None
            else sum(1 for _ in self._trainable_fsdp_parameters())
        )
        # The state-dict safety hook is registered unconditionally. It is still
        # required to keep loading a state dict safe when ``schedule_policy.register_hooks`` is
        # False (i.e. execution hooks are disabled), so it must not be turned off
        # together with the auto-execution hooks below.
        self.register_load_state_dict_pre_hook(FsdpModule._pre_load_state_dict)
        if schedule_policy.register_hooks:
            self._register_hooks()
        context.register_module(cast(nn.Module, self))

    @property
    def context(self) -> FsdpContext:
        """Return the FSDP context."""
        return self._context

    @property
    def phase(self) -> Phase:
        """Return this module's lifecycle phase."""
        return self._phase

    @phase.setter
    def phase(self, phase: Phase) -> None:
        """Transition this module between its valid lifecycle phases."""
        allowed_transitions = {
            (Phase.RESTING, Phase.FORWARD),
            (Phase.FORWARD, Phase.RESTING),
            (Phase.RESTING, Phase.BACKWARD),
            (Phase.BACKWARD, Phase.RESTING),
        }
        if (self._phase, phase) not in allowed_transitions:
            raise RuntimeError(f"Invalid FSDP module phase transition: {self._phase} -> {phase}.")
        self._phase = phase

    @property
    def name(self) -> str:
        """Return this FsdpModule's name."""
        return self.context.module_name(cast(nn.Module, self))

    def is_root(self) -> bool:
        """Return whether this module is an outermost FsdpModule in its context."""
        return self.context.is_root(cast(nn.Module, self))

    def _register_hooks(self) -> None:
        module = cast(nn.Module, self)
        # Use PyTorch's callback module argument instead of capturing self so
        # these hooks do not retain a deleted FSDP module.
        module.register_forward_pre_hook(
            lambda hooked_module, _args: cast(FsdpModule, hooked_module).pre_forward()
        )
        module.register_forward_hook(
            lambda hooked_module, _args, _output: cast(FsdpModule, hooked_module).post_forward()
        )
        module.register_full_backward_pre_hook(
            lambda hooked_module, _grad_output: cast(FsdpModule, hooked_module).pre_backward()
        )
        self.register_post_backward_hook(FsdpModule.post_backward)
        self.register_post_accumulate_grad_hook(FsdpModule.post_accumulate_grad)

    def register_post_backward_hook(self, post_backward_hook: Callable[[FsdpModule], None]) -> None:
        """Register weight-consumption completion, independently of parameter gradients.

        Without input gradients, PyTorch's module hook fires before internal
        backward. Defer that case to autograd completion instead.
        Custom schedulers must call context.post_backward() after each microbatch's backward.
        """

        def grad_checking_post_backward_hook(module, grad_input, _grad_output):
            if all(grad is None for grad in grad_input):
                context = module.context
                context._delayed_post_backward_callbacks.append((module, post_backward_hook))
            else:
                post_backward_hook(module)

        cast(nn.Module, self).register_full_backward_hook(grad_checking_post_backward_hook)

    def register_post_accumulate_grad_hook(
        self, post_accumulate_grad_hook: Callable[["FsdpModule"], None]
    ) -> None:
        """Register completion of owned gradients via parameter or delayed TE hooks."""
        module = cast(nn.Module, self)
        module_ref = ref(self)

        def post_accumulate_grad_hook_per_parameter(_: nn.Parameter) -> None:
            module = module_ref()
            if module is None:
                return
            if module._trainable_parameter_countdown.decrement():
                post_accumulate_grad_hook(module)

        for group in self._parameter_groups:
            if not group.requires_grad:
                continue
            for fsdp_parameter in group.fsdp_parameters:
                parameter = fsdp_parameter.unsharded
                # ``skip_backward_post_hook`` is TE's delayed-wgrad contract: these
                # gradients are materialized by ``backward_dw()``, not autograd.
                if not getattr(parameter, "skip_backward_post_hook", False):
                    parameter.register_post_accumulate_grad_hook(
                        post_accumulate_grad_hook_per_parameter
                    )
                    continue
                if len(fsdp_parameter.fqns) > 1:
                    raise ValueError(
                        "Tied parameters with delayed wgrad are not supported because "
                        "Transformer Engine does not accumulate their gradients. See "
                        "https://github.com/NVIDIA/TransformerEngine/issues/3437"
                    )
                parameter_module, _ = get_parameter_owner(module, fsdp_parameter.fqns[0])
                parameter_module.register_wgrad_accumulation_and_reduce_hooks(
                    lambda parameter=parameter: post_accumulate_grad_hook_per_parameter(parameter)
                )

    def _trainable_fsdp_parameters(self) -> Iterator[FsdpParameter]:
        """Iterate this module's trainable parameters in a stable order."""
        for group in self._parameter_groups:
            if not group.requires_grad:
                continue
            yield from group.fsdp_parameters

    def _has_delayed_weight_gradients(self) -> bool:
        """Whether any owned trainable parameter computes its gradient in backward_dw()."""
        return any(
            getattr(parameter.unsharded, "skip_backward_post_hook", False)
            for parameter in self._trainable_fsdp_parameters()
        )

    @staticmethod
    def _pre_load_state_dict(
        _module: nn.Module,
        _state_dict: dict[str, object],
        _prefix: str,
        local_metadata: dict[str, object],
        _strict: bool,
        _missing_keys: list[str],
        _unexpected_keys: list[str],
        _error_msgs: list[str],
    ) -> None:
        """Reject state-dict loads that replace parameters managed by FSDP."""
        # PyTorch propagates load_state_dict(assign=True) to pre-hooks through
        # this internal metadata key before replacing parameters and buffers.
        if local_metadata.get("assign_to_params_buffers", False):
            raise RuntimeError(
                "load_state_dict(assign=True) is not supported after fully_shard(). "
                "Load before fully_shard() or use an in-place load path with assign=False."
            )

    def pre_forward(self) -> None:
        """Prepare full parameters for forward compute and prefetch the next FsdpModule.

        While this FsdpModule computes, we issue the next FsdpModule's all-gather
        on the comm stream, so ``AG_{i+1}`` is launched before ``F_i`` finishes.
        """
        context = self.context
        # This is the first MFSDP hook to run, so finalize the context here once
        # before any module begins communication.
        context.ensure_finalized()
        # A reentrant checkpoint recomputes before the child module's backward-pre
        # hook runs. The active autograd GraphTask identifies that recomputation.
        is_recomputing = self.phase is Phase.BACKWARD or is_in_backward()
        if self.phase is not Phase.BACKWARD:
            self.phase = Phase.FORWARD
        # forward/backward each span multiple lifecycle methods (pre_forward ->
        # post_forward and pre_backward -> post_backward), so they keep explicit
        # push/pop instead of a single context scope.
        torch.cuda.nvtx.range_push(self._nvtx_label("forward"))

        if self.is_root():
            context.allgather_stream.wait_stream(context.current_stream())

        # A checkpointed region recomputes all of its modules before the first of them starts
        # its backward, so main_grad is set only in each module's pre_backward().
        self._unshard(
            prefetch="forward" if not is_recomputing else "none", prepare_fused_grad_buffers=False
        )

        def should_prefetch() -> bool:
            """Whether this call can prefetch using the established training trace."""
            if context.is_recording_execution_order:
                return False
            # Evaluation usually runs forward only, so it needs a different execution
            # order from the training trace, which includes backward events.
            # Disabling prefetch may slow evaluation by losing all-gather/compute overlap.
            # TODO: Use a separate forward-only execution order to restore that overlap.
            if not cast(nn.Module, self).training:
                return False
            if context.prefetch_order is PrefetchOrder.RECORDED:
                return True
            # A REGISTRATION order has no recomputation events.
            return not is_recomputing

        self.unshard(Phase.FORWARD, prefetch=should_prefetch())

    def unshard(self, phase: Phase | None = None, prefetch: bool = False) -> None:
        """Unshard this FsdpModule's parameter groups immediately.

        Args:
            phase: In what phase this module runs. None unshards for every phase.
            prefetch: Whether to also prefetch successors in the module order of
                ``phase``, which must then be FORWARD or BACKWARD.

        External schedulers invoking this directly (rather than through the
        automatic ``pre_forward`` hook) must first synchronize the all-gather
        stream on the root by calling
        ``context.allgather_stream.wait_stream(context.current_stream())``
        before this when ``self.is_root()``; the automatic forward path
        performs that root sync in ``pre_forward()`` immediately before this.
        """
        with self._nvtx_range("unshard"):
            compute_stream = self.context.current_stream()
            self._unshard_parameter_groups(phase)
            # Compute waits only for this FsdpModule's all-gather (the prefetch below is
            # issued afterwards, so it is free to run concurrently with this FsdpModule).
            with torch.cuda.stream(compute_stream):
                for group in self._parameter_groups:
                    group.wait_for_unshard(phase)

            if not prefetch:
                return
            match phase:
                case Phase.FORWARD:
                    prefetch_size = self._schedule_policy.forward_prefetch_size
                case Phase.BACKWARD:
                    self._prefetch_parameter_groups(
                        context.execution_order, self._schedule_policy.backward_prefetch_size
                    )
                case _:
                    raise ValueError(
                        f"Prefetching requires a FORWARD or BACKWARD phase, got {phase!r}."
                    )
            order = self.context.execution_order
            event = ExecutionEvent(cast(nn.Module, self), phase)
            if order.peek() != event:
                raise RuntimeError(
                    "FSDP module calls diverged from the expected execution order "
                    f"at position {order.position}: expected {order.peek()}, got {event}."
                )
                if prepare_fused_grad_buffers:
                    # Queue the next module's reduce-scatter input before this module's
                    # reduce-scatter, so it can be freed right after its own. Only the next
                    # module, whatever the prefetch budget, keeps two buffers alive at most.
                    next_module = context.backward_order.next_item()
                    if next_module is not None:
                        cast(FsdpModule, next_module)._allocate_fused_grad_buffers()

    def _prefetch_parameter_groups(self, order: ExecutionOrder, prefetch_size: int | None) -> None:
        """Prefetch successors of the current event and advance once."""
        prefetched_size = 0
        for next_event in order.successors():
            if prefetch_size is not None and prefetched_size >= prefetch_size:
                break
            fsdp_module = cast(FsdpModule, next_event.module)
            fsdp_module._unshard_parameter_groups(next_event.phase)
            if prefetch_size is None:
                break
            prefetched_size += fsdp_module.num_parameter_elements
        order.advance()

    def _unshard_parameter_groups(self, phase: Phase | None) -> None:
        """Ask each group to gather missing weights on the all-gather stream."""
        if phase not in (Phase.FORWARD, Phase.BACKWARD, None):
            raise ValueError(
                f"Unsharding requires a FORWARD, BACKWARD, or None phase, got {phase!r}."
            )
        # Recomputation that does not re-enter this module's pre_forward reads MXFP8 rowwise
        # planes in backward, so gather them together with columnwise ones. Other dtype
        # weights serve both phases already.
        if phase is Phase.BACKWARD and self._schedule_policy.unshard_all_planes_in_backward:
            phase = None
        with torch.cuda.stream(self.context.allgather_stream):
            for group in self._parameter_groups:
                group.unshard_parameters(phase)

    def _preallocate_partial_grads(self) -> None:
        """Allocate and zero the partial_grad that TE writes fused wgrads into, if not done yet."""
        groups = [
            group
            for group in self._parameter_groups
            if group.fuse_wgrad_accumulation
            and group.requires_inner_reduction
            and group.partial_grad is None
        ]
        if not groups:
            return
        reduce_scatter_stream = self.context.reduce_scatter_stream
        with torch.cuda.stream(reduce_scatter_stream):
            for group in groups:
                group.partial_grad = group.allocate_partial_grad_buffer()
                group.partial_grad.local_buffer.zero_()
            self._partial_grad_event = inner_reduction_stream.record_event()

    def post_forward(self) -> None:
        """Return parameters to their sharded resting state after forward compute."""
        is_recomputing = self.phase is Phase.BACKWARD or is_in_backward()
        if is_recomputing:
            self._release_unsharded_storage(rowwise_only=True)
        else:
            self.reshard()
        if self.phase is Phase.FORWARD:
            self.phase = Phase.RESTING
        torch.cuda.nvtx.range_pop()

    def reshard(self) -> None:
        """Bind sharded parameters and release full parameter storage."""
        with self._nvtx_range("reshard"):
            self.bind_sharded_parameters()
            self.release_unsharded_storage()

    def bind_sharded_parameters(self) -> None:
        """Install sharded parameter references without changing storage."""
        for group in self._parameter_groups:
            group.bind_sharded_parameters()

    def release_unsharded_storage(self) -> None:
        """Free full parameter storage after compute without changing bindings."""
        with self._nvtx_range("release_unsharded_storage"):
            self._release_unsharded_storage()

    def _release_unsharded_storage(self, *, rowwise_only: bool = False) -> None:
        """Select and release gathered storage after the current compute finishes."""
        if rowwise_only:
            groups_to_release = tuple(
                group for group in self._parameter_groups if group.is_rowwise_unsharded
            )
        else:
            groups_to_release = self._parameter_groups
        if not groups_to_release:
            return
        allgather_stream = self.context.allgather_stream
        allgather_stream.wait_stream(self.context.current_stream())
        # Release on the all-gather stream where unsharded storage was allocated,
        # so no record_stream() call is required for the storage.
        with torch.cuda.stream(allgather_stream):
            for group in groups_to_release:
                group.release_unsharded_storage(rowwise_only=rowwise_only)

    def pre_backward(self) -> None:
        """Prepare full parameters and prefetch the next FsdpModule in backward order."""
        if self.phase is Phase.BACKWARD:
            # A shared invocation may still be awaiting the final callback.
            return
        if (
            self.context.gradient_finalization_mode
            is GradientFinalizationMode.REDUCE_OUTER_AND_WAIT
            and self._has_delayed_weight_gradients()
        ):
            raise RuntimeError(
                "Delayed weight gradients require "
                "context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER) "
                "around backward and backward_dw(), then finish_grad_sync() before "
                "the optimizer step. Use SKIP_OUTER for earlier accumulation calls."
            )
        self.phase = Phase.BACKWARD
        torch.cuda.nvtx.range_push(self._nvtx_label("backward"))
        context = self.context
        if context.is_recording_execution_order:
            context.execution_order.append(ExecutionEvent(cast(nn.Module, self), Phase.BACKWARD))
        if self.is_root():
            context.register_post_backward_hook()
            context.pre_backward()

        prefetch = not context.is_recording_execution_order
        self.unshard(Phase.BACKWARD, prefetch=prefetch)

        # TE writes fused wgrads into partial_grad, which the previous module in backward order
        # allocated; the first module allocates its own. Wait for it even so: when that module is
        # this one's parent, none of its reductions has run yet. Groups that need no DP-inner
        # reduction have no partial_grad, and TE writes into main_grad instead.
        self._preallocate_partial_grads()
        if self._partial_grad_event is not None:
            current_stream.wait_event(self._partial_grad_event)
        for group in self._parameter_groups:
            if group.fuse_wgrad_accumulation:
                group.bind_main_grad()
        # Allocate the next module's while prefetching, ahead of this module's reduce-scatter, so
        # that it is freed right after its own. unshard() advanced the order to that module.
        if prefetch:
            next_event = context.execution_order.peek()
            if next_event is not None and next_event.phase is Phase.BACKWARD:
                cast(FsdpModule, next_event.module)._preallocate_partial_grads()

    def post_backward(self) -> None:
        """Finish this module's backward and release weights when safe."""
        if self.phase is not Phase.BACKWARD:
            return
        self.release_unsharded_storage()
        self.phase = Phase.RESTING
        torch.cuda.nvtx.range_pop()

    def post_accumulate_grad(self) -> None:
        """Pack completed gradients and immediately launch their reductions."""
        self.context.validate_grad_sync()
        self._reduce_gradient_groups()

    def _reduce_gradient_groups(self) -> None:
        """Pack gradients and launch their reductions.

        When overlap is enabled, the last-microbatch DP-outer reduction runs on its
        own stream so a group's DP-outer reduction overlaps the next group's DP-inner
        reduction; otherwise both share the reduce-scatter stream and stay serialized.
        """
        with self._nvtx_range("reduce_gradients"):
            context = self.context
            inner_reduction_stream = context.inner_reduction_stream

            for group in self._parameter_groups:
                if not group.requires_grad:
                    continue

                if group.requires_inner_reduction:
                    self._reduce_inner_gradients(group)
                else:
                    with torch.cuda.stream(reduce_scatter_stream):
                        partial_grad = group.allocate_partial_grad_buffer()

                if not context.is_last_microbatch:
                    continue
                # Finalize the DP-outer reduction. When overlap is enabled its stream is
                # distinct, so it overlaps the following group's DP-inner reduce; the
                # persistent accumulator and its optimizer-layout view stay alive across
                # the handoff. When disabled the stream aliases inner_reduction_stream and
                # this stays serialized.
                if context.outer_reduction_stream is not inner_reduction_stream:
                    context.outer_reduction_stream.wait_stream(inner_reduction_stream)
                with torch.cuda.stream(context.outer_reduction_stream):
                    group.reduce_outer_gradients()

    def _accumulate_local_gradients(self, group: FsdpParameterGroup) -> None:
        """Accumulate on compute without waiting for other groups' inner reductions."""
        group.accumulate_local_gradients()
        # The source gradients are read on compute, where they were allocated,
        # so their storage can be released without joining the reduction stream.
        for fsdp_parameter in group.fsdp_parameters:
            fsdp_parameter.unsharded.grad = None
        # Preserve the existing completion dependency for outer reduction and
        # finish_grad_sync(), without making compute wait for earlier collectives.
        self.context.inner_reduction_stream.wait_stream(self.context.current_stream())

    def _reduce_inner_gradients(self, group: FsdpParameterGroup) -> None:
        """Pack on compute and enqueue reduction on the inner reduction stream.

        Allocate the packing buffer on the inner stream, unless pre_backward() did for fused
        wgrads. On return, that stream contains the queued reduction and accumulation into
        main_grad.
        """
        current_stream = self.context.current_stream()
        inner_reduction_stream = self.context.inner_reduction_stream
        partial_grad = group.partial_grad
        group.partial_grad = None
        if partial_grad is None:
            with torch.cuda.stream(inner_reduction_stream):
                partial_grad = group.allocate_partial_grad_buffer()
            current_stream.wait_stream(inner_reduction_stream)
        group.copy_gradients_to_partial_buffer(partial_grad)
        inner_reduction_stream.wait_stream(current_stream)
        with torch.cuda.stream(inner_reduction_stream):
            group.reduce_inner_gradients(partial_grad)

    @property
    def parameter_groups(self) -> tuple[FsdpParameterGroup, ...]:
        """Parameter groups owned by this FsdpModule."""
        return self._parameter_groups

    @property
    def num_parameter_elements(self) -> int:
        """Return the number of unsharded parameter elements owned by this module."""
        return sum(
            parameter.unsharded.numel()
            for group in self._parameter_groups
            for parameter in group.fsdp_parameters
        )

    def _nvtx_label(self, operation: str) -> str:
        module_name = self.name or "<root>"
        return f"MFSDP {module_name} {operation}"

    @contextmanager
    def _nvtx_range(self, operation: str) -> Iterator[None]:
        """Scope an nvtx range to this context so an early return still pops it."""
        torch.cuda.nvtx.range_push(self._nvtx_label(operation))
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()


def _collect_owned_parameters(root_module: nn.Module) -> dict[str, nn.Parameter]:
    parameters: dict[str, nn.Parameter] = {}

    def visit(submodule: nn.Module, submodule_fqn: str) -> None:
        direct_parameters = submodule.named_parameters(recurse=False, remove_duplicate=False)

        for local_parameter_name, parameter in direct_parameters:
            parameter_fqn = (
                f"{submodule_fqn}.{local_parameter_name}" if submodule_fqn else local_parameter_name
            )
            if get_containing_parameter_group(parameter) is not None:
                raise ValueError(
                    f"Parameter {parameter_fqn!r} is already owned by another FsdpModule."
                )
            parameters[parameter_fqn] = parameter

        for child_name, child_module in submodule.named_children():
            if isinstance(child_module, FsdpModule):
                continue
            child_fqn = f"{submodule_fqn}.{child_name}" if submodule_fqn else child_name
            visit(child_module, child_fqn)

    visit(root_module, "")
    return parameters


def _group_parameters(parameters: dict[str, nn.Parameter]) -> list[dict[str, nn.Parameter]]:
    grouped: dict[tuple[torch.dtype, bool], dict[str, nn.Parameter]] = {}
    for name, parameter in parameters.items():
        key = (effective_dtype(parameter), parameter.requires_grad)
        grouped.setdefault(key, {})[name] = parameter
    return [grouped[key] for key in grouped]


def _specialize_placements(
    placements: tuple[Placement, ...], group_dtype: torch.dtype
) -> tuple[Placement, ...]:
    """Specialize public placements for one homogeneous parameter group.

    Map Torch's user-facing ``Shard(0)`` to ``BlockAtomic`` for MXFP8 groups
    and ``RowAtomic`` for ordinary floating-point groups.
    """
    if group_dtype not in (torch.uint8, torch.float32, torch.bfloat16, torch.float16):
        raise NotImplementedError(f"Unsupported group dtype: {group_dtype}.")
    for placement in placements:
        if type(placement) is Shard and placement.dim != 0:
            raise NotImplementedError(
                "MFSDP currently supports only dim-0 Shard placements, " f"got {placement!r}."
            )
    placement_type = BlockAtomic(32) if group_dtype == torch.uint8 else RowAtomic()
    return tuple(
        placement_type if type(placement) is Shard else placement for placement in placements
    )
