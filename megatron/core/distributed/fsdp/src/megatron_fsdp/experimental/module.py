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

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from functools import cached_property
from typing import cast
from weakref import ref

import torch
from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Shard
from torch.distributed.tensor.placement_types import Placement
from torch.utils.hooks import RemovableHandle

from ..mixed_precision import MixedPrecisionPolicy
from .context import FsdpContext, GradientFinalizationMode
from .countdown import Countdown
from .dbuffer import DBuffer
from .execution_order import ExecutionEvent, ExecutionOrder
from .module_utils import get_parameter_owner, is_in_backward
from .parameter_group import (
    FsdpParameter,
    FsdpParameterGroup,
    effective_dtype,
    get_containing_parameter_group,
)
from .phase import Phase
from .placement import BlockAtomic, RowAtomic, ShardLayout
from .schedule_policy import SchedulePolicy


class CudaGraphWeightSlot:
    """Share fixed gather addresses among layers that never compute at the same time."""

    owner: FsdpModule | None = None

    def __init__(self, layers: Sequence[FsdpModule], buffers: ExitStack) -> None:
        planes: dict[tuple[torch.dtype, bool, int], list[DBuffer]] = defaultdict(list)
        for layer in layers:
            for group in layer.parameter_groups:
                for index, plane in enumerate(group.gathered_weight_planes()):
                    planes[group.dtype, group.requires_grad, index].append(plane)

        for views in planes.values():
            largest = max(views, key=lambda plane: plane.local_buffer.numel())
            shared = torch.zeros_like(largest.local_buffer)
            for plane in views:
                buffers.callback(setattr, plane, "local_buffer", plane.local_buffer)
                plane.local_buffer = shared[: plane.local_buffer.numel()]


class FsdpModule:
    """Mixin attached to modules managed by the minimal FSDP path."""

    _parameter_groups: tuple[FsdpParameterGroup, ...]
    _context: FsdpContext
    _schedule_policy: SchedulePolicy
    # Called once per backward, after every owned trainable gradient completes.
    _post_accumulate_grad_hooks: list[Callable[[FsdpModule], None]]
    # Recorded after preallocating and zeroing fused partial_grad buffers.
    _partial_grad_preallocated: torch.cuda.Event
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
        self._partial_grad_preallocated = torch.cuda.Event()
        self._phase = Phase.RESTING
        self._schedule_policy = schedule_policy
        self._post_accumulate_grad_hooks = []
        self._fsdp_cuda_graph_capturing = False
        self._cuda_graph_nested_units: tuple[FsdpModule, ...] = ()
        self._cuda_graph_weight_slot: CudaGraphWeightSlot | None = None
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
        # The state-dict safety hook is registered unconditionally. It is still
        # required to keep loading a state dict safe when ``schedule_policy.register_hooks`` is
        # False (i.e. execution hooks are disabled), so it must not be turned off
        # together with the auto-execution hooks below.
        cast(nn.Module, self).register_load_state_dict_pre_hook(FsdpModule._pre_load_state_dict)
        if schedule_policy.register_hooks:
            self._register_hooks()
            self.register_post_accumulate_grad_hook(FsdpModule.post_accumulate_grad)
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
        self._execution_hooks = (
            module.register_forward_pre_hook(
                lambda hooked_module, _args: cast(FsdpModule, hooked_module).pre_forward()
            ),
            module.register_forward_hook(
                lambda hooked_module, _args, _output: cast(FsdpModule, hooked_module).post_forward()
            ),
            module.register_full_backward_pre_hook(
                lambda hooked_module, _grad_output: cast(FsdpModule, hooked_module).pre_backward()
            ),
            self.register_post_backward_hook(FsdpModule.post_backward),
        )

    def register_post_backward_hook(
        self, post_backward_hook: Callable[[FsdpModule], None]
    ) -> RemovableHandle:
        """Register weight-consumption completion, independently of parameter gradients.

        Without input gradients, PyTorch's module hook fires before internal
        backward. Defer that case to autograd completion instead.
        Custom schedulers that bypass the autograd completion callback must call
        ``context.post_microbatch()`` after each microbatch's backward to release deferred
        weights, then ``context.post_backward()`` once after the complete schedule.
        """

        def grad_checking_post_backward_hook(module, grad_input, _grad_output):
            if all(grad is None for grad in grad_input):
                context = module.context
                context._delayed_post_backward_callbacks.append((module, post_backward_hook))
            else:
                post_backward_hook(module)

        return cast(nn.Module, self).register_full_backward_hook(grad_checking_post_backward_hook)

    def register_post_accumulate_grad_hook(
        self, post_accumulate_grad_hook: Callable[["FsdpModule"], None]
    ) -> None:
        """Register a callback for when all owned gradients are complete.

        Registrations run in order, once per backward. The first one installs the single
        per-parameter hook that counts completed gradients, via parameter or delayed TE hooks.
        """
        if not self._post_accumulate_grad_hooks:
            self._register_gradient_completion_hooks()
        self._post_accumulate_grad_hooks.append(post_accumulate_grad_hook)

    def _register_gradient_completion_hooks(self) -> None:
        """Hook each owned gradient once, however many callbacks are registered."""
        module = cast(nn.Module, self)
        module_ref = ref(self)
        countdown = Countdown(sum(1 for _ in self._trainable_fsdp_parameters()))

        def post_accumulate_grad_hook_per_parameter(_: nn.Parameter) -> None:
            module = module_ref()
            if module is None or module._fsdp_cuda_graph_capturing:
                return
            if countdown.decrement():
                for post_accumulate_grad_hook in module._post_accumulate_grad_hooks:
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

    @contextmanager
    def fsdp_cuda_graph_capture(
        self,
        buffers: ExitStack,
        slot: CudaGraphWeightSlot | None = None,
        nested_units: tuple[FsdpModule, ...] = (),
    ) -> Iterator[None]:
        """Capture compute without FSDP hooks, retaining the weights until graph deletion."""
        buffers.callback(self._release_cuda_graph_weights)
        for group in self._parameter_groups:
            group.retain_unsharded_storage = True
        for hook in self._execution_hooks:
            hook.remove()
        self._fsdp_cuda_graph_capturing = True
        try:
            self.unshard()  # Capture both MXFP8 planes, including backward's columnwise data.
            yield
        finally:
            self._fsdp_cuda_graph_capturing = False
            self._register_hooks()
            self.reshard()
        self._cuda_graph_nested_units = nested_units
        if any(group.gathered_weight_planes() for group in self._parameter_groups):
            self._cuda_graph_weight_slot = slot

    def _release_cuda_graph_weights(self) -> None:
        self._cuda_graph_nested_units = ()
        self._cuda_graph_weight_slot = None
        for group in self._parameter_groups:
            group.retain_unsharded_storage = False
        self.reshard()

    def _call_cuda_graph(self, graph_func, *args, **kwargs):
        """Run the normal module hooks around replay, including backward-pre hooks."""
        if self._fsdp_cuda_graph_capturing:
            return graph_func(*args, **kwargs)
        # Nested units run inside the graph, so their own pre-forward hooks never fire.
        for unit in self._cuda_graph_nested_units:
            unit.unshard()
        module = cast(nn.Module, self)
        forward = vars(module).get("forward")
        module.forward = graph_func
        try:
            return nn.Module.__call__(module, *args, **kwargs)
        finally:
            if forward is None:
                del module.forward
            else:
                module.forward = forward

    @cached_property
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
        if self.phase is not Phase.BACKWARD:
            self.phase = Phase.FORWARD
        # forward/backward each span multiple lifecycle methods (pre_forward ->
        # post_forward and pre_backward -> post_backward), so they keep explicit
        # push/pop instead of a single context scope.
        torch.cuda.nvtx.range_push(self._nvtx_label("forward"))

        if self.is_root():
            context.allgather_stream.wait_stream(context.current_stream())

        event = ExecutionEvent(cast(nn.Module, self), ExecutionEvent.Kind.PRE_FORWARD)
        order = context.execution_order
        recording = context.is_recording_execution_order

        # Evaluation usually runs forward only, so it needs a different execution
        # order from the training trace, which includes backward events.
        # Disabling prefetch may slow evaluation by losing all-gather/compute overlap.
        # TODO: Use a separate forward-only execution order to restore that overlap.
        prefetch = not recording and cast(nn.Module, self).training
        if recording:
            # The first iteration is training. Include recomputation so replay
            # prefetches its forward weight planes.
            order.append(event)
        elif prefetch:
            order.consume(event)

        self.unshard(Phase.FORWARD, wait=True)
        if prefetch:
            self._prefetch_parameter_groups(order, self._schedule_policy.forward_prefetch_size)

    def unshard(self, phase: Phase | None = None, *, wait: bool = True) -> None:
        """Enqueue this module's all-gather and optionally make compute wait for it.

        Args:
            phase: Select the weights for this phase. None gathers both phases.
            wait: Make the compute stream wait for the gather. Prefetch uses False.

        External schedulers must order the root's all-gather stream after the current
        stream before issuing the gather.
        """
        with self._nvtx_range("unshard"):
            if phase not in (Phase.FORWARD, Phase.BACKWARD, None):
                raise ValueError(
                    f"Unsharding requires a FORWARD, BACKWARD, or None phase, got {phase!r}."
                )
            slot = self._cuda_graph_weight_slot
            if slot is not None:
                if slot.owner is not None and slot.owner is not self:
                    if not wait:
                        return  # Skip this prefetch; the hook gathers on demand.
                    raise RuntimeError(
                        f"{self.name} needs the slot still used by {slot.owner.name}."
                    )
                slot.owner = self
            # Recomputation that does not re-enter this module's pre_forward reads MXFP8 rowwise
            # planes in backward, so gather them together with columnwise ones. Other dtype
            # weights serve both phases already.
            gather_phase = phase
            if phase is Phase.BACKWARD and self._schedule_policy.unshard_all_planes_in_backward:
                gather_phase = None
            with torch.cuda.stream(self.context.allgather_stream):
                for group in self._parameter_groups:
                    group.unshard_parameters(gather_phase)

            if not wait:
                return
            with torch.cuda.stream(self.context.current_stream()):
                for group in self._parameter_groups:
                    group.wait_for_unshard(phase)

    def _prefetch_parameter_groups(self, order: ExecutionOrder, prefetch_size: int | None) -> None:
        """Prefetch weights for future hooks in this pass."""

        def weight_successors() -> Iterator[tuple[FsdpModule, Phase]]:
            for event in order.remaining():
                phase = _weight_prefetch_phase(event.kind)
                if phase is not None:
                    yield cast(FsdpModule, event.module), phase

        successors = weight_successors()
        if prefetch_size is None:
            # An unspecified budget prefetches just one successor.
            successor = next(successors, None)
            if successor is not None:
                module, phase = successor
                module.unshard(phase, wait=False)
            return

        while prefetch_size > 0:
            successor = next(successors, None)
            if successor is None:
                return
            module, phase = successor
            # If we're below the target, gather the entire next module.
            # That gather can put us over the target. Keep this behavior from
            # MFSDP v1 for now to avoid changing which gathers are issued.
            module.unshard(phase, wait=False)
            prefetch_size -= module.num_parameter_elements

    def _preallocate_partial_gradients(self) -> None:
        """Prepare the destination for fused weight gradients before backward."""
        inner_reduction_stream = self.context.inner_reduction_stream
        for group in self._parameter_groups:
            if not group.requires_grad:
                continue
            if not group.fuse_wgrad_accumulation:
                continue
            # The previous module may have already prepared this buffer during backward prefetch.
            if group.partial_grad is not None:
                continue
            if not group.requires_inner_reduction:
                group.partial_grad = group.main_grad
                continue
            with torch.cuda.stream(inner_reduction_stream):
                group.allocate_partial_gradients()
                inner_reduction_stream.record_event(self._partial_grad_preallocated)

    def _bind_partial_gradients(self) -> None:
        for group in self._parameter_groups:
            if group.requires_grad and group.fuse_wgrad_accumulation:
                group.bind_partial_gradients()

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
        # The stream wait above orders the next occupant's gather after this compute.
        slot = self._cuda_graph_weight_slot
        if not rowwise_only and slot is not None and slot.owner is self:
            slot.owner = None

    def pre_backward(self) -> None:
        """Prepare full parameters and prefetch the next FsdpModule in backward order."""
        if self.phase is Phase.BACKWARD:
            # A shared invocation may still be awaiting the final callback.
            return
        if (
            self.context.gradient_finalization_mode
            is GradientFinalizationMode.REDUCE_OUTER_AND_WAIT
            and self._has_delayed_weight_gradients
        ):
            raise RuntimeError(
                "Delayed weight gradients require "
                "context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER) "
                "around backward and backward_dw(), then finish_grad_sync() before "
                "the optimizer step. Use REDUCE_INNER_ONLY for earlier accumulation calls."
            )
        if self.context.autograd_completes_execution and self._has_delayed_weight_gradients:
            raise RuntimeError(
                "Delayed weight gradients require "
                "RuntimePolicy(autograd_completes_execution=False) and context.post_backward() "
                "after backward_dw(): backward_dw() produces gradients after autograd completes."
            )
        context = self.context
        event = ExecutionEvent(cast(nn.Module, self), ExecutionEvent.Kind.PRE_BACKWARD)
        order = context.execution_order
        recording = context.is_recording_execution_order
        if recording:
            order.append(event)
        else:
            order.consume(event)

        self.phase = Phase.BACKWARD
        torch.cuda.nvtx.range_push(self._nvtx_label("backward"))
        if self.is_root():
            context.register_post_backward_hook()
            context.pre_backward()

        self.unshard(Phase.BACKWARD, wait=True)
        if not recording:
            self._prefetch_parameter_groups(order, self._schedule_policy.backward_prefetch_size)

        # The previous module in backward order allocated this module's fused partial_grads;
        # the first module allocates its own. Wait even when the previous module is this one's
        # parent, whose reductions have not run yet.
        self._preallocate_partial_gradients()
        self._bind_partial_gradients()
        # With no fused reduce-scatter inputs, the event stays unrecorded and the wait is a no-op.
        context.current_stream().wait_event(self._partial_grad_preallocated)

        if not recording:
            # Allocate and zero the next module's fused buffer before queuing this module's
            # reduce-scatter. Both run on the same stream, so allocating later would make
            # the next backward wait for this reduce-scatter and lose the overlap.
            # https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/distributed/fsdp/src/docs/runtime_schedule.md#fused-weight-gradients
            # Keep using backward order here. A follow-up could use the next
            # post_accumulate_grad event to choose which module's buffer to allocate early.
            for next_event in order.remaining():
                phase = _weight_prefetch_phase(next_event.kind)
                if phase is None:
                    continue
                if phase is Phase.BACKWARD:
                    cast(FsdpModule, next_event.module)._preallocate_partial_gradients()
                break

    def post_backward(self) -> None:
        """Finish this module's backward and release weights when safe."""
        if self.phase is not Phase.BACKWARD:
            return
        if self._has_delayed_weight_gradients:
            # Transformer Engine's backward_dw() still needs the full parameter binding.
            self.release_unsharded_storage()
        else:
            self.reshard()
        self.phase = Phase.RESTING
        torch.cuda.nvtx.range_pop()

    def post_accumulate_grad(self) -> None:
        """Pack completed gradients and immediately launch their reductions."""
        context = self.context
        event = ExecutionEvent(cast(nn.Module, self), ExecutionEvent.Kind.POST_ACCUMULATE_GRAD)
        if context.is_recording_execution_order:
            context.execution_order.append(event)
        else:
            context.execution_order.consume(event)
        context.validate_grad_sync()
        self._reduce_gradient_groups()
        if self._has_delayed_weight_gradients:
            # For two microbatches A and B, backward(A), backward(B), backward_dw(A), backward_dw(B)
            # would make backward_dw(B) see the shard installed by backward_dw(A).
            # Supporting that order is YAGNI for now: Megatron drains each microbatch's
            # delayed wgrads before the next backward for this module.
            self.bind_sharded_parameters()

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
                    self._accumulate_local_gradients(group)

                if context.gradient_finalization_mode is GradientFinalizationMode.REDUCE_INNER_ONLY:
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

        Fused groups prepare the buffer before backward; unfused groups allocate it here to
        avoid extending its lifetime through backward compute. On return, the inner stream
        contains the queued reduction and accumulation into main_grad.
        """
        current_stream = self.context.current_stream()
        inner_reduction_stream = self.context.inner_reduction_stream
        if group.partial_grad is None:
            with torch.cuda.stream(inner_reduction_stream):
                group.allocate_partial_gradients()
            current_stream.wait_stream(inner_reduction_stream)
        group.copy_partial_gradients()
        inner_reduction_stream.wait_stream(current_stream)
        with torch.cuda.stream(inner_reduction_stream):
            group.reduce_inner_gradients()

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


def _weight_prefetch_phase(kind: ExecutionEvent.Kind) -> Phase | None:
    """Return the weight phase for a hook, or None if it does not gather weights."""
    match kind:
        case ExecutionEvent.Kind.PRE_FORWARD:
            return Phase.FORWARD
        case ExecutionEvent.Kind.PRE_BACKWARD:
            return Phase.BACKWARD
        case ExecutionEvent.Kind.POST_ACCUMULATE_GRAD:
            return None
        case _:
            raise ValueError(f"Unexpected execution event kind: {kind!r}.")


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
