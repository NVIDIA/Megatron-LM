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

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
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
from .runtime_policy import PrefetchOrder
from .schedule_policy import SchedulePolicy


class CudaGraphWeightSlot:
    """Gathered-weight storage shared by FSDP units whose captured CUDA graphs run one at a time.

    Captured graphs read gathered weights at fixed addresses, so each captured unit keeps its
    gathered buffers. Units assigned to one slot share that storage instead: a unit gathers
    into the slot only after the previous occupant released it, which orders the gather after
    that occupant's compute. Prefetching into a slot that is still occupied is skipped, and the
    unit gathers on demand. Alternating two slots lets one unit's gather overlap the previous
    unit's compute.
    """

    def __init__(self) -> None:
        self._nbytes: dict[tuple, int] = {}
        self._storages: dict[tuple, torch.UntypedStorage] = {}
        self.owner: FsdpModule | None = None
        # Recorded on compute when the last occupant released the slot; the next gather
        # into the slot waits for it.
        self.release_event: torch.cuda.Event | None = None

    @staticmethod
    def _planes(unit: FsdpModule) -> Iterator[tuple[tuple, DBuffer]]:
        for group in unit.parameter_groups:
            for index, plane in enumerate(group.gathered_weight_planes()):
                yield (group.dtype, group.requires_grad, index), plane

    def reserve(self, unit: FsdpModule) -> None:
        """Grow the slot to fit ``unit``'s gathered weights; call before any unit binds it."""
        if self._storages:
            raise RuntimeError("Reserve every unit before binding a CUDA graph weight slot.")
        for key, plane in self._planes(unit):
            nbytes = plane.local_buffer.numel() * plane.local_buffer.element_size()
            self._nbytes[key] = max(self._nbytes.get(key, 0), nbytes)

    def bind(self, unit: FsdpModule) -> None:
        """Back ``unit``'s gathered weights with this slot's storage."""
        for key, plane in self._planes(unit):
            storage = self._storages.get(key)
            if storage is None:
                # Zeroed: capture warmup may read another unit's bytes through these views,
                # and zero MXFP8 scales stay finite.
                storage = torch.zeros(
                    self._nbytes[key], dtype=torch.uint8, device=plane.device
                ).untyped_storage()
                self._storages[key] = storage
            plane.use_storage(storage)

    @classmethod
    def unbind(cls, unit: FsdpModule) -> None:
        """Give ``unit``'s gathered weights new private storage again."""
        for _, plane in cls._planes(unit):
            plane.use_storage(None)


def assign_cuda_graph_weight_slots(
    units: Sequence[FsdpModule], num_slots: int = 2
) -> list[CudaGraphWeightSlot]:
    """Assign captured units, in execution order, to ``num_slots`` alternating shared slots."""
    slots = [CudaGraphWeightSlot() for _ in range(num_slots)]
    assigned = [slots[index % num_slots] for index in range(len(units))]
    for unit, slot in zip(units, assigned):
        slot.reserve(unit)
    return assigned


class FsdpModule:
    """Mixin attached to modules managed by the minimal FSDP path."""

    _parameter_groups: tuple[FsdpParameterGroup, ...]
    _context: FsdpContext
    _trainable_parameter_countdown: Countdown
    _num_trainable_parameters: int
    _schedule_policy: SchedulePolicy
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
        self._phase = Phase.RESTING
        self._schedule_policy = schedule_policy
        self._fsdp_cuda_graph_capturing = False
        self._execution_hooks: list[tuple[str, int]] = []
        # FSDP units that run only inside this unit's captured CUDA graphs.
        self._cuda_graph_nested_units: tuple[FsdpModule, ...] = ()
        # Storage shared with other captured units; see CudaGraphWeightSlot.
        self._cuda_graph_weight_slot: CudaGraphWeightSlot | None = None
        # Recorded on compute when this unit last released its gathered weights. Storage that
        # outlives the release (retained, slot-shared, or aliasing the compute weights) is
        # refreshed in place by the next unshard, which waits for this event first.
        self._release_event: torch.cuda.Event | None = None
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
        handle = module.register_forward_pre_hook(
            lambda hooked_module, _args: cast(FsdpModule, hooked_module).pre_forward()
        )
        self._execution_hooks.append(("_forward_pre_hooks", handle.id))
        handle = module.register_forward_hook(
            lambda hooked_module, _args, _output: cast(FsdpModule, hooked_module).post_forward()
        )
        self._execution_hooks.append(("_forward_hooks", handle.id))
        handle = module.register_full_backward_pre_hook(
            lambda hooked_module, _grad_output: cast(FsdpModule, hooked_module).pre_backward()
        )
        self._execution_hooks.append(("_backward_pre_hooks", handle.id))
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

        handle = cast(nn.Module, self).register_full_backward_hook(grad_checking_post_backward_hook)
        self._execution_hooks.append(("_backward_hooks", handle.id))

    def register_post_accumulate_grad_hook(
        self, post_accumulate_grad_hook: Callable[["FsdpModule"], None]
    ) -> None:
        """Register completion of owned gradients via parameter or delayed TE hooks."""
        module = cast(nn.Module, self)
        module_ref = ref(self)

        def post_accumulate_grad_hook_per_parameter(_: nn.Parameter) -> None:
            module = module_ref()
            if module is None or module._fsdp_cuda_graph_capturing:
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

    @contextmanager
    def fsdp_cuda_graph_capture(
        self,
        nested_units: Sequence[FsdpModule] = (),
        weight_slot: CudaGraphWeightSlot | None = None,
    ) -> Iterator[None]:
        """Expose stable compute weights without capturing FSDP's execution hooks.

        Captured units retain their existing gathered buffers until graph deletion.
        Other units, including routed experts outside attention capture, keep their
        normal storage lifecycle. Replay runs the original FSDP hooks outside the graph.

        Args:
            nested_units: FSDP units inside this one that run only within its graphs, such
                as a norm with its own unit for activation recomputation. They are captured
                the same way. Their hooks cannot run on replay, so this unit's replay
                gathers their weights and the execution order no longer expects them.
            weight_slot: Storage for this unit's gathered weights, shared with other captured
                units (see assign_cuda_graph_weight_slots). Without it, the unit keeps its own
                gathered buffers.
        """
        if self._fsdp_cuda_graph_capturing or self.phase is not Phase.RESTING:
            raise RuntimeError("FSDP CUDA graph capture requires an idle module.")
        if self._cuda_graph_nested_units:
            raise RuntimeError("Release this module's CUDA graph buffers before recapturing.")
        for group in self._parameter_groups:
            # MXFP8 weights (uint8 planes) are retained like unquantized weights; other
            # quantized formats are not supported.
            if (
                group.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.uint8)
                or self.context.use_symmetric_memory
            ):
                raise ValueError(
                    "FSDP partial CUDA graphs require unquantized or MXFP8 weights without "
                    "symmetric memory."
                )
        with ExitStack() as nested_captures:
            for unit in nested_units:
                nested_captures.enter_context(unit.fsdp_cuda_graph_capture())
            saved_hooks = {}
            capture_error = None
            self._fsdp_cuda_graph_capturing = True
            try:
                for group in self._parameter_groups:
                    group._retain_unsharded_storage = True
                for stream in self.context.allgather_streams():
                    stream.wait_stream(self.context.current_stream())
                if weight_slot is not None:
                    weight_slot.bind(self)
                    self._cuda_graph_weight_slot = weight_slot
                # Gather every MXFP8 plane: the captured backward reads the columnwise ones.
                # Units sharing a slot overwrite each other here; capture records only addresses.
                self.unshard()
                if weight_slot is not None:
                    weight_slot.owner = None
                for name, hook_id in self._execution_hooks:
                    if name not in saved_hooks:
                        saved_hooks[name] = getattr(self, name)
                        setattr(self, name, saved_hooks[name].copy())
                    getattr(self, name).pop(hook_id, None)
                yield
            except BaseException as error:
                capture_error = error
                raise
            finally:
                for name, hooks in saved_hooks.items():
                    setattr(self, name, hooks)
                self._fsdp_cuda_graph_capturing = False
                # The graph owner releases retained storage after resetting failed graphs.
                try:
                    self.reshard()
                except BaseException as error:
                    if capture_error is None:
                        raise
                    capture_error.add_note(
                        f"FSDP CUDA graph capture-exit reshard also failed: {error!r}"
                    )
        self._cuda_graph_nested_units = tuple(nested_units)
        self.context.exclude_from_execution_order(self._cuda_graph_nested_units)

    def release_cuda_graph_buffers(self) -> None:
        """Release captured compute-weight storage after the graphs have been deleted."""
        nested_units, self._cuda_graph_nested_units = self._cuda_graph_nested_units, ()
        self.context.include_in_execution_order(nested_units)
        for unit in nested_units:
            unit.release_cuda_graph_buffers()
        self.reshard()
        if self._cuda_graph_weight_slot is not None:
            CudaGraphWeightSlot.unbind(self)
            self._cuda_graph_weight_slot = None
        for group in self._parameter_groups:
            group._retain_unsharded_storage = False
        self.reshard()

    def _call_cuda_graph(self, graph_func, *args, **kwargs):
        """Keep normal module hooks around replay, including backward-pre hooks."""
        if self._fsdp_cuda_graph_capturing:
            return graph_func(*args, **kwargs)
        # Units inside the graph run without their hooks. Their retained weights are
        # refreshed once per optimizer step: finish_grad_sync() clears their readiness.
        for unit in self._cuda_graph_nested_units:
            unit.unshard()
        had_forward = "forward" in self.__dict__
        original_forward = self.forward
        self.forward = graph_func
        try:
            return nn.Module.__call__(self, *args, **kwargs)
        finally:
            if had_forward:
                self.forward = original_forward
            else:
                del self.forward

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
            for stream in context.allgather_streams():
                stream.wait_stream(context.current_stream())

        if context.is_recording_execution_order:
            # The first iteration is training. Include recomputation so replay
            # prefetches its forward weight planes.
            context.execution_order.append(ExecutionEvent(cast(nn.Module, self), Phase.FORWARD))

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
        ``stream.wait_stream(context.current_stream())`` for every stream in
        ``context.allgather_streams()``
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
                    prefetch_size = self._schedule_policy.backward_prefetch_size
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
            self._prefetch_parameter_groups(order, prefetch_size)

    def _prefetch_parameter_groups(self, order: ExecutionOrder, prefetch_size: int | None) -> None:
        """Prefetch successors of the current event and advance once."""
        prefetched_size = 0
        for next_event in order.successors():
            if prefetch_size is not None and prefetched_size >= prefetch_size:
                break
            fsdp_module = cast(FsdpModule, next_event.module)
            fsdp_module._unshard_parameter_groups(next_event.phase, prefetch=True)
            if prefetch_size is None:
                break
            prefetched_size += fsdp_module.num_parameter_elements
        order.advance()

    def _unshard_parameter_groups(self, phase: Phase | None, *, prefetch: bool = False) -> None:
        """Ask each group to gather missing weights on the all-gather stream."""
        if phase not in (Phase.FORWARD, Phase.BACKWARD, None):
            raise ValueError(
                f"Unsharding requires a FORWARD, BACKWARD, or None phase, got {phase!r}."
            )
        slot = self._cuda_graph_weight_slot
        if slot is not None and not self._fsdp_cuda_graph_capturing:
            if slot.owner is not None and slot.owner is not self:
                if prefetch:
                    # Gather on demand once the occupant has released the slot.
                    return
                raise RuntimeError(
                    f"{self.name} needs its CUDA graph weight slot, but "
                    f"{slot.owner.name} has not released it."
                )
            slot.owner = self
        # Recomputation that does not re-enter this module's pre_forward reads MXFP8 rowwise
        # planes in backward, so gather them together with columnwise ones. Other dtype
        # weights serve both phases already.
        if phase is Phase.BACKWARD and self._schedule_policy.unshard_all_planes_in_backward:
            phase = None
        allgather_stream = self._allgather_stream
        # Storage that outlived the last release may still be read by the compute before it;
        # refresh or gather into it only after that. A capture cannot wait on events recorded
        # before it; its start already orders the all-gather stream after earlier compute.
        pending = [self._release_event, slot.release_event if slot is not None else None]
        if not torch.cuda.is_current_stream_capturing():
            for event in pending:
                if event is not None:
                    allgather_stream.wait_event(event)
        self._release_event = None
        if slot is not None:
            slot.release_event = None
        with torch.cuda.stream(allgather_stream):
            for group in self._parameter_groups:
                group.unshard_parameters(phase)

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
        allgather_stream = self._allgather_stream
        compute_stream = self.context.current_stream()
        slot = self._cuda_graph_weight_slot
        policy = self._schedule_policy
        if (
            self._fsdp_cuda_graph_capturing
            or torch.cuda.is_current_stream_capturing()
            or policy.forward_prefetch_size == policy.backward_prefetch_size == 0
            or self.context.use_symmetric_memory
        ):
            # Order every later gather after this compute: events recorded in a capture cannot
            # be waited on outside it; without prefetching this keeps at most one unit's
            # weights gathered; and symmetric-memory allocations rendezvous across ranks, so
            # whether freed memory is reused must not depend on each rank's event timing.
            allgather_stream.wait_stream(compute_stream)
            release_event = None
        else:
            # Do not make the all-gather stream wait for compute here: that would hold every
            # gather issued after this release, prefetches included, until this unit's
            # compute finishes. Freed memory waits for compute through the caching allocator
            # (record_stream). Storage that outlives the release is refreshed in place by this
            # unit's next unshard, or gathered into by the slot's next occupant; only those
            # wait for this event.
            release_event = compute_stream.record_event()
        # Release on the all-gather stream where unsharded storage was allocated.
        with torch.cuda.stream(allgather_stream):
            for group in groups_to_release:
                group.release_unsharded_storage(
                    rowwise_only=rowwise_only,
                    read_on=None if release_event is None else compute_stream,
                )
        if release_event is not None:
            self._release_event = release_event
        if not rowwise_only and slot is not None and slot.owner is self:
            slot.release_event = release_event
            slot.owner = None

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

        self.unshard(Phase.BACKWARD, prefetch=not context.is_recording_execution_order)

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
                    self._accumulate_local_gradients(group)

                if context.gradient_finalization_mode is GradientFinalizationMode.SKIP_OUTER:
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

        Allocate the packing buffer on the inner stream. On return, that stream
        contains the queued reduction and accumulation into main_grad.
        """
        current_stream = self.context.current_stream()
        inner_reduction_stream = self.context.inner_reduction_stream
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
    def _allgather_stream(self) -> torch.cuda.Stream:
        """All-gather stream for this FsdpModule's mesh; see ``FsdpContext.allgather_stream_for``."""
        mesh = self._parameter_groups[0].mesh if self._parameter_groups else None
        return self.context.allgather_stream_for(mesh)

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
