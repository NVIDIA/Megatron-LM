# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MOK runtime (CuTe MoK's API or the mok functional layer) and its MCore autograd bridge."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch

from megatron.core.transformer.moe.megakernel.mok.package import mok_modules
from megatron.core.transformer.moe.megakernel.parameter_bridge import (
    finish_weight_gradient as _finish_weight_gradient,
)
from megatron.core.transformer.moe.megakernel.parameter_bridge import (
    main_grad_buffer as _main_grad_buffer,
)

if TYPE_CHECKING:
    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel


def _gate_up_weight_arguments(shared_fc1: torch.Tensor | None, routed_fc1, intermediate_size: int):
    """Adapt MCore-owned combined FC1 weights to MOK's gate/up API.

    Shared FC1 is a dense two-dimensional parameter, so gate and up are
    ordinary zero-copy row views. Routed FC1 may span multiple experts or
    descriptor-backed allocations; passing the same combined payload for gate
    and up preserves its storage metadata, and MOK applies the existing logical
    gate/up offsets when the two arguments alias.
    """
    if shared_fc1 is None:
        return None, None, routed_fc1, routed_fc1
    expected_rows = 2 * intermediate_size
    if shared_fc1.ndim != 2 or shared_fc1.shape[0] != expected_rows:
        raise RuntimeError(
            "MOK shared FC1 shape mismatch: "
            f"got {tuple(shared_fc1.shape)}, expected [{expected_rows}, hidden_size]"
        )
    shared_gate = shared_fc1.narrow(0, 0, intermediate_size)
    shared_up = shared_fc1.narrow(0, intermediate_size, intermediate_size)
    return shared_gate, shared_up, routed_fc1, routed_fc1


def _gate_up_main_grad_arguments(main_grads, main_grad_storage_tables, intermediate_size: int):
    """Adapt canonical FC1/FC2 main-grad buffers to MOK's six-buffer order."""
    shared_fc1, routed_fc1, shared_fc2, routed_fc2 = main_grads
    shared_gate, shared_up, routed_gate, routed_up = _gate_up_weight_arguments(
        shared_fc1, routed_fc1, intermediate_size
    )
    split_main_grads = (shared_gate, routed_gate, shared_up, routed_up, shared_fc2, routed_fc2)
    if main_grad_storage_tables is None:
        return split_main_grads, None
    routed_fc1_table, routed_fc2_table = main_grad_storage_tables
    return split_main_grads, (routed_fc1_table, routed_fc1_table, routed_fc2_table)


@dataclass(eq=False)
class _CuTeMoKPlan:
    """Track one plan generation and the owners that may enqueue more work with it."""

    plan: object
    group: torch.distributed.ProcessGroup
    device: torch.device
    capacity: int
    eager_users: int = 0
    graph_users: int = 0
    # Set by collective agreement. Schedules skip graph-blocked entries until graph cleanup
    # or an explicit reclamation call checks their owners again.
    graph_blocked: bool = False


class _PlanUse:
    """A ctx/graph-owned reference. Destruction only updates local Python bookkeeping."""

    def __init__(self, entry: _CuTeMoKPlan, *, graph: bool = False) -> None:
        self.entry = entry
        self.graph = graph
        if graph:
            entry.graph_users += 1
        else:
            entry.eager_users += 1

    def __del__(self):
        if self.graph:
            self.entry.graph_users -= 1
        else:
            self.entry.eager_users -= 1


def _retain_cutemok_capture(entry: _CuTeMoKPlan) -> None:
    if torch.cuda.is_current_stream_capturing():
        from megatron.core.transformer.cuda_graphs import register_capture_resource

        # Deduplicate uses of one plan within one capture. A capture may serve several TE
        # callables; their shared resource dictionary keeps this use until its last owner dies.
        register_capture_resource(_PlanUse(entry, graph=True), key=entry)


# Layers with one EP group/configuration share a current plan. The group object stays alive
# until explicit cleanup, preventing Python-id reuse. Prepare/growth is collective, so every
# rank retains the same ordered generations for reclamation.
_CUTEMOK_PLANS: dict = {}
_RETIRED_CUTEMOK_PLANS: dict = {}


def _cutemok_plan(module: "MoKMegakernel", api, x: torch.Tensor):
    """Return the plan entry of ``module``'s configuration, growing outside capture if needed."""
    if module.ep_group not in torch.distributed.distributed_c10d._world.pg_map:
        raise RuntimeError("CuTe MoK requires a live EP process group")
    main_grad = getattr(module.routed_fc1_parameters[0], "main_grad", None)
    variant = dict(
        hidden_size=module.hidden_size,
        intermediate_size=module.intermediate_size,
        num_local_experts=module.num_local_experts,
        topk=module.topk,
        swiglu_clamped=module.swiglu_limit is not None,
        situ=module.situ_beta is not None,
        has_shared=module.shared_fc1_weight is not None,
        split_routed_weights=not module.native_single_grouped_weights,
        shared_output_gate=module.shared_output_gate_weight is not None,
        backward=main_grad is not None,
        main_grad_dtype=None if main_grad is None else main_grad.dtype,
        routed_precision="mxfp8" if module.use_mxfp8_weights else "bf16",
        native_columnwise=module.use_mxfp8_weights,
    )
    key = (module.ep_group, x.device, repr(module.mok_config), tuple(sorted(variant.items())))
    tokens = x.shape[0]
    cached = _CUTEMOK_PLANS.get(key)
    if cached is not None and cached.capacity >= tokens:
        return cached
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "CuTe MoK prepares its plan outside CUDA graph capture; run an eager step first"
        )
    if cached is not None:
        # Hold superseded storage until a collective schedule/graph boundary. Reclaiming here
        # would synchronize the GPU before the CPU can prepare the replacement.
        _RETIRED_CUTEMOK_PLANS.setdefault(module.ep_group, []).append(_CUTEMOK_PLANS.pop(key))
    plan = api.cutemok_prepare(
        module.mok_config, module.ep_group, device=x.device, max_tokens_per_rank=tokens, **variant
    )
    entry = _CuTeMoKPlan(plan, module.ep_group, x.device, tokens)
    _CUTEMOK_PLANS[key] = entry
    return entry


def _plan_users_on_all_ranks(group, entries):
    """Drain submitted work, then agree on future users of identically ordered entries."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("CuTe MoK plan reclamation must run outside CUDA graph capture")
    if group not in torch.distributed.distributed_c10d._world.pg_map:
        raise RuntimeError("Clear CuTe MoK plans before destroying their EP process group")
    for device in dict.fromkeys(entry.device for entry in entries):
        torch.cuda.synchronize(device)
    users = torch.tensor(
        [(entry.eager_users > 0, entry.graph_users > 0) for entry in entries],
        dtype=torch.int32,
        device=entries[0].device,
    )
    torch.distributed.all_reduce(users, op=torch.distributed.ReduceOp.MAX, group=group)
    # Reading the result also completes the collective. Every peer synchronized before entering
    # it, so no old GPU work can write these buffers after a globally unused entry is freed.
    return users.tolist()


def reclaim_cutemok_plans(
    ep_group: torch.distributed.ProcessGroup, *, include_graphs: bool = True
) -> int:
    """Collectively release unused retired plans; leave the current capacity cached.

    Every EP rank must call at the same boundary, outside capture, with the same option. The
    retired list and graph_blocked flags are maintained identically across ranks; local reference
    counts must never decide whether to enter the collective. No candidates means no GPU work.
    Custom training loops can call this after a complete step or after destroying their graphs.
    """
    retired = _RETIRED_CUTEMOK_PLANS.get(ep_group, [])
    candidates = [entry for entry in retired if include_graphs or not entry.graph_blocked]
    if not candidates:
        return 0
    users = _plan_users_on_all_ranks(ep_group, candidates)
    released = 0
    for entry, (eager, graph) in zip(candidates, users):
        if not eager and not graph:
            retired.remove(entry)
            released += 1
        else:
            entry.graph_blocked = bool(graph)
    if not retired:
        _RETIRED_CUTEMOK_PLANS.pop(ep_group, None)
    return released


def reclaim_cutemok_plans_for_models(models, *, include_graphs: bool = False) -> None:
    """Reclaim retired plans for the EP groups explicitly owned by these models."""
    # Keep the stable-cache path free of model traversal and GPU work.
    if not any(
        include_graphs or not entry.graph_blocked
        for entries in _RETIRED_CUTEMOK_PLANS.values()
        for entry in entries
    ):
        return
    # A full-iteration capture invokes the schedule too. Reclamation belongs outside capture.
    if torch.cuda.is_current_stream_capturing():
        return
    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel

    if isinstance(models, torch.nn.Module):
        models = [models]
    groups = {
        module.ep_group
        for model in models
        for module in model.modules()
        if isinstance(module, MoKMegakernel) and module._use_cutemok
    }
    for group in sorted(groups, key=lambda group: group.group_name):
        reclaim_cutemok_plans(group, include_graphs=include_graphs)


def cutemok_capture_groups(graph) -> set:
    """Return group identities only, without extending any captured plan-use lifetime."""
    from megatron.core.transformer.cuda_graphs import _CudagraphGlobalRecord

    return {
        resource.entry.group
        for resource in _CudagraphGlobalRecord.capture_constants.get(graph, {}).values()
        if isinstance(resource, _PlanUse)
    }


def clear_cutemok_plans(ep_group: torch.distributed.ProcessGroup | None = None) -> None:
    """Collectively release all plans before group destruction; reject future users.

    Call on every participating rank after completing backwards and destroying graphs. Unlike
    reclamation, this also drops the current capacity. Empty caches perform no GPU work.
    """
    groups = dict.fromkeys(key[0] for key in _CUTEMOK_PLANS)
    groups.update(dict.fromkeys(_RETIRED_CUTEMOK_PLANS))
    for group in sorted(groups, key=lambda group: group.group_name):
        if ep_group is not None and group is not ep_group:
            continue
        keys = [key for key in _CUTEMOK_PLANS if key[0] is group]
        entries = [_CUTEMOK_PLANS[key] for key in keys] + _RETIRED_CUTEMOK_PLANS.get(group, [])
        users = _plan_users_on_all_ranks(group, entries)
        if any(eager or graph for eager, graph in users):
            raise RuntimeError("CuTe MoK plans still have pending backwards or live CUDA graphs")
        for key in keys:
            del _CUTEMOK_PLANS[key]
        _RETIRED_CUTEMOK_PLANS.pop(group, None)


class _MoKWeightArguments(NamedTuple):
    """Non-owning references in the external MOK forward/backward ABI order.

    Routed arguments may be tensors, MXFP8 tuples, or split-weight descriptors.
    This transient tuple neither copies payloads nor registers/caches parameters.
    """

    shared_gate: torch.Tensor | None
    shared_up: torch.Tensor | None
    shared_down: torch.Tensor | None
    routed_gate: object
    routed_up: object
    routed_down: object

    @classmethod
    def from_combined(cls, shared_gate_up, shared_fc2, routed_fc1, routed_fc2):
        """Pair the shared FC1 gate/up views with the caller's combined routed FC1 view.

        ``shared_gate_up`` is ``MoKMegakernel.shared_fc1_gate_up()``, whose row views are cached
        so that MOK receives the same tensor objects on every call. Routed FC1 is passed as both
        gate and up; MOK applies the logical gate/up offsets when the two arguments alias.
        """
        shared_gate, shared_up = shared_gate_up
        return cls(shared_gate, shared_up, shared_fc2, routed_fc1, routed_fc1, routed_fc2)


# Keyword options of mok.functional.backward that this adapter sets, resolved once per installed
# backward function (older MOK builds accept fewer options).
_BACKWARD_OPTIONS: dict = {}


def _backward_options(backward) -> dict:
    """Return the ``mok.functional.backward`` keyword options to pass, if MOK supports them.

    ``zero_unrouted_router_grads=False``: RoutingMapToIndices.backward reads the router-weight
    gradient only at routed slots, so MOK need not zero the unrouted ones.
    """
    options = _BACKWARD_OPTIONS.get(backward)
    if options is None:
        try:
            parameters = inspect.signature(backward).parameters
        except (TypeError, ValueError):
            parameters = {}
        options = {}
        if "zero_unrouted_router_grads" in parameters:
            options["zero_unrouted_router_grads"] = False
        _BACKWARD_OPTIONS[backward] = options
    return options


class _MoKAutograd(torch.autograd.Function):
    """Autograd bridge from MCore parameters to CuTe MoK's API or MoK's functional layer."""

    @staticmethod
    def forward(
        ctx,
        module: "MoKMegakernel",
        x: torch.Tensor,
        router_weights: torch.Tensor,
        top_experts: torch.Tensor,
        shared_output_gate_weight: torch.Tensor | None,
        *parameters: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run MOK forward and retain the state needed by backward."""
        api = module.cutemok
        num_routed_parameters = len(module.autograd_routed_parameters)
        if len(parameters) != num_routed_parameters + 2:
            raise RuntimeError(
                "MOK autograd parameter count mismatch: "
                f"got {len(parameters)}, expected {num_routed_parameters + 2}"
            )
        shared_fc1, shared_fc2 = parameters[num_routed_parameters:]
        if api is None:
            functional, _ = mok_modules()
            workspace = functional.get_workspace(
                module.mok_config,
                module.ep_group,
                device=x.device,
                num_local_tokens=x.shape[0],
                hidden_size=x.shape[1],
                topk=top_experts.shape[1],
            )
            schedule = functional.build_schedule(
                workspace,
                module.mok_config,
                top_experts,
                num_local_experts=module.num_local_experts,
            )
        fc1_weight_view, fc2_weight_view = module.quantized_routed_weights()
        if module.use_mxfp8_weights and module.native_single_grouped_weights:
            # Single-weight MXFP8 forward consumes only rowwise data and scale.
            fc1_forward = fc1_weight_view[:2]
            fc2_forward = fc2_weight_view[:2]
        else:
            # Single-weight BF16 has no separate rowwise/columnwise physical tuple.
            # Non-single BF16/MXFP8 use SplitRoutedWeight objects consumed directly by MOK.
            fc1_forward = fc1_weight_view
            fc2_forward = fc2_weight_view
        # Cached gate/up views of shared FC1 (shared_fc1 is module.shared_fc1_weight).
        weight_args = _MoKWeightArguments.from_combined(
            module.shared_fc1_gate_up(), shared_fc2, fc1_forward, fc2_forward
        )
        forward_kwargs = {}
        if shared_output_gate_weight is not None:
            forward_kwargs["shared_output_gate_weight"] = shared_output_gate_weight
        if module.situ_beta is not None:
            forward_kwargs["situ_beta"] = module.situ_beta
        if api is None:
            output, forward_context = functional.forward(
                module.mok_config,
                workspace,
                schedule,
                x,
                router_weights,
                *weight_args,
                swiglu_limit=module.swiglu_limit,
                **forward_kwargs,
            )
        else:
            # The plan takes the workspace's role; the forward also builds the schedule.
            entry = _cutemok_plan(module, api, x)
            ctx.plan_use = _PlanUse(entry)
            _retain_cutemok_capture(entry)
            workspace = entry.plan
            output, schedule, forward_context = api.cutemok_forward(
                x,
                top_experts,
                router_weights,
                *weight_args,
                plan=workspace,
                config=module.mok_config,
                swiglu_limit=module.swiglu_limit,
                **forward_kwargs,
            )

        ctx.module = module
        ctx.workspace = workspace
        ctx.schedule = schedule
        ctx.forward_context = forward_context
        ctx.routed_weight_views = (fc1_weight_view, fc2_weight_view)
        # Backward reads routed weights through ctx.routed_weight_views and their main grads
        # through ctx.module; the routed parameters are inputs only so autograd delivers a
        # gradient to each one's AccumulateGrad node, which fires the DDP hooks.
        ctx.save_for_backward(x, router_weights, shared_output_gate_weight, shared_fc1, shared_fc2)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Run MOK backward and return gradients for its autograd inputs."""
        # Shared FC1 stays saved for autograd's version check; MOK reads it through cached views.
        x, router_weights, shared_output_gate_weight, shared_fc1, shared_fc2 = ctx.saved_tensors
        fc1_weight_view, fc2_weight_view = ctx.routed_weight_views
        if ctx.module.use_mxfp8_weights and ctx.module.native_single_grouped_weights:
            # FC1 backward may need rowwise weights for recompute and columnwise weights for
            # dgrad, while FC2 only needs columnwise weights for dgrad.
            backward_fc1 = fc1_weight_view
            backward_fc2 = fc2_weight_view[2:]
        else:
            backward_fc1 = fc1_weight_view
            backward_fc2 = fc2_weight_view
        weight_args = _MoKWeightArguments.from_combined(
            ctx.module.shared_fc1_gate_up(), shared_fc2, backward_fc1, backward_fc2
        )
        main_grads, main_grad_storage_tables = ctx.module.mok_main_grad_arguments()
        gate_kwargs = {}
        if shared_output_gate_weight is not None:
            gate_kwargs = {
                "shared_output_gate_weight": shared_output_gate_weight,
                "shared_output_gate_main_grad": _main_grad_buffer(
                    ctx.module.shared_output_gate_weight
                ),
            }
        api = ctx.module.cutemok
        if api is None:
            functional, _ = mok_modules()
            d_x, d_router_weights, *_ = functional.backward(
                ctx.module.mok_config,
                ctx.workspace,
                ctx.schedule,
                ctx.forward_context,
                grad_output.contiguous(),
                x,
                router_weights,
                *weight_args,
                swiglu_limit=ctx.module.swiglu_limit,
                main_grads=main_grads,
                main_grad_storage_tables=main_grad_storage_tables,
                **gate_kwargs,
                **_backward_options(functional.backward),
            )
        else:
            _retain_cutemok_capture(ctx.plan_use.entry)
            d_x, d_router_weights, *_ = api.cutemok_backward(
                grad_output.contiguous(),
                x,
                router_weights,
                *weight_args,
                ctx.schedule,
                ctx.forward_context,
                plan=ctx.workspace,
                config=ctx.module.mok_config,
                swiglu_limit=ctx.module.swiglu_limit,
                main_grads=main_grads,
                main_grad_storage_tables=main_grad_storage_tables,
                **gate_kwargs,
            )

        routed_parameter_grads = ctx.module.finish_routed_weight_gradients()
        d_shared_fc1 = (
            _finish_weight_gradient(ctx.module.shared_fc1_weight)
            if shared_fc1 is not None
            else None
        )
        d_shared_fc2 = (
            _finish_weight_gradient(ctx.module.shared_fc2_weight)
            if shared_fc2 is not None
            else None
        )
        d_output_gate = (
            _finish_weight_gradient(ctx.module.shared_output_gate_weight)
            if shared_output_gate_weight is not None
            else None
        )

        ctx.module = None
        ctx.workspace = None
        ctx.schedule = None
        ctx.forward_context = None
        ctx.routed_weight_views = None
        ctx.plan_use = None
        return (
            None,
            d_x,
            d_router_weights,
            None,
            d_output_gate,
            *routed_parameter_grads,
            d_shared_fc1,
            d_shared_fc2,
        )
