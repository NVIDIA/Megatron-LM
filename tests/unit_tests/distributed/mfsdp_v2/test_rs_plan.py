# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU tests for the recorded reduce-scatter slot plan."""

import pytest

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.execution_order import (
    ExecutionEvent,
    ExecutionOrder,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.rs_plan import (
    GradientAllocation,
    GradientPackReduction,
    ReduceScatterPlan,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.runtime_policy import (
    PrefetchOrder,
    RuntimePolicy,
)


class _Group:
    def __init__(
        self, *, fused: bool = False, inner_reduction: bool = True, requires_grad: bool = True
    ) -> None:
        self.fuse_wgrad_accumulation = fused
        self.requires_inner_reduction = inner_reduction
        self.requires_grad = requires_grad


class _Module:
    def __init__(self, name: str, *groups: _Group) -> None:
        self.name = name
        self.parameter_groups = groups


def _plan(events, *, window_size=2):
    order = ExecutionOrder()
    for module, kind, *rest in events:
        order.append(ExecutionEvent(module, kind, finalizes=bool(rest and rest[0])))
    return ReduceScatterPlan.compile(order, window_size)


def test_compile_fixed_window_actions():
    ordinary_a = _Group()
    ordinary_b = _Group()
    fused = _Group(fused=True)
    local = _Group(inner_reduction=False)
    module_a = _Module("a", ordinary_a)
    module_b = _Module("b", ordinary_b)
    module_f = _Module("f", fused)
    module_l = _Module("l", local)
    kinds = ExecutionEvent.Kind

    actions = _plan(
        [
            (module_f, kinds.PRE_BACKWARD),
            (module_f, kinds.POST_ACCUMULATE_GRAD),
            (module_a, kinds.POST_ACCUMULATE_GRAD),
            (module_b, kinds.POST_ACCUMULATE_GRAD),
            (module_l, kinds.POST_ACCUMULATE_GRAD),
            (module_a, kinds.POST_ACCUMULATE_GRAD),
            (module_b, kinds.POST_ACCUMULATE_GRAD),
        ]
    ).actions_by_slot

    assert actions[0] == (GradientAllocation(fused),)
    assert actions[1] == (GradientPackReduction(fused, False, True),)
    assert actions[2] == (
        GradientAllocation(ordinary_a),
        GradientPackReduction(ordinary_a, False, False),
    )
    assert actions[3] == (
        GradientAllocation(ordinary_b),
        GradientPackReduction(ordinary_b, False, False),
    )
    assert actions[4] == (GradientPackReduction(local, False, True),)
    assert actions[5] == (
        GradientAllocation(ordinary_a),
        GradientPackReduction(ordinary_a, True, True),
    )
    assert actions[6] == (
        GradientAllocation(ordinary_b),
        GradientPackReduction(ordinary_b, True, True),
    )


def test_compile_skips_non_gradient_events():
    group = _Group()
    module = _Module("a", group)
    kinds = ExecutionEvent.Kind

    actions = _plan(
        [(module, kinds.PRE_FORWARD), (module, kinds.POST_ACCUMULATE_GRAD)]
    ).actions_by_slot

    assert actions[0] == ()
    assert actions[1] == (GradientAllocation(group), GradientPackReduction(group, False, True))


def test_finalization_boundary_flushes_short_window():
    group = _Group()
    module = _Module("a", group)
    kind = ExecutionEvent.Kind.POST_ACCUMULATE_GRAD

    actions = _plan([(module, kind, True), (module, kind), (module, kind)]).actions_by_slot

    assert [
        (action.accumulate, action.submit)
        for slot_actions in actions
        for action in slot_actions
        if isinstance(action, GradientPackReduction)
    ] == [(False, True), (False, False), (True, True)]


def test_window_size_requires_recorded_order():
    with pytest.raises(ValueError, match="require PrefetchOrder.RECORDED"):
        RuntimePolicy(prefetch_order=PrefetchOrder.REGISTRATION, reduce_scatter_window_size=2)


def test_window_size_requires_complete_schedule():
    with pytest.raises(ValueError, match="autograd_completes_execution=False"):
        RuntimePolicy(prefetch_order=PrefetchOrder.RECORDED, reduce_scatter_window_size=2)
