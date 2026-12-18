# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile reduce-scatter actions from a fixed FSDP hook trace."""

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from .execution_order import ExecutionEvent, ExecutionOrder

if TYPE_CHECKING:
    from .module import FsdpModule
    from .parameter_group import FsdpParameterGroup

_GRADIENT_EVENT_KINDS = frozenset(
    (ExecutionEvent.Kind.PRE_BACKWARD, ExecutionEvent.Kind.POST_ACCUMULATE_GRAD)
)


@dataclass(frozen=True, slots=True)
class GradientAllocation:
    """Ensure the group's reduce-scatter input is ready before a writer."""

    group: "FsdpParameterGroup"


@dataclass(frozen=True, slots=True)
class GradientPackReduction:
    """Pack one gradient contribution and optionally submit the group's reduction.

    With ``accumulate`` false the contribution initializes the reduce-scatter input;
    later contributions add into it. Only ``submit=True`` launches the inner
    reduction and permits outer reduction.
    """

    group: "FsdpParameterGroup"
    accumulate: bool = False
    submit: bool = True


GradientAction = GradientAllocation | GradientPackReduction


@dataclass(frozen=True, slots=True)
class ReduceScatterPlan:
    """Immutable actions for each recorded execution slot."""

    actions_by_slot: tuple[tuple[GradientAction, ...], ...]

    @classmethod
    def compile(cls, order: ExecutionOrder, window_size: int = 1) -> "ReduceScatterPlan":
        """Compile fixed-window allocation, pack, and submit actions per event slot.

        Contributions submit at the configured window size, the group's last
        contribution, or a recorded gradient-finalization boundary.
        """
        assert order.position == 0
        assert window_size > 0
        finalization_slots = frozenset(
            slot
            for slot in range(len(order))
            if (event := order.peek(slot)) is not None and event.finalizes
        )
        actions_by_slot = []
        contributions = defaultdict(list)
        for slot in range(len(order)):
            event = order.peek(slot)
            actions: list[GradientAction] = []
            if event is not None and event.kind in _GRADIENT_EVENT_KINDS:
                module = cast("FsdpModule", event.module)
                if event.kind is ExecutionEvent.Kind.PRE_BACKWARD:
                    for group in module.parameter_groups:
                        if (
                            group.requires_grad
                            and group.requires_inner_reduction
                            and group.fuse_wgrad_accumulation
                        ):
                            actions.append(GradientAllocation(group))
                else:
                    for group in module.parameter_groups:
                        if not group.requires_grad:
                            continue
                        if not group.fuse_wgrad_accumulation and group.requires_inner_reduction:
                            actions.append(GradientAllocation(group))
                        if window_size > 1 and group.requires_inner_reduction:
                            contributions[group].append((slot, len(actions)))
                        actions.append(GradientPackReduction(group))
            actions_by_slot.append(actions)

        for group, slots in contributions.items():
            count = 0
            last_slot = slots[-1][0]
            for slot, action_index in slots:
                accumulate = count > 0
                count += 1
                submit = count == window_size or slot == last_slot or slot in finalization_slots
                actions_by_slot[slot][action_index] = GradientPackReduction(
                    group, accumulate, submit
                )
                if submit:
                    count = 0
        return cls(tuple(tuple(actions) for actions in actions_by_slot))
