# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest

from megatron.core.inference.disaggregation.coordinator_scheduler import (
    DECODE,
    PREFILL,
    DisaggCoordinatorScheduler,
)


def _meta(*, request_capacity=32, **values):
    return {"request_capacity": request_capacity, **values}


def test_weighted_decode_reservations_are_fifo_and_held_until_release():
    flow = DisaggCoordinatorScheduler()
    # Reservations must use the weakest model-parallel rank's capacity.
    assert (
        flow.register_engine(
            b"decode", "decode", [_meta(ssm_slot_capacity=7), _meta(ssm_slot_capacity=5)]
        )
        == 5
    )
    assert flow.capacity(b"decode") == 5
    assert not flow.can_ever_fit(b"decode", 6)
    assert flow.decode_load(b"decode") == (0, 0, 0)

    assert flow.try_reserve(b"decode", 1, 4)
    assert not flow.try_reserve(b"decode", 2, 2)
    flow.enqueue(b"decode", 2, b"second", 2)
    flow.enqueue(b"decode", 3, b"third", 1)
    assert flow.pop_next_admissible(b"decode") is None

    assert flow.release_decode(1) == b"decode"
    second = flow.pop_next_admissible(b"decode")
    assert second.request_id == 2
    assert flow.decode_load(b"decode") == (1, 1, 2)
    assert flow.has_queued(b"decode")

    third = flow.pop_next_admissible(b"decode")
    assert third.request_id == 3
    assert flow.decode_load(b"decode") == (0, 2, 3)


def test_request_capacity_limits_attention_only_engines():
    flow = DisaggCoordinatorScheduler()
    flow.register_engine(b"prefill", "prefill", [_meta(request_capacity=1)])
    flow.register_engine(b"decode", "decode", [_meta(request_capacity=1)])

    assert flow.try_reserve_prefill(b"prefill", 1, 0)
    assert not flow.try_reserve_prefill(b"prefill", 2, 0)
    assert flow.try_reserve(b"decode", 1, 0)
    assert not flow.try_reserve(b"decode", 2, 0)


def test_duplicate_registration_requires_explicit_removal():
    flow = DisaggCoordinatorScheduler()
    flow.register_engine(b"decode", "decode", [_meta(ssm_slot_capacity=5)])

    with pytest.raises(ValueError, match="already registered"):
        flow.register_engine(b"decode", "decode", [_meta(global_rank=0)])

    assert flow.capacity(b"decode") == 5


@pytest.mark.parametrize(
    "metadata,message",
    [
        (None, "transfer metadata"),
        ([None], "transfer metadata"),
        ([_meta(ssm_slot_capacity=0)], "must be positive"),
        ([_meta(ssm_slot_capacity=4), _meta(global_rank=1)], "missing from part"),
    ],
)
def test_invalid_engine_metadata_is_rejected(metadata, message):
    flow = DisaggCoordinatorScheduler()

    with pytest.raises(ValueError, match=message):
        flow.register_engine(b"decode", "decode", metadata)


def test_removed_engine_cannot_acquire_new_reservations():
    flow = DisaggCoordinatorScheduler()
    flow.register_engine(b"prefill", "prefill", [_meta()])
    flow.register_engine(b"decode", "decode", [_meta()])
    flow.remove_engine(b"prefill")
    flow.remove_engine(b"decode")

    assert flow.available_fraction(b"prefill", "prefill") == 0.0
    assert flow.available_fraction(b"decode", "decode") == 0.0
    assert not flow.try_reserve_prefill(b"prefill", 1, 0)
    assert not flow.try_reserve(b"decode", 2, 0)


def test_prefill_reservations_use_advertised_handoff_bound_and_fifo_queue():
    flow = DisaggCoordinatorScheduler()
    flow.register_engine(
        b"prefill",
        "prefill",
        [_meta(request_capacity=1, ssm_slot_capacity=1, ssm_handoff_max_slots=1)],
    )
    slot_cost = flow.prefill_slot_cost(b"prefill")

    assert slot_cost == 1
    assert flow.try_reserve_prefill(b"prefill", 1, slot_cost)
    assert not flow.try_reserve_prefill(b"prefill", 2, slot_cost)
    flow.enqueue_prefill(b"prefill", 2, slot_cost)
    assert flow.pop_next_prefill(b"prefill") is None

    assert flow.release_prefill(1) == b"prefill"
    admitted = flow.pop_next_prefill(b"prefill")

    assert admitted.request_id == 2
    assert flow.prefill_load(b"prefill") == (0, 1, 1)


def test_cancel_queued_requests_preserves_fifo_and_engine_cleanup():
    flow = DisaggCoordinatorScheduler()
    flow.register_engine("p", PREFILL, [_meta()])
    flow.register_engine("d", DECODE, [_meta(request_capacity=1)])
    flow.assign_engine(PREFILL, 6, "p")
    assert flow.try_reserve_prefill("p", 6, 0)
    flow.enqueue_prefill("p", 5, 0)
    flow.enqueue_prefill("p", 2, 0)
    for request_id in (8, 6, 3):
        flow.assign_engine(DECODE, request_id, "d")
        flow.enqueue("d", request_id, [bytes([request_id])], 0)

    assert flow.remove_queued(6)
    assert not flow.remove_queued(6)
    assert flow.reserved_engine(PREFILL, 6) == "p"
    assert flow.decode_load("d") == (2, 0, 0)
    first = flow.pop_next_admissible("d")
    assert (first.request_id, first.payload) == (8, [b"\x08"])
    assert flow.pop_next_admissible("d") is None
    assert flow.remove_queued(3)
    assert flow.decode_load("d") == (0, 1, 0)
    assert not flow.has_queued("d")
    assert flow.remove_queued(5)
    assert flow.pop_queued_for_engine("p") == [2]
    assert not flow.remove_queued(5)


def test_available_fraction_uses_binding_request_or_state_capacity():
    flow = DisaggCoordinatorScheduler()
    flow.register_engine(b"decode", "decode", [_meta(request_capacity=4, ssm_slot_capacity=8)])

    assert flow.try_reserve(b"decode", 1, 6)

    assert flow.available_fraction(b"decode", "decode") == 0.25


def test_assignments_are_role_aware_and_reject_removed_engines():
    scheduler = DisaggCoordinatorScheduler()
    scheduler.register_engine("p0", PREFILL, [_meta()])
    scheduler.register_engine("p1", PREFILL, [_meta()])
    scheduler.register_engine("d0", DECODE, [_meta()])
    scheduler.register_engine("d1", DECODE, [_meta()])

    scheduler.assign_engine(PREFILL, 0, "p1")
    scheduler.assign_engine(DECODE, 0, "d0")
    assert scheduler.assigned_engine(PREFILL, 0) == "p1"
    assert scheduler.assigned_engine(DECODE, 0) == "d0"
    with pytest.raises(ValueError, match="not registered for prefill"):
        scheduler.assign_engine(PREFILL, 1, "d0")
    scheduler.remove_engine("p1")
    with pytest.raises(ValueError, match="not registered for prefill"):
        scheduler.assign_engine(PREFILL, 1, "p1")
