# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU tests of the GTP prefetch plan: the planner (``_plan_prefetches``) and the plan's cursor
(``_PrefetchPlan``).

The plan is a pure function of the recorded consumes, so its invariants are checked by replaying
it on a model of the gather buffers.
"""

import random

import pytest

from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
    _plan_prefetches,
    _PrefetchPlan,
)


def _recorded(order, buffers=None, pinned=()):
    """Recorded consumes of weight names; each gathers into ``buffers[name]`` (default: its own).

    ``pinned`` weights must not be prefetched (the embedding).
    """
    buffers = buffers or {}
    return [(name, buffers.get(name, name), name not in pinned) for name in order]


def _replay(consumes, prefetches):
    """Replay ``prefetches`` on the buffers; returns the per-use outcome and fails on any hazard.

    At each consume the weight must be in its buffer: put there by an earlier gather, or by an
    on-demand gather right now. The gathers the consume issues land after its read (its GEMM is
    queued first); none may overwrite the buffer it reads, nor one a use before the target still
    expects to read, and none may be redundant.
    """
    content, outcome = {}, []
    targets = _issue_points(prefetches)
    for p, (weight, buf, _) in enumerate(consumes):
        if content.get(buf) == weight:
            outcome.append("prefetched" if p in targets else "resident")
        else:
            outcome.append("on_demand")
            content[buf] = weight
        for target in prefetches.get(p, ()):
            assert target > p, "a gather is issued at or after the consume it serves"
            t_weight, t_buf, prefetchable = consumes[target]
            assert prefetchable, f"pinned weight {t_weight} was prefetched"
            assert t_buf != buf, f"use {target}'s gather overwrites use {p}'s read"
            for q in range(p + 1, target):
                assert (
                    t_buf != consumes[q][1]
                ), f"use {target}'s gather, issued at {p}, evicts use {q} ({consumes[q][0]})"
            assert content.get(t_buf) != t_weight, "redundant gather"
            content[t_buf] = t_weight
    return outcome


def _issue_points(prefetches):
    """``{use: consume that issues its gather}``."""
    return {t: p for p, targets in prefetches.items() for t in targets}


def test_distinct_weights_prefetch_one_ahead():
    """Single consumes in distinct buffers: exactly the next_w links, plus the cold start."""
    consumes = _recorded("abcd")
    prefetches, cold = _plan_prefetches(consumes)
    assert prefetches == {0: [1], 1: [2], 2: [3]}
    assert cold == 0
    assert _replay(consumes, prefetches) == ["on_demand", "prefetched", "prefetched", "prefetched"]


def test_pinned_head_is_gathered_on_demand():
    consumes = _recorded("Eab", pinned="E")
    prefetches, cold = _plan_prefetches(consumes)
    assert cold is None and prefetches == {0: [1], 1: [2]}


def test_repeated_uses_stay_resident():
    consumes = _recorded("abbb")
    prefetches, cold = _plan_prefetches(consumes)
    assert prefetches == {0: [1]} and cold == 0
    assert _replay(consumes, prefetches)[2:] == ["resident", "resident"]


def test_gather_waits_for_its_buffers_last_reader():
    # d shares a's buffer: its gather follows c's (the previous gather) but must also wait until
    # the consume after a's last read, here b's resident one.
    consumes = _recorded("abcabd", buffers={"d": "a"})
    prefetches, _ = _plan_prefetches(consumes)
    assert _issue_points(prefetches)[5] == 4
    assert _replay(consumes, prefetches)[3:] == ["resident", "resident", "prefetched"]


def test_neighbours_in_one_buffer_gather_on_demand():
    # A shared buffer for adjacent weights cannot be overlapped (pristine parity prevents it).
    consumes = _recorded("ab", buffers={"b": "a"})
    prefetches, _ = _plan_prefetches(consumes)
    assert prefetches == {}
    assert _replay(consumes, prefetches) == ["on_demand", "on_demand"]


def _head_and_mtp(eh_shares_proj):
    """Dense list of the head region: embedding E, trunk t0 t1, then two MTP depths (E, block)
    and the output layer O's three heads. E and O share the vocab buffer.
    """
    block = ["eh", "qkv", "proj", "lat"]
    order = ["E", "t0", "t1"] + ["E"] + block + ["E"] + block + ["O", "O", "O"]
    buffers = {"O": "E"}
    if eh_shares_proj:
        buffers["proj"] = "eh"
    return order, _recorded(order, buffers, pinned="E")


def test_output_layer_gathered_under_the_resident_depth_2_block():
    order, consumes = _head_and_mtp(eh_shares_proj=False)
    prefetches, _ = _plan_prefetches(consumes)
    outcome = _replay(consumes, prefetches)
    e_d2 = order.index("E", 4)
    first_o = order.index("O")
    assert order[e_d2] == "E"
    # Every depth-2 block weight and the later E and O consumes are resident: 2 vocab gathers.
    assert [o for name, o in zip(order, outcome) if name in ("E", "O")] == [
        "on_demand",
        "resident",
        "resident",
        "prefetched",
        "resident",
        "resident",
    ]
    assert outcome[e_d2 + 1 : first_o] == ["resident"] * 4
    # E d2 is the vocab buffer's last reader: O's gather starts right after it.
    assert _issue_points(prefetches)[first_o] == e_d2 + 1


def test_output_layer_waits_for_a_regathered_block_weight():
    """eh_proj and proj share a buffer (the 16-GPU MXFP8 case): both are re-gathered at depth 2,
    and O is issued one gather ahead -- at proj's depth-2 consume.
    """
    order, consumes = _head_and_mtp(eh_shares_proj=True)
    prefetches, _ = _plan_prefetches(consumes)
    outcome = _replay(consumes, prefetches)
    d2 = order.index("E", 4)
    assert [outcome[d2 + 1 + i] for i in range(4)] == [
        "prefetched",
        "resident",
        "prefetched",
        "resident",
    ]
    assert _issue_points(prefetches)[order.index("O")] == d2 + 3  # proj d2


def test_issue_order_is_use_order():
    rng = random.Random(0)
    for _ in range(200):
        names = [f"w{i}" for i in range(rng.randint(2, 7))]
        buffers = {n: f"b{rng.randint(0, 3)}" for n in names}
        consumes = _recorded([rng.choice(names) for _ in range(rng.randint(1, 40))], buffers)
        points = sorted(_issue_points(_plan_prefetches(consumes)[0]).items())
        assert [p for _, p in points] == sorted(p for _, p in points)


@pytest.mark.parametrize("seed", range(30))
def test_random_lists_never_read_a_clobbered_buffer(seed):
    rng = random.Random(seed)
    names = [f"w{i}" for i in range(rng.randint(2, 8))]
    buffers = {n: f"b{rng.randint(0, 3)}" for n in names}
    pinned = {n for n in names if rng.random() < 0.2}
    consumes = _recorded([rng.choice(names) for _ in range(rng.randint(1, 50))], buffers, pinned)
    prefetches, cold = _plan_prefetches(consumes)
    _replay(consumes, prefetches)
    assert cold is None or (cold == 0 and consumes[0][0] not in pinned)


def test_plan_cursor_follows_restarts_and_skips():
    a, b, c = object(), object(), object()
    plan = _PrefetchPlan()
    assert plan.consumes is None  # nothing is recorded before the first fence
    plan.consumes = []
    for w in (a, b, c):
        plan.record(w)
    plan.prefetches = {}
    assert [plan.advance(w) for w in (a, b, c)] == [0, 1, 2]
    # Past the end: the list's first weight restarts it.
    assert plan.advance(a) == 0
    # Out of turn and not the first weight: off the list, the cursor stays.
    assert plan.advance(c) is None and plan.cursor == 1
    assert plan.advance(b) == 1
    # The first weight out of turn restarts the list.
    assert plan.advance(a) == 0


def test_residency_enabled_under_full_iteration_cg(monkeypatch):
    """Residency is enabled for full-iteration CG after the first fence, disabled for partial CG."""
    from types import SimpleNamespace

    import torch

    from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp

    chain_id = gtp.GTPChain.GRAPHED.value
    fake_param = SimpleNamespace(chain_id=chain_id)
    plan_fwd = gtp._PrefetchPlan()
    plan_fwd.consumes = []
    monkeypatch.setitem(
        gtp.GTPShardedParam._chain_state, chain_id, {"fwd": plan_fwd, "bwd": gtp._PrefetchPlan()}
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    monkeypatch.setattr(gtp, "_FULL_ITERATION", False)
    assert gtp.GTPShardedParam._residency_enabled(fake_param) is False

    monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
    assert gtp.GTPShardedParam._residency_enabled(fake_param) is True

    # Before the first fence (consumes is None), residency stays disabled even under full-iter CG.
    plan_fwd.consumes = None
    assert gtp.GTPShardedParam._residency_enabled(fake_param) is False


def test_reset_gtp_gather_residency_clears_stamps_and_rewinds_cursors(monkeypatch):
    """reset_gtp_gather_residency clears stamps, rewinds cursors, and gates cold starts."""
    from types import SimpleNamespace

    from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp

    cache = gtp.get_global_GTP_cache()
    buf = object()
    param = SimpleNamespace(ag_event=SimpleNamespace(wait=lambda: None))
    cache.stamp(buf, param, True, ordered=True)
    assert id(buf) in cache._stamps

    plan_fwd = gtp._PrefetchPlan()
    plan_fwd.cursor = 3
    plan_bwd = gtp._PrefetchPlan()
    plan_bwd.cursor = 2
    monkeypatch.setitem(
        gtp.GTPShardedParam._chain_state, "test_chain", {"fwd": plan_fwd, "bwd": plan_bwd}
    )

    gtp.reset_gtp_gather_residency(cold_start=False)
    assert id(buf) not in cache._stamps
    assert plan_fwd.cursor == 0 and plan_bwd.cursor == 0
    assert gtp._COLD_START_DUE == {"fwd": False, "bwd": False}

    gtp.reset_gtp_gather_residency(cold_start=True)
    assert gtp._COLD_START_DUE == {"fwd": True, "bwd": True}


def test_stamp_ordered_skips_ag_event_wait_for_sync_gather():
    """Sync overwrite waits on ag_event only when the previous stamp was async (ordered=True)."""
    from types import SimpleNamespace

    from megatron.core.tensor_parallel.generalized_tensor_parallelism import GTPWeightCache

    cache = GTPWeightCache()
    buf = object()

    waits = []
    p_sync = SimpleNamespace(ag_event=SimpleNamespace(wait=lambda: waits.append("sync")))
    p_async = SimpleNamespace(ag_event=SimpleNamespace(wait=lambda: waits.append("async")))
    p_next = SimpleNamespace(ag_event=SimpleNamespace(wait=lambda: waits.append("next")))

    # Sync gather followed by sync overwrite: must NOT wait on p_sync.ag_event.
    cache.stamp(buf, p_sync, True, ordered=False)
    cache.stamp(buf, p_next, True, ordered=False)
    assert waits == []

    # Async gather followed by sync overwrite: MUST wait on p_async.ag_event.
    cache.stamp(buf, p_async, True, ordered=True)
    cache.stamp(buf, p_next, True, ordered=False)
    assert waits == ["async"]


def test_get_prefetched_weight_skips_ag_event_wait_for_sync_resident_read(monkeypatch):
    """Resident read of a synchronous gather (ordered=False) must not wait on ag_event."""
    from types import SimpleNamespace

    import torch

    from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp

    waits = []
    tensor = torch.ones(4)
    cache = gtp.GTPWeightCache()
    ticket = ("k", 0)
    cache._slots[ticket] = gtp._TicketSlot(
        param=None, dtype=torch.float32, reduce_scatter=False, fwd=True, key="k", buf=tensor
    )
    monkeypatch.setattr(gtp, "get_global_GTP_cache", lambda: cache)

    fake_weight = SimpleNamespace(_ag_ticket_fwd=ticket, requires_grad=False)
    fake_param = SimpleNamespace(
        _already_ag_drained=False,
        _wait_param_gather=lambda: None,
        _residency_enabled=lambda: True,
        ag_event=SimpleNamespace(wait=lambda: waits.append("wait")),
        _weights=[fake_weight],
        _strip_padding=lambda t: t,
        is_routed_expert=False,
        _ag_ticket_fwd=ticket,
    )

    cache.stamp(tensor, fake_param, True, ordered=False)
    out = gtp.GTPShardedParam._get_prefetched_weight(fake_param, fwd=True)
    assert torch.equal(out, tensor)
    assert waits == []

    cache.stamp(tensor, fake_param, True, ordered=True)
    out = gtp.GTPShardedParam._get_prefetched_weight(fake_param, fwd=True)
    assert torch.equal(out, tensor)
    assert waits == ["wait"]


def test_wait_for_gtp_all_gather_validation_and_resumed_training(monkeypatch):
    """Forward-only validation drains gathers, clears residency, and leaves training plan intact."""
    import torch

    from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp

    cache = gtp.GTPWeightCache()
    buf = torch.zeros(4, 2)
    gather_calls = []

    class FakeParam:
        chain_id = gtp.GTPChain.GRAPHED.value
        _ag_ticket_fwd = 0
        _prefetch_handle = None
        _already_ag_drained = False
        _need_weight_prefetch = False
        next_w = None
        is_routed_expert = False
        requires_grad = False

        def _wait_param_gather(self):
            self._prefetch_handle = None

    param = FakeParam()
    param._weights = (param,)
    param._residency_enabled = gtp.GTPShardedParam._residency_enabled.__get__(param)
    param._prefetch_available = gtp.GTPShardedParam._prefetch_available.__get__(param)

    monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
    monkeypatch.setattr(gtp, "_AG_STREAMS", {})
    monkeypatch.setattr(gtp, "_GTP_PARAMS", [param])
    monkeypatch.setattr(gtp, "_inflight_comm_params", set())
    monkeypatch.setattr(gtp, "get_global_GTP_cache", lambda: cache)
    monkeypatch.setattr(cache, "_slot", lambda p, fwd: type("Slot", (), {"buf": buf})())

    built_plan = gtp._PrefetchPlan()
    built_plan.consumes = [param]
    built_plan.prefetches = {}
    built_plan.cursor = 1
    unbuilt_plan = gtp._PrefetchPlan()
    unbuilt_plan.consumes = [param]
    unbuilt_plan.prefetches = None
    unbuilt_plan.cursor = 1
    monkeypatch.setattr(
        gtp.GTPShardedParam,
        "_chain_state",
        {
            param.chain_id: {"fwd": built_plan, "bwd": gtp._PrefetchPlan()},
            "unbuilt": {"fwd": unbuilt_plan, "bwd": gtp._PrefetchPlan()},
        },
    )

    def eval_forward_step():
        if not param._prefetch_available(True):
            gather_calls.append("gather")
            cache.stamp(buf, param, None, ordered=False)
        assert param._prefetch_available(True)
        gtp.wait_for_gtp_all_gather_on_current_stream()

    # Validation warmup gathers, clears residency, rewinds cursor, and drops unbuilt eval consumes.
    eval_forward_step()
    assert len(gather_calls) == 1
    assert cache.stamp_of(param, True) is None
    assert built_plan.cursor == 0 and built_plan.consumes == [param]
    assert unbuilt_plan.cursor == 0 and unbuilt_plan.consumes == []
    assert gtp._COLD_START_DUE["fwd"] is True

    # Validation capture and resumed training both re-gather instead of reusing stale buffers.
    gather_calls.clear()
    eval_forward_step()
    assert len(gather_calls) == 1
    assert not param._prefetch_available(True)
