# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests of GTP prefetch scheduling, without communication: the plan builder
(``_build_plan``), and a chain's buffer assignment, cursor and first-use prefetches
(``_PrefetchChain``).

The plan is a pure function of the recorded uses, so its invariants are checked by replaying it
on a model of the gather buffers.
"""

import random

import pytest
import torch

import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.generalized_tensor_parallelism import _build_plan


def _uses(order, buffers=None):
    """Recorded uses of weight names; each gathers into ``buffers[name]`` (default: its own)."""
    buffers = buffers or {}
    return [(name, buffers.get(name, name)) for name in order]


def _issue_points(issues):
    """``{use: position whose use issues its gather}`` (-1: the iteration start)."""
    return {t: p for p, targets in issues.items() for t in targets}


def _replay(uses, issues, depth):
    """Replay ``issues`` on the buffers; returns the per-use outcome and fails on any hazard.

    At each use the weight must be in its buffer: put there by an earlier gather, or by an
    on-demand gather right now. The gathers a use issues land after its read (its GEMM is
    queued first); none may overwrite the buffer it reads, nor one a use before the target still
    expects to read, none may be redundant, and at most ``depth`` may be in flight.
    """
    content, outcome = {}, []
    targets = _issue_points(issues)

    def issue(p):
        for target in issues.get(p, ()):
            assert target > p, "a gather is issued at or after the use it serves"
            t_weight, t_buffer = uses[target]
            if p >= 0:
                assert t_buffer != uses[p][1], f"use {target}'s gather overwrites use {p}'s read"
            for q in range(p + 1, target):
                assert (
                    t_buffer != uses[q][1]
                ), f"use {target}'s gather, issued at {p}, evicts use {q} ({uses[q][0]})"
            assert content.get(t_buffer) != t_weight, "redundant gather"
            content[t_buffer] = t_weight
        in_flight = [t for t, at in targets.items() if at <= p < t]
        assert len(in_flight) <= depth, f"{len(in_flight)} gathers in flight after use {p}"

    issue(-1)
    for p, (weight, buffer) in enumerate(uses):
        if content.get(buffer) == weight:
            outcome.append("prefetched" if p in targets else "resident")
        else:
            outcome.append("on_demand")
            content[buffer] = weight
        issue(p)
    return outcome


def test_distinct_weights_prefetch_one_ahead():
    """Single uses in distinct buffers: each gather at the previous one's use, the first at the
    iteration start."""
    uses = _uses("abcd")
    issues = _build_plan(uses, depth=1)
    assert issues == {-1: [0], 0: [1], 1: [2], 2: [3]}
    assert _replay(uses, issues, 1) == ["prefetched"] * 4


def test_depth_two_keeps_two_gathers_in_flight():
    uses = _uses("abcd")
    issues = _build_plan(uses, depth=2)
    assert issues == {-1: [0, 1], 0: [2], 1: [3]}
    assert _replay(uses, issues, 2) == ["prefetched"] * 4


def test_repeated_uses_stay_resident():
    uses = _uses("abbb")
    issues = _build_plan(uses, depth=1)
    assert issues == {-1: [0], 0: [1]}
    assert _replay(uses, issues, 1)[2:] == ["resident", "resident"]


def test_gather_waits_for_its_buffers_last_reader():
    # d shares a's buffer: its gather follows c's (the previous gather) but must also wait until
    # the use after a's last read, here b's resident one.
    uses = _uses("abcabd", buffers={"d": "a"})
    issues = _build_plan(uses, depth=1)
    assert _issue_points(issues)[5] == 4
    assert _replay(uses, issues, 1)[3:] == ["resident", "resident", "prefetched"]


def test_neighbours_in_one_buffer_gather_on_demand():
    # A shared buffer for adjacent weights cannot be overlapped (buffer assignment prevents it).
    uses = _uses("ab", buffers={"b": "a"})
    issues = _build_plan(uses, depth=1)
    assert issues == {-1: [0]}
    assert _replay(uses, issues, 1) == ["prefetched", "on_demand"]


def _head_and_mtp(eh_shares_proj):
    """Dense uses of the head region: embedding E, trunk t0 t1, then two MTP depths (E, block)
    and the output layer O's three heads. E and O share the vocab buffer.
    """
    block = ["eh", "qkv", "proj", "lat"]
    order = ["E", "t0", "t1"] + ["E"] + block + ["E"] + block + ["O", "O", "O"]
    buffers = {"O": "E"}
    if eh_shares_proj:
        buffers["proj"] = "eh"
    return order, _uses(order, buffers)


def test_output_layer_gathered_under_the_resident_depth_2_block():
    order, uses = _head_and_mtp(eh_shares_proj=False)
    issues = _build_plan(uses, depth=1)
    outcome = _replay(uses, issues, 1)
    e_d2 = order.index("E", 4)
    first_o = order.index("O")
    # Every depth-2 block weight and the later E and O uses are resident: 2 vocab gathers.
    assert [o for name, o in zip(order, outcome) if name in ("E", "O")] == [
        "prefetched",
        "resident",
        "resident",
        "prefetched",
        "resident",
        "resident",
    ]
    assert outcome[e_d2 + 1 : first_o] == ["resident"] * 4
    # E d2 is the vocab buffer's last reader: O's gather starts right after it.
    assert _issue_points(issues)[first_o] == e_d2 + 1


def test_output_layer_waits_for_a_regathered_block_weight():
    """eh_proj and proj share a buffer: both are re-gathered at depth 2, and O is issued one
    gather ahead -- at proj's depth-2 use.
    """
    order, uses = _head_and_mtp(eh_shares_proj=True)
    issues = _build_plan(uses, depth=1)
    outcome = _replay(uses, issues, 1)
    d2 = order.index("E", 4)
    assert [outcome[d2 + 1 + i] for i in range(4)] == [
        "prefetched",
        "resident",
        "prefetched",
        "resident",
    ]
    assert _issue_points(issues)[order.index("O")] == d2 + 3  # proj d2


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_issue_order_is_use_order(depth):
    rng = random.Random(depth)
    for _ in range(200):
        names = [f"w{i}" for i in range(rng.randint(2, 7))]
        buffers = {n: f"s{rng.randint(0, 3)}" for n in names}
        uses = _uses([rng.choice(names) for _ in range(rng.randint(1, 40))], buffers)
        points = sorted(_issue_points(_build_plan(uses, depth)).items())
        assert [p for _, p in points] == sorted(p for _, p in points)


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("seed", range(20))
def test_random_uses_never_read_a_clobbered_buffer(depth, seed):
    rng = random.Random(seed)
    names = [f"w{i}" for i in range(rng.randint(2, 8))]
    buffers = {n: f"s{rng.randint(0, 3)}" for n in names}
    uses = _uses([rng.choice(names) for _ in range(rng.randint(1, 50))], buffers)
    _replay(uses, _build_plan(uses, depth), depth)


# ---------------------------------------------------------------------------------------------
# _PrefetchChain: buffer assignment, cursor, first-use prefetches
# ---------------------------------------------------------------------------------------------

_FP8 = object()  # stands in for a quantized gather dtype (a tex.DType)


class _Weight:
    """The parts of a GTPShardedParam a chain reads."""

    def __init__(self, name, shape=(8, 8), dtype=torch.bfloat16):
        self.name = name
        self._unsharded_shape_padded = shape
        self._weights = [self]
        self._dtype = dtype

    def _gather_dtypes(self):
        return [self._dtype]

    def __repr__(self):
        return self.name


@pytest.fixture
def make_chain(monkeypatch):
    def make(depth=1, graphed=False):
        metadata = gtp._PrefetchChainMetadata(grouped=False, graphed=graphed, depth=depth)
        monkeypatch.setitem(gtp._PREFETCH_CHAIN_METADATA, "test_chain", metadata)
        return gtp._PrefetchChain("test_chain")

    return make


def _buffers(chain, weights, kind="fwd"):
    """Buffer index (in order of first appearance) of each weight's use of ``kind``."""
    ids = {}
    for w in weights:
        chain.locate(w, kind)
    return [ids.setdefault(id(chain.buffers[(id(w), kind)]), len(ids)) for w in weights]


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_one_class_cycles_through_depth_plus_one_buffers(make_chain, depth):
    chain = make_chain(depth)
    weights = [_Weight(f"e{i}") for i in range(8)]
    assert _buffers(chain, weights) == [i % (depth + 1) for i in range(8)]


def test_far_apart_weights_of_a_class_share_a_buffer(make_chain):
    # Classes interleave like the layers of a dense chain: A B A B ... with A, B two shapes.
    chain = make_chain(1)
    weights = [_Weight(f"w{i}", shape=(8, 8) if i % 2 == 0 else (4, 8)) for i in range(6)]
    buffers = _buffers(chain, weights)
    assert len(set(buffers[0::2])) == 1 and len(set(buffers[1::2])) == 1
    # At depth 2 the same layout is two apart: the A weights alternate between two buffers.
    chain = make_chain(2)
    buffers = _buffers(chain, weights)
    assert buffers[0::2] == [buffers[0], buffers[2], buffers[0]] and buffers[0] != buffers[2]


def test_buffers_by_layout(make_chain):
    chain = make_chain(1)
    bf16, fp8 = _Weight("bf16"), _Weight("fp8", dtype=_FP8)
    for w in (bf16, fp8):
        for kind in gtp._USE_KINDS:
            chain.locate(w, kind)
    buffer = lambda w, kind: chain.buffers[(id(w), kind)]  # noqa: E731
    # BF16 serves forward and backward from one gather; a quantized layout depends on direction.
    assert buffer(bf16, "fwd") is buffer(bf16, "bwd")
    assert buffer(fp8, "fwd") is not buffer(fp8, "bwd")
    # Recompute uses never share a buffer with forward or backward uses.
    assert buffer(bf16, "recompute") not in (
        buffer(bf16, "fwd"),
        buffer(fp8, "fwd"),
        buffer(fp8, "bwd"),
    )
    assert buffer(fp8, "recompute") not in (buffer(bf16, "recompute"), buffer(fp8, "fwd"))


def test_graph_warmup_keeps_the_prefetch_a_capture_left(make_chain, monkeypatch):
    """Partial graphs: runner A's capture prefetches B's forward gather; runner B then warms up
    eagerly before its own capture. B's BF16 forward and backward uses share one buffer, so the
    warmup backward replaces that prefetch. B's forward capture must still read it (replay runs
    A's graph first), not record an on-demand gather into every replay."""
    monkeypatch.setattr(gtp.GTP_CONFIG, "weight_prefetch", True)
    chain = make_chain(1, graphed=True)
    monkeypatch.setitem(gtp._PREFETCH_CHAINS, "test_chain", chain)
    a, b, c = _Weight("a"), _Weight("b"), _Weight("c", shape=(4, 8))
    for w in (a, b):
        chain.locate(w, "fwd")
    position, buffer = chain.locate(b, "fwd")
    assert chain.locate(b, "bwd")[1] is buffer
    can_read = lambda: gtp.GTPShardedParam._can_read(b, chain, buffer, "fwd", position)  # noqa

    buffer.held = gtp._HeldGather(b, "fwd", True)  # A's forward capture prefetches B
    with gtp.preserve_graphed_gather_state():
        buffer.held = gtp._HeldGather(b, "bwd", False)  # B's warmup backward gathers on demand
        assert not can_read()
        _, new_buffer = chain.locate(c, "fwd")  # first use is in the warmup
        new_buffer.held = gtp._HeldGather(c, "fwd", True)
    assert can_read()
    assert new_buffer.held is None


def test_chain_docstring_example(make_chain):
    """The worked example in _PrefetchChain's docstring: two layers of BF16 weights Q and P with
    full activation recompute."""
    chain = make_chain(1)
    q0, q1 = _Weight("Q0"), _Weight("Q1")
    p0, p1 = _Weight("P0", shape=(4, 8)), _Weight("P1", shape=(4, 8))
    order = "Q0f P0f Q1f P1f Q1r P1r P1b Q1b Q0r P0r P0b Q0b".split()
    weights = {"Q0": q0, "Q1": q1, "P0": p0, "P1": p1}
    kinds = {"f": "fwd", "r": "recompute", "b": "bwd"}
    uses = [(weights[name[:2]], kinds[name[2]]) for name in order]
    for w, kind in uses:
        chain.locate(w, kind)
    buffer = lambda w, kind: chain.buffers[(id(w), kind)]  # noqa: E731
    x, y = buffer(q0, "fwd"), buffer(p0, "fwd")
    r, s = buffer(q1, "recompute"), buffer(p1, "recompute")
    # X: Q0, Q1 (fwd and bwd); Y: P0, P1 (fwd and bwd); R and S: the recompute uses.
    assert all(buffer(w, k) is x for w in (q0, q1) for k in ("fwd", "bwd"))
    assert all(buffer(w, k) is y for w in (p0, p1) for k in ("fwd", "bwd"))
    assert buffer(q0, "recompute") is r and buffer(p0, "recompute") is s
    assert len({id(b) for b in (x, y, r, s)}) == 4
    plan = gtp._build_plan([(id(w), id(buffer(w, kind))) for w, kind in uses], depth=1)
    issued = {("start" if p < 0 else order[p]): [order[j] for j in js] for p, js in plan.items()}
    assert issued == {
        "start": ["Q0f"],
        "Q0f": ["P0f"],
        "P0f": ["Q1f"],
        "Q1f": ["P1f"],
        "P1f": ["Q1r"],
        "Q1r": ["P1r"],
        "P1r": ["Q0r"],
        "Q0r": ["P0r"],
        "P0r": ["P0b"],
        "P0b": ["Q0b"],
    }


@pytest.mark.parametrize("depth", [1, 2])
def test_first_use_order_prefetches_depth_ahead(make_chain, depth):
    chain = make_chain(depth)
    weights = [_Weight(f"w{i}") for i in range(5)]
    for w in weights:
        chain.locate(w, "fwd")
    issued = {p: [w for w, _ in chain.prefetch_targets("fwd", p, None)] for p in range(5)}
    # The head issues the next depth weights; every later use issues the one depth ahead.
    assert issued[0] == weights[1 : depth + 1]
    for p in range(1, 5):
        assert issued[p] == weights[p + depth : p + depth + 1]


def test_plan_records_between_the_first_and_second_fence(make_chain):
    chain = make_chain(1)
    a, b, c = _Weight("a"), _Weight("b"), _Weight("c")

    def iteration():
        positions = []
        for w, kind in ((a, "fwd"), (b, "fwd"), (b, "bwd"), (a, "bwd")):
            chain.locate(w, kind)
            positions.append(chain.advance_plan(w, kind))
        chain.end_iteration()
        return positions

    assert iteration() == [None] * 4 and chain.recorded_uses == [] and chain.plan is None
    assert iteration() == [None] * 4 and chain.plan is not None
    assert [(w, k) for w, k in chain.recorded_uses] == [
        (a, "fwd"),
        (b, "fwd"),
        (b, "bwd"),
        (a, "bwd"),
    ]
    assert iteration() == [0, 1, 2, 3]
    # The logged table: a at the iteration start, b by a; BF16 backward reuses the forward gather.
    assert [row[3] for row in chain._schedule_rows()] == ["start", "@0", "held", "held"]
    # Graphed chains never record: a capture replays per microbatch in any order.
    graphed = make_chain(1, graphed=True)
    graphed.locate(c, "fwd")
    assert graphed.advance_plan(c, "fwd") is None
    graphed.end_iteration()
    graphed.end_iteration()
    assert graphed.recorded_uses is None and graphed.plan is None
    assert [row[3] for row in graphed._schedule_rows()] == ["demand"]


def test_plan_cursor_follows_restarts_and_skips(make_chain):
    chain = make_chain(1)
    a, b, c = _Weight("a"), _Weight("b"), _Weight("c")
    chain.recorded_uses = [(a, "fwd"), (b, "fwd"), (c, "fwd")]
    chain.plan = {}
    assert [chain.advance_plan(w, "fwd") for w in (a, b, c)] == [0, 1, 2]
    # Past the end: the plan's first use restarts it.
    assert chain.advance_plan(a, "fwd") == 0
    # Out of turn and not the first use: off the plan, the cursor stays.
    assert chain.advance_plan(c, "fwd") is None and chain.plan_cursor == 1
    assert chain.advance_plan(b, "fwd") == 1
    # The first use out of turn restarts the plan (e.g. an evaluation forward).
    assert chain.advance_plan(a, "fwd") == 0
    # The same weight with another kind is a different use.
    assert chain.advance_plan(b, "bwd") is None
