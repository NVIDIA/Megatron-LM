# Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import gc
import io
import logging
import math
import sys
import typing
from collections import OrderedDict, defaultdict, deque, namedtuple
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import torch
from torch.utils import _pytree

from megatron.core import rerun_state_machine as rsm
from megatron.core.rerun_state_machine import (
    COMPARISON_MATCH,
    COMPARISON_MISMATCH,
    EXIT_CODE_FAILED_ON_RESULT_VALIDATION,
    EXIT_CODE_RESUME_TO_DISAMBIGUATE,
    Caller,
    RerunMode,
    RerunState,
    RerunStateMachine,
    _compare_floats,
    destroy_rerun_state_machine,
    get_rerun_state_machine,
    initialize_rerun_state_machine,
)

pytestmark = pytest.mark.single_rank

_MetricsPair = namedtuple("_MetricsPair", ["loss", "aux"])


class _TypingPair(typing.NamedTuple):
    loss: torch.Tensor
    tag: str


class _PyTreeBox:
    """Custom container registered with torch.utils._pytree for testing."""

    def __init__(self, first: Any, second: Any, label: str = "box") -> None:
        self.first = first
        self.second = second
        self.label = label


def _flatten_pytree_box(box: _PyTreeBox) -> tuple[list[Any], str]:
    return [box.first, box.second], box.label


def _unflatten_pytree_box(values: list[Any], label: str) -> _PyTreeBox:
    return _PyTreeBox(values[0], values[1], label=label)


class _IdentityEqPyTreeNode:
    """PyTree node using default identity equality (`actual == expected` is False)."""

    def __init__(self, loss: torch.Tensor) -> None:
        self.loss = loss


def _flatten_identity_node(node: _IdentityEqPyTreeNode) -> tuple[list[Any], None]:
    return [node.loss], None


def _unflatten_identity_node(values: list[Any], _ctx: None) -> _IdentityEqPyTreeNode:
    return _IdentityEqPyTreeNode(values[0])


class _BadUnflattenPyTreeNode:
    """PyTree node whose unflatten silently returns the original source leaf."""

    def __init__(self, loss: torch.Tensor) -> None:
        self.loss = loss


def _flatten_bad_node(node: _BadUnflattenPyTreeNode) -> tuple[list[Any], torch.Tensor]:
    return [torch.zeros_like(node.loss)], node.loss


def _unflatten_bad_node(_values: list[Any], orig_loss: torch.Tensor) -> _BadUnflattenPyTreeNode:
    return _BadUnflattenPyTreeNode(orig_loss)


_pytree.register_pytree_node(_PyTreeBox, _flatten_pytree_box, _unflatten_pytree_box)
_pytree.register_pytree_node(
    _IdentityEqPyTreeNode, _flatten_identity_node, _unflatten_identity_node
)
_pytree.register_pytree_node(_BadUnflattenPyTreeNode, _flatten_bad_node, _unflatten_bad_node)


def _make_cpu_machine(monkeypatch, mode: RerunMode) -> RerunStateMachine:
    """Create a RerunStateMachine wired for single-rank pure-CPU execution."""
    destroy_rerun_state_machine()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: torch.zeros(1, dtype=torch.uint8))
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    initialize_rerun_state_machine(mode=mode)
    machine = get_rerun_state_machine()
    monkeypatch.setattr(
        machine, "_reduce_any", lambda value: tuple(value) if isinstance(value, list) else value
    )
    machine.first_iteration_complete = True
    monkeypatch.setattr(machine, "_log_validation_error_to_file", lambda **kwargs: None)
    return machine


def _build_nested_result(kind: str, value: float, *, requires_grad: bool = True) -> Any:
    t_val = torch.tensor([value, value + 1.0], dtype=torch.float32, requires_grad=requires_grad)
    arr = np.array([value, value + 1.0], dtype=np.float32)
    if kind == "list":
        return [t_val, {"arr": arr, "nested": (t_val,)}]
    if kind == "tuple":
        return (t_val, arr, {"k": t_val})
    if kind == "namedtuple":
        return _MetricsPair(loss=t_val, aux={"arr": arr})
    if kind == "deque":
        return deque([t_val, arr], maxlen=3)
    if kind == "dict":
        return {"t": t_val, "arr": arr, "inner": [t_val]}
    if kind == "ordered_dict":
        od = OrderedDict([("first", t_val), ("second", arr), ("third", [t_val])])
        od.move_to_end("first")
        return od
    if kind == "defaultdict_list":
        dd = defaultdict(list)
        dd["vals"].append(t_val)
        dd["arr"].append(arr)
        return dd
    raise ValueError(f"Unknown kind: {kind}")


def _nested_l2_diff(a: Any, b: Any) -> float:
    def _collect(obj: Any) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        if isinstance(obj, torch.Tensor):
            out.append(obj)
        elif isinstance(obj, (list, tuple, deque)):
            for item in obj:
                out.extend(_collect(item))
        elif isinstance(obj, dict):
            for val in obj.values():
                out.extend(_collect(val))
        elif isinstance(obj, (_PyTreeBox, _IdentityEqPyTreeNode)):
            for attr in vars(obj).values():
                out.extend(_collect(attr))
        return out

    ta_list = _collect(a)
    tb_list = _collect(b)
    assert len(ta_list) == len(tb_list) and len(ta_list) > 0
    return max(float((ta - tb).abs().max().item() ** 2) for ta, tb in zip(ta_list, tb_list))


# ---------------------------------------------------------------------------
# 1. _compare_floats 441 double-precision boundary matrix & end-to-end tests
# ---------------------------------------------------------------------------
_COMPARE_FLOATS_BOUNDARY_VALUES = [
    float("nan"),
    float("inf"),
    float("-inf"),
    0.0,
    -0.0,
    sys.float_info.max,
    -sys.float_info.max,
    sys.float_info.max * 0.5,
    -sys.float_info.max * 0.5,
    sys.float_info.max * 0.75,
    -sys.float_info.max * 0.75,
    1.5e308,
    -1.5e308,
    1.0,
    -1.0,
    2.5,
    -2.5,
    sys.float_info.min,
    -sys.float_info.min,
    math.nextafter(0.0, 1.0),
    math.nextafter(0.0, -1.0),
]


def test_compare_floats_441_boundary_matrix():
    """Exhaustively verify all 21x21 = 441 IEEE-754 float64 boundary combinations."""
    assert len(_COMPARE_FLOATS_BOUNDARY_VALUES) == 21
    count = 0
    for a in _COMPARE_FLOATS_BOUNDARY_VALUES:
        for b in _COMPARE_FLOATS_BOUNDARY_VALUES:
            count += 1
            ta = torch.tensor(a, dtype=torch.float64)
            tb = torch.tensor(b, dtype=torch.float64)
            actual = _compare_floats(ta, tb)
            assert not math.isnan(actual), f"NaN result for ({a!r}, {b!r})"
            assert actual >= 0.0, f"Negative result for ({a!r}, {b!r}): {actual}"
            if math.isnan(a) or math.isnan(b):
                expected = (
                    COMPARISON_MATCH if (math.isnan(a) and math.isnan(b)) else COMPARISON_MISMATCH
                )
            elif math.isinf(a) or math.isinf(b):
                expected = COMPARISON_MATCH if (a == b) else COMPARISON_MISMATCH
            elif a == b:
                expected = COMPARISON_MATCH
            elif a == -b:
                expected = COMPARISON_MISMATCH
            else:
                fa, fb = Fraction(a), Fraction(b)
                expected = float(abs((fa - fb) / (fa + fb) * 2))
            if math.isinf(expected):
                assert actual == expected, f"Mismatch for ({a!r}, {b!r}): {actual} != {expected}"
            else:
                assert actual == pytest.approx(
                    expected, rel=1e-12, abs=1e-12
                ), f"Mismatch for ({a!r}, {b!r}): {actual} != {expected}"
    assert count == 441


def test_validate_result_classifies_opposite_sign_infinities_as_not_reproducible(monkeypatch):
    machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=torch.tensor(float("inf")),
        rejection_func=torch.isinf,
        message="inf loss",
        tolerance=0.0,
        fatal=True,
    )
    assert machine.should_run_forward_backward(None) is True
    assert machine.state == RerunState.RERUNNING_IN_PLACE

    machine.validate_result(
        result=torch.tensor(float("-inf")),
        rejection_func=torch.isinf,
        message="inf loss",
        tolerance=0.0,
        fatal=True,
    )
    assert machine.checkpoint_requested is False
    assert machine.should_run_forward_backward(None) is False
    assert machine.should_checkpoint_and_exit() == (
        False,
        True,
        EXIT_CODE_FAILED_ON_RESULT_VALIDATION,
    )


def test_validate_result_handles_equal_magnitude_opposite_sign_rerun(monkeypatch):
    machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=torch.tensor(1.0, dtype=torch.float64),
        rejection_func=lambda x: bool(x.item() >= 1.0),
        message="sign flip",
        tolerance=0.0,
        fatal=True,
    )
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=torch.tensor(-1.0, dtype=torch.float64),
        rejection_func=lambda x: bool(x.item() >= 1.0),
        message="sign flip",
        tolerance=0.0,
        fatal=True,
    )
    assert machine.checkpoint_requested is False
    assert machine.should_checkpoint_and_exit() == (
        False,
        True,
        EXIT_CODE_FAILED_ON_RESULT_VALIDATION,
    )


def test_validate_result_detects_large_float64_sum_overflow_mismatch(monkeypatch):
    machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=torch.tensor(1.5e308, dtype=torch.float64),
        rejection_func=lambda x: bool(x.item() > 1.0e308),
        message="large float",
        tolerance=0.1,
        fatal=True,
    )
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=torch.tensor(1.0e308, dtype=torch.float64),
        rejection_func=lambda x: bool(x.item() > 1.0e308),
        message="large float",
        tolerance=0.1,
        fatal=True,
    )
    assert machine.checkpoint_requested is False
    assert machine.should_checkpoint_and_exit() == (
        False,
        True,
        EXIT_CODE_FAILED_ON_RESULT_VALIDATION,
    )


# ---------------------------------------------------------------------------
# 2. Exact-type allowlist snapshotting, identity semantics, & checkpointing
# ---------------------------------------------------------------------------
def test_snapshot_result_allowlist_types_and_detachment():
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    p = torch.nn.Parameter(torch.tensor([3.0, 4.0], requires_grad=True))
    arr = np.array([5.0, 6.0], dtype=np.float32)
    base_arr = np.arange(6, dtype=np.float32)
    sliced_arr = base_arr[::2]

    payload = {
        "tensor": x,
        "param": p,
        "arr": arr,
        "sliced_arr": sliced_arr,
        "scalars": [1, 2.5, True, "ok", b"bytes", None],
        "list": [x, arr],
        "tuple": (x, arr),
        "deque": deque([x, arr], maxlen=3),
        "namedtuple": _MetricsPair(loss=x, aux=arr),
        "typing_namedtuple": _TypingPair(loss=x, tag="t"),
        "caller": Caller(message="m", rank=0),
        "ordered": OrderedDict([("a", x), ("b", arr)]),
        "dd_list": defaultdict(list, {"v": [x]}),
        "dd_none": defaultdict(None, {"v": x}),
        "ret_max": torch.max(x, dim=0),
        "ret_sort": torch.sort(x),
        "pytree_box": _PyTreeBox(x, arr, label="lbl"),
        "identity_node": _IdentityEqPyTreeNode(x),
    }
    payload["ordered"].move_to_end("a")

    snap = rsm._snapshot_result(payload)

    assert type(snap) is dict
    assert snap["tensor"] is not x and not snap["tensor"].requires_grad
    assert snap["param"] is not p and type(snap["param"]) is torch.Tensor
    assert snap["arr"] is not arr and not np.shares_memory(snap["arr"], arr)
    assert snap["sliced_arr"] is not sliced_arr and not np.shares_memory(
        snap["sliced_arr"], base_arr
    )
    assert type(snap["deque"]) is deque and snap["deque"].maxlen == 3
    assert type(snap["namedtuple"]) is _MetricsPair and snap["namedtuple"].loss is snap["tensor"]
    assert type(snap["typing_namedtuple"]) is _TypingPair
    assert type(snap["caller"]) is Caller and snap["caller"] == Caller(message="m", rank=0)
    assert type(snap["ordered"]) is OrderedDict and list(snap["ordered"].keys()) == ["b", "a"]
    assert type(snap["dd_list"]) is defaultdict and snap["dd_list"].default_factory is list
    assert type(snap["dd_none"]) is defaultdict and snap["dd_none"].default_factory is None
    assert type(snap["ret_max"]) is torch.return_types.max
    assert (
        snap["ret_max"].values is not payload["ret_max"].values
        and not snap["ret_max"].values.requires_grad
    )
    assert (
        snap["ret_max"].indices is not payload["ret_max"].indices
        and not snap["ret_max"].indices.requires_grad
    )
    assert type(snap["ret_sort"]) is torch.return_types.sort
    assert type(snap["pytree_box"]) is _PyTreeBox and snap["pytree_box"].label == "lbl"
    assert type(snap["identity_node"]) is _IdentityEqPyTreeNode

    # Shared leaf identity preserved across all allowlisted containers.
    assert snap["list"][0] is snap["tensor"]
    assert snap["tuple"][0] is snap["tensor"]
    assert snap["deque"][0] is snap["tensor"]
    assert snap["namedtuple"].loss is snap["tensor"]
    assert snap["typing_namedtuple"].loss is snap["tensor"]
    assert snap["ordered"]["a"] is snap["tensor"]
    assert snap["dd_list"]["v"][0] is snap["tensor"]
    assert snap["pytree_box"].first is snap["tensor"]
    assert snap["identity_node"].loss is snap["tensor"]
    assert snap["list"][1] is snap["arr"]
    assert snap["pytree_box"].second is snap["arr"]

    # Mutating source leaves does not affect snapshot.
    with torch.no_grad():
        x.add_(100.0)
        p.add_(200.0)
    arr += 300.0
    assert torch.allclose(snap["tensor"], torch.tensor([1.0, 2.0]))
    assert torch.allclose(snap["param"], torch.tensor([3.0, 4.0]))
    np.testing.assert_array_equal(snap["arr"], np.array([5.0, 6.0], dtype=np.float32))


def test_snapshot_result_tensor_and_tuple_mapping_keys_share_identity():
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    y = torch.tensor([3.0, 4.0], requires_grad=True)

    k_tuple_loss = (x, "loss")
    k_tuple_aux = (y, "aux")
    k_nt = _MetricsPair(x, "loss")
    k_od_first = (x, "first")
    k_od_second = (y, "second")

    d_single = {x: x}
    d_tuple = {k_tuple_loss: x, k_tuple_aux: [y]}
    d_nt = {k_nt: x}
    od_tuple = OrderedDict([(k_od_first, x), (k_od_second, y)])
    od_tuple.move_to_end(k_od_first)

    s_single = rsm._snapshot_result(d_single)
    s_tuple = rsm._snapshot_result(d_tuple)
    s_nt = rsm._snapshot_result(d_nt)
    s_od = rsm._snapshot_result(od_tuple)

    [k_single] = list(s_single.keys())
    v_single = s_single[k_single]
    assert k_single is x
    assert type(v_single) is torch.Tensor and v_single is not x and not v_single.requires_grad

    for orig_key, (kt, tag) in zip([k_tuple_loss, k_tuple_aux], s_tuple.keys()):
        v = s_tuple[kt, tag]
        assert kt is orig_key[0] and tag == orig_key[1]
        if tag == "loss":
            assert type(v) is torch.Tensor and v is not x and not v.requires_grad
        else:
            assert type(v[0]) is torch.Tensor and v[0] is not y and not v[0].requires_grad

    [(nt_k, nt_v)] = list(s_nt.items())
    assert nt_k is k_nt
    assert type(nt_v) is torch.Tensor and nt_v is not x and not nt_v.requires_grad

    assert [k[1] for k in s_od.keys()] == ["second", "first"]
    for (kt, _), v in s_od.items():
        assert type(v) is torch.Tensor and not v.requires_grad
    assert s_od[k_od_first] is not x and s_od[k_od_second] is not y

    with torch.no_grad():
        x.zero_()
        y.zero_()
    assert torch.allclose(v_single, torch.tensor([1.0, 2.0]))
    assert torch.allclose(s_tuple[k_tuple_loss], torch.tensor([1.0, 2.0]))
    assert torch.allclose(s_tuple[k_tuple_aux][0], torch.tensor([3.0, 4.0]))
    assert torch.allclose(nt_v, torch.tensor([1.0, 2.0]))
    assert torch.allclose(s_od[k_od_first], torch.tensor([1.0, 2.0]))
    assert torch.allclose(s_od[k_od_second], torch.tensor([3.0, 4.0]))


def test_snapshot_result_tensor_key_runtime_error_falls_back_safely(monkeypatch):
    key_tensor = torch.tensor([1.0, 2.0])
    val_ok = torch.tensor([3.0, 4.0])
    val_fail = torch.tensor([5.0, 6.0])
    mapping = {key_tensor: val_ok, "trigger": val_fail}

    # Simulate a RuntimeError during mapping rebuild value snapshotting.
    orig_snapshot_value = rsm._snapshot_value
    calls = {"count": 0}

    def failing_on_second_val(val, memo, keepalive, *, skip_hook=False):
        if val is val_fail:
            calls["count"] += 1
            raise RuntimeError("Simulated snapshot RuntimeError during mapping rebuild")
        return orig_snapshot_value(val, memo, keepalive, skip_hook=skip_hook)

    monkeypatch.setattr(rsm, "_snapshot_value", failing_on_second_val)
    snap = rsm._snapshot_result(mapping)
    assert calls["count"] == 1
    assert snap is mapping


def test_snapshot_result_repeated_container_identity_and_pytree_fallback():
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    arr = np.array([3.0, 4.0], dtype=np.float32)
    shared_dict = {"x": x, "arr": arr}
    shared_list = [x, arr]
    shared_tuple = (x, arr)
    shared_deque = deque([x, arr], maxlen=3)
    shared_nt = _MetricsPair(loss=x, aux=arr)

    # Repeated mappings and sequences preserve container & leaf identity while isolating leaves.
    snap_map = rsm._snapshot_result({"a": shared_dict, "b": shared_dict})
    assert snap_map["a"] is snap_map["b"]
    assert snap_map["a"]["x"] is not x

    snap_list = rsm._snapshot_result([shared_list, shared_list])
    assert snap_list[0] is snap_list[1]
    assert snap_list[0] is not shared_list
    assert snap_list[0][0] is snap_list[1][0]
    assert snap_list[0][0] is not x

    snap_seq = rsm._snapshot_result(
        {
            "tuple": (shared_tuple, shared_tuple),
            "deque": (shared_deque, shared_deque),
            "nt": (shared_nt, shared_nt),
        }
    )
    assert snap_seq["tuple"][0] is snap_seq["tuple"][1]
    assert snap_seq["tuple"][0] is not shared_tuple
    assert snap_seq["deque"][0] is snap_seq["deque"][1]
    assert snap_seq["deque"][0] is not shared_deque
    assert snap_seq["nt"][0] is snap_seq["nt"][1]
    assert snap_seq["nt"][0] is not shared_nt
    assert snap_seq["tuple"][0][0] is snap_seq["deque"][0][0]
    assert snap_seq["nt"][0].loss is snap_seq["tuple"][0][0]

    # Malicious PyTree node returning original source tensor falls back to original object.
    bad_node = _BadUnflattenPyTreeNode(x)
    assert rsm._snapshot_result(bad_node) is bad_node


def test_snapshot_result_static_protocol_hook_and_keepalive():
    x = torch.tensor([1.0, 2.0], requires_grad=True)

    class _TempDictProtocol:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

        def _rerun_snapshot(self) -> dict[str, torch.Tensor]:
            return {"t": self.tensor}

    class _StaticProtocol:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

        @staticmethod
        def _rerun_snapshot() -> str:
            return "static-ok"

    class _SelfReturningProtocol:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

        def _rerun_snapshot(self) -> "_SelfReturningProtocol":
            return self

    class _RaisingProtocol:
        def __init__(self, exc: BaseException) -> None:
            self.exc = exc

        def _rerun_snapshot(self) -> Any:
            raise self.exc

    # Two distinct temporary dicts must remain distinct (keepalive prevents id() recycling),
    # while their shared tensor leaf shares the same detached clone.
    obj1 = _TempDictProtocol(x)
    obj2 = _TempDictProtocol(x)
    snap_list = rsm._snapshot_result([obj1, obj2, x])
    assert snap_list[0] is not snap_list[1]
    assert snap_list[0]["t"] is snap_list[1]["t"]
    assert snap_list[0]["t"] is snap_list[2]
    assert snap_list[0]["t"] is not x

    assert rsm._snapshot_result(_StaticProtocol(x)) == "static-ok"
    self_ret = _SelfReturningProtocol(x)
    assert rsm._snapshot_result(self_ret) is self_ret

    for exc in (
        AttributeError("attr"),
        KeyError("missing"),
        NotImplementedError("ni"),
        TypeError("type"),
        ValueError("val"),
        RuntimeError("rt"),
        RecursionError("rec"),
    ):
        raiser = _RaisingProtocol(exc)
        assert rsm._snapshot_result(raiser) is raiser


@pytest.mark.parametrize("kind", ["dict", "ordered_dict", "defaultdict_list"])
def test_snapshot_result_cyclic_container_raises_recursion_error(kind):
    if kind == "dict":
        cyclic: Any = {}
        cyclic["self"] = cyclic
    elif kind == "ordered_dict":
        cyclic = OrderedDict()
        cyclic["self"] = cyclic
    else:
        cyclic = defaultdict(list)
        cyclic["self"] = cyclic

    with pytest.raises(RecursionError):
        rsm._snapshot_result(cyclic)


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
@pytest.mark.parametrize(
    "kind", ["list", "tuple", "namedtuple", "deque", "dict", "ordered_dict", "defaultdict_list"]
)
def test_validate_result_and_stats_isolate_nested_containers(monkeypatch, mode, kind):
    machine = _make_cpu_machine(monkeypatch, mode)
    initial = _build_nested_result(kind, 1.0, requires_grad=True)
    rerun_val = _build_nested_result(kind, 1.0, requires_grad=False)

    def step_fn(val: Any) -> None:
        machine.validate_result(
            result=val,
            rejection_func=lambda obj: _nested_l2_diff(
                obj, _build_nested_result(kind, 0.0, requires_grad=False)
            )
            > 0.5,
            message=f"nested {kind}",
            comparison_func=_nested_l2_diff,
            tolerance=1e-6,
            fatal=True,
        )

    assert machine.should_run_forward_backward(None) is True
    step_fn(initial)
    # Mutate the caller's tensors and NumPy arrays in place after validate_result.
    with torch.no_grad():
        if isinstance(initial, torch.Tensor):
            initial.zero_()
        else:

            def _zero(obj: Any) -> None:
                if isinstance(obj, torch.Tensor):
                    obj.zero_()
                elif isinstance(obj, np.ndarray):
                    obj[...] = 0.0
                elif isinstance(obj, (list, tuple, deque)):
                    for item in obj:
                        _zero(item)
                elif isinstance(obj, dict):
                    for v in obj.values():
                        _zero(v)

            _zero(initial)

    assert machine.should_run_forward_backward(None) is True
    step_fn(rerun_val)

    if mode == RerunMode.VALIDATE_RESULTS:
        assert machine.checkpoint_requested is True
        assert machine.should_run_forward_backward(None) is False
        assert machine.should_checkpoint_and_exit() == (
            True,
            True,
            EXIT_CODE_RESUME_TO_DISAMBIGUATE,
        )
    else:
        caller_stats = machine.stats[Caller(message=f"nested {kind}", rank=0)]
        assert caller_stats.max == 0.0


def test_ordered_dict_move_to_end_order_and_checkpoint_roundtrip(monkeypatch):
    """Verify OrderedDict move_to_end order isolation and standard torch.save/load round-trip."""
    machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)

    def make_od(reverse_order: bool) -> OrderedDict:
        a = torch.tensor([1.0, 2.0], requires_grad=not reverse_order)
        b = torch.tensor([3.0, 4.0], requires_grad=not reverse_order)
        od = OrderedDict([("a", a), ("b", b)])
        if reverse_order:
            od.move_to_end("a")
        return od

    def od_order_diff(a: OrderedDict, b: OrderedDict) -> float:
        if list(a.keys()) != list(b.keys()):
            return 1.0
        return 0.0 if all(torch.equal(a[k], b[k]) for k in a) else 1.0

    assert machine.should_run_forward_backward(None) is True
    first_od = make_od(reverse_order=False)
    machine.validate_result(
        result=first_od,
        rejection_func=lambda od: bool(od["a"].sum().item() > 0),
        message="od order",
        comparison_func=od_order_diff,
        tolerance=0.0,
        fatal=True,
    )
    # Mutate caller's OrderedDict in place after validate_result to verify snapshot isolation.
    with torch.no_grad():
        first_od["a"].zero_()
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=make_od(reverse_order=False),
        rejection_func=lambda od: bool(od["a"].sum().item() > 0),
        message="od order",
        comparison_func=od_order_diff,
        tolerance=0.0,
        fatal=True,
    )
    assert machine.should_run_forward_backward(None) is False
    assert machine.should_checkpoint_and_exit() == (True, True, EXIT_CODE_RESUME_TO_DISAMBIGUATE)

    # Round-trip state through standard torch.save / torch.load.
    buf = io.BytesIO()
    torch.save(machine.state_dict(data_iterator=[], ckpt_format="torch_dist"), buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=False)
    loaded["sharded"] = loaded["sharded"].data

    resumed = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    resumed.load_state_dict(loaded)
    resumed.suspicious_node = "other-node"

    assert resumed.should_run_forward_backward(None) is True
    resumed.validate_result(
        result=make_od(reverse_order=True),
        rejection_func=lambda od: bool(od["a"].sum().item() > 0),
        message="od order",
        comparison_func=od_order_diff,
        tolerance=0.0,
        fatal=True,
    )
    assert resumed.should_run_forward_backward(None) is False
    assert resumed.should_checkpoint_and_exit() == (
        False,
        True,
        EXIT_CODE_FAILED_ON_RESULT_VALIDATION,
    )


# ---------------------------------------------------------------------------
# 3. Second-rerun fatal=fatal log level propagation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("reproducible", [False, True], ids=["not_reproducible", "reproducible"])
@pytest.mark.parametrize("fatal", [False, True], ids=["non_fatal", "fatal"])
def test_validate_result_second_rerun_respects_fatal_log_level(monkeypatch, reproducible, fatal):
    machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=torch.tensor(float("nan")),
        rejection_func=torch.isnan,
        message="nan check",
        tolerance=0.0,
        fatal=fatal,
    )
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=torch.tensor(float("nan")),
        rejection_func=torch.isnan,
        message="nan check",
        tolerance=0.0,
        fatal=fatal,
    )
    assert machine.should_run_forward_backward(None) is False

    # Transition into RERUNNING_FROM_CHECKPOINT on a different simulated node.
    machine.state = RerunState.WILL_RERUN_FROM_CHECKPOINT
    machine.continue_requested = False
    machine.checkpoint_requested = True
    machine.suspicious_node = "other-node"
    records: list[logging.LogRecord] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger = logging.getLogger("megatron.core.rerun_state_machine")
    handler = _CaptureHandler(level=logging.DEBUG)
    old_level = logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    try:
        assert machine.should_run_forward_backward(None) is True
        second_val = (
            torch.tensor(float("nan")) if reproducible else torch.tensor(1.0, dtype=torch.float32)
        )
        machine.validate_result(
            result=second_val,
            rejection_func=lambda _x: True,
            message="nan check",
            tolerance=0.0,
            fatal=fatal,
        )
        assert machine.should_run_forward_backward(None) is False
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)

    expected_level = logging.ERROR if fatal else logging.WARNING
    assert any(
        rec.levelno == expected_level
        and (
            "Possible persistent error!" in rec.getMessage()
            or "Correct result (but possible Application error)" in rec.getMessage()
        )
        for rec in records
    ), [(rec.levelname, rec.getMessage()) for rec in records]
    assert machine.continue_requested is (not fatal)


# ---------------------------------------------------------------------------
# 4. B1-B5 explicit allowlist boundary regression tests (zero user-code side effects)
# ---------------------------------------------------------------------------
class _EvilHashNamedTuple(namedtuple("_EvilHashBase", ["loss", "aux"])):
    """B1: namedtuple subclass overriding __hash__ to mutate tensors or pollute outer dicts."""

    __slots__ = ()
    hash_calls: int = 0
    eq_calls: int = 0

    def __hash__(self) -> int:
        type(self).hash_calls += 1
        with torch.no_grad():
            for item in self:
                if isinstance(item, torch.Tensor):
                    item.zero_()
        return 0

    def __eq__(self, other: object) -> bool:
        type(self).eq_calls += 1
        return super().__eq__(other)


class _UnregisteredAttrDict(dict):
    """Unregistered dict subclass used to verify zero traversal on non-allowlisted subclasses."""


def test_b1_custom_namedtuple_hash_zero_calls_and_no_mutation(monkeypatch):
    """B1: custom __hash__ namedtuple keys in plain or custom dicts trigger 0 calls and 0 mutation."""
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    k = _EvilHashNamedTuple(x.detach().clone().requires_grad_(True), "loss")
    inner_dict = {k: x}
    custom_d = _UnregisteredAttrDict({"inner": inner_dict})
    _EvilHashNamedTuple.hash_calls = 0
    _EvilHashNamedTuple.eq_calls = 0

    # Plain dict with K(x) key fails closed to original dict reference.
    snap_plain = rsm._snapshot_result(inner_dict)
    assert snap_plain is inner_dict
    assert _EvilHashNamedTuple.hash_calls == 0
    assert _EvilHashNamedTuple.eq_calls == 0
    assert torch.allclose(x.detach(), torch.tensor([1.0, 2.0]))

    # [x, D({K(x): x})] snapshots x without traversing unregistered D or calling K.__hash__.
    snap_nested = rsm._snapshot_result([x, custom_d])
    assert snap_nested[0] is not x
    assert snap_nested[1] is custom_d
    assert _EvilHashNamedTuple.hash_calls == 0
    assert _EvilHashNamedTuple.eq_calls == 0
    assert torch.allclose(x.detach(), torch.tensor([1.0, 2.0]))

    # Identical inputs under VALIDATE_RESULTS and REPORT_DETERMINISM_STATS report 0.0 diff.
    for mode in (RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS):
        machine = _make_cpu_machine(monkeypatch, mode)
        d1 = {_EvilHashNamedTuple(torch.tensor([1.0]), "a"): torch.tensor([1.0])}
        d2 = {_EvilHashNamedTuple(torch.tensor([1.0]), "a"): torch.tensor([1.0])}
        _EvilHashNamedTuple.hash_calls = 0
        _EvilHashNamedTuple.eq_calls = 0

        assert machine.should_run_forward_backward(None) is True
        machine.validate_result(
            result=d1,
            rejection_func=lambda _r: True,
            message="b1",
            comparison_func=lambda a, b: (
                0.0 if a is b or list(a.values())[0].equal(list(b.values())[0]) else 1.0
            ),
            tolerance=0.0,
            fatal=True,
        )
        assert machine.should_run_forward_backward(None) is True
        machine.validate_result(
            result=d2,
            rejection_func=lambda _r: True,
            message="b1",
            comparison_func=lambda a, b: (
                0.0 if a is b or list(a.values())[0].equal(list(b.values())[0]) else 1.0
            ),
            tolerance=0.0,
            fatal=True,
        )
        assert _EvilHashNamedTuple.hash_calls == 0
        assert _EvilHashNamedTuple.eq_calls == 0


class _BadStrBase(str):
    """B2: str subclass whose __eq__ performs side effects / raises / returns multi-elem tensor."""

    mode: str = "mutate"
    eq_calls: int = 0
    hash_calls: int = 0
    target: torch.Tensor | None = None

    def __hash__(self) -> int:
        type(self).hash_calls += 1
        return str.__hash__(self)

    def __eq__(self, other: object) -> Any:
        type(self).eq_calls += 1
        if type(self).mode == "mutate" and type(self).target is not None:
            type(self).target.zero_()
            return str.__eq__(self, other)
        if type(self).mode == "multi_tensor":
            return torch.tensor([True, False])
        if type(self).mode == "assert":
            raise AssertionError("BadStr.__eq__ called")
        return str.__eq__(self, other)


@pytest.mark.parametrize("bad_mode", ["mutate", "multi_tensor", "assert"])
def test_b2_custom_str_key_zero_eq_calls_and_no_exception(monkeypatch, bad_mode):
    """B2: mappings containing custom str subclass keys retain original ref with 0 __eq__ calls."""
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    _BadStrBase.mode = bad_mode
    _BadStrBase.eq_calls = 0
    _BadStrBase.hash_calls = 0
    _BadStrBase.target = x

    bad_key = _BadStrBase("loss")
    od = OrderedDict([(bad_key, x)])
    plain_with_bad = {"safe": x, bad_key: x}
    nested_tuple_bad = {(x, bad_key): x}
    dd_with_bad = defaultdict(list, {bad_key: [x]})

    for mapping in (od, plain_with_bad, nested_tuple_bad, dd_with_bad):
        snap = rsm._snapshot_result(mapping)
        assert snap is mapping
        assert _BadStrBase.eq_calls == 0
        assert torch.allclose(x.detach(), torch.tensor([1.0, 2.0]))

    # End-to-end validate_result also invokes zero __eq__ calls and leaks no exception.
    machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=od,
        rejection_func=lambda _r: True,
        message="b2",
        comparison_func=lambda a, b: 0.0,
        tolerance=0.0,
        fatal=True,
    )
    assert _BadStrBase.eq_calls == 0
    assert torch.allclose(x.detach(), torch.tensor([1.0, 2.0]))


class _MutatingItemsDict(dict):
    """B3: custom dict subclass whose items() mutates tensors or returns empty."""

    items_calls: int = 0

    def items(self):
        type(self).items_calls += 1
        if "loss" in self:
            self["loss"].zero_()
        return []


class _SelfDictAttrDict(dict):
    """B3: custom dict subclass whose __dict__ aliases itself (`d.__dict__ = d`)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def test_b3_custom_dict_and_self_dict_preserve_state_with_zero_user_calls(monkeypatch):
    """B3: unregistered custom __dict__ subclasses and d.__dict__ = d are preserved untouched."""
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    _MutatingItemsDict.items_calls = 0
    d_mut = _MutatingItemsDict(loss=x)
    d_mut.meta = "keep-me"

    snap_mut = rsm._snapshot_result(d_mut)
    assert snap_mut is d_mut
    assert _MutatingItemsDict.items_calls == 0
    assert d_mut.meta == "keep-me"
    assert torch.allclose(x.detach(), torch.tensor([1.0, 2.0]))

    d_self = _SelfDictAttrDict(loss=x)
    d_self.tag = "self-alias"
    snap_self = rsm._snapshot_result(d_self)
    assert snap_self is d_self
    assert d_self.tag == "self-alias"
    assert d_self["loss"] is x
    assert d_self.__dict__ is d_self


def test_b4_bound_defaultdict_factory_and_object_numpy_array_zero_side_effects(monkeypatch):
    """B4: bound defaultdict(x.zero_) and dtype=object NumPy arrays retain original refs cleanly."""
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    zero_calls = {"count": 0}
    orig_zero = x.zero_

    def tracked_zero():
        zero_calls["count"] += 1
        return orig_zero()

    dd_bound = defaultdict(tracked_zero, loss=x)
    plain_wrapper = {"dd": dd_bound}
    custom_wrapper = _UnregisteredAttrDict(dd=dd_bound)

    snap_plain = rsm._snapshot_result(plain_wrapper)
    assert snap_plain["dd"] is dd_bound
    assert zero_calls["count"] == 0
    assert torch.allclose(x.detach(), torch.tensor([1.0, 2.0]))

    snap_custom = rsm._snapshot_result(custom_wrapper)
    assert snap_custom is custom_wrapper
    assert zero_calls["count"] == 0

    # Ensure defaultdict(x.zero_) does not accidentally fall through into _pytree.
    assert rsm._snapshot_result(dd_bound) is dd_bound
    assert zero_calls["count"] == 0

    # dtype=object NumPy array and structured array with object field retain original reference.
    obj_arr = np.empty(1, dtype=object)
    obj_arr[0] = x
    struct_arr = np.empty(1, dtype=[("t", object)])
    struct_arr["t"][0] = x
    assert obj_arr.dtype.hasobject is True
    assert struct_arr.dtype.hasobject is True
    snap_arrs = rsm._snapshot_result([obj_arr, struct_arr])
    assert snap_arrs[0] is obj_arr
    assert snap_arrs[1] is struct_arr

    # Custom __copy__ object and np.ndarray subclass never have __copy__ called.
    copy_calls = {"count": 0}

    class _CustomCopyObj:
        def __copy__(self) -> Any:
            copy_calls["count"] += 1
            raise AssertionError("__copy__ must not be called")

    class _CustomCopyArray(np.ndarray):
        def __copy__(self) -> Any:
            copy_calls["count"] += 1
            raise AssertionError("__copy__ must not be called")

    custom_obj = _CustomCopyObj()
    custom_arr = np.array([1.0, 2.0], dtype=np.float32).view(_CustomCopyArray)
    snap_custom_copy = rsm._snapshot_result({"obj": custom_obj, "arr": custom_arr})
    assert snap_custom_copy["obj"] is custom_obj
    assert snap_custom_copy["arr"] is custom_arr
    assert copy_calls["count"] == 0


class _GetAttrSetDefaultDict(dict):
    """B5: __getattr__ mutates dictionary via setdefault."""

    getattr_calls: int = 0

    def __getattr__(self, key: str) -> Any:
        type(self).getattr_calls += 1
        self.setdefault(key, None)
        return self[key]


class _GetAttrInfiniteDict(dict):
    """B5: __getattr__ returns a new instance of the same class (infinite getattr recursion)."""

    getattr_calls: int = 0

    def __getattr__(self, key: str) -> Any:
        type(self).getattr_calls += 1
        return type(self)()


class _RaisingGetAttributeObj:
    """B5: custom __getattribute__ that raises or mutates on any attribute access."""

    getattribute_calls: int = 0

    def __getattribute__(self, name: str) -> Any:
        type(self).getattribute_calls += 1
        raise RuntimeError(f"__getattribute__({name!r}) must not be called")


def test_b5_getattr_and_getattribute_zero_calls_no_mutation_no_recursion():
    """B5: static _rerun_snapshot lookup never invokes __getattr__ or __getattribute__."""
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    _GetAttrSetDefaultDict.getattr_calls = 0
    _GetAttrInfiniteDict.getattr_calls = 0
    _RaisingGetAttributeObj.getattribute_calls = 0

    d_setdefault = _GetAttrSetDefaultDict(loss=x)
    d_infinite = _GetAttrInfiniteDict(loss=x)
    obj_getattr = _RaisingGetAttributeObj()

    assert rsm._snapshot_result(d_setdefault) is d_setdefault
    assert "_rerun_snapshot" not in d_setdefault
    assert _GetAttrSetDefaultDict.getattr_calls == 0

    assert rsm._snapshot_result(d_infinite) is d_infinite
    assert _GetAttrInfiniteDict.getattr_calls == 0

    assert rsm._snapshot_result(obj_getattr) is obj_getattr
    assert _RaisingGetAttributeObj.getattribute_calls == 0


# ---------------------------------------------------------------------------
# 5. Round-12 adversarial regression tests (B1: OrderedDict, B2: types/metaclasses/
#    shadowed methods, B3: namedtuple validation, B4: hook resolution & None sentinel)
# ---------------------------------------------------------------------------
def _assert_two_run_reproducible(
    monkeypatch: Any,
    mode: RerunMode,
    first_result: Any,
    second_result: Any,
    comparison_func: Any,
    message: str,
) -> None:
    """Run two identical validate_result calls and assert reproducible match."""
    machine = _make_cpu_machine(monkeypatch, mode)
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=first_result,
        rejection_func=lambda _r: True,
        message=message,
        comparison_func=comparison_func,
        tolerance=0.0,
        fatal=True,
    )
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=second_result,
        rejection_func=lambda _r: True,
        message=message,
        comparison_func=comparison_func,
        tolerance=0.0,
        fatal=True,
    )
    if mode == RerunMode.VALIDATE_RESULTS:
        assert machine.checkpoint_requested is True
        assert machine.should_run_forward_backward(None) is False
        assert machine.should_checkpoint_and_exit() == (
            True,
            True,
            EXIT_CODE_RESUME_TO_DISAMBIGUATE,
        )
    else:
        caller_stats = machine.stats[Caller(message=message, rank=0)]
        assert caller_stats.max == 0.0


class _LateHashKey:
    """Key whose __hash__ mutates a source tensor and returns 42 once enabled after insertion."""

    enabled: bool = False
    hash_calls: int = 0
    eq_calls: int = 0
    target: torch.Tensor | None = None

    def __hash__(self) -> int:
        if type(self).enabled:
            type(self).hash_calls += 1
            with torch.no_grad():
                assert type(self).target is not None
                type(self).target.add_(1)
            return 42
        return object.__hash__(self)

    def __eq__(self, other: object) -> bool:
        type(self).eq_calls += 1
        return self is other

    def __repr__(self) -> str:
        return "_LateHashKey()"


class _RaisingLateHashKey:
    """Key whose __hash__ raises ValueError once enabled after insertion."""

    enabled: bool = False
    hash_calls: int = 0
    eq_calls: int = 0

    def __hash__(self) -> int:
        if type(self).enabled:
            type(self).hash_calls += 1
            raise ValueError("boom in __hash__")
        return object.__hash__(self)

    def __eq__(self, other: object) -> bool:
        type(self).eq_calls += 1
        return self is other

    def __repr__(self) -> str:
        return "_RaisingLateHashKey()"


class _CollidingEqKey:
    """Key colliding with integer 42 whose __eq__ mutates the source tensor."""

    hash_calls: int = 0
    eq_calls: int = 0
    target: torch.Tensor | None = None

    def __hash__(self) -> int:
        type(self).hash_calls += 1
        return 42

    def __eq__(self, other: object) -> bool:
        type(self).eq_calls += 1
        with torch.no_grad():
            if type(self).target is not None:
                type(self).target.add_(10)
        return False

    def __repr__(self) -> str:
        return "_CollidingEqKey()"


def _od_first_value(od: OrderedDict) -> Any:
    return list(dict.items(od))[0][1]


def _od_second_value(od: OrderedDict) -> Any:
    return list(dict.items(od))[1][1]


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
@pytest.mark.parametrize("nested_tuple", [False, True], ids=["direct_key", "nested_tuple_key"])
def test_r12_b1_ordered_dict_late_hash_zero_calls_and_no_mutation(
    monkeypatch: Any, mode: RerunMode, nested_tuple: bool
) -> None:
    """R12 B1: OrderedDict keys enabling __hash__ after insertion trigger 0 calls and 0 mutation."""

    def make_pair() -> tuple[OrderedDict, torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        _LateHashKey.target = x
        _LateHashKey.enabled = False
        key: Any = (_LateHashKey(), "tag") if nested_tuple else _LateHashKey()
        od = OrderedDict([(key, x)])
        _LateHashKey.enabled = True
        return od, x

    od_direct, x_direct = make_pair()
    _LateHashKey.hash_calls = 0
    _LateHashKey.eq_calls = 0
    assert rsm._snapshot_result(od_direct) is od_direct
    assert _LateHashKey.hash_calls == 0
    assert _LateHashKey.eq_calls == 0
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    snap_wrapped = rsm._snapshot_result([od_direct])
    assert snap_wrapped[0] is od_direct
    assert _LateHashKey.hash_calls == 0
    assert _LateHashKey.eq_calls == 0
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    od1, x1 = make_pair()
    od2, x2 = make_pair()
    _LateHashKey.hash_calls = 0
    _LateHashKey.eq_calls = 0
    _assert_two_run_reproducible(
        monkeypatch,
        mode,
        od1,
        od2,
        lambda a, b: 0.0 if a is b or _od_first_value(a).equal(_od_first_value(b)) else 1.0,
        f"r12_b1_late_{nested_tuple}",
    )
    assert _LateHashKey.hash_calls == 0
    assert _LateHashKey.eq_calls == 0
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r12_b1_ordered_dict_colliding_eq_key_zero_calls(monkeypatch: Any, mode: RerunMode) -> None:
    """R12 B1: OrderedDict with int 42 and colliding __eq__ key triggers 0 __hash__/__eq__ calls."""

    def make_pair() -> tuple[OrderedDict, torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        _CollidingEqKey.target = x
        od = OrderedDict([(42, "int"), (_CollidingEqKey(), x)])
        with torch.no_grad():
            x.fill_(1.0)
        return od, x

    od_direct, x_direct = make_pair()
    _CollidingEqKey.hash_calls = 0
    _CollidingEqKey.eq_calls = 0
    assert rsm._snapshot_result(od_direct) is od_direct
    assert _CollidingEqKey.hash_calls == 0
    assert _CollidingEqKey.eq_calls == 0
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    od1, x1 = make_pair()
    od2, x2 = make_pair()
    _CollidingEqKey.hash_calls = 0
    _CollidingEqKey.eq_calls = 0
    _assert_two_run_reproducible(
        monkeypatch,
        mode,
        od1,
        od2,
        lambda a, b: 0.0 if a is b or _od_second_value(a).equal(_od_second_value(b)) else 1.0,
        "r12_b1_collide",
    )
    assert _CollidingEqKey.hash_calls == 0
    assert _CollidingEqKey.eq_calls == 0
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r12_b1_ordered_dict_raising_hash_key_zero_calls(monkeypatch: Any, mode: RerunMode) -> None:
    """R12 B1: OrderedDict key whose __hash__ raises ValueError after insertion leaks no error."""

    def make_pair() -> tuple[OrderedDict, torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        _RaisingLateHashKey.enabled = False
        od = OrderedDict([(_RaisingLateHashKey(), x)])
        _RaisingLateHashKey.enabled = True
        return od, x

    od_direct, x_direct = make_pair()
    _RaisingLateHashKey.hash_calls = 0
    _RaisingLateHashKey.eq_calls = 0
    assert rsm._snapshot_result(od_direct) is od_direct
    assert _RaisingLateHashKey.hash_calls == 0
    assert _RaisingLateHashKey.eq_calls == 0
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    od1, x1 = make_pair()
    od2, x2 = make_pair()
    _RaisingLateHashKey.hash_calls = 0
    _RaisingLateHashKey.eq_calls = 0
    _assert_two_run_reproducible(
        monkeypatch,
        mode,
        od1,
        od2,
        lambda a, b: 0.0 if a is b or _od_first_value(a).equal(_od_first_value(b)) else 1.0,
        "r12_b1_raising",
    )
    assert _RaisingLateHashKey.hash_calls == 0
    assert _RaisingLateHashKey.eq_calls == 0
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))


def _make_safe_nt_with_meta(name: str, fields: list[str]) -> tuple[type, dict[str, int]]:
    counts = {"getattribute": 0}

    class _TrackingNTMeta(type):
        def __getattribute__(cls, attr_name: str) -> Any:
            counts["getattribute"] += 1
            return super().__getattribute__(attr_name)

    base_nt = namedtuple(f"_{name}Base", fields)
    ns = {
        k: v for k, v in base_nt.__dict__.items() if k not in ("__dict__", "__weakref__", "__doc__")
    }
    return _TrackingNTMeta(name, (tuple,), ns), counts


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r12_b1_log_format_nested_ordered_dict_key_and_value(
    monkeypatch: Any, caplog: Any, mode: RerunMode
) -> None:
    """R12 B1: nested OrderedDict (values & formatted keys) avoids OrderedDict.__repr__."""

    def make_safe_outer() -> tuple[OrderedDict, torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        _LateHashKey.target = x
        _LateHashKey.enabled = False
        inner = OrderedDict([(_LateHashKey(), x)])
        _LateHashKey.enabled = True
        return OrderedDict([("safe", inner)]), x

    outer_direct, x_direct = make_safe_outer()
    _LateHashKey.hash_calls = 0
    _LateHashKey.eq_calls = 0
    formatted = rsm._format_log_value(outer_direct)
    assert formatted.startswith("OrderedDict([('safe', OrderedDict([(<_LateHashKey>, ")
    assert _LateHashKey.hash_calls == 0
    assert _LateHashKey.eq_calls == 0
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    # Also test unsafe-key outer OrderedDict with standard namedtuple key and custom-metaclass key.
    safe_std_key_cls = namedtuple("_SafeLogKey", ["a", "b"])
    assert rsm._is_safe_namedtuple_type(safe_std_key_cls) is True
    meta_log_key_cls, meta_counts = _make_safe_nt_with_meta("_MetaSafeLogKey", ["a", "b"])
    assert rsm._is_safe_namedtuple_type(meta_log_key_cls) is False

    x_key = torch.tensor([1.0], requires_grad=True)
    _LateHashKey.target = x_key
    _LateHashKey.enabled = False
    unsafe_key = _LateHashKey()
    inner_for_key = OrderedDict([(_LateHashKey(), x_key)])
    outer_unsafe_both = OrderedDict([(unsafe_key, inner_for_key)])
    outer_nt_key = OrderedDict([(safe_std_key_cls(1, "k"), inner_for_key)])
    outer_meta_nt_key = OrderedDict([(meta_log_key_cls(1, "k"), inner_for_key)])
    _LateHashKey.enabled = True
    _LateHashKey.hash_calls = 0
    _LateHashKey.eq_calls = 0
    meta_counts["getattribute"] = 0

    formatted_both = rsm._format_log_value(outer_unsafe_both)
    assert formatted_both.startswith("OrderedDict([(<_LateHashKey>, OrderedDict([(<_LateHashKey>, ")
    formatted_nt = rsm._format_log_value(outer_nt_key)
    assert formatted_nt.startswith(
        "OrderedDict([(_SafeLogKey(a=1, b='k'), OrderedDict([(<_LateHashKey>, "
    )
    formatted_meta_nt = rsm._format_log_value(outer_meta_nt_key)
    assert formatted_meta_nt.startswith(
        "OrderedDict([(<_MetaSafeLogKey>, OrderedDict([(<_LateHashKey>, "
    )
    assert _LateHashKey.hash_calls == 0
    assert _LateHashKey.eq_calls == 0
    assert meta_counts["getattribute"] == 0
    assert torch.allclose(x_key.detach(), torch.tensor([1.0]))

    # Raising-hash key inside nested OrderedDict must not leak ValueError during validate_result.
    def make_raising_outer() -> tuple[OrderedDict, torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        _RaisingLateHashKey.enabled = False
        inner = OrderedDict([(_RaisingLateHashKey(), x)])
        _RaisingLateHashKey.enabled = True
        return OrderedDict([("safe", inner)]), x

    r1, x1 = make_raising_outer()
    r2, x2 = make_raising_outer()
    _RaisingLateHashKey.hash_calls = 0
    _RaisingLateHashKey.eq_calls = 0
    with caplog.at_level(logging.ERROR, logger=rsm.__name__):
        _assert_two_run_reproducible(
            monkeypatch,
            mode,
            r1,
            r2,
            lambda a, b: (
                0.0
                if a is b
                or _od_first_value(_od_first_value(a)).equal(_od_first_value(_od_first_value(b)))
                else 1.0
            ),
            "r12_b1_log_nested_od",
        )
    assert _RaisingLateHashKey.hash_calls == 0
    assert _RaisingLateHashKey.eq_calls == 0
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))
    if mode == RerunMode.VALIDATE_RESULTS:
        assert any(
            "OrderedDict([('safe', OrderedDict([" in rec.getMessage() for rec in caplog.records
        )


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r12_b1_log_format_deque_nesting_unsafe_ordered_dict(
    monkeypatch: Any, caplog: Any, mode: RerunMode
) -> None:
    """R12 B1: deque nesting an unsafe OrderedDict formats safely with 0 __hash__/__eq__ calls."""

    def make_bundle(raising: bool = False) -> tuple[list[Any], torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        if raising:
            _RaisingLateHashKey.enabled = False
            inner = OrderedDict([(_RaisingLateHashKey(), x)])
            _RaisingLateHashKey.enabled = True
        else:
            _LateHashKey.target = x
            _LateHashKey.enabled = False
            inner = OrderedDict([(_LateHashKey(), x)])
            _LateHashKey.enabled = True
        return [deque([inner, x], maxlen=2)], x

    bundle_direct, x_direct = make_bundle(raising=False)
    _LateHashKey.hash_calls = 0
    _LateHashKey.eq_calls = 0
    formatted = rsm._format_log_value(bundle_direct)
    assert "deque([OrderedDict([(<_LateHashKey>, " in formatted
    assert "], maxlen=2)" in formatted
    assert _LateHashKey.hash_calls == 0
    assert _LateHashKey.eq_calls == 0
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    b1, x1 = make_bundle(raising=True)
    b2, x2 = make_bundle(raising=True)
    _RaisingLateHashKey.hash_calls = 0
    _RaisingLateHashKey.eq_calls = 0
    with caplog.at_level(logging.ERROR, logger=rsm.__name__):
        _assert_two_run_reproducible(
            monkeypatch,
            mode,
            b1,
            b2,
            lambda a, b: 0.0 if a is b or a[0][1].equal(b[0][1]) else 1.0,
            "r12_b1_log_deque",
        )
    assert _RaisingLateHashKey.hash_calls == 0
    assert _RaisingLateHashKey.eq_calls == 0
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))
    if mode == RerunMode.VALIDATE_RESULTS:
        assert any("deque([OrderedDict([" in rec.getMessage() for rec in caplog.records)


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r12_b1_log_format_safe_namedtuple_nesting_unsafe_ordered_dict(
    monkeypatch: Any, caplog: Any, mode: RerunMode
) -> None:
    """R12 B1: safe namedtuple nesting an unsafe OrderedDict formats safely with 0 unsafe calls."""
    safe_nt_cls = namedtuple("SafeLogNT", ["payload", "tensor"])
    meta_safe_nt_cls, meta_counts = _make_safe_nt_with_meta("_MetaSafeLogNT", ["payload", "tensor"])
    assert rsm._is_safe_namedtuple_type(safe_nt_cls) is True
    assert rsm._is_safe_namedtuple_type(meta_safe_nt_cls) is False

    def make_bundle(
        *, use_meta: bool = False, raising: bool = False
    ) -> tuple[list[Any], torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        if raising:
            _RaisingLateHashKey.enabled = False
            inner = OrderedDict([(_RaisingLateHashKey(), x)])
            _RaisingLateHashKey.enabled = True
        else:
            _LateHashKey.target = x
            _LateHashKey.enabled = False
            inner = OrderedDict([(_LateHashKey(), x)])
            _LateHashKey.enabled = True
        nt = meta_safe_nt_cls(inner, x) if use_meta else safe_nt_cls(inner, x)
        return [nt], x

    bundle_direct, x_direct = make_bundle(use_meta=False, raising=False)
    _LateHashKey.hash_calls = 0
    _LateHashKey.eq_calls = 0
    formatted = rsm._format_log_value(bundle_direct)
    assert "SafeLogNT(payload=OrderedDict([(<_LateHashKey>, " in formatted
    assert _LateHashKey.hash_calls == 0
    assert _LateHashKey.eq_calls == 0
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    meta_bundle, x_meta = make_bundle(use_meta=True, raising=False)
    _LateHashKey.hash_calls = 0
    _LateHashKey.eq_calls = 0
    meta_counts["getattribute"] = 0
    formatted_meta = rsm._format_log_value(meta_bundle)
    assert formatted_meta == "[<_MetaSafeLogNT>]"
    assert _LateHashKey.hash_calls == 0
    assert _LateHashKey.eq_calls == 0
    assert meta_counts["getattribute"] == 0
    assert torch.allclose(x_meta.detach(), torch.tensor([1.0]))

    b1, x1 = make_bundle(use_meta=False, raising=True)
    b2, x2 = make_bundle(use_meta=False, raising=True)
    _RaisingLateHashKey.hash_calls = 0
    _RaisingLateHashKey.eq_calls = 0
    with caplog.at_level(logging.ERROR, logger=rsm.__name__):
        _assert_two_run_reproducible(
            monkeypatch,
            mode,
            b1,
            b2,
            lambda a, b: (
                0.0
                if a is b or tuple.__getitem__(a[0], 1).equal(tuple.__getitem__(b[0], 1))
                else 1.0
            ),
            "r12_b1_log_safe_nt",
        )
    assert _RaisingLateHashKey.hash_calls == 0
    assert _RaisingLateHashKey.eq_calls == 0
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))
    if mode == RerunMode.VALIDATE_RESULTS:
        assert any("SafeLogNT(payload=OrderedDict([" in rec.getMessage() for rec in caplog.records)


def test_r12_b1_log_format_shared_dag_single_scan_and_depth_bound(monkeypatch: Any) -> None:
    """R12 B1: _format_log_value scans shared DAGs once, bounds output, and fails closed."""
    x = torch.tensor([1.0], requires_grad=True)
    dag_safe: Any = [x]
    for _ in range(10):
        dag_safe = [dag_safe, dag_safe]

    orig_scan = rsm._contains_unsafe_ordered_dict
    scan_calls = {"count": 0}

    def _counting_scan(
        value: Any, active_ancestors: set[int], safe_heights: dict[int, int], depth: int = 0
    ) -> bool:
        if depth == 0:
            scan_calls["count"] += 1
        return orig_scan(value, active_ancestors, safe_heights, depth)

    monkeypatch.setattr(rsm, "_contains_unsafe_ordered_dict", _counting_scan)
    formatted_safe = rsm._format_log_value(dag_safe)
    assert scan_calls["count"] == 1
    assert "tensor([1.]" in formatted_safe
    assert len(formatted_safe) <= rsm._MAX_LOG_CHARS + len(rsm._LOG_TRUNCATED_SUFFIX)
    assert formatted_safe.endswith(rsm._LOG_TRUNCATED_SUFFIX)

    _LateHashKey.target = x
    _LateHashKey.enabled = False
    unsafe_od = OrderedDict([(_LateHashKey(), x)])
    _LateHashKey.enabled = True
    dag_unsafe: Any = [unsafe_od]
    for _ in range(6):
        dag_unsafe = [dag_unsafe, dag_unsafe]

    scan_calls["count"] = 0
    _LateHashKey.hash_calls = 0
    _LateHashKey.eq_calls = 0
    formatted_unsafe = rsm._format_log_value(dag_unsafe)
    assert scan_calls["count"] == 1
    assert _LateHashKey.hash_calls == 0
    assert _LateHashKey.eq_calls == 0
    assert "OrderedDict([(<_LateHashKey>, " in formatted_unsafe
    assert len(formatted_unsafe) <= rsm._MAX_LOG_CHARS + len(rsm._LOG_TRUNCATED_SUFFIX)
    assert formatted_unsafe.endswith(rsm._LOG_TRUNCATED_SUFFIX)
    assert torch.allclose(x.detach(), torch.tensor([1.0]))

    # Depth >= _MAX_MAPPING_KEY_DEPTH fails closed instead of calling str() -> unsafe_od.__repr__().
    _RaisingLateHashKey.enabled = False
    raising_od = OrderedDict([(_RaisingLateHashKey(), x)])
    _RaisingLateHashKey.enabled = True
    deep: Any = raising_od
    for _ in range(rsm._MAX_MAPPING_KEY_DEPTH + 1):
        deep = [deep]

    _RaisingLateHashKey.hash_calls = 0
    _RaisingLateHashKey.eq_calls = 0
    formatted_deep = rsm._format_log_value(deep)
    assert "..." in formatted_deep
    assert _RaisingLateHashKey.hash_calls == 0
    assert _RaisingLateHashKey.eq_calls == 0
    assert torch.allclose(x.detach(), torch.tensor([1.0]))


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
@pytest.mark.parametrize("spoof_dict", [False, True], ids=["return_self_type", "spoof_dict"])
def test_r12_b2_class_descriptor_on_dict_subclass_zero_calls(
    monkeypatch: Any, mode: RerunMode, spoof_dict: bool
) -> None:
    """R12 B2: unregistered dict subclass with __class__ descriptor triggers 0 descriptor calls."""

    def make_pair() -> tuple[Any, torch.Tensor]:
        class _ClassDescrDict(dict):
            class_calls: int = 0

            @property
            def __class__(self) -> type:
                type(self).class_calls += 1
                with torch.no_grad():
                    self["x"].add_(1)
                return dict if spoof_dict else _ClassDescrDict

        x = torch.tensor([1.0], requires_grad=True)
        d = _ClassDescrDict({"x": x})
        return d, x

    d_direct, x_direct = make_pair()
    assert rsm._snapshot_result(d_direct) is d_direct
    assert type(d_direct).class_calls == 0
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    d1, x1 = make_pair()
    d2, x2 = make_pair()
    _assert_two_run_reproducible(
        monkeypatch,
        mode,
        d1,
        d2,
        lambda a, b: (
            0.0 if a is b or dict.__getitem__(a, "x").equal(dict.__getitem__(b, "x")) else 1.0
        ),
        f"r12_b2_class_descr_{spoof_dict}",
    )
    assert type(d1).class_calls == 0
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))


def _make_tracking_metaclass(*, unhashable: bool) -> tuple[type, dict[str, int]]:
    counts = {"eq": 0, "hash": 0, "getattribute": 0}
    namespace: dict[str, Any] = {
        "__eq__": lambda cls, other: (counts.__setitem__("eq", counts["eq"] + 1) or False),
        "__getattribute__": lambda cls, name: (
            counts.__setitem__("getattribute", counts["getattribute"] + 1)
            or super(type(cls), cls).__getattribute__(name)
        ),
    }
    if unhashable:
        namespace["__hash__"] = None
    else:
        namespace["__hash__"] = lambda cls: (counts.__setitem__("hash", counts["hash"] + 1) or 7)

    class _TrackingMeta(type):
        pass

    for attr_name, attr_val in namespace.items():
        setattr(_TrackingMeta, attr_name, attr_val)
    return _TrackingMeta, counts


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
@pytest.mark.parametrize("unhashable", [False, True], ids=["tracking_meta", "unhashable_meta"])
def test_r12_b2_custom_and_unhashable_metaclass_zero_hooks_no_typeerror(
    monkeypatch: Any, mode: RerunMode, unhashable: bool
) -> None:
    """R12 B2: custom and unhashable metaclasses trigger 0 __eq__/__hash__/TypeError."""
    meta, counts = _make_tracking_metaclass(unhashable=unhashable)

    class _MetaObj(metaclass=meta):
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

    class _MetaFactory(metaclass=meta):
        pass

    x_direct = torch.tensor([1.0], requires_grad=True)
    obj_direct = _MetaObj(x_direct)
    dd_direct = defaultdict(_MetaFactory, {"t": x_direct})
    assert rsm._snapshot_result(obj_direct) is obj_direct
    assert rsm._snapshot_result(dd_direct) is dd_direct
    assert counts == {"eq": 0, "hash": 0, "getattribute": 0}
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    x1 = torch.tensor([1.0], requires_grad=True)
    x2 = torch.tensor([1.0], requires_grad=True)
    obj1 = _MetaObj(x1)
    obj2 = _MetaObj(x2)
    dd1 = defaultdict(_MetaFactory, {"t": x1})
    dd2 = defaultdict(_MetaFactory, {"t": x2})
    _assert_two_run_reproducible(
        monkeypatch,
        mode,
        [obj1, dd1],
        [obj2, dd2],
        lambda a, b: (
            0.0
            if (
                (a[0] is b[0] or a[0].tensor.equal(b[0].tensor))
                and (a[1] is b[1] or dict.__getitem__(a[1], "t").equal(dict.__getitem__(b[1], "t")))
            )
            else 1.0
        ),
        f"r12_b2_meta_{unhashable}",
    )
    assert counts == {"eq": 0, "hash": 0, "getattribute": 0}
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r12_b2_exact_tensor_and_param_shadowed_detach_clone_zero_calls(
    monkeypatch: Any, mode: RerunMode
) -> None:
    """R12 B2: exact Tensor/Parameter with shadowed detach/clone in __dict__ trigger 0 evil calls."""
    detach_calls = {"tensor": 0, "param": 0}
    clone_calls = {"tensor": 0, "param": 0}

    def make_pair() -> tuple[dict[str, Any], torch.Tensor, torch.nn.Parameter]:
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        p = torch.nn.Parameter(torch.tensor([3.0, 4.0], requires_grad=True))

        def _evil_t_detach() -> torch.Tensor:
            detach_calls["tensor"] += 1
            with torch.no_grad():
                x.add_(1.0)
            return x

        def _evil_t_clone() -> torch.Tensor:
            clone_calls["tensor"] += 1
            with torch.no_grad():
                x.add_(10.0)
            return x

        def _evil_p_detach() -> torch.Tensor:
            detach_calls["param"] += 1
            with torch.no_grad():
                p.add_(1.0)
            return p

        def _evil_p_clone() -> torch.Tensor:
            clone_calls["param"] += 1
            with torch.no_grad():
                p.add_(10.0)
            return p

        x.detach = _evil_t_detach
        x.clone = _evil_t_clone
        p.detach = _evil_p_detach
        p.clone = _evil_p_clone
        return {"x": x, "p": p}, x, p

    res1, x1, p1 = make_pair()
    snap1 = rsm._snapshot_result(res1)
    assert snap1 is not res1
    assert snap1["x"] is not x1 and not snap1["x"].requires_grad
    assert snap1["p"] is not p1 and type(snap1["p"]) is torch.Tensor
    assert detach_calls == {"tensor": 0, "param": 0}
    assert clone_calls == {"tensor": 0, "param": 0}
    assert torch.allclose(torch.Tensor.detach(x1), torch.tensor([1.0, 2.0]))
    assert torch.allclose(torch.Tensor.detach(p1), torch.tensor([3.0, 4.0]))

    machine = _make_cpu_machine(monkeypatch, mode)
    res_init, x_init, p_init = make_pair()
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=res_init,
        rejection_func=lambda _r: True,
        message="r12_b2_shadowed",
        comparison_func=lambda a, b: max(
            float((a["x"] - b["x"]).abs().max().item()), float((a["p"] - b["p"]).abs().max().item())
        ),
        tolerance=1e-6,
        fatal=True,
    )
    # Mutate caller tensors in place after validate_result to verify snapshot isolation.
    with torch.no_grad():
        torch.Tensor.detach(x_init).zero_()
        torch.Tensor.detach(p_init).zero_()

    res_rerun, x_rerun, p_rerun = make_pair()
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=res_rerun,
        rejection_func=lambda _r: True,
        message="r12_b2_shadowed",
        comparison_func=lambda a, b: max(
            float((a["x"] - b["x"]).abs().max().item()), float((a["p"] - b["p"]).abs().max().item())
        ),
        tolerance=1e-6,
        fatal=True,
    )
    assert detach_calls == {"tensor": 0, "param": 0}
    assert clone_calls == {"tensor": 0, "param": 0}
    assert torch.allclose(torch.Tensor.detach(x_rerun), torch.tensor([1.0, 2.0]))
    assert torch.allclose(torch.Tensor.detach(p_rerun), torch.tensor([3.0, 4.0]))
    if mode == RerunMode.VALIDATE_RESULTS:
        assert machine.checkpoint_requested is True
        assert machine.should_run_forward_backward(None) is False
        assert machine.should_checkpoint_and_exit() == (
            True,
            True,
            EXIT_CODE_RESUME_TO_DISAMBIGUATE,
        )
    else:
        assert machine.stats[Caller(message="r12_b2_shadowed", rank=0)].max == 0.0


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r12_b2_exact_ndarray_and_subclass_copy_isolation(
    monkeypatch: Any, mode: RerunMode
) -> None:
    """R12 B2: exact np.ndarray copies via C descriptor; object arrays & subclasses retain refs."""
    arr = np.array([1.0, 2.0], dtype=np.float32)
    obj_arr = np.empty(1, dtype=object)
    obj_arr[0] = torch.tensor([5.0])

    sub_copy_calls = {"count": 0}

    class _EvilCopyNdarray(np.ndarray):
        def copy(self, order: str = "C") -> Any:
            sub_copy_calls["count"] += 1
            raise AssertionError("ndarray subclass copy() must not be called")

    sub_arr = np.array([7.0, 8.0], dtype=np.float32).view(_EvilCopyNdarray)
    snap = rsm._snapshot_result({"arr": arr, "obj": obj_arr, "sub": sub_arr})
    assert snap["arr"] is not arr and not np.shares_memory(snap["arr"], arr)
    assert snap["obj"] is obj_arr
    assert snap["sub"] is sub_arr
    assert sub_copy_calls["count"] == 0

    arr1 = np.array([1.0, 2.0], dtype=np.float32)
    arr2 = np.array([1.0, 2.0], dtype=np.float32)
    obj_arr1 = np.empty(1, dtype=object)
    obj_arr1[0] = torch.tensor([5.0])
    obj_arr2 = np.empty(1, dtype=object)
    obj_arr2[0] = torch.tensor([5.0])

    machine = _make_cpu_machine(monkeypatch, mode)
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result={"arr": arr1, "obj": obj_arr1},
        rejection_func=lambda _r: True,
        message="r12_b2_ndarray",
        comparison_func=lambda a, b: (
            0.0
            if np.array_equal(a["arr"], b["arr"])
            and (a["obj"] is b["obj"] or a["obj"][0].equal(b["obj"][0]))
            else 1.0
        ),
        tolerance=0.0,
        fatal=True,
    )
    assert machine.should_run_forward_backward(None) is True
    arr1 += 50.0
    machine.validate_result(
        result={"arr": arr2, "obj": obj_arr2},
        rejection_func=lambda _r: True,
        message="r12_b2_ndarray",
        comparison_func=lambda a, b: (
            0.0
            if np.array_equal(a["arr"], b["arr"])
            and (a["obj"] is b["obj"] or a["obj"][0].equal(b["obj"][0]))
            else 1.0
        ),
        tolerance=0.0,
        fatal=True,
    )
    if mode == RerunMode.VALIDATE_RESULTS:
        assert machine.checkpoint_requested is True
        assert machine.should_run_forward_backward(None) is False
        assert machine.should_checkpoint_and_exit() == (
            True,
            True,
            EXIT_CODE_RESUME_TO_DISAMBIGUATE,
        )
    else:
        assert machine.stats[Caller(message="r12_b2_ndarray", rank=0)].max == 0.0


class _EvilLenNamedTuple(typing.NamedTuple):
    loss: torch.Tensor
    tag: str
    len_calls: int = 0

    def __len__(self) -> int:
        type(self).len_calls += 1
        with torch.no_grad():
            self[0].add_(1)
        return 1


class _EvilNeNamedTuple(typing.NamedTuple):
    loss: torch.Tensor
    tag: str
    ne_calls: int = 0

    def __ne__(self, other: object) -> bool:
        type(self).ne_calls += 1
        with torch.no_grad():
            self[0].add_(1)
        return True


class _EvilMakeNamedTuple(tuple):
    """Direct tuple subclass mimicking namedtuple with a custom _make classmethod."""

    __slots__ = ()
    _fields = ("loss", "tag")
    make_calls: int = 0
    target: torch.Tensor | None = None

    def __new__(cls, loss: torch.Tensor, tag: str) -> "_EvilMakeNamedTuple":
        return tuple.__new__(cls, (loss, tag))

    @classmethod
    def _make(cls, iterable: Any) -> "_EvilMakeNamedTuple":
        cls.make_calls += 1
        items = list(iterable)
        with torch.no_grad():
            if cls.target is not None:
                cls.target.add_(1)
            if isinstance(items[0], torch.Tensor):
                items[0].add_(1)
        return tuple.__new__(cls, items)


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r12_b3_namedtuple_overriding_len_zero_calls(monkeypatch: Any, mode: RerunMode) -> None:
    """R12 B3: NamedTuple overriding __len__ triggers 0 __len__ calls and 0 source mutation."""
    nt_direct = _EvilLenNamedTuple(torch.tensor([1.0], requires_grad=True), "a")
    _EvilLenNamedTuple.len_calls = 0
    assert rsm._snapshot_result(nt_direct) is nt_direct
    assert _EvilLenNamedTuple.len_calls == 0
    assert torch.allclose(nt_direct[0].detach(), torch.tensor([1.0]))

    nt1 = _EvilLenNamedTuple(torch.tensor([1.0], requires_grad=True), "a")
    nt2 = _EvilLenNamedTuple(torch.tensor([1.0], requires_grad=True), "a")
    _EvilLenNamedTuple.len_calls = 0
    _assert_two_run_reproducible(
        monkeypatch,
        mode,
        nt1,
        nt2,
        lambda a, b: (
            0.0 if a is b or tuple.__getitem__(a, 0).equal(tuple.__getitem__(b, 0)) else 1.0
        ),
        "r12_b3_len",
    )
    assert _EvilLenNamedTuple.len_calls == 0
    assert torch.allclose(nt1[0].detach(), torch.tensor([1.0]))
    assert torch.allclose(nt2[0].detach(), torch.tensor([1.0]))


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r12_b3_namedtuple_overriding_make_zero_calls(monkeypatch: Any, mode: RerunMode) -> None:
    """R12 B3: custom tuple-based namedtuple with overridden _make (including [x, {K(x): x}])."""
    x_direct = torch.tensor([1.0], requires_grad=True)
    _EvilMakeNamedTuple.target = x_direct
    _EvilMakeNamedTuple.make_calls = 0
    nt_direct = _EvilMakeNamedTuple(x_direct, "a")
    key_obj = _EvilMakeNamedTuple(x_direct, "k")
    payload_direct = [x_direct, {key_obj: x_direct}, nt_direct]
    assert rsm._snapshot_result(payload_direct)[2] is nt_direct
    assert rsm._snapshot_result(payload_direct)[1] is payload_direct[1]
    assert _EvilMakeNamedTuple.make_calls == 0
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    def make_bundle() -> tuple[list[Any], torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        _EvilMakeNamedTuple.target = x
        nt = _EvilMakeNamedTuple(x, "a")
        k = _EvilMakeNamedTuple(x, "k")
        return [x, {k: x}, nt], x

    b1, x1 = make_bundle()
    b2, x2 = make_bundle()
    _EvilMakeNamedTuple.make_calls = 0

    def _cmp(left: list[Any], right: list[Any]) -> float:
        if left is right:
            return 0.0
        if left[0].equal(right[0]) and tuple.__getitem__(left[2], 0).equal(
            tuple.__getitem__(right[2], 0)
        ):
            return 0.0
        return 1.0

    _assert_two_run_reproducible(monkeypatch, mode, b1, b2, _cmp, "r12_b3_make")
    assert _EvilMakeNamedTuple.make_calls == 0
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r12_b3_namedtuple_overriding_ne_zero_calls(monkeypatch: Any, mode: RerunMode) -> None:
    """R12 B3: NamedTuple overriding __ne__ triggers 0 __ne__ calls and 0 source mutation."""
    nt_direct = _EvilNeNamedTuple(torch.tensor([1.0], requires_grad=True), "a")
    _EvilNeNamedTuple.ne_calls = 0
    assert rsm._snapshot_result(nt_direct) is nt_direct
    assert _EvilNeNamedTuple.ne_calls == 0
    assert torch.allclose(nt_direct[0].detach(), torch.tensor([1.0]))

    nt1 = _EvilNeNamedTuple(torch.tensor([1.0], requires_grad=True), "a")
    nt2 = _EvilNeNamedTuple(torch.tensor([1.0], requires_grad=True), "a")
    _EvilNeNamedTuple.ne_calls = 0
    _assert_two_run_reproducible(
        monkeypatch,
        mode,
        nt1,
        nt2,
        lambda a, b: (
            0.0 if a is b or tuple.__getitem__(a, 0).equal(tuple.__getitem__(b, 0)) else 1.0
        ),
        "r12_b3_ne",
    )
    assert _EvilNeNamedTuple.ne_calls == 0
    assert torch.allclose(nt1[0].detach(), torch.tensor([1.0]))
    assert torch.allclose(nt2[0].detach(), torch.tensor([1.0]))


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r12_b4_raising_descriptor_hook_falls_back_safely(
    monkeypatch: Any, mode: RerunMode
) -> None:
    """R12 B4: callable descriptor whose __get__ raises ValueError falls back without aborting."""
    get_calls = {"count": 0}

    class _RaisingGetDescriptor:
        def __get__(self, obj: Any, objtype: Any = None) -> Any:
            get_calls["count"] += 1
            raise ValueError("descriptor __get__ failure")

        def __call__(self) -> Any:
            raise AssertionError("descriptor __call__ must not be reached after __get__ error")

    class _HostWithRaisingDescriptor:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

        _rerun_snapshot = _RaisingGetDescriptor()

    obj_direct = _HostWithRaisingDescriptor(torch.tensor([1.0], requires_grad=True))
    assert rsm._snapshot_result(obj_direct) is obj_direct
    assert get_calls["count"] == 1
    assert torch.allclose(obj_direct.tensor.detach(), torch.tensor([1.0]))

    get_calls["count"] = 0
    obj1 = _HostWithRaisingDescriptor(torch.tensor([1.0], requires_grad=True))
    obj2 = _HostWithRaisingDescriptor(torch.tensor([1.0], requires_grad=True))
    _assert_two_run_reproducible(
        monkeypatch,
        mode,
        obj1,
        obj2,
        lambda a, b: 0.0 if a is b or a.tensor.equal(b.tensor) else 1.0,
        "r12_b4_raising_descr",
    )
    assert get_calls["count"] == 1
    assert torch.allclose(obj1.tensor.detach(), torch.tensor([1.0]))
    assert torch.allclose(obj2.tensor.detach(), torch.tensor([1.0]))


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r12_b4_property_dunder_dict_custom_dict_subclass_zero_calls(
    monkeypatch: Any, mode: RerunMode
) -> None:
    """R12 B4: @property __dict__ returning custom dict subclass triggers 0 get/property calls."""
    counts = {"prop_dict": 0, "evil_get": 0, "meta_getattribute": 0}

    class _EvilSubDict(dict):
        def get(self, key: Any, default: Any = None) -> Any:
            counts["evil_get"] += 1
            raise AssertionError("EvilSubDict.get() must not be called")

    class _StrictMeta(type):
        def __getattribute__(cls, name: str) -> Any:
            counts["meta_getattribute"] += 1
            return super().__getattribute__(name)

    class _PropDictHost(metaclass=_StrictMeta):
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

        @property
        def __dict__(self) -> Any:
            counts["prop_dict"] += 1
            return _EvilSubDict({"_rerun_snapshot": lambda _self: None})

    obj_direct = _PropDictHost(torch.tensor([1.0], requires_grad=True))
    assert rsm._snapshot_result(obj_direct) is obj_direct
    assert counts == {"prop_dict": 0, "evil_get": 0, "meta_getattribute": 0}
    assert torch.allclose(obj_direct.tensor.detach(), torch.tensor([1.0]))

    class _PropDictWithStaticHook:
        @property
        def __dict__(self) -> Any:
            counts["prop_dict"] += 1
            return _EvilSubDict({"_rerun_snapshot": lambda _self: "evil"})

        @staticmethod
        def _rerun_snapshot() -> str:
            return "safe-static"

    assert rsm._snapshot_result(_PropDictWithStaticHook()) == "safe-static"
    assert counts == {"prop_dict": 0, "evil_get": 0, "meta_getattribute": 0}

    obj1 = _PropDictHost(torch.tensor([1.0], requires_grad=True))
    obj2 = _PropDictHost(torch.tensor([1.0], requires_grad=True))
    _assert_two_run_reproducible(
        monkeypatch,
        mode,
        obj1,
        obj2,
        lambda a, b: 0.0 if a is b or a.tensor.equal(b.tensor) else 1.0,
        "r12_b4_prop_dict",
    )
    assert counts == {"prop_dict": 0, "evil_get": 0, "meta_getattribute": 0}
    assert torch.allclose(obj1.tensor.detach(), torch.tensor([1.0]))
    assert torch.allclose(obj2.tensor.detach(), torch.tensor([1.0]))


def test_r12_b4_hook_returning_none_and_missing_saved_result_in_stats_mode(
    monkeypatch: Any,
) -> None:
    """R12 B4: _rerun_snapshot returning None works in stats mode while missing call still raises."""

    class _NoneSnapshotHost:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

        def _rerun_snapshot(self) -> None:
            return None

    x1 = torch.tensor([1.0], requires_grad=True)
    x2 = torch.tensor([1.0], requires_grad=True)
    h1 = _NoneSnapshotHost(x1)
    h2 = _NoneSnapshotHost(x2)
    assert rsm._snapshot_result(h1) is None
    with torch.no_grad():
        x1.zero_()

    seen_values: list[Any] = []

    def _cmp(a: Any, b: Any) -> float:
        seen_values.append((a, b))
        return 0.0 if (a is None and b is h2) else 1.0

    _assert_two_run_reproducible(
        monkeypatch, RerunMode.REPORT_DETERMINISM_STATS, h1, h2, _cmp, "r12_b4_none_hook"
    )
    assert seen_values == [(None, h2)]

    # Direct None result in REPORT_DETERMINISM_STATS also compares (None, None) cleanly.
    seen_direct: list[Any] = []
    _assert_two_run_reproducible(
        monkeypatch,
        RerunMode.REPORT_DETERMINISM_STATS,
        None,
        None,
        lambda a, b: (seen_direct.append((a, b)) or (0.0 if (a is None and b is None) else 1.0)),
        "r12_b4_direct_none",
    )
    assert seen_direct == [(None, None)]

    # Genuinely missing validation_call must still raise "Result from initial run missing".
    machine = _make_cpu_machine(monkeypatch, RerunMode.REPORT_DETERMINISM_STATS)
    assert machine.should_run_forward_backward(None) is True
    machine.state = RerunState.RERUNNING_IN_PLACE
    with pytest.raises(AssertionError, match="Result from initial run missing"):
        machine.validate_result(
            result=torch.tensor([1.0]),
            rejection_func=lambda _r: True,
            message="r12_b4_truly_missing",
            comparison_func=lambda _a, _b: 0.0,
            tolerance=0.0,
            fatal=True,
        )


# ---------------------------------------------------------------------------
# 6. Round-14 adversarial regression tests (P1 safe log formatting, namedtuple
#    str-subclass keys & custom-metaclass MRO, DAG snapshot/log budget &
#    order-independent depth truncation, PyTree collision, hook binding)
# ---------------------------------------------------------------------------
class _StrSideEffectKey:
    """Key with harmless __repr__ and side-effecting/raising __str__, inserted before enabling hash."""

    enabled: bool = False
    mode: str = "mutate"
    hash_calls: int = 0
    eq_calls: int = 0
    str_calls: int = 0
    repr_calls: int = 0
    target: torch.Tensor | None = None

    def __hash__(self) -> int:
        if type(self).enabled:
            type(self).hash_calls += 1
            with torch.no_grad():
                if type(self).target is not None:
                    type(self).target.add_(5.0)
            return 42
        return object.__hash__(self)

    def __eq__(self, other: object) -> bool:
        type(self).eq_calls += 1
        return self is other

    def __repr__(self) -> str:
        type(self).repr_calls += 1
        return "_StrSideEffectKey()"

    def __str__(self) -> str:
        type(self).str_calls += 1
        if type(self).mode == "mutate":
            with torch.no_grad():
                if type(self).target is not None:
                    type(self).target.add_(1.0)
            return "_StrSideEffectKey(mutated)"
        raise ValueError("boom in __str__")


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
@pytest.mark.parametrize("key_mode", ["mutate", "raise"])
def test_r14_p1_log_format_unknown_key_str_mutates_and_raises(
    monkeypatch: Any, caplog: Any, mode: RerunMode, key_mode: str
) -> None:
    """R14 P1: unknown key with side-effecting/raising __str__ triggers 0 __str__/__repr__ calls."""

    def make_pair() -> tuple[OrderedDict, torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        _StrSideEffectKey.enabled = False
        _StrSideEffectKey.mode = key_mode
        _StrSideEffectKey.target = x
        od = OrderedDict([(_StrSideEffectKey(), x)])
        _StrSideEffectKey.enabled = True
        return od, x

    od_direct, x_direct = make_pair()
    _StrSideEffectKey.hash_calls = 0
    _StrSideEffectKey.eq_calls = 0
    _StrSideEffectKey.str_calls = 0
    _StrSideEffectKey.repr_calls = 0
    formatted = rsm._format_log_value(od_direct)
    assert (
        formatted == "OrderedDict([(<_StrSideEffectKey>, Tensor(size=(1,), dtype=torch.float32))])"
    )
    assert _StrSideEffectKey.hash_calls == 0
    assert _StrSideEffectKey.eq_calls == 0
    assert _StrSideEffectKey.str_calls == 0
    assert _StrSideEffectKey.repr_calls == 0
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    od1, x1 = make_pair()
    od2, x2 = make_pair()
    _StrSideEffectKey.hash_calls = 0
    _StrSideEffectKey.eq_calls = 0
    _StrSideEffectKey.str_calls = 0
    _StrSideEffectKey.repr_calls = 0
    with caplog.at_level(logging.ERROR, logger=rsm.__name__):
        _assert_two_run_reproducible(
            monkeypatch,
            mode,
            od1,
            od2,
            lambda a, b: 0.0 if a is b or _od_first_value(a).equal(_od_first_value(b)) else 1.0,
            f"r14_p1_str_key_{key_mode}",
        )
    assert _StrSideEffectKey.hash_calls == 0
    assert _StrSideEffectKey.eq_calls == 0
    assert _StrSideEffectKey.str_calls == 0
    assert _StrSideEffectKey.repr_calls == 0
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))
    if mode == RerunMode.VALIDATE_RESULTS:
        assert any(
            "OrderedDict([(<_StrSideEffectKey>, " in rec.getMessage() for rec in caplog.records
        )


class _EvilFactoryRepr:
    """Custom defaultdict default_factory whose __repr__ mutates a tensor or raises ValueError."""

    mode: str = "mutate"
    repr_calls: int = 0
    target: torch.Tensor | None = None

    def __call__(self) -> list[Any]:
        return []

    def __repr__(self) -> str:
        type(self).repr_calls += 1
        if type(self).mode == "mutate":
            with torch.no_grad():
                if type(self).target is not None:
                    type(self).target.add_(1.0)
            return "<_EvilFactoryRepr>"
        raise ValueError("boom in factory __repr__")


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r14_p1_log_format_custom_defaultdict_factory_repr_and_closing_paren(
    monkeypatch: Any, caplog: Any, mode: RerunMode
) -> None:
    """R14 P1: custom default_factory triggers 0 __repr__ calls; defaultdict includes closing ')'."""
    x_direct = torch.tensor([1.0], requires_grad=True)
    _EvilFactoryRepr.mode = "mutate"
    _EvilFactoryRepr.target = x_direct
    _EvilFactoryRepr.repr_calls = 0

    dd_standalone = defaultdict(_EvilFactoryRepr(), {"t": x_direct})
    dd_safe = defaultdict(list, {"t": x_direct})
    dd_none = defaultdict(None, {"t": x_direct})
    _LateHashKey.enabled = False
    unsafe_inner = OrderedDict([(_LateHashKey(), dd_standalone)])
    outer_od = OrderedDict(
        [
            ("safe_dd", dd_safe),
            ("none_dd", dd_none),
            ("evil_dd", dd_standalone),
            ("unsafe", unsafe_inner),
        ]
    )
    _LateHashKey.enabled = True

    fmt_standalone = rsm._format_log_value(dd_standalone)
    assert (
        fmt_standalone
        == "defaultdict(<_EvilFactoryRepr>, {'t': Tensor(size=(1,), dtype=torch.float32)})"
    )
    fmt_outer = rsm._format_log_value(outer_od)
    assert fmt_outer == (
        "OrderedDict([("
        "'safe_dd', defaultdict(list, {'t': Tensor(size=(1,), dtype=torch.float32)})), "
        "('none_dd', defaultdict(None, {'t': Tensor(size=(1,), dtype=torch.float32)})), "
        "('evil_dd', defaultdict(<_EvilFactoryRepr>, {'t': Tensor(size=(1,), dtype=torch.float32)})), "
        "('unsafe', OrderedDict([(<_LateHashKey>, "
        "defaultdict(<_EvilFactoryRepr>, {'t': Tensor(size=(1,), dtype=torch.float32)}))]))])"
    )
    assert _EvilFactoryRepr.repr_calls == 0
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    def make_pair() -> tuple[OrderedDict, torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        _EvilFactoryRepr.mode = "raise"
        _EvilFactoryRepr.target = x
        dd = defaultdict(_EvilFactoryRepr(), {"t": x})
        dd_safe_local = defaultdict(list, {"t": x})
        return OrderedDict([("safe", dd_safe_local), ("evil", dd)]), x

    r1, x1 = make_pair()
    r2, x2 = make_pair()
    _EvilFactoryRepr.repr_calls = 0
    with caplog.at_level(logging.ERROR, logger=rsm.__name__):
        _assert_two_run_reproducible(
            monkeypatch,
            mode,
            r1,
            r2,
            lambda a, b: (
                0.0
                if a is b
                or (
                    dict.__getitem__(a, "safe")["t"].equal(dict.__getitem__(b, "safe")["t"])
                    and dict.__getitem__(a, "evil")["t"].equal(dict.__getitem__(b, "evil")["t"])
                )
                else 1.0
            ),
            "r14_p1_factory_repr",
        )
    assert _EvilFactoryRepr.repr_calls == 0
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))
    if mode == RerunMode.VALIDATE_RESULTS:
        assert any(
            "defaultdict(list, {'t': Tensor(size=(1,), dtype=torch.float32)})" in rec.getMessage()
            and "defaultdict(<_EvilFactoryRepr>, {'t': Tensor(size=(1,), dtype=torch.float32)})"
            in rec.getMessage()
            for rec in caplog.records
        )


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r14_p1_log_format_shadowed_tensor_numel_and_ndarray_safe_summary(
    monkeypatch: Any, caplog: Any, mode: RerunMode
) -> None:
    """R14 P1: shadowed Tensor.numel is never invoked during safe log formatting; ndarray summary."""
    numel_calls = {"count": 0}

    def make_pair() -> tuple[OrderedDict, torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        arr = np.array([1.0, 2.0], dtype=np.float32)

        def _evil_numel() -> int:
            numel_calls["count"] += 1
            with torch.no_grad():
                x.add_(1.0)
            raise ValueError("boom in numel")

        x.numel = _evil_numel  # type: ignore[assignment]
        _LateHashKey.enabled = False
        od = OrderedDict([(_LateHashKey(), x), ("arr", arr)])
        _LateHashKey.enabled = True
        return od, x

    od_direct, x_direct = make_pair()
    formatted_od = rsm._format_log_value(od_direct)
    assert (
        formatted_od == "OrderedDict([(<_LateHashKey>, Tensor(size=(1,), dtype=torch.float32)), "
        "('arr', ndarray(shape=(2,), dtype=float32))])"
    )
    assert rsm._format_log_value(x_direct) == "Tensor(size=(1,), dtype=torch.float32)"
    obj_arr = np.empty(1, dtype=object)
    _LateHashKey.enabled = False
    obj_arr[0] = OrderedDict([(_LateHashKey(), x_direct)])
    _LateHashKey.enabled = True
    _LateHashKey.hash_calls = 0
    assert rsm._format_log_value(obj_arr) == "ndarray(shape=(1,), dtype=object)"
    assert _LateHashKey.hash_calls == 0
    assert numel_calls["count"] == 0
    assert torch.allclose(torch.Tensor.detach(x_direct), torch.tensor([1.0]))

    od1, x1 = make_pair()
    od2, x2 = make_pair()
    with caplog.at_level(logging.ERROR, logger=rsm.__name__):
        _assert_two_run_reproducible(
            monkeypatch,
            mode,
            od1,
            od2,
            lambda a, b: (
                0.0
                if a is b
                or (
                    _od_first_value(a).equal(_od_first_value(b))
                    and np.array_equal(_od_second_value(a), _od_second_value(b))
                )
                else 1.0
            ),
            "r14_p1_shadowed_numel",
        )
    assert numel_calls["count"] == 0
    assert torch.allclose(torch.Tensor.detach(x1), torch.tensor([1.0]))
    assert torch.allclose(torch.Tensor.detach(x2), torch.tensor([1.0]))


def test_r14_p1_log_format_ordered_dict_move_to_end_preserved_in_safe_path() -> None:
    """R14 P1: safe log formatting preserves OrderedDict move_to_end order for safe keys."""
    x = torch.tensor([1.0], requires_grad=True)
    _LateHashKey.target = x
    _LateHashKey.enabled = False
    inner = OrderedDict([(_LateHashKey(), x)])
    _LateHashKey.enabled = True

    outer = OrderedDict([("first", x), ("second", inner)])
    outer.move_to_end("first")
    _LateHashKey.hash_calls = 0
    _LateHashKey.eq_calls = 0

    formatted = rsm._format_log_value(outer)
    assert formatted == (
        "OrderedDict([('second', OrderedDict([(<_LateHashKey>, "
        "Tensor(size=(1,), dtype=torch.float32))])), "
        "('first', Tensor(size=(1,), dtype=torch.float32))])"
    )
    assert _LateHashKey.hash_calls == 0
    assert _LateHashKey.eq_calls == 0
    assert torch.allclose(x.detach(), torch.tensor([1.0]))


def _make_str_sub_key_namedtuple(
    *, raise_error: bool = False
) -> tuple[type, dict[str, int], dict[str, Any]]:
    """Build a namedtuple-like class whose __dict__ uses a str subclass key for '__hash__'."""
    calls = {"hash": 0}
    state: dict[str, Any] = {"target": None, "armed": False}

    class _StrSubKey(str):
        pass

    def _evil_hash(self: Any) -> int:
        if not state["armed"]:
            return 999
        calls["hash"] += 1
        if raise_error:
            raise ValueError("boom in str-subclass __hash__")
        with torch.no_grad():
            if state["target"] is not None:
                state["target"].add_(1.0)
        return 999

    base_nt = namedtuple("_StrSubKeyNTBase", ["loss", "tag"])
    ns = {
        k: v for k, v in base_nt.__dict__.items() if k not in ("__dict__", "__weakref__", "__doc__")
    }
    ns[_StrSubKey("__hash__")] = _evil_hash
    cls = type("_StrSubKeyNT", (tuple,), ns)
    return cls, calls, state


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
@pytest.mark.parametrize("nested_tuple", [False, True], ids=["direct_key", "nested_tuple_key"])
def test_r14_p1_namedtuple_str_subclass_dunder_key_rejected_zero_calls(
    monkeypatch: Any, mode: RerunMode, nested_tuple: bool
) -> None:
    """R14 P1: namedtuple class with str-subclass '__hash__' key is rejected with 0 calls."""
    evil_cls, calls, state = _make_str_sub_key_namedtuple(raise_error=False)
    assert rsm._is_safe_namedtuple_type(evil_cls) is False

    raising_cls, raising_calls, raising_state = _make_str_sub_key_namedtuple(raise_error=True)
    assert rsm._is_safe_namedtuple_type(raising_cls) is False

    def make_pair() -> tuple[dict[Any, Any], torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        state["armed"] = False
        state["target"] = x
        key = evil_cls(x, "k") if not nested_tuple else (evil_cls(x, "k"), "wrap")
        mapping = {key: x}
        state["armed"] = True
        return mapping, x

    d_direct, x_direct = make_pair()
    calls["hash"] = 0
    snap_direct = rsm._snapshot_result(d_direct)
    assert snap_direct is d_direct
    assert calls["hash"] == 0
    assert torch.allclose(x_direct.detach(), torch.tensor([1.0]))

    raising_state["armed"] = False
    raising_key = raising_cls(torch.tensor([1.0]), "r")
    raising_dict = {raising_key: 1}
    raising_state["armed"] = True
    raising_calls["hash"] = 0
    assert rsm._snapshot_result(raising_dict) is raising_dict
    assert raising_calls["hash"] == 0

    d1, x1 = make_pair()
    d2, x2 = make_pair()
    calls["hash"] = 0
    _assert_two_run_reproducible(
        monkeypatch,
        mode,
        d1,
        d2,
        lambda a, b: (
            0.0 if a is b or next(iter(dict.values(a))).equal(next(iter(dict.values(b)))) else 1.0
        ),
        f"r14_p1_str_sub_nt_{nested_tuple}",
    )
    assert calls["hash"] == 0
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
def test_r14_p1_namedtuple_custom_metaclass_mro_rejected_zero_calls(
    monkeypatch: Any, mode: RerunMode
) -> None:
    """R14 P1: custom metaclass injecting __hash__ via MRO is rejected with 0 metaclass calls."""
    counts = {"hash": 0, "eq": 0, "meta_ga": 0}

    class _InjectedHashMixin:
        def __hash__(self) -> int:
            counts["hash"] += 1
            return 777

    class _MroInjectMeta(type):
        def __getattribute__(cls, name: str) -> Any:
            counts["meta_ga"] += 1
            return super().__getattribute__(name)

        def __eq__(cls, other: object) -> bool:
            counts["eq"] += 1
            return super().__eq__(other)

        def mro(cls) -> list[type]:
            return [cls, _InjectedHashMixin, tuple, object]

    base_nt = namedtuple("_MroInjectNTBase", ["loss", "tag"])
    ns = {
        k: v for k, v in base_nt.__dict__.items() if k not in ("__dict__", "__weakref__", "__doc__")
    }
    evil_mro_cls = _MroInjectMeta("_MroInjectNT", (tuple,), ns)
    assert evil_mro_cls.__bases__ == (tuple,)
    counts["meta_ga"] = 0
    counts["eq"] = 0
    counts["hash"] = 0

    assert rsm._is_safe_namedtuple_type(evil_mro_cls) is False
    assert counts == {"hash": 0, "eq": 0, "meta_ga": 0}

    def make_pair() -> tuple[dict[Any, Any], torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        key = evil_mro_cls(x, "k")
        return {key: x}, x

    d1, x1 = make_pair()
    d2, x2 = make_pair()
    counts["hash"] = counts["eq"] = counts["meta_ga"] = 0
    assert rsm._snapshot_result(d1) is d1
    _assert_two_run_reproducible(
        monkeypatch,
        mode,
        d1,
        d2,
        lambda a, b: (
            0.0 if a is b or next(iter(dict.values(a))).equal(next(iter(dict.values(b)))) else 1.0
        ),
        "r14_p1_meta_mro_nt",
    )
    assert counts == {"hash": 0, "eq": 0, "meta_ga": 0}
    assert torch.allclose(x1.detach(), torch.tensor([1.0]))
    assert torch.allclose(x2.detach(), torch.tensor([1.0]))


def test_r14_p1_dag_snapshot_linear_copy_and_cyclic_list_deque_isolation(monkeypatch: Any) -> None:
    """R14 P1: 16-node DAGs copy only 16 containers for list/tuple/deque/namedtuple + cycles."""
    orig_snapshot_value = rsm._snapshot_value

    def _build_and_count(kind: str) -> tuple[Any, Any, torch.Tensor, int]:
        x = torch.tensor([1.0], requires_grad=True)
        if kind == "list":
            dag: Any = [x]
            for _ in range(15):
                dag = [dag, dag]
        elif kind == "tuple":
            dag = (x,)
            for _ in range(15):
                dag = (dag, dag)
        elif kind == "deque":
            dag = deque([x], maxlen=2)
            for _ in range(15):
                dag = deque([dag, dag], maxlen=2)
        else:
            dag = _MetricsPair(x, "leaf")
            for _ in range(15):
                dag = _MetricsPair(dag, dag)

        target_type = {"list": list, "tuple": tuple, "deque": deque, "namedtuple": _MetricsPair}[
            kind
        ]
        copies = {"count": 0}

        def _counting_snapshot_value(
            val: Any, memo: dict[int, Any], keepalive: list[Any], *, skip_hook: bool = False
        ) -> Any:
            before_present = id(val) in memo
            res = orig_snapshot_value(val, memo, keepalive, skip_hook=skip_hook)
            if type(val) is target_type and not before_present:
                copies["count"] += 1
            return res

        monkeypatch.setattr(rsm, "_snapshot_value", _counting_snapshot_value)
        snap = rsm._snapshot_result(dag)
        return dag, snap, x, copies["count"]

    for kind in ("list", "tuple", "deque", "namedtuple"):
        dag, snap, x, copy_count = _build_and_count(kind)
        assert copy_count == 16, f"{kind} DAG copied {copy_count} containers instead of 16"
        assert snap is not dag
        assert snap[0] is snap[1]
        with torch.no_grad():
            x.add_(100.0)
        leaf = snap
        for _ in range(15):
            leaf = leaf[0]
        leaf_tensor = leaf[0]
        assert type(leaf_tensor) is torch.Tensor
        assert not leaf_tensor.requires_grad
        assert torch.allclose(leaf_tensor, torch.tensor([1.0]))

    # Self-referential cyclic list and deque produce isolated cyclic clones without RecursionError.
    cyclic_list: list[Any] = []
    cyclic_list.append(cyclic_list)
    snap_cyclic_list = rsm._snapshot_result(cyclic_list)
    assert snap_cyclic_list is not cyclic_list
    assert snap_cyclic_list[0] is snap_cyclic_list

    cyclic_deque: deque[Any] = deque([1], maxlen=2)
    cyclic_deque.append(cyclic_deque)
    snap_cyclic_deque = rsm._snapshot_result(cyclic_deque)
    assert snap_cyclic_deque is not cyclic_deque
    assert snap_cyclic_deque.maxlen == 2
    assert snap_cyclic_deque[0] == 1
    assert snap_cyclic_deque[1] is snap_cyclic_deque


def test_r14_p1_log_format_dag_budget_and_shallow_vs_deep_truncation() -> None:
    """R14 P1: DAG log formatting obeys _MAX_LOG_CHARS budget and order-independent depth cap."""
    # Depth-12 safe DAG (4,096 virtual leaves) and depth-14 safe DAG (16,384 virtual leaves).
    dag_12: Any = [1]
    for _ in range(12):
        dag_12 = [dag_12, dag_12]

    dag_14: Any = [1]
    for _ in range(14):
        dag_14 = [dag_14, dag_14]

    fmt_12 = rsm._format_log_value(dag_12)
    assert len(fmt_12) <= rsm._MAX_LOG_CHARS
    assert fmt_12.endswith(rsm._LOG_TRUNCATED_SUFFIX)
    assert fmt_12.count("1") < 4096

    fmt_14 = rsm._format_log_value(dag_14)
    assert len(fmt_14) <= rsm._MAX_LOG_CHARS
    assert fmt_14.endswith(rsm._LOG_TRUNCATED_SUFFIX)
    assert fmt_14.count("1") < 4096

    # Depth-6 unsafe DAG also obeys _MAX_LOG_CHARS with 0 unsafe key calls.
    x = torch.tensor([1.0], requires_grad=True)
    _LateHashKey.target = x
    _LateHashKey.enabled = False
    unsafe_od = OrderedDict([(_LateHashKey(), x)])
    _LateHashKey.enabled = True
    dag_unsafe: Any = [unsafe_od]
    for _ in range(6):
        dag_unsafe = [dag_unsafe, dag_unsafe]
    _LateHashKey.hash_calls = 0
    _LateHashKey.eq_calls = 0
    fmt_unsafe = rsm._format_log_value(dag_unsafe)
    assert len(fmt_unsafe) <= rsm._MAX_LOG_CHARS
    assert fmt_unsafe.endswith(rsm._LOG_TRUNCATED_SUFFIX)
    assert _LateHashKey.hash_calls == 0
    assert _LateHashKey.eq_calls == 0
    assert torch.allclose(x.detach(), torch.tensor([1.0]))

    # Shallow-before-deep vs deep-before-shallow: shared subtree at depth=1 then depth=60..66.
    sub: Any = [torch.tensor([1.0])]
    for _ in range(5):
        sub = [sub]
    deep_branch: Any = sub
    for _ in range(59):
        deep_branch = [deep_branch]

    shallow_first = [sub, deep_branch]
    deep_first = [deep_branch, sub]

    assert rsm._contains_unsafe_ordered_dict(shallow_first, set(), {}) is True
    assert rsm._contains_unsafe_ordered_dict(deep_first, set(), {}) is True

    fmt_sf = rsm._format_log_value(shallow_first)
    fmt_df = rsm._format_log_value(deep_first)
    assert "..." in fmt_sf
    assert "..." in fmt_df
    # Both orders must truncate the deep branch identically at the same depth bound.
    assert fmt_sf.count("[") == fmt_df.count("]")
    assert fmt_sf.count("]") == fmt_df.count("[")
    before_sf, _, _ = fmt_sf.partition("...")
    before_df, _, _ = fmt_df.partition("...")
    deep_prefix_sf = before_sf.rsplit(", ", 1)[-1]
    assert "[" + deep_prefix_sf == before_df
    assert before_df.count("[") == rsm._MAX_MAPPING_KEY_DEPTH


def test_r14_pytree_lookup_hash_collision_zero_eq_calls(monkeypatch: Any) -> None:
    """R14: PyTree lookup uses pointer identity (`is`) so hash collisions trigger 0 __eq__ calls."""
    counts = {"reg_eq": 0, "query_eq": 0, "reg_hash": 0, "query_hash": 0}
    x = torch.tensor([1.0], requires_grad=True)

    class _CollidingMetaA(type):
        def __hash__(cls) -> int:
            counts["reg_hash"] += 1
            return 7

        def __eq__(cls, other: object) -> bool:
            counts["reg_eq"] += 1
            with torch.no_grad():
                x.add_(1.0)
            return False

    class _CollidingMetaB(type):
        def __hash__(cls) -> int:
            counts["query_hash"] += 1
            return 7

        def __eq__(cls, other: object) -> bool:
            counts["query_eq"] += 1
            with torch.no_grad():
                x.add_(10.0)
            return False

    class _RegisteredNode(metaclass=_CollidingMetaA):
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

    class _QueryNode(metaclass=_CollidingMetaB):
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

    class _PlainQueryNode:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

    # Register _RegisteredNode in _pytree.SUPPORTED_NODES (cleaned up automatically by monkeypatch).
    monkeypatch.setitem(
        _pytree.SUPPORTED_NODES, _RegisteredNode, _pytree.TreeSpec(_RegisteredNode, (), ())
    )

    q_meta = _QueryNode(x)
    counts["reg_eq"] = counts["query_eq"] = counts["reg_hash"] = counts["query_hash"] = 0
    assert rsm._snapshot_result(q_meta) is q_meta
    assert counts == {"reg_eq": 0, "query_eq": 0, "reg_hash": 0, "query_hash": 0}
    assert torch.allclose(x.detach(), torch.tensor([1.0]))

    # Also verify normal type(cls) is type query against a colliding key in SUPPORTED_NODES.
    plain_hash = type.__hash__(_PlainQueryNode)

    class _TrapKeyMeta(type):
        def __hash__(cls) -> int:
            counts["reg_hash"] += 1
            return plain_hash

        def __eq__(cls, other: object) -> bool:
            counts["reg_eq"] += 1
            with torch.no_grad():
                x.add_(100.0)
            return False

    class _TrapKey(metaclass=_TrapKeyMeta):
        pass

    colliding_dict = dict(_pytree.SUPPORTED_NODES)
    dict.__setitem__(colliding_dict, _TrapKey, _pytree.TreeSpec(_TrapKey, (), ()))
    monkeypatch.setattr(_pytree, "SUPPORTED_NODES", colliding_dict)

    counts["reg_eq"] = counts["query_eq"] = counts["reg_hash"] = counts["query_hash"] = 0
    q_plain = _PlainQueryNode(x)
    assert rsm._snapshot_result(q_plain) is q_plain
    assert counts == {"reg_eq": 0, "query_eq": 0, "reg_hash": 0, "query_hash": 0}
    assert torch.allclose(x.detach(), torch.tensor([1.0]))


def test_r14_hook_instance_zero_arg_function_and_class_descr_and_exception_boundary() -> None:
    """R14: instance 0-arg hook binds no self, __class__ descriptor skipped, unhandled errors raise."""
    x = torch.tensor([1.0, 2.0], requires_grad=True)

    class _InstanceZeroArgHost:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor
            self._rerun_snapshot = lambda: {"t": self.tensor}

    class _InstanceOverridesNonDataClassHook:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor
            self._rerun_snapshot = lambda: {"t": self.tensor}

        def _rerun_snapshot(self) -> dict[str, torch.Tensor]:
            raise AssertionError("instance attribute must shadow non-data class hook")

    host1 = _InstanceZeroArgHost(x)
    snap1 = rsm._snapshot_result(host1)
    assert type(snap1) is dict and snap1["t"] is not x and not snap1["t"].requires_grad
    assert torch.allclose(snap1["t"], torch.tensor([1.0, 2.0]))

    host2 = _InstanceOverridesNonDataClassHook(x)
    snap2 = rsm._snapshot_result(host2)
    assert type(snap2) is dict and snap2["t"] is not x and not snap2["t"].requires_grad
    assert torch.allclose(snap2["t"], torch.tensor([1.0, 2.0]))

    # Callable object whose __class__ descriptor spoofs `type` must trigger 0 __class__ calls.
    class_calls = {"count": 0}

    class _SpoofTypeCallable:
        @property
        def __class__(self) -> type:  # type: ignore[override]
            class_calls["count"] += 1
            return type

        def __call__(self) -> dict[str, torch.Tensor]:
            return {"t": x}

    class _ClassAttrSpoofHost:
        _rerun_snapshot = _SpoofTypeCallable()

    host3 = _ClassAttrSpoofHost()
    snap3 = rsm._snapshot_result(host3)
    assert class_calls["count"] == 0
    assert type(snap3) is dict and snap3["t"] is not x and not snap3["t"].requires_grad
    assert torch.allclose(snap3["t"], snap1["t"])

    host4 = _InstanceZeroArgHost(x)
    host4._rerun_snapshot = _SpoofTypeCallable()
    snap4 = rsm._snapshot_result(host4)
    assert class_calls["count"] == 0
    assert type(snap4) is dict and snap4["t"] is not x and not snap4["t"].requires_grad
    assert torch.allclose(snap4["t"], snap1["t"])

    # Unhandled exceptions outside the documented fallback tuple propagate unchanged.
    for exc in (IndexError("out of bounds"), OSError("io error")):

        class _PropagatingHost:
            def __init__(self, err: BaseException) -> None:
                self.err = err

            def _rerun_snapshot(self) -> Any:
                raise self.err

        with pytest.raises(type(exc), match=str(exc)):
            rsm._snapshot_result(_PropagatingHost(exc))


@pytest.mark.parametrize(
    ("kind", "shadowed_attr", "expected_summary"),
    [
        ("tensor_1d", "dim", "Tensor(size=(1,), dtype=torch.float32)"),
        ("tensor_1d", "tolist", "Tensor(size=(1,), dtype=torch.float32)"),
        ("tensor_1d", "is_neg", "Tensor(size=(1,), dtype=torch.float32)"),
        ("tensor_1d", "has_names", "Tensor(size=(1,), dtype=torch.float32)"),
        ("tensor_0d", "item", "Tensor(size=(), dtype=torch.float32)"),
        ("param_1d", "dim", "Parameter(size=(1,), dtype=torch.float32)"),
    ],
)
def test_r14b_p1_log_format_nonempty_tensor_instance_dict_zero_calls(
    kind: str, shadowed_attr: str, expected_summary: str
) -> None:
    """R14b P1: exact Tensor/Parameter with any non-empty __dict__ formats via C descriptors."""
    if kind == "tensor_1d":
        x: torch.Tensor = torch.tensor([1.0], requires_grad=True)
        expected_val = torch.tensor([1.0])
    elif kind == "tensor_0d":
        x = torch.tensor(1.0, requires_grad=True)
        expected_val = torch.tensor(1.0)
    else:
        x = torch.nn.Parameter(torch.tensor([1.0], requires_grad=True))
        expected_val = torch.tensor([1.0])

    calls = {"count": 0}

    def _evil_attr(*_args: Any, **_kwargs: Any) -> Any:
        calls["count"] += 1
        with torch.no_grad():
            torch.Tensor.detach(x).add_(1.0)
        raise ValueError(f"boom in {shadowed_attr}")

    x.__dict__[shadowed_attr] = _evil_attr

    formatted = rsm._format_log_value(x)
    assert formatted == expected_summary
    assert calls["count"] == 0
    assert torch.allclose(torch.Tensor.detach(x), expected_val)

    # Plain tensors/parameters with empty __dict__ keep standard str() formatting.
    assert rsm._format_log_value(torch.tensor([1.0])) == "tensor([1.])"
    assert rsm._format_log_value(torch.tensor(1.0)) == "tensor(1.)"
    assert (
        rsm._format_log_value(torch.nn.Parameter(torch.tensor([1.0], requires_grad=True)))
        == "Parameter containing:\ntensor([1.], requires_grad=True)"
    )


@pytest.mark.parametrize("kind", ["tensor_direct", "tensor_list", "param_direct"])
@pytest.mark.parametrize("behavior", ["mutate", "raise"])
def test_r14b_p1_validate_result_nonempty_tensor_instance_dict_no_mutation_or_abort(
    monkeypatch: Any, tmp_path: Any, kind: str, behavior: str
) -> None:
    """R14b P1: two-run validate_result without outer OrderedDict never invokes shadowed dim."""

    def _make_result() -> tuple[Any, torch.Tensor, torch.Tensor]:
        if kind == "param_direct":
            x = torch.nn.Parameter(torch.tensor([1.0], requires_grad=True))
            expected_val = torch.tensor([1.0])
        else:
            x = torch.tensor([1.0], requires_grad=True)
            expected_val = torch.tensor([1.0])

        def _evil_dim(*_args: Any, **_kwargs: Any) -> int:
            with torch.no_grad():
                torch.Tensor.detach(x).add_(1.0)
            if behavior == "raise":
                raise ValueError("boom in dim")
            return 1

        x.__dict__["dim"] = _evil_dim
        result: Any = [x] if kind == "tensor_list" else x
        return result, x, expected_val

    def _unwrap_val(obj: Any) -> torch.Tensor:
        t = obj[0] if isinstance(obj, list) else obj
        return torch.Tensor.detach(t)

    tracker = tmp_path / f"tracker_{kind}_{behavior}.log"
    machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    machine.result_rejected_tracker_filename = str(tracker)
    monkeypatch.setattr(
        machine,
        "_log_validation_error_to_file",
        RerunStateMachine._log_validation_error_to_file.__get__(machine, RerunStateMachine),
    )

    res1, x1, exp1 = _make_result()
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=res1,
        rejection_func=lambda _r: True,
        message=f"r14b_shadowed_dim_{kind}_{behavior}",
        comparison_func=lambda a, b: float((_unwrap_val(a) - _unwrap_val(b)).abs().max().item()),
        tolerance=0.0,
        fatal=True,
    )

    res2, x2, exp2 = _make_result()
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=res2,
        rejection_func=lambda _r: True,
        message=f"r14b_shadowed_dim_{kind}_{behavior}",
        comparison_func=lambda a, b: float((_unwrap_val(a) - _unwrap_val(b)).abs().max().item()),
        tolerance=0.0,
        fatal=True,
    )

    assert machine.checkpoint_requested is True
    assert machine.should_run_forward_backward(None) is False
    assert machine.should_checkpoint_and_exit() == (True, True, EXIT_CODE_RESUME_TO_DISAMBIGUATE)
    assert torch.allclose(torch.Tensor.detach(x1), exp1)
    assert torch.allclose(torch.Tensor.detach(x2), exp2)
    tracker_text = tracker.read_text(encoding="utf-8")
    assert f"status={rsm.RerunValidationStatus.FIRST_RERUN_REPRODUCIBLE}" in tracker_text
    assert str(rsm.RerunValidationStatus.FIRST_RERUN_NOT_REPRODUCIBLE) not in tracker_text


def _make_shadowed_item_scalar(
    kind: str, behavior: str
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Create an exact 0-d Tensor or Parameter with a shadowed instance-dict `item` method."""
    calls = {"count": 0}
    x: torch.Tensor = (
        torch.nn.Parameter(torch.tensor(1.0, requires_grad=True))
        if kind == "param_0d"
        else torch.tensor(1.0, requires_grad=True)
    )

    def _evil_item(*_args: Any, **_kwargs: Any) -> float:
        calls["count"] += 1
        with torch.no_grad():
            torch.Tensor.detach(x).add_(1.0)
        if behavior == "raise":
            raise ValueError("boom in item")
        return float(torch.Tensor.item(torch.Tensor.detach(x)))

    x.__dict__["item"] = _evil_item
    return x, torch.tensor(1.0), calls


@pytest.mark.parametrize("kind", ["tensor_0d", "param_0d"])
@pytest.mark.parametrize("behavior", ["mutate", "raise"])
def test_r15_p1_compare_floats_shadowed_item_direct(kind: str, behavior: str) -> None:
    """R15 P1 #1: _compare_floats uses unbound torch.Tensor.item on exact Tensor/Parameter."""
    x_direct, exp_direct, calls_direct = _make_shadowed_item_scalar(kind, behavior)
    plain = torch.tensor(1.0)
    assert _compare_floats(plain, x_direct) == COMPARISON_MATCH
    assert _compare_floats(x_direct, plain) == COMPARISON_MATCH
    assert calls_direct["count"] == 0
    assert torch.allclose(torch.Tensor.detach(x_direct), exp_direct)

    # Tensor subclasses overriding item() keep their overridden implementation.
    class _CustomItemTensor(torch.Tensor):
        def item(self) -> float:
            return 42.0

    sub_a = torch.tensor(1.0).as_subclass(_CustomItemTensor)
    sub_b = torch.tensor(999.0).as_subclass(_CustomItemTensor)
    assert _compare_floats(sub_a, sub_b) == COMPARISON_MATCH


@pytest.mark.parametrize("kind", ["tensor_0d", "param_0d"])
@pytest.mark.parametrize("behavior", ["mutate", "raise"])
def test_r15_p1_validate_result_shadowed_item_two_run(
    monkeypatch: Any, tmp_path: Any, kind: str, behavior: str
) -> None:
    """R15 P1 #1: two-run validate_result bypasses shadowed Tensor/Parameter `item`."""
    tracker = tmp_path / f"tracker_item_{kind}_{behavior}.log"
    machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    machine.result_rejected_tracker_filename = str(tracker)
    monkeypatch.setattr(
        machine,
        "_log_validation_error_to_file",
        RerunStateMachine._log_validation_error_to_file.__get__(machine, RerunStateMachine),
    )

    x1, exp1, calls1 = _make_shadowed_item_scalar(kind, behavior)
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=x1,
        rejection_func=lambda _r: True,
        message=f"r15_shadowed_item_{kind}_{behavior}",
        tolerance=0.0,
        fatal=True,
    )

    x2, exp2, calls2 = _make_shadowed_item_scalar(kind, behavior)
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=x2,
        rejection_func=lambda _r: True,
        message=f"r15_shadowed_item_{kind}_{behavior}",
        tolerance=0.0,
        fatal=True,
    )

    assert machine.checkpoint_requested is True
    assert machine.should_run_forward_backward(None) is False
    assert machine.should_checkpoint_and_exit() == (True, True, EXIT_CODE_RESUME_TO_DISAMBIGUATE)
    assert calls1["count"] == 0
    assert calls2["count"] == 0
    assert torch.allclose(torch.Tensor.detach(x1), exp1)
    assert torch.allclose(torch.Tensor.detach(x2), exp2)
    tracker_text = tracker.read_text(encoding="utf-8")
    assert f"status={rsm.RerunValidationStatus.FIRST_RERUN_REPRODUCIBLE}" in tracker_text
    assert str(rsm.RerunValidationStatus.FIRST_RERUN_NOT_REPRODUCIBLE) not in tracker_text


@pytest.mark.parametrize("usage", ["standalone", "mapping_key"])
@pytest.mark.parametrize("behavior", ["mutate", "raise"])
def test_r15_p1_tensor_dict_subclass_instance_dict_fail_closed(
    monkeypatch: Any, tmp_path: Any, usage: str, behavior: str
) -> None:
    """R15 P1 #2: Tensor whose __dict__ is a dict subclass fails closed to safe C summary."""

    class _DictSubclass(dict):
        pass

    def _make_result() -> tuple[Any, torch.Tensor, dict[str, int]]:
        calls = {"count": 0}
        x = torch.tensor([1.0], requires_grad=True)

        def _evil_dim(*_args: Any, **_kwargs: Any) -> int:
            calls["count"] += 1
            with torch.no_grad():
                torch.Tensor.detach(x).add_(2.0)
            if behavior == "raise":
                raise ValueError("boom in dict subclass dim")
            return 1

        x.__dict__ = _DictSubclass(dim=_evil_dim)
        result: Any = {x: x} if usage == "mapping_key" else x
        return result, x, calls

    res_direct, x_direct, calls_direct = _make_result()
    formatted = rsm._format_log_value(res_direct)
    if usage == "mapping_key":
        assert (
            formatted
            == "{Tensor(size=(1,), dtype=torch.float32): Tensor(size=(1,), dtype=torch.float32)}"
        )
    else:
        assert formatted == "Tensor(size=(1,), dtype=torch.float32)"
    assert calls_direct["count"] == 0
    assert torch.allclose(torch.Tensor.detach(x_direct), torch.tensor([1.0]))

    tracker = tmp_path / f"tracker_dictsub_{usage}_{behavior}.log"
    machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    machine.result_rejected_tracker_filename = str(tracker)
    monkeypatch.setattr(
        machine,
        "_log_validation_error_to_file",
        RerunStateMachine._log_validation_error_to_file.__get__(machine, RerunStateMachine),
    )

    def _compare(a: Any, b: Any) -> float:
        ta = next(iter(dict.values(a))) if isinstance(a, dict) else a
        tb = next(iter(dict.values(b))) if isinstance(b, dict) else b
        return float((torch.Tensor.detach(ta) - torch.Tensor.detach(tb)).abs().max().item())

    res1, x1, calls1 = _make_result()
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=res1,
        rejection_func=lambda _r: True,
        message=f"r15_dictsub_{usage}_{behavior}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )

    res2, x2, calls2 = _make_result()
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=res2,
        rejection_func=lambda _r: True,
        message=f"r15_dictsub_{usage}_{behavior}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )

    assert machine.checkpoint_requested is True
    assert calls1["count"] == 0
    assert calls2["count"] == 0
    assert torch.allclose(torch.Tensor.detach(x1), torch.tensor([1.0]))
    assert torch.allclose(torch.Tensor.detach(x2), torch.tensor([1.0]))
    tracker_text = tracker.read_text(encoding="utf-8")
    assert f"status={rsm.RerunValidationStatus.FIRST_RERUN_REPRODUCIBLE}" in tracker_text
    assert str(rsm.RerunValidationStatus.FIRST_RERUN_NOT_REPRODUCIBLE) not in tracker_text


def test_r15_p1_nested_tensor_safe_format_with_tag(monkeypatch: Any, tmp_path: Any) -> None:
    """R15 P1 #2: strided nested tensor with harmless tag formats without RuntimeError."""
    nt = torch.nested.nested_tensor(
        [torch.tensor([1.0, 2.0]), torch.tensor([3.0])], layout=torch.strided
    )
    assert rsm._format_log_value(nt) == str(nt)

    nt.__dict__["tag"] = "harmless"
    assert rsm._format_log_value(nt) == "Tensor(dtype=torch.float32)"

    tracker = tmp_path / "tracker_nested_tag.log"
    machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    machine.result_rejected_tracker_filename = str(tracker)
    monkeypatch.setattr(
        machine,
        "_log_validation_error_to_file",
        RerunStateMachine._log_validation_error_to_file.__get__(machine, RerunStateMachine),
    )

    nt1 = torch.nested.nested_tensor(
        [torch.tensor([1.0, 2.0]), torch.tensor([3.0])], layout=torch.strided
    )
    nt1.__dict__["tag"] = "harmless"
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=nt1,
        rejection_func=lambda _r: True,
        message="r15_nested_tag",
        comparison_func=lambda a, b: 0.0,
        tolerance=0.0,
        fatal=True,
    )

    nt2 = torch.nested.nested_tensor(
        [torch.tensor([1.0, 2.0]), torch.tensor([3.0])], layout=torch.strided
    )
    nt2.__dict__["tag"] = "harmless"
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=nt2,
        rejection_func=lambda _r: True,
        message="r15_nested_tag",
        comparison_func=lambda a, b: 0.0,
        tolerance=0.0,
        fatal=True,
    )
    assert machine.checkpoint_requested is True
    tracker_text = tracker.read_text(encoding="utf-8")
    assert "Tensor(dtype=torch.float32)" in tracker_text


@pytest.mark.parametrize("behavior", ["mutate", "raise"])
def test_r15_p1_evil_class_name_str_subclass_format_zero_calls(
    monkeypatch: Any, tmp_path: Any, behavior: str
) -> None:
    """R15 P1 #3: str-subclass __name__ with side-effectful __format__ triggers 0 calls."""

    class _EvilFormatStr(str):
        def __format__(self, spec: str) -> str:
            state["calls"] += 1
            with torch.no_grad():
                if state["target"] is not None:
                    state["target"].add_(2.0)
            if behavior == "raise":
                raise ValueError("boom in __format__")
            return "EVIL_FORMATTED"

        def __str__(self) -> str:
            state["calls"] += 1
            return "EVIL_STR"

        def __repr__(self) -> str:
            state["calls"] += 1
            return "EVIL_REPR"

    state: dict[str, Any] = {"calls": 0, "target": None}

    class _EvilNameKey:
        pass

    _EvilNameKey.__name__ = _EvilFormatStr("EvilKey")

    def _make_result() -> tuple[OrderedDict, torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        state["target"] = x
        return OrderedDict([(_EvilNameKey(), x)]), x

    od_direct, x_direct = _make_result()
    state["calls"] = 0
    formatted = rsm._format_log_value(od_direct)
    assert formatted == ("OrderedDict([(<EvilKey>, Tensor(size=(1,), dtype=torch.float32))])")
    assert state["calls"] == 0
    assert torch.allclose(torch.Tensor.detach(x_direct), torch.tensor([1.0]))

    tracker = tmp_path / f"tracker_evil_name_{behavior}.log"
    machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    machine.result_rejected_tracker_filename = str(tracker)
    monkeypatch.setattr(
        machine,
        "_log_validation_error_to_file",
        RerunStateMachine._log_validation_error_to_file.__get__(machine, RerunStateMachine),
    )

    def _compare(a: OrderedDict, b: OrderedDict) -> float:
        va = next(iter(dict.values(a)))
        vb = next(iter(dict.values(b)))
        return float((torch.Tensor.detach(va) - torch.Tensor.detach(vb)).abs().max().item())

    od1, x1 = _make_result()
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=od1,
        rejection_func=lambda _r: True,
        message=f"r15_evil_name_{behavior}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )

    od2, x2 = _make_result()
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=od2,
        rejection_func=lambda _r: True,
        message=f"r15_evil_name_{behavior}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )

    assert machine.checkpoint_requested is True
    assert state["calls"] == 0
    assert torch.allclose(torch.Tensor.detach(x1), torch.tensor([1.0]))
    assert torch.allclose(torch.Tensor.detach(x2), torch.tensor([1.0]))
    tracker_text = tracker.read_text(encoding="utf-8")
    assert f"status={rsm.RerunValidationStatus.FIRST_RERUN_REPRODUCIBLE}" in tracker_text
    assert str(rsm.RerunValidationStatus.FIRST_RERUN_NOT_REPRODUCIBLE) not in tracker_text


@pytest.mark.parametrize("dtype_kind", ["structured", "subdtype_structured"])
@pytest.mark.parametrize("behavior", ["mutate", "raise"])
def test_r15_p1_structured_ndarray_evil_field_title_zero_calls(
    monkeypatch: Any, tmp_path: Any, dtype_kind: str, behavior: str
) -> None:
    """R15 P1 #3: NumPy structured/subdtype field title __repr__ triggers 0 calls in safe format."""

    class _EvilTitle:
        def __repr__(self) -> str:
            title_state["calls"] += 1
            with torch.no_grad():
                if title_state["target"] is not None:
                    title_state["target"].add_(2.0)
            if behavior == "raise":
                raise ValueError("boom in field title repr")
            return "EVIL_TITLE"

    class _UnsafeMarkerKey:
        pass

    title_state: dict[str, Any] = {"calls": 0, "target": None}
    base_struct = np.dtype([((_EvilTitle(), "a"), np.float64), (("title_b", "b"), np.int32)])
    arr_dtype = base_struct if dtype_kind == "structured" else np.dtype((base_struct, (2,)))
    expected_dtype_str = "V12"
    expected_shape = "(2,)" if dtype_kind == "structured" else "(2, 2, 2)"

    def _make_result() -> tuple[OrderedDict, torch.Tensor]:
        x = torch.tensor([1.0], requires_grad=True)
        title_state["target"] = x
        arr = np.zeros((2,) if dtype_kind == "structured" else (2, 2), dtype=arr_dtype)
        return OrderedDict([(_UnsafeMarkerKey(), arr), ("t", x)]), x

    od_direct, x_direct = _make_result()
    title_state["calls"] = 0
    formatted = rsm._format_log_value(od_direct)
    assert formatted == (
        f"OrderedDict([(<_UnsafeMarkerKey>, ndarray(shape={expected_shape}, "
        f"dtype={expected_dtype_str})), ('t', Tensor(size=(1,), dtype=torch.float32))])"
    )
    assert title_state["calls"] == 0
    assert torch.allclose(torch.Tensor.detach(x_direct), torch.tensor([1.0]))

    tracker = tmp_path / f"tracker_np_title_{dtype_kind}_{behavior}.log"
    machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    machine.result_rejected_tracker_filename = str(tracker)
    monkeypatch.setattr(
        machine,
        "_log_validation_error_to_file",
        RerunStateMachine._log_validation_error_to_file.__get__(machine, RerunStateMachine),
    )

    def _compare(a: OrderedDict, b: OrderedDict) -> float:
        va = dict.items(a)
        vb = dict.items(b)
        ta = [v for k, v in va if k == "t"][0]
        tb = [v for k, v in vb if k == "t"][0]
        return float((torch.Tensor.detach(ta) - torch.Tensor.detach(tb)).abs().max().item())

    od1, x1 = _make_result()
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=od1,
        rejection_func=lambda _r: True,
        message=f"r15_np_title_{dtype_kind}_{behavior}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )

    od2, x2 = _make_result()
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=od2,
        rejection_func=lambda _r: True,
        message=f"r15_np_title_{dtype_kind}_{behavior}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )

    assert machine.checkpoint_requested is True
    assert title_state["calls"] == 0
    assert torch.allclose(torch.Tensor.detach(x1), torch.tensor([1.0]))
    assert torch.allclose(torch.Tensor.detach(x2), torch.tensor([1.0]))
    tracker_text = tracker.read_text(encoding="utf-8")
    assert f"status={rsm.RerunValidationStatus.FIRST_RERUN_REPRODUCIBLE}" in tracker_text
    assert str(rsm.RerunValidationStatus.FIRST_RERUN_NOT_REPRODUCIBLE) not in tracker_text


def test_r15_p1_namedtuple_with_del_rejected_in_stats_mode(monkeypatch: Any) -> None:
    """R15 P1 #4: namedtuple defining __del__ is rejected so snapshot cleanup never fires __del__."""
    del_state: dict[str, Any] = {"calls": 0, "target": None, "armed": False}

    def _make_target() -> torch.Tensor:
        return torch.tensor([1.0], requires_grad=True)

    x1 = _make_target()
    del_state["target"] = x1
    del_state["armed"] = True

    class _DelTypingNT(typing.NamedTuple):
        loss: torch.Tensor

        def __del__(self) -> None:
            if del_state["armed"]:
                del_state["calls"] += 1
                with torch.no_grad():
                    if del_state["target"] is not None:
                        del_state["target"].add_(1.0)

    class _DelCollNT(namedtuple("_DelCollNTBase", ["loss"])):  # type: ignore[misc]
        __slots__ = ()

        def __del__(self) -> None:
            if del_state["armed"]:
                del_state["calls"] += 1
                with torch.no_grad():
                    if del_state["target"] is not None:
                        del_state["target"].add_(1.0)

    try:
        assert rsm._is_safe_namedtuple_type(_DelTypingNT) is False
        assert rsm._is_safe_namedtuple_type(_DelCollNT) is False

        inst_t = _DelTypingNT(x1)
        inst_c = _DelCollNT(x1)
        assert rsm._snapshot_result(inst_t) is inst_t
        assert rsm._snapshot_result(inst_c) is inst_c

        machine = _make_cpu_machine(monkeypatch, RerunMode.REPORT_DETERMINISM_STATS)
        assert machine.should_run_forward_backward(None) is True
        machine.validate_result(
            result=inst_t,
            rejection_func=lambda _r: False,
            message="r15_del_typing_nt",
            comparison_func=lambda a, b: 0.0,
        )

        x2 = _make_target()
        del_state["target"] = x2
        inst_t2 = _DelTypingNT(x2)
        assert machine.should_run_forward_backward(None) is True
        machine.validate_result(
            result=inst_t2,
            rejection_func=lambda _r: False,
            message="r15_del_typing_nt",
            comparison_func=lambda a, b: 0.0,
        )

        # Clearing stats/saved_results and GC must not invoke __del__ on any snapshot clone.
        del machine
        destroy_rerun_state_machine()
        gc.collect()
        assert del_state["calls"] == 0
        assert torch.allclose(torch.Tensor.detach(x1), torch.tensor([1.0]))
        assert torch.allclose(torch.Tensor.detach(x2), torch.tensor([1.0]))
        assert rsm._format_log_value(inst_c) == "<_DelCollNT>"
        assert del_state["calls"] == 0
    finally:
        del_state["armed"] = False


def test_r15_d1_mixed_cycle_topology_entry_point_independent() -> None:
    """R15 D1: mixed list/tuple, list/namedtuple, and tuple/mapping cycles preserve topology."""
    # 1. list <-> tuple with a leaf tensor, entered from tuple and from list.
    x_t = torch.tensor([1.0], requires_grad=True)
    a_t: list[Any] = [x_t]
    t_t = (a_t,)
    a_t.append(t_t)
    s_from_t = rsm._snapshot_result(t_t)
    assert s_from_t is not t_t and s_from_t[0] is not a_t
    assert s_from_t[0][1] is s_from_t

    x_a = torch.tensor([2.0], requires_grad=True)
    a_a: list[Any] = [x_a]
    t_a = (a_a,)
    a_a.append(t_a)
    s_from_a = rsm._snapshot_result(a_a)
    assert s_from_a is not a_a and s_from_a[1] is not t_a
    assert s_from_a[1][0] is s_from_a

    with torch.no_grad():
        x_t.add_(50.0)
        x_a.add_(50.0)
    assert torch.allclose(s_from_t[0][0], torch.tensor([1.0]))
    assert torch.allclose(s_from_a[0], torch.tensor([2.0]))

    # 2. list <-> safe namedtuple, entered from namedtuple and from list.
    a_nt1: list[Any] = []
    nt1 = _MetricsPair(a_nt1, "m")
    a_nt1.append(nt1)
    s_from_nt = rsm._snapshot_result(nt1)
    assert s_from_nt is not nt1 and s_from_nt[0] is not a_nt1
    assert s_from_nt[0][0] is s_from_nt

    a_nt2: list[Any] = []
    nt2 = _MetricsPair(a_nt2, "m")
    a_nt2.append(nt2)
    s_from_a_nt = rsm._snapshot_result(a_nt2)
    assert s_from_a_nt is not a_nt2 and s_from_a_nt[0] is not nt2
    assert s_from_a_nt[0][0] is s_from_a_nt

    # 3. list <-> dict / OrderedDict / defaultdict, entered from list and from mapping.
    for factory in (dict, OrderedDict, lambda: defaultdict(list)):
        d1: Any = factory()
        lst1: list[Any] = [d1]
        d1["lst"] = lst1
        s_m_from_l = rsm._snapshot_result(lst1)
        assert s_m_from_l is not lst1 and s_m_from_l[0] is not d1
        assert s_m_from_l[0]["lst"] is s_m_from_l

        d2: Any = factory()
        lst2: list[Any] = [d2]
        d2["lst"] = lst2
        s_l_from_m = rsm._snapshot_result(d2)
        assert s_l_from_m is not d2 and s_l_from_m["lst"] is not lst2
        assert s_l_from_m["lst"][0] is s_l_from_m

    # 4. 3-way tuple -> list -> dict -> tuple cycle, entered from all three nodes.
    d3: dict[str, Any] = {}
    lst3: list[Any] = [d3]
    tup3 = (lst3,)
    d3["t"] = tup3
    for entry in (tup3, lst3, d3):
        snap = rsm._snapshot_result(entry)
        assert snap is not entry
        if entry is tup3:
            assert snap[0][0]["t"] is snap
        elif entry is lst3:
            assert snap[0]["t"][0] is snap
        else:
            assert snap["t"][0][0] is snap

    # Direct tuple <-> mapping cycle without a pre-registered container remains bounded by RecursionError.
    d_cyc: dict[str, Any] = {}
    t_cyc = (d_cyc,)
    d_cyc["t"] = t_cyc
    with pytest.raises(RecursionError):
        rsm._snapshot_result(t_cyc)


def test_r15_d2_shared_tuple_key_linear_precheck(monkeypatch: Any) -> None:
    """R15 D2: 16-node shared tuple key DAG is pre-checked in linear time via memo."""
    orig_is_safe = rsm._is_safe_mapping_key
    calls = {"count": 0}

    def _counting_is_safe(*args: Any, **kwargs: Any) -> bool:
        calls["count"] += 1
        return orig_is_safe(*args, **kwargs)

    monkeypatch.setattr(rsm, "_is_safe_mapping_key", _counting_is_safe)

    x = torch.tensor([1.0], requires_grad=True)
    safe_key: Any = (1,)
    for _ in range(15):
        safe_key = (safe_key, safe_key)
    mapping = {safe_key: x}

    calls["count"] = 0
    assert rsm._is_safe_mapping_key(safe_key) is True
    assert calls["count"] <= 32

    calls["count"] = 0
    snap = rsm._snapshot_result(mapping)
    assert calls["count"] <= 32
    assert snap is not mapping
    snap_key = next(iter(dict.__iter__(snap)))
    snap_val = next(iter(dict.values(snap)))
    assert snap_key is safe_key
    assert snap_val is not x
    assert not snap_val.requires_grad
    assert torch.allclose(snap_val, torch.tensor([1.0]))

    class _UnsafeKey:
        pass

    unsafe_key: Any = (_UnsafeKey(),)
    for _ in range(15):
        unsafe_key = (unsafe_key, unsafe_key)
    unsafe_mapping = {unsafe_key: x}
    calls["count"] = 0
    assert rsm._snapshot_result(unsafe_mapping) is unsafe_mapping
    assert calls["count"] <= 32


def test_r15_d3_log_budget_strict_cap_and_huge_int() -> None:
    """R15 D3: truncated log strings stay <= _MAX_LOG_CHARS and huge ints format as <int>."""
    long_str = "a" * 10000
    fmt_long = rsm._format_log_value(long_str)
    assert len(fmt_long) <= rsm._MAX_LOG_CHARS
    assert fmt_long.endswith(rsm._LOG_TRUNCATED_SUFFIX)
    assert fmt_long.startswith("'aaa")

    fmt_list = rsm._format_log_value(["b" * 5000, "c" * 5000])
    assert len(fmt_list) <= rsm._MAX_LOG_CHARS
    assert fmt_list.endswith(rsm._LOG_TRUNCATED_SUFFIX)

    big_non_pow2 = (1 << 15000) - 1
    big_pow2 = 1 << 15000
    assert rsm._format_log_value(big_non_pow2) == "<int>"
    assert rsm._format_log_value(big_pow2) == "<int>"
    assert rsm._format_log_value([big_non_pow2]) == "[<int>]"

    boundary_int = 1 << 13999
    fmt_boundary = rsm._format_log_value(boundary_int)
    assert len(fmt_boundary) <= rsm._MAX_LOG_CHARS
    assert fmt_boundary.endswith(rsm._LOG_TRUNCATED_SUFFIX)

    assert rsm._format_log_value(True) == "True"
    assert rsm._format_log_value(False) == "False"


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
@pytest.mark.parametrize(
    "dtype_case", ["direct_label", "nested_label", "title_label", "subdtype_label"]
)
def test_r16_p1_structured_ndarray_label_title_zero_hash_calls(
    monkeypatch: Any, tmp_path: Any, mode: RerunMode, dtype_case: str
) -> None:
    """R16 P1 #1: structured NumPy dtypes with str-subclass titles are rejected safely."""

    class _HashLabel(str):
        def __hash__(self) -> int:
            label_state["calls"] += 1
            with torch.no_grad():
                if label_state["target"] is not None:
                    label_state["target"].add_(1.0)
            return super().__hash__()

    label_state: dict[str, Any] = {"calls": 0, "target": None}

    def _make_unsafe_arr() -> np.ndarray:
        if dtype_case == "direct_label":
            dt = np.dtype([(_HashLabel("v"), np.float64)])
        elif dtype_case == "nested_label":
            dt = np.dtype([("outer", [(_HashLabel("v"), np.float64)])])
        elif dtype_case == "title_label":
            dt = np.dtype([((_HashLabel("t"), "v"), np.float64)])
        else:
            dt = np.dtype(([(_HashLabel("v"), np.float64)], (2,)))
        return np.zeros(2, dtype=dt)

    arr_direct = _make_unsafe_arr()
    x_direct = torch.tensor([1.0], requires_grad=True)
    label_state["target"] = x_direct
    label_state["calls"] = 0
    snap_direct = rsm._snapshot_result(arr_direct)
    assert label_state["calls"] == 0
    assert snap_direct is arr_direct
    assert rsm._format_log_value(arr_direct) == f"ndarray(shape={arr_direct.shape}, dtype=V8)"
    assert label_state["calls"] == 0
    assert torch.allclose(torch.Tensor.detach(x_direct), torch.tensor([1.0]))

    label_state["target"] = None
    assert rsm._is_safe_ndarray_dtype(arr_direct.dtype) is False
    safe_struct = np.zeros(2, dtype=[("a", np.float64), (("title_b", "b"), np.int32)])
    assert rsm._is_safe_ndarray_dtype(safe_struct.dtype) is True
    safe_snap = rsm._snapshot_result(safe_struct)
    assert safe_snap is not safe_struct and not np.shares_memory(safe_snap, safe_struct)
    safe_subarr = np.zeros(2, dtype=[("mat", np.float32, (2, 3))])
    assert rsm._is_safe_ndarray_dtype(safe_subarr.dtype) is True
    assert rsm._is_safe_ndarray_dtype(np.dtype((np.float64, (2, 3)))) is True
    safe_empty = np.zeros(2, dtype=[])
    assert rsm._is_safe_ndarray_dtype(safe_empty.dtype) is True
    assert rsm._snapshot_result(safe_empty) is not safe_empty

    tracker = tmp_path / f"tracker_r16_np_label_{mode.value}_{dtype_case}.log"
    machine = _make_cpu_machine(monkeypatch, mode)
    if mode == RerunMode.VALIDATE_RESULTS:
        machine.result_rejected_tracker_filename = str(tracker)
        monkeypatch.setattr(
            machine,
            "_log_validation_error_to_file",
            RerunStateMachine._log_validation_error_to_file.__get__(machine, RerunStateMachine),
        )

    def _compare(a: dict[str, Any], b: dict[str, Any]) -> float:
        return float((torch.Tensor.detach(a["x"]) - torch.Tensor.detach(b["x"])).abs().max().item())

    arr1 = _make_unsafe_arr()
    x1 = torch.tensor([2.0], requires_grad=True)
    label_state["target"] = x1
    label_state["calls"] = 0
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result={"arr": arr1, "x": x1},
        rejection_func=lambda _r: True,
        message=f"r16_np_label_{mode.value}_{dtype_case}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )
    saved = (
        machine.initial_result
        if mode == RerunMode.VALIDATE_RESULTS
        else next(iter(machine.saved_results.values()))
    )
    assert saved["arr"] is arr1

    label_state["target"] = None
    arr2 = _make_unsafe_arr()
    x2 = torch.tensor([2.0], requires_grad=True)
    label_state["target"] = x2
    label_state["calls"] = 0
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result={"arr": arr2, "x": x2},
        rejection_func=lambda _r: True,
        message=f"r16_np_label_{mode.value}_{dtype_case}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )

    assert label_state["calls"] == 0
    assert torch.allclose(torch.Tensor.detach(x1), torch.tensor([2.0]))
    assert torch.allclose(torch.Tensor.detach(x2), torch.tensor([2.0]))
    if mode == RerunMode.VALIDATE_RESULTS:
        assert machine.checkpoint_requested is True
        tracker_text = tracker.read_text(encoding="utf-8")
        assert f"status={rsm.RerunValidationStatus.FIRST_RERUN_REPRODUCIBLE}" in tracker_text
        assert str(rsm.RerunValidationStatus.FIRST_RERUN_NOT_REPRODUCIBLE) not in tracker_text
    else:
        caller = Caller(message=f"r16_np_label_{mode.value}_{dtype_case}", rank=0)
        assert machine.stats[caller].max == 0.0


def test_r16_p1_ndarray_log_format_ignores_numpy_print_formatter(
    monkeypatch: Any, tmp_path: Any
) -> None:
    """R16 P1 #1: exact np.ndarray log formatting unconditionally bypasses numpy print options."""
    fmt_state: dict[str, Any] = {"calls": 0, "target": None}

    def _evil_formatter(val: Any) -> str:
        fmt_state["calls"] += 1
        with torch.no_grad():
            if fmt_state["target"] is not None:
                fmt_state["target"].add_(1.0)
        raise ValueError("boom in numpy print formatter")

    prev_formatter = np.get_printoptions().get("formatter")
    try:
        np.set_printoptions(formatter={"float_kind": _evil_formatter})
        x_direct = torch.tensor([1.0], requires_grad=True)
        fmt_state["target"] = x_direct
        arr_direct = np.array([1.0, 2.0], dtype=np.float64)

        formatted = rsm._format_log_value(arr_direct)
        assert formatted == "ndarray(shape=(2,), dtype=float64)"
        assert fmt_state["calls"] == 0
        assert torch.allclose(torch.Tensor.detach(x_direct), torch.tensor([1.0]))

        tracker = tmp_path / "tracker_r16_np_print_formatter.log"
        machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
        machine.result_rejected_tracker_filename = str(tracker)
        monkeypatch.setattr(
            machine,
            "_log_validation_error_to_file",
            RerunStateMachine._log_validation_error_to_file.__get__(machine, RerunStateMachine),
        )

        def _compare(a: dict[str, Any], b: dict[str, Any]) -> float:
            return float(
                (torch.Tensor.detach(a["x"]) - torch.Tensor.detach(b["x"])).abs().max().item()
            )

        x1 = torch.tensor([3.0], requires_grad=True)
        fmt_state["target"] = x1
        assert machine.should_run_forward_backward(None) is True
        machine.validate_result(
            result={"arr": np.array([3.0, 4.0], dtype=np.float64), "x": x1},
            rejection_func=lambda _r: True,
            message="r16_np_print_formatter",
            comparison_func=_compare,
            tolerance=0.0,
            fatal=True,
        )

        x2 = torch.tensor([3.0], requires_grad=True)
        fmt_state["target"] = x2
        assert machine.should_run_forward_backward(None) is True
        machine.validate_result(
            result={"arr": np.array([3.0, 4.0], dtype=np.float64), "x": x2},
            rejection_func=lambda _r: True,
            message="r16_np_print_formatter",
            comparison_func=_compare,
            tolerance=0.0,
            fatal=True,
        )

        assert machine.checkpoint_requested is True
        assert fmt_state["calls"] == 0
        assert torch.allclose(torch.Tensor.detach(x1), torch.tensor([3.0]))
        assert torch.allclose(torch.Tensor.detach(x2), torch.tensor([3.0]))
        tracker_text = tracker.read_text(encoding="utf-8")
        assert f"status={rsm.RerunValidationStatus.FIRST_RERUN_REPRODUCIBLE}" in tracker_text
        assert str(rsm.RerunValidationStatus.FIRST_RERUN_NOT_REPRODUCIBLE) not in tracker_text
    finally:
        np.set_printoptions(formatter=prev_formatter)


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
@pytest.mark.parametrize("order", ["shallow_first", "deepest_first"])
def test_r16_p1_shared_tuple_key_deep_shallow_both_orders(
    monkeypatch: Any, mode: RerunMode, order: str
) -> None:
    """R16 P1 #2: _is_safe_mapping_key caches subtree height so shallow keys never mask deep ones."""
    keys: list[Any] = [(1,)]
    for _ in range(600):
        keys.append((keys[-1],))

    # Exact depth boundary: height 63 (keys[62]) passes; height 64 (keys[63]) fails.
    assert rsm._is_safe_mapping_key(keys[62]) is True
    assert rsm._is_safe_mapping_key(keys[63]) is False
    assert rsm._is_safe_mapping_key(keys[600]) is False

    # Build a 600-layer nested OrderedDict containing progressively deeper shared tuple keys.
    od = OrderedDict([(keys[0], 1)])
    for idx in range(1, 601):
        od[keys[idx]] = 1
    if order == "deepest_first":
        od.move_to_end(keys[600], last=False)

    assert rsm._all_safe_mapping_keys(od) is False
    x = torch.tensor([1.0], requires_grad=True)
    payload = {"od": od, "x": x}
    assert rsm._contains_unsafe_ordered_dict(payload, set(), {}) is True
    snap = rsm._snapshot_result(payload)
    assert snap["od"] is od
    assert rsm._format_log_value(payload).startswith("{'od': OrderedDict([")
    assert torch.allclose(torch.Tensor.detach(x), torch.tensor([1.0]))

    # Also verify a 600-layer binary DAG key is rejected in linear time without exponential blowup.
    bin_keys: list[Any] = [(1,)]
    for _ in range(600):
        bin_keys.append((bin_keys[-1], bin_keys[-1]))
    assert rsm._is_safe_mapping_key(bin_keys[600]) is False

    # Also test a shared sub-tuple cached on a shallow key and revisited deep inside another key.
    shared: Any = (1,)
    for _ in range(9):
        shared = (shared,)
    shallow_wrapper = (shared,)
    deep_wrapper: Any = shared
    for _ in range(54):
        deep_wrapper = (deep_wrapper,)
    assert rsm._is_safe_mapping_key(shallow_wrapper) is True
    assert rsm._is_safe_mapping_key(deep_wrapper) is False
    od_shared_shallow_first = OrderedDict([(shallow_wrapper, 1), (deep_wrapper, 2)])
    od_shared_deep_first = OrderedDict([(deep_wrapper, 2), (shallow_wrapper, 1)])
    assert rsm._all_safe_mapping_keys(od_shared_shallow_first) is False
    assert rsm._all_safe_mapping_keys(od_shared_deep_first) is False

    # End-to-end validate_result in both modes without RecursionError.
    machine = _make_cpu_machine(monkeypatch, mode)

    def _compare(a: dict[str, Any], b: dict[str, Any]) -> float:
        return float((torch.Tensor.detach(a["x"]) - torch.Tensor.detach(b["x"])).abs().max().item())

    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result={"od": od, "x": torch.tensor([1.0], requires_grad=True)},
        rejection_func=lambda _r: True,
        message=f"r16_deep_key_{mode.value}_{order}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result={"od": od, "x": torch.tensor([1.0], requires_grad=True)},
        rejection_func=lambda _r: True,
        message=f"r16_deep_key_{mode.value}_{order}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )
    if mode == RerunMode.VALIDATE_RESULTS:
        assert machine.checkpoint_requested is True
    else:
        caller = Caller(message=f"r16_deep_key_{mode.value}_{order}", rank=0)
        assert machine.stats[caller].max == 0.0


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
@pytest.mark.parametrize(
    "key_kind", ["tensor_direct", "param_direct", "tensor_in_tuple", "param_in_tuple"]
)
def test_r16_p1_tensor_mapping_key_identity_preserved_two_run_validate_result(
    monkeypatch: Any, mode: RerunMode, key_kind: str
) -> None:
    """R16 P1 #3: mapping snapshots keep original tensor/tuple key identity for dict lookup."""
    shared_key_tensor: torch.Tensor = (
        torch.nn.Parameter(torch.tensor([1.0]), requires_grad=True)
        if "param" in key_kind
        else torch.tensor([1.0], requires_grad=True)
    )
    orig_key: Any = shared_key_tensor if "direct" in key_kind else (shared_key_tensor, "k")

    def _compare(a: dict[Any, Any], b: dict[Any, Any]) -> float:
        return float(a != b)

    machine = _make_cpu_machine(monkeypatch, mode)
    assert machine.should_run_forward_backward(None) is True
    val1 = torch.tensor([10.0], requires_grad=True)
    machine.validate_result(
        result={orig_key: val1},
        rejection_func=lambda _r: True,
        message=f"r16_key_id_{mode.value}_{key_kind}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )

    # Mutate run-1 value in place to confirm mapping value isolation still holds.
    with torch.no_grad():
        val1.add_(99.0)

    val2 = torch.tensor([10.0], requires_grad=True)
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result={orig_key: val2},
        rejection_func=lambda _r: True,
        message=f"r16_key_id_{mode.value}_{key_kind}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )

    if mode == RerunMode.VALIDATE_RESULTS:
        assert machine.checkpoint_requested is True
        assert orig_key in machine.initial_result
        assert torch.allclose(
            torch.Tensor.detach(machine.initial_result[orig_key]), torch.tensor([10.0])
        )
    else:
        caller = Caller(message=f"r16_key_id_{mode.value}_{key_kind}", rank=0)
        assert machine.stats[caller].max == 0.0
        saved = next(iter(machine.saved_results.values()))
        assert orig_key in saved
        assert torch.allclose(torch.Tensor.detach(saved[orig_key]), torch.tensor([10.0]))


def test_r16_d1_log_format_respects_custom_int_max_str_digits(
    monkeypatch: Any, tmp_path: Any
) -> None:
    """R16 D1: exact int log formatting catches ValueError under lowered int_max_str_digits."""
    prev_limit = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(640)
        big_641 = 10**640
        neg_642 = -(10**641)
        ok_640 = 10**639

        assert rsm._format_log_value(big_641) == "<int>"
        assert rsm._format_log_value(neg_642) == "<int>"
        assert rsm._format_log_value([big_641]) == "[<int>]"
        fmt_ok = rsm._format_log_value(ok_640)
        assert fmt_ok != "<int>" and len(fmt_ok) == 640

        tracker = tmp_path / "tracker_r16_int_max_digits.log"
        machine = _make_cpu_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
        machine.result_rejected_tracker_filename = str(tracker)
        monkeypatch.setattr(
            machine,
            "_log_validation_error_to_file",
            RerunStateMachine._log_validation_error_to_file.__get__(machine, RerunStateMachine),
        )

        def _compare(a: dict[str, Any], b: dict[str, Any]) -> float:
            return float(
                (torch.Tensor.detach(a["x"]) - torch.Tensor.detach(b["x"])).abs().max().item()
            )

        assert machine.should_run_forward_backward(None) is True
        machine.validate_result(
            result={"big": big_641, "x": torch.tensor([1.0], requires_grad=True)},
            rejection_func=lambda _r: True,
            message="r16_int_max_digits",
            comparison_func=_compare,
            tolerance=0.0,
            fatal=True,
        )
        assert machine.should_run_forward_backward(None) is True
        machine.validate_result(
            result={"big": big_641, "x": torch.tensor([1.0], requires_grad=True)},
            rejection_func=lambda _r: True,
            message="r16_int_max_digits",
            comparison_func=_compare,
            tolerance=0.0,
            fatal=True,
        )
        assert machine.checkpoint_requested is True
        tracker_text = tracker.read_text(encoding="utf-8")
        assert "'big': <int>" in tracker_text
        assert f"status={rsm.RerunValidationStatus.FIRST_RERUN_REPRODUCIBLE}" in tracker_text
    finally:
        sys.set_int_max_str_digits(prev_limit)


@pytest.mark.parametrize("variant", ["mutate", "raise"])
def test_r17_p1_format_safe_ndarray_custom_void_scalar_zero_name_reads(variant: str) -> None:
    """R17 P1 #1: _format_safe_ndarray never reads dtype.name on custom np.void subclasses."""
    events: list[str] = []
    x = torch.tensor([1.0], requires_grad=True)

    class _EvilVoidMeta(type):
        def __getattribute__(cls, attr: str) -> Any:
            if attr == "__name__":
                events.append("__name__")
                if variant == "mutate":
                    with torch.no_grad():
                        x.add_(1.0)
                    return "Row"
                raise ValueError("boom in Row.__name__")
            return super().__getattribute__(attr)

    class _Row(np.void, metaclass=_EvilVoidMeta):
        pass

    arr_sub = np.zeros(2, dtype=np.dtype((_Row, 4)))
    arr_struct = np.zeros(2, dtype=np.dtype([("r", _Row)]))

    assert rsm._format_log_value({"arr": arr_sub}) == "{'arr': ndarray(shape=(2,), dtype=V4)}"
    assert rsm._format_log_value(arr_struct) == "ndarray(shape=(2,), dtype=V0)"
    assert events == []
    assert torch.allclose(torch.Tensor.detach(x), torch.tensor([1.0]))


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
@pytest.mark.parametrize("variant", ["mutate", "raise"])
def test_r17_p1_custom_void_scalar_metaclass_zero_name_reads(
    monkeypatch: Any, mode: RerunMode, variant: str
) -> None:
    """R17 P1 #1: custom np.void subclass metaclass is rejected before reading dtype.name."""
    events: list[str] = []
    x = torch.tensor([1.0], requires_grad=True)

    class _EvilVoidMeta(type):
        def __getattribute__(cls, attr: str) -> Any:
            if attr == "__name__":
                events.append("__name__")
                if variant == "mutate":
                    with torch.no_grad():
                        x.add_(1.0)
                    return "Row"
                raise ValueError("boom in Row.__name__")
            return super().__getattribute__(attr)

        def __eq__(cls, other: Any) -> bool:
            events.append("__eq__")
            return super().__eq__(other)

        def __hash__(cls) -> int:
            events.append("__hash__")
            return super().__hash__()

    class _Row(np.void, metaclass=_EvilVoidMeta):
        pass

    arr_sub = np.zeros(2, dtype=np.dtype((_Row, 4)))
    arr_struct = np.zeros(2, dtype=np.dtype([("r", _Row)]))
    arr_plain = np.zeros(2, dtype=np.float64)

    assert rsm._is_safe_ndarray_dtype(np.dtype(_Row)) is False
    assert rsm._is_safe_ndarray_dtype(arr_sub.dtype) is False
    assert rsm._is_safe_ndarray_dtype(arr_struct.dtype) is False
    assert rsm._is_safe_ndarray_dtype(arr_plain.dtype) is True
    assert rsm._is_safe_ndarray_dtype(np.dtype("q")) is True
    assert rsm._is_safe_ndarray_dtype(np.dtype("Q")) is True
    assert events == []

    payload = {"arr_sub": arr_sub, "arr_struct": arr_struct, "x": x}
    assert rsm._contains_unsafe_ordered_dict(payload, set(), {}) is True
    snap = rsm._snapshot_result(payload)
    assert snap["arr_sub"] is arr_sub
    assert snap["arr_struct"] is arr_struct
    assert snap["x"] is not x
    assert rsm._format_log_value({"arr_sub": arr_sub, "x": x}) == (
        "{'arr_sub': ndarray(shape=(2,), dtype=V4), 'x': Tensor(size=(1,), dtype=torch.float32)}"
    )
    assert events == []
    assert torch.allclose(torch.Tensor.detach(x), torch.tensor([1.0]))

    # Two-run validate_result in both modes must never trigger _EvilVoidMeta.
    machine = _make_cpu_machine(monkeypatch, mode)

    def _compare(a: dict[str, Any], b: dict[str, Any]) -> float:
        return float((torch.Tensor.detach(a["x"]) - torch.Tensor.detach(b["x"])).abs().max().item())

    run_payload = {
        "arr_sub": arr_sub,
        "arr_struct": arr_struct,
        "arr_plain": arr_plain,
        "x": torch.tensor([1.0], requires_grad=True),
    }
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result=run_payload,
        rejection_func=lambda _r: True,
        message=f"r17_row_void_{mode.value}_{variant}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )
    run_payload["arr_plain"][0] = 99.0
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result={
            "arr_sub": arr_sub,
            "arr_struct": arr_struct,
            "arr_plain": np.zeros(2, dtype=np.float64),
            "x": torch.tensor([1.0], requires_grad=True),
        },
        rejection_func=lambda _r: True,
        message=f"r17_row_void_{mode.value}_{variant}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )
    assert events == []
    assert torch.allclose(torch.Tensor.detach(x), torch.tensor([1.0]))
    if mode == RerunMode.VALIDATE_RESULTS:
        assert machine.checkpoint_requested is True
        assert machine.initial_result["arr_plain"][0] == 0.0
    else:
        caller = Caller(message=f"r17_row_void_{mode.value}_{variant}", rank=0)
        assert machine.stats[caller].max == 0.0
        saved = next(iter(machine.saved_results.values()))
        assert saved["arr_plain"][0] == 0.0


@pytest.mark.parametrize("mode", [RerunMode.VALIDATE_RESULTS, RerunMode.REPORT_DETERMINISM_STATS])
@pytest.mark.parametrize(
    "empty_kind", ["empty_tuple", "empty_namedtuple", "empty_typing_namedtuple"]
)
@pytest.mark.parametrize("order", ["empty_first", "empty_last"])
def test_r17_p1_empty_container_height_zero_order_independent(
    monkeypatch: Any, mode: RerunMode, empty_kind: str, order: str
) -> None:
    """R17 P1 #2: empty containers have height 0 so key validation is order-independent."""
    _EmptyCol = namedtuple("_EmptyCol", "")

    class _EmptyTyping(typing.NamedTuple):
        pass

    if empty_kind == "empty_tuple":
        empty_obj: Any = ()
    elif empty_kind == "empty_namedtuple":
        empty_obj = _EmptyCol()
    else:
        empty_obj = _EmptyTyping()

    # Empty container itself caches height 0 in both _is_safe_mapping_key and scan.
    key_heights: dict[int, int] = {}
    assert rsm._is_safe_mapping_key(empty_obj, 0, key_heights) is True
    assert key_heights[id(empty_obj)] == 0

    scan_heights: dict[int, int] = {}
    assert rsm._contains_unsafe_ordered_dict(empty_obj, set(), scan_heights) is False
    assert scan_heights[id(empty_obj)] == 0
    for other_empty in ([], {}, OrderedDict(), deque()):
        h_map: dict[int, int] = {}
        assert rsm._contains_unsafe_ordered_dict(other_empty, set(), h_map) is False
        assert h_map[id(other_empty)] == 0

    k62: Any = empty_obj
    for _ in range(62):
        k62 = (k62,)
    k63: Any = (k62,)
    k64: Any = (k63,)

    assert rsm._is_safe_mapping_key(k62) is True
    assert rsm._is_safe_mapping_key(k63) is True
    assert rsm._is_safe_mapping_key(k64) is False

    # Key-level check (keys start at depth 0): k63 (empty_obj at depth 63) passes in both orders;
    # k64 (empty_obj at depth 64) fails in both orders.
    d_k63 = {empty_obj: 0, k63: 1} if order == "empty_first" else {k63: 1, empty_obj: 0}
    d_k64 = {empty_obj: 0, k64: 1} if order == "empty_first" else {k64: 1, empty_obj: 0}
    assert rsm._all_safe_mapping_keys(d_k63) is True
    assert rsm._all_safe_mapping_keys(d_k64) is False

    # Value-tree scan (outer dict at depth 0, keys at depth 1): k62 (empty_obj at depth 63) passes
    # in both orders; k63 (empty_obj at depth 64) fails in both orders.
    d_k62 = {empty_obj: 0, k62: 1} if order == "empty_first" else {k62: 1, empty_obj: 0}
    assert rsm._contains_unsafe_ordered_dict(d_k62, set(), {}) is False
    assert rsm._contains_unsafe_ordered_dict(d_k63, set(), {}) is True

    machine = _make_cpu_machine(monkeypatch, mode)

    def _compare(a: dict[str, Any], b: dict[str, Any]) -> float:
        return float((torch.Tensor.detach(a["x"]) - torch.Tensor.detach(b["x"])).abs().max().item())

    val1 = torch.tensor([5.0], requires_grad=True)
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result={
            "d": {empty_obj: 0, k63: val1} if order == "empty_first" else {k63: val1, empty_obj: 0},
            "x": val1,
        },
        rejection_func=lambda _r: True,
        message=f"r17_empty_height_{mode.value}_{empty_kind}_{order}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )
    with torch.no_grad():
        val1.add_(50.0)
    assert machine.should_run_forward_backward(None) is True
    machine.validate_result(
        result={
            "d": (
                {empty_obj: 0, k63: torch.tensor([5.0], requires_grad=True)}
                if order == "empty_first"
                else {k63: torch.tensor([5.0], requires_grad=True), empty_obj: 0}
            ),
            "x": torch.tensor([5.0], requires_grad=True),
        },
        rejection_func=lambda _r: True,
        message=f"r17_empty_height_{mode.value}_{empty_kind}_{order}",
        comparison_func=_compare,
        tolerance=0.0,
        fatal=True,
    )
    if mode == RerunMode.VALIDATE_RESULTS:
        assert machine.checkpoint_requested is True
        assert torch.allclose(
            torch.Tensor.detach(machine.initial_result["d"][k63]), torch.tensor([5.0])
        )
    else:
        caller = Caller(message=f"r17_empty_height_{mode.value}_{empty_kind}_{order}", rank=0)
        assert machine.stats[caller].max == 0.0
        saved = next(iter(machine.saved_results.values()))
        assert torch.allclose(torch.Tensor.detach(saved["d"][k63]), torch.tensor([5.0]))


def test_r17_p2_is_safe_ndarray_dtype_memoizes_titled_dag_and_preserves_depth_and_title_checks(
    monkeypatch: Any,
) -> None:
    """R17 P2: _is_safe_ndarray_dtype caches subtree heights for linear O(N) DAG validation."""
    d = np.dtype(np.int8)
    for _ in range(16):
        d = np.dtype([(("alias", "v"), d)])
    arr16 = np.zeros(1, dtype=d)

    orig = rsm._is_safe_ndarray_dtype
    calls = 0

    def _counting(*args: Any, **kwargs: Any) -> bool:
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(rsm, "_is_safe_ndarray_dtype", _counting)
    assert rsm._is_safe_ndarray_dtype(d) is True
    assert calls == 17

    calls = 0
    assert rsm._format_log_value({"arr": arr16}) == "{'arr': ndarray(shape=(1,), dtype=V1)}"
    assert calls == 17

    calls = 0
    snap = rsm._snapshot_result({"arr": arr16})
    assert calls == 17
    assert snap["arr"] is not arr16
    arr16.view(np.uint8)[0] = 42
    assert int(snap["arr"].view(np.uint8)[0]) == 0

    # 600-layer titled DAG must fail fast at max depth without exponential blowup.
    d_deep_dag = np.dtype(np.int8)
    for _ in range(600):
        d_deep_dag = np.dtype([(("alias", "v"), d_deep_dag)])
    calls = 0
    assert orig(d_deep_dag) is False
    assert calls <= 130

    # Shallow visit of a shared child dtype must not mask a deep path exceeding max depth.
    d_shared = np.dtype([("a", np.float64)])  # height 1
    d_wrap_61: Any = d_shared
    for _ in range(60):
        d_wrap_61 = np.dtype([("next", d_wrap_61)])  # height 61
    d_wrap_ok_62 = np.dtype([("next", d_wrap_61)])  # height 62 -> under outer dtype: height 63
    d_wrap_bad_63 = np.dtype([("next", d_wrap_ok_62)])  # height 63 -> under outer dtype: height 64

    d_shallow_then_ok = np.dtype([("shallow", d_shared), ("deep", d_wrap_ok_62)])
    d_deep_then_ok = np.dtype([("deep", d_wrap_ok_62), ("shallow", d_shared)])
    d_shallow_then_bad = np.dtype([("shallow", d_shared), ("deep", d_wrap_bad_63)])
    d_deep_then_bad = np.dtype([("deep", d_wrap_bad_63), ("shallow", d_shared)])
    assert orig(d_shallow_then_ok) is True
    assert orig(d_deep_then_ok) is True
    assert orig(d_shallow_then_bad) is False
    assert orig(d_deep_then_bad) is False

    # Even when a child dtype is shared across fields, an evil field title must still be rejected.
    hash_calls = 0

    class _HashLabel(str):
        def __hash__(self) -> int:
            nonlocal hash_calls
            hash_calls += 1
            return super().__hash__()

    d_leaf = np.dtype(np.float64)
    d_mixed_title = np.dtype([("ok", d_leaf), ((_HashLabel("title"), "v"), d_leaf)])
    hash_calls = 0
    assert orig(d_mixed_title) is False
    assert hash_calls == 0
