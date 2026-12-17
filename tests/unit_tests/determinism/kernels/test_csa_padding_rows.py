# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The fused THD padding-row kernels (MCORE_CSA2_FUSED_PAD_MASK) against the default ATen path.

Every kernel must write exactly the bits the default path writes (row copies as integer words,
+0 zeros), for padding rows that hold NaN, infinities and signed zeros, with row lists that have
unused entries (``keep`` set), duplicates (every row padding) or no entries, for row sizes that
need 4-, 2- and 1-byte words, and replay bit-exactly under contention and from a CUDA graph.
"""

import pytest
import torch

from megatron.core.ops.attention.csa import padding_rows as kernels
from megatron.core.transformer.experimental_attention_variant.csa_utils import thd_utils
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    bytes_equal,
    run_once,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

CASES = ["mixed", "first_last", "all_padding", "no_padding", "empty", "over_half"]


def _invalid(case, rows=None):
    """Padding flags of one case (rows defaults to the case's own count)."""
    rows = (
        {"mixed": 48, "first_last": 37, "all_padding": 6, "no_padding": 9, "empty": 0}.get(case, 64)
        if rows is None
        else rows
    )
    invalid = torch.zeros(rows, dtype=torch.bool, device="cuda")
    if case == "mixed":
        invalid[[1, 7, 8, 9, 30, 47]] = True
    elif case == "first_last":
        # Row 0 is padding, so unused list entries name a later valid row.
        invalid[[0, rows - 1]] = True
    elif case == "all_padding":
        invalid.fill_(True)
    elif case == "over_half":
        invalid[::2] = True
        invalid[1] = True
    return invalid


def _values(invalid, shape, dtype):
    """Random rows whose padding rows hold NaN, infinities and signed zeros."""
    rows = invalid.numel()
    if dtype.is_floating_point:
        values = torch.randn((rows, *shape), device="cuda").to(dtype)
        special = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 3.0])
        per_row = int(torch.tensor(shape).prod()) if shape else 1
        fill = special[torch.arange(per_row) % special.numel()].to(dtype).cuda().view(shape)
        values[invalid] = fill
    else:
        values = torch.randint(-100, 100, (rows, *shape), device="cuda").to(dtype)
    return values


# Row sizes of 4-, 2- and 1-byte words: BF16 [4, 64] and [3] (6 bytes), FP32 [4], int8 [5],
# FP64 [2, 3] and BF16 [1, 512] (the key's rows), so one call mixes word widths.
LAYOUTS = {
    "attention": [((4, 64), torch.bfloat16), ((4,), torch.float32), ((1, 512), torch.bfloat16)],
    "odd": [((3,), torch.bfloat16), ((5,), torch.int8), ((2, 3), torch.float64)],
    "four": [((4, 64), torch.bfloat16)] * 2 + [((4,), torch.float32), ((1, 8), torch.bfloat16)],
    "halfwords": [((3,), torch.bfloat16), ((4, 64), torch.bfloat16)],
}


def _rows(monkeypatch, invalid, fused):
    monkeypatch.setattr(thd_utils, "FUSED_PAD_MASK", fused)
    return thd_utils.padding_rows(invalid)


@pytest.mark.parametrize("capacity", [1, 7, 32, 512])
@pytest.mark.parametrize("case", CASES)
def test_padding_rows_list_matches_default(monkeypatch, case, capacity):
    """The one-launch row list equals the ATen one entry for entry, asserts the same way and
    replays bit-exactly."""
    seeded()
    invalid = _invalid(case)
    if int(invalid.sum()) > capacity:
        pytest.skip("more padding rows than the capacity trip the device assert")
    monkeypatch.setattr(thd_utils, "PAD_ROW_CAPACITY", capacity)
    asserts = []
    assert_async = torch._assert_async
    monkeypatch.setattr(
        torch, "_assert_async", lambda *a, **k: (asserts.append(a[0].clone()), assert_async(*a))
    )
    want = _rows(monkeypatch, invalid, False)
    default_asserts = len(asserts)
    got = _rows(monkeypatch, invalid, True)
    assert len(asserts) == 2 * default_asserts
    assert all(bool(flag.all()) for flag in asserts)
    for a, b in zip(got, want):
        assert bytes_equal(a, b), (case, capacity, a, b)
    monkeypatch.setattr(thd_utils, "FUSED_PAD_MASK", True)
    assert_replays_bit_exact(
        thd_utils.padding_rows, (invalid,), backward=False, contention=True, what="row list"
    )


@pytest.mark.parametrize("rows", [4096, 65539])
def test_padding_rows_list_matches_default_at_scale(monkeypatch, rows):
    """Lists over many kernel blocks (4096 rows per CP rank, 64K at CP1 and a ragged tail)."""
    seeded()
    for count in (0, 1, 17, 31):
        invalid = torch.zeros(rows, dtype=torch.bool, device="cuda")
        if count:
            invalid[torch.randperm(rows, device="cuda")[:count]] = True
            invalid[-1] = True
        monkeypatch.setattr(thd_utils, "PAD_ROW_CAPACITY", 32)
        want = _rows(monkeypatch, invalid, False)
        got = _rows(monkeypatch, invalid, True)
        for a, b in zip(got, want):
            assert bytes_equal(a, b), (rows, count)


def test_padding_rows_list_flags_overflow(monkeypatch):
    """More padding rows than the capacity: the list holds the first ones, as the default path's
    does, and the device assert's condition is false."""
    monkeypatch.setattr(thd_utils, "PAD_ROW_CAPACITY", 4)
    invalid = _invalid("over_half")
    conditions = []
    monkeypatch.setattr(torch, "_assert_async", lambda c, *a, **k: conditions.append(c.clone()))
    want = _rows(monkeypatch, invalid, False)
    got = _rows(monkeypatch, invalid, True)
    for a, b in zip(got, want):
        assert bytes_equal(a, b)
    assert [bool(c.all()) for c in conditions] == [False, False]


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("case", CASES)
def test_zero_rows_matches_default(monkeypatch, case, layout):
    """One launch per three tensors zeroes the same rows as index_select/where/index_copy,
    also for tensors of different word widths in one call."""
    seeded()
    invalid = _invalid(case)
    rows, keep = _rows(monkeypatch, invalid, False)
    tensors = [_values(invalid, shape, dtype) for shape, dtype in LAYOUTS[layout]]
    want = [t.clone() for t in tensors]
    monkeypatch.setattr(thd_utils, "FUSED_PAD_MASK", False)
    for t in want:
        thd_utils.zero_rows_(t, rows, keep)
    got = [t.clone() for t in tensors]
    kernels.zero_rows_(got, rows, keep)
    for a, b in zip(got, want):
        assert bytes_equal(a, b)
    # thd_utils.zero_rows_ dispatches to the kernel with the switch on.
    monkeypatch.setattr(thd_utils, "FUSED_PAD_MASK", True)
    for t, expected in zip(tensors, want):
        copy = t.clone()
        assert thd_utils.zero_rows_(copy, rows, keep) is copy
        assert bytes_equal(copy, expected)

    def zero(*values):
        values = [v.clone() for v in values]
        kernels.zero_rows_(values, rows, keep)
        return values

    assert_replays_bit_exact(zero, tuple(tensors), backward=False, contention=True, what="zero")


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("case", CASES)
def test_save_zero_restore_round_trip(monkeypatch, case, layout):
    """Saving, zeroing and restoring leaves every tensor bit-identical, also with duplicate list
    entries (every row padding) and for a gradient another consumer shares."""
    seeded()
    invalid = _invalid(case)
    rows, keep = _rows(monkeypatch, invalid, False)
    tensors = [_values(invalid, shape, dtype) for shape, dtype in LAYOUTS[layout]]
    work = [t.clone() for t in tensors]
    saved = kernels.save_rows(work, rows, keep)
    kernels.zero_rows_(work, rows, keep)
    zeroed = [t.clone() for t in work]
    kernels.restore_rows_(work, rows, keep, saved)
    for got, original in zip(work, tensors):
        assert bytes_equal(got, original)
    monkeypatch.setattr(thd_utils, "FUSED_PAD_MASK", False)
    for got, original in zip(zeroed, tensors):
        expected = original.clone()
        thd_utils.zero_rows_(expected, rows, keep)
        assert bytes_equal(got, expected)


@pytest.mark.parametrize("contiguous_q", [True, False])
@pytest.mark.parametrize("case", CASES)
def test_backward_rows_match_default(monkeypatch, case, contiguous_q):
    """zero_backward_padding_rows_ hands the kernel the q, dO and LSE the default sequence does
    (q zeroed only when contiguous) and its restore leaves dO and LSE as they were."""
    seeded()
    invalid = _invalid(case)
    rows, keep = _rows(monkeypatch, invalid, False)
    q = _values(invalid, (4, 64), torch.bfloat16)
    if not contiguous_q:
        q = q.transpose(1, 2).contiguous().transpose(1, 2)
    d_out = _values(invalid, (4, 64), torch.bfloat16)
    lse = _values(invalid, (4,), torch.float32)

    def default(q, d_out, lse):
        if q.is_contiguous():
            thd_utils.zero_rows_(q, rows, keep)
        restore = tuple((t, thd_utils.save_rows(t, rows)) for t in (d_out, lse))
        thd_utils.zero_rows_(d_out, rows, keep)
        thd_utils.zero_rows_(lse, rows, keep)
        seen = [t.clone() for t in (q, d_out, lse)]
        for tensor, saved in restore:
            thd_utils.restore_rows_(tensor, rows, saved)
        return seen

    def fused(q, d_out, lse):
        d_out2, lse2, restore = thd_utils.zero_backward_padding_rows_(q, d_out, lse, rows, keep)
        assert d_out2 is d_out and lse2 is lse
        seen = [t.clone() for t in (q, d_out, lse)]
        restore()
        return seen

    results = []
    for function, switch in ((default, False), (fused, True)):
        monkeypatch.setattr(thd_utils, "FUSED_PAD_MASK", switch)
        inputs = [t.clone() for t in (q, d_out, lse)]
        seen = function(*inputs)
        assert bytes_equal(inputs[1], d_out) and bytes_equal(inputs[2], lse), "restore"
        results.append(seen + [inputs[0]])
    for a, b in zip(*results):
        assert bytes_equal(a, b)


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((1, 5120), torch.bfloat16),  # x
        ((1, 1280), torch.bfloat16),  # qr
        ((1, 512), torch.bfloat16),  # CP boundary KV
        ((3,), torch.bfloat16),
        ((7,), torch.int8),
        ((2, 5), torch.float32),
    ],
)
@pytest.mark.parametrize("case", CASES)
def test_mask_rows_matches_masked_fill(monkeypatch, case, shape, dtype):
    """MaskRows gives masked_fill's output and gradient bits (via mask_padding_rows with the
    switch on), for a non-contiguous upstream gradient too, and replays bit-exactly."""
    seeded()
    invalid = _invalid(case)
    valid = ~invalid
    values = _values(invalid, shape, dtype)
    mask = invalid.view(-1, *[1] * len(shape))
    if not dtype.is_floating_point:
        got = kernels.mask_rows(values, valid)
        assert bytes_equal(got, values.masked_fill(mask, 0))
        return
    upstream = _values(invalid, shape, dtype)
    upstream = upstream.transpose(0, -1).contiguous().transpose(0, -1)  # strided
    grad_outputs = {"out": upstream}

    def reference(x):
        return x.masked_fill(mask, 0)

    def fused(x):
        return thd_utils.mask_padding_rows(x, valid)

    leaf = values.clone().requires_grad_()
    monkeypatch.setattr(thd_utils, "FUSED_PAD_MASK", False)
    expected = run_once(reference, (leaf,), grad_outputs)
    monkeypatch.setattr(thd_utils, "FUSED_PAD_MASK", True)
    out = thd_utils.mask_padding_rows(leaf, valid)
    assert out.grad_fn is not None and "MaskRows" in type(out.grad_fn).__name__
    actual = assert_replays_bit_exact(
        fused, (leaf,), grad_outputs=grad_outputs, contention=True, what="mask rows"
    )
    for want, got in zip(expected, actual):
        assert want.keys() == got.keys()
        for name in want:
            assert bytes_equal(got[name], want[name]), name


def test_zero_padding_rows_hooks_match_default(monkeypatch):
    """zero_padding_rows_ with the switch on: one kernel call for both tensors, gradient hooks
    through the kernel, the same bits as the default path (forward and backward)."""
    seeded()
    invalid = _invalid("mixed")
    rows = _rows(monkeypatch, invalid, False)
    q = _values(invalid, (4, 64), torch.bfloat16)
    k = _values(invalid, (1, 512), torch.bfloat16)
    upstream = {
        "out[0]": _values(invalid, (4, 64), torch.bfloat16),
        "out[1]": _values(invalid, (1, 512), torch.bfloat16),
    }

    def run(q, k):
        return thd_utils.zero_padding_rows_(None, q * 2, k * 2, rows=rows)

    launches = []
    zero = kernels.zero_rows_
    monkeypatch.setattr(kernels, "zero_rows_", lambda t, *a: (launches.append(len(t)), zero(t, *a)))
    results = []
    for switch in (False, True):
        monkeypatch.setattr(thd_utils, "FUSED_PAD_MASK", switch)
        launches.clear()
        leaves = (q.clone().requires_grad_(), k.clone().requires_grad_())
        results.append(run_once(run, leaves, upstream))
    # Forward: both tensors in one call; backward: one call per gradient hook.
    assert launches == [2, 1, 1]
    for want, got in zip(*results):
        assert want.keys() == got.keys()
        for name in want:
            assert bytes_equal(got[name], want[name]), name


def test_kernels_replay_from_a_cuda_graph(monkeypatch):
    """The list, zero, save/restore and masked-copy kernels captured in one CUDA graph replay
    the eager results bit for bit (static launch shapes, no host synchronization)."""
    seeded()
    monkeypatch.setattr(thd_utils, "FUSED_PAD_MASK", True)
    invalid = _invalid("mixed", rows=4096)
    valid = ~invalid
    q = _values(invalid, (64, 512), torch.bfloat16)
    lse = _values(invalid, (64,), torch.float32)
    x = _values(invalid, (1, 5120), torch.bfloat16)

    def step(q, lse, x):
        rows, keep = thd_utils.padding_rows(invalid)
        zeroed = q.clone()
        thd_utils.zero_rows_(zeroed, rows, keep)
        work = [q.clone(), lse.clone()]
        saved = kernels.save_rows(work, rows, keep)
        kernels.zero_rows_(work, rows, keep)
        cleared = [t.clone() for t in work]
        kernels.restore_rows_(work, rows, keep, saved)
        return [rows, keep, zeroed, *cleared, *work, kernels.mask_rows(x, valid)]

    eager = step(q, lse, x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step(q, lse, x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step(q, lse, x)
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        for index, (a, b) in enumerate(zip(captured, eager)):
            assert bytes_equal(a, b), index
    assert bytes_equal(eager[5], q) and bytes_equal(eager[6], lse), "restored"
