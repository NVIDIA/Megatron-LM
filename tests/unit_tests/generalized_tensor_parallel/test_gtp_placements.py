# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel import gtp_placements
from megatron.core.tensor_parallel.gtp_placements import (
    GTPCollectiveResult,
    GTPPlacement,
    RowShardPlacement,
    get_gtp_placement,
)


def test_get_gtp_placement_defaults_to_row_shard():
    weight = SimpleNamespace()
    placement = get_gtp_placement(weight)
    assert isinstance(placement, GTPPlacement)
    assert isinstance(placement, RowShardPlacement)
    assert placement.name == "row_shard"

    explicit = SimpleNamespace(gtp_storage_placement="row_shard")
    assert get_gtp_placement(explicit) is placement

    with pytest.raises(KeyError):
        get_gtp_placement(SimpleNamespace(gtp_storage_placement="unknown"))


def test_row_shard_gather_single_and_batched(monkeypatch):
    calls = []
    fake_group = SimpleNamespace(size=lambda: 2)

    def fake_gather(tensor, group, *, async_op, quantizer, output_tensor):
        calls.append(("single", tensor, group, async_op, quantizer, output_tensor))
        return output_tensor, None

    def fake_grouped_gather(tensors, group, *, quantizers, output_tensors):
        calls.append(("grouped", tensors, group, quantizers, output_tensors))
        return output_tensors

    monkeypatch.setattr(gtp, "gather_along_first_dim", fake_gather)
    monkeypatch.setattr(gtp, "grouped_gather_along_first_dim", fake_grouped_gather)

    t0 = torch.ones(2, 4)
    out0 = torch.zeros(4, 4)
    w0 = SimpleNamespace(group=fake_group, get_padded_shard=lambda: t0)
    res = RowShardPlacement.all_gather([w0], [out0], fwd=True)
    assert isinstance(res, GTPCollectiveResult)
    assert res.outputs == [out0]
    assert res.handle is None
    assert res.scratch_buffers == []
    assert calls[-1][:4] == ("single", t0, fake_group, False)

    usage = []
    q0 = SimpleNamespace(set_usage=lambda **kw: usage.append(("q0", kw)))
    q1 = SimpleNamespace(set_usage=lambda **kw: usage.append(("q1", kw)))
    qw0 = SimpleNamespace(
        group=fake_group, _gtp_native_fp8=True, _gtp_gather_quantizer=q0, quantized="qt0"
    )
    qw1 = SimpleNamespace(
        group=fake_group, _gtp_native_fp8=True, _gtp_gather_quantizer=q1, quantized="qt1"
    )
    outs = [torch.zeros(4, 4), torch.zeros(4, 4)]
    res_b = RowShardPlacement.all_gather([qw0, qw1], outs, fwd=False)
    assert res_b.outputs == outs
    assert res_b.handle is None
    assert res_b.scratch_buffers == []
    assert usage == [
        ("q0", {"rowwise": False, "columnwise": True}),
        ("q1", {"rowwise": False, "columnwise": True}),
    ]
    assert calls[-1][0] == "grouped"
    assert calls[-1][1] == ["qt0", "qt1"]


def test_row_shard_reduce_scatter_single_and_batched(monkeypatch):
    calls = []
    fake_group = SimpleNamespace(size=lambda: 2)

    def fake_rs(grad, group, *, async_op=False, output=None):
        calls.append((grad, group, async_op, output))
        return output, None

    monkeypatch.setattr(gtp_placements, "reduce_scatter_along_first_dim", fake_rs)
    monkeypatch.setattr(torch.distributed, "_coalescing_manager", lambda **kw: nullcontext())

    w0 = SimpleNamespace(group=fake_group)
    g0, o0 = torch.ones(4, 4), torch.zeros(2, 4)
    res = RowShardPlacement.reduce_scatter([w0], [g0], [o0], fp32_accumulation=False)
    assert res == GTPCollectiveResult([o0])
    assert len(calls) == 1

    g1, o1 = torch.ones(4, 4), torch.zeros(2, 4)
    res_b = RowShardPlacement.reduce_scatter([w0, w0], [g0, g1], [o0, o1], fp32_accumulation=False)
    assert res_b == GTPCollectiveResult([o0, o1])
    assert len(calls) == 3
