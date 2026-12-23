# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel import gtp_placements
from megatron.core.tensor_parallel.gtp_api import (
    apply_gtp_checkpoint_offsets,
    is_gtp_empty_local_shard,
    is_gtp_row_sharded,
)
from megatron.core.tensor_parallel.gtp_placements import (
    GTPCollectiveResult,
    GTPPlacement,
    RowShardPlacement,
    WholeMatrixPlacement,
    get_gtp_placement,
)
from megatron.core.tensor_parallel.gtp_whole_matrix import initialize_whole_matrix_storage
from megatron.core.tensor_parallel.layers import copy_gtp_attributes
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _torchrun_dist_init,
    reset_gtp_globals,
)


def test_row_shard_placement_implements_gtp_placement():
    placement = RowShardPlacement()
    assert isinstance(placement, GTPPlacement)
    assert placement.name == "row_shard"


def test_row_shard_gather_single_and_batched(monkeypatch):
    calls = []
    fake_group = SimpleNamespace(size=lambda: 2)

    def fake_gather(tensor, group, *, async_op, quantizer, output_tensor):
        calls.append(("single", tensor, group, async_op, quantizer, output_tensor))
        return output_tensor, None

    def fake_grouped_gather(tensors, group, *, quantizers, output_tensors):
        calls.append(("grouped", tensors, group, quantizers, output_tensors))
        return output_tensors

    monkeypatch.setattr(gtp_placements, "gather_along_first_dim", fake_gather)
    monkeypatch.setattr(gtp_placements, "grouped_gather_along_first_dim", fake_grouped_gather)

    placement = RowShardPlacement()
    t0 = torch.ones(2, 4)
    out0 = torch.zeros(4, 4)
    w0 = SimpleNamespace(group=fake_group, get_padded_shard=lambda: t0)
    res = placement.all_gather([w0], [out0], fwd=True)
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
    res_b = placement.all_gather([qw0, qw1], outs, fwd=False)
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

    placement = RowShardPlacement()
    w0 = SimpleNamespace(group=fake_group)
    g0, o0 = torch.ones(4, 4), torch.zeros(2, 4)
    res = placement.reduce_scatter([w0], [g0], [o0], fp32_accumulation=False)
    assert res == GTPCollectiveResult([o0])
    assert len(calls) == 1

    g1, o1 = torch.ones(4, 4), torch.zeros(2, 4)
    res_b = placement.reduce_scatter([w0, w0], [g0, g1], [o0, o1], fp32_accumulation=False)
    assert res_b == GTPCollectiveResult([o0, o1])
    assert len(calls) == 3


def test_placement_descriptors_and_gtp_api_queries():
    fake_group = SimpleNamespace(size=lambda: 4, rank=lambda: 2)

    plain = torch.nn.Parameter(torch.zeros(8, 4))
    assert not is_gtp_row_sharded(plain)
    assert not is_gtp_empty_local_shard(plain)

    # Legacy stub: is_gtp_weight_remat without explicit gtp_placement defaults to row-sharded.
    stub = torch.nn.Parameter(torch.zeros(8, 4))
    stub.is_gtp_weight_remat = True
    stub.gtp_remat_size = 4
    assert is_gtp_row_sharded(stub)
    assert not is_gtp_empty_local_shard(stub)

    row_p = torch.nn.Parameter(torch.zeros(8, 4))
    row_p.is_gtp_weight_remat = True
    row_p.group = fake_group
    row_p.gtp_placement = get_gtp_placement("row_shard")
    assert isinstance(row_p.gtp_placement, RowShardPlacement)
    assert row_p.gtp_placement.uses_direct_symm_ag
    assert row_p.gtp_placement.uses_per_weight_symm_wgrad
    assert row_p.gtp_placement.unsharded_shape_padded(row_p) == (32, 4)
    assert is_gtp_row_sharded(row_p)
    assert not is_gtp_empty_local_shard(row_p)

    wm_owner = torch.nn.Parameter(torch.zeros(32, 4))
    wm_owner.is_gtp_weight_remat = True
    wm_owner.group = fake_group
    wm_owner.gtp_placement = WholeMatrixPlacement(has_local_shard=True, matrix_shape=(32, 4))
    wm_empty = torch.nn.Parameter(torch.empty(0, 4))
    wm_empty.is_gtp_weight_remat = True
    wm_empty.group = fake_group
    wm_empty.gtp_placement = WholeMatrixPlacement(has_local_shard=False, matrix_shape=(32, 4))
    for p, expected_empty in ((wm_owner, False), (wm_empty, True)):
        assert not p.gtp_placement.uses_direct_symm_ag
        assert not p.gtp_placement.uses_per_weight_symm_wgrad
        assert p.gtp_placement.unsharded_shape_padded(p) == (32, 4)
        assert not is_gtp_row_sharded(p)
        assert is_gtp_empty_local_shard(p) is expected_empty

    # copy_gtp_attributes preserves placement descriptor state without placement-specific keys.
    dst = torch.empty(0, 4)
    copy_gtp_attributes(dst, wm_empty)
    assert dst.gtp_placement == wm_empty.gtp_placement
    assert is_gtp_empty_local_shard(dst)
    assert not is_gtp_row_sharded(dst)

    assert isinstance(get_gtp_placement("whole_matrix"), WholeMatrixPlacement)
    assert get_gtp_placement(wm_owner.gtp_placement) is wm_owner.gtp_placement
    with pytest.raises(ValueError, match="Unknown GTP storage placement"):
        get_gtp_placement("unknown_layout")
    with pytest.raises(ValueError, match="matrix_shape"):
        WholeMatrixPlacement().unsharded_shape_padded(wm_empty)


def test_apply_gtp_checkpoint_offsets_and_custom_placement(monkeypatch):
    fake_group = SimpleNamespace(size=lambda: 4, rank=lambda: 3)
    monkeypatch.setattr(gtp_placements, "get_pg_rank", lambda g: g.rank())
    monkeypatch.setattr(gtp_placements, "get_pg_size", lambda g: g.size())

    # Row-sharded with TP on axis 0 produces a composite axis-0 offset.
    row_p = SimpleNamespace(
        is_gtp_weight_remat=True, group=fake_group, gtp_placement=RowShardPlacement()
    )
    offsets_tp0 = [(1, 1, 2)]
    apply_gtp_checkpoint_offsets(
        row_p, offsets_tp0, tp_axis=0, tp_rank=1, tp_size=2, prepend_axis_num=1
    )
    assert offsets_tp0 == [(1, 7, 8)]

    # Row-sharded with TP on axis 1 appends a separate axis-0 GTP offset.
    offsets_tp1 = [(2, 1, 2)]
    apply_gtp_checkpoint_offsets(
        row_p, offsets_tp1, tp_axis=1, tp_rank=1, tp_size=2, prepend_axis_num=1
    )
    assert offsets_tp1 == [(2, 1, 2), (1, 3, 4)]

    # Whole-matrix leaves TP offsets unchanged.
    wm_p = SimpleNamespace(
        is_gtp_weight_remat=True,
        group=fake_group,
        gtp_placement=WholeMatrixPlacement(has_local_shard=True, matrix_shape=(16, 8)),
    )
    offsets_wm = [(1, 1, 2)]
    apply_gtp_checkpoint_offsets(
        wm_p, offsets_wm, tp_axis=0, tp_rank=1, tp_size=2, prepend_axis_num=1
    )
    assert offsets_wm == [(1, 1, 2)]

    # A custom non-row-sharded placement works through gtp_api without touching callers.
    @dataclass(frozen=True)
    class _CustomPlacement(GTPPlacement):
        name: str = "custom"
        shards_param_dim0: bool = False
        has_local_shard: bool = False

        def all_gather(self, weights, outputs, *, fwd):
            return GTPCollectiveResult(outputs)

        def reduce_scatter(self, weights, grads, outputs, *, fp32_accumulation, alloc_scratch=None):
            return GTPCollectiveResult(outputs)

    custom_p = SimpleNamespace(
        is_gtp_weight_remat=True, group=fake_group, gtp_placement=_CustomPlacement()
    )
    assert not is_gtp_row_sharded(custom_p)
    assert is_gtp_empty_local_shard(custom_p)


@pytest.mark.parametrize("shape", [(33, 17), (64, 32)])
@torch.no_grad()
def test_bf16_initialization_from_row_shards(shape):
    group = torch.distributed.group.WORLD
    if group.size() < 2:
        pytest.skip("requires at least two ranks")
    rows, cols = shape
    shard_rows = (rows + group.size() - 1) // group.size()
    padded_rows = shard_rows * group.size()
    module = torch.nn.Module()
    module.num_gemms = group.size() * 2
    expected = []
    for index in range(module.num_gemms):
        full = (
            torch.arange(rows * cols, device="cuda").reshape(shape).remainder(11) / 8 + index
        ).to(torch.bfloat16)
        expected.append(full)
        padded = torch.nn.functional.pad(full, (0, 0, 0, padded_rows - rows), value=-99)
        shard = padded.narrow(0, group.rank() * shard_rows, shard_rows).clone()
        module.register_parameter(f"weight{index}", torch.nn.Parameter(shard))
    gtp.attach_gtp_to_presharded_module(
        module, group, padded_rows - rows, is_grouped=True, replica_group=group
    )
    old_ids = {id(param) for param in module.parameters()}
    initialize_whole_matrix_storage(module)
    weights = module.weight0.weight_list
    assert {id(param) for param in module.parameters()} == {id(param) for param in weights}
    assert not old_ids.intersection(id(param) for param in gtp._GTP_PARAMS)
    for index, param in enumerate(weights):
        assert isinstance(param.gtp_placement, WholeMatrixPlacement)
        assert is_gtp_empty_local_shard(param) == (index // 2 != group.rank())
        assert param.gtp_remat_size == 1
        assert tuple(param._unsharded_shape) == shape
        assert param.pad_length == 0
        assert param.gtp_replica_group is group
        assert param.requires_grad
        if not is_gtp_empty_local_shard(param):
            torch.testing.assert_close(param, expected[index], rtol=0, atol=0)
        else:
            assert tuple(param.shape) == (0, cols)
    for fwd in (True, False):
        outputs = [torch.empty_like(value) for value in expected]
        collective = weights[0].gtp_placement.all_gather(weights, outputs, fwd=fwd)
        assert collective.handle is None
        for actual, reference in zip(outputs, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    # Strict load accepts omitted empty shards via pre-hook while rejecting missing owners.
    owned_sd = {
        name: param.detach() + 1
        for name, param in module.named_parameters(recurse=False)
        if not is_gtp_empty_local_shard(param)
    }
    module.load_state_dict(owned_sd, strict=True)
    for index, param in enumerate(weights):
        if not is_gtp_empty_local_shard(param):
            torch.testing.assert_close(param, expected[index] + 1, rtol=0, atol=0)
    missing_owner_sd = dict(owned_sd)
    missing_owner_sd.pop(next(iter(missing_owner_sd)))
    with pytest.raises(RuntimeError, match="Missing key"):
        module.load_state_dict(missing_owner_sd, strict=True)

    # Checkpoint helper omits empty shards while keeping GTP-consistent replica IDs on siblings.
    empty_idx = next(i for i, p in enumerate(weights) if is_gtp_empty_local_shard(p))
    sd_with_empty = gtp.make_sharded_tensors_for_checkpoint_with_gtp_remat(
        {
            "weight": weights[empty_idx],
            "bias": torch.zeros(rows, device="cuda", dtype=torch.bfloat16),
            "_extra_state": None,
        },
        prefix="",
        tp_group=None,
        dp_cp_group=group,
    )
    assert "weight" not in sd_with_empty
    assert sd_with_empty["_extra_state"].replica_id[1] == group.rank()
    assert sd_with_empty["bias"].replica_id[1] == group.rank()


def test_whole_matrix_buffer_routing(monkeypatch):
    """RS recycles registered buffers via symmetric_wgrad_pool and clears on teardown."""
    from megatron.core.tensor_parallel import gtp_symmetric_memory as symmetric
    from megatron.core.tensor_parallel import gtp_whole_matrix as whole

    allocations = []

    @contextmanager
    def pool_context(group):
        allocations.append(group)
        yield

    pool = symmetric.RegisteredLIFOPool()
    monkeypatch.setattr(symmetric, "symmetric_wgrad_pool", pool)
    monkeypatch.setattr(symmetric, "uses_gtp_symm_pool", lambda group, collective="rs": True)
    monkeypatch.setattr(symmetric, "gtp_symm_pool_ctx", pool_context)
    group = SimpleNamespace(group_name="whole_matrix_buffer_test")
    device = torch.device("cuda", torch.cuda.current_device())

    first = whole._rs_buffer((32,), torch.float32, device, group)
    first.fill_(7)
    whole._release(first)
    reused = whole._rs_buffer((4, 8), torch.float32, device, group)
    assert reused.data_ptr() == first.data_ptr()
    torch.testing.assert_close(reused, torch.full_like(reused, 7))
    assert len(allocations) == 1
    whole._release(reused)

    # Teardown clears recycled buffers so rebuilt groups never pop stale storage.
    symmetric.deregister_and_clear_gtp_symm_pools()
    assert not pool._free
