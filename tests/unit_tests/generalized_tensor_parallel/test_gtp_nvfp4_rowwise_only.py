# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""NVFP4 GTP shards that keep only their rowwise half.

NVFP4 weights use 2D quantization, so the columnwise form of a weight holds the same values
and scales as the rowwise one, transposed. With ``GTPRematConfig.nvfp4_rowwise_only_shards``
a rank stores the rowwise half of its shard only, and backward all-gathers the rowwise shards
and transposes the gathered weight, where it used to all-gather the columnwise shards and
re-interleave them. The weight the backward GEMM reads must come out the same, bit for bit.

Needs NVFP4 (Blackwell) and a world size of 4; skips otherwise.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

import transformer_engine.pytorch as te
from transformer_engine.common.recipe import NVFP4BlockScaling

import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp
import megatron.core.tensor_parallel.gtp_symmetric_memory as gtp_symm
from megatron.core.tensor_parallel.gtp_api import attach_gtp_to_presharded_module
from megatron.core.tensor_parallel.gtp_placements import GTPCollectiveResult
from megatron.core.tensor_parallel.gtp_symmetric_memory import (
    deregister_and_clear_gtp_symm_pools,
    register_gtp_symm_pool,
)
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (
    _requires_nvfp4,
    _run_distributed,
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)

# Shard rows and input width are multiples of the 16-element NVFP4 tile, as GTP pads them.
_SHARD_ROWS, _IN_FEATURES = 64, 96


def _make_nvfp4_shard_linear(rank, gtp_remat_group, rowwise_only):
    """Build this rank's pre-sharded native-NVFP4 linear and attach GTP to its weight."""
    torch.manual_seed(1234 + rank)  # one shard per rank, the same in both storage modes
    with te.fp8_model_init(enabled=True, recipe=NVFP4BlockScaling()):
        layer = te.Linear(
            _IN_FEATURES, _SHARD_ROWS, bias=False, params_dtype=torch.bfloat16, device="cuda"
        )
    layer.gtp_remat_size = gtp_remat_group.size()
    gtp.update_gtp_config(nvfp4_rowwise_only_shards=rowwise_only)
    attach_gtp_to_presharded_module(layer, gtp_remat_group, pad_length=0)
    return layer


def _gather_for_backward(weight, async_op):
    result, _ = weight._all_gather_weight(async_op=async_op, fwd=False)
    if async_op:
        weight.ag_event.wait()
    torch.cuda.synchronize()
    return result


def _worker_backward_gather_is_unchanged(rank, world_size, port, async_op):
    gtp_remat_group = dist.new_group(list(range(world_size)))
    default = gtp.GTP_CONFIG.nvfp4_rowwise_only_shards
    gathered = {}
    try:
        for rowwise_only in (False, True):
            weight = _make_nvfp4_shard_linear(rank, gtp_remat_group, rowwise_only).weight
            assert getattr(weight, "_gtp_nvfp4_rowwise_only", False) == rowwise_only
            # The stored shard: the columnwise half is gone, the rowwise half is untouched.
            assert (weight._columnwise_data is None) == rowwise_only
            assert (weight._columnwise_scale_inv is None) == rowwise_only
            assert weight._rowwise_data is not None

            result = _gather_for_backward(weight, async_op)
            assert result._rowwise_data is None
            gathered[rowwise_only] = (
                result._columnwise_data.clone(),
                result._columnwise_scale_inv.clone(),
            )
            # A second backward gather reuses the same buffer and reproduces the same bytes.
            if rowwise_only:
                again = _gather_for_backward(weight, async_op)
                assert again._columnwise_data.data_ptr() == result._columnwise_data.data_ptr()
                assert torch.equal(again._columnwise_data, gathered[True][0])
    finally:
        gtp.update_gtp_config(nvfp4_rowwise_only_shards=default)

    (stored_data, stored_scales), (rowwise_only_data, rowwise_only_scales) = (
        gathered[False],
        gathered[True],
    )
    assert rowwise_only_data.shape == stored_data.shape
    assert torch.equal(rowwise_only_data, stored_data)
    assert rowwise_only_scales.shape == stored_scales.shape
    assert torch.equal(rowwise_only_scales, stored_scales)


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("async_op", [False, True], ids=["sync", "async"])
def test_backward_gather_matches_stored_columnwise_shards(async_op):
    """Gathering rowwise and transposing gives the weight that gathering columnwise gave."""
    _requires_nvfp4()
    _run_distributed(_worker_backward_gather_is_unchanged, 4, async_op)


def _worker_backward_gather_replays_in_a_cuda_graph(rank, world_size, port):
    gtp_remat_group = dist.new_group(list(range(world_size)))
    default = gtp.GTP_CONFIG.nvfp4_rowwise_only_shards
    try:
        reference = _make_nvfp4_shard_linear(rank, gtp_remat_group, False).weight
        weight = _make_nvfp4_shard_linear(rank, gtp_remat_group, True).weight

        # Warm up on a side stream, then capture the rowwise gather, scratch and transpose once.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            weight._all_gather_weight(async_op=False, fwd=False)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured, _ = weight._all_gather_weight(async_op=False, fwd=False)
        data_ptr = captured._columnwise_data.data_ptr()
        scale_ptr = captured._columnwise_scale_inv.data_ptr()

        previous = None
        for step in range(3):
            # New shard values every replay, the same on both weights.
            torch.manual_seed(4321 + 17 * step + rank)
            values = torch.randn(_SHARD_ROWS, _IN_FEATURES, device="cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                reference.copy_(values)
                weight.copy_(values)
            assert weight._columnwise_data is None
            graph.replay()
            expected = _gather_for_backward(reference, async_op=False)
            assert captured._columnwise_data.data_ptr() == data_ptr
            assert captured._columnwise_scale_inv.data_ptr() == scale_ptr
            assert torch.equal(captured._columnwise_data, expected._columnwise_data)
            assert torch.equal(captured._columnwise_scale_inv, expected._columnwise_scale_inv)
            if previous is not None:
                assert not torch.equal(captured._columnwise_data, previous)
            previous = captured._columnwise_data.clone()
    finally:
        torch.cuda.synchronize()
        gtp.update_gtp_config(nvfp4_rowwise_only_shards=default)


@pytest.mark.launch_on_gb200
def test_backward_gather_replays_in_a_cuda_graph():
    """A captured rowwise-only backward gather replays bit-exactly as shard values change."""
    _requires_nvfp4()
    _run_distributed(_worker_backward_gather_replays_in_a_cuda_graph, 4)


def _in_pool(tensor, group):
    """Return whether ``tensor``'s storage lies in ``group``'s registered GTP pool."""
    pool = gtp_symm._pools.get(group.group_name)
    return pool is not None and any(
        seg["address"] <= tensor.data_ptr() < seg["address"] + seg["total_size"]
        for seg in pool.snapshot()
    )


def _worker_backward_gather_ub_pool_placement_and_parity(rank, world_size, port, async_op):
    gtp_remat_group = dist.new_group(list(range(world_size)))
    default = gtp.GTP_CONFIG.nvfp4_rowwise_only_shards
    try:
        # Plain (non-UB) stored-columnwise ground truth before registering the symmetric pool.
        expected = []
        for idx in range(2):
            ref = _make_nvfp4_shard_linear(rank + 100 * idx, gtp_remat_group, False).weight
            exp = _gather_for_backward(ref, async_op)
            expected.append((exp._columnwise_data.clone(), exp._columnwise_scale_inv.clone()))
        gtp.get_global_GTP_cache().clear()

        try:
            register_gtp_symm_pool(gtp_remat_group, collectives=("ag",))
        except Exception as exc:  # NCCL window registration unsupported in this environment
            pytest.skip(f"NCCL symmetric registration unavailable: {exc}")

        gtp.reset_gtp_state()
        layers_rw = []
        for idx in range(2):
            layer_rw = _make_nvfp4_shard_linear(rank + 100 * idx, gtp_remat_group, True)
            gtp.move_gtp_weights_to_symm_pool(layer_rw)
            layers_rw.append(layer_rw)

        w0, w1 = layers_rw[0].weight, layers_rw[1].weight
        for w in (w0, w1):
            assert w._columnwise_data is None
            assert w._columnwise_scale_inv is None
            assert _in_pool(w._rowwise_data, gtp_remat_group)
            assert _in_pool(w._rowwise_scale_inv, gtp_remat_group)

        cache = gtp.get_global_GTP_cache()
        out0 = _gather_for_backward(w0, async_op)
        out1 = _gather_for_backward(w1, async_op)

        scratch0 = cache.get(w0._ag_ticket_fwd)
        scratch1 = cache.get(w1._ag_ticket_fwd)
        # Same-shape weights on the chain share one pooled symmetric rowwise forward buffer.
        assert scratch1 is scratch0
        assert _in_pool(scratch0._rowwise_data, gtp_remat_group)
        assert _in_pool(scratch0._rowwise_scale_inv, gtp_remat_group)
        assert scratch0._columnwise_data is None
        assert scratch0._columnwise_scale_inv is None

        # Columnwise backward outputs are filled locally by transpose, not NCCL, so they stay
        # outside the symmetric pool.
        for out, (exp_data, exp_scales) in zip((out0, out1), expected):
            assert out._rowwise_data is None
            assert not _in_pool(out._columnwise_data, gtp_remat_group)
            assert not _in_pool(out._columnwise_scale_inv, gtp_remat_group)
            assert torch.equal(out._columnwise_data, exp_data)
            assert torch.equal(out._columnwise_scale_inv, exp_scales)
    finally:
        torch.cuda.synchronize()
        gtp.get_global_GTP_cache().clear()
        deregister_and_clear_gtp_symm_pools()
        gtp.update_gtp_config(nvfp4_rowwise_only_shards=default)
        dist.destroy_process_group(gtp_remat_group)


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("async_op", [False, True], ids=["sync", "async"])
def test_backward_gather_ub_pool_placement_and_parity(async_op):
    """With UB registered, rowwise scratch is in the symm pool and bwd output stays outside."""
    _requires_nvfp4()
    _run_distributed(_worker_backward_gather_ub_pool_placement_and_parity, 4, async_op)


def test_nvfp4_rowwise_only_cache_routing_and_transpose_delegation(monkeypatch):
    """Scratch routes into the symm pool, bwd out stays outside, placement stays transport."""
    in_symm_pool = [False]
    fake_group = SimpleNamespace(group_name="stub_nvfp4_ub_group", size=lambda: 2)
    te_dtype = getattr(gtp.te.pytorch.DType, "kFloat4E2M1", gtp.te.pytorch.DType.kFloat8E4M3)

    @contextmanager
    def _fake_symm_pool_ctx(group):
        assert group is fake_group
        in_symm_pool[0] = True
        try:
            yield
        finally:
            in_symm_pool[0] = False

    class _StubNVFP4:
        """Minimal NVFP4 storage stand-in recording symmetric-pool placement."""

        def __init__(self, shape, *, rowwise, columnwise, pooled):
            self.shape = shape
            self.in_symm_pool = pooled
            self._rowwise_data = torch.zeros(shape) if rowwise else None
            self._rowwise_scale_inv = torch.zeros(1) if rowwise else None
            self._columnwise_data = torch.zeros(shape) if columnwise else None
            self._columnwise_scale_inv = torch.zeros(1) if columnwise else None
            self._amax_columnwise = torch.zeros(1) if columnwise else None

    class _StubQuantizer:
        """Minimal quantizer tracking rowwise/columnwise usage across cache allocations."""

        def __init__(self):
            self.dtype = te_dtype
            self._rowwise = True
            self._columnwise = False

        def set_usage(self, *, rowwise, columnwise):
            """Record requested storage directions."""
            self._rowwise = rowwise
            self._columnwise = columnwise

        def make_empty(self, shape, dtype, device):
            """Allocate a stub NVFP4 tensor stamped with current pool membership."""
            return _StubNVFP4(
                shape, rowwise=self._rowwise, columnwise=self._columnwise, pooled=in_symm_pool[0]
            )

    placement_calls = []

    class _StubPlacement:
        """Pure-transport placement stub verifying fwd=True delegation."""

        name = "stub_row_shard"

        def all_gather(self, weights, out_buffers, *, fwd):
            """Record pure-transport gather call and populate rowwise scratch."""
            placement_calls.append((weights, out_buffers, fwd))
            for idx, buf in enumerate(out_buffers):
                buf._rowwise_data.fill_(float(idx + len(placement_calls)))
                buf._rowwise_scale_inv.fill_(float(len(placement_calls)))
            return GTPCollectiveResult(out_buffers)

    transpose_calls = []

    def _fake_transpose(gathered):
        transpose_calls.append(list(gathered))
        for src in gathered:
            assert src._rowwise_data is not None
            assert src._columnwise_data is not None
            src._columnwise_data.copy_(src._rowwise_data)
            src._columnwise_scale_inv.copy_(src._rowwise_scale_inv)
            src._amax_columnwise = src._rowwise_scale_inv.clone()

    cache = gtp.GTPWeightCache()
    monkeypatch.setattr(gtp, "get_global_GTP_cache", lambda: cache)
    monkeypatch.setattr(
        gtp, "uses_gtp_symm_pool", lambda g, collective: g is fake_group and collective == "ag"
    )
    monkeypatch.setattr(gtp, "gtp_symm_pool_ctx", _fake_symm_pool_ctx)
    monkeypatch.setattr(gtp, "_chain_is_graphed", lambda cid: False)
    monkeypatch.setattr(gtp, "nvfp4_2d_multi_tensor_transpose", _fake_transpose)
    monkeypatch.setattr(gtp, "nvtx_range_push", lambda *a, **kw: None)
    monkeypatch.setattr(gtp, "nvtx_range_pop", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")

    def _make_stub_param(name):
        p = SimpleNamespace(
            group=fake_group,
            _cached_gtp_remat_group=fake_group,
            chain_id=gtp.GTPChain.UNGRAPHED.value,
            expert_idx=None,
            _unsharded_shape_padded=(8, 8),
            _sharded_padded_shape=(4, 8),
            _debug_name=name,
            _nvtx_labels=None,
            _cached_dtypes=None,
            is_routed_expert=False,
            _gtp_native_fp8=True,
            _gtp_nvfp4_rowwise_only=True,
            _gtp_gather_quantizer=_StubQuantizer(),
            gtp_placement=_StubPlacement(),
            _ag_ticket_fwd=None,
            _ag_ticket_bwd=None,
            _ag_ticket_recompute=None,
            ag_event=SimpleNamespace(wait=lambda: None, record=lambda: None),
            _recompute_ag_event=None,
            _residency_enabled=lambda: True,
            _set_state=lambda state: None,
        )
        p._weights = [p]
        p._get_cache_key = gtp.GTPShardedParam._get_cache_key.__get__(p)
        p._all_gather_weight = gtp.GTPShardedParam._all_gather_weight.__get__(p)
        return p

    w0 = _make_stub_param("layer0.weight")
    w1 = _make_stub_param("layer1.weight")

    # Forward allocates the pooled symmetric rowwise buffer; backward reuses it directly
    # (zero extra symmetric-pool memory) and invalidates any forward residency stamp.
    fwd0, _ = w0._all_gather_weight(async_op=False, fwd=True)
    assert fwd0.in_symm_pool
    assert cache.stamp_of(w0, fwd=True) == gtp._GatherStamp(w0, True)

    out0, _ = w0._all_gather_weight(async_op=False, fwd=False)
    out1, _ = w1._all_gather_weight(async_op=False, fwd=False)

    scratch0 = cache.get(w0._ag_ticket_fwd)
    scratch1 = cache.get(w1._ag_ticket_fwd)
    assert scratch0 is fwd0
    assert scratch1 is fwd0
    assert scratch0.in_symm_pool
    assert scratch0._rowwise_data is not None
    assert scratch0._columnwise_data is None
    assert scratch0._columnwise_scale_inv is None
    assert scratch0._amax_columnwise is None
    assert cache.stamp_of(w0, fwd=True) == gtp._GatherStamp(w1, False)

    assert not out0.in_symm_pool
    assert not out1.in_symm_pool
    assert out0._rowwise_data is None
    assert out1._rowwise_data is None
    assert torch.equal(out0._columnwise_data, torch.full((8, 8), 2.0))
    assert torch.equal(out1._columnwise_data, torch.full((8, 8), 3.0))

    # Placement stayed pure transport: every backward gather delegated with fwd=True into scratch.
    assert len(placement_calls) == 3
    assert placement_calls[0] == ([w0], [fwd0], True)
    assert placement_calls[1] == ([w0], [fwd0], True)
    assert placement_calls[2] == ([w1], [fwd0], True)
    assert len(transpose_calls) == 2

    # After cache.clear(), standalone backward gathers re-share one pooled symmetric buffer.
    cache.clear()
    out0_again, _ = w0._all_gather_weight(async_op=False, fwd=False)
    out1_again, _ = w1._all_gather_weight(async_op=False, fwd=False)
    scratch_after_clear = cache.get(w0._ag_ticket_fwd)
    assert cache.get(w1._ag_ticket_fwd) is scratch_after_clear
    assert scratch_after_clear.in_symm_pool
    assert not out0_again.in_symm_pool
    assert not out1_again.in_symm_pool
