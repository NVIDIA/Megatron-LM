# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Configurable wgrad reduce-scatter lag and event-guarded symmetric buffer reuse."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel import gtp_placements
from megatron.core.tensor_parallel.gtp_symmetric_memory import (
    deregister_and_clear_gtp_symm_pools,
    register_gtp_symm_pool,
)
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (
    _torchrun_dist_init,
    reset_gtp_globals,
)


@pytest.mark.parametrize("lag", [1, 2, 3])
def test_full_iteration_wgrad_reduce_scatter_lag_k(monkeypatch, lag):
    """Lag-K keeps up to K async reduce-scatters in flight and replays each gradient accurately."""
    group = torch.distributed.group.WORLD
    world_size, rank = group.size(), group.rank()
    monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})
    monkeypatch.setattr(gtp, "_wgrad_buf_pool", {})
    monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "wgrad_rs_lag", lag)
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "check_param_states", False)

    module = torch.nn.Module()
    num_weights = lag + 2
    names = [f"weight{i}" for i in range(num_weights)]
    for name in names:
        module.register_parameter(
            name,
            torch.nn.Parameter(
                torch.zeros((64 * world_size, 64), dtype=torch.bfloat16, device="cuda")
            ),
        )
    gtp.wrap_module_params_gtp(module, names, group)
    gtp.classify_gtp_chains(module)
    weights = [getattr(module, name) for name in names]
    for weight in weights:
        weight.prev_w = object()
        weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")
    sources = [torch.empty(weights[0]._unsharded_shape, device="cuda") for _ in weights]

    queue_depths = []

    def forward_backward_func(**_):
        for weight in weights:
            weight.main_grad.zero_()
        for weight, source in zip(weights, sources):
            buffer = weight.get_wgrad_tensor()
            buffer.copy_(source)
            weight.wgrad_reduce_scatter(buffer)
            if not torch.cuda.is_current_stream_capturing():
                queue_depths.append(len(gtp._INFLIGHT_WGRAD_RS[weight.chain_id]))
        gtp._collect_inflight_wgrad_reduce_scatters()
        torch.cuda.current_stream().wait_stream(weights[0]._cached_rs_stream)
        return [{"loss": weights[0].main_grad}]

    wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=1)
    wrapper.reset_cuda_graph()
    kwargs = dict(
        model=[torch.nn.Identity()],
        data_iterator=None,
        num_microbatches=1,
        seq_length=1,
        forward_only=False,
    )
    try:
        for step in range(5):
            for index, source in enumerate(sources):
                source.fill_((rank + 1 + step) * (index + 1))
            wrapper(**kwargs)
            torch.cuda.synchronize()
            ranks_sum = world_size * (world_size + 1) / 2 + world_size * step
            for index, weight in enumerate(weights):
                torch.testing.assert_close(
                    weight.main_grad,
                    torch.full_like(weight.main_grad, (index + 1) * ranks_sum),
                    atol=0,
                    rtol=0,
                )
        assert max(queue_depths) == lag
    finally:
        torch.cuda.synchronize()
        wrapper.reset_cuda_graph()


def test_full_iteration_wgrad_rs_lag_registered_symm_pool_reuse(monkeypatch):
    """Registered-pool lag-K replay recycles one symmetric buffer behind a delayed RS."""
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    if not gtp.HAVE_TE or world_size < 2:
        pytest.skip("requires TransformerEngine GTP and at least two ranks")

    lag = 3
    num_weights = lag + 2
    group = torch.distributed.new_group(list(range(world_size)))
    wrapper = None
    try:
        monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})
        monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
        monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", True)
        monkeypatch.setattr(gtp.GTP_CONFIG, "wgrad_rs_lag", lag)
        monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", True)
        monkeypatch.setattr(gtp.GTP_CONFIG, "reduce_scatter_with_fp32_accumulation", False)
        monkeypatch.setattr(gtp.GTP_CONFIG, "check_param_states", False)

        orig_reduce_scatter = gtp_placements.reduce_scatter_along_first_dim
        rs_calls = 0

        def delayed_reduce_scatter(*args, **kwargs):
            nonlocal rs_calls
            rs_calls += 1
            torch.cuda._sleep(20_000_000)
            return orig_reduce_scatter(*args, **kwargs)

        monkeypatch.setattr(
            gtp_placements, "reduce_scatter_along_first_dim", delayed_reduce_scatter
        )

        register_gtp_symm_pool(group)
        module = torch.nn.Module()
        names = [f"weight{i}" for i in range(num_weights)]
        for name in names:
            module.register_parameter(
                name,
                torch.nn.Parameter(
                    torch.zeros((64 * world_size, 64), dtype=torch.bfloat16, device="cuda")
                ),
            )
        gtp.wrap_module_params_gtp(module, names, group)
        gtp.classify_gtp_chains(module)
        weights = [getattr(module, name) for name in names]
        for weight in weights:
            weight.prev_w = object()
            weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")
        sources = [torch.empty(weights[0]._unsharded_shape, device="cuda") for _ in weights]

        pointers = []
        queue_depths = []

        def forward_backward_func(**_):
            for weight in weights:
                weight.main_grad.zero_()
            for weight, source in zip(weights, sources):
                buffer = weight.get_wgrad_tensor()
                assert getattr(weight._wgrad_symm_slot, "_gtp_symm_group", None) is group
                pointers.append(buffer.data_ptr())
                # Overwriting the recycled buffer must wait on the prior weight's rs_event.
                buffer.copy_(source)
                weight.wgrad_reduce_scatter(buffer)
                if not torch.cuda.is_current_stream_capturing():
                    queue_depths.append(len(gtp._INFLIGHT_WGRAD_RS[weight.chain_id]))
            gtp._collect_inflight_wgrad_reduce_scatters()
            torch.cuda.current_stream().wait_stream(weights[0]._cached_rs_stream)
            return [{"loss": weights[0].main_grad}]

        wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=1)
        wrapper.reset_cuda_graph()
        kwargs = dict(
            model=[torch.nn.Identity()],
            data_iterator=None,
            num_microbatches=1,
            seq_length=1,
            forward_only=False,
        )
        for step in range(5):
            for index, source in enumerate(sources):
                source.fill_((rank + 1 + step) * (index + 1))
            wrapper(**kwargs)
            torch.cuda.synchronize()
            ranks_sum = world_size * (world_size + 1) // 2 + world_size * step
            for index, weight in enumerate(weights):
                assert torch.equal(
                    weight.main_grad, torch.full_like(weight.main_grad, (index + 1) * ranks_sum)
                )
        assert len(pointers) == 2 * num_weights
        assert len(set(pointers)) == 1
        assert rs_calls == 2 * num_weights
        assert max(queue_depths) == lag
    finally:
        torch.cuda.synchronize()
        if wrapper is not None:
            wrapper.reset_cuda_graph()
        deregister_and_clear_gtp_symm_pools()
        torch.distributed.destroy_process_group(group)


def test_recycle_matching_symm_wgrad_buf_preserves_queue_and_skips_behind_larger():
    """Buffer recycle frees matching send buffers with ready_event without draining the queue."""
    group = object()
    recycled = []

    def _make_stub(name, shape):
        rs_event = object()
        param = SimpleNamespace(
            _debug_name=name,
            _unsharded_shape_padded=shape,
            main_grad=torch.empty(1, dtype=torch.bfloat16),
            group=group,
            chain_id="test_chain",
            _wgrad_input_bufs=[object()],
            _rs_completion_recorded=True,
            rs_event=rs_event,
        )
        param._weights = [param]

        def _release(attrs, ready_event=None, p=param):
            assert attrs == ("_wgrad_input_bufs",)
            assert ready_event is p.rs_event
            p._wgrad_input_bufs = None
            recycled.append(p._debug_name)

        param._release_wgrad_scratch = _release
        return param

    large1 = _make_stub("large1", (256, 64))
    large2 = _make_stub("large2", (256, 64))
    small1 = _make_stub("small1", (64, 64))
    small2 = _make_stub("small2", (64, 64))

    try:
        # Matching small weight behind an unrecycled larger RS: do NOT recycle.
        gtp._INFLIGHT_WGRAD_RS["test_chain"] = [large1, small1]
        gtp.GTPShardedParam._recycle_matching_symm_wgrad_buf(small2)
        assert recycled == []
        assert gtp._INFLIGHT_WGRAD_RS["test_chain"] == [large1, small1]

        # Matching large weight behind a smaller RS: recycle large1's send buffer, keep queue intact.
        gtp._INFLIGHT_WGRAD_RS["test_chain"] = [small1, large1]
        gtp.GTPShardedParam._recycle_matching_symm_wgrad_buf(large2)
        assert recycled == ["large1"]
        assert large1._wgrad_input_bufs is None
        assert gtp._INFLIGHT_WGRAD_RS["test_chain"] == [small1, large1]

        # Once large1's send buffer is already recycled, small2 behind it CAN recycle small1.
        gtp._INFLIGHT_WGRAD_RS["test_chain"] = [large1, small1]
        gtp.GTPShardedParam._recycle_matching_symm_wgrad_buf(small2)
        assert recycled == ["large1", "small1"]
        assert small1._wgrad_input_bufs is None
        assert gtp._INFLIGHT_WGRAD_RS["test_chain"] == [large1, small1]
    finally:
        gtp._INFLIGHT_WGRAD_RS.pop("test_chain", None)


def test_gtp_remat_wgrad_rs_lag_config(monkeypatch):
    """ModelParallelConfig validates gtp_remat_wgrad_rs_lag and recipe config applies it."""
    monkeypatch.setattr(gtp.GTP_CONFIG, "wgrad_rs_lag", 1)
    with pytest.raises(ValueError, match="gtp_remat_wgrad_rs_lag must be >= 1"):
        ModelParallelConfig(gtp_remat_wgrad_rs_lag=0)
    cfg = ModelParallelConfig(gtp_remat_wgrad_rs_lag=6)
    gtp.configure_gtp_remat_from_recipe(wgrad_rs_lag=cfg.gtp_remat_wgrad_rs_lag)
    assert gtp.GTP_CONFIG.wgrad_rs_lag == 6


@pytest.mark.parametrize(
    "async_reduction, async_op_arg, expected_async",
    [(True, None, True), (False, None, False), (True, False, False)],
)
def test_chain_head_wgrad_rs_follows_async_reduction_config(
    monkeypatch, async_reduction, async_op_arg, expected_async
):
    """Chain-head (prev_w is None) wgrad RS stays async whenever async_reduction is enabled."""
    from collections import defaultdict

    monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", async_reduction)
    monkeypatch.setattr(gtp.GTP_CONFIG, "wgrad_rs_lag", 4)
    monkeypatch.setattr(gtp, "_FULL_ITERATION", False)
    monkeypatch.setattr(gtp, "_INFLIGHT_WGRAD_RS", defaultdict(list))
    monkeypatch.setattr(gtp, "_INFLIGHT_WGRAD_RS_AT_FENCE", [])
    monkeypatch.setattr(gtp, "_inflight_comm_params", set())
    monkeypatch.setattr(gtp, "_chain_is_grouped", lambda cid: False)
    monkeypatch.setattr(gtp, "_chain_is_graphed", lambda cid: False)
    monkeypatch.setattr(gtp, "get_rs_stream", lambda cid, group: None)
    monkeypatch.setattr(gtp, "register_capture_comm", lambda *args, **kwargs: None)

    seen_async = []

    class _Stub:
        pass

    stub = _Stub()
    stub.prev_w = None
    stub.chain_id = "chain_head_test"
    stub.group = None
    stub._wgrad_accum_buf = None
    stub._wgrad_input_bufs = None
    stub._wgrad_rs_handle = None
    stub.main_grad = torch.zeros(1)
    stub.rs_event = SimpleNamespace(record=lambda: None)
    stub._drain_own_reduce_scatter = lambda: None
    stub._record_wgrad_ring_slots_ready = lambda: None
    stub._release_wgrad_scratch = lambda ready_event=None: None
    stub._handle_megatron_grad_accum = lambda p: None
    stub._finalize_pending_wgrad_rs = lambda: None
    stub._reduce_scatter = lambda grads, async_op=False, nvtx_label=None: (
        seen_async.append(async_op) or ([torch.zeros(1)], object() if async_op else None, None)
    )
    stub._weights = [stub]

    gtp.GTPShardedParam.wgrad_reduce_scatter(stub, torch.zeros(1), async_op=async_op_arg)
    assert seen_async == [expected_async]
    if expected_async:
        assert gtp._INFLIGHT_WGRAD_RS["chain_head_test"] == [stub]
    else:
        assert not any(gtp._INFLIGHT_WGRAD_RS.values())
