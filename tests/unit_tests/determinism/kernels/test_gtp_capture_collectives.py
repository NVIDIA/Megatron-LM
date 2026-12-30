# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GTP capture dispatch preserves repeated gathers, reductions and scratch ownership."""

import pytest
import torch

from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel import gtp_placements
from megatron.core.tensor_parallel.gtp_cuda_graphs import GraphWgradRingSlot
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (
    _torchrun_dist_init,
    reset_gtp_globals,
)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("full_iteration,padded", [(False, False), (True, False), (True, True)])
def test_capture_collectives_replay_bit_exact(monkeypatch, grouped, full_iteration, padded):
    """AG and ordinary RS always dispatch directly on ag_stream/rs_stream across all modes."""
    group = torch.distributed.group.WORLD
    if not gtp.HAVE_TE or group.size() < 2:
        pytest.skip("requires TransformerEngine GTP and at least two ranks")
    monkeypatch.setattr(gtp, "_FULL_ITERATION", full_iteration)
    monkeypatch.setattr(gtp, "_AG_STREAMS", {})
    monkeypatch.setattr(gtp, "_RS_STREAMS", {})
    monkeypatch.setattr(gtp.GTP_CONFIG, "check_param_states", False)
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", False)
    monkeypatch.setattr(gtp.GTP_CONFIG, "reduce_scatter_with_fp32_accumulation", False)
    model = torch.nn.Module()
    shape = (32 * group.size() - int(padded), 32)
    names = [f"weight{i}" for i in range(2 if grouped else 1)]
    for name in names:
        model.register_parameter(
            name, torch.nn.Parameter(torch.zeros(shape, device="cuda", dtype=torch.bfloat16))
        )
    gtp.wrap_module_params_gtp(model, names, group, is_grouped=grouped)
    gtp.classify_gtp_remat_chains(model, cuda_graph_impl="full_iteration")
    monkeypatch.setattr(gtp, "_FULL_ITERATION", full_iteration)
    params = list(model.parameters())
    leader = params[0]
    # Nonuniform values expose element reordering in the placement transport.
    shard_pattern = (
        torch.arange(leader.numel(), device="cuda")
        .reshape(leader.shape)
        .remainder(7)
        .to(leader.dtype)
    )
    grad_pattern = (
        torch.arange(shape[0] * shape[1], device="cuda")
        .reshape(shape)
        .remainder(11)
        .to(leader.dtype)
    )
    assert all((param.pad_length > 0) == padded for param in params)
    for param in params:
        param.main_grad = torch.zeros_like(param)
    ag_stream = gtp.get_ag_stream(leader.chain_id, group)
    rs_stream = gtp.get_rs_stream(leader.chain_id, group)
    assert ag_stream.priority == rs_stream.priority == torch.cuda.Stream.priority_range()[1]
    offset = torch.zeros((), device="cuda", dtype=torch.bfloat16)
    observations = []
    rs_observations = []
    if grouped:
        coalescing_manager = torch.distributed._coalescing_manager

        def observed_manager(*args, **kwargs):
            if torch.cuda.current_stream() == ag_stream:
                observations.append((torch.cuda.is_current_stream_capturing(), kwargs["async_ops"]))
            elif torch.cuda.current_stream() == rs_stream:
                rs_observations.append(
                    (torch.cuda.is_current_stream_capturing(), kwargs["async_ops"])
                )
                if padded:
                    torch.cuda._sleep(20_000_000)
            return coalescing_manager(*args, **kwargs)

        monkeypatch.setattr(torch.distributed, "_coalescing_manager", observed_manager)
    else:
        gather = gtp_placements.gather_along_first_dim

        def observed_gather(*args, **kwargs):
            observations.append((torch.cuda.is_current_stream_capturing(), kwargs["async_op"]))
            assert torch.cuda.current_stream() == ag_stream
            return gather(*args, **kwargs)

        monkeypatch.setattr(gtp_placements, "gather_along_first_dim", observed_gather)
        reduce_scatter = gtp_placements.reduce_scatter_along_first_dim

        def observed_reduce_scatter(*args, **kwargs):
            assert torch.cuda.current_stream() == rs_stream
            rs_observations.append((torch.cuda.is_current_stream_capturing(), kwargs["async_op"]))
            if padded:
                torch.cuda._sleep(20_000_000)
            return reduce_scatter(*args, **kwargs)

        monkeypatch.setattr(
            gtp_placements, "reduce_scatter_along_first_dim", observed_reduce_scatter
        )

    def step():
        for param in params:
            param.main_grad.zero_()
        results = []
        # Repeat the same weights to exercise ticket reuse and side-stream handoffs.
        for use in range(3):
            with torch.no_grad():
                for index, param in enumerate(params):
                    param.copy_(shard_pattern).add_(group.rank() + 8 * index + use).add_(offset)
            gathered, handle = leader._all_gather_weight(async_op=True, fwd=True)
            handle.wait()
            torch.cuda.current_stream().wait_event(leader.ag_event)
            tensors = gathered if grouped else [gathered]
            results.extend(tensor.clone() for tensor in tensors)
            packed = torch.empty((len(params), *shape), device="cuda", dtype=torch.bfloat16)
            for index in range(len(params)):
                packed[index].copy_(grad_pattern).add_(group.rank() + 8 * index + use).add_(offset)
            leader.wgrad_reduce_scatter(list(packed.unbind()), async_op=True)
            assert leader._wgrad_rs_handle is not None and leader._wgrad_rs_handle.handle is None
            del packed
            # The RS stream is delayed above. Overwrite matching allocator blocks before
            # joining it: a padded send copy must not be recycled for these allocations.
            pressure = [
                torch.empty(
                    (param.shape[0] * group.size(), shape[1]), device="cuda", dtype=torch.bfloat16
                )
                for param in params
            ]
            for tensor in pressure:
                tensor.fill_(-100)
            assert leader._wait_reduce_scatter(finalize_grad=True)
            torch.cuda.current_stream().wait_event(leader.rs_event)
            # Reuse graph-pool space after releasing the RS inputs.
            pressure = torch.empty((len(params), *shape), device="cuda", dtype=torch.bfloat16)
            pressure.fill_(-100)
        # Join side-stream allocator bookkeeping, as the full-iteration fence does.
        gtp.wait_for_gtp_grad_reduction_on_current_stream()
        results.extend(param.main_grad.clone() for param in params)
        return results

    def assert_outputs(step_results, value):
        for use in range(3):
            for index in range(len(params)):
                actual = step_results[use * len(params) + index]
                expected = torch.cat(
                    [shard_pattern + rank + 8 * index + use + value for rank in range(group.size())]
                )
                assert torch.equal(actual, expected)
        for index, actual in enumerate(step_results[3 * len(params) :]):
            expected = 3 * ((group.size() - 1) / 2 + 8 * index + value) + 3
            expected_grad = torch.zeros_like(actual)
            # Padding contributes zero, including the tail of the last rank's shard.
            valid_rows = max(0, min(actual.shape[0], shape[0] - group.rank() * actual.shape[0]))
            row_start = group.rank() * actual.shape[0]
            expected_grad[:valid_rows] = (
                3 * grad_pattern[row_start : row_start + valid_rows] + expected
            )
            assert torch.equal(actual, expected_grad)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            for _ in range(3):
                eager_results = step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        assert_outputs(eager_results, 0)
        assert observations and all(
            not capturing and not asynchronous for capturing, asynchronous in observations
        )
        assert rs_observations and all(
            not capturing and not asynchronous for capturing, asynchronous in rs_observations
        )
        observations.clear()
        rs_observations.clear()
        with torch.cuda.graph(graph, stream=stream):
            results = step()
        assert len(observations) == 3
        assert all(capturing and not asynchronous for capturing, asynchronous in observations)
        assert len(rs_observations) == 3
        assert all(capturing and not asynchronous for capturing, asynchronous in rs_observations)
        for value in (0, 4, 8, 0):
            offset.fill_(value)
            graph.replay()
            torch.cuda.synchronize()
            assert_outputs(results, value)
    finally:
        torch.cuda.synchronize()
        graph.reset()


@pytest.mark.parametrize("grouped", [False, True])
def test_direct_rs_issue_time_event_overlap(monkeypatch, grouped):
    """Delaying W_curr's RS on rs_stream must not stall W_prev's rs_event or ring slot."""
    group = torch.distributed.group.WORLD
    if not gtp.HAVE_TE or group.size() < 2:
        pytest.skip("requires TransformerEngine GTP and at least two ranks")
    monkeypatch.setattr(gtp, "_FULL_ITERATION", False)
    monkeypatch.setattr(gtp, "_AG_STREAMS", {})
    monkeypatch.setattr(gtp, "_RS_STREAMS", {})
    monkeypatch.setattr(gtp.GTP_CONFIG, "check_param_states", False)
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", False)
    monkeypatch.setattr(gtp.GTP_CONFIG, "reduce_scatter_with_fp32_accumulation", False)

    shape = (32 * group.size(), 32)
    names = [f"weight{i}" for i in range(2 if grouped else 1)]
    modules = []
    for _ in range(2):
        mod = torch.nn.Module()
        for name in names:
            mod.register_parameter(
                name, torch.nn.Parameter(torch.zeros(shape, device="cuda", dtype=torch.bfloat16))
            )
        gtp.wrap_module_params_gtp(mod, names, group, is_grouped=grouped)
        modules.append(mod)
    gtp.classify_gtp_remat_chains(torch.nn.ModuleList(modules), cuda_graph_impl="none")
    all_params = [p for m in modules for p in m.parameters()]
    for p in all_params:
        p.main_grad = torch.zeros_like(p)

    w_prev, w_curr = [next(m.parameters()) for m in modules]
    assert w_prev.chain_id == w_curr.chain_id
    slot = GraphWgradRingSlot.allocate(w_prev._weights[0], key=("test_overlap", 0), index=0)
    w_prev._weights[0]._gtp_graph_wgrad_ring_slot = slot
    rs_stream = gtp.get_rs_stream(w_prev.chain_id, group)

    # Warm up NCCL communicator on rs_stream before timing.
    w_prev.wgrad_reduce_scatter(
        [torch.ones(shape, device="cuda", dtype=torch.bfloat16) for _ in w_prev._weights],
        async_op=True,
    )
    gtp.wait_for_gtp_grad_reduction_on_current_stream()
    for p in all_params:
        p.main_grad.zero_()
    torch.cuda.synchronize()
    torch.distributed.barrier()

    prev_grads = [
        torch.full(shape, float(group.rank() + 1 + i), device="cuda", dtype=torch.bfloat16)
        for i in range(len(w_prev._weights))
    ]
    curr_grads = [
        torch.full(shape, float(group.rank() + 10 + i), device="cuda", dtype=torch.bfloat16)
        for i in range(len(w_curr._weights))
    ]
    w_prev_done_evt = torch.cuda.Event(enable_timing=True)
    w_curr_done_evt = torch.cuda.Event(enable_timing=True)

    try:
        # 1. Enqueue w_prev async RS (records rs_event + slot.ready_event at issue time).
        w_prev.wgrad_reduce_scatter(prev_grads, async_op=True)
        # 2. Delay rs_stream before w_curr's RS; issue-time events on w_prev must stay ahead.
        with torch.cuda.stream(rs_stream):
            torch.cuda._sleep(150_000_000)
        w_curr.wgrad_reduce_scatter(curr_grads, async_op=True)
        # Verify slot.ready_event also excludes w_curr's delayed RS, not just rs_event.
        torch.cuda.current_stream().wait_event(slot.ready_event)
        w_prev_done_evt.record()
        with torch.cuda.stream(rs_stream):
            w_curr_done_evt.record()

        gtp.wait_for_gtp_grad_reduction_on_current_stream()
        torch.cuda.synchronize()

        gap_ms = w_prev_done_evt.elapsed_time(w_curr_done_evt)
        assert gap_ms > 10.0, (
            f"Expected w_prev finalization and ring-slot ready_event before delayed w_curr RS "
            f"(got gap_ms={gap_ms:.2f} ms)"
        )
        mean_rank = (group.size() - 1) / 2
        for i, p in enumerate(w_prev._weights):
            assert torch.equal(p.main_grad, torch.full_like(p.main_grad, mean_rank + 1 + i))
        for i, p in enumerate(w_curr._weights):
            assert torch.equal(p.main_grad, torch.full_like(p.main_grad, mean_rank + 10 + i))
    finally:
        torch.cuda.synchronize()
        torch.distributed.barrier()


@pytest.mark.parametrize("grouped", [False, True])
def test_capture_fp32_accum_rs_replay_bit_exact(monkeypatch, grouped):
    """FP32-accum RS dispatches stream-ordered on rs_stream and replays bit-exactly."""
    group = torch.distributed.group.WORLD
    if not gtp.HAVE_TE or group.size() <= 2:
        pytest.skip("requires TransformerEngine GTP and more than two ranks")
    assert not gtp.uses_gtp_symm_pool(group, collective="rs")
    monkeypatch.setattr(gtp, "_wgrad_buf_pool", {})
    monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
    monkeypatch.setattr(gtp, "_AG_STREAMS", {})
    monkeypatch.setattr(gtp, "_RS_STREAMS", {})
    monkeypatch.setattr(gtp.GTP_CONFIG, "check_param_states", False)
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "reduce_scatter_with_fp32_accumulation", True)

    world_size = group.size()
    model = torch.nn.Module()
    shape = (32 * world_size, 32)
    names = [f"weight{i}" for i in range(4 if grouped else 1)]
    for name in names:
        model.register_parameter(
            name, torch.nn.Parameter(torch.zeros(shape, device="cuda", dtype=torch.bfloat16))
        )
    gtp.wrap_module_params_gtp(model, names, group, is_grouped=grouped)
    gtp.classify_gtp_remat_chains(model, cuda_graph_impl="full_iteration")
    monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
    params = list(model.parameters())
    leader = params[0]
    for param in params:
        param.main_grad = torch.zeros(param.shape, device="cuda", dtype=torch.float32)

    grad_pattern = (
        torch.arange(shape[0] * shape[1], device="cuda")
        .reshape(shape)
        .remainder(11)
        .to(torch.bfloat16)
    )
    rs_stream = gtp.get_rs_stream(leader.chain_id, group)
    offset = torch.zeros((), device="cuda", dtype=torch.bfloat16)
    rs_observations = []
    if grouped:
        coalescing_manager = torch.distributed._coalescing_manager

        def observed_manager(*args, **kwargs):
            if torch.cuda.current_stream() == rs_stream:
                rs_observations.append(
                    (torch.cuda.is_current_stream_capturing(), kwargs["async_ops"])
                )
            return coalescing_manager(*args, **kwargs)

        monkeypatch.setattr(torch.distributed, "_coalescing_manager", observed_manager)

    def step():
        for param in params:
            param.main_grad.zero_()
        for use in range(3):
            packed = torch.empty((len(params), *shape), device="cuda", dtype=torch.bfloat16)
            for index in range(len(params)):
                packed[index].copy_(grad_pattern).add_(group.rank() + 8 * index + use).add_(offset)
            leader.wgrad_reduce_scatter(list(packed.unbind()), async_op=True)
            assert leader._wgrad_rs_handle is not None and leader._wgrad_rs_handle.handle is None
            del packed
            assert leader._wait_reduce_scatter(finalize_grad=True)
            torch.cuda.current_stream().wait_event(leader.rs_event)
        gtp.wait_for_gtp_grad_reduction_on_current_stream()
        return [param.main_grad.clone() for param in params]

    def assert_outputs(step_results, value):
        rank_sum = world_size * (world_size - 1) / 2
        row_start = group.rank() * leader.shape[0]
        row_end = row_start + leader.shape[0]
        shard_pattern = grad_pattern[row_start:row_end].float()
        for index, actual in enumerate(step_results):
            expected = (
                3 * world_size * shard_pattern
                + 3 * (rank_sum + world_size * (8 * index + value))
                + 3 * world_size
            )
            assert torch.equal(actual, expected)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            for _ in range(3):
                eager_results = step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        assert_outputs(eager_results, 0)
        if grouped:
            assert rs_observations and all(
                not capturing and not asynchronous for capturing, asynchronous in rs_observations
            )
            rs_observations.clear()
        with torch.cuda.graph(graph, stream=stream):
            results = step()
        if grouped:
            assert len(rs_observations) == 3
            assert all(
                capturing and not asynchronous for capturing, asynchronous in rs_observations
            )
        first_zero = None
        for value in (0, 4, 8, 0):
            offset.fill_(value)
            graph.replay()
            torch.cuda.synchronize()
            assert_outputs(results, value)
            if value == 0:
                snapshot = [tensor.clone() for tensor in results]
                if first_zero is None:
                    first_zero = snapshot
                else:
                    assert all(torch.equal(a, b) for a, b in zip(first_zero, snapshot))
    finally:
        torch.cuda.synchronize()
        graph.reset()

