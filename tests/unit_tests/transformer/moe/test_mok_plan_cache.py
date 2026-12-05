# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CuTe MoK cache ownership with real process groups and optional real symmetric plans."""

import gc
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.transformer.moe.megakernel.mok import package, runtime
from tests.unit_tests.test_utilities import Utils


def _module(group, config=None):
    return SimpleNamespace(
        ep_group=group,
        mok_config=config,
        hidden_size=256,
        intermediate_size=256,
        num_local_experts=1,
        topk=1,
        swiglu_limit=None,
        situ_beta=None,
        shared_fc1_weight=None,
        shared_output_gate_weight=None,
        native_single_grouped_weights=True,
        use_mxfp8_weights=False,
        routed_fc1_parameters=[torch.empty(0)],
    )


def test_cutemok_plan_cache_group_identity_and_scoped_cleanup(monkeypatch):
    Utils.initialize_distributed()
    groups = [torch.distributed.new_group() for _ in range(2)]
    module = _module(groups[0])
    x = torch.empty(512, 256, device="cuda", dtype=torch.bfloat16)
    api = SimpleNamespace(cutemok_prepare=lambda *args, **kwargs: torch.empty(1, device="cuda"))
    # Deterministically reproduce the old key's Python-id collision without relying on GC timing.
    monkeypatch.setattr(runtime, "id", lambda unused: 0, raising=False)
    try:
        first = runtime._cutemok_plan(module, api, x)
        module.ep_group = groups[1]
        second = runtime._cutemok_plan(module, api, x)
        assert first is not second
        with monkeypatch.context() as patch:
            unexpected = Mock(side_effect=AssertionError("cache hits must not synchronize"))
            patch.setattr(torch.cuda, "synchronize", unexpected)
            patch.setattr(torch.distributed, "barrier", unexpected)
            assert runtime._cutemok_plan(module, api, x[:256]) is second

        module.ep_group = groups[0]
        grown = runtime._cutemok_plan(
            module, api, torch.empty(1024, 256, device=x.device, dtype=x.dtype)
        )
        first_ref, grown_ref, second_ref = map(weakref.ref, (first, grown, second))
        del first, grown, second
        # Scoped cleanup releases both the current and retired plan, retaining the other group.
        runtime.clear_cutemok_plans(groups[0])
        assert first_ref() is None and grown_ref() is None and second_ref() is not None
        runtime.clear_cutemok_plans()
        assert second_ref() is None
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "synchronize", unexpected)
            patch.setattr(torch.distributed, "barrier", unexpected)
            runtime.clear_cutemok_plans()

        torch.distributed.destroy_process_group(groups[0])
        with pytest.raises(RuntimeError, match="live EP process group"):
            runtime._cutemok_plan(module, api, x)
    finally:
        runtime.clear_cutemok_plans()
        for group in groups:
            if group in torch.distributed.distributed_c10d._world.pg_map:
                torch.distributed.destroy_process_group(group)


@pytest.mark.launch_on_gb200
def test_cutemok_plans_released_before_model_parallel_reinitialization(monkeypatch):
    if not package.cutemok_available():
        pytest.skip("CuTe MoK requires Blackwell SM100/SM103 and its CuTe DSL")
    from megatron.core import full_cuda_graph
    from megatron.core.transformer import cuda_graphs

    monkeypatch.setattr(full_cuda_graph, "get_rerun_state_machine", lambda: Mock())
    api = package.cutemok_api()
    config = api.CuteMoKConfig(
        fwd_num_comm_sms=2,
        bwd_num_comm_sms=2,
        minibatch_size=256,
        macrobatch_size=256,
        schedule_capacity_multiplier=2.0,
    )
    x = torch.empty(512, 256, device="cuda", dtype=torch.bfloat16)
    # Real EP-wide symmetric allocations, teardown, then another grid in the same process.
    for capture in (False, True):
        Utils.initialize_model_parallel(expert_model_parallel_size=Utils.world_size)
        group = parallel_state.get_expert_model_parallel_group()
        module = _module(group, config)
        try:
            plan = runtime._cutemok_plan(module, api, x)
            assert runtime._cutemok_plan(module, api, x) is plan
            # CuteMoKPlan uses slots without weakref support; observe its owned buffer instead.
            buffer_ref, group_ref = weakref.ref(plan.plan.workspace.x_buffer), weakref.ref(group)
            if capture:
                plan.plan.workspace.x_buffer.zero_()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with cuda_graphs.capture_constants(graph), torch.cuda.graph(graph):
                    runtime._retain_cutemok_capture(plan)
                    output = plan.plan.workspace.x_buffer[:1].clone()
                full_cuda_graph.FullCudaGraphWrapper.cuda_graph["training"] = graph
                graph.replay()
                torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=0)
            del plan, module
            # Exercise the production teardown hook, without manually clearing the cache first.
            parallel_state.destroy_model_parallel()
            assert buffer_ref() is None
            assert group not in torch.distributed.distributed_c10d._world.pg_map
            del group
            gc.collect()
            assert group_ref() is None
        finally:
            Utils.destroy_model_parallel()


@contextmanager
def _no_sync(monkeypatch):
    with monkeypatch.context() as patch:
        fail = Mock(side_effect=AssertionError("cache bookkeeping must not synchronize"))
        patch.setattr(torch.cuda, "synchronize", fail)
        patch.setattr(torch.distributed, "all_reduce", fail)
        yield


@pytest.fixture
def cached_cutemok():
    """Real EP collectives and CUDA storage, with a minimal model owner."""
    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel

    Utils.initialize_distributed()
    group = torch.distributed.new_group()
    module = _module(group)
    model = MoKMegakernel.__new__(MoKMegakernel)
    torch.nn.Module.__init__(model)
    model.ep_group, model._use_cutemok = group, True
    api = SimpleNamespace(cutemok_prepare=lambda *args, **kwargs: torch.ones(1, device="cuda"))

    def get(tokens):
        return runtime._cutemok_plan(module, api, torch.empty(tokens, 256, device="cuda"))

    try:
        yield group, get, model
    finally:
        runtime.clear_cutemok_plans(group)
        torch.distributed.destroy_process_group(group)


def test_cutemok_growth_releases_superseded_storage_at_boundary(cached_cutemok, monkeypatch):
    group, get, model = cached_cutemok
    buffers = []
    for tokens_in_step in ((512, 768, 1024), (1280, 1536, 1792)):
        live = buffers[-1:]  # The previous step's current plan also survives until the boundary.
        with _no_sync(monkeypatch):
            for tokens in tokens_in_step:
                entry = get(tokens)
                live.append(weakref.ref(entry.plan))
                buffers.append(live[-1])
        assert all(ref() is not None for ref in live)
        runtime.reclaim_cutemok_plans_for_models(model)
        assert all(ref() is None for ref in buffers[:-1]) and buffers[-1]() is not None
        assert group not in runtime._RETIRED_CUTEMOK_PLANS
    assert get(512) is entry


def test_cutemok_reclaim_waits_for_every_rank_and_model_owner(cached_cutemok, monkeypatch):
    group, get, model = cached_cutemok
    entry = get(512)
    buffer_ref = weakref.ref(entry.plan)
    use = runtime._PlanUse(entry) if group.rank() == 0 else None
    del entry
    get(1024)
    assert runtime.reclaim_cutemok_plans(group) == 0  # One rank's backward protects every peer.
    with pytest.raises(RuntimeError, match="pending backwards"):
        runtime.clear_cutemok_plans(group)
    with _no_sync(monkeypatch):
        use = None
        gc.collect()
    runtime.reclaim_cutemok_plans_for_models(torch.nn.Linear(1, 1))
    assert buffer_ref() is not None  # An unrelated model cannot reclaim this group's storage.
    runtime.reclaim_cutemok_plans_for_models(model)
    assert buffer_ref() is None
    with _no_sync(monkeypatch):
        runtime.reclaim_cutemok_plans_for_models(model)


@pytest.mark.parametrize("cleanup", ["local", "te", "full"])
def test_cutemok_graph_owns_old_plan_until_reset(cached_cutemok, monkeypatch, cleanup):
    from megatron.core import full_cuda_graph
    from megatron.core.transformer import cuda_graphs

    group, get, model = cached_cutemok
    entry = get(512)
    buffer_ref = weakref.ref(entry.plan)
    graph = torch.cuda.CUDAGraph()
    record = cuda_graphs._CudagraphGlobalRecord
    try:
        with cuda_graphs.capture_constants(graph), torch.cuda.graph(graph):
            runtime._retain_cutemok_capture(entry)
            runtime._retain_cutemok_capture(entry)  # Deduplicate layers sharing one plan.
            output = entry.plan * 3
        assert entry.graph_users == 1
        del entry
        get(1024)
        runtime.reclaim_cutemok_plans_for_models(model)
        with _no_sync(monkeypatch):
            runtime.reclaim_cutemok_plans_for_models(model)
        graph.replay()
        torch.testing.assert_close(output, torch.full_like(output, 3), rtol=0, atol=0)
        assert runtime.reclaim_cutemok_plans(group) == 0
        if cleanup == "local":
            runner = cuda_graphs._CudaGraphRunner.__new__(cuda_graphs._CudaGraphRunner)
            runner.fwd_graph, runner.bwd_graph = graph, None
            monkeypatch.setattr(record, "captured_runners", weakref.WeakSet([runner]))
            cuda_graphs.delete_cuda_graphs()
        elif cleanup == "te":
            helper = cuda_graphs.TECudaGraphHelper.__new__(cuda_graphs.TECudaGraphHelper)
            helper._graphs_created, helper.tp_group, helper.dp_cp_group = True, group, group
            helper.callables_per_chunk = [
                [
                    SimpleNamespace(
                        te_cuda_graphs=[graph], _after_te_cuda_graphs_deleted=lambda: None
                    )
                ]
            ]
            monkeypatch.setattr(
                cuda_graphs, "log_on_each_pipeline_stage", lambda *args, **kwargs: None
            )
            helper.delete_cuda_graphs()
        else:
            wrapper = full_cuda_graph.FullCudaGraphWrapper(lambda: None)
            for name, value in dict(
                cuda_graph={"training": graph, "validation": None},
                result={"training": None, "validation": None},
                curr_iteration={"training": 0, "validation": 0},
            ).items():
                monkeypatch.setattr(wrapper.__class__, name, value)
            monkeypatch.setattr(full_cuda_graph, "get_rerun_state_machine", lambda: Mock())
            graph = None  # No external owner survives the wrapper reset.
            wrapper.reset_cuda_graph()
        assert buffer_ref() is None
    finally:
        if graph is not None:
            torch.cuda.synchronize()
            graph.reset()
            cuda_graphs.release_capture_constants(graph)
        runtime.reclaim_cutemok_plans(group)
