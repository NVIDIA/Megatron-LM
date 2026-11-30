# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CuTe MoK cache ownership with real process groups and optional real symmetric plans."""

import gc
import weakref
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
def test_cutemok_plans_released_before_model_parallel_reinitialization():
    if not package.cutemok_available():
        pytest.skip("CuTe MoK requires Blackwell SM100/SM103 and its CuTe DSL")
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
    for _ in range(2):
        Utils.initialize_model_parallel(expert_model_parallel_size=Utils.world_size)
        group = parallel_state.get_expert_model_parallel_group()
        module = _module(group, config)
        try:
            plan = runtime._cutemok_plan(module, api, x)
            assert runtime._cutemok_plan(module, api, x) is plan
            # CuteMoKPlan uses slots without weakref support; observe its owned buffer instead.
            buffer_ref, group_ref = weakref.ref(plan.workspace.x_buffer), weakref.ref(group)
            del plan, module
            # Exercise the production teardown hook, without manually clearing the cache first.
            parallel_state.destroy_model_parallel()
            assert buffer_ref() is None
            torch.distributed.destroy_process_group(group)
            del group
            gc.collect()
            assert group_ref() is None
        finally:
            Utils.destroy_model_parallel()
