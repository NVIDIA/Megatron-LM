# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Async-scheduling pair owners whose topology is one expert-parallel pair (EP2, no other model
parallelism). They need two ranks; the owners needing more stay in
tests/unit_tests/inference/engines/test_dynamic_engine_async_sched.py."""

import os

import pytest
import torch

from megatron.core.utils import is_fa_min_version
from tests.unit_tests.inference.engines import test_dynamic_engine_async_sched as async_sched


def _world_size():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert world_size == 2, "expert-parallel pair owners run in the two-rank profile"
    return world_size


@pytest.mark.internal
@pytest.mark.skipif(
    not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
)
class TestAsyncScheduleExpertParallelPair(async_sched._AsyncParallelPairHarness):
    @pytest.mark.parametrize(
        "scenario", async_sched._ASYNC_EP2_PAIR_SCENARIOS, ids=lambda case: case.name
    )
    @torch.inference_mode()
    def test_async_matches_legacy_for_parallel_pair(self, scenario):
        self._assert_parallel_async_pair(scenario, _world_size())

    @pytest.mark.parametrize(
        "scenario", async_sched._ASYNC_EP2_PAIR_GRAPH_SCENARIOS, ids=lambda case: case.name
    )
    @torch.inference_mode()
    def test_eager_matches_actual_replay_for_parallel_pair(self, scenario):
        _world_size()
        self._assert_parallel_graph_pair(scenario)
