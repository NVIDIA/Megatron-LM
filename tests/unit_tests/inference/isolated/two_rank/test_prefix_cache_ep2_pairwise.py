# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The prefix cache's optimized-MoE engine row at one expert-parallel pair (EP2, no other model
parallelism). It needs two ranks; the other real-engine rows stay in
tests/unit_tests/inference/contexts/test_dynamic_prefix_caching.py."""

import os

import pytest

from megatron.core.inference.config import PrefixCachingEvictionPolicy
from tests.unit_tests.inference.contexts import test_dynamic_prefix_caching as prefix_caching


def _world_size():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert world_size == 2, "the expert-parallel pair row runs in the two-rank profile"
    return world_size


class TestPrefixCacheExpertParallelPair:
    """Cache hits through optimized MoE dispatch, experts and combine, across two EP peers."""

    @pytest.mark.internal
    @pytest.mark.parametrize(
        "case",
        [
            pytest.param(
                dict(
                    name="ep2-optimized-moe-lru",
                    feature="moe",
                    ep=2,
                    optimized=True,
                    policy=PrefixCachingEvictionPolicy.LRU,
                ),
                id="ep2-optimized-moe-lru",
            )
        ],
    )
    def test_real_engine_stress_row(self, case):
        _world_size()
        prefix_caching.TestPrefixCacheRealEngineMatrix().test_real_engine_stress_row(case)
