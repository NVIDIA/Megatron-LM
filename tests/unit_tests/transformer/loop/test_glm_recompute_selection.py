# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from types import SimpleNamespace

import pytest

from megatron.core.transformer.loop.recompute_plan import (
    replay_mtp_depth,
    selected_depths,
    visit_spans,
)


def test_phase_local_logical_layers_map_to_the_two_physical_sublayers():
    cfg = SimpleNamespace(
        loop_standard_recompute_blocks="-/1,3/2,4-5/*",
        loop_prelude_sublayers=6,
        loop_coda_sublayers=2,
        num_layers=18,
    )
    pre, first, second, coda = visit_spans(cfg)
    assert pre == ((0, 6, False),)
    assert first == ((6, 8, True), (8, 10, False), (10, 12, True), (12, 16, False))
    assert second == ((6, 8, False), (8, 10, True), (10, 12, False), (12, 16, True))
    assert coda == ((16, 18, True),)


@pytest.mark.parametrize("spec", ["", "0", "5", "2-1", "1-3,3", "01", "1/", "1,,2"])
def test_bad_ranges_fail(spec):
    with pytest.raises(ValueError):
        selected_depths(spec, 4)


def test_draft_head_and_block_have_independent_depths_and_defaults():
    cfg = SimpleNamespace(
        mtp_recompute_block_depths="1,7", mtp_recompute_tv_depths="3-4", mtp_num_layers=7
    )
    assert [d for d in range(7) if replay_mtp_depth(cfg, d)] == [0, 6]
    assert [d for d in range(7) if replay_mtp_depth(cfg, d, tv=True)] == [2, 3]
    assert replay_mtp_depth(SimpleNamespace(recompute_granularity="full"), 0)
    assert not replay_mtp_depth(SimpleNamespace(), 0, tv=True)
