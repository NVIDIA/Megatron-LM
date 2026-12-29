# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for KDA 3-regime CP document-span classifier and PP-safe FIFO recompute bridge."""

import torch

from megatron.core.ssm.gated_delta_net.kda_cp_transport import (
    DistributedCPRecomputeBridge,
    classify_cp_document_spans,
)


def test_classify_regime0_rank_aligned():
    # 4 ranks x 1024 tokens, every document stays within a single rank
    cu = [0, 512, 1024, 2048, 3072, 4096]
    plan = classify_cp_document_spans(cu, cp_size=4)
    assert plan.regime == 0
    assert plan.max_doc_span_ranks == 1
    assert plan.cross_rank_docs == ()
    assert all(not rp.has_leading and not rp.has_trailing for rp in plan.rank_plans)


def test_classify_regime1_depth1_adjacent_spans():
    # Documents cross at most 1 rank boundary (max_span == 2); no strictly interior ranks
    cu = [0, 1500, 2048, 3500, 4096]
    plan = classify_cp_document_spans(cu, cp_size=4)
    assert plan.regime == 1
    assert plan.max_doc_span_ranks == 2
    assert all(not rp.is_strictly_interior for rp in plan.rank_plans)
    assert plan.rank_plans[0].has_trailing and not plan.rank_plans[0].has_leading
    assert plan.rank_plans[1].has_leading and not plan.rank_plans[1].has_trailing
    assert plan.rank_plans[2].has_trailing and plan.rank_plans[3].has_leading


def test_classify_regime2_multi_rank_and_interior_detection():
    # Single 128K document across CP=8: ranks 1..6 are strictly interior
    cu = [0, 131072]
    plan = classify_cp_document_spans(cu, cp_size=8)
    assert plan.regime == 2
    assert plan.max_doc_span_ranks == 8
    assert not plan.rank_plans[0].is_strictly_interior
    assert not plan.rank_plans[7].is_strictly_interior
    for r in range(1, 7):
        assert plan.rank_plans[r].is_strictly_interior


def test_fifo_recompute_bridge_preserves_1f1b_pipeline_order():
    bridge = DistributedCPRecomputeBridge()
    # Simulate 4 in-flight 1F1B microbatches completing Forward #1 on layer 3
    for mb in range(4):
        bridge.stash_state(3, torch.full((2, 2, 2), float(mb)))
        bridge.stash_halo(3, torch.full((3, 2), float(mb + 10)))

    # Backward replays microbatches 0, 1, 2, 3 in FIFO order
    for mb in range(4):
        s_in, m_loc, m_all = bridge.pop_state(3)
        hit, halo = bridge.pop_halo(3)
        assert hit is True
        assert torch.all(s_in == float(mb))
        assert torch.all(halo == float(mb + 10))
        assert m_loc is None and m_all is None

    assert bridge.pop_state(3) is None
    assert bridge.pop_halo(3) == (False, None)
