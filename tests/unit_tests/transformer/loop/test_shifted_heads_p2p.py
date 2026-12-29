# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The terminal MTP edge changes width once per microbatch in either direction."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from megatron.core.transformer.loop.shifted_heads_p2p import ShiftedHeadsCommunicator


@pytest.mark.parametrize(
    ("pp_size", "stage"), [(4, i) for i in range(4)] + [(7, i) for i in (0, 4, 5, 6)]
)
@pytest.mark.parametrize("microbatches", [8, 15, 32])
def test_static_receive_shapes(pp_size, stage, microbatches, monkeypatch):
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    group = Mock()
    group.rank.return_value = stage
    group.size.return_value = pp_size
    config = SimpleNamespace(
        virtual_pipeline_model_parallel_size=4,
        microbatch_group_size_per_vp_stage=8,
        mtp_num_layers=7,
    )
    with patch("torch.distributed.get_global_rank", side_effect=lambda _group, i: i):
        comm = ShiftedHeadsCommunicator(group, config, microbatches)
    rows = 4096 if pp_size == 4 else 8192
    narrow, wide = (rows, 1, 6144), (8 * rows, 1, 6144)
    # Warmup forward sends only and cooldown backward sends only must not consume
    # receive entries. Simultaneous receives may be at unrelated schedule offsets.
    expected_fwd, expected_bwd = [], []
    for offset in range(0, microbatches, 8):
        width = min(8, microbatches - offset)
        expected_fwd.extend(
            [narrow] * (3 * width) + [wide if stage == pp_size - 1 else narrow] * width
        )
        expected_bwd.extend(
            [wide if stage == pp_size - 2 else narrow] * width + [narrow] * (3 * width)
        )
    lead = 3
    for i in range(len(expected_fwd) + lead):
        recv_prev, recv_next = i < len(expected_fwd), i >= lead
        assert comm._static_recv_shapes(narrow, False, False) == (narrow, narrow)
        assert comm._static_recv_shapes(narrow, recv_prev, recv_next) == (
            expected_fwd[i] if recv_prev else narrow,
            expected_bwd[i - lead] if recv_next else narrow,
        )
