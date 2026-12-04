# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.transformer.cuda_graphs import TECudaGraphHelper
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossLoggingHelper


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
def test_capture_reset_excludes_indexer_warmup_and_preserves_replay(monkeypatch):
    values = torch.zeros(1, device="cuda")
    raw_values = torch.zeros_like(values)
    tracker = {"values": values, "raw_values": raw_values, "requires_dp_cp": True}
    monkeypatch.setattr(DSAIndexerLossLoggingHelper, "tracker", tracker)
    loss = torch.tensor(2.0, device="cuda")
    raw_loss = torch.tensor(4.0, device="cuda")
    group = SimpleNamespace(size=lambda: 2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        DSAIndexerLossLoggingHelper.save_loss_to_tracker(
            loss, layer_number=1, num_layers=1, avg_group=group, raw_loss=raw_loss
        )

    # Model the contributions left by capture and its internal warmup passes.
    values.fill_(10)
    raw_values.fill_(20)
    model = torch.nn.Module()
    model.zero_grad_buffer = Mock()
    optimizer = SimpleNamespace(zero_grad=Mock())
    helper = TECudaGraphHelper.__new__(TECudaGraphHelper)
    helper.model = [model]
    helper.optimizers = [optimizer]
    helper.config = SimpleNamespace(
        moe_router_enable_expert_bias=False, moe_router_load_balancing_type="none"
    )
    helper._reset_after_capture()

    model.zero_grad_buffer.assert_called_once_with()
    optimizer.zero_grad.assert_called_once_with()
    assert tracker["values"] is values
    assert tracker["raw_values"] is raw_values
    assert tracker["requires_dp_cp"]
    assert torch.count_nonzero(values) == 0
    assert torch.count_nonzero(raw_values) == 0
    graph.replay()
    torch.testing.assert_close(values, loss.view(1), rtol=0, atol=0)
    torch.testing.assert_close(raw_values, raw_loss.view(1), rtol=0, atol=0)
