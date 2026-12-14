# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from unittest.mock import Mock

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossLoggingHelper


@pytest.mark.parametrize("per_layer", [True, False])
@pytest.mark.parametrize("include_raw", [True, False])
def test_indexer_layer_logging(monkeypatch, per_layer, include_raw):
    helper = DSAIndexerLossLoggingHelper
    tracker = {"values": torch.tensor([2.0, 6.0])}
    if include_raw:
        tracker["raw_values"] = torch.tensor([4.0, 8.0])
    monkeypatch.setattr(helper, "tracker", tracker)
    monkeypatch.setattr(helper, "reduce_loss_in_tracker", Mock())
    writer, wandb = Mock(), Mock()
    totals = {}
    helper.track_indexer_metrics(
        loss_scale=0.5,
        iteration=17,
        writer=writer,
        pg_collection=None,
        wandb_writer=wandb,
        total_loss_dict=totals,
        per_layer_logging=per_layer,
    )
    expected = {"indexer loss": 2.0}
    if include_raw:
        expected["indexer raw loss"] = 3.0
    assert totals == expected
    if per_layer:
        expected.update({"dsa/indexer loss_layer_0": 1.0, "dsa/indexer loss_layer_1": 3.0})
        if include_raw:
            expected.update(
                {"dsa/indexer raw loss_layer_0": 2.0, "dsa/indexer raw loss_layer_1": 4.0}
            )
    assert {
        tag: value for (tag, value, step), _ in writer.add_scalar.call_args_list if step == 17
    } == expected
    assert {
        tag: value
        for (entry, step), _ in wandb.log.call_args_list
        if step == 17
        for tag, value in entry.items()
    } == expected
    assert not tracker["values"].any()
