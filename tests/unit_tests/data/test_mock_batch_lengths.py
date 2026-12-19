# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for deterministic global-batch mock document lengths."""

import pytest

from megatron.training.datasets.mock_batch_lengths import MockBatchLengths


def test_nested_residual_and_random_access():
    """A fractional child and its complement consume exactly the residual."""
    spec = {
        "type": "grouped",
        "alignment": 4,
        "target_tokens": 1000,
        "groups": [{"type": "fix", "count": 2, "length": 100}],
        "remaining_group": {
            "type": "grouped",
            "groups": [
                {"type": "uniform", "low": 0.2, "high": 0.8, "unit": "fraction", "count": 1}
            ],
            "remaining_group": {"type": "fix", "count": 1},
        },
    }
    lengths = MockBatchLengths(spec, 4, 1000, 42)
    for batch in (10, 0, 4, 10):
        values = [lengths[4 * batch + i] for i in range(4)]
        assert values[:2] == [100, 100]
        assert 160 <= values[2] <= 640
        assert sum(values) == 1000
        assert all(v % 4 == 0 for v in values)
    with pytest.raises(ValueError, match="count"):
        MockBatchLengths(spec, 3, 1000, 42)


def test_lognormal_budget_and_capacity():
    """Normalization respects a per-document cap even for skewed weights."""
    spec = dict(type="lognormal", target_tokens=500, lognormal_sigma=3, mean_seq_len=80)
    lengths = MockBatchLengths(spec, 8, 80, 42)
    assert sum(lengths.batch(0)) == 500
    assert max(lengths.batch(0)) <= 80
    assert lengths.batch(0) != lengths.batch(1)


def test_varlen_mock_document_lengths(monkeypatch):
    """The dataset returns logical lengths and aligned storage separately."""
    import json
    from types import SimpleNamespace

    import numpy as np

    from megatron.core.datasets.utils import Split
    from megatron.training.datasets.varlen_dataset import MockVarlenDataset

    tokenizer = SimpleNamespace(pad=0, eod=7, vocab_size=8, unique_identifiers={})
    spec = {"mode": "distribution", "type": "fix", "length": 5}
    config = SimpleNamespace(
        varlen_mock_dataset_config_json=json.dumps(spec),
        tokenizer=tokenizer,
        random_seed=1,
        sequence_length=16,
        split="1,0,0",
        split_matrix=None,
        dynamic_context_parallel=False,
        context_parallel_size=2,
        sequence_parallel_size=1,
    )
    run = SimpleNamespace(
        train=SimpleNamespace(
            global_batch_size=2,
            rampup_batch_size=None,
            step_batch_size_schedule=None,
            decrease_batch_size_if_needed=False,
        ),
        data=SimpleNamespace(dataloader=SimpleNamespace(dataloader_type="single")),
    )
    monkeypatch.setattr("megatron.training.global_vars.get_run_config", lambda: run)
    source = MockVarlenDataset.build_low_level_dataset(None, config)
    dataset = MockVarlenDataset(source, None, np.arange(2), 4, Split.train, config)
    sample = dataset[3]
    assert sample["original_seq_len"].item() == 5
    assert sample["padded_seq_len"].item() == 8
    assert sample["loss_mask"].sum().item() == 5
