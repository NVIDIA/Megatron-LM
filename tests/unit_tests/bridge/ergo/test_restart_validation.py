# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""A matching forward loss alone cannot certify a restored Adam trajectory."""

import json

import pytest

from examples.bridge.ergo.compare import summarize


@pytest.mark.parametrize(
    "corruption",
    [
        "after_sha256",
        "updated_adam_sha256",
        "rng_sha256",
        "model_class",
        "hybrid_layer_pattern",
        "sharded_hybrid_layers",
        "sharded_expert_banks",
        "recompute_group_layers",
    ],
)
def test_replay_rejects_corrupt_state_with_matching_loss(tmp_path, corruption):
    metadata = tmp_path / "checkpoint" / "iter_0000001" / ".metadata"
    metadata.parent.mkdir(parents=True)
    metadata.touch()
    (metadata.parent.parent / "latest_checkpointed_iteration.txt").write_text("1")
    baseline = {
        "stage": "tiny",
        "model_class": "megatron.core.models.hybrid.hybrid_model.HybridModel",
        "hybrid_layer_pattern": "*-*E*E*E",
        "sharded_hybrid_layers": 8,
        "sharded_expert_banks": 3,
        "recompute_group_layers": 2,
        "rank": 0,
        "world_size": 1,
        "step": 1,
        "sequence_length": 131072,
        "ep": 2,
        "cp": 2,
        "gpu_bytes": 4,
        "peak_allocated_bytes": 2,
        "peak_reserved_bytes": 3,
        "seconds": 1,
        "initial_allocated_bytes": 1,
        "end_allocated_bytes": 2,
        "loss": 3.2,
        "grad_norm": 1.0,
        "sample": 0,
        "input_sha256": "tokens",
        "rng_sha256": "rng",
        "train_state": {"step": 1},
        "lr_schedule": {"num_steps": 1},
        "before_sha256": "parameters-1",
        "after_sha256": "parameters-2",
        "adam_moments_sha256": "moments-1",
        "updated_adam_sha256": "moments-2",
    }
    control = tmp_path / "control"
    control.mkdir()
    (control / "step-1-rank-0.json").write_text(json.dumps(baseline))
    baseline["step"] = 2
    (control / "step-2-rank-0.json").write_text(json.dumps(baseline))
    resumed = tmp_path / "resumed"
    resumed.mkdir()
    metric = resumed / "step-2-rank-0.json"
    metric.write_text(json.dumps(baseline))
    assert summarize(tmp_path, "tiny", 1)["matching_initial_shards"] == 1
    metric.write_text(json.dumps({**baseline, corruption: "corrupt"}))
    with pytest.raises(ValueError, match=corruption):
        summarize(tmp_path, "tiny", 1)
