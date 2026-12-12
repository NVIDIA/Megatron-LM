# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""A matching forward loss alone cannot certify a restored Adam trajectory."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from examples.bridge.ergo import verify_export
from examples.bridge.ergo.checkpoint_retention import mark_checkpoint
from examples.bridge.ergo.compare import prepare_full_export, summarize


def write_metrics(run, stage, world):
    pattern = "*-" + "*E" * (63 if stage == "full" else 3)
    baseline = {
        "stage": stage,
        "model_class": "megatron.core.models.hybrid.hybrid_model.HybridModel",
        "hybrid_layer_pattern": pattern,
        "sharded_hybrid_layers": len(pattern),
        "sharded_expert_banks": pattern.count("E"),
        "recompute_group_layers": 2,
        "world_size": world,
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

    control, resumed = run / "control", run / "resumed"
    control.mkdir()
    resumed.mkdir()
    for rank in range(world):
        first = dict(baseline, rank=rank, input_sha256=f"document-{rank}-1")
        (control / f"step-1-rank-{rank}.json").write_text(json.dumps(first))
        second = dict(first, step=2, input_sha256=f"document-{rank}-2")
        for directory in (control, resumed):
            (directory / f"step-2-rank-{rank}.json").write_text(json.dumps(second))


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
    write_metrics(tmp_path, "tiny", 1)
    assert summarize(tmp_path, "tiny", 1)["matching_initial_shards"] == 1
    metric = tmp_path / "resumed" / "step-2-rank-0.json"
    row = json.loads(metric.read_text())
    metric.write_text(json.dumps({**row, corruption: "corrupt"}))
    with pytest.raises(ValueError, match=corruption):
        summarize(tmp_path, "tiny", 1)


@pytest.fixture
def full_run(tmp_path):
    run = tmp_path / "full-run"
    run.mkdir()
    job = "12345"
    checkpoint = mark_checkpoint(run, job)
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("1")
    (checkpoint / "latest_train_state.pt").write_bytes(b"iteration one")
    step = checkpoint / "iter_0000001"
    step.mkdir()
    for name in (".metadata", "run_config.yaml", "train_state.pt", "__0_0.distcp", "__1_0.distcp"):
        (step / name).write_text(name)
    write_metrics(run, "full", 2)

    release = tmp_path / "release"
    release.mkdir()
    source = {"output.weight": np.ones((2, 3), dtype=np.float32)}
    save_file(source, release / "model.safetensors")
    (release / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": 24}, "weight_map": {"output.weight": "model.safetensors"}}
        )
    )
    return run, release, job


def test_full_export_reclaims_only_owned_checkpoint_after_verified_replay(full_run, monkeypatch):
    run, release, job = full_run
    other_job = run.parent / "other-job" / "checkpoint" / "iter_0000001" / "__0_0.distcp"
    other_job.parent.mkdir(parents=True)
    other_job.write_bytes(b"checkpoint belonging to a different job")
    original_release = (release / "model.safetensors").read_bytes()
    replay = summarize(run, "full", 2)
    receipt = run / "verified-replay.json"
    available_calls = []

    def available_after_cleanup(directory):
        assert directory == run and not (run / "checkpoint").exists()
        assert json.loads(receipt.read_text()) == replay
        available_calls.append(directory)
        # Exactly enough for 2x3 BF16 values after cleanup.
        return SimpleNamespace(free=12)

    monkeypatch.setattr(verify_export.shutil, "disk_usage", available_after_cleanup)
    prepare_full_export(run, release, 2, cleanup_job_id=job)
    assert available_calls == [run]
    space = json.loads((run / "space-before-export.json").read_text())
    assert (
        space["mode"] == "export" and space["available_bytes"] == space["required_free_bytes"] == 12
    )
    assert other_job.read_bytes() == b"checkpoint belonging to a different job"
    assert (release / "model.safetensors").read_bytes() == original_release
    assert summarize(run, "full", 2, released_checkpoint=True) == replay

    # Final reporting rereads both ranks after cleanup, and compares the result
    # to the receipt that was durable before the native files were released.
    metric = run / "resumed" / "step-2-rank-1.json"
    original = metric.read_text()
    metric.write_text(json.dumps({**json.loads(original), "rng_sha256": "changed"}))
    with pytest.raises(ValueError, match="rng_sha256 mismatch on rank 1"):
        summarize(run, "full", 2, released_checkpoint=True)
    metric.write_text(original)
    receipt.write_text(json.dumps({**replay, "restored_loss": -1}))
    with pytest.raises(ValueError, match="Rank metrics differ from the replay"):
        summarize(run, "full", 2, released_checkpoint=True)


def test_full_export_keeps_owned_checkpoint_if_second_rank_replay_fails(full_run, monkeypatch):
    run, release, job = full_run
    metric = run / "resumed" / "step-2-rank-1.json"
    metric.write_text(json.dumps({**json.loads(metric.read_text()), "after_sha256": "changed"}))
    monkeypatch.setattr(
        verify_export, "preflight", lambda *args: pytest.fail("preflight before replay")
    )
    checkpoint = run / "checkpoint"
    original = {p: p.read_bytes() for p in checkpoint.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="after_sha256 mismatch on rank 1"):
        prepare_full_export(run, release, 2, cleanup_job_id=job)
    assert {p: p.read_bytes() for p in checkpoint.rglob("*") if p.is_file()} == original
    assert not (run / "verified-replay.json").exists()
    assert not (run / "space-before-export.json").exists()
