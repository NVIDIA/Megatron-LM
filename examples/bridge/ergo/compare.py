# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Summarize the distributed run and compare the uninterrupted and restored step."""

import argparse
import json
import math
from pathlib import Path


def measurements(directory, stage, step, world):
    source_blocks = 64 if stage == "full" else 4
    expected_pattern = "*-" + "*E" * (source_blocks - 1)
    expected = {
        "stage": stage,
        "model_class": "megatron.core.models.hybrid.hybrid_model.HybridModel",
        "hybrid_layer_pattern": expected_pattern,
        "sharded_hybrid_layers": len(expected_pattern),
        "sharded_expert_banks": expected_pattern.count("E"),
        "recompute_group_layers": 2,
    }
    rows = []
    for rank in range(world):
        row = json.loads((directory / f"step-{step}-rank-{rank}.json").read_text())
        if (row["rank"], row["world_size"], row["step"]) != (rank, world, step):
            raise ValueError(f"Wrong iteration or rank in {directory}: {row}")
        if row["sequence_length"] != 131072 or min(row["ep"], row["cp"]) < 2:
            raise ValueError(f"Wrong token count or parallelism in {directory}: {row}")
        for field, value in expected.items():
            if row.get(field) != value:
                raise ValueError(
                    f"Invalid {field} on rank {rank} in {directory}: {row.get(field)!r}"
                )
        rows.append(row)
    return rows


def summarize(directory, stage, world):
    step_one = measurements(directory / "control", stage, 1, world)
    summary = {
        "stage": stage,
        "world_size": world,
        "sequence_length": 131072,
        "cp": step_one[0]["cp"],
        "ep": step_one[0]["ep"],
        "model_class": step_one[0]["model_class"],
        "hybrid_layer_pattern": step_one[0]["hybrid_layer_pattern"],
        "sharded_hybrid_layers": step_one[0]["sharded_hybrid_layers"],
        "sharded_expert_banks": step_one[0]["sharded_expert_banks"],
        "recompute_group_layers": step_one[0]["recompute_group_layers"],
        "max_allocated_bytes": max(row["peak_allocated_bytes"] for row in step_one),
        "max_reserved_bytes": max(row["peak_reserved_bytes"] for row in step_one),
        "max_initial_allocated_bytes": max(row["initial_allocated_bytes"] for row in step_one),
        "max_end_allocated_bytes": max(row["end_allocated_bytes"] for row in step_one),
        "min_device_bytes": min(row["gpu_bytes"] for row in step_one),
        "max_step_one_seconds": max(row["seconds"] for row in step_one),
        "first_step_loss": step_one[0]["loss"],
        "first_step_grad_norm": step_one[0]["grad_norm"],
    }
    if stage == "sizing":
        return summary
    checkpoint = directory / "checkpoint"
    if (checkpoint / "latest_checkpointed_iteration.txt").read_text().strip() != "1":
        raise ValueError("Expected the step-1 optimizer and model checkpoint")
    if not (checkpoint / "iter_0000001" / ".metadata").is_file():
        raise ValueError("Missing DCP checkpoint metadata")
    control = measurements(directory / "control", stage, 2, world)
    resumed = measurements(directory / "resumed", stage, 2, world)
    for a, b in zip(control, resumed, strict=True):
        for field in (
            "before_sha256",
            "adam_moments_sha256",
            "rng_sha256",
            "train_state",
            "lr_schedule",
            "sample",
            "input_sha256",
            "after_sha256",
            "updated_adam_sha256",
        ):
            if a[field] != b[field]:
                raise ValueError(f"Restart {field} mismatch on rank {a['rank']}")
        for key in ("loss", "grad_norm"):
            if not math.isclose(a[key], b[key], rel_tol=1e-3, abs_tol=1e-6):
                raise ValueError(f"Restart {key} differs on rank {a['rank']}: {a[key]} vs {b[key]}")
    if all(row["before_sha256"] == row["after_sha256"] for row in control):
        raise ValueError("Optimizer did not change the distributed model")
    if all(row["adam_moments_sha256"] == row["updated_adam_sha256"] for row in control):
        raise ValueError("Optimizer did not update the distributed Adam moments")
    summary.update(
        restored_step=2,
        restored_loss=resumed[0]["loss"],
        restored_grad_norm=resumed[0]["grad_norm"],
        matching_initial_shards=world,
        bitwise_matching_updated_shards=sum(
            a["after_sha256"] == b["after_sha256"] for a, b in zip(control, resumed, strict=True)
        ),
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("stage", choices=("tiny", "sizing", "full"))
    parser.add_argument("world", type=int)
    args = parser.parse_args()
    result = summarize(args.directory, args.stage, args.world)
    if args.stage == "full":
        result["hf_export"] = json.loads((args.directory / "export.json").read_text())
    print(json.dumps(result, indent=2))
