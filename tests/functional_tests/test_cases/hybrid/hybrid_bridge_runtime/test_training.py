# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Run directly with pytest on a two-GPU host; this test launches torchrun itself."""

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def _assert_equal(actual, expected):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            _assert_equal(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            _assert_equal(left, right)
    else:
        assert actual == expected


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two CUDA GPUs")
def test_hybrid_native_training_and_resume(tmp_path):
    """Missing FLOPs must affect neither training nor checkpoint continuation."""
    root = Path(__file__).resolve().parents[5]

    def run(name, *arguments):
        log = tmp_path / f"{name}-{'resume' if '--resume' in arguments else 'train'}.log"
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "-m",
            "tests.functional_tests.test_cases.hybrid.hybrid_bridge_runtime.train",
            "--output",
            str(tmp_path / name),
            "--wrapped",
            *arguments,
        ]
        with log.open("w") as stream:
            result = subprocess.run(
                command,
                cwd=root,
                env={**os.environ, "PYTHONPATH": str(root)},
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=300,
                check=False,
            )
        output = log.read_text()
        assert result.returncode == 0, output[-16000:]
        assert "common state dict differs" not in output
        missing_warning = any(
            "RuntimeWarning" in line and "UncountedGainLayer must implement estimate_flops" in line
            for line in output.splitlines()
        )
        assert missing_warning == ("--missing-estimator" in arguments), output[-16000:]
        return [
            torch.load(tmp_path / name / f"result-{rank}.pt", map_location="cpu", weights_only=True)
            for rank in range(2)
        ]

    supported = run("supported")
    uninterrupted = run("unavailable", "--missing-estimator")
    first = run("resume", "--missing-estimator", "--iterations", "4")
    resumed = run("resume", "--missing-estimator", "--resume")
    for rank in range(2):
        assert first[rank]["iteration"] == 4
        assert resumed[rank]["iteration"] == uninterrupted[rank]["iteration"] == 8
        assert math.isnan(resumed[rank]["flops"])
        assert math.isnan(uninterrupted[rank]["flops"])
        assert math.isfinite(supported[rank]["flops"]) and supported[rank]["flops"] > 0
        _assert_equal(
            first[rank]["losses"] + resumed[rank]["losses"], uninterrupted[rank]["losses"]
        )
        _assert_equal(supported[rank]["losses"], uninterrupted[rank]["losses"])
        for key in ("weights", "optimizer", "scheduler"):
            _assert_equal(resumed[rank][key], uninterrupted[rank][key])
            _assert_equal(supported[rank][key], uninterrupted[rank][key])
        _assert_equal(resumed[rank]["weights"], resumed[0]["weights"])

    for name in ("supported", "unavailable", "resume"):
        events = EventAccumulator(str(tmp_path / name / "tensorboard"))
        events.Reload()
        tags = events.Tags()["scalars"]
        assert "lm loss" in tags
        assert ("throughput" in tags) == (name == "supported")
        if name == "supported":
            assert all(
                math.isfinite(event.value) and event.value > 0
                for event in events.Scalars("throughput")
            )
