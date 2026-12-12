# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The standalone memory estimator must work in a fresh process, with no training-path
state, and without a GPU."""

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_ARGS = [
    "--num-layers", "2",
    "--hidden-size", "64",
    "--num-attention-heads", "4",
    "--seq-length", "128",
    "--max-position-embeddings", "128",
    "--micro-batch-size", "1",
    "--vocab-size", "1000",
    "--bf16",
]  # fmt: skip


def _run_tool(*args):
    return subprocess.run(
        [sys.executable, "-m", "tools.report_theoretical_memory", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_help_parses_before_initialization():
    result = _run_tool("--help")
    assert result.returncode == 0, result.stderr
    assert "--num-layers" in result.stdout


def test_reports_weight_optimizer_and_activation_memory():
    result = _run_tool(*MODEL_ARGS)
    assert result.returncode == 0, result.stderr
    match = re.search(
        r"weight and optimizer=([\d.]+) MB, activation=([\d.]+) MB, total=([\d.]+) MB",
        result.stdout,
    )
    assert match, result.stdout
    weight_and_optimizer, activation, total = map(float, match.groups())
    assert weight_and_optimizer > 0 and activation > 0
    assert abs(total - (weight_and_optimizer + activation)) < 0.02
