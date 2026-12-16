# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Runs the ERNIE 5.5 CPU-world test modules in a single-process pytest when this process cannot run them.

Those modules (``ernie55_test_utils.CPU_WORLD_MODULES``) build ERNIE 5.5 layers on CPU in a single-process gloo
world. Under a ``torch.distributed`` launch, or on a GPU host whose GPU tests leave an NCCL-only default process
group in place, they skip (``ernie55_test_utils.cpu_world_runs_here``), and this test runs them in a child pytest
of their own. Every rank runs it, so the ranks stay in step.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit_tests.bridge.ernie.ernie55_test_utils import (
    CPU_WORLD_ENV,
    CPU_WORLD_MODULES,
    cpu_world_runs_here,
)

pytestmark = pytest.mark.unit

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[3]
# The launcher's variables (and the CI's shard selection): the child pytest is a world of its own.
_LAUNCH_VARIABLES = (
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "GROUP_WORLD_SIZE",
    "ROLE_RANK",
    "ROLE_NAME",
    "ROLE_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "UNIT_TEST_SHARD",
)


def test_cpu_world_modules_in_their_own_process(request):
    """The CPU-world modules pass in a single-process pytest (with this run's marker selection)."""
    if cpu_world_runs_here():
        pytest.skip("the CPU-world modules run in this process")
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in _LAUNCH_VARIABLES and not name.startswith("TORCHELASTIC_")
    }
    env[CPU_WORLD_ENV] = "1"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rfE",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
        *(str(_HERE / module) for module in CPU_WORLD_MODULES),
    ]
    markexpr = request.config.getoption("markexpr")
    if markexpr:
        command += ["-m", markexpr]
    result = subprocess.run(
        command, cwd=_REPO_ROOT, env=env, capture_output=True, text=True, timeout=1800, check=False
    )
    if result.returncode == pytest.ExitCode.NO_TESTS_COLLECTED:
        pytest.skip("the marker selection leaves no CPU-world test")
    stdout = result.stdout.splitlines()
    failures = [line for line in stdout if line.startswith(("FAILED ", "ERROR "))]
    # The failing tests and the final counts first; the output's end for a crash without a summary.
    tail = (result.stdout + result.stderr).splitlines()[-40:]
    report = "\n".join([*failures, *stdout[-1:], "--- end of output ---", *tail])
    assert (
        result.returncode == pytest.ExitCode.OK
    ), f"CPU-world modules in their own process:\n{report}"
