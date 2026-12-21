# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Runs the ERNIE 5.5 single-process test modules in a single-process pytest when this process cannot run them.

Those modules (``ernie55_test_utils.SINGLE_PROCESS_MODULES``) build ERNIE 5.5 layers on CPU in a single-process gloo
world, or check the files an HF checkpoint save writes on global rank 0. Under a ``torch.distributed`` launch, or on
a GPU host whose GPU tests leave an NCCL-only default process group in place, they skip
(``ernie55_test_utils.single_process_runs_here``), and this test runs them in a child pytest of their own. Every
rank runs it, so the ranks stay in step.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit_tests.bridge.ernie.ernie55_test_utils import (
    SINGLE_PROCESS_ENV,
    SINGLE_PROCESS_MODULES,
    single_process_runs_here,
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


def _child_coverage_args() -> list[str]:
    """Record the isolated pytest in a separate data file for the parent's coverage combine."""
    # The launcher also sets COVERAGE_FILE during test selection. Only start a
    # tracer when the parent is actually collecting coverage.
    coverage = sys.modules.get("coverage")
    tracer = coverage.Coverage.current() if coverage is not None else None
    if tracer is None:
        return []
    data_file = Path(tracer.get_option("run:data_file")).resolve()
    args = ["-m", "coverage", "run", "--parallel-mode", f"--data-file={data_file}"]
    if tracer.get_option("run:branch"):
        args.append("--branch")
    sources = tracer.get_option("run:source")
    if sources:
        args.append("--source=" + ",".join(sources))
    return args


def test_single_process_modules_in_their_own_process(request):
    """The single-process modules pass in a single-process pytest (with this run's marker selection)."""
    if single_process_runs_here():
        pytest.skip("the single-process modules run in this process")
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in _LAUNCH_VARIABLES and not name.startswith("TORCHELASTIC_")
    }
    env[SINGLE_PROCESS_ENV] = "1"
    command = [
        sys.executable,
        *_child_coverage_args(),
        "-m",
        "pytest",
        "-q",
        "-rfE",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
        *(str(_HERE / module) for module in SINGLE_PROCESS_MODULES),
    ]
    markexpr = request.config.getoption("markexpr")
    if markexpr:
        command += ["-m", markexpr]
    result = subprocess.run(
        command, cwd=_REPO_ROOT, env=env, capture_output=True, text=True, timeout=1800, check=False
    )
    if result.returncode == pytest.ExitCode.NO_TESTS_COLLECTED:
        pytest.skip("the marker selection leaves no single-process test")
    stdout = result.stdout.splitlines()
    failures = [line for line in stdout if line.startswith(("FAILED ", "ERROR "))]
    # Include each distinct assertion so the last traceback cannot hide earlier failures.
    errors = list(dict.fromkeys(line[:400] for line in stdout if line.startswith("E ")))
    tail = (result.stdout + result.stderr).splitlines()[-40:]
    report = "\n".join([*failures, *errors[:40], *stdout[-1:], "--- end of output ---", *tail])
    assert (
        result.returncode == pytest.ExitCode.OK
    ), f"single-process modules in their own process:\n{report}"
