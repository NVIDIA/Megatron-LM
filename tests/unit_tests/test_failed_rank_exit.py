# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""``failed_rank_exit`` under ``torch.distributed.run``, with two Gloo ranks on the CPU."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.unit_tests.failed_rank_exit import TEARDOWN_TIMEOUT_ENV

ROOT = Path(__file__).resolve().parents[2]

# The first test fails on rank 1, or on every rank with FAIL_ALL=1. Rank 0 then waits in an
# all-reduce on a side group while rank 1 waits in the fixture's barrier on the default group.
# Each rank that runs the second test leaves a file in RAN_DIR.
INNER_TESTS = textwrap.dedent("""
    import os

    import pytest
    import torch
    import torch.distributed as dist


    @pytest.fixture
    def side_group():
        if not dist.is_initialized():
            dist.init_process_group("gloo")
        group = dist.new_group(backend="gloo")
        yield group
        dist.barrier()


    def test_fails(side_group):
        if dist.get_rank() == 1 or os.environ.get("FAIL_ALL") == "1":
            pytest.fail("failed on this rank")
        dist.all_reduce(torch.zeros(1), group=side_group)


    def test_after_failure(side_group):
        open(os.path.join(os.environ["RAN_DIR"], f"rank{dist.get_rank()}"), "w").close()
    """)


def _run(tmp_path, **env):
    test_file = tmp_path / "test_inner.py"
    test_file.write_text(INNER_TESTS)
    # Leave out the outer launch's rank and rendezvous variables.
    keep = ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH", "VIRTUAL_ENV")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "--max-restarts=0",
            "-m",
            "pytest",
            "-v",
            # Like the unit-test suite's addopts: the exiting rank's messages reach stderr.
            "-s",
            "-p",
            "no:cacheprovider",
            "--noconftest",
            "-p",
            "tests.unit_tests.failed_rank_exit",
            str(test_file),
        ],
        cwd=ROOT,
        env={
            **{key: os.environ[key] for key in keep if key in os.environ},
            "PYTHONPATH": str(ROOT),
            "RAN_DIR": str(tmp_path),
            TEARDOWN_TIMEOUT_ENV: "5",
            **env,
        },
        text=True,
        capture_output=True,
        timeout=300,
    )


@pytest.mark.single_rank
def test_rank_that_failed_alone_exits(tmp_path):
    """The failed rank exits from the barrier, and torch.distributed.run stops the other."""
    result = _run(tmp_path)
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "If its teardown still waits for other ranks after 5 s" in output, output
    assert "Timeout (0:00:05)!" in output, output
    assert not list(tmp_path.glob("rank*")), output


@pytest.mark.single_rank
def test_ranks_that_fail_together_continue(tmp_path):
    """When every rank fails, the barrier completes and the next test runs."""
    result = _run(tmp_path, FAIL_ALL="1")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert sorted(path.name for path in tmp_path.glob("rank*")) == ["rank0", "rank1"], output
    assert "Timeout (" not in output, output
