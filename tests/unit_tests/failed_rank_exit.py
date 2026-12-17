# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Exit a rank whose test failed when its teardown waits too long for the other ranks.

Every rank runs the same tests under ``torch.distributed.run``. When a test fails on some ranks
only, pytest moves those ranks on to teardown, while the other ranks may still be waiting in a
collective that the failed ranks skipped. If teardown also waits for the other ranks, as a
barrier does, every rank waits until the process-group timeout (10 minutes for NCCL), and the
failure may never reach the log.

After a test fails on this rank, this plugin gives the test's teardown a deadline. When teardown
is still running at the deadline, ``faulthandler`` prints every thread's stack and exits the
process with status 1, from its own thread, so it works while the main thread waits in a
collective. ``torch.distributed.run`` then stops the other ranks. ``conftest.py`` has printed the
failure by then, in ``pytest_runtest_logreport``.
"""

import faulthandler
import os
import sys

import pytest

# Seconds a rank whose test failed gives that test's teardown before it exits.
TEARDOWN_TIMEOUT_ENV = "UNIT_TEST_FAILED_RANK_TEARDOWN_TIMEOUT"
DEFAULT_TEARDOWN_TIMEOUT = 300

_failed = pytest.StashKey[bool]()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Remember that the test's setup or call failed on this rank."""
    outcome = yield
    if outcome.get_result().failed:
        item.stash[_failed] = True


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """Exit this rank if the failed test's teardown does not finish in time."""
    armed = item.stash.get(_failed, False) and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if armed:
        timeout = int(os.environ.get(TEARDOWN_TIMEOUT_ENV, DEFAULT_TEARDOWN_TIMEOUT))
        print(
            f"[rank {os.environ.get('RANK', '?')}] {item.nodeid} failed on this rank. If its "
            f"teardown still waits for other ranks after {timeout} s, this rank exits.",
            file=sys.stderr,
            flush=True,
        )
        faulthandler.dump_traceback_later(timeout, exit=True, file=sys.stderr)
    yield
    if armed:
        faulthandler.cancel_dump_traceback_later()
