# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import concurrent.futures
import threading

import pytest

from megatron.core.inference.apis._llm_base import _EventLoopManager
from megatron.core.utils import trace_async_exceptions


class TestEventLoopManager:
    def test_start_propagates_cuda_device_to_daemon_thread(self, monkeypatch):
        """The daemon thread must inherit the spawning thread's CUDA device:
        without this, NCCL ops scheduled on the runtime loop hit GPU 0
        regardless of the rank's actual device (heterogeneous mapping under
        torchrun)."""
        import torch

        recorded = {}
        spawning_thread_id = threading.get_ident()

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 7)

        def fake_set_device(device):
            recorded["device"] = device
            recorded["thread_id"] = threading.get_ident()

        monkeypatch.setattr(torch.cuda, "set_device", fake_set_device)

        mgr = _EventLoopManager()
        mgr.start()
        try:
            # set_device must be called with the spawning thread's device...
            assert recorded.get("device") == 7
            # ...and from the daemon thread, not the spawning thread.
            assert recorded.get("thread_id") != spawning_thread_id
        finally:
            mgr.stop()

    def test_stop_terminates_thread_and_loop(self):
        """``stop()`` must shut down the loop and join the daemon thread so
        no background work outlives the manager. Second ``stop()`` is a
        no-op (idempotent)."""
        mgr = _EventLoopManager()
        mgr.start()
        thread = mgr._thread
        loop = mgr._loop
        assert thread.is_alive()
        assert loop.is_running()

        mgr.stop()
        assert not thread.is_alive()
        assert not loop.is_running()

        mgr.stop()  # idempotent

    def test_run_sync_raises_when_called_from_background_loop(self):
        """``run_sync`` from a coroutine running on ``self._loop`` would
        deadlock (the same loop would have to dispatch the new coroutine
        while it's blocked waiting on the caller). Calling from any other
        running loop is allowed and just stalls the caller until the
        background loop returns the result."""
        mgr = _EventLoopManager()
        mgr.start()
        try:

            async def inner():
                return 42

            async def deadlock_attempt():
                # Running on mgr._loop; run_sync would schedule on the same
                # loop we're on -> deadlock.
                mgr.run_sync(inner())

            with pytest.raises(RuntimeError, match="background loop"):
                mgr.submit(deadlock_attempt()).result()
        finally:
            mgr.stop()

    def test_run_sync_from_foreign_running_loop_returns_result(self):
        """A thread whose own event loop is running (e.g. an embedder's
        dispatch loop) may call ``run_sync``: the caller's loop stalls while
        the coroutine executes on the background loop and the result is
        handed back."""
        mgr = _EventLoopManager()
        mgr.start()
        try:

            async def inner():
                return 42

            async def foreign_caller():
                # Runs on a fresh caller-owned loop, not mgr._loop.
                return mgr.run_sync(inner())

            assert asyncio.run(foreign_caller()) == 42
        finally:
            mgr.stop()


@trace_async_exceptions
async def _failing_engine_loop():
    """Stands in for ``run_engine_with_coordinator`` when an engine step raises."""
    await asyncio.sleep(0.1)
    raise RuntimeError("engine step failed")


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
class TestEngineLoopFailure:
    """``trace_async_exceptions`` ends a failed engine loop with ``sys.exit(1)``. On the
    runtime thread that kills only the thread, so the loop never runs again: calls must
    fail instead of blocking forever."""

    def test_waiting_call_raises(self):
        mgr = _EventLoopManager()
        mgr.start()
        waiting = mgr.submit(asyncio.sleep(3600))
        mgr.submit(_failing_engine_loop())

        with pytest.raises(RuntimeError, match="runtime loop stopped") as excinfo:
            try:
                waiting.result(timeout=30)
            except concurrent.futures.TimeoutError:
                pytest.fail("a waiting call was still blocked 30 s after the engine loop failed")
        # The engine loop's error stays in the chain: SystemExit, then what it handled.
        assert isinstance(excinfo.value.__cause__, SystemExit)
        assert str(excinfo.value.__cause__.__context__) == "engine step failed"
        mgr.stop()

    def test_new_call_raises(self):
        mgr = _EventLoopManager()
        mgr.start()
        mgr.submit(_failing_engine_loop())
        mgr._thread.join(timeout=30)
        assert not mgr._thread.is_alive()

        outcome = {}

        def call():
            try:
                mgr.run_sync(asyncio.sleep(0))
            except Exception as e:
                outcome["error"] = e

        caller = threading.Thread(target=call, daemon=True)
        caller.start()
        caller.join(timeout=30)
        assert not caller.is_alive(), "run_sync still blocked 30 s after the engine loop failed"
        assert isinstance(outcome.get("error"), RuntimeError)
        assert "runtime loop stopped" in str(outcome["error"])
        mgr.stop()
