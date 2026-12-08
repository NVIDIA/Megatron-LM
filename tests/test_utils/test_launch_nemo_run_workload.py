# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import threading
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock

import pytest
from torchx.specs import AppState

from tests.test_utils.python_scripts import launch_nemo_run_workload

CONTAINER_REMOVAL_WARNING = (
    "WARNING  Error deleting container task-1-abc: 409 Client Error: Conflict "
    '("removal of container task-1-abc is already in progress")'
)


class _FakeExperiment:
    """Replays one nemo-run attempt without Docker.

    Args:
        recorded_state: State the wait path stores on the job when the context exits.
        reported_states: States successive ``status`` calls report, repeating the
            last; like nemo-run's ``JobGroup.status`` each also overwrites the
            recorded state. Defaults to the ``PENDING`` of an auto-removing container.
        streamed_output: Output the attempt streams while it runs.
        exit_output: Output nemo-run prints while cleaning up on context exit.
        wait_for_cancel: Whether ``run`` blocks until the flaky-failure monitor cancels.
    """

    def __init__(
        self,
        recorded_state: AppState,
        reported_states: tuple[AppState, ...] = (AppState.PENDING,),
        streamed_output: str = "",
        exit_output: str = "",
        wait_for_cancel: bool = False,
    ) -> None:
        self.jobs = []
        self.status_calls = 0
        self._recorded_state = recorded_state
        self._reported_states = reported_states
        self._streamed_output = streamed_output
        self._exit_output = exit_output
        self._wait_for_cancel = wait_for_cancel
        self._cancelled = threading.Event()

    def __enter__(self) -> "_FakeExperiment":
        """Enter the experiment context."""
        return self

    def __exit__(self, *exc_info) -> bool:
        """Record the waited-on state and print the cleanup output, like nemo-run."""
        print(self._exit_output)
        self.jobs[0].state = self._recorded_state
        return False

    def add(self, tasks: list, tail_logs: bool, name: str) -> str:
        """Register the attempt's single job."""
        self.jobs.append(SimpleNamespace(id=name, state=AppState.UNSUBMITTED))
        return name

    def dryrun(self, log: bool) -> None:
        """Accept the dry run."""

    def run(self, detach: bool, tail_logs: bool, sequential: bool) -> None:
        """Stream the attempt's output, optionally until the monitor cancels it."""
        self.jobs[0].state = AppState.RUNNING
        print(self._streamed_output)
        if self._wait_for_cancel:
            assert self._cancelled.wait(timeout=10), "flaky-failure monitor never cancelled"

    def status(self, return_dict: bool) -> dict:
        """Report the re-queried state and overwrite the recorded one, like nemo-run."""
        reported_state = self._reported_states[
            min(self.status_calls, len(self._reported_states) - 1)
        ]
        self.status_calls += 1
        self.jobs[0].state = reported_state
        return {self.jobs[0].id: {"status": reported_state}}

    def cancel(self, job_id: str) -> None:
        """Cancel the attempt."""
        self._cancelled.set()


class _FakeClock:
    """Stands in for the launcher's ``time`` module; time advances only on sleep."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps = []

    def monotonic(self) -> float:
        """Return the current fake time."""
        return self.now

    def sleep(self, seconds: float) -> None:
        """Advance the fake time instead of blocking."""
        self.sleeps.append(seconds)
        self.now += seconds


def _launch(
    monkeypatch, tmp_path, attempts: list[_FakeExperiment], clock: Optional[_FakeClock] = None
) -> tuple[int, int]:
    """Run the launcher against fake attempts.

    Args:
        monkeypatch: Pytest fixture used to swap nemo-run, the recipe parser and time.
        tmp_path: Empty working directory, so no stray log files are collected.
        attempts: Attempts to hand out, one per ``Experiment`` the launcher creates.
        clock: Fake time for status re-queries; a fresh one when omitted.

    Returns:
        The launcher's exit code and the number of attempts it started.
    """
    pending_attempts = list(attempts)

    def _next_attempt(*args, **kwargs) -> _FakeExperiment:
        assert pending_attempts, "launcher started more attempts than expected"
        return pending_attempts.pop(0)

    fake_run = SimpleNamespace(
        Script=Mock(), DockerExecutor=Mock(), Packager=Mock(), Experiment=_next_attempt
    )
    workload = SimpleNamespace(
        type="unit-test", spec={"test_case": "case", "name": "{test_case}", "script": "true"}
    )
    monkeypatch.setattr(launch_nemo_run_workload, "run", fake_run)
    monkeypatch.setattr(
        launch_nemo_run_workload.recipe_parser, "load_workloads", Mock(return_value=[workload])
    )
    monkeypatch.setattr(launch_nemo_run_workload, "time", clock or _FakeClock(), raising=False)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        launch_nemo_run_workload.main.callback(
            scope="unit-tests",
            model="unit-tests",
            test_case="case",
            environment="dev",
            platform="dgx_h100",
            container_image="image",
        )
    return exit_info.value.code, len(attempts) - len(pending_attempts)


def test_nccl_watchdog_timeout_is_flaky():
    log = "Watchdog caught collective operation timeout: WorkNCCL(SeqNum=281)"

    assert launch_nemo_run_workload.is_flaky_failure(log)


def test_hang_prone_flaky_failure_cancels_active_attempt():
    experiment = Mock()
    log_buffer = launch_nemo_run_workload._ThreadSafeBuffer()
    stop_event = threading.Event()
    failure_detected_event = threading.Event()
    monitor = threading.Thread(
        target=launch_nemo_run_workload._cancel_on_flaky_failure,
        args=(experiment, "task-1", log_buffer, stop_event, failure_detected_event, 0.01),
    )

    monitor.start()
    log_buffer.write("Watchdog caught collective operation timeout")
    monitor.join(timeout=1)

    assert not monitor.is_alive()
    assert failure_detected_event.is_set()
    experiment.cancel.assert_called_once_with("task-1")


def test_non_hanging_flaky_failure_does_not_cancel_active_attempt():
    experiment = Mock()
    log_buffer = launch_nemo_run_workload._ThreadSafeBuffer()
    log_buffer.write("found NaN in local forward loss calculation")
    stop_event = threading.Event()
    failure_detected_event = threading.Event()
    monitor = threading.Thread(
        target=launch_nemo_run_workload._cancel_on_flaky_failure,
        args=(experiment, "task-1", log_buffer, stop_event, failure_detected_event, 0.01),
    )

    monitor.start()
    assert not failure_detected_event.wait(timeout=0.05)
    stop_event.set()
    monitor.join(timeout=1)

    assert not monitor.is_alive()
    assert launch_nemo_run_workload.is_flaky_failure(log_buffer.getvalue())
    experiment.cancel.assert_not_called()


def test_stopped_monitor_does_not_cancel_attempt():
    experiment = Mock()
    log_buffer = launch_nemo_run_workload._ThreadSafeBuffer()
    log_buffer.write("Watchdog caught collective operation timeout")
    stop_event = threading.Event()
    stop_event.set()
    failure_detected_event = threading.Event()

    launch_nemo_run_workload._cancel_on_flaky_failure(
        experiment, "task-1", log_buffer, stop_event, failure_detected_event, poll_interval=0.01
    )

    assert not failure_detected_event.is_set()
    experiment.cancel.assert_not_called()


def test_succeeded_attempt_reported_pending_exits_without_restart(monkeypatch, tmp_path):
    """A passing attempt whose container is still being removed is not retried."""
    attempt = _FakeExperiment(
        recorded_state=AppState.SUCCEEDED,
        streamed_output="2428 passed, 118 skipped",
        exit_output=CONTAINER_REMOVAL_WARNING,
    )

    assert _launch(monkeypatch, tmp_path, [attempt]) == (0, 1)


def test_failed_attempt_with_flaky_signature_restarts(monkeypatch, tmp_path):
    """A failed attempt with a flaky signature restarts the bucket."""
    attempts = [
        _FakeExperiment(
            recorded_state=AppState.FAILED, streamed_output="Fatal Python error: Segmentation fault"
        ),
        _FakeExperiment(recorded_state=AppState.SUCCEEDED),
    ]

    assert _launch(monkeypatch, tmp_path, attempts) == (0, 2)


def test_failed_attempt_without_flaky_signature_exits_with_failure(monkeypatch, tmp_path):
    """A failed attempt with only container teardown noise fails once, without restarting."""
    attempt = _FakeExperiment(
        recorded_state=AppState.FAILED,
        streamed_output="1 failed, 2427 passed",
        exit_output=CONTAINER_REMOVAL_WARNING,
    )

    assert _launch(monkeypatch, tmp_path, [attempt]) == (1, 1)


@pytest.mark.parametrize(
    "recorded_state",
    [
        AppState.UNKNOWN,
        AppState.PENDING,
        AppState.RUNNING,
        AppState.SUBMITTED,
        AppState.UNSUBMITTED,
        AppState.CANCELLED,
    ],
)
def test_attempt_not_failed_exits_with_failure_without_restart(
    monkeypatch, tmp_path, recorded_state
):
    """An attempt that did not reach FAILED is never retried, even with a flaky signature."""
    attempt = _FakeExperiment(
        recorded_state=recorded_state, streamed_output="Fatal Python error: Segmentation fault"
    )

    assert _launch(monkeypatch, tmp_path, [attempt]) == (1, 1)


def test_unrecorded_state_is_requeried_until_terminal(monkeypatch, tmp_path):
    """A wait that recorded no terminal state is settled by re-querying the status."""
    clock = _FakeClock()
    attempt = _FakeExperiment(
        recorded_state=AppState.RUNNING,
        reported_states=(AppState.PENDING, AppState.SUCCEEDED),
        streamed_output="2428 passed, 118 skipped",
    )

    assert _launch(monkeypatch, tmp_path, [attempt], clock) == (0, 1)
    assert attempt.status_calls == 2
    assert clock.sleeps == [launch_nemo_run_workload._STATUS_REQUERY_INTERVAL_SECONDS]


def test_unrecorded_state_that_never_settles_fails_without_restart(monkeypatch, tmp_path):
    """A status that never turns terminal fails the job after a bounded re-query."""
    clock = _FakeClock()
    attempt = _FakeExperiment(
        recorded_state=AppState.RUNNING, streamed_output="Fatal Python error: Segmentation fault"
    )

    assert _launch(monkeypatch, tmp_path, [attempt], clock) == (1, 1)
    timeout = launch_nemo_run_workload._STATUS_REQUERY_TIMEOUT_SECONDS
    interval = launch_nemo_run_workload._STATUS_REQUERY_INTERVAL_SECONDS
    assert timeout <= clock.now < timeout + interval


def test_attempt_cancelled_by_flaky_monitor_restarts(monkeypatch, tmp_path):
    """An attempt the flaky-failure monitor cancelled restarts, whatever state it recorded."""
    attempts = [
        _FakeExperiment(
            recorded_state=AppState.UNKNOWN,
            streamed_output="Watchdog caught collective operation timeout",
            wait_for_cancel=True,
        ),
        _FakeExperiment(recorded_state=AppState.SUCCEEDED),
    ]

    assert _launch(monkeypatch, tmp_path, attempts) == (0, 2)
