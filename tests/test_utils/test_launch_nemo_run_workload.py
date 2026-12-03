# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import builtins
import json
import logging
import os
import pathlib
import tempfile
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
CONTAINER_NAME = "mcore-ci-test-1-task-1-0"
PASSING_UNIT_TEST_OUTPUT = (
    "==== 26 passed, 1 skipped, 117 deselected in 90.17s ====\nWrote XML report to coverage.xml"
)


def _write_status_file(job_dir: pathlib.Path, text: str) -> None:
    """Writes the attempt container's nemo-run status file.

    Args:
        job_dir: Job directory nemo-run mounts into the container as ``/nemo_run``.
        text: File content.
    """
    (job_dir / f"status_{CONTAINER_NAME}.out").write_text(text)


def _nemo_run_status(exit_code: int) -> str:
    """Renders a status file the way nemo-run's Docker container wrapper writes it.

    Args:
        exit_code: Exit code of the container's task.

    Returns:
        The status file content.
    """
    return json.dumps({"id": "task-1-abc", "exit_code": str(exit_code)}) + "\n"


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
        exit_code: Exit code the container records in its status file before it
            exits; None if it records none, e.g. because it was killed.
        status_file_text: Raw status file content, written instead of ``exit_code``.
        container_output: Output the container tees into its own log file.
    """

    def __init__(
        self,
        recorded_state: AppState,
        reported_states: tuple[AppState, ...] = (AppState.PENDING,),
        streamed_output: str = "",
        exit_output: str = "",
        wait_for_cancel: bool = False,
        exit_code: Optional[int] = None,
        status_file_text: Optional[str] = None,
        container_output: str = "",
    ) -> None:
        self.jobs = []
        self.status_calls = 0
        self._recorded_state = recorded_state
        self._reported_states = reported_states
        self._streamed_output = streamed_output
        self._exit_output = exit_output
        self._wait_for_cancel = wait_for_cancel
        self._status_file_text = status_file_text
        if status_file_text is None and exit_code is not None:
            self._status_file_text = _nemo_run_status(exit_code)
        self._container_output = container_output
        self._cancelled = threading.Event()

    def __enter__(self) -> "_FakeExperiment":
        """Enter the experiment context."""
        return self

    def __exit__(self, *exc_info) -> bool:
        """Leave the container's files, record the waited-on state and print the cleanup output."""
        job_dir = self.jobs[0].executor.job_dir
        (job_dir / f"log_{CONTAINER_NAME}.out").write_text(self._container_output)
        if self._status_file_text is not None:
            _write_status_file(job_dir, self._status_file_text)
        print(self._exit_output)
        self.jobs[0].state = self._recorded_state
        return False

    def add(self, tasks: list, tail_logs: bool, name: str) -> str:
        """Register the attempt's single job with a fresh job directory."""
        job_dir = pathlib.Path(tempfile.mkdtemp(dir=os.getcwd()))
        executor = SimpleNamespace(job_dir=job_dir)
        self.jobs.append(SimpleNamespace(id=name, state=AppState.UNSUBMITTED, executor=executor))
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
        """Cancel the attempt, recording exit code 1 like nemo-run's Docker scheduler."""
        _write_status_file(self.jobs[0].executor.job_dir, _nemo_run_status(1))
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
        tmp_path: Working directory for the attempt's log files.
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


def test_failure_signature_split_at_file_chunk_boundary(tmp_path, monkeypatch):
    chunk_size = 128
    monkeypatch.setattr(launch_nemo_run_workload, "_FAILURE_LOG_SCAN_CHUNK_SIZE", chunk_size)
    signature = "Connection reset by peer"
    log_path = tmp_path / "task" / "attempt_0" / "rank0" / "stdout.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_text("x" * (chunk_size - 5) + signature + " trailing text")

    assert launch_nemo_run_workload._has_flaky_failure_in_logs(tmp_path)


def test_failure_signature_at_end_of_file_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr(launch_nemo_run_workload, "_FAILURE_LOG_SCAN_CHUNK_SIZE", 128)
    signature = "The following metrics failed"
    log_path = tmp_path / "task.log"
    log_path.write_text("x" * 7 + signature)

    assert launch_nemo_run_workload._has_flaky_failure_in_logs(tmp_path)


@pytest.mark.parametrize(
    ("state", "expected"), [(AppState.FAILED, (0, 2)), (AppState.CANCELLED, (1, 1))]
)
def test_archived_harness_signature_restarts_only_failed_attempts(
    tmp_path, monkeypatch, state, expected
):
    rank_log = tmp_path / "task" / "attempt_0" / "rank0" / "stdout.log"
    rank_log.parent.mkdir(parents=True)
    rank_log.write_text("training output without retry markers")
    task_log = tmp_path / "task" / "nemo-run.log"
    task_log.write_text("The following metrics failed: loss")

    attempts = [_FakeExperiment(state), _FakeExperiment(AppState.SUCCEEDED)]
    assert _launch(monkeypatch, tmp_path, attempts) == expected


def test_resolved_paths_from_overlapping_globs_are_read_once(tmp_path, monkeypatch):
    rank_log = tmp_path / "task" / "attempt_0" / "rank0" / "stdout.log"
    rank_log.parent.mkdir(parents=True)
    rank_log.write_text("ordinary output")
    alias_log = tmp_path / "task" / "alias.log"
    alias_log.symlink_to(rank_log)
    original_open = builtins.open
    opened_paths = []

    def counting_open(path, *args, **kwargs):
        if pathlib.Path(path).resolve() == rank_log.resolve():
            opened_paths.append(pathlib.Path(path))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counting_open)

    assert not launch_nemo_run_workload._has_flaky_failure_in_logs(tmp_path)
    assert len(opened_paths) == 1


def test_malformed_utf8_is_replaced_and_scanned(tmp_path):
    log_path = tmp_path / "rank.log"
    log_path.write_bytes(b"\xff\xfe" + b"illegal memory access")

    assert launch_nemo_run_workload._has_flaky_failure_in_logs(tmp_path)


def test_unreadable_log_is_ignored(tmp_path, monkeypatch, caplog):
    log_path = tmp_path / "rank.log"
    log_path.write_text("ordinary output")
    original_open = builtins.open

    def failing_open(path, *args, **kwargs):
        if pathlib.Path(path) == log_path:
            raise OSError("simulated read failure")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", failing_open)

    assert not launch_nemo_run_workload._has_flaky_failure_in_logs(tmp_path)
    assert "simulated read failure" in caplog.text


def test_all_nonflaky_logs_return_false(tmp_path):
    log_path = tmp_path / "task" / "attempt_0" / "rank0" / "stdout.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_text("normal training output\nfinished without known transient errors")

    assert not launch_nemo_run_workload._has_flaky_failure_in_logs(tmp_path)


@pytest.mark.parametrize(
    ("monitor_hit", "tee_signature"),
    [(True, ""), (False, "The server socket has failed to listen on any local network address.")],
)
def test_existing_failure_evidence_short_circuits_log_scan(
    tmp_path, monkeypatch, monitor_hit, tee_signature
):
    log_buffer = launch_nemo_run_workload._ThreadSafeBuffer()
    log_buffer.write(tee_signature)

    def unexpected_scan(_workdir):
        pytest.fail("archived logs should not be scanned after streamed failure evidence")

    monkeypatch.setattr(launch_nemo_run_workload, "_has_flaky_failure_in_logs", unexpected_scan)

    assert launch_nemo_run_workload._is_retryable_failure(
        AppState.FAILED, monitor_hit, log_buffer, tmp_path
    )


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


def test_failed_state_of_container_that_exited_zero_succeeds(monkeypatch, tmp_path, caplog):
    """A passing attempt nemo-run reports FAILED, e.g. for a dead container, is not failed."""
    caplog.set_level(logging.INFO)
    attempt = _FakeExperiment(
        recorded_state=AppState.FAILED, streamed_output=PASSING_UNIT_TEST_OUTPUT, exit_code=0
    )

    assert _launch(monkeypatch, tmp_path, [attempt]) == (0, 1)
    assert (
        f"nemo-run state FAILED; container exit codes status_{CONTAINER_NAME}.out=0" in caplog.text
    )
    assert "nemo-run reported FAILED, but the containers' exit codes say SUCCEEDED" in caplog.text


def test_failed_state_without_exit_code_still_fails(monkeypatch, tmp_path, caplog):
    """Without a recorded exit code, a FAILED state still fails the job, as before."""
    caplog.set_level(logging.INFO)
    attempt = _FakeExperiment(
        recorded_state=AppState.FAILED, streamed_output=PASSING_UNIT_TEST_OUTPUT
    )

    assert _launch(monkeypatch, tmp_path, [attempt]) == (1, 1)
    assert "container exit codes none" in caplog.text
    assert "No readable container exit code" in caplog.text


def test_nonzero_exit_code_fails_without_restart(monkeypatch, tmp_path, capsys):
    """A real test failure still fails the job and prints the tail of the container's log."""
    attempt = _FakeExperiment(
        recorded_state=AppState.FAILED,
        streamed_output="1 failed, 2427 passed",
        exit_code=1,
        container_output="1 failed\nCommand failed with exit code 1: bash run_ci_test.sh\n",
    )

    assert _launch(monkeypatch, tmp_path, [attempt]) == (1, 1)
    assert "Command failed with exit code 1: bash run_ci_test.sh" in capsys.readouterr().out


def test_nonzero_exit_code_with_flaky_signature_restarts(monkeypatch, tmp_path):
    """A failed exit code with a flaky signature restarts the bucket."""
    attempts = [
        _FakeExperiment(
            recorded_state=AppState.FAILED,
            streamed_output="Fatal Python error: Segmentation fault",
            exit_code=139,
        ),
        _FakeExperiment(recorded_state=AppState.SUCCEEDED, exit_code=0),
    ]

    assert _launch(monkeypatch, tmp_path, attempts) == (0, 2)


def test_unreadable_status_file_falls_back_to_nemo_run_state(monkeypatch, tmp_path, caplog):
    """A status file that does not parse leaves the verdict to nemo-run's state."""
    caplog.set_level(logging.INFO)
    attempt = _FakeExperiment(
        recorded_state=AppState.FAILED, streamed_output="2428 passed", status_file_text=""
    )

    assert _launch(monkeypatch, tmp_path, [attempt]) == (1, 1)
    assert f"status_{CONTAINER_NAME}.out=unreadable" in caplog.text


def test_exit_code_settles_state_that_never_turns_terminal(monkeypatch, tmp_path):
    """A recorded exit code settles an attempt whose re-queried state never turns terminal."""
    clock = _FakeClock()
    attempt = _FakeExperiment(
        recorded_state=AppState.RUNNING, streamed_output=PASSING_UNIT_TEST_OUTPUT, exit_code=0
    )

    assert _launch(monkeypatch, tmp_path, [attempt], clock) == (0, 1)


def test_succeeded_state_survives_late_cancel_status(monkeypatch, tmp_path, caplog):
    """A cancel that lands after the wait recorded SUCCEEDED does not fail or restart the job."""
    caplog.set_level(logging.INFO)
    attempt = _FakeExperiment(
        recorded_state=AppState.SUCCEEDED,
        streamed_output="Watchdog caught collective operation timeout",
        wait_for_cancel=True,
    )

    assert _launch(monkeypatch, tmp_path, [attempt]) == (0, 1)
    assert (
        f"nemo-run state SUCCEEDED; container exit codes status_{CONTAINER_NAME}.out=1"
        in caplog.text
    )


@pytest.mark.parametrize(
    "nemo_run_state, exit_codes, verdict",
    [
        (AppState.FAILED, {"status_a.out": 0}, AppState.SUCCEEDED),
        (AppState.UNKNOWN, {"status_a.out": 0}, AppState.SUCCEEDED),
        (AppState.FAILED, {"status_a.out": 1}, AppState.FAILED),
        (AppState.FAILED, {"status_a.out": 0, "status_b.out": 1}, AppState.FAILED),
        (AppState.SUCCEEDED, {"status_a.out": 1}, AppState.SUCCEEDED),
        (AppState.SUCCEEDED, {"status_a.out": 0, "status_b.out": 1}, AppState.SUCCEEDED),
        (AppState.FAILED, {}, AppState.FAILED),
        (AppState.PENDING, {}, AppState.PENDING),
        (AppState.FAILED, {"status_a.out": 0, "status_b.out": None}, AppState.FAILED),
    ],
)
def test_judge_attempt_lets_exit_codes_overturn_only_non_success(
    nemo_run_state, exit_codes, verdict
):
    """Complete exit codes decide the verdict unless nemo-run already reported SUCCEEDED."""
    assert launch_nemo_run_workload._judge_attempt(nemo_run_state, exit_codes) == verdict


@pytest.mark.parametrize(
    "text, exit_code",
    [
        ('{"id": "task-1-abc", "exit_code": "0"}\n', 0),
        ('{"id": "task-1-abc", "exit_code": "137"}\n', 137),
        ("", None),
        ('{"id": "task-1-abc"}\n', None),
        ('{"id": "task-1-abc", "exit_code": ""}\n', None),
    ],
)
def test_read_exit_code_parses_nemo_run_status_file(tmp_path, text, exit_code):
    """The status file nemo-run's container wrapper writes yields the task's exit code."""
    _write_status_file(tmp_path, text)

    assert (
        launch_nemo_run_workload._read_exit_code(tmp_path / f"status_{CONTAINER_NAME}.out")
        == exit_code
    )
