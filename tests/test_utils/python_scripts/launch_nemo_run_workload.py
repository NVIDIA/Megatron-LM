# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import collections
import io
import json
import logging
import os
import pathlib
import sys
import threading
import time
from typing import Optional

import click
import nemo_run as run
from torchx.specs import AppState, is_terminal

from tests.test_utils.python_scripts import recipe_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_STATUS_REQUERY_TIMEOUT_SECONDS = 60.0
_STATUS_REQUERY_INTERVAL_SECONDS = 5.0
_EXIT_STATUS_FILE_PATTERN = "status_*.out"
_CONTAINER_LOG_FILE_PATTERN = "log_*.out"
_CONTAINER_LOG_TAIL_LINES = 20


def is_flaky_failure(concat_allranks_logs: str) -> bool:
    """Assumes that certain keywords hint towards intermittent failures"""

    return (
        "The server socket has failed to listen on any local network address."
        in concat_allranks_logs
        or "Some NCCL operations have failed or timed out." in concat_allranks_logs
        or "Watchdog caught collective operation timeout" in concat_allranks_logs
        or "uncorrectable ECC error encountered" in concat_allranks_logs
        or "illegal memory access" in concat_allranks_logs
        or "illegal instruction" in concat_allranks_logs
        or "torch.distributed.DistNetworkError" in concat_allranks_logs
        or "Segmentation fault" in concat_allranks_logs
        or "found NaN in" in concat_allranks_logs
        or "For debugging consider passing CUDA_LAUNCH_BLOCKING=1" in concat_allranks_logs
        or "double free or corruption" in concat_allranks_logs
        or "Call to CUDA function failed." in concat_allranks_logs
        or "Connection reset by peer" in concat_allranks_logs
        or "invalid pointer" in concat_allranks_logs
        or "malloc(): unaligned tcache chunk detected" in concat_allranks_logs
        or "zmq.error.ZMQError: Address already in use" in concat_allranks_logs
        or "We couldn't connect to 'https://huggingface.co'" in concat_allranks_logs
        or "Unpack failed: incomplete input" in concat_allranks_logs
        or "The read operation timed out" in concat_allranks_logs
        or "Read timed out" in concat_allranks_logs
        or "TimeoutError" in concat_allranks_logs
        or "Connection broken" in concat_allranks_logs
        or "Temporary failure in name resolution" in concat_allranks_logs
        or "unspecified launch failure" in concat_allranks_logs
        or "free(): corrupted unsorted chunks" in concat_allranks_logs
        or "Segfault encountered" in concat_allranks_logs
        or "The following metrics failed" in concat_allranks_logs
    )


def _is_hang_prone_flaky_failure(concat_allranks_logs: str) -> bool:
    """Return whether a streamed failure may prevent the attempt from exiting."""
    return "Watchdog caught collective operation timeout" in concat_allranks_logs


class _ThreadSafeBuffer:
    """Collect output shared between the log tailer and flaky-failure monitor."""

    def __init__(self):
        self._buffer = io.StringIO()
        self._lock = threading.Lock()

    def write(self, data: str) -> None:
        """Append log output to the buffer."""
        with self._lock:
            self._buffer.write(data)

    def flush(self) -> None:
        """Provide the stream interface expected by the tee wrapper."""

    def getvalue(self) -> str:
        """Return a consistent snapshot of the buffered output."""
        with self._lock:
            return self._buffer.getvalue()


def _cancel_on_flaky_failure(
    experiment: run.Experiment,
    job_id: str,
    log_buffer: _ThreadSafeBuffer,
    stop_event: threading.Event,
    failure_detected_event: threading.Event,
    poll_interval: float = 1.0,
) -> None:
    """Cancel an active attempt as soon as its streamed logs show a flaky failure."""
    while not stop_event.wait(poll_interval):
        if _is_hang_prone_flaky_failure(log_buffer.getvalue()):
            logger.warning(
                "Detected flaky failure while job is running; cancelling current attempt."
            )
            failure_detected_event.set()
            experiment.cancel(job_id)
            return


def _collect_failure_logs(workdir: pathlib.Path) -> list[str]:
    """Reads every log file that may carry a flaky-failure signature.

    The per-rank ``attempt_0/*/std*.log`` files only contain torchrun training
    output. The golden-value comparison runs in ``run_ci_test.sh`` and emits its
    assertion (e.g. ``The following metrics failed``) to the nemo-run task log,
    which lives outside that per-rank tree. Globbing both ensures harness-side
    failures are seen by ``is_flaky_failure`` and therefore eligible for retry.

    Args:
        workdir: Working directory under which nemo-run writes all log files.

    Returns:
        The concatenated lines of every discovered log file, deduplicated by
        resolved path to avoid double-counting overlapping globs.
    """
    seen_paths = set()
    collected_lines: list[str] = []
    for pattern in ("**/attempt_0/*/std*.log", "**/*.log"):
        for log_file_path in workdir.glob(pattern):
            resolved = log_file_path.resolve()
            if resolved in seen_paths or not log_file_path.is_file():
                continue
            seen_paths.add(resolved)
            try:
                with open(log_file_path, "r", errors="replace") as f:
                    collected_lines.extend(f.readlines())
            except OSError as error:
                logger.warning("Could not read log file %s: %s", log_file_path, error)
    return collected_lines


def _recorded_attempt_state(experiment: run.Experiment, job_id: str) -> AppState:
    """Returns the state nemo-run recorded for a job when it finished waiting on it.

    Leaving the experiment context waits on every job and stores the state it logs
    as ``Job <app_id> finished: <state>`` on the job. ``Experiment.status`` cannot
    judge the attempt: it re-queries Docker, which reports a container that is still
    being auto-removed as ``PENDING``, and it overwrites the recorded state with
    that answer. Read this before anything calls ``Experiment.status``.

    Args:
        experiment: Experiment whose context has exited after running the attempt.
        job_id: Identifier ``Experiment.add`` returned for the attempt's job.

    Returns:
        The terminal state once the wait completed. If the wait raised, nemo-run
        keeps the snapshot its exit path took before waiting, typically ``RUNNING``.
    """
    return next(job.state for job in experiment.jobs if job.id == job_id)


def _requeried_attempt_state(experiment: run.Experiment, job_id: str) -> AppState:
    """Polls ``Experiment.status`` until it reports a terminal state for the job.

    Docker reports a container that is still being auto-removed as ``PENDING``;
    once it is gone, nemo-run reads the exit code the job wrote instead. Polls
    every ``_STATUS_REQUERY_INTERVAL_SECONDS`` for at most
    ``_STATUS_REQUERY_TIMEOUT_SECONDS``, using this module's ``time`` so tests can
    replace the clock.

    Args:
        experiment: Experiment whose context has exited after running the attempt.
        job_id: Identifier ``Experiment.add`` returned for the attempt's job.

    Returns:
        The first terminal state reported, or the last state seen once the timeout
        has passed.
    """
    deadline = time.monotonic() + _STATUS_REQUERY_TIMEOUT_SECONDS
    while True:
        state = experiment.status(return_dict=True)[job_id]["status"]
        if is_terminal(state) or time.monotonic() >= deadline:
            return state
        time.sleep(_STATUS_REQUERY_INTERVAL_SECONDS)


def _nemo_run_attempt_state(experiment: run.Experiment, job_id: str) -> AppState:
    """Returns nemo-run's final state for the attempt, re-querying if the wait did not record one.

    Args:
        experiment: Experiment whose context has exited after running the attempt.
        job_id: Identifier ``Experiment.add`` returned for the attempt's job.

    Returns:
        The terminal state the wait recorded, otherwise the re-queried state,
        which is non-terminal only if the re-query timed out.
    """
    recorded_state = _recorded_attempt_state(experiment, job_id)
    if is_terminal(recorded_state):
        return recorded_state

    logger.warning(
        f"Job wait recorded no terminal status ({recorded_state}); re-querying for up to "
        f"{_STATUS_REQUERY_TIMEOUT_SECONDS:.0f}s."
    )
    return _requeried_attempt_state(experiment, job_id)


def _attempt_job_dir(experiment: run.Experiment, job_id: str) -> pathlib.Path:
    """Returns the host directory nemo-run mounts into the attempt's containers as ``/nemo_run``.

    Args:
        experiment: Experiment that ran the attempt.
        job_id: Identifier ``Experiment.add`` returned for the attempt's job.

    Returns:
        The job directory of the attempt's executor.
    """
    return pathlib.Path(next(job.executor.job_dir for job in experiment.jobs if job.id == job_id))


def _read_exit_code(status_file: pathlib.Path) -> Optional[int]:
    """Parses the exit code a container recorded in its nemo-run status file.

    nemo-run's Docker executor runs every container as ``bash -c "<task> | tee ...;
    printf '{"id": ..., "exit_code": "<code>"}' > /nemo_run/status_<container>.out;
    exit <code>"``, so the file holds the task's own exit code. Cancelling a job
    writes exit code ``1`` to the same file.

    Args:
        status_file: Status file in the attempt's job directory.

    Returns:
        The recorded exit code, or None if the file cannot be read or parsed.
    """
    try:
        return int(json.loads(status_file.read_text())["exit_code"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _container_exit_codes(job_dir: pathlib.Path) -> dict[str, Optional[int]]:
    """Returns the exit code every container of the attempt recorded, by status file name.

    Args:
        job_dir: Job directory of the attempt.

    Returns:
        One entry per status file, None for a file that could not be parsed; empty
        if no container recorded an exit code, e.g. because it was killed.
    """
    return {
        status_file.name: _read_exit_code(status_file)
        for status_file in sorted(job_dir.glob(_EXIT_STATUS_FILE_PATTERN))
    }


def _has_exit_codes(exit_codes: dict[str, Optional[int]]) -> bool:
    """Returns whether every container of the attempt recorded a readable exit code.

    Args:
        exit_codes: Exit codes the attempt's containers recorded, by status file name.

    Returns:
        True if there is at least one status file and every one of them parsed.
    """
    return bool(exit_codes) and None not in exit_codes.values()


def _judge_attempt(nemo_run_state: AppState, exit_codes: dict[str, Optional[int]]) -> AppState:
    """Returns the attempt's verdict, letting the containers' exit codes overturn a non-success.

    nemo-run judges a Docker job by the container while Docker still lists it, and
    maps the ``dead`` state, which Docker reports when it fails to remove an exited
    container, to ``FAILED`` whatever the exit code was. The exit code the task
    recorded is what tells whether it passed. A ``SUCCEEDED`` state stands, though:
    nemo-run reports it only for a container that exited with code 0 or whose
    status file held 0, and a cancel that lands after the container exited can
    still overwrite that file with exit code 1.

    Args:
        nemo_run_state: State nemo-run recorded or re-queried for the attempt.
        exit_codes: Exit codes the attempt's containers recorded, by status file name.

    Returns:
        ``SUCCEEDED`` if nemo-run reported it or every container recorded exit code 0,
        ``FAILED`` if any container recorded another code, and nemo-run's state if
        an exit code is missing.
    """
    if nemo_run_state == AppState.SUCCEEDED or not _has_exit_codes(exit_codes):
        return nemo_run_state
    if all(exit_code == 0 for exit_code in exit_codes.values()):
        return AppState.SUCCEEDED
    return AppState.FAILED


def _format_exit_codes(exit_codes: dict[str, Optional[int]]) -> str:
    """Renders exit codes by status file name for the job log.

    Args:
        exit_codes: Exit codes the attempt's containers recorded, by status file name.

    Returns:
        ``<status file>=<exit code>`` pairs, ``unreadable`` for a file that did not
        parse, or ``none`` if no container recorded an exit code.
    """
    if not exit_codes:
        return "none"
    return ", ".join(
        f"{name}={'unreadable' if exit_code is None else exit_code}"
        for name, exit_code in exit_codes.items()
    )


def _log_attempt_evidence(
    job_dir: pathlib.Path,
    nemo_run_state: AppState,
    exit_codes: dict[str, Optional[int]],
    verdict: AppState,
) -> None:
    """Logs the final-state evidence the attempt was judged by.

    Args:
        job_dir: Job directory the exit codes were read from.
        nemo_run_state: State nemo-run recorded or re-queried for the attempt.
        exit_codes: Exit codes the attempt's containers recorded, by status file name.
        verdict: State the launcher judged the attempt to have reached.
    """
    logger.info(
        f"Attempt evidence: nemo-run state {nemo_run_state}; container exit codes "
        f"{_format_exit_codes(exit_codes)}."
    )
    if not _has_exit_codes(exit_codes):
        logger.warning(
            f"No readable container exit code in {job_dir}; judging the attempt by "
            f"nemo-run's state {nemo_run_state}."
        )
    elif verdict != nemo_run_state:
        logger.warning(
            f"nemo-run reported {nemo_run_state}, but the containers' exit codes say "
            f"{verdict}; judging the attempt by the exit codes."
        )


def _log_container_output_tail(job_dir: pathlib.Path) -> None:
    """Prints the last lines each container of the attempt wrote to its nemo-run log file.

    The container tees its combined output into ``/nemo_run/log_<container>.out``
    itself, so the file keeps the final lines, such as the command that failed,
    even if the streamed Docker log dropped them when the container exited.

    Args:
        job_dir: Job directory of the attempt.
    """
    for log_file in sorted(job_dir.glob(_CONTAINER_LOG_FILE_PATTERN)):
        try:
            with open(log_file, "r", errors="replace") as f:
                tail = list(collections.deque(f, maxlen=_CONTAINER_LOG_TAIL_LINES))
        except OSError as error:
            logger.warning(f"Could not read {log_file}: {error}")
            continue
        logger.info(f"Last {len(tail)} lines of {log_file.name}:")
        print("".join(tail), flush=True)


def _attempt_state(experiment: run.Experiment, job_id: str) -> AppState:
    """Returns the attempt's final state, judged by its containers' exit codes when recorded.

    Logs the evidence it judged by, and for an attempt that did not succeed also
    the tail of each container's own log file.

    Args:
        experiment: Experiment whose context has exited after running the attempt.
        job_id: Identifier ``Experiment.add`` returned for the attempt's job.

    Returns:
        The verdict from the exit codes the attempt's containers recorded, otherwise
        nemo-run's state, which is non-terminal only if its re-query timed out.
    """
    nemo_run_state = _nemo_run_attempt_state(experiment, job_id)
    job_dir = _attempt_job_dir(experiment, job_id)
    exit_codes = _container_exit_codes(job_dir)
    verdict = _judge_attempt(nemo_run_state, exit_codes)
    _log_attempt_evidence(job_dir, nemo_run_state, exit_codes, verdict)
    if verdict != AppState.SUCCEEDED:
        _log_container_output_tail(job_dir)
    return verdict


def _is_retryable_failure(
    attempt_state: AppState, cancelled_as_flaky: bool, concat_allranks_logs: str
) -> bool:
    """Returns whether an unsuccessful attempt should restart the whole bucket.

    Args:
        attempt_state: Verdict the launcher reached for the attempt, from its
            containers' exit codes or nemo-run's state.
        cancelled_as_flaky: Whether the flaky-failure monitor cancelled the attempt.
        concat_allranks_logs: Streamed output and log files of the attempt.

    Returns:
        True for an attempt the monitor cancelled, or for one that reached
        ``FAILED`` with a flaky-failure signature in its logs.
    """
    return cancelled_as_flaky or (
        attempt_state == AppState.FAILED and is_flaky_failure(concat_allranks_logs)
    )


@click.command()
@click.option("--scope", required=True, type=str, help="Scope of the workload")
@click.option("--model", required=True, type=str, help="Model of the workload")
@click.option("--test-case", required=True, type=str, help="Test case of the workload")
@click.option("--environment", required=True, type=str, help="Environment of the workload")
@click.option("--platform", required=True, type=str, help="Platform of the workload")
@click.option("--container-image", required=True, type=str, help="Container image of the workload")
@click.option(
    "--n-repeat", required=False, type=int, help="Number of times to repeat the workload", default=1
)
@click.option("--data-dir", required=False, type=str, help="Data directory of the workload")
@click.option("--hf-home", required=False, type=str, help="HF home directory of the workload")
@click.option("--tag", required=False, type=str, help="Tag of the workload")
@click.option(
    "--unit-testmon-mode",
    type=click.Choice(["full", "enforce", "preselected", "baseline"]),
    default="full",
    show_default=True,
    help="Selective unit-test mode.",
)
@click.option(
    "--enable-lightweight-mode",
    is_flag=True,
    show_default=True,
    required=False,
    type=bool,
    default=False,
    help="To enable lightweight mode",
)
@click.option(
    "--cadence",
    required=False,
    type=str,
    default=None,
    help=(
        "Trigger cadence to filter tests by (pr|nightly|mergegroup). "
        "Empty/unset disables the cadence filter."
    ),
)
def main(
    scope,
    model,
    test_case,
    environment,
    platform,
    container_image,
    n_repeat: int = 1,
    data_dir: Optional[str] = None,
    hf_home: Optional[str] = None,
    tag: Optional[str] = None,
    unit_testmon_mode: str = "full",
    enable_lightweight_mode: Optional[bool] = False,
    cadence: Optional[str] = None,
):
    cadence_arg = cadence or None

    # A scoped run can borrow the platform's catch-all recipe while collecting only test_case.
    recipe_bucket = os.environ.get("UNIT_TEST_RECIPE_BUCKET") if scope == "unit-tests" else None
    workloads = recipe_parser.load_workloads(
        container_image="none",
        scope=scope,
        model=model,
        test_case=recipe_bucket or test_case,
        environment=environment,
        container_tag="none",
        platform=platform,
        tag=tag,
        cadence=cadence_arg,
    )

    workloads = [workload for workload in workloads if workload.type != "build"]

    assert len(workloads) == 1, f"Expected exactly one workload, got {len(workloads)}"

    workload = workloads[0]
    magic_values = dict(workload.spec)
    magic_values["assets_dir"] = "/opt/megatron-lm/assets_dir"
    magic_values["artifacts_dir"] = "/opt/megatron-lm/artifacts_dir"
    magic_values["environment"] = environment
    magic_values["n_repeat"] = n_repeat
    magic_values["test_case"] = test_case
    magic_values["name"] = workload.spec["name"].format(**magic_values)
    workload.spec["script"] = workload.spec["script"].format(**magic_values)

    inline_script = run.Script(inline=workload.spec["script"])

    cpu_unit_tests = scope == "unit-tests" and os.environ.get("UNIT_TEST_RUNNER") == "cpu"
    artifacts = []
    artifacts.append(f"{os.getcwd()}:/opt/megatron-lm")
    if data_dir:
        artifacts.append(f"{pathlib.Path(data_dir)}:/mnt/artifacts")
    # The shared HF cache is mounted only on GPU hosts.
    if hf_home and not cpu_unit_tests:
        artifacts.append(f"{pathlib.Path(hf_home)}:/mnt/hf_home")

    executor = run.DockerExecutor(
        container_image=container_image,
        num_gpus=0 if cpu_unit_tests else -1,
        runtime="runc" if cpu_unit_tests else "nvidia",
        ipc_mode="host",
        shm_size="30g",
        env_vars={
            "PYTHONUNBUFFERED": "1",
            "UNIT_TESTMON_MODE": unit_testmon_mode,
            "FORCE_COLOR": "1",
            "TERM": "xterm-256color",
            "OUTPUT_PATH": os.getcwd(),
            "ENABLE_LIGHTWEIGHT_MODE": str(enable_lightweight_mode).lower(),
            "N_REPEAT": str(n_repeat),
            "CLUSTER": "dgxh100_dgxc",
            "NCCL_DEBUG": "INFO",
            "NCCL_DEBUG_FILE": "/opt/megatron-lm/assets_dir/logs/nccl_debug.log",
            "HF_HOME": "/mnt/hf_home",
            "TRANSFORMERS_OFFLINE": "1",
        },
        packager=run.Packager(),
        volumes=artifacts,
    )
    if cpu_unit_tests:
        # run_ci_test.sh uses GPUS_PER_NODE as the torchrun process count, even on CPU.
        executor.env_vars.update(
            {
                "UNIT_TEST_RUNNER": "cpu",
                "NVIDIA_VISIBLE_DEVICES": "void",
                "CUDA_VISIBLE_DEVICES": "",
                "GPUS_PER_NODE": "1",
                "UNIT_TEST_PACK": "0",
            }
        )

    transformer_bucket = "tests/unit_tests/transformer/**/*.py"
    nonblocking_nccl_bucket = "tests/unit_tests/transformer/test_thd_correctness.py"
    cuda_graphs_bucket = "tests/unit_tests/transformer/test_cuda_graphs.py"
    if (
        scope == "unit-tests"
        and test_case in (transformer_bucket, nonblocking_nccl_bucket, cuda_graphs_bucket)
        and environment == "dev"
        and tag == "latest"
        and platform == "dgx_h100"
    ):
        if test_case == nonblocking_nccl_bucket:
            # NCCL 2.31 finalization waits for peers. Nonblocking communicators let
            # PyTorch start every communicator's finalization before waiting, avoiding
            # cyclic waits between the CP group's P2P and collective communicators (#7744).
            # Only this bucket needs it; elsewhere it races PyTorch's watchdog against
            # coalesced collectives, which hangs or segfaults a rank.
            executor.env_vars["TORCH_NCCL_USE_COMM_NONBLOCKING"] = "1"
        # All three buckets keep the NCCL finalization diagnostics.
        executor.env_vars["PYTEST_ADDOPTS"] = "-o faulthandler_timeout=600"
        executor.env_vars["TORCH_CPP_LOG_LEVEL"] = "INFO"
        executor.env_vars["NCCL_DEBUG_SUBSYS"] = "INIT,BOOTSTRAP,ENV,DESTROY"
        executor.env_vars["NCCL_DEBUG_FILE"] = (
            "/opt/megatron-lm/assets_dir/logs/nccl_debug.%h.%p.log"
        )

    n_attempts = 0
    while n_attempts < 3:
        tee_buffer = _ThreadSafeBuffer()
        original_stdout = sys.stdout
        original_stderr = sys.stderr

        class _TeeStream:
            def __init__(self, real_stream, buf):
                self._real = real_stream
                self._buf = buf

            def write(self, data):
                self._real.write(data)
                self._buf.write(data)

            def flush(self):
                self._real.flush()
                self._buf.flush()

            def __getattr__(self, name):
                return getattr(self._real, name)

        monitor_stop_event = threading.Event()
        flaky_failure_detected_event = threading.Event()
        monitor_thread = None
        sys.stdout = _TeeStream(original_stdout, tee_buffer)
        sys.stderr = _TeeStream(original_stderr, tee_buffer)
        try:
            with run.Experiment("mcore-ci-test", executor=executor, log_level="INFO") as exp:
                job_id = exp.add([inline_script], tail_logs=False, name="task-1")

                exp.dryrun(log=True)
                monitor_thread = threading.Thread(
                    target=_cancel_on_flaky_failure,
                    args=(
                        exp,
                        job_id,
                        tee_buffer,
                        monitor_stop_event,
                        flaky_failure_detected_event,
                    ),
                    daemon=True,
                )
                monitor_thread.start()
                exp.run(detach=False, tail_logs=True, sequential=False)
        finally:
            monitor_stop_event.set()
            if monitor_thread is not None:
                monitor_thread.join()
            sys.stdout = original_stdout
            sys.stderr = original_stderr

        attempt_state = _attempt_state(exp, job_id)
        if attempt_state == AppState.SUCCEEDED:
            logger.info(f"Job succeeded with status: {attempt_state}")
            sys.exit(0)

        if not is_terminal(attempt_state) and not flaky_failure_detected_event.is_set():
            logger.error(
                f"Job never reported a terminal status (last: {attempt_state}); "
                "cannot tell whether it passed, failing without restart."
            )
            sys.exit(1)

        logger.error(f"Job failed with status: {attempt_state}")
        all_ranks_all_logs = [tee_buffer.getvalue()]
        all_ranks_all_logs.extend(_collect_failure_logs(pathlib.Path(os.getcwd())))
        all_ranks_all_logs_string = "\n".join(all_ranks_all_logs)
        if _is_retryable_failure(
            attempt_state, flaky_failure_detected_event.is_set(), all_ranks_all_logs_string
        ):
            logger.warning("Detected flaky failure, attempt restart.")
            n_attempts += 1
            continue

        sys.exit(1)

    sys.exit(1)


if __name__ == "__main__":
    main()
