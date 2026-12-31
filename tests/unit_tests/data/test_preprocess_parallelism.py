# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Protect process-local tokenizer defaults without exhausting host thread limits."""

import json
import multiprocessing
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from megatron.core.datasets.indexed_dataset import IndexedDataset
from tools import preprocess_data

# Every test here needs one rank; the CI bucket runs this file at GPUS_PER_NODE=1.
pytestmark = pytest.mark.single_rank

_PARALLELISM = "TOKENIZERS_PARALLELISM"
# The runner's limit for each child process. Under spawn, every child re-imports
# tools.preprocess_data and torch. With 8 ranks on one host, one start took up to
# about 30 s, and the partition needs two in sequence: the partition process, then
# its pool worker. CI now runs this file at one rank, so 180 s leaves a wide margin.
_CHILD_TIMEOUT = 180
# The runner waits on children three times, and also starts itself and (under
# forkserver) the forkserver without a limit. A larger outer limit lets a slow
# child fail in the runner with a specific message.
_RUNNER_TIMEOUT = 4 * _CHILD_TIMEOUT


class _InlinePool:
    """A one-worker stand-in for multiprocessing.Pool that runs in the calling process."""

    def __init__(self, processes, initializer=None):
        assert processes == 1
        if initializer is not None:
            initializer()

    def imap(self, func, iterable, chunksize=1):
        return map(func, iterable)

    def close(self):
        pass

    def join(self):
        pass


@pytest.mark.parametrize(
    "parallelism,enable_parallelism,expected",
    [
        pytest.param(None, False, "false", id="default"),
        pytest.param("true", False, "true", id="env-true"),
        pytest.param("false", False, "false", id="env-false"),
        pytest.param(None, True, "true", id="flag"),
        pytest.param("false", True, "false", id="env-overrides-flag"),
    ],
)
def test_tokenizer_parallelism_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parallelism: str | None,
    enable_parallelism: bool,
    expected: str,
) -> None:
    """Resolve the environment and the CLI flag at each tokenizer construction."""

    def reset_environment() -> None:
        # Set first, so that monkeypatch restores the original value even though
        # the code under test then sets the variable directly.
        monkeypatch.setenv(_PARALLELISM, parallelism or "")
        if parallelism is None:
            monkeypatch.delenv(_PARALLELISM)

    observed = []
    build_tokenizer = preprocess_data.build_tokenizer

    def record_tokenizer(args):
        observed.append(os.environ.get(_PARALLELISM))
        return build_tokenizer(args)

    monkeypatch.setattr(preprocess_data, "build_tokenizer", record_tokenizer)
    monkeypatch.setattr(preprocess_data, "multiprocessing", SimpleNamespace(Pool=_InlinePool))
    # The pool initializer stores its tokenizer and splitter on the class.
    monkeypatch.setattr(preprocess_data.Encoder, "tokenizer", None, raising=False)
    monkeypatch.setattr(preprocess_data.Encoder, "splitter", None, raising=False)

    document = json.dumps({"text": "1 2"})
    input_path = tmp_path / "input.jsonl"
    input_path.write_text(document + "\n")
    prefix = str(tmp_path / "tokens")
    argv = [
        "preprocess_data.py",
        "--tokenizer-type",
        "NullTokenizer",
        "--vocab-size",
        "32",
        "--input",
        str(input_path),
        "--output-prefix",
        prefix,
        "--workers",
        "1",
    ]
    if enable_parallelism:
        argv.append("--tokenizer-parallelism")
    monkeypatch.setattr(sys, "argv", argv)
    reset_environment()
    args = preprocess_data.get_args()
    assert os.environ.get(_PARALLELISM) == parallelism, "Argument parsing changed the setting"

    # A pool worker builds its tokenizer in the initializer. Check it apart from
    # the partition, whose own default would otherwise mask the worker's.
    encoder = preprocess_data.Encoder(args)
    encoder.initializer()
    assert observed == [expected]
    ids, lengths, _ = encoder.encode(document)
    assert ids == {"text": [1, 2]}
    assert lengths == {"text": [2]}

    # A partition builds its own tokenizer, then starts a pool whose worker builds one.
    reset_environment()
    observed.clear()
    preprocess_data.Partition(args, workers=1).process_json_file((str(input_path), prefix))
    # The inline worker shares this environment, so its entry shows only that it builds
    # its tokenizer after the partition's default. The check above covers its own default.
    assert observed == [expected, expected]
    dataset = IndexedDataset(f"{prefix}_text_document")
    assert len(dataset) == 1
    assert dataset[0].tolist() == [1, 2]
    assert dataset.sequence_lengths.tolist() == [2]
    assert dataset.document_indices.tolist() == [0, 1]


def _run_preprocessing(tmp_path: Path, start_method: str, expected: str, *flags: str) -> None:
    """Run the runner in a fresh interpreter, with TOKENIZERS_PARALLELISM unset."""
    env = dict(os.environ)
    env.pop(_PARALLELISM, None)
    # Keep this test CPU-only even when launched by the distributed unit runner.
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    root = Path(__file__).resolve().parents[3]
    command = [
        sys.executable,
        "-m",
        "tests.unit_tests.data.preprocess_parallelism_runner",
        start_method,
        str(tmp_path),
        expected,
        str(_CHILD_TIMEOUT),
        *flags,
    ]
    with subprocess.Popen(
        command,
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            output, _ = process.communicate(timeout=_RUNNER_TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate(timeout=10)
            pytest.fail(f"Preprocessing timed out ({start_method}, {flags}):\n{output}")
        finally:
            # Also remove orphaned pool workers/forkservers if the controller
            # exited early. All descendants belong to this isolated session.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        # The runner prints how long each stage took; show it on success too.
        print(output)
        assert process.returncode == 0, f"Runner exited with {process.returncode}; output above"


@pytest.mark.skipif(os.name != "posix", reason="requires process-group cleanup")
@pytest.mark.parametrize("start_method", multiprocessing.get_all_start_methods())
def test_default_stays_in_worker_processes(tmp_path: Path, start_method: str) -> None:
    """Workers and partitions disable tokenizer parallelism without changing their parent."""
    _run_preprocessing(tmp_path, start_method, "false")


@pytest.mark.skipif(
    os.name != "posix" or "forkserver" not in multiprocessing.get_all_start_methods(),
    reason="requires forkserver and process-group cleanup",
)
def test_flag_reaches_workers_of_prestarted_forkserver(tmp_path: Path) -> None:
    """The CLI opt-in reaches workers forked by a server that started before parsing."""
    _run_preprocessing(tmp_path, "forkserver", "true", "--tokenizer-parallelism")
