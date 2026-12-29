# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Fresh-process runner for tokenizer initialization tests, including spawned workers."""

import contextlib
import importlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

_PARALLELISM = "TOKENIZERS_PARALLELISM"
_INITIAL_VALUE = os.environ.get(_PARALLELISM)

_START = time.monotonic()
preprocess_data = importlib.import_module("tools.preprocess_data")
_IMPORT_SECONDS = time.monotonic() - _START
_VALUE_AFTER_IMPORT = os.environ.get(_PARALLELISM)
_BUILD_TOKENIZER = preprocess_data.build_tokenizer


def _record_tokenizer(args):
    # Observe before delegating to the real builder. Assertions belong in the
    # controller: raising in a Pool initializer can cause endless respawning.
    path = Path(args.observation_dir) / f"{os.getpid()}.json"
    path.write_text(json.dumps({"parallelism": os.environ.get(_PARALLELISM)}))
    return _BUILD_TOKENIZER(args)


# Install this observer in each fresh interpreter, not just in the parent.
preprocess_data.build_tokenizer = _record_tokenizer


def _read_parallelism():
    return os.environ.get(_PARALLELISM)


@contextlib.contextmanager
def _timed(stage: str):
    """Print when a stage starts and how long it took, to tell slow starts from hangs.

    The start line names the stuck stage even if the test kills this process group.
    """
    print(f"{stage}: started", flush=True)
    start = time.monotonic()
    try:
        yield
    finally:
        print(f"{stage}: {time.monotonic() - start:.1f} s", flush=True)


def _check_observations(directory: Path, expected: str, count: int) -> None:
    observations = list(directory.glob("*.json"))
    assert len(observations) == count, sorted(path.name for path in observations)
    for path in observations:
        assert json.loads(path.read_text())["parallelism"] == expected, path.read_text()


def main(
    start_method: str,
    directory: Path,
    expected: str,
    child_timeout: float,
    tokenizer_args: list[str],
) -> None:
    """Exercise an independent worker and a partition with a nested worker pool."""
    print(f"Import of tools.preprocess_data: {_IMPORT_SECONDS:.1f} s", flush=True)
    assert _VALUE_AFTER_IMPORT == _INITIAL_VALUE, "Import changed tokenizer parallelism"
    mp.set_start_method(start_method)
    # Prime the forkserver while the setting is still unset. This also proves
    # the selected context starts workers with the initial value.
    with _timed("Initialization (first worker)"), mp.Pool(1) as pool:
        assert pool.apply_async(_read_parallelism).get(timeout=child_timeout) == _INITIAL_VALUE

    worker_dir = directory / "worker"
    worker_dir.mkdir()
    input_path = directory / "input.jsonl"
    prefix = str(directory / "tokens")
    sys.argv = [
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
        *tokenizer_args,
    ]
    args = preprocess_data.get_args()
    assert os.environ.get(_PARALLELISM) == _INITIAL_VALUE
    args.observation_dir = str(worker_dir)
    document = json.dumps({"text": "1 2"})
    encoder = preprocess_data.Encoder(args)
    # Exercise this path independently so a partition's default cannot mask
    # removal of the worker-local default under fork or spawn.
    with (
        _timed("Encoding (independent worker)"),
        mp.Pool(1, initializer=encoder.initializer) as pool,
    ):
        ids, lengths, _ = pool.apply_async(encoder.encode, (document,)).get(timeout=child_timeout)
    assert ids == {"text": [1, 2]}, ids
    assert lengths == {"text": [2]}, lengths
    _check_observations(worker_dir, expected, 1)
    assert os.environ.get(_PARALLELISM) == _INITIAL_VALUE

    partition_dir = directory / "partition"
    partition_dir.mkdir()
    args.observation_dir = str(partition_dir)
    input_path.write_text(document + "\n")
    partition = preprocess_data.Partition(args, workers=1)
    process = mp.Process(target=partition.process_json_file, args=((str(input_path), prefix),))
    with _timed("Partition (process and nested worker)"):
        process.start()
        try:
            process.join(timeout=child_timeout)
            assert not process.is_alive(), f"Partition did not finish in {child_timeout} s"
            assert process.exitcode == 0, f"Partition exit code {process.exitcode}"
        finally:
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
    _check_observations(partition_dir, expected, 2)
    assert (partition_dir / f"{process.pid}.json").exists(), "Partition built no tokenizer"
    assert os.environ.get(_PARALLELISM) == _INITIAL_VALUE

    dataset = preprocess_data.indexed_dataset.IndexedDataset(f"{prefix}_text_document")
    assert len(dataset) == 1, len(dataset)
    assert dataset[0].tolist() == [1, 2], dataset[0].tolist()
    assert dataset.sequence_lengths.tolist() == [2], dataset.sequence_lengths.tolist()
    assert dataset.document_indices.tolist() == [0, 1], dataset.document_indices.tolist()


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3], float(sys.argv[4]), sys.argv[5:])
