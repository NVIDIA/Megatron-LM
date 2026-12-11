# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Full-interval shared transport, bounded memory, and incremental Arrow output."""

import multiprocessing as mp
import os
import pickle
import tempfile
import threading
import traceback
from pathlib import Path

import pyarrow as pa
import pytest

from megatron.training.distillation import v3_buffer
from megatron.training.distillation.format import arrow
from megatron.training.distillation.v3_storage import Storage
from tests.unit_tests.training.distillation.v3_test_helpers import inputs, make_record, settings


def _batch(ids, *, fractional=False):
    from megatron.training.distillation.v3_format import capture_batch

    source = inputs(ids)
    if fractional:
        source["loss_mask"][:, 1] = 0.5
    return arrow.samples_batch(
        *make_record(capture_batch(source), settings()["contract"]), vocab_size=1 << 17
    )


def _stage(connection, descriptor, directory):
    tempfile.tempdir = directory
    try:
        connection.send((True, v3_buffer.stage_shared_file(descriptor, "{}")))
    except BaseException:
        connection.send((False, traceback.format_exc()))
    finally:
        connection.close()


@pytest.mark.parametrize("method", ["spawn", "forkserver"])
def test_shared_flush_is_readable_across_processes(tmp_path, method):
    source = [_batch([i, i + 1], fractional=bool(i % 2)) for i in range(12)]
    buffer = v3_buffer.SharedFlushBuffer(max_bytes=1 << 20)
    names = []
    try:
        for batch in source:
            buffer.append(batch)
        descriptor = buffer.take()
        names = [part["name"] for part in descriptor["batches"]]
        assert all(Path("/dev/shm", name).exists() for name in names)
        assert len(pickle.dumps(descriptor)) < 16384
        context = mp.get_context(method)
        parent, child = context.Pipe()
        worker = context.Process(target=_stage, args=(child, descriptor, str(tmp_path)))
        worker.start()
        child.close()
        try:
            assert parent.poll(90), "shared-memory consumer stalled"
            success, staged = parent.recv()
            worker.join(15)
            assert worker.exitcode == 0
            assert success, staged
        finally:
            if worker.is_alive():
                worker.terminate()
                worker.join()
            parent.close()
        assert not any(Path("/dev/shm", name).exists() for name in names)
        index = staged["index"]
        schema = arrow.load_schema(index["schema"])
        expected = pa.Table.from_batches([batch.cast(schema) for batch in source])
        decoded = []
        with open(staged["local_path"], "rb") as file:
            for block in index["blocks"]:
                file.seek(block["offset"])
                raw = file.read(block["length"])
                full = arrow.read_block_bytes(schema, raw, block["length"])
                only_inputs = arrow.read_block_bytes(
                    schema, raw[: block["input_length"]], block["length"], inputs_only=True
                )
                assert only_inputs.equals(full.select(list(arrow.INPUT_COLUMNS)))
                decoded.append(full)
        assert pa.Table.from_batches(decoded).equals(expected)
        assert os.path.getsize(staged["local_path"]) == index["size"]
        os.unlink(staged["local_path"])
        buffer.append(source[0])
        second = buffer.take()
        staged = v3_buffer.stage_shared_file(second, "{}")
        assert pa.types.is_boolean(
            arrow.load_schema(staged["index"]["schema"]).field("loss_mask").type.value_type
        )
        os.unlink(staged["local_path"])
        assert buffer.take() is None
    finally:
        buffer.close()
    assert not any(Path("/dev/shm", name).exists() for name in names)


def test_current_interval_budget_error_and_cleanup():
    buffer = v3_buffer.SharedFlushBuffer(max_bytes=8192)
    try:
        for _ in range(100):
            try:
                buffer.append(_batch([0]))
            except MemoryError as error:
                assert "save-interval" in str(error)
                break
        else:
            pytest.fail("current interval grew past its byte budget")
        names = list(buffer.owned)
    finally:
        buffer.close()
    assert not any(Path("/dev/shm", name).exists() for name in names)


def test_outstanding_interval_applies_backpressure(tmp_path, monkeypatch):
    monkeypatch.setattr(v3_buffer.tempfile, "tempdir", str(tmp_path))
    batch = _batch([0, 1])
    buffer = v3_buffer.SharedFlushBuffer(max_bytes=1 << 20)
    failures, done = [], threading.Event()
    try:
        buffer.append(batch)
        buffer.max_bytes = buffer.held_bytes  # Exactly one iteration fits.
        first = buffer.take()

        def append():
            try:
                buffer.append(batch)
            except BaseException as error:
                failures.append(error)
            finally:
                done.set()

        producer = threading.Thread(target=append)
        producer.start()
        assert not done.wait(0.1)
        staged = v3_buffer.stage_shared_file(first, "{}")
        assert done.wait(5)
        producer.join()
        assert not failures
        assert buffer.held_bytes == buffer.max_bytes
        os.unlink(staged["local_path"])
    finally:
        # On failure, wake a producer waiting for abandoned shared segments.
        for name in list(buffer.owned):
            v3_buffer._unlink(name)
        if "producer" in locals():
            producer.join(5)
        buffer.close()


def test_staging_failure_preserves_owner_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(v3_buffer.tempfile, "tempdir", str(tmp_path))
    buffer = v3_buffer.SharedFlushBuffer(max_bytes=1 << 20)
    try:
        buffer.append(_batch([0]))
        descriptor = buffer.take()
        names = list(buffer.owned)

        def fail(*args):
            raise OSError("disk full")

        monkeypatch.setattr(arrow.IncrementalFileWriter, "append", fail)
        with pytest.raises(OSError, match="disk full"):
            v3_buffer.stage_shared_file(descriptor, "{}")
        assert all(Path("/dev/shm", name).exists() for name in names)
    finally:
        buffer.close()
    assert not any(Path("/dev/shm", name).exists() for name in names)


def test_storage_uploads_files_without_reading_them_into_bytes(tmp_path):
    import types

    source = tmp_path / "source.arrow"
    source.write_bytes(b"arrow data")
    remote = Storage.__new__(Storage)
    remote.root, remote.remote = "msc://profile/root", True
    calls = []
    remote.backend = types.SimpleNamespace(upload_file=lambda *args: calls.append(args))
    remote.upload_file("part.arrow", str(source))
    assert calls == [("msc://profile/root/part.arrow", str(source))]
    local = Storage(str(tmp_path / "output"))
    local.upload_file("flush/part.arrow", str(source))
    assert Path(local.path("flush/part.arrow")).read_bytes() == source.read_bytes()
    assert not list((tmp_path / "output/flush").glob("*.tmp"))
