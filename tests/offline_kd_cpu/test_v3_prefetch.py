# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Replay byte/resharding and bounded I/O lifecycle tests; no CUDA initialization."""

import contextlib
import importlib
import os
import threading
import time
import types

import pytest
import torch
from test_v3 import Storage, groups, reader, replay, write_cache

prefetch = importlib.import_module('offline_kd_cpu.v3_prefetch')


def remote(storage):
    """A byte-exact local stand-in, not a test of MSC's download locking."""

    @contextlib.contextmanager
    def open_file(path, mode='rb', **kwargs):
        with open(path, mode) as stream:
            yield types.SimpleNamespace(read=stream.read, resolve_filesystem_path=lambda: path)

    def read_bytes(path, byte_range):
        with open(path, 'rb') as stream:
            stream.seek(byte_range.offset)
            return stream.read(byte_range.size)

    storage.remote = True
    storage.backend = types.SimpleNamespace(open=open_file)
    client = types.SimpleNamespace(
        read=read_bytes, _cache_manager=types.SimpleNamespace(_cache_line_size=128)
    )
    storage._client = lambda name: (client, storage.path(name))
    return storage


@pytest.mark.parametrize('passes', [1, 2])
@pytest.mark.parametrize('teacher_dp', [1, 2])
@pytest.mark.parametrize('mode', ['file', 'progressive'])
def test_2x_4x_exact_replay_bytes_and_rows(tmp_path, teacher_dp, mode, passes):
    storage, metadata = write_cache(tmp_path, dp=teacher_dp, mbs=1, gbs=8, iterations=4)
    spans = groups(storage, metadata)
    for rank in range(4):
        expected = replay.ReplayIterator(
            reader(Storage(str(tmp_path)), metadata, passes=passes),
            consumed=0,
            dp_rank=rank,
            dp_size=4,
            micro_batch_size=1,
            seq_length=8,
            num_microbatches=lambda: 2,
        )
        actual = replay.ReplayIterator(
            replay.ReplayReader(
                remote(Storage(str(tmp_path))),
                metadata,
                spans,
                io_mode=mode,
                io_budget_bytes=8192,
                passes=passes,
            ),
            consumed=0,
            dp_rank=rank,
            dp_size=4,
            micro_batch_size=1,
            seq_length=8,
            num_microbatches=lambda: 2,
        )
        try:
            for _ in range(8 * passes):
                a, b = next(expected), next(actual)
                assert a.keys() == b.keys()
                for key in a:
                    if isinstance(a[key], torch.Tensor):
                        assert torch.equal(a[key], b[key]), key
                    elif (
                        isinstance(a[key], list) and a[key] and isinstance(a[key][0], torch.Tensor)
                    ):
                        assert all(torch.equal(x, y) for x, y in zip(a[key], b[key])), key
                    else:
                        assert a[key] == b[key], key
        finally:
            expected.close()
            actual.close()
        assert actual.reader.io.requests == {}


def test_releases_file_handle_and_speculative_budget(tmp_path):
    path = tmp_path / 'part'
    path.write_bytes(b'abcdefgh')
    source = remote(Storage(str(tmp_path)))
    io = prefetch.ReplayPrefetch(source, 'file', workers=1, budget_bytes=4)
    io.plan([{'path': 'part', 'size': 8}, {'path': 'next', 'size': 8}])
    try:
        handle = io.open('part')
        fd = handle.fd
        assert handle.read(1, 3) == b'bcd'
        assert ('next', None) not in io.requests
        handle.close()
        assert not io.requests and io.reserved == 0
        with pytest.raises(OSError):
            os.fstat(fd)
    finally:
        io.close()


def test_demand_overtakes_queued_speculation(tmp_path):
    source = remote(Storage(str(tmp_path)))
    for name in ('a', 'b', 'c'):
        (tmp_path / name).write_bytes(b'x')
    started = threading.Event()
    release = threading.Event()
    order = []
    io = prefetch.ReplayPrefetch(source, 'file', workers=1, budget_bytes=10)
    original = io._materialize

    def materialize(name):
        order.append(name)
        if name == 'a':
            started.set()
            assert release.wait(3)
        return original(name)

    io._materialize = materialize
    io.plan([{'path': 'a', 'size': 1}, {'path': 'b', 'size': 1}])
    io.plan([{'path': 'c', 'size': 1}])
    handles = []
    first = threading.Thread(target=lambda: handles.append(io.open('a')))
    second = threading.Thread(target=lambda: handles.append(io.open('c')))
    try:
        first.start()
        assert started.wait(2)
        second.start()
        end = time.monotonic() + 2
        while ('c', None) not in io.requests and time.monotonic() < end:
            time.sleep(0.001)
        assert ('c', None) in io.requests
        release.set()
        first.join(2)
        second.join(2)
        io.pool.submit(lambda: None).result(timeout=2)
        assert order == ['a', 'c', 'b']
        assert len(handles) == 2
    finally:
        release.set()
        first.join(3)
        if second.ident is not None:
            second.join(3)
        for handle in handles:
            handle.close()
        io.close()


def test_failure_and_invalid_configuration(tmp_path):
    source = remote(Storage(str(tmp_path)))
    with pytest.raises(ValueError):
        prefetch.ReplayPrefetch(source, 'file', budget_bytes=0)
    io = prefetch.ReplayPrefetch(source, 'file')
    io.plan([{'path': 'missing', 'size': 1}])
    try:
        with pytest.raises(FileNotFoundError):
            io.open('missing')
    finally:
        io.close()


def test_ready_demand_preserves_existing_lookahead(tmp_path):
    from concurrent.futures import Future

    source = remote(Storage(str(tmp_path)))
    io = prefetch.ReplayPrefetch(source, "file", workers=1, budget_bytes=10)
    hit, queued = Future(), Future()
    hit.set_result("cached")
    io.requests[("a", None)] = prefetch._Request(hit, 1, True)
    io.requests[("b", None)] = prefetch._Request(queued, 1, False)
    io.reserved = 2
    try:
        with io.lock:
            assert io._submit(("a", None), 1, lambda: None, True) is hit
        assert not queued.cancelled()
    finally:
        io.close()
    assert io.reserved == 0


@pytest.mark.parametrize("teacher_dp", [2, 4])
def test_lower_student_dp_rebalances_queues_without_changing_samples(tmp_path, teacher_dp):
    storage, metadata = write_cache(tmp_path, dp=teacher_dp, mbs=1, gbs=8, iterations=4)
    spans = groups(storage, metadata)
    expected = replay.ReplayIterator(
        reader(Storage(str(tmp_path)), metadata),
        consumed=0,
        dp_rank=0,
        dp_size=1,
        micro_batch_size=1,
        seq_length=8,
        num_microbatches=lambda: 8,
    )
    actual = replay.ReplayIterator(
        replay.ReplayReader(
            remote(Storage(str(tmp_path))), metadata, spans, io_mode="file", prefetch_depth=0
        ),
        consumed=0,
        dp_rank=0,
        dp_size=1,
        micro_batch_size=1,
        seq_length=8,
        num_microbatches=lambda: 8,
    )
    try:
        for _ in range(32):
            a, b = next(expected), next(actual)
            assert a.keys() == b.keys()
            for key in a:
                if isinstance(a[key], torch.Tensor):
                    assert torch.equal(a[key], b[key]), key
                elif isinstance(a[key], list) and a[key] and isinstance(a[key][0], torch.Tensor):
                    assert all(torch.equal(x, y) for x, y in zip(a[key], b[key])), key
                else:
                    assert a[key] == b[key], key
        assert len(actual.reader.lanes) == teacher_dp
        assert {lane.queue.maxsize for lane in actual.reader.lanes.values()} == {8 // teacher_dp}
    finally:
        expected.close()
        actual.close()
    assert not actual.reader.io.requests


def test_automatic_file_budget_allows_current_and_next_large_parts(tmp_path):
    for name in ("current", "next"):
        (tmp_path / name).write_bytes(b"small fixture; indexed sizes exercise admission only")
    planned = [{"path": name, "size": 5 << 30} for name in ("current", "next")]
    source = remote(Storage(str(tmp_path)))
    auto = prefetch.ReplayPrefetch(source, "file")
    fixed = prefetch.ReplayPrefetch(source, "file", budget_bytes=8 << 30)
    try:
        for io in (auto, fixed):
            io.plan(planned)
            with io.lock:
                current = io._file("current", True)
                following = io._file("next", False)
            assert current.result() == str(tmp_path / "current")
            if io is auto:
                assert following.result() == str(tmp_path / "next")
                assert io.reserved <= io.budget
            else:
                assert following is None
    finally:
        auto.close()
        fixed.close()
