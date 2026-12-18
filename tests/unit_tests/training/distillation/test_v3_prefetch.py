# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for whole-file v3 Replay prefetching through a stand-in MSC cache."""

import contextlib
import shutil
import threading
import time
import types
from pathlib import Path

import pytest
import torch

from megatron.training.distillation import reader as replay
from megatron.training.distillation import storage as prefetch
from tests.unit_tests.training.distillation.v3_test_helpers import (
    Storage,
    groups,
    reader,
    write_cache,
)


def _remote(storage: Storage, cache: Path):
    """Present a local cache as remote MSC storage whose file cache is the ``cache`` dir.

    Returns the storage and the names it served with ranged reads.
    """
    root = Path(storage.root)
    cache.mkdir(exist_ok=True)
    ranged = []
    read_range = Storage(storage.root).read_range

    @contextlib.contextmanager
    def open_file(path, mode="rb", prefetch_file=False):
        if not prefetch_file:
            with open(path, mode) as stream:
                yield stream
            return
        local = cache / Path(path).relative_to(root).as_posix().replace("/", "_")
        shutil.copyfile(path, local)
        with open(local, mode) as stream:
            yield types.SimpleNamespace(
                read=stream.read, resolve_filesystem_path=lambda: str(local)
            )

    def read_ranged(name, offset, size):
        ranged.append(name)
        return read_range(name, offset, size)

    storage.remote = True
    storage.backend = types.SimpleNamespace(open=open_file)
    storage.read_range = read_ranged
    client = types.SimpleNamespace(_cache_manager=object())
    storage._client = lambda name: (client, storage.path(name))
    return storage, ranged


def _assert_same_samples(expected, actual, steps):
    for _ in range(steps):
        a, b = next(expected), next(actual)
        assert a.keys() == b.keys()
        for key in a:
            if isinstance(a[key], torch.Tensor):
                assert torch.equal(a[key], b[key]), key
            elif isinstance(a[key], list) and a[key] and isinstance(a[key][0], torch.Tensor):
                assert all(torch.equal(x, y) for x, y in zip(a[key], b[key])), key
            else:
                assert a[key] == b[key], key


@pytest.mark.parametrize("teacher_dp,student_dp,passes", [(2, 4, 1), (4, 1, 2)])
def test_whole_part_reads_match_ranged_reads(tmp_path, teacher_dp, student_dp, passes):
    storage, metadata = write_cache(tmp_path / "dump", dp=teacher_dp, mbs=1, gbs=8, iterations=4)
    spans = groups(storage, metadata)
    for rank in range(student_dp):
        source, _ = _remote(Storage(storage.root), tmp_path / f"cache{rank}")
        iterators = [
            replay.ReplayIterator(
                replay_reader,
                consumed=0,
                dp_rank=rank,
                dp_size=student_dp,
                micro_batch_size=1,
                seq_length=8,
                num_microbatches=lambda: 8 // student_dp,
            )
            for replay_reader in (
                reader(Storage(storage.root), metadata, passes=passes),
                replay.ReplayReader(source, metadata, spans, passes=passes),
            )
        ]
        try:
            assert iterators[1].reader.files is not None
            _assert_same_samples(*iterators, 4 * (8 // student_dp) * passes)
        finally:
            for iterator in iterators:
                iterator.close()
        assert any((tmp_path / f"cache{rank}").iterdir())


def test_part_reads_its_cached_copy_once_downloaded(tmp_path):
    (tmp_path / "dump").mkdir()
    (tmp_path / "dump" / "part").write_bytes(bytes(range(64)))
    assert prefetch.PartFiles.create(Storage(str(tmp_path / "dump"))) is None
    storage, ranged = _remote(Storage(str(tmp_path / "dump")), tmp_path / "cache")
    files = prefetch.PartFiles.create(storage)
    release = threading.Event()
    download = files.download
    files.download = lambda name, size: release.wait(5) and download(name, size)
    stream = files.stream()
    try:
        part = stream.enter({"path": "part", "size": 64})
        # The download is still running: a ranged read, and no next part yet.
        assert part.read_range("part", 4, 8) == bytes(range(4, 12)) and ranged == ["part"]
        stream.prefetch(lambda: pytest.fail("the next part waits for the current download"))
        release.set()
        part.future.result(5)
        assert part.read_range("part", 8, 4) == bytes(range(8, 12)) and ranged == ["part"]
        # MSC evicted the cached copy: ranged reads again.
        (tmp_path / "cache" / "part").unlink()
        assert part.read_range("part", 0, 2) == bytes(range(2)) and ranged == ["part"] * 2
        # The next part starts now, and becomes the current one without a second download.
        stream.prefetch(lambda: {"path": "part", "size": 65})
        upcoming = stream.upcoming
        assert stream.enter({"path": "part", "size": 65}) is upcoming
        # A cached copy of the wrong size is never read.
        assert upcoming.future.result(5) is None
        assert upcoming.read_range("part", 0, 1) == b"\0" and ranged == ["part"] * 3
    finally:
        release.set()
        stream.close()
        files.close()


def test_single_block_part_prefetches_the_next_part_after_its_read(tmp_path, monkeypatch):
    """A part whose download finishes during its only block's read still prefetches the next."""
    storage, metadata = write_cache(
        tmp_path / "dump", dp=1, mbs=2, gbs=4, iterations=4, bundle=2, block_bytes=1 << 20
    )
    source, _ = _remote(Storage(storage.root), tmp_path / "cache")
    events, streams = [], []
    enter, start = prefetch.StreamParts.enter, prefetch.CachedPart.start

    def logged_enter(self, part):
        streams.append(self)
        events.append(("enter", part["path"]))
        return enter(self, part)

    def logged_start(self):
        if self.future is None:
            events.append(("start", self.name))
        start(self)

    monkeypatch.setattr(prefetch.StreamParts, "enter", logged_enter)
    monkeypatch.setattr(prefetch.CachedPart, "start", logged_start)
    live = replay.ReplayReader(source, metadata, groups(storage, metadata))
    first, second = (part["path"] for span in live.groups for part in live._group(span)["parts"])
    assert len(live._group(live.groups[0])["parts"][0]["blocks"]) == 1
    # The first part's download completes while its only block is being read (ranged).
    release = threading.Event()
    download = live.files.download
    live.files.download = lambda name, size: (name != first or release.wait(5)) and download(
        name, size
    )
    ranged_read = source.read_range

    def read_range(name, offset, size):
        data = ranged_read(name, offset, size)
        if name == first:
            release.set()
            streams[-1].current.future.result(5)
        return data

    source.read_range = read_range
    try:
        assert len(live.samples(list(range(8)), 8)) == 8
        deadline = time.monotonic() + 5
        while ("enter", second) not in events:
            assert time.monotonic() < deadline, "the lane never reached the next part"
            time.sleep(0.01)
        assert events.index(("start", second)) < events.index(("enter", second))
    finally:
        release.set()
        live.close()
