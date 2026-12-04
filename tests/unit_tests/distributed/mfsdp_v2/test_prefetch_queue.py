# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""A prefetch queue follows caller-supplied keys and frees leftovers on its stream."""

from contextlib import contextmanager

import pytest

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.prefetch_queue import (
    PrefetchQueue,
)


class _Stream:
    """Records stream entry and events without a CUDA device."""

    def __init__(self) -> None:
        self.depth = 0
        self.waited: list[object] = []

    def record_event(self) -> object:
        assert self.depth == 1
        return object()

    def wait_event(self, event: object) -> None:
        self.waited.append(event)


@contextmanager
def _on_stream(stream: _Stream):
    stream.depth += 1
    try:
        yield
    finally:
        stream.depth -= 1


@pytest.fixture
def streams(monkeypatch):
    stream_api = (
        "megatron.core.distributed.fsdp.src.megatron_fsdp.experimental"
        ".prefetch_queue.torch.cuda.stream"
    )
    monkeypatch.setattr(stream_api, _on_stream)
    return _Stream(), _Stream()


def _queue(depth, keys, allocate, stream):
    return PrefetchQueue(depth, keys, allocate=allocate, stream=stream)


def test_depth_zero_allocates_nothing(streams):
    """A zero depth leaves every consumer to allocate for itself."""
    alloc, consumer = streams
    calls = 0

    def allocate(key):
        nonlocal calls
        calls += 1
        return key

    queue = _queue(0, [object(), object()], allocate, alloc)
    queue.prefetch()
    assert queue.take(object(), consumer) is None
    assert calls == 0
    queue.release()


def test_take_waits_then_refills(streams):
    """Consuming one buffer waits for its allocation and prepares the next."""
    alloc, consumer = streams
    keys = [object(), object(), object()]
    allocated: list[object] = []

    def allocate(key):
        assert alloc.depth == 1
        allocated.append(key)
        return key

    queue = _queue(2, keys, allocate, alloc)
    queue.prefetch()
    assert allocated == keys[:2]

    assert queue.take(keys[0], consumer) is keys[0]
    assert consumer.waited
    assert allocated == keys

    assert queue.take(keys[1], consumer) is keys[1]
    assert queue.take(keys[2], consumer) is keys[2]
    assert queue.take(keys[2], consumer) is None


def test_release_drops_waiting_buffers_on_allocating_stream(streams):
    """A missing key leaves the window in place until `release`."""
    alloc, consumer = streams
    keys = [object(), object()]
    freed: list[int] = []

    class Buffer:
        def __init__(self, key: object) -> None:
            self.key = key

        def __del__(self) -> None:
            freed.append(alloc.depth)

    def allocate(key):
        return Buffer(key)

    queue = _queue(2, keys, allocate, alloc)
    queue.prefetch()
    assert queue.take(object(), consumer) is None
    assert freed == []
    assert consumer.waited == []
    queue.release()
    assert freed == [1, 1]

    queue = _queue(2, keys, allocate, alloc)
    queue.prefetch()
    assert queue.take(keys[0], consumer) is not None


def test_repeated_waiting_key_is_rejected(streams):
    """A key still waiting for its consumer cannot be prefetched again."""
    alloc, _consumer = streams
    key = object()
    queue = _queue(2, [key, key], lambda item: item, alloc)
    with pytest.raises(RuntimeError, match="already has a waiting buffer"):
        queue.prefetch()


def test_negative_depth_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        PrefetchQueue(-1, (), allocate=lambda key: key, stream=None)
