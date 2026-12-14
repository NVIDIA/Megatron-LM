# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio

import pytest

from megatron.core.inference.async_stream import AsyncStream

pytestmark = pytest.mark.asyncio


class TestAsyncStream:

    async def test_generator_yields_items_until_finish(self):
        """The async generator yields each `put` item in FIFO order, then
        terminates cleanly on `finish()` without delivering the sentinel.

        This is the load-bearing contract — every other consumer of AsyncStream
        relies on the generator faithfully replaying everything `put` between
        construction and `finish()`, no more, no less."""
        s = AsyncStream(request_id=1, cancel=lambda: None)
        s.put("a")
        s.put("b")
        # `put` after `finish` is silently dropped — the queue is frozen.
        s.finish()
        s.put("ignored")

        items = [item async for item in s.generator()]
        assert items == ["a", "b"]
        assert s.finished is True

    @pytest.mark.parametrize(
        "exception_arg,expect_raise",
        [
            (ValueError("boom"), True),
            (ValueError, True),  # raising a class also counts
            ("not-an-exception", False),  # non-raisable falls through to STOP_ITERATION
            (42, False),
            (None, False),
        ],
    )
    async def test_finish_routes_exception_or_terminates(self, exception_arg, expect_raise):
        """`finish(x)` raises `x` through the generator iff `x` is a
        BaseException instance or subclass; anything else is treated as a
        plain "no more items" signal."""
        s = AsyncStream(request_id=1, cancel=lambda: None)
        s.finish(exception_arg)

        if expect_raise:
            with pytest.raises((ValueError, BaseException)):
                async for _ in s.generator():
                    pass
        else:
            items = [item async for item in s.generator()]
            assert items == []

    async def test_generator_close_invokes_cancel_callback(self):
        """Closing the generator early (consumer drops it) propagates as
        GeneratorExit inside `generator()`, which invokes the cancel callback
        and re-raises `CancelledError` to the caller."""
        called = []
        s = AsyncStream(request_id=1, cancel=lambda: called.append(True))
        s.put("first")
        gen = s.generator()
        await gen.__anext__()  # consume one item, then close mid-stream.
        with pytest.raises(asyncio.CancelledError):
            await gen.aclose()
        assert called == [True]

    @pytest.mark.parametrize("via_generator", [True, False], ids=["generator", "direct"])
    async def test_cancelled_consumer_invokes_cancel_callback(self, via_generator):
        """Task cancellation while waiting for the next item must abort remote work.

        The client returns AsyncStream itself, so direct iteration owns cancellation too.
        """
        called = []
        s = AsyncStream(request_id=1, cancel=lambda: called.append(True))
        task = asyncio.create_task(anext(s.generator() if via_generator else s))
        await asyncio.sleep(0)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert called == [True]

    async def test_stream_is_directly_iterable_and_explicitly_closeable(self):
        called = []
        s = AsyncStream(request_id=7, cancel=lambda: (called.append(True), s.finish()))
        s.put("first")

        assert s.request_id == 7
        assert await s.__anext__() == "first"
        await s.aclose()
        assert [item async for item in s] == []
        assert called == [True]


async def test_finished_stream_stays_exhausted():
    stream = AsyncStream(request_id=12, cancel=lambda: pytest.fail("unexpected cancellation"))
    stream.put("queued")
    stream.finish()
    assert await stream.__anext__() == "queued"
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(stream.__anext__(), timeout=1)
