# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check interval timing does not drain unrelated frozen-encoder prefetch."""

from unittest.mock import Mock, patch

import pytest
import torch

from megatron.core.timers import Timer


def test_stream_timer_preserves_barriers_and_restart():
    stream = Mock()
    timer = Timer('interval-time')
    with (
        patch('torch.cuda.synchronize') as device_sync,
        patch('torch.distributed.barrier') as barrier,
    ):
        timer.start(barrier=True)
        timer.elapsed(barrier=True)
        assert device_sync.call_count == 3
        assert barrier.call_count == 3
        timer.stop()
        device_sync.reset_mock()
        barrier.reset_mock()
        timer.set_cuda_sync_stream(stream)
        timer.start(barrier=True)
        timer.elapsed(barrier=True)
        assert device_sync.call_count == 0
        assert stream.synchronize.call_count == 3
        assert barrier.call_count == 3
        assert timer._started
        timer.stop()
        timer.set_cuda_sync_stream(None)
        timer.start()
        timer.stop()
        assert device_sync.call_count == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_stream_timer_waits_for_consumed_features_but_not_future_prefetch():
    main = torch.cuda.current_stream()
    producer = torch.cuda.Stream()
    features = torch.zeros(16, device='cuda')
    ready = torch.cuda.Event()
    future = torch.cuda.Event()
    # Warm lazy CUDA modules before placing the deliberately outstanding work.
    # A first-use kernel load may synchronize the device independently of Timer.
    features.fill_(3)
    _ = features * 2
    _ = torch.full_like(features, 6)
    torch.cuda._sleep(1)
    torch.cuda.synchronize()
    timer = Timer('interval-time')
    timer.set_cuda_sync_stream(main)
    timer.start()
    with torch.cuda.stream(producer):
        features.fill_(3)
        ready.record()
        # Long enough to distinguish a stream dependency from a device drain.
        torch.cuda._sleep(2_000_000_000)
        future.record()
    main.wait_event(ready)
    result = features * 2
    assert not future.query(), 'future work completed before timer.stop; invalid test setup'
    timer.stop()
    assert not future.query(), 'interval timer drained unrelated future prefetch'
    assert torch.equal(result, torch.full_like(result, 6))
    future.synchronize()
