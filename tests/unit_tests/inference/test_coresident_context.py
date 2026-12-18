# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Tests for green-context partitions: their SM counts, cluster kernels on them, and side
streams that stay on them."""

import pytest
import torch


def _cluster_kernels(stream):
    """Runs cuBLAS and TE GEMMs, which launch thread-block clusters on recent GPUs."""
    import transformer_engine.pytorch as te

    with torch.cuda.stream(stream):
        x = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(1024, 2048, device="cuda", dtype=torch.bfloat16)
        x @ w
        te.Linear(1024, 2048, bias=False, params_dtype=torch.bfloat16, device="cuda")(x)
    stream.synchronize()


def _green_contexts_supported():
    from megatron.core.inference.coresident.green_context import green_contexts_supported

    return torch.cuda.is_available() and green_contexts_supported()


requires_green_contexts = pytest.mark.skipif(
    not _green_contexts_supported(), reason="requires a GPU and torch.cuda.GreenContext"
)


def _sm_granularity():
    from megatron.core.inference.coresident.green_context import sm_granularity

    total, granularity = sm_granularity()
    if torch.cuda.get_device_capability()[0] < 9 or total < 32:
        pytest.skip("requires green contexts with SM groups of 8")
    return total, granularity


def _sms_used(stream) -> int:
    """Returns how many distinct SMs a kernel with many blocks uses on `stream`."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    @triton.jit
    def record_sm(out_ptr):
        sm = tl.inline_asm_elementwise(
            "mov.u32 $0, %smid;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )
        tl.store(out_ptr + tl.program_id(0), sm)

    total = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    sms = torch.full((16 * total,), -1, dtype=torch.int32, device="cuda")
    with torch.cuda.stream(stream):
        record_sm[(sms.numel(),)](sms)
    stream.synchronize()
    return len(set(sms.tolist()))


@requires_green_contexts
def test_partitions_run_on_their_sm_count():
    """Checks that partition sizes round up to whole SM groups, and that each partition runs
    on its `sm_count` SMs."""
    from megatron.core.inference.coresident.green_context import (
        sm_partitions,
        whole_device_partition,
    )

    total, granularity = _sm_granularity()
    partitions = sm_partitions([1, granularity + 1, total - granularity])
    assert [p.sm_count for p in partitions[:2]] == [granularity, 2 * granularity]
    for partition in [*partitions, whole_device_partition()]:
        assert _sms_used(partition.stream) == partition.sm_count


@requires_green_contexts
def test_partitions_run_cluster_kernels():
    pytest.importorskip("transformer_engine")
    from megatron.core.inference.coresident.green_context import (
        sm_partitions,
        whole_device_partition,
    )

    total, granularity = _sm_granularity()
    for partition in sm_partitions([granularity, total - granularity]):
        _cluster_kernels(partition.stream)
    _cluster_kernels(whole_device_partition().stream)


@requires_green_contexts
def test_shortcut_side_stream_stays_on_the_callers_partition():
    """Checks that work the shortcut MoE block puts on its side stream runs on the caller's
    partition, not on every SM."""
    from megatron.core.inference.coresident.green_context import sm_partitions
    from megatron.core.models.hybrid.shortcut_block import ShortcutMoEBlock

    _, granularity = _sm_granularity()
    partition = sm_partitions([granularity])[0]
    with torch.cuda.stream(partition.stream):
        side = ShortcutMoEBlock._get_a2a_overlap_stream()
        assert side.cuda_stream != torch.cuda.current_stream().cuda_stream
        assert ShortcutMoEBlock._get_a2a_overlap_stream() is side
    assert _sms_used(side) == granularity
    assert ShortcutMoEBlock._get_a2a_overlap_stream() is not side


@requires_green_contexts
def test_released_partitions_are_reused():
    """Checks that a released partition is given out again, so rebuilt engines do not
    create new green contexts every time."""
    from megatron.core.inference.coresident.green_context import (
        release_partitions,
        sm_partitions,
        whole_device_partition,
    )

    _, granularity = _sm_granularity()
    partitions = [*sm_partitions([granularity]), whole_device_partition()]
    # Live partitions are never shared.
    assert sm_partitions([granularity])[0] is not partitions[0]
    release_partitions(partitions)
    assert sm_partitions([granularity])[0] is partitions[0]
    assert whole_device_partition() is partitions[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_partitions_require_green_context_work_queues(monkeypatch):
    from megatron.core.inference.coresident.green_context import whole_device_partition

    monkeypatch.delattr(torch.cuda, "GreenContext", raising=False)
    with pytest.raises(RuntimeError, match="PyTorch 2.12 or newer"):
        whole_device_partition()


def test_halving_sm_counts():
    from megatron.core.inference.coresident.green_context import halving_sm_counts

    assert halving_sm_counts(152, 8) == [144, 72, 40, 24, 16, 8]
    assert halving_sm_counts(132, 4) == [128, 64, 32, 16, 8, 4]
    # Partitions are whole SM groups, and the largest leaves at least one for the other thread.
    assert halving_sm_counts(132, 8) == [120, 64, 32, 16, 8]


def test_invalid_or_failed_partition_releases_resources(monkeypatch):
    from megatron.core.inference.coresident import green_context as green

    acquired, released = [], []

    def allocate(size):
        if size == 16:
            raise RuntimeError("driver allocation failed")
        acquired.append(size)
        return size

    monkeypatch.setattr(green, "sm_granularity", lambda: (152, 8))
    monkeypatch.setattr(green, "_partition", allocate)
    monkeypatch.setattr(green, "release_partitions", released.extend)
    with pytest.raises(ValueError, match="152"):
        green.sm_partitions([8, 152])
    assert not acquired
    with pytest.raises(RuntimeError, match="driver allocation failed"):
        green.sm_partitions([8, 16])
    assert released == acquired == [8]


def test_driver_fallback_only_for_unsupported_workqueues(monkeypatch):
    from types import SimpleNamespace

    from megatron.core.inference.coresident import green_context as green

    requests = []

    def create(num_sms, workqueue_scope):
        assert workqueue_scope == "balanced"
        if num_sms == 16:
            raise RuntimeError("other driver failure")
        raise RuntimeError("Workqueue configuration for green contexts requires CUDA 13.1+!")

    def fallback(device, num_sms):
        requests.append((device, num_sms))
        return SimpleNamespace(Stream=lambda: SimpleNamespace(cuda_stream=len(requests)))

    monkeypatch.setattr(torch.cuda, "GreenContext", SimpleNamespace(create=create), raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(green, "_DriverGreenContext", fallback)
    monkeypatch.setattr(green, "_free_partitions", {(3, n): [] for n in (8, 16, 152)})
    monkeypatch.setattr(green, "_partitions", {})
    green._partition(8)
    green._partition(152, whole_device=True)
    with pytest.raises(RuntimeError, match="other driver failure"):
        green._partition(16)
    assert requests == [(3, 8), (3, None)]
