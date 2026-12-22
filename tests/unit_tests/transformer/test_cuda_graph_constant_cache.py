# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for ConstantTensorCache across CUDA graph capture and RL train/rollout switches."""

import gc
import weakref

import torch

from megatron.core.transformer.cuda_graphs import (
    ConstantTensorCache,
    ConstantTensorKey,
    ConstantTensorSpec,
    capture_constants,
    clear_all_constant_tensor_caches,
    constant_tensor_cache,
    get_constant_tensor_cache,
    release_capture_constants,
)


def _overwrite_freed_cuda_memory() -> None:
    """Force GC and touch freshly allocated GPU blocks to catch use-after-free on replay."""
    gc.collect()
    torch.cuda.empty_cache()
    scratch = [torch.full((1024, 1024), 999.0, device="cuda") for _ in range(4)]
    del scratch
    torch.cuda.synchronize()


def test_rl_train_rollout_switch_retains_constants_without_dirty_data():
    """Rollout-populated constants survive RL cache clears without corruption or autograd errors."""
    clear_all_constant_tensor_caches()
    cache = ConstantTensorCache(capacity=4)
    device = torch.device("cuda", torch.cuda.current_device())

    def _make_table(n: int) -> torch.Tensor:
        return torch.arange(n, dtype=torch.float32, device=device).view(n, 1) * 0.25

    # 1. RL rollout phase: populate under inference_mode and capture a rollout CUDA graph.
    with torch.inference_mode():
        warm_table = cache.get(("rollout", 64), compute_fn=lambda: _make_table(64))
        assert not warm_table.is_inference()
        expected_rollout = (warm_table * 2.0 + 1.0).clone()
        table_ref = weakref.ref(warm_table)
        del warm_table

        rollout_graph = torch.cuda.CUDAGraph()
        with capture_constants(rollout_graph), torch.cuda.graph(rollout_graph):
            captured = cache.get(("rollout", 64), compute_fn=lambda: _make_table(64))
            rollout_out = captured * 2.0 + 1.0
        del captured

    # 2. Rollout -> training transition: clear all ordinary caches and churn GPU memory.
    clear_all_constant_tensor_caches()
    assert len(cache) == 0
    _overwrite_freed_cuda_memory()
    assert table_ref() is not None

    # 3. Training phase: a constant populated under inference_mode can be saved for backward.
    with torch.inference_mode():
        train_const = cache.get(("train", 64), compute_fn=lambda: _make_table(64))
    x = torch.randn((64, 1), device=device, requires_grad=True)
    loss = (x * train_const).sum()
    loss.backward()
    torch.testing.assert_close(x.grad, train_const, rtol=0, atol=0)
    del train_const, x, loss

    # 4. Back to rollout: replay must still match bit-exact without reading dirty memory.
    clear_all_constant_tensor_caches()
    _overwrite_freed_cuda_memory()
    with torch.inference_mode():
        rollout_out.zero_()
        rollout_graph.replay()
    torch.testing.assert_close(rollout_out, expected_rollout, rtol=0, atol=0)

    # 5. Graph teardown releases the retained constant.
    torch.cuda.synchronize()
    rollout_graph.reset()
    release_capture_constants(rollout_graph)
    del rollout_out
    gc.collect()
    assert table_ref() is None


def test_cold_capture_pool_isolation_across_graphs():
    """Cold capture allocations stay in their graph's pool and never leak into subsequent graphs."""
    clear_all_constant_tensor_caches()
    device = torch.device("cuda", torch.cuda.current_device())

    @constant_tensor_cache(maxsize=4)
    def _build_const(n: int) -> torch.Tensor:
        return torch.arange(n, dtype=torch.float32, device=device) + 3.0

    expected = torch.arange(128, dtype=torch.float32, device=device) + 4.0

    graph_a = torch.cuda.CUDAGraph()
    with capture_constants(graph_a), torch.cuda.graph(graph_a):
        const_a = _build_const(128)
        const_a_ref = weakref.ref(const_a)
        out_a = const_a + 1.0
    del const_a
    # Graph A's capture-pool tensor must not escape into the ordinary cache.
    assert len(_build_const._cache) == 0

    # Destroy Graph A and churn freed GPU memory before capturing Graph B.
    torch.cuda.synchronize()
    graph_a.reset()
    release_capture_constants(graph_a)
    del out_a
    _overwrite_freed_cuda_memory()
    assert const_a_ref() is None

    graph_b = torch.cuda.CUDAGraph()
    with capture_constants(graph_b), torch.cuda.graph(graph_b):
        const_b = _build_const(128)
        out_b = const_b + 1.0
    del const_b

    out_b.zero_()
    graph_b.replay()
    torch.testing.assert_close(out_b, expected, rtol=0, atol=0)

    torch.cuda.synchronize()
    graph_b.reset()
    release_capture_constants(graph_b)
    clear_all_constant_tensor_caches()


def test_generic_spec_sharing_and_eviction():
    """Shared cache isolates classes via ConstantTensorSpec.cls without per-class cache attrs."""
    clear_all_constant_tensor_caches()
    cache = get_constant_tensor_cache()
    device = torch.device("cuda", torch.cuda.current_device())

    class _CustomConstantModule(torch.nn.Module):
        def __init__(self, width: int, scale: float = 1.0) -> None:
            super().__init__()
            self.scale = scale
            self.weights = torch.ones(width, dtype=torch.float32, device=device)
            spec = ConstantTensorSpec.create(type(self), {"width": width, "scale": scale})
            cache.register_spec(self, spec)

        def table(self, n: int) -> torch.Tensor:
            key = ConstantTensorKey.create(
                cache.get_instance_spec(self), {"n": n, "device": device}
            )
            return cache.get(
                key,
                compute_fn=lambda: torch.outer(
                    torch.arange(n, dtype=torch.float32, device=device), self.weights * self.scale
                ),
            )

    class _OtherConstantModule(_CustomConstantModule):
        def table(self, n: int) -> torch.Tensor:
            key = ConstantTensorKey.create(
                cache.get_instance_spec(self), {"n": n, "device": device}
            )
            return cache.get(
                key,
                compute_fn=lambda: torch.outer(
                    torch.arange(n, dtype=torch.float32, device=device),
                    self.weights * self.scale + 1.0,
                ),
            )

    try:
        a = _CustomConstantModule(16, scale=1.0)
        b = _CustomConstantModule(16, scale=1.0)
        diff_cfg = _CustomConstantModule(16, scale=2.0)
        other = _OtherConstantModule(16, scale=1.0)

        shared = a.table(8)
        diff_val = diff_cfg.table(8)
        other_val = other.table(8)
        assert b.table(8) is shared
        assert not torch.equal(diff_val, shared)
        assert not torch.equal(other_val, shared)
        assert len(cache.entries_for(_CustomConstantModule)) == 2
        assert len(cache.entries_for(_OtherConstantModule)) == 1

        # Class-scoped clear only evicts _CustomConstantModule entries.
        other_ref = weakref.ref(other_val)
        del shared, diff_val, other_val
        cache.clear(spec_cls=_CustomConstantModule)
        assert len(cache.entries_for(_CustomConstantModule)) == 0
        assert len(cache.entries_for(_OtherConstantModule)) == 1
        assert other_ref() is not None

        # Re-populate both configs and verify per-spec GC eviction.
        shared = a.table(8)
        diff_val = diff_cfg.table(8)
        assert b.table(8) is shared

        shared_ref = weakref.ref(shared)
        diff_ref = weakref.ref(diff_val)
        del shared, diff_val, b
        gc.collect()
        assert shared_ref() is not None
        assert diff_ref() is not None

        del a
        gc.collect()
        assert shared_ref() is None
        assert diff_ref() is not None

        del diff_cfg
        gc.collect()
        assert diff_ref() is None
    finally:
        clear_all_constant_tensor_caches()
