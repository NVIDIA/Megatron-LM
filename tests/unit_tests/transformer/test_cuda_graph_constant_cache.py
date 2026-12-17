# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for CaptureConstantCache across CUDA graph capture and RL train/rollout switches."""

import gc
import weakref

import pytest
import torch

from megatron.bridge.models.gemma.modeling_gemma4.model import Gemma4RotaryEmbedding
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.ssm.gated_delta_net.common import _build_head_perm_for_split_sections
from megatron.core.transformer.cuda_graphs import (
    CaptureConstantCache,
    ConstantCacheKey,
    ConstantCacheSpec,
    capture_constant_cache,
    capture_constants,
    clear_all_capture_constant_caches,
    release_capture_constants,
)
from megatron.core.transformer.experimental_attention_variant.csa import (
    _get_compress_causal_mask_cached,
    _get_compress_topk_idxs_cached,
    _get_compress_valid_counts_cached,
    _get_window_topk_idxs_cached,
)
from tests.unit_tests.test_utilities import Utils


def _overwrite_freed_cuda_memory() -> None:
    """Force GC and touch freshly allocated GPU blocks to catch use-after-free on replay."""
    gc.collect()
    torch.cuda.empty_cache()
    scratch = [torch.full((1024, 1024), 999.0, device="cuda") for _ in range(4)]
    del scratch
    torch.cuda.synchronize()


def test_rl_train_rollout_switch_retains_constants_without_dirty_data():
    """Rollout-populated constants survive RL cache clears without corruption or autograd errors."""
    clear_all_capture_constant_caches()
    cache = CaptureConstantCache(capacity=4)
    device = torch.device("cuda", torch.cuda.current_device())

    def _make_table(n: int) -> torch.Tensor:
        return torch.arange(n, dtype=torch.float32, device=device).view(n, 1) * 0.25

    # 1. RL rollout phase: populate under inference_mode and capture a rollout CUDA graph.
    with torch.inference_mode():
        warm_table = cache.get(("rollout", 64), compute=lambda: _make_table(64))
        assert not warm_table.is_inference()
        expected_rollout = (warm_table * 2.0 + 1.0).clone()
        table_ref = weakref.ref(warm_table)
        del warm_table

        rollout_graph = torch.cuda.CUDAGraph()
        with capture_constants(rollout_graph), torch.cuda.graph(rollout_graph):
            captured = cache.get(("rollout", 64), compute=lambda: _make_table(64))
            rollout_out = captured * 2.0 + 1.0
        del captured

    # 2. Rollout -> training transition: clear all ordinary caches and churn GPU memory.
    clear_all_capture_constant_caches()
    assert len(cache) == 0
    _overwrite_freed_cuda_memory()
    assert table_ref() is not None

    # 3. Training phase: a constant populated under inference_mode can be saved for backward.
    with torch.inference_mode():
        train_const = cache.get(("train", 64), compute=lambda: _make_table(64))
    x = torch.randn((64, 1), device=device, requires_grad=True)
    loss = (x * train_const).sum()
    loss.backward()
    torch.testing.assert_close(x.grad, train_const, rtol=0, atol=0)
    del train_const, x, loss

    # 4. Back to rollout: replay must still match bit-exact without reading dirty memory.
    clear_all_capture_constant_caches()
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
    clear_all_capture_constant_caches()
    device = torch.device("cuda", torch.cuda.current_device())

    @capture_constant_cache(maxsize=4)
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
    clear_all_capture_constant_caches()


@pytest.mark.parametrize("warm", [False, True])
def test_csa_and_gdn_constant_caches_survive_capture_and_global_clear(warm):
    """CSA masks/indices and GDN head permutations survive global clear during CUDA graph replay."""
    clear_all_capture_constant_caches()
    device = torch.device("cuda", torch.cuda.current_device())
    device_str = str(device)

    expected_win = _get_window_topk_idxs_cached(4, 16, device_str).clone()
    expected_comp = _get_compress_topk_idxs_cached(4, 16, 0, device_str).clone()
    expected_mask = _get_compress_causal_mask_cached(4, 16, 4, device_str).clone()
    expected_cnt = _get_compress_valid_counts_cached(4, 16, device_str).clone()
    expected_perm = _build_head_perm_for_split_sections((4, 8), 2, device).clone()

    if not warm:
        clear_all_capture_constant_caches()
        assert len(_get_window_topk_idxs_cached._cache) == 0
        assert len(_build_head_perm_for_split_sections._cache) == 0

    graph = torch.cuda.CUDAGraph()
    with capture_constants(graph), torch.cuda.graph(graph):
        win = _get_window_topk_idxs_cached(4, 16, device_str)
        comp = _get_compress_topk_idxs_cached(4, 16, 0, device_str)
        mask = _get_compress_causal_mask_cached(4, 16, 4, device_str)
        cnt = _get_compress_valid_counts_cached(4, 16, device_str)
        perm = _build_head_perm_for_split_sections((4, 8), 2, device)
        refs = [weakref.ref(t) for t in (win, comp, mask, cnt, perm)]
        out_win = win.clone()
        out_comp = comp.clone()
        out_mask = mask.clone()
        out_cnt = cnt.clone()
        out_perm = perm.clone()
    del win, comp, mask, cnt, perm

    if not warm:
        assert len(_get_window_topk_idxs_cached._cache) == 0
        assert len(_build_head_perm_for_split_sections._cache) == 0

    clear_all_capture_constant_caches()
    _overwrite_freed_cuda_memory()
    assert all(r() is not None for r in refs)

    for buf in (out_win, out_comp, out_mask, out_cnt, out_perm):
        buf.zero_()
    graph.replay()
    torch.testing.assert_close(out_win, expected_win, rtol=0, atol=0)
    torch.testing.assert_close(out_comp, expected_comp, rtol=0, atol=0)
    torch.testing.assert_close(out_mask, expected_mask, rtol=0, atol=0)
    torch.testing.assert_close(out_cnt, expected_cnt, rtol=0, atol=0)
    torch.testing.assert_close(out_perm, expected_perm, rtol=0, atol=0)

    torch.cuda.synchronize()
    graph.reset()
    release_capture_constants(graph)
    del out_win, out_comp, out_mask, out_cnt, out_perm
    gc.collect()
    assert all(r() is None for r in refs)


def test_gemma4_and_gpt_flash_decode_cache_capture_and_gc():
    """Gemma4 dual RoPE and GPTModel flash_decode cache work under capture and release on GC."""
    Utils.initialize_model_parallel(1, 1)
    try:
        clear_all_capture_constant_caches()

        # 1. Gemma4RotaryEmbedding: capture + clear_all + replay + GC without self-cycle leak.
        gemma_rope = Gemma4RotaryEmbedding(
            kv_channels=32,
            global_kv_channels=64,
            global_rotary_percent=0.5,
            rotary_base=1000000,
            rotary_base_local=10000,
        )
        local_ref_val, global_ref_val = gemma_rope(16)
        expected_sum = (local_ref_val.sum() + global_ref_val.sum()).clone()
        local_ref, global_ref = weakref.ref(local_ref_val), weakref.ref(global_ref_val)
        del local_ref_val, global_ref_val

        graph = torch.cuda.CUDAGraph()
        with capture_constants(graph), torch.cuda.graph(graph):
            loc, glob = gemma_rope(16)
            out = loc.sum() + glob.sum()
        del loc, glob

        clear_all_capture_constant_caches()
        _overwrite_freed_cuda_memory()
        assert local_ref() is not None
        assert global_ref() is not None
        out.zero_()
        graph.replay()
        torch.testing.assert_close(out, expected_sum, rtol=0, atol=0)

        torch.cuda.synchronize()
        graph.reset()
        release_capture_constants(graph)
        del out
        module_ref = weakref.ref(gemma_rope)
        del gemma_rope
        gc.collect()
        assert module_ref() is None
        assert local_ref() is None
        assert global_ref() is None

        # 2. GPTModel.rotary_pos_emb_cache style: lazy compute, dict-like indexing, capture safe.
        rope = RotaryEmbedding(32, 1.0)
        calls = 0

        def _compute_cos_sin():
            nonlocal calls
            calls += 1
            return torch.cat(rope.get_cos_sin(32), -1)

        gpt_cache = CaptureConstantCache()
        first = gpt_cache.get(32, compute=_compute_cos_sin)
        second = gpt_cache.get(32, compute=_compute_cos_sin)
        assert calls == 1
        assert second is first
        assert gpt_cache[32] is first
        first_ref = weakref.ref(first)
        expected_gpt = (first + 1.0).clone()
        del first, second

        graph2 = torch.cuda.CUDAGraph()
        with capture_constants(graph2), torch.cuda.graph(graph2):
            cat_cs = gpt_cache.get(32, compute=_compute_cos_sin)
            out2 = cat_cs + 1.0
        del cat_cs

        clear_all_capture_constant_caches()
        assert len(gpt_cache) == 0
        _overwrite_freed_cuda_memory()
        assert first_ref() is not None
        out2.zero_()
        graph2.replay()
        torch.testing.assert_close(out2, expected_gpt, rtol=0, atol=0)

        torch.cuda.synchronize()
        graph2.reset()
        release_capture_constants(graph2)
        del out2
        gc.collect()
        assert first_ref() is None
    finally:
        clear_all_capture_constant_caches()
        Utils.destroy_model_parallel()


def test_generic_owner_spec_sharing_and_eviction():
    """ConstantCacheSpec/Key/Owner supports arbitrary custom modules outside embeddings."""
    clear_all_capture_constant_caches()
    cache = CaptureConstantCache(capacity=8)
    device = torch.device("cuda", torch.cuda.current_device())

    class _CustomConstantModule(torch.nn.Module):
        def __init__(self, width: int, scale: float = 1.0) -> None:
            super().__init__()
            self.scale = scale
            with torch.inference_mode(False):
                self.weights = torch.ones(width, dtype=torch.float32, device=device)
            spec = ConstantCacheSpec.from_params(type(self), {"width": width, "scale": scale})
            cache.register_owner(self, spec, tracked_attrs=("weights", "scale"))

        def table(self, n: int) -> torch.Tensor:
            owner = cache.get_owner(self).resolve(self)
            key = ConstantCacheKey.from_params(owner, "tbl", {"n": n, "device": device})
            return cache.get(
                key,
                compute=lambda: torch.outer(
                    torch.arange(n, dtype=torch.float32, device=device), self.weights * self.scale
                ),
            )

    a = _CustomConstantModule(16, scale=1.0)
    b = _CustomConstantModule(16, scale=1.0)
    shared = a.table(8)
    assert b.table(8) is shared

    # Mutating either tracked tensor or scalar isolates b without polluting a.
    b.scale = 2.0
    b_val1 = b.table(8)
    assert not torch.equal(b_val1, shared)
    assert a.table(8) is shared

    # Repeated mutation invalidates b's previous per-instance entry.
    b.weights.mul_(3.0)
    b_val2 = b.table(8)
    assert not torch.equal(b_val2, b_val1)

    shared_ref = weakref.ref(shared)
    del shared, b_val1, b_val2, b
    gc.collect()
    assert shared_ref() is not None

    del a
    gc.collect()
    assert shared_ref() is None
