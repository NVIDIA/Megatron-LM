# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest

from megatron.core.transformer.moe import fused_a2a


@pytest.fixture(autouse=True)
def _reset_buffer():
    yield
    fused_a2a.reset_hybrid_ep_buffer()


def test_init_hybrid_ep_buffer_defaults_to_cached_kernels(monkeypatch):
    recorded = {}

    class _FakeHybridEPBuffer:
        def __init__(
            self,
            group,
            hidden_dim,
            max_num_of_tokens_per_rank,
            num_local_experts,
            use_fp8=False,
            load_cached_kernels=False,
            enable_custom_allgather=True,
        ):
            recorded["load_cached_kernels"] = load_cached_kernels
            recorded["enable_custom_allgather"] = enable_custom_allgather

    monkeypatch.delenv("HYBRID_EP_LOAD_CACHED_KERNELS", raising=False)
    monkeypatch.setattr(fused_a2a, "HybridEPBuffer", _FakeHybridEPBuffer, raising=False)

    fused_a2a.init_hybrid_ep_buffer(
        group=SimpleNamespace(),
        hidden_dim=2880,
        num_tokens=4096,
        num_local_experts=8,
    )

    assert recorded["load_cached_kernels"] is True
    assert recorded["enable_custom_allgather"] is False


@pytest.mark.parametrize("env_value", ["0", "false", "FALSE", " no ", "off"])
def test_init_hybrid_ep_buffer_opt_out_via_env(monkeypatch, env_value):
    recorded = {}

    class _FakeHybridEPBuffer:
        def __init__(
            self,
            group,
            hidden_dim,
            max_num_of_tokens_per_rank,
            num_local_experts,
            use_fp8=False,
            load_cached_kernels=False,
        ):
            recorded["load_cached_kernels"] = load_cached_kernels

    monkeypatch.setenv("HYBRID_EP_LOAD_CACHED_KERNELS", env_value)
    monkeypatch.setattr(fused_a2a, "HybridEPBuffer", _FakeHybridEPBuffer, raising=False)

    fused_a2a.init_hybrid_ep_buffer(
        group=SimpleNamespace(),
        hidden_dim=2880,
        num_tokens=4096,
        num_local_experts=8,
    )

    assert recorded["load_cached_kernels"] is False


def test_init_hybrid_ep_buffer_legacy_constructor_without_cache_param(monkeypatch):
    recorded = {}

    class _LegacyHybridEPBuffer:
        def __init__(
            self,
            group,
            hidden_dim,
            max_num_of_tokens_per_rank,
            num_local_experts,
            use_fp8=False,
        ):
            recorded["hidden_dim"] = hidden_dim
            recorded["num_local_experts"] = num_local_experts

    monkeypatch.delenv("HYBRID_EP_LOAD_CACHED_KERNELS", raising=False)
    monkeypatch.setattr(fused_a2a, "HybridEPBuffer", _LegacyHybridEPBuffer, raising=False)

    fused_a2a.init_hybrid_ep_buffer(
        group=SimpleNamespace(),
        hidden_dim=2880,
        num_tokens=4096,
        num_local_experts=8,
    )

    assert recorded == {"hidden_dim": 2880, "num_local_experts": 8}
