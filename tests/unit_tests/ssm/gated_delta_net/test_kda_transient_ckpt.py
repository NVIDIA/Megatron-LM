# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for O(1) layer-shared KDA transient checkpoint scratch pool."""

from types import SimpleNamespace

import torch

from megatron.core.ssm.gated_delta_net.kda_transient_ckpt import (
    TransientCkptPool,
    should_use_transient_ckpt,
    transient_ckpt_cadence,
)


def test_transient_pool_reuses_single_buffer_across_layers():
    pool = TransientCkptPool()
    dev = torch.device("cpu")

    v1, owns1 = pool.acquire(4, 2, 8, 8, torch.bfloat16, dev)
    assert owns1 is True
    ptr1 = v1.data_ptr()
    pool.release(dev)

    v2, owns2 = pool.acquire(4, 2, 8, 8, torch.bfloat16, dev)
    assert owns2 is True
    assert v2.data_ptr() == ptr1
    pool.release(dev)


def test_transient_pool_nested_fallback_does_not_alias():
    pool = TransientCkptPool()
    dev = torch.device("cpu")

    v1, owns1 = pool.acquire(4, 2, 8, 8, torch.bfloat16, dev)
    v2, owns2 = pool.acquire(4, 2, 8, 8, torch.bfloat16, dev)
    assert owns1 is True
    assert owns2 is False
    assert v1.data_ptr() != v2.data_ptr()
    pool.release(dev)


def test_cadence_switches_between_first_pass_and_replay():
    with torch.no_grad():
        assert transient_ckpt_cadence(use_transient_ckpt=True) == 0
    with torch.enable_grad():
        assert transient_ckpt_cadence(use_transient_ckpt=True) == 16
        assert transient_ckpt_cadence(use_transient_ckpt=False) == 0


def test_should_use_transient_ckpt_handles_selective_and_full_recompute():
    cfg_sel = SimpleNamespace(kda_transient_ckpt=True, recompute_granularity="selective")
    cfg_full = SimpleNamespace(kda_transient_ckpt=True, recompute_granularity="full")
    cfg_off = SimpleNamespace(kda_transient_ckpt=False, recompute_granularity="full")

    assert should_use_transient_ckpt(cfg_sel, recompute_gdn=True, training=True) is True
    assert should_use_transient_ckpt(cfg_sel, recompute_gdn=False, training=True) is False
    assert should_use_transient_ckpt(cfg_full, recompute_gdn=False, training=True) is True
    assert should_use_transient_ckpt(cfg_full, recompute_gdn=True, training=False) is False
    assert should_use_transient_ckpt(cfg_off, recompute_gdn=True, training=True) is False
