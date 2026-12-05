# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference.moe.flashinfer_nemotron import (
    _raw_scales,
    supports_flashinfer_nemotron,
)
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor


def test_nemotron_scale_layout():
    rows, cols = 256, 256
    raw = torch.randint(0, 256, (2, rows, cols // 32), dtype=torch.uint8)
    swizzled = (
        raw.reshape(2, rows // 128, 4, 32, cols // 128, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(2, -1)
    )
    weight = MXFP8Tensor(
        data=torch.empty(2, rows, cols, device="meta"), scale=swizzled, backend="triton"
    )
    assert torch.equal(_raw_scales(weight), raw)
    weight.scale = raw
    assert torch.equal(_raw_scales(weight), raw)


def test_nemotron_dispatch_requires_refit(monkeypatch):
    import flashinfer.fused_moe as fused_moe

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    api = SimpleNamespace()
    monkeypatch.setattr(fused_moe, "nemotron_mxfp8", api, raising=False)
    from tests.unit_tests.inference.test_flashinfer_mxfp8 import _make_bounded_mxfp8_config

    config = _make_bounded_mxfp8_config(
        bf16=True,
        hidden_size=768,
        moe_ffn_hidden_size=4096,
        num_moe_experts=512,
        expert_model_parallel_size=4,
        moe_router_topk=10,
        activation_func_tanh_clamp_scale=16.0,
        inference_flashinfer_mxfp8_token_capacity=None,
    )
    with pytest.warns(UserWarning, match="upcoming FlashInfer release"):
        assert not supports_flashinfer_nemotron(config)
    api.refit_nemotron_mxfp8_weights = lambda: None
    assert supports_flashinfer_nemotron(config)
