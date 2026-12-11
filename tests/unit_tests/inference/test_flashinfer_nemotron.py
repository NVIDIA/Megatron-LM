# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference.moe.flashinfer_nemotron import (
    FlashInferNemotronExperts,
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
    api = SimpleNamespace(refit_nemotron_mxfp8_weights=lambda: None)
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
        inference_flashinfer_mxfp8_token_capacity=32,
    )
    config.inference_flashinfer_backend = "auto"
    del api.refit_nemotron_mxfp8_weights
    with pytest.warns(UserWarning, match=r"FlashInfer 0\.7\.7"):
        assert not supports_flashinfer_nemotron(config)
    api.refit_nemotron_mxfp8_weights = lambda: None
    assert supports_flashinfer_nemotron(config)
    config.tensor_model_parallel_size = 2
    assert supports_flashinfer_nemotron(config)
    for backend in ("trtllm", "cutlass"):
        config.inference_flashinfer_backend = backend
        assert not supports_flashinfer_nemotron(config)
    config.inference_flashinfer_backend = "auto"
    config.expert_tensor_parallel_size = 2
    assert not supports_flashinfer_nemotron(config)


def test_nemotron_plan_uses_step_row_bound(monkeypatch):
    prepared = []

    def prepare(weights, *, max_tokens, local_expert_offset):
        prepared.append(max_tokens)

        def run(x, ids, probs, *, out):
            assert x.shape[0] == ids.shape[0] == probs.shape[0] == out.shape[0] == max_tokens
            out.copy_(x)

        return SimpleNamespace(run=run)

    owner = FlashInferNemotronExperts.__new__(FlashInferNemotronExperts)
    owner._prepare = prepare
    owner.weights = None
    owner.local_expert_offset = 0
    owner._plans = {}
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x = torch.ones(8, 4)
    ids = torch.zeros(8, 2, dtype=torch.int64)
    probs = torch.ones_like(ids, dtype=torch.float32)
    out = torch.zeros_like(x)
    for bound in (2, 2, None):
        out.zero_()
        assert (
            owner.run(x, ids, probs, out=out, token_capacity=2, use_bounded_rows=bound is not None)
            is out
        )
        assert torch.equal(out[:bound], x[:bound])
        if bound is not None:
            assert torch.count_nonzero(out[bound:]) == 0
    assert prepared == [2, 8]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="MXFP8 parameter storage requires Blackwell",
)
def test_nemotron_vlm_expert_conversion():
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    from megatron.core.inference.moe.fused_moe import _mxfp8_grouped_mm
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP
    from megatron.inference.utils import quantize_model_weights_for_inference

    quantize = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    identity = torch.eye(128, dtype=torch.bfloat16, device="cuda")
    model = torch.nn.Module()
    model.vision = torch.nn.Sequential(*(torch.nn.Linear(128, 128, bias=False) for _ in range(2)))
    for linear in model.vision:
        linear.weight = torch.nn.Parameter(quantize(identity), requires_grad=False)
    model.experts = InferenceGroupedMLP.__new__(InferenceGroupedMLP)
    torch.nn.Module.__init__(model.experts)
    model.experts.num_local_experts = 1
    model.experts.linear_fc1 = torch.nn.Module()
    model.experts.linear_fc1.weight0 = torch.nn.Parameter(
        quantize(2 * identity), requires_grad=False
    )

    args = SimpleNamespace(
        transformer_impl="inference_optimized",
        fp8_recipe="mxfp8",
        inference_grouped_gemm_backend="flashinfer",
    )
    assert quantize_model_weights_for_inference(model, args)
    activations = MXFP8Tensor.from_bf16(model.vision(identity), backend="triton")
    weight = model.experts._stack_mxfp8_linear_weight("linear_fc1", "triton")
    offsets = torch.tensor([128], device="cuda", dtype=torch.int32)
    torch.testing.assert_close(
        _mxfp8_grouped_mm(activations, weight, offsets), 2 * identity, rtol=0, atol=0
    )
