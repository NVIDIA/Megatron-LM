# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference.moe.flashinfer_nemotron import FlashInferNemotronExperts, _raw_scales
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor


@pytest.mark.parametrize("rows,cols", [(128, 128), (768, 4096), (7168, 1536)])
def test_scale_inverse_preserves_each_expert_and_block(rows, cols):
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


def test_bucket_warmup_reuse_and_capture_guard(monkeypatch):
    owner = FlashInferNemotronExperts.__new__(FlashInferNemotronExperts)
    owner.weights = object()
    owner.local_expert_offset = 128
    owner._plans = {}
    calls, prepared = [], []

    def prepare(weights, **kwargs):
        assert weights is owner.weights
        prepared.append(kwargs)
        return SimpleNamespace(run=lambda *args, **kw: calls.append((args, kw)))

    owner._prepare = prepare
    capturing = False
    stream_id = 5
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _: SimpleNamespace(cuda_stream=stream_id)
    )
    x = torch.ones(4, 768, dtype=torch.bfloat16)
    ids = torch.full((4, 10), -1, dtype=torch.int32)
    probs = torch.ones(4, 10)
    out = torch.empty(4, 768)
    owner.run(x, ids, probs, out=out)
    capturing = True
    assert owner.run(x, ids, probs, out=out) is out
    assert prepared == [dict(max_tokens=4, local_expert_offset=128)]
    assert calls[-1][0][1].dtype == torch.int64
    assert torch.count_nonzero(calls[-1][0][2]) == 0
    stream_id = 6
    with pytest.raises(RuntimeError, match="Warm up"):
        owner.run(x, ids, probs, out=out)
    with pytest.raises(ValueError, match="FP32 NVLS"):
        owner.run(x, ids, probs, out=out.bfloat16())


@pytest.mark.parametrize("shape", [(768, 4096), (1536, 7168)])
def test_native_config_accepts_supported_shapes(shape, monkeypatch):
    import flashinfer.fused_moe as fused_moe

    from megatron.core.inference.moe.flashinfer_nemotron import supports_native_nemotron

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    api = SimpleNamespace()
    monkeypatch.setattr(fused_moe, "nemotron_mxfp8", api, raising=False)
    from tests.unit_tests.inference.test_flashinfer_mxfp8 import _make_bounded_mxfp8_config

    config = _make_bounded_mxfp8_config(
        bf16=True,
        hidden_size=shape[0],
        moe_ffn_hidden_size=shape[1],
        num_moe_experts=512,
        expert_model_parallel_size=4,
        moe_router_topk=10,
        activation_func_tanh_clamp_scale=16.0,
        inference_flashinfer_mxfp8_token_capacity=None,
    )
    with pytest.warns(UserWarning, match="upcoming FlashInfer release"):
        assert not supports_native_nemotron(config)
    api.refit_nemotron_mxfp8_weights = lambda: None
    assert supports_native_nemotron(config)


@pytest.mark.parametrize(
    "override",
    [
        dict(moe_router_topk=8),
        dict(expert_model_parallel_size=2),
        dict(expert_tensor_parallel_size=2),
        dict(activation_func_tanh_clamp_scale=8.0),
        dict(hidden_size=1024),
        dict(inference_moe_token_dispatcher_type="allgather"),
        dict(fp8_param=False),
        dict(inference_flashinfer_mxfp8_token_capacity=1024),
        dict(add_bias_linear=True),
    ],
)
def test_native_config_rejects_unsupported_contract(override):
    from tests.unit_tests.inference.test_flashinfer_mxfp8 import _make_bounded_mxfp8_config

    values = dict(
        bf16=True,
        hidden_size=768,
        moe_ffn_hidden_size=4096,
        num_moe_experts=512,
        expert_model_parallel_size=4,
        moe_router_topk=10,
        activation_func_tanh_clamp_scale=16.0,
        inference_flashinfer_mxfp8_token_capacity=None,
    )
    from megatron.core.inference.moe.flashinfer_nemotron import supports_native_nemotron

    config = _make_bounded_mxfp8_config(**values)
    for key, value in override.items():
        setattr(config, key, value)
    assert not supports_native_nemotron(config)


def test_grouped_mlp_dispatches_native_into_nvls(monkeypatch):
    from megatron.core.transformer.moe import experts as module

    x = torch.ones(4, 768, dtype=torch.bfloat16)
    ids = torch.full((4, 10), 128, dtype=torch.int32)
    probs = torch.ones(4, 10)
    out = torch.empty(4, 768)
    received = []

    def run(*args, out):
        received.append((args, out))
        return out

    grouped = SimpleNamespace(
        _activation_clamp_scale=None, _nemotron_experts=SimpleNamespace(run=run)
    )
    monkeypatch.setattr(module, "HAVE_FLASHINFER", True)
    monkeypatch.setattr(module.NVLSAllGatherVDispatcher, "_get_rsv_tensor", lambda: out)
    result, bias = module.InferenceGroupedMLP._flashinfer_forward(grouped, x, ids, probs)
    assert result is out and bias is None
    assert received[0][0] == (x, ids, probs)
    assert received[0][1] is out


@pytest.mark.parametrize("enabled", [False, True])
def test_vlm_loader_converts_native_weights_after_checkpoint(monkeypatch, enabled):
    import sys
    from types import ModuleType

    from examples.inference.advanced import vlm_dynamic_inference as vlm
    from megatron.core.inference.quantization import utils as quantization

    events = []
    model = torch.nn.Linear(2, 2)
    provider = ModuleType("model")
    provider.model_provider = lambda: model
    monkeypatch.setitem(sys.modules, "model", provider)
    args = SimpleNamespace(
        transformer_impl="inference_optimized",
        fp8_recipe="mxfp8" if enabled else None,
        inference_grouped_gemm_backend="flashinfer",
        inference_ckpt_non_strict=False,
    )
    checkpoint = SimpleNamespace(load="checkpoint")
    monkeypatch.setattr(vlm, "get_args", lambda: args)
    monkeypatch.setattr(vlm, "get_run_config", lambda: SimpleNamespace(checkpoint=checkpoint))
    monkeypatch.setattr(vlm, "_get_model", lambda *a, **kw: [model])
    monkeypatch.setattr(vlm, "load_checkpoint", lambda **kw: events.append("loaded"))

    def convert(module, backend):
        assert module is model and not module.training
        assert backend == "triton"
        assert events == ["loaded"]
        events.append("converted")

    monkeypatch.setattr(quantization, "quantize_model_to_mxfp8", convert)
    assert vlm.get_model(is_vlm=True) is model
    assert events == (["loaded", "converted"] if enabled else ["loaded"])
