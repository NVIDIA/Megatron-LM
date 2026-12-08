# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.activations import squared_relu
from megatron.core.inference.moe import flashinfer_mxfp8 as flashinfer_mxfp8_module
from megatron.core.inference.moe.flashinfer_mxfp8 import (
    HAVE_FLASHINFER_ROUTED_MXFP8,
    FlashInferCutlassMXFP8Weight,
    flashinfer_cutlass_mxfp8_moe,
    prepare_cutlass_mxfp8_weights,
    select_routed_mxfp8_active_rows,
)
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
from megatron.core.inference.utils import InferenceMode
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_config import TransformerConfig


@pytest.fixture(autouse=True)
def reset_inference_mode():
    InferenceMode.unset_active()
    yield
    InferenceMode.unset_active()


def _mxfp8_weight():
    return MXFP8Tensor(
        data=torch.empty(1, dtype=torch.float8_e4m3fn),
        scale=torch.empty(1, dtype=torch.uint8),
        backend="triton",
    )


def test_inference_mode_tracks_bounded_mxfp8_rows():
    InferenceMode.set_active()
    assert not InferenceMode.use_bounded_mxfp8_rows()

    InferenceMode.set_bounded_mxfp8_rows(True)
    assert InferenceMode.use_bounded_mxfp8_rows()

    InferenceMode.unset_active()
    assert not InferenceMode.use_bounded_mxfp8_rows()


@pytest.mark.parametrize(
    ("token_capacity", "use_bounded_rows", "expected"),
    [
        (None, False, (65536, "full")),
        (1024, False, (65536, "full")),
        (1024, True, (1024, "bounded-decode")),
        (131072, True, (65536, "bounded-decode")),
    ],
)
def test_flashinfer_mxfp8_active_row_policy(token_capacity, use_bounded_rows, expected):
    assert (
        select_routed_mxfp8_active_rows(
            65536, token_capacity=token_capacity, use_bounded_rows=use_bounded_rows
        )
        == expected
    )


def test_prepare_cutlass_mxfp8_weights_reuses_existing_swizzled_scale_bytes(monkeypatch):
    monkeypatch.setattr(flashinfer_mxfp8_module, "HAVE_FLASHINFER_CUTLASS_MXFP8", True)
    experts, rows, cols = 2, 128, 128
    data = torch.zeros(experts, rows, cols, dtype=torch.float8_e4m3fn)
    scale_bytes = (
        torch.arange(experts * rows * (cols // 32), dtype=torch.int64)
        .remainder(256)
        .to(torch.uint8)
        .reshape(experts, -1)
    )
    weight = MXFP8Tensor(data=data, scale=scale_bytes.view(torch.float8_e8m0fnu), backend="triton")

    prepared = prepare_cutlass_mxfp8_weights(weight)

    assert prepared.data.shape == data.shape
    assert prepared.scale.shape == (experts, rows, cols // 128)
    assert prepared.scale.dtype == torch.int32
    assert torch.equal(prepared.scale.view(torch.uint8).reshape_as(scale_bytes), scale_bytes)
    assert torch.equal(prepared.input_scale, torch.ones(experts))
    assert prepared.data.data_ptr() == weight.data.data_ptr()
    assert prepared.scale.data_ptr() == weight.scale.data_ptr()

    # Same byte count, wrong layout: stacking per-expert unswizzled matrices
    # must not silently reinterpret them as tiled scales.
    weight.scale = weight.scale.reshape(experts, rows, cols // 32)
    with pytest.raises(ValueError, match="1D swizzled scales per expert"):
        prepare_cutlass_mxfp8_weights(weight)


@pytest.mark.parametrize("field", ["data", "scale"])
def test_prepare_cutlass_mxfp8_weights_rejects_noncontiguous_shared_storage(monkeypatch, field):
    monkeypatch.setattr(flashinfer_mxfp8_module, "HAVE_FLASHINFER_CUTLASS_MXFP8", True)
    weight = MXFP8Tensor(
        data=torch.zeros(2, 128, 128, dtype=torch.float8_e4m3fn),
        scale=torch.zeros(2, 512, dtype=torch.uint8),
        backend="triton",
    )
    tensor = getattr(weight, field)
    # Preserve shape but change strides, as a future stacking change might do.
    tensor = tensor.transpose(0, 1).contiguous().transpose(0, 1)
    assert not tensor.is_contiguous()
    setattr(weight, field, tensor)
    with pytest.raises(ValueError, match="require contiguous data and scales"):
        prepare_cutlass_mxfp8_weights(weight)


def test_cutlass_mxfp8_uses_full_rows_and_preserves_output_buffer(monkeypatch):
    monkeypatch.setattr(flashinfer_mxfp8_module, "HAVE_FLASHINFER_CUTLASS_MXFP8", True)
    captured = {}

    def fake_quantize(hidden_states, is_sf_swizzled_layout, alignment):
        captured["quantize"] = (hidden_states.shape, is_sf_swizzled_layout, alignment)
        return hidden_states.to(torch.float8_e4m3fn), torch.zeros(512, dtype=torch.uint8)

    def fake_cutlass(input, selected_experts, final_scales, *args, **kwargs):
        captured["selected_experts"] = selected_experts
        captured["final_scales"] = final_scales
        captured["kwargs"] = kwargs
        return [torch.full(input.shape, 2.0, dtype=torch.bfloat16)]

    monkeypatch.setattr(flashinfer_mxfp8_module, "mxfp8_quantize", fake_quantize, raising=False)
    monkeypatch.setattr(flashinfer_mxfp8_module, "cutlass_fused_moe", fake_cutlass, raising=False)

    experts, hidden_size, intermediate_size = 2, 128, 128

    def make_weight(rows, cols):
        return FlashInferCutlassMXFP8Weight(
            data=torch.zeros(experts, rows, cols, dtype=torch.float8_e4m3fn),
            scale=torch.zeros(experts, rows, cols // 128, dtype=torch.int32),
            input_scale=torch.ones(experts),
            logical_rows=rows,
            logical_cols=cols,
        )

    fc1 = make_weight(intermediate_size, hidden_size)
    fc2 = make_weight(hidden_size, intermediate_size)
    hidden_states = torch.ones(8, hidden_size, dtype=torch.bfloat16)
    routing_map = torch.zeros(8, 2, dtype=torch.int64)
    probabilities = torch.full((8, 2), 0.5, dtype=torch.float32)
    output = torch.full((8, hidden_size), -1.0, dtype=torch.bfloat16)

    result = flashinfer_cutlass_mxfp8_moe(
        hidden_states,
        routing_map,
        probabilities,
        fc1,
        fc2,
        ep_size=4,
        ep_rank=1,
        activation_type=12,
        out=output,
        activation_clamp_limit=torch.tensor([16.0], dtype=torch.float32),
    )

    assert result is output
    assert torch.equal(output, torch.full_like(output, 2.0))
    assert captured["quantize"] == ((8, hidden_size), True, 32)
    assert captured["selected_experts"].dtype == torch.int32
    assert captured["selected_experts"].shape == (8, 2)
    assert captured["final_scales"].shape == (8, 2)
    assert captured["kwargs"]["use_mxfp8_act_scaling"] is True
    assert captured["kwargs"]["swizzled_input_sf"] is True
    assert captured["kwargs"]["ep_size"] == 4
    assert captured["kwargs"]["ep_rank"] == 1
    assert torch.equal(captured["kwargs"]["clamped_relu2_limit"], torch.tensor([16.0]))
    assert "swiglu_limit" not in captured["kwargs"]


def _make_bounded_mxfp8_config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_ffn_hidden_size=128,
        moe_grouped_gemm=True,
        moe_router_dtype="fp32",
        transformer_impl="inference_optimized",
        normalization="RMSNorm",
        add_bias_linear=False,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=1,
        inference_grouped_gemm_backend="flashinfer",
        inference_moe_token_dispatcher_type="nvls",
        inference_flashinfer_mxfp8_token_capacity=1024,
        fp8="hybrid",
        fp8_recipe="mxfp8",
        fp8_param=True,
        activation_func=squared_relu,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def test_bounded_flashinfer_mxfp8_config_accepts_nvls_ep():
    config = _make_bounded_mxfp8_config()

    assert config.inference_moe_token_dispatcher_type == "nvls"
    assert config.expert_model_parallel_size == 2


def test_flashinfer_mxfp8_config_accepts_batch_invariant_mode():
    config = _make_bounded_mxfp8_config(
        batch_invariant_mode=True,
        params_dtype=torch.bfloat16,
        attention_backend=AttnBackend.flash,
        flash_attention_version=4,
        attention_dropout=0.0,
    )

    assert config.batch_invariant_mode


@pytest.mark.parametrize(
    ("has_enum", "has_keyword"),
    [(True, True), (False, False), (True, False)],
    ids=["supported", "missing-enum", "missing-keyword"],
)
def test_flashinfer_clamped_relu2_backend_capability(monkeypatch, has_enum, has_keyword):
    from megatron.core.transformer.moe import experts

    clamped_relu2 = object()
    kernel = (
        (lambda *, clamped_relu2_limit: None) if has_keyword else (lambda *, swiglu_limit: None)
    )
    monkeypatch.setattr(experts, "HAVE_FLASHINFER", True)
    monkeypatch.setattr(
        experts,
        "ActivationType",
        SimpleNamespace(**({"ClampedRelu2": clamped_relu2} if has_enum else {})),
        raising=False,
    )
    monkeypatch.setattr(
        experts, "fused_moe", SimpleNamespace(cutlass_fused_moe=kernel), raising=False
    )
    grouped_mlp = SimpleNamespace(
        config=SimpleNamespace(activation_func=squared_relu, activation_func_tanh_clamp_scale=16.0)
    )

    resolve = experts.InferenceGroupedMLP._resolve_flashinfer_activation_type
    if has_enum and has_keyword:
        assert resolve(grouped_mlp) is clamped_relu2
    else:
        with pytest.raises(RuntimeError, match="does not provide ActivationType.ClampedRelu2"):
            resolve(grouped_mlp)


@pytest.mark.parametrize("fp8", [None, "e4m3"])
@pytest.mark.parametrize("latent", [False, True])
def test_flashinfer_clamped_relu2_config_accepts_supported_precisions(fp8, latent):
    # MXFP8 alignment applies to the latent expert width, not model hidden size;
    # BF16 does not require either expert dimension to be divisible by 128.
    config = _make_bounded_mxfp8_config(
        hidden_size=192 if latent else 128,
        moe_latent_size=(128 if fp8 else 192) if latent else None,
        moe_ffn_hidden_size=192 if latent and not fp8 else 128,
        fp8=fp8,
        fp8_param=fp8 is not None,
        inference_flashinfer_mxfp8_token_capacity=None,
        activation_func_tanh_clamp_scale=16.0,
    )
    assert config.activation_func_tanh_clamp_scale == 16.0


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"fp8": None, "fp8_param": False, "activation_func": F.relu},
            "only non-gated squared-ReLU",
        ),
        ({"inference_flashinfer_mxfp8_token_capacity": 1024}, "not CUTLASS ClampedRelu2"),
        ({"batch_invariant_mode": True}, "does not support batch_invariant_mode"),
        ({"add_bias_linear": True}, "requires add_bias_linear=False"),
        ({"activation_func_tanh_clamp_scale": float("nan")}, "finite clamp scale"),
        ({"activation_func_tanh_clamp_scale": float("inf")}, "finite clamp scale"),
        ({"hidden_size": 192}, "dimensions divisible by 128"),
        ({"moe_latent_size": 192}, "dimensions divisible by 128"),
        ({"moe_ffn_hidden_size": 192}, "dimensions divisible by 128"),
    ],
)
def test_flashinfer_clamped_relu2_rejects_unsupported_options(overrides, message):
    # Pin CUTLASS: with a FlashInfer >= 0.7.7rc1, 'auto' selects the routed kernel, which
    # accepts the token capacity and batch_invariant_mode.
    kwargs = dict(
        activation_func_tanh_clamp_scale=16.0,
        inference_flashinfer_mxfp8_token_capacity=None,
        inference_flashinfer_moe_kernel="cutlass",
    )
    kwargs.update(overrides)
    with pytest.raises(ValueError, match=message):
        _make_bounded_mxfp8_config(**kwargs)


def test_flashinfer_clamp_limit_remains_fp32_after_module_conversion():
    from megatron.core.inference.moe import InferenceGroupedGemmBackend
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    module = torch.nn.Module()
    module.inference_grouped_gemm_backend = InferenceGroupedGemmBackend.FLASHINFER
    module._activation_clamp_scale = 16.0
    module._flashinfer_clamp_limit = None
    module._flashinfer_routed_clamp_limit = None
    module.num_local_experts = 3
    module.bfloat16()
    InferenceGroupedMLP._build_flashinfer_clamp_limit(module, torch.device("cpu"))
    limit = module._flashinfer_clamp_limit
    routed_limit = module._flashinfer_routed_clamp_limit
    module.bfloat16()
    assert module._flashinfer_clamp_limit is limit
    assert module._flashinfer_routed_clamp_limit is routed_limit
    assert limit.dtype == torch.float32
    assert limit.shape == (1,)
    assert limit.item() == 16.0
    # TRT-LLM routed ClampedRelu2 takes one FP32 scale per local expert.
    assert routed_limit.dtype == torch.float32
    assert routed_limit.tolist() == [16.0, 16.0, 16.0]
    assert "_flashinfer_clamp_limit" not in module.state_dict()
    assert "_flashinfer_routed_clamp_limit" not in module.state_dict()


def test_flashinfer_bf16_config_rejects_batch_invariant_mode():
    with pytest.raises(ValueError, match="only for an MXFP8 model configuration"):
        _make_bounded_mxfp8_config(
            fp8=None,
            fp8_param=False,
            inference_flashinfer_mxfp8_token_capacity=None,
            batch_invariant_mode=True,
            params_dtype=torch.bfloat16,
            attention_backend=AttnBackend.flash,
            flash_attention_version=4,
            attention_dropout=0.0,
        )


def test_bf16_config_ignores_inactive_mxfp8_recipe_gates():
    config = _make_bounded_mxfp8_config(
        fp8=None,
        fp8_param=False,
        activation_func=F.gelu,
        inference_flashinfer_mxfp8_token_capacity=None,
    )

    assert config.fp8 is None


def test_vllm_backend_accepts_mxfp8_config_for_per_layer_dispatch():
    config = _make_bounded_mxfp8_config(
        inference_grouped_gemm_backend="vllm",
        inference_flashinfer_mxfp8_token_capacity=None,
        expert_model_parallel_size=1,
    )

    assert config.inference_grouped_gemm_backend.value == "vllm"


def test_vllm_mxfp8_layer_dispatches_to_mcore_path():
    from megatron.core.inference.moe import InferenceGroupedGemmBackend
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    expected = (object(), None)
    grouped_mlp = SimpleNamespace(
        _concatenated_weights_built=True,
        build_inference_weights=lambda: None,
        _uses_mxfp8_weights=True,
        _fc1_weight=_mxfp8_weight(),
        _fc2_weight=_mxfp8_weight(),
        inference_grouped_gemm_backend=InferenceGroupedGemmBackend.VLLM,
        _mcore_fused_moe_forward=lambda hidden, probs, routing_map: expected,
        _vllm_forward=lambda *args, **kwargs: pytest.fail("BF16 vLLM path was selected"),
    )

    with InferenceMode.active():
        actual = InferenceGroupedMLP.forward(
            grouped_mlp,
            torch.empty(1, 1),
            None,
            torch.empty(1, 1),
            routing_map=torch.zeros(1, 1, dtype=torch.int64),
        )

    assert actual is expected


def test_lazy_weight_build_rejects_partially_selected_expert_projection():
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    grouped_mlp = SimpleNamespace(
        num_local_experts=1,
        linear_fc1=SimpleNamespace(weight0=_mxfp8_weight()),
        linear_fc2=SimpleNamespace(weight0=torch.empty(1, dtype=torch.bfloat16)),
    )

    with pytest.raises(TypeError, match="select both expert projections"):
        InferenceGroupedMLP._expert_weights_use_mxfp8(grouped_mlp)


@pytest.mark.parametrize("activation_func", [F.gelu, F.silu, F.relu])
def test_flashinfer_mxfp8_config_rejects_unsupported_activation(activation_func):
    with pytest.raises(ValueError, match="supports only non-gated squared-ReLU experts"):
        _make_bounded_mxfp8_config(activation_func=activation_func)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"fp8_param": False}, "fp8_param must be enabled"),
        ({"fp8": None, "fp8_param": False}, "requires.*FP8 enabled"),
        ({"inference_moe_token_dispatcher_type": "nccl"}, "requires.*nvls"),
        ({"expert_model_parallel_size": 1}, "requires.*expert_model_parallel_size > 1"),
    ],
)
def test_bounded_flashinfer_mxfp8_config_rejects_invalid_configuration(overrides, match):
    with pytest.raises(ValueError, match=match):
        _make_bounded_mxfp8_config(**overrides)


def test_missing_routed_mxfp8_capability_has_precise_error(monkeypatch):
    from megatron.core.inference.moe import flashinfer_mxfp8

    monkeypatch.setattr(flashinfer_mxfp8, "HAVE_FLASHINFER_ROUTED_MXFP8", False)
    monkeypatch.setattr(
        flashinfer_mxfp8,
        "_FLASHINFER_ROUTED_MXFP8_IMPORT_ERROR",
        ImportError("missing routed MXFP8 API"),
    )

    with pytest.raises(RuntimeError, match="requires FlashInfer >= 0.6.4"):
        flashinfer_mxfp8.require_flashinfer_routed_mxfp8()


def test_flashinfer_mxfp8_refresh_reports_noop_before_weight_build():
    from megatron.core.inference.moe import InferenceGroupedGemmBackend
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    grouped_mlp = SimpleNamespace(
        _concatenated_weights_built=False,
        inference_grouped_gemm_backend=InferenceGroupedGemmBackend.FLASHINFER,
    )

    assert InferenceGroupedMLP.refresh_flashinfer_mxfp8_weights(grouped_mlp) is False


def test_flashinfer_mxfp8_refresh_skips_bf16_expert_weights():
    from megatron.core.inference.moe import InferenceGroupedGemmBackend
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    grouped_mlp = SimpleNamespace(
        _concatenated_weights_built=True,
        _uses_mxfp8_weights=False,
        inference_grouped_gemm_backend=InferenceGroupedGemmBackend.FLASHINFER,
        _fc1_weight=torch.empty(2, 8, 8, dtype=torch.bfloat16),
        _fc2_weight=torch.empty(2, 8, 8, dtype=torch.bfloat16),
    )

    assert InferenceGroupedMLP.refresh_flashinfer_mxfp8_weights(grouped_mlp) is False


def _blackwell_or_newer() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


@pytest.mark.skipif(
    not HAVE_FLASHINFER_ROUTED_MXFP8 or not _blackwell_or_newer(),
    reason="FlashInfer routed MXFP8 requires Blackwell and FlashInfer >= 0.6.4",
)
@pytest.mark.parametrize("local_expert_offset", [0, 2, 4, 6])
def test_flashinfer_routed_mxfp8_is_batch_invariant(local_expert_offset):
    """A token's local-EP output must not depend on its batch or row position."""
    from megatron.core.inference.moe.flashinfer_mxfp8 import (
        flashinfer_routed_mxfp8_moe,
        prepare_routed_mxfp8_weights,
    )
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

    torch.manual_seed(1234)
    num_experts, hidden_size, intermediate_size, topk = 8, 256, 256, 2

    def _prepare_weight(weight: torch.Tensor):
        quantized = [MXFP8Tensor.from_bf16(expert, backend="triton") for expert in weight]
        stacked = MXFP8Tensor(
            data=torch.stack([expert.data for expert in quantized]).contiguous(),
            scale=torch.stack([expert.scale for expert in quantized]).contiguous(),
            backend="triton",
            dtype=torch.bfloat16,
        )
        return prepare_routed_mxfp8_weights(stacked)

    fc1_weight = _prepare_weight(
        torch.randn(
            num_experts, intermediate_size, hidden_size, device="cuda", dtype=torch.bfloat16
        )[local_expert_offset : local_expert_offset + 2]
    )
    fc2_weight = _prepare_weight(
        torch.randn(
            num_experts, hidden_size, intermediate_size, device="cuda", dtype=torch.bfloat16
        )[local_expert_offset : local_expert_offset + 2]
    )
    target = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
    target_experts = torch.tensor([2, 5], device="cuda", dtype=torch.int64)
    target_probs = torch.tensor([0.625, 0.375], device="cuda", dtype=torch.float32)

    def _run(active_tokens: int, target_row: int) -> torch.Tensor:
        num_tokens = 512
        hidden_states = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
        routing_map = torch.full((num_tokens, topk), -1, device="cuda", dtype=torch.int64)
        routing_map[:active_tokens, 0] = 2
        routing_map[:active_tokens, 1] = 3
        probs = torch.rand(num_tokens, topk, device="cuda", dtype=torch.float32)
        probs[:active_tokens].fill_(0.5)
        hidden_states[target_row].copy_(target)
        routing_map[target_row].copy_(target_experts)
        probs[target_row].copy_(target_probs)
        return flashinfer_routed_mxfp8_moe(
            hidden_states,
            routing_map,
            probs,
            fc1_weight,
            fc2_weight,
            num_experts=num_experts,
            local_expert_offset=local_expert_offset,
            activation_type=6,
        )[target_row]

    with torch.no_grad():
        output_alone = _run(1, 0)
        output_batched = _run(128, 73)

    assert torch.equal(output_alone, output_batched), (
        "FlashInfer routed MXFP8 output changed with the batch; max abs diff: "
        f"{(output_alone.float() - output_batched.float()).abs().max().item()}"
    )
    if not any(
        local_expert_offset <= expert < local_expert_offset + 2
        for expert in target_experts.tolist()
    ):
        assert torch.count_nonzero(output_alone).item() == 0


@pytest.mark.parametrize("clamp_scale", [None, 16.0])
def test_bf16_flashinfer_nvls_uses_dispatcher_copy_fallback(monkeypatch, clamp_scale):
    from megatron.core.transformer.moe import experts

    expected = torch.empty(4, 8, dtype=torch.bfloat16)
    captured = {}
    clamped_relu2 = object()

    def cutlass_fused_moe(*args, **kwargs):
        captured["output"] = kwargs["output"]
        captured.update(kwargs)
        return (expected,)

    monkeypatch.setattr(experts, "HAVE_FLASHINFER", True)
    monkeypatch.setattr(
        experts, "ActivationType", SimpleNamespace(ClampedRelu2=clamped_relu2), raising=False
    )
    monkeypatch.setattr(
        experts, "fused_moe", SimpleNamespace(cutlass_fused_moe=cutlass_fused_moe), raising=False
    )

    grouped_mlp = SimpleNamespace(
        _uses_mxfp8_weights=False,
        _nvfp4_weights=None,
        _fc1_weight=torch.empty(2, 8, 8, dtype=torch.bfloat16),
        _fc2_weight=torch.empty(2, 8, 8, dtype=torch.bfloat16),
        _flashinfer_activation_type=clamped_relu2,
        _activation_clamp_scale=clamp_scale,
        _flashinfer_clamp_limit=torch.tensor([16.0], dtype=torch.float32),
        _nvls_dispatcher=True,
        ep_group=SimpleNamespace(size=lambda: 2, rank=lambda: 0),
    )
    output, bias = experts.InferenceGroupedMLP._flashinfer_forward(
        grouped_mlp,
        torch.empty(4, 8, dtype=torch.bfloat16),
        torch.zeros(4, 1, dtype=torch.int64),
        torch.zeros(4, 1, dtype=torch.float32),
    )

    assert output is expected
    assert bias is None
    assert captured["output"] is None
    if clamp_scale is not None:
        assert torch.equal(captured["clamped_relu2_limit"], torch.tensor([clamp_scale]))
    else:
        assert "clamped_relu2_limit" not in captured
    assert "swiglu_limit" not in captured


def test_flashinfer_nvls_clears_routing_before_metadata_fence(monkeypatch):
    from megatron.core.inference.moe import InferenceGroupedGemmBackend
    from megatron.core.transformer.moe import token_dispatcher_inference

    dispatcher_cls = token_dispatcher_inference.NVLSAllGatherVDispatcher
    base_cls = token_dispatcher_inference.InferenceAllGatherDispatcherBase
    calls = []

    class RoutingTensor:
        def fill_(self, value):
            calls.append(("clear", value))

    monkeypatch.setattr(dispatcher_cls, "_symm_agv_routing", {"tensor": RoutingTensor()})
    monkeypatch.setattr(
        dispatcher_cls, "_symm_metadata", {"tensor": object(), "handle": object()}, raising=False
    )
    monkeypatch.setattr(dispatcher_cls, "_step_metadata", object())
    monkeypatch.setattr(base_cls, "_host_valid_tokens_estimate", 0)
    monkeypatch.setattr(
        token_dispatcher_inference,
        "fused_metadata_update",
        lambda **kwargs: calls.append(("metadata", kwargs["local_tokens"])),
    )
    dispatcher = SimpleNamespace(
        config=SimpleNamespace(
            inference_grouped_gemm_backend=InferenceGroupedGemmBackend.FLASHINFER
        ),
        tp_size=1,
        ep_size=4,
    )

    dispatcher_cls.update_metadata(dispatcher, local_tokens=7)

    assert calls == [("clear", -1), ("metadata", 7)]
    assert base_cls._host_valid_tokens_estimate == 28


# ──────────────────────────────────────────────────────────────────────
# MXFP8 MoE kernel selection (inference_flashinfer_moe_kernel)
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("supported", [True, False], ids=["routed-clamped", "no-routed-clamped"])
@pytest.mark.parametrize(
    ("moe_kernel", "clamped", "expected_supported", "expected_unsupported"),
    [
        ("auto", True, "trtllm", "cutlass"),
        ("auto", False, "trtllm", "trtllm"),
        ("cutlass", True, "cutlass", "cutlass"),
        ("trtllm", True, "trtllm", "trtllm"),
        ("trtllm", False, "trtllm", "trtllm"),
    ],
)
def test_flashinfer_mxfp8_kernel_resolution(
    monkeypatch, supported, moe_kernel, clamped, expected_supported, expected_unsupported
):
    """'auto' takes TRT-LLM unless the routed kernel cannot fuse ClampedRelu2."""
    monkeypatch.setattr(
        flashinfer_mxfp8_module, "flashinfer_routed_mxfp8_supports_clamped_relu2", lambda: supported
    )
    expected = expected_supported if supported else expected_unsupported
    resolved = flashinfer_mxfp8_module.resolve_flashinfer_mxfp8_kernel(moe_kernel, clamped)
    assert resolved.value == expected


@pytest.mark.parametrize(
    ("version", "has_validator", "supported"),
    [
        ("0.7.6", False, False),
        ("0.7.6.post1", False, False),
        ("0.7.7rc1", False, True),
        ("0.7.7rc2", True, True),
        ("0.8.0", False, True),
        # Source builds with a local version are detected from the API.
        ("0.0.0+unknown", True, True),
        ("0.0.0+unknown", False, False),
    ],
)
def test_routed_clamped_relu2_capability_detection(monkeypatch, version, has_validator, supported):
    flashinfer = pytest.importorskip("flashinfer")
    fused_moe_core = pytest.importorskip("flashinfer.fused_moe.core")
    from megatron.core.inference.moe import flashinfer_mxfp8

    monkeypatch.setattr(flashinfer_mxfp8, "HAVE_FLASHINFER_ROUTED_MXFP8", True)
    monkeypatch.setattr(flashinfer_mxfp8, "HAVE_FLASHINFER_CUTLASS_MXFP8", True)
    monkeypatch.setattr(flashinfer, "__version__", version)
    if not hasattr(fused_moe_core.ActivationType, "ClampedRelu2"):
        pytest.skip("FlashInfer predates ActivationType.ClampedRelu2")
    if has_validator:
        monkeypatch.setattr(
            fused_moe_core, "_validate_clamped_relu2_params", lambda *a: None, raising=False
        )
    else:
        monkeypatch.delattr(fused_moe_core, "_validate_clamped_relu2_params", raising=False)

    assert flashinfer_mxfp8.flashinfer_routed_mxfp8_supports_clamped_relu2() is supported
    require = flashinfer_mxfp8.require_flashinfer_mxfp8_kernel
    # CUTLASS and 'auto' (which falls back to CUTLASS) never need routed ClampedRelu2.
    require("cutlass", clamped=True)
    require("auto", clamped=True)
    require("trtllm", clamped=False)
    if supported:
        require("trtllm", clamped=True)
    else:
        with pytest.raises(RuntimeError, match=r"requires flashinfer-python >= 0\.7\.7rc1"):
            require("trtllm", clamped=True)


def test_routed_clamped_relu2_capability_requires_routed_api(monkeypatch):
    from megatron.core.inference.moe import flashinfer_mxfp8

    monkeypatch.setattr(flashinfer_mxfp8, "HAVE_FLASHINFER_ROUTED_MXFP8", False)
    assert not flashinfer_mxfp8.flashinfer_routed_mxfp8_supports_clamped_relu2()


@pytest.mark.parametrize("supported", [True, False], ids=["routed-clamped", "no-routed-clamped"])
@pytest.mark.parametrize("moe_kernel", ["auto", "cutlass", "trtllm"])
@pytest.mark.parametrize("option", ["token_capacity", "batch_invariant"])
def test_clamped_routed_only_options_follow_the_resolved_kernel(
    monkeypatch, supported, moe_kernel, option
):
    """Token capacity and batch_invariant_mode need the routed kernel for clamped MXFP8.

    They are accepted exactly when the configured kernel resolves to TRT-LLM routed, so
    'auto' accepts them only with a FlashInfer whose routed kernel fuses ClampedRelu2.
    """
    monkeypatch.setattr(
        flashinfer_mxfp8_module, "flashinfer_routed_mxfp8_supports_clamped_relu2", lambda: supported
    )
    kwargs = dict(
        activation_func_tanh_clamp_scale=16.0,
        inference_flashinfer_moe_kernel=moe_kernel,
        inference_flashinfer_mxfp8_token_capacity=None,
    )
    if option == "token_capacity":
        kwargs["inference_flashinfer_mxfp8_token_capacity"] = 1024
        message = "not CUTLASS ClampedRelu2"
    else:
        kwargs.update(
            batch_invariant_mode=True,
            params_dtype=torch.bfloat16,
            attention_backend=AttnBackend.flash,
            flash_attention_version=4,
            attention_dropout=0.0,
        )
        message = "does not support batch_invariant_mode"
    routed = moe_kernel == "trtllm" or (moe_kernel == "auto" and supported)
    if routed:
        _make_bounded_mxfp8_config(**kwargs)
    else:
        with pytest.raises(ValueError, match=message):
            _make_bounded_mxfp8_config(**kwargs)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        # Explicit kernels select between MXFP8 FlashInfer kernels only.
        ({"fp8": None, "fp8_param": False}, "with MXFP8 expert weights"),
        (
            {"inference_grouped_gemm_backend": "vllm", "expert_model_parallel_size": 1},
            "requires inference_grouped_gemm_backend='flashinfer'",
        ),
        # CUTLASS MXFP8 is validated only for the clamped activation.
        ({"activation_func_tanh_clamp_scale": None}, "validated only for tanh-clamped"),
    ],
)
def test_flashinfer_moe_kernel_config_rejects_unsupported(overrides, message):
    kwargs = dict(
        activation_func_tanh_clamp_scale=16.0,
        inference_flashinfer_moe_kernel="cutlass",
        inference_flashinfer_mxfp8_token_capacity=None,
    )
    kwargs.update(overrides)
    with pytest.raises(ValueError, match=message):
        _make_bounded_mxfp8_config(**kwargs)


def test_flashinfer_mxfp8_forward_passes_routed_clamp_limit(monkeypatch):
    """The routed kernel receives the per-local-expert FP32 ClampedRelu2 scales."""
    from megatron.core.transformer.moe import experts

    captured = {}

    def routed(hidden, routing_map, probs, fc1, fc2, **kwargs):
        captured.update(fc1=fc1, **kwargs)
        return hidden

    monkeypatch.setattr(experts, "HAVE_FLASHINFER", True)
    monkeypatch.setattr(
        experts,
        "ActivationType",
        SimpleNamespace(ClampedRelu2=SimpleNamespace(value=12)),
        raising=False,
    )
    monkeypatch.setattr(experts, "flashinfer_routed_mxfp8_moe", routed)
    weight = flashinfer_mxfp8_module.FlashInferRoutedMXFP8Weight(
        data=torch.empty(2, 128, 128),
        scale=torch.empty(2, 1),
        logical_rows=128,
        logical_cols=128,
        padded_rows=128,
        padded_cols=128,
    )
    routed_clamp = torch.full((2,), 16.0)
    grouped_mlp = SimpleNamespace(
        _uses_mxfp8_weights=True,
        _nvfp4_weights=None,
        _fc1_weight=weight,
        _fc2_weight=weight,
        _flashinfer_activation_type=experts.ActivationType.ClampedRelu2,
        _activation_clamp_scale=16.0,
        _flashinfer_clamp_limit=torch.tensor([16.0]),
        _flashinfer_routed_clamp_limit=routed_clamp,
        _flashinfer_mxfp8_token_capacity=None,
        _nvls_dispatcher=False,
        num_local_experts=2,
        ep_group=SimpleNamespace(size=lambda: 2, rank=lambda: 1),
    )
    with InferenceMode.active():
        experts.InferenceGroupedMLP._flashinfer_forward(
            grouped_mlp,
            torch.zeros(4, 128, dtype=torch.bfloat16),
            torch.zeros(4, 2, dtype=torch.int64),
            torch.zeros(4, 2, dtype=torch.float32),
        )
    assert captured["fc1"] is weight
    assert captured["activation_clamp_limit"] is routed_clamp
    assert captured["activation_type"] == 12
    assert captured["num_experts"] == 4 and captured["local_expert_offset"] == 2


# ──────────────────────────────────────────────────────────────────────
# TRT-LLM routed ClampedRelu2 numerics (needs Blackwell and FlashInfer >= 0.7.7rc1)
# ──────────────────────────────────────────────────────────────────────


def _routed_clamped_relu2_available() -> bool:
    return (
        _blackwell_or_newer()
        and flashinfer_mxfp8_module.flashinfer_routed_mxfp8_supports_clamped_relu2()
    )


def _stacked_mxfp8(weights):
    parts = [MXFP8Tensor.from_bf16(w, backend="triton") for w in weights]
    return MXFP8Tensor(
        data=torch.stack([p.data for p in parts]).contiguous(),
        scale=torch.stack([p.scale for p in parts]).contiguous(),
        backend="triton",
        dtype=torch.bfloat16,
    )


def _dequantize(stack):
    """BF16 values of a canonical MXFP8 stack, from its data bytes and UE8M0 scales."""
    experts, rows, cols = stack.data.shape
    out = []
    for expert in range(experts):
        exponent = flashinfer_mxfp8_module._unshuffle_cublas_scale(stack.scale[expert], rows, cols)
        scale = torch.pow(2.0, exponent.float() - 127).repeat_interleave(32, dim=1)
        out.append(stack.data[expert].float() * scale)
    return torch.stack(out)


def _clamped_moe_reference(x, routing, probs, fc1, fc2, local_expert_offset, clamp):
    out = torch.zeros(x.shape[0], fc2.shape[1], dtype=torch.float32, device=x.device)
    for expert in range(fc1.shape[0]):
        rows, slots = torch.nonzero(routing == local_expert_offset + expert, as_tuple=True)
        if rows.numel():
            h = x[rows].float() @ fc1[expert].t()
            h = (clamp * torch.tanh(torch.relu(h) / clamp)) ** 2
            out.index_add_(0, rows, (h @ fc2[expert].t()) * probs[rows, slots, None])
    return out


@pytest.mark.skipif(
    not _routed_clamped_relu2_available(),
    reason="TRT-LLM routed ClampedRelu2 needs Blackwell and FlashInfer >= 0.7.7rc1",
)
@pytest.mark.parametrize("local_expert_offset", [0, 4])
@pytest.mark.parametrize("tokens", [1, 37, 512])
def test_flashinfer_routed_clamped_relu2_matches_dequantized_reference(local_expert_offset, tokens):
    """Clamped routed MXFP8 MoE vs a BF16-dequant reference, with empty experts and padding rows.

    Also checks that padded rows (routed to -1) and tokens routed only to other EP ranks
    produce exact zeros, and that the kernel agrees with CUTLASS ClampedRelu2 within MXFP8 noise.
    """
    from flashinfer.fused_moe.core import ActivationType

    from megatron.core.inference.moe.flashinfer_mxfp8 import (
        flashinfer_routed_mxfp8_moe,
        prepare_routed_mxfp8_weights,
    )

    torch.manual_seed(tokens)
    num_experts, local_experts, hidden, ffn, topk, clamp = 8, 4, 256, 512, 2, 4.0
    # Large FC1 weights push many pre-activations past the clamp scale.
    fc1 = _stacked_mxfp8(
        (torch.randn(local_experts, ffn, hidden, device="cuda") * (8 / hidden**0.5)).to(
            torch.bfloat16
        )
    )
    fc2 = _stacked_mxfp8(
        (torch.randn(local_experts, hidden, ffn, device="cuda") / ffn**0.5).to(torch.bfloat16)
    )
    routed = (prepare_routed_mxfp8_weights(fc1), prepare_routed_mxfp8_weights(fc2))
    cutlass = (prepare_cutlass_mxfp8_weights(fc1), prepare_cutlass_mxfp8_weights(fc2))
    padded_rows = tokens + 16
    x = torch.randn(padded_rows, hidden, device="cuda", dtype=torch.bfloat16)
    # Experts {0, 1, 4, 5} only, so experts 2, 3, 6 and 7 stay empty on either EP rank.
    candidates = torch.tensor([0, 1, 4, 5], device="cuda")
    routing = candidates[torch.rand(padded_rows, 4, device="cuda").argsort(dim=1)[:, :topk]]
    routing[tokens:] = -1
    # The last real token routes only to the other EP rank's experts.
    other = 4 - local_expert_offset
    routing[tokens - 1] = torch.tensor([other, other + 1], device="cuda")
    probs = torch.rand(padded_rows, topk, device="cuda", dtype=torch.float32) + 0.1
    limit = torch.full((local_experts,), clamp, dtype=torch.float32, device="cuda")

    def run_routed():
        return flashinfer_routed_mxfp8_moe(
            x,
            routing,
            probs,
            *routed,
            num_experts=num_experts,
            local_expert_offset=local_expert_offset,
            activation_type=12,
            activation_clamp_limit=limit,
        )

    with torch.no_grad():
        output = run_routed()
        cutlass_output = flashinfer_cutlass_mxfp8_moe(
            x,
            routing,
            probs,
            *cutlass,
            ep_size=num_experts // local_experts,
            ep_rank=local_expert_offset // local_experts,
            activation_type=ActivationType.ClampedRelu2,
            activation_clamp_limit=torch.full((1,), clamp, dtype=torch.float32, device="cuda"),
        )
        assert torch.equal(
            run_routed(), output
        ), "routed ClampedRelu2 is not run-to-run deterministic"
    reference = _clamped_moe_reference(
        x, routing, probs, _dequantize(fc1), _dequantize(fc2), local_expert_offset, clamp
    )

    assert torch.count_nonzero(output[tokens - 1 :]) == 0
    assert torch.count_nonzero(cutlass_output[tokens - 1 :]) == 0
    valid = slice(0, tokens - 1)
    for name, actual in (("trtllm", output), ("cutlass", cutlass_output)):
        if tokens == 1:
            break
        difference = actual[valid].float() - reference[valid]
        relative_l2 = torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(
            reference[valid]
        )
        cosine = F.cosine_similarity(
            actual[valid].float().flatten(), reference[valid].flatten(), dim=0
        )
        # Input MXFP8 quantization and requantization of the activated FC1 output dominate.
        assert relative_l2 < 0.06, (name, relative_l2.item())
        assert cosine > 0.998, (name, cosine.item())


@pytest.mark.skipif(
    not _routed_clamped_relu2_available(),
    reason="TRT-LLM routed ClampedRelu2 needs Blackwell and FlashInfer >= 0.7.7rc1",
)
def test_flashinfer_routed_clamped_relu2_is_batch_invariant():
    """A token's routed ClampedRelu2 output must not depend on its batch or row position."""
    from megatron.core.inference.moe.flashinfer_mxfp8 import (
        flashinfer_routed_mxfp8_moe,
        prepare_routed_mxfp8_weights,
    )

    torch.manual_seed(5)
    hidden, ffn, local_experts = 256, 256, 4
    fc1 = prepare_routed_mxfp8_weights(
        _stacked_mxfp8(
            (torch.randn(local_experts, ffn, hidden, device="cuda") / 4).to(torch.bfloat16)
        )
    )
    fc2 = prepare_routed_mxfp8_weights(
        _stacked_mxfp8(
            (torch.randn(local_experts, hidden, ffn, device="cuda") / 16).to(torch.bfloat16)
        )
    )
    limit = torch.full((local_experts,), 2.0, dtype=torch.float32, device="cuda")
    target = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)

    def run(tokens, row):
        x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
        routing = torch.randint(0, 8, (tokens, 2), device="cuda")
        probs = torch.rand(tokens, 2, device="cuda", dtype=torch.float32)
        x[row], routing[row], probs[row] = target, torch.tensor([1, 6], device="cuda"), 0.5
        return flashinfer_routed_mxfp8_moe(
            x,
            routing,
            probs,
            fc1,
            fc2,
            num_experts=8,
            local_expert_offset=0,
            activation_type=12,
            activation_clamp_limit=limit,
        )[row]

    with torch.no_grad():
        assert torch.equal(run(1, 0), run(700, 311))
