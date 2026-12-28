# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared numerical references, configuration and dispatch tracing for grouped MLP tests."""

import functools

import pytest
import torch
import torch.nn.functional as F

from megatron.core.extensions.transformer_engine import (
    HAVE_TE,
    TEColumnParallelGroupedLinear,
    TERowParallelGroupedLinear,
)
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules, TEGroupedMLP
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import require_canonical_grouped_glu

if HAVE_TE:
    import transformer_engine.pytorch as te
    from transformer_engine.common import recipe as te_recipe


requires_canonical_glu_hardware = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="Canonical grouped GLU requires SM100/103.",
)


def canonical_fused_type(precision):
    """Return the fused class expected for the selected compute recipe."""
    return (
        te.ops.fused.GroupedMLP_CuTeGEMMGLUBf16
        if precision == "bf16"
        else te.ops.fused.GroupedMLP_CuTeGEMMGLU
    )


def canonical_recipe(precision):
    if precision == "mxfp8":
        return te_recipe.MXFP8BlockScaling()
    if precision == "nvfp4":
        # Remove RNG ordering as a confounder between sharded and unsharded executions.
        return te_recipe.NVFP4BlockScaling(disable_stochastic_rounding=True)
    return None


def canonical_config(precision, *, egtp_size=1, **overrides):
    settings = dict(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=8,
        num_moe_experts=3,
        moe_ffn_hidden_size=256,
        moe_router_topk=2,
        moe_grouped_gemm=True,
        moe_single_grouped_weight=False,
        moe_mlp_glu_interleave_size=None,
        moe_token_dispatcher_type="alltoall",
        moe_router_padding_for_quantization=precision != "bf16",
        use_transformer_engine_op_fuser=True,
        expert_gtp_weight_remat_size=egtp_size,
        gradient_accumulation_fusion=True,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        bias_activation_fusion=False,
        bias_dropout_fusion=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        fp8="e4m3" if precision == "mxfp8" else None,
        fp8_recipe="mxfp8",
        fp4="e2m1" if precision == "nvfp4" else None,
        fp4_recipe="nvfp4",
    )
    settings.update(overrides)
    return TransformerConfig(**settings)


def canonical_experts(config, groups):
    return TEGroupedMLP(
        3,
        config,
        GroupedMLPSubmodules(TEColumnParallelGroupedLinear, TERowParallelGroupedLinear),
        pg_collection=groups,
    )


def assert_canonical_fused(experts, precision):
    (ops,) = experts._fused_ops
    forward_ops = ops._module_groups[0]._forward_ops
    expected_type = canonical_fused_type(precision)
    assert len(forward_ops) == 1
    assert isinstance(forward_ops[0][0], expected_type), "canonical fusion silently fell back"
    assert forward_ops[0][0]._gate_then_up


@pytest.fixture
def traced_canonical_glu(monkeypatch, precision):
    """Trace the actual wrappers, without replacing any numerical implementation."""
    cudnn = require_canonical_grouped_glu(precision)
    calls = []
    for name, kind in (
        ("grouped_gemm_glu_wrapper_sm100", "fwd"),
        ("grouped_gemm_glu_hadamard_wrapper_sm100", "fwd"),
        ("grouped_gemm_glu_hadamard_quant_wrapper_sm100", "fwd"),
        ("grouped_gemm_dglu_wrapper_sm100", "bwd"),
    ):
        original = getattr(cudnn, name, None)
        if original is None:
            continue

        def wrap(original, kind):
            @functools.wraps(original)
            def traced(*args, **kwargs):
                calls.append((kind, kwargs.get("glu_layout"), kwargs.get("b_tensor") is None))
                return original(*args, **kwargs)

            return traced

        monkeypatch.setattr(cudnn, name, wrap(original, kind))
    kernel_getters = (
        te.ops.fused.GroupedMLP_CuTeGEMMGLU.grouped_gemm_activation_kernel,
        te.ops.fused.GroupedMLP_CuTeGEMMGLU.grouped_gemm_dactivation_kernel,
        te.ops.fused.GroupedMLP_CuTeGEMMGLUBf16.grouped_gemm_activation_kernel,
        te.ops.fused.GroupedMLP_CuTeGEMMGLUBf16.grouped_gemm_dactivation_kernel,
        te.ops.fused.GroupedMLP_CuTeGEMMGLU.grouped_gemm_act_hadamard_kernel,
        te.ops.fused.GroupedMLP_CuTeGEMMGLU.grouped_gemm_act_hadamard_quant_kernel,
    )
    for get_kernel in kernel_getters:
        get_kernel.cache_clear()
    try:
        yield calls
    finally:
        for get_kernel in kernel_getters:
            get_kernel.cache_clear()


def _reference_mlp(inputs, probs, weights, splits):
    """Independent per-expert GEMMs with BF16 boundaries and FP32 weight gradients.

    Reference weights contain exactly BF16-representable values in FP32 leaves. Explicit
    FP32 accumulation followed by a BF16 cast models the GEMM's output rounding while
    retaining FP32 wgrad, like TE's main_grad. SwiGLU and its probability multiply are
    evaluated together in FP32 before the activation output is rounded to BF16.
    """
    outputs = []
    offset = 0
    for expert, count in enumerate(splits):
        x = inputs[offset : offset + count]
        p = probs[offset : offset + count, None]
        hidden = F.linear(x.float(), weights[f"linear_fc1.weight{expert}"]).to(torch.bfloat16)
        gate, value = hidden.float().chunk(2, dim=-1)
        activated = (F.silu(gate) * value * p).to(torch.bfloat16)
        outputs.append(
            F.linear(activated.float(), weights[f"linear_fc2.weight{expert}"]).to(torch.bfloat16)
        )
        offset += count
    return torch.cat(outputs)


def _assert_bf16_close(actual, expected, label):
    """Bound both aggregate error and outliers relative to the reference signal.

    Different GEMM accumulation orders and BF16 activation-gradient rounding preclude
    bitwise comparison. The 1.2% RMS bound allows a few BF16 roundings, while remaining
    below typical MXFP8 quantization error. Normalized weights keep the signal O(1), so
    small initialized outputs cannot make an absolute tolerance hide the regression.
    """
    actual, expected = actual.detach().float(), expected.detach().float()
    assert torch.isfinite(actual).all(), f"{label}: nonfinite result"
    scale = expected.square().mean().sqrt().clamp_min(1e-12)
    error = actual - expected
    relative_rms = (error.square().mean().sqrt() / scale).item()
    relative_max = (error.abs().max() / scale).item()
    assert relative_rms < 0.012, f"{label}: relative RMS error {relative_rms:.6f} >= 0.012"
    assert relative_max < 0.12, f"{label}: max error / reference RMS {relative_max:.6f} >= 0.12"
