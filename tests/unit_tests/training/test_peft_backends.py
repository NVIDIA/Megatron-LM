# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Restored LoRA backends preserve the unfused calculation."""

import subprocess
import sys
import textwrap
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch
from torch import nn

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TEColumnParallelLinear,
    TEFusedMLP,
    TEFusedMLPWithGroupedLinear,
    TELayerNormColumnParallelLinear,
    TELinear,
    TELMHeadColumnParallelLinear,
    TEQuantizationParams,
    TEQuantizationRecipe,
    TERowParallelLinear,
)
from megatron.core.fusions.fused_bias_gelu import bias_gelu_impl
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.inference_layers import InferenceLayerNormColumnParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.peft.adapters import ParallelLinearAdapter
from megatron.core.transformer.peft.expert_adapters import GroupedExpertLinearAdapter
from megatron.core.transformer.peft.fused_lora import TEFusedLoRALinear, TEFusedLoRAMergeLinear
from megatron.core.transformer.peft.lora import LoRALinear
from megatron.core.transformer.transformer_config import MLATransformerConfig, TransformerConfig
from megatron.core.utils import is_te_min_version
from megatron.training.peft import LoRAConfig
from megatron.training.peft.transform import apply_lora
from tests.unit_tests.test_utilities import Utils


def test_fused_lora_import_without_transformer_engine():
    code = textwrap.dedent("""
        import sys
        sys.modules["transformer_engine"] = None
        sys.modules["apex"] = None
        from megatron.core.transformer.peft.fused_lora import TEFusedLoRALinear

        try:
            TEFusedLoRALinear(None, None)
        except ImportError as error:
            assert "Fused LoRA requires Transformer Engine" in str(error)
        else:
            raise AssertionError("Selecting fused LoRA without TE must fail clearly")
        """)
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
        timeout=60,
    )


@pytest.fixture
def groups():
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield ProcessGroupCollection.use_mpu_process_groups()
    finally:
        torch.set_float32_matmul_precision(precision)
        Utils.destroy_model_parallel()


def make_fused_layer(groups, merge_only=False, dtype=torch.bfloat16, deferred_bias=False):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        bf16=dtype == torch.bfloat16,
        params_dtype=dtype,
        gradient_accumulation_fusion=False,
        use_transformer_engine_op_fuser=True,
    )
    model = nn.Module()
    model.proj = TELinear(
        64,
        64,
        config=config,
        parallel_mode="duplicated",
        bias=deferred_bias,
        init_method=config.init_method,
        skip_bias_add=deferred_bias,
        skip_weight_param_allocation=False,
        tp_group=None,
    )
    apply_lora(
        model,
        LoRAConfig(target_modules=["proj"], dim=32, alpha=48, lora_B_init_method="normal"),
        pg_collection=groups,
    )
    layer = model.proj.cuda()
    assert isinstance(layer, TEFusedLoRALinear)
    if merge_only:
        layer = TEFusedLoRAMergeLinear(layer.to_wrap, layer.adapter, pg_collection=groups)
    return layer


def make_fused_lora_mlp(groups, grouped=False, *, target=False, interleave=None):
    """Build the actual fused dense MLP selected by native recipes, then attach LoRA."""
    if grouped and not is_te_min_version("2.14.0"):
        pytest.skip("Grouped dense MLP fusion requires Transformer Engine >= 2.14")
    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        ffn_hidden_size=128,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        bias_activation_fusion=False,
        gradient_accumulation_fusion=False,
        use_transformer_engine_op_fuser=not target,
        te_mlp_op_fusion=["dense"] if target else [],
        mlp_glu_interleave_size=interleave,
        params_dtype=torch.bfloat16 if interleave else torch.float32,
        bf16=interleave is not None,
    )
    cls = TEFusedMLPWithGroupedLinear if grouped else TEFusedMLP
    model = cls(
        config,
        MLPSubmodules(linear_fc1=TELayerNormColumnParallelLinear, linear_fc2=TERowParallelLinear),
        tp_group=groups.tp,
    ).cuda()
    apply_lora(
        model, LoRAConfig(dim=16, alpha=32, lora_B_init_method="normal"), pg_collection=groups
    )
    return model


def test_dense_mlp_lora_rejects_interleaved_rows(groups):
    with pytest.raises(NotImplementedError, match="mlp_glu_interleave_size"):
        make_fused_lora_mlp(groups, grouped=True, target=True, interleave=32)


@pytest.mark.parametrize("grouped,target", [(False, False), (True, False), (True, True)])
def test_fused_dense_mlp_lora_forward_backward(groups, grouped, target):
    mlp = make_fused_lora_mlp(groups, grouped, target=target)
    x = torch.randn(256, 1, 64, device="cuda", requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    actual, bias = mlp(x)
    assert bias is None

    # Independent reference: norm -> (FC1 + LoRA) -> SwiGLU -> (FC2 + LoRA).
    fc1, fc2 = mlp.linear_fc1, mlp.linear_fc2
    normalized = torch.nn.functional.layer_norm(
        ref_x,
        (64,),
        fc1.to_wrap.layer_norm_weight,
        fc1.to_wrap.layer_norm_bias,
        mlp.config.layernorm_epsilon,
    )

    def projection(value, layer):
        adapter = layer.adapter
        return torch.nn.functional.linear(value, layer.to_wrap.weight) + (
            torch.nn.functional.linear(
                torch.nn.functional.linear(value, adapter.linear_in.weight),
                adapter.linear_out.weight,
            )
            * (adapter.alpha / adapter.dim)
        )

    gate, up = projection(normalized, fc1).chunk(2, dim=-1)
    expected = projection(torch.nn.functional.silu(gate) * up, fc2)

    def compare(actual, expected):
        # TE can use TF32 independently of PyTorch's precision setting. Compare
        # normalized error through the composed MLP, including cancellation near zero.
        error = torch.linalg.vector_norm(actual - expected)
        norm = torch.linalg.vector_norm(expected)
        assert error <= 0.003 * norm + 1e-6, (error.item(), norm.item())

    compare(actual, expected)
    parameters = [p for p in mlp.parameters() if p.requires_grad]
    grad = torch.randn_like(actual)
    expected_grads = torch.autograd.grad(expected, [ref_x, *parameters], grad)
    actual.backward(grad)
    for actual_grad, expected_grad in zip([x.grad, *(p.grad for p in parameters)], expected_grads):
        compare(actual_grad, expected_grad)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in parameters)
    assert all(p.grad is None for p in mlp.parameters() if not p.requires_grad)


@pytest.mark.parametrize(
    "feature",
    ["mlp_fusion", "routed", "te_megakernel", "per_expert_capacity", "shared_outer_capacity"],
)
def test_grouped_lora_rejects_unsupported_execution(groups, feature):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_moe_experts=2,
        gradient_accumulation_fusion=False,
    )
    model = nn.Module()
    model.config = config
    model.mlp = nn.Module()
    model.mlp.experts = nn.Module()
    model.mlp.experts.linear_fc1 = TEColumnParallelGroupedLinear(
        2,
        32,
        64,
        config=config,
        init_method=config.init_method,
        bias=False,
        skip_bias_add=True,
        is_expert=True,
        pg_collection=groups,
    )
    peft = LoRAConfig(target_modules=["linear_fc1"])
    if feature == "mlp_fusion":
        config.use_transformer_engine_op_fuser = True
        message = "Transformer Engine MLP fusion"
    elif feature == "routed":
        config.te_mlp_op_fusion = ["routed_expert"]
        message = "Transformer Engine MLP fusion"
    elif feature == "te_megakernel":
        config.moe_megakernel_backend = "te"
        config.moe_grouped_gemm = True
        config.moe_use_grouped_tensor = True
        config.moe_single_grouped_weight = True
        config.expert_model_parallel_size = 2
        config.bf16 = True
        config.params_dtype = torch.bfloat16
        config.gated_linear_unit = True
        config.activation_func = torch.nn.functional.silu
        config.add_bias_linear = False
        config._validate_te_fused_moe_op()
        message = "moe_megakernel_backend"
    else:
        config.moe_expert_rank_capacity_factor = 1.0
        peft.share_expert_adapters = feature != "per_expert_capacity"
        peft.experts_shared_outer_loras = feature == "shared_outer_capacity"
        message = "static expert rank capacity"
    with pytest.raises(NotImplementedError, match=message):
        apply_lora(model, peft, pg_collection=groups)


@pytest.mark.parametrize("target", [False, True])
def test_shared_expert_lora_rejects_grouped_fusion(groups, target):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        gradient_accumulation_fusion=False,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        use_grouped_gemm_for_shared_expert=not target,
        te_mlp_op_fusion=["shared_expert"] if target else [],
        num_moe_experts=2,
        moe_shared_expert_intermediate_size=128,
    )
    model = nn.Module()
    model.mlp = nn.Module()
    model.mlp.shared_experts = nn.Module()
    model.mlp.shared_experts.linear_fc1 = TEColumnParallelLinear(
        64,
        128,
        config=config,
        init_method=config.init_method,
        bias=False,
        gather_output=False,
        skip_bias_add=True,
        is_expert=False,
        tp_group=groups.tp,
    )
    with pytest.raises(NotImplementedError, match="use_grouped_gemm_for_shared_expert"):
        apply_lora(model, LoRAConfig(target_modules=["linear_fc1"]), pg_collection=groups)


@pytest.mark.parametrize("projection", ["linear_qkv", "linear_fc1"])
@pytest.mark.parametrize("implementation", ["transformer_engine", "inference_optimized"])
def test_inference_lora_requires_normalized_projection_input(groups, projection, implementation):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        normalization="RMSNorm",
        transformer_impl=implementation,
        add_bias_linear=False,
        gradient_accumulation_fusion=False,
    )
    linear_type = (
        InferenceLayerNormColumnParallelLinear
        if implementation == "inference_optimized"
        else TELayerNormColumnParallelLinear
    )
    layer = linear_type(
        64,
        64,
        config=config,
        init_method=config.init_method,
        bias=False,
        gather_output=False,
        skip_bias_add=False,
        is_expert=False,
        tp_group=groups.tp,
    )
    model = nn.Module()
    model.add_module(projection, layer)
    peft = LoRAConfig(target_modules=[projection], dim=2, alpha=2)
    if implementation == "inference_optimized":
        with pytest.raises(NotImplementedError, match="inference_optimized"):
            apply_lora(model, peft, pg_collection=groups, training=False)
        return
    with torch.no_grad():
        layer.weight.zero_()
        layer.layer_norm_weight.fill_(2)
    apply_lora(model, peft, pg_collection=groups, training=False)
    model.cuda()
    wrapped = getattr(model, projection)
    with torch.no_grad():
        wrapped.adapter.linear_in.weight.fill_(0.125)
        wrapped.adapter.linear_out.weight.fill_(0.25)
        x = torch.arange(128, device="cuda", dtype=torch.float32).reshape(2, 1, 64) / 128
        actual, _ = wrapped(x)
        normalized = torch.nn.functional.rms_norm(
            x, (64,), layer.layer_norm_weight, config.layernorm_epsilon
        )
        expected = (normalized.sum(-1, keepdim=True) * 0.0625).expand_as(actual)
        torch.testing.assert_close(actual, expected)
        assert not torch.allclose(actual, (x.sum(-1, keepdim=True) * 0.0625).expand_as(actual))


def make_te_lora_output_head(groups, gather_output=True, sequence_parallel=False):
    """Build the real TE output-head wrapper; callers choose its compute context."""
    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        tensor_model_parallel_size=groups.tp.size(),
        sequence_parallel=sequence_parallel,
        gradient_accumulation_fusion=False,
        fp8="e4m3",
        fp8_recipe="mxfp8",
        fp8_output_proj=True,
    )
    model = nn.Module()
    model.output_layer = TELMHeadColumnParallelLinear(
        64,
        128,
        config=config,
        init_method=config.init_method,
        bias=False,
        gather_output=gather_output,
        tp_group=groups.tp,
    )
    with torch.no_grad():
        model.output_layer.weight.zero_()
    apply_lora(
        model, LoRAConfig(target_modules=["output_layer"], dim=2, alpha=2), pg_collection=groups
    )
    layer = model.output_layer.cuda()
    with torch.no_grad():
        layer.adapter.linear_in.weight.fill_(0.125)
        layer.adapter.linear_out.weight.fill_(0.25 * (groups.tp.rank() + 1))
    return layer


@pytest.mark.parametrize("gather,runtime_gather", [(True, None), (False, True), (True, False)])
def test_te_output_head_adapter_gathers_with_base(monkeypatch, gather, runtime_gather):
    if Utils.world_size < 2:
        pytest.skip("Requires two TP ranks")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        # Exercise real TE head/TP communication on Ada too, without MXFP8 quantization.
        monkeypatch.setattr(
            "megatron.core.fp8_utils.get_fp8_context", lambda *a, **k: nullcontext()
        )
        layer = make_te_lora_output_head(groups, gather)
        x = (torch.arange(128, device="cuda", dtype=torch.float32) / 128).reshape(2, 1, 64)
        x.requires_grad_()
        if runtime_gather is True:
            output, _ = layer(x, None, runtime_gather)  # Positional runtime override.
        else:
            output, _ = layer(x, runtime_gather_output=runtime_gather)
        delta = (x.sum(dim=-1, keepdim=True) * 0.0625).expand(2, 1, 64)
        if runtime_gather is False:
            expected = delta * (groups.tp.rank() + 1)
        else:
            expected = torch.cat((delta, delta * 2), dim=-1)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        output.sum().backward()
        # TP backward sums the two output shards, regardless of output gathering.
        torch.testing.assert_close(x.grad, torch.full_like(x, 12), rtol=0, atol=0)
        torch.testing.assert_close(
            layer.adapter.linear_in.weight.grad, x.detach().sum((0, 1))[None] * 48, rtol=0, atol=0
        )
        torch.testing.assert_close(
            layer.adapter.linear_out.weight.grad,
            torch.full_like(layer.adapter.linear_out.weight, x.detach().sum().item() * 0.125),
            rtol=0,
            atol=0,
        )
        assert layer.weight.grad is None
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("fused", [False, True])
def test_mla_q_up_lora_requires_unfused_projection(groups, fused):
    config = MLATransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        gradient_accumulation_fusion=False,
        fp8="e4m3" if fused else None,
        fp8_recipe="mxfp8",
        fp8_dot_product_attention=fused,
        attention_dropout=0.0,
        use_fused_mla_q_uproj=fused,
    )
    model = nn.Module()
    model.linear_q_up_proj = TELayerNormColumnParallelLinear(
        64,
        64,
        config=config,
        init_method=config.init_method,
        bias=False,
        gather_output=False,
        skip_bias_add=False,
        is_expert=False,
        tp_group=groups.tp,
    )
    # Only the projection is built here; the fused attention path itself needs Blackwell.
    peft = LoRAConfig(target_modules=["linear_q_up_proj"], dim=16)
    if fused:
        with pytest.raises(NotImplementedError, match="use_fused_mla_q_uproj=False"):
            apply_lora(model, peft, pg_collection=groups)
    else:
        apply_lora(model, peft, pg_collection=groups)
        x = torch.randn(16, 1, 64, device="cuda", requires_grad=True)
        output, _ = model.linear_q_up_proj(x)
        output.square().sum().backward()
        assert model.linear_q_up_proj.adapter.linear_out.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("input_is_parallel", [False, True])
def test_adapter_does_not_defer_embedding_gradients(groups, input_is_parallel):
    config = TransformerConfig(
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
        gradient_accumulation_fusion=True,
        defer_embedding_wgrad_compute=True,
    )
    adapter = ParallelLinearAdapter(
        32,
        32,
        16,
        input_is_parallel=input_is_parallel,
        base_linear_name="linear_fc2" if input_is_parallel else "linear_fc1",
        activation="identity",
        row_init_method="normal",
        model_parallel_config=config,
        pg_collection=groups,
    ).cuda()
    # Fused gradient accumulation writes to the optimizer's main_grad buffers.
    for parameter in adapter.parameters():
        parameter.main_grad = torch.zeros_like(parameter)
    x = torch.randn(16, 1, 32, device="cuda", requires_grad=True)
    adapter(x).square().sum().backward()
    assert x.grad.abs().sum() > 0
    assert all(parameter.main_grad.abs().sum() > 0 for parameter in adapter.parameters())
    assert config.defer_embedding_wgrad_compute  # The model's embedding policy is unchanged.


def test_fused_lora_preserves_deferred_bias_for_gelu(groups):
    layer = make_fused_layer(groups, deferred_bias=True)
    with torch.no_grad():
        layer.to_wrap.bias.fill_(0.25)
    reference = LoRALinear(layer.to_wrap, layer.adapter, pg_collection=groups)
    x = torch.randn(16, 1, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    actual, bias = layer(x)
    expected, expected_bias = reference(x)
    assert bias is not None
    torch.testing.assert_close(bias, expected_bias, rtol=0, atol=0)
    actual = bias_gelu_impl(actual, bias)
    expected = bias_gelu_impl(expected, expected_bias)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_fused_lora_preserves_bf16_override_inside_fp8(groups):
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import Float8CurrentScaling

    layer = make_fused_layer(groups)
    layer.to_wrap.te_quant_params = TEQuantizationParams(
        training_recipe=TEQuantizationRecipe(), evaluation_recipe=None
    )
    reference = LoRALinear(layer.to_wrap, layer.adapter, pg_collection=groups)
    x = torch.randn(16, 1, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with te.fp8_autocast(enabled=True, fp8_recipe=Float8CurrentScaling()):
        expected = reference(x)[0]
        actual = layer(x)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    assert torch.isfinite(x.grad).all()


def make_fc1_overlap_disabled_lora(groups, input_regather=False):
    """FC1 disables its overlap while the model-wide/QKV overlap stays enabled."""
    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        tensor_model_parallel_size=groups.tp.size(),
        sequence_parallel=True,
        normalization="RMSNorm",
        gradient_accumulation_fusion=False,
        tp_comm_overlap=True,
        tp_comm_overlap_disable_fc1=True,
        tp_comm_overlap_disable_qkv=False,
        tp_comm_bulk_wgrad=False,
        tp_comm_bulk_dgrad=False,
    )
    model = nn.Module()
    model.linear_fc1 = TELayerNormColumnParallelLinear(
        64,
        128,
        config=config,
        init_method=config.init_method,
        bias=False,
        gather_output=False,
        skip_bias_add=False,
        is_expert=False,
        tp_comm_buffer_name="fc1",
        tp_group=groups.tp,
    )
    with torch.no_grad():
        model.linear_fc1.weight.zero_()
        model.linear_fc1.layer_norm_weight.fill_(2)
    apply_lora(
        model,
        LoRAConfig(
            target_modules=["linear_fc1"],
            dim=2,
            alpha=2,
            sequence_parallel_input_regather=input_regather,
        ),
        pg_collection=groups,
    )
    model.cuda()
    layer = model.linear_fc1
    with torch.no_grad():
        layer.adapter.linear_in.weight.fill_(0.125)
        layer.adapter.linear_out.weight.fill_(0.25 * (groups.tp.rank() + 1))
    return layer


@pytest.mark.parametrize("input_regather", [False, True])
def test_fc1_only_overlap_disable_matches_normalized_lora(input_regather):
    if Utils.world_size < 2:
        pytest.skip("Requires two TP ranks")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        layer = make_fc1_overlap_disabled_lora(groups, input_regather)
        reference = (torch.arange(256, device="cuda", dtype=torch.float32) / 256).reshape(4, 1, 64)
        reference.requires_grad_()
        x = reference.detach().chunk(2)[groups.tp.rank()].clone().requires_grad_()
        actual, _ = layer(x)
        normalized = torch.nn.functional.rms_norm(
            reference, (64,), layer.to_wrap.layer_norm_weight, layer.config.layernorm_epsilon
        )
        delta = (normalized.sum(-1, keepdim=True) * 0.0625).expand(4, 1, 64)
        torch.testing.assert_close(actual, delta * (groups.tp.rank() + 1))
        actual.sum().backward()
        (delta.sum() * 3).backward()  # Both TP output shards contribute to the input gradient.
        torch.testing.assert_close(x.grad, reference.grad.chunk(2)[groups.tp.rank()])
        torch.testing.assert_close(
            layer.adapter.linear_in.weight.grad, normalized.detach().sum((0, 1))[None] * 48
        )
        torch.testing.assert_close(
            layer.adapter.linear_out.weight.grad,
            torch.full_like(
                layer.adapter.linear_out.weight, normalized.detach().sum().item() * 0.125
            ),
        )
        assert not layer.to_wrap.return_layernorm_output_gathered
        assert not layer.adapter.disable_sequence_parallel_comm
        assert layer.weight.grad is None
    finally:
        torch.set_float32_matmul_precision(precision)
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("backend", ["input_regather", "row_a2a"])
def test_parallel_lora_matches_ordinary_communication(backend):
    if Utils.world_size < 2:
        pytest.skip("Requires two tensor-parallel ranks")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        row_parallel = backend == "row_a2a"
        config = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            tensor_model_parallel_size=2,
            sequence_parallel=True,
            gradient_accumulation_fusion=False,
        )
        kwargs = dict(
            in_features=8,
            out_features=8,
            dim=4,
            alpha=8,
            input_is_parallel=row_parallel,
            activation="identity",
            base_linear_name="linear_fc2" if row_parallel else "linear_fc1",
            row_init_method="normal",
            model_parallel_config=config,
            pg_collection=groups,
            disable_sequence_parallel_comm=False,
        )
        ordinary = ParallelLinearAdapter(**kwargs).cuda()
        optimized = ParallelLinearAdapter(
            **kwargs,
            sequence_parallel_input_regather=not row_parallel,
            a2a_experimental=row_parallel,
        ).cuda()
        optimized.load_state_dict(ordinary.state_dict())
        # Distinct sequence shards for regather; distinct hidden shards for row A2A.
        x = torch.randn(8, 1, 4 if row_parallel else 8, device="cuda") + groups.tp.rank()
        x.requires_grad_()
        ref_x = x.detach().clone().requires_grad_()
        if not row_parallel:
            assert optimized._sequence_parallel_input_regather_eligibility(x) == (True, None)
        actual, expected = optimized(x), ordinary(ref_x)
        # A2A flattens token dimensions; LoRALinear restores the base output shape.
        actual = actual.reshape_as(expected)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(x.grad, ref_x.grad)
        for parameter, reference in zip(optimized.parameters(), ordinary.parameters()):
            torch.testing.assert_close(parameter.grad, reference.grad)
    finally:
        torch.set_float32_matmul_precision(precision)
        Utils.destroy_model_parallel()


def test_shared_expert_lora_rejects_etp_greater_than_one():
    if Utils.world_size < 2:
        pytest.skip("Requires two tensor-parallel ranks")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2, expert_tensor_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            tensor_model_parallel_size=2,
            expert_tensor_parallel_size=2,
        )
        with pytest.raises(NotImplementedError, match="expert tensor parallel size 1"):
            ParallelLinearAdapter(
                32,
                32,
                16,
                base_linear_name="mlp.experts.linear_fc2",
                is_expert=True,
                input_is_parallel=True,
                model_parallel_config=config,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
    finally:
        Utils.destroy_model_parallel()


def test_delayed_fp8_expert_with_initially_empty_rank():
    """Empty EP ranks join the same forward/backward amax reductions from step one."""
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import DelayedScaling

    if Utils.world_size < 2:
        pytest.skip("Requires two expert-parallel ranks")
    Utils.initialize_model_parallel(expert_model_parallel_size=2, expert_tensor_parallel_size=1)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            expert_model_parallel_size=2,
            expert_tensor_parallel_size=1,
            num_moe_experts=4,
        )
        adapter = GroupedExpertLinearAdapter(
            32,
            64,
            32,
            num_local_experts=2,
            base_linear_name="mlp.experts.linear_fc1",
            activation="identity",
            row_init_method="normal",
            model_parallel_config=config,
            params_device=torch.device("cuda"),
            params_dtype=torch.bfloat16,
            pg_collection=groups,
        )
        # Dense projections register FP8 state even on ranks with no routed tokens.
        base = te.Linear(32, 32, bias=False, params_dtype=torch.bfloat16, device="cuda")
        for step in range(2):
            # Swap the empty rank on the next microbatch to exercise initialized history too.
            empty = groups.ep.rank() == step
            splits = [0, 0] if empty else [16, 16]
            x = torch.randn(
                sum(splits), 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            with te.fp8_autocast(enabled=True, fp8_recipe=DelayedScaling(), fp8_group=groups.ep):
                base_out = base(torch.ones(16, 32, device="cuda", dtype=torch.bfloat16))
                out = adapter(x, splits)
            assert out.shape == (sum(splits), 64)
            assert torch.isfinite(out).all()
            (out.sum() + base_out.sum()).backward()
            for parameter in adapter.parameters():
                assert parameter.grad is not None
                assert torch.isfinite(parameter.grad).all()
                if empty:
                    assert torch.count_nonzero(parameter.grad) == 0
            adapter.zero_grad(set_to_none=True)
            base.zero_grad(set_to_none=True)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("merge_only", [False, True], ids=["dense", "shared_expert"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_lora_matches_unfused_and_preserves_hooks(groups, merge_only, dtype):
    layer = make_fused_layer(groups, merge_only, dtype)
    if dtype == torch.float32:
        # TE may use TF32 independently of PyTorch's matmul precision setting.
        # Binary fractions keep this exact-arithmetic check valid on both paths.
        with torch.no_grad():
            for parameter in layer.parameters():
                parameter.copy_(torch.randint_like(parameter, -2, 3) / 16)
    reference_layer = make_fused_layer(groups, merge_only, dtype)
    reference_layer.load_state_dict(layer.state_dict())
    reference = LoRALinear(reference_layer.to_wrap, reference_layer.adapter, pg_collection=groups)
    x = torch.randn(16, 1, 64, device="cuda", dtype=dtype, requires_grad=True)
    if dtype == torch.float32:
        with torch.no_grad():
            x.copy_(torch.randint_like(x, -2, 3) / 4)
    ref_x = x.detach().clone().requires_grad_()
    actual = layer(x)[0]
    expected = reference(ref_x)[0]

    def compare(actual, expected):
        if dtype == torch.float32:
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        else:
            # Fusing B + scale + residual avoids the intermediate BF16 rounding
            # in the unfused path. Check normalized error, including cancellation.
            error = torch.linalg.vector_norm(actual.float() - expected.float())
            norm = torch.linalg.vector_norm(expected.float())
            assert error <= 0.01 * norm + 1e-6, (error.item(), norm.item())

    compare(actual, expected)
    grad = (
        torch.randint_like(actual, -2, 3) / 4
        if dtype == torch.float32
        else torch.randn_like(actual)
    )
    actual.backward(grad)
    expected.backward(grad)
    compare(x.grad, ref_x.grad)
    for param, ref_param in zip(layer.adapter.parameters(), reference.adapter.parameters()):
        compare(param.grad, ref_param.grad)
    assert layer.to_wrap.weight.grad is None
    # Cached fused branches must see newly installed distributed-optimizer hooks.
    calls = []
    hook = layer.adapter.linear_in.register_forward_pre_hook(lambda *_: calls.append(True))
    layer(x)
    assert calls == [True]
    hook.remove()
    assert set(layer.state_dict()) == set(reference.state_dict()) | {"adapter._fused_extra_state"}
    layer.disable_adapter_layers()
    torch.testing.assert_close(layer(x)[0], layer.to_wrap(x)[0], rtol=0, atol=0)


def test_grouped_bf16_matches_per_expert_math(groups, monkeypatch):
    config = TransformerConfig(num_layers=1, hidden_size=32, num_attention_heads=4)
    adapter = GroupedExpertLinearAdapter(
        32,
        64,
        16,
        num_local_experts=3,
        base_linear_name="mlp.experts.linear_fc1",
        activation="identity",
        row_init_method="normal",
        model_parallel_config=config,
        params_device=torch.device("cuda"),
        params_dtype=torch.bfloat16,
        pg_collection=groups,
    )
    if not adapter._can_use_grouped_mm(torch.empty(16, 32, device="cuda", dtype=torch.bfloat16)):
        pytest.skip("BF16 grouped GEMM is not available")
    x = torch.randn(24, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    splits = [8, 0, 16]
    expected = adapter._forward_per_expert(ref_x, expert_splits=splits, expert_tp_size=1)
    # A fallback would make this comparison pass without exercising the restored backend.
    monkeypatch.setattr(
        adapter, "_forward_per_expert", lambda *a, **k: pytest.fail("Grouped GEMM was not selected")
    )
    actual = adapter(x, splits)
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.02)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    actual_grads = [p.grad.detach().clone() for p in adapter.parameters()]
    adapter.zero_grad(set_to_none=True)
    expected.backward(gradient)
    torch.testing.assert_close(x.grad, ref_x.grad, atol=0.002, rtol=0.02)
    for actual_grad, param in zip(actual_grads, adapter.parameters()):
        torch.testing.assert_close(actual_grad, param.grad, atol=0.02, rtol=0.02)


def test_router_lora_not_supported(groups):
    config = TransformerConfig(
        num_layers=1, hidden_size=32, num_attention_heads=4, num_moe_experts=4
    )
    model = nn.Module()
    model.router = TopKRouter(config=config, pg_collection=groups)
    with pytest.raises(NotImplementedError, match="Router LoRA is not yet supported"):
        apply_lora(model, LoRAConfig(target_modules=["router"]), pg_collection=groups)
