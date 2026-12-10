# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Small numerical and config checks for native LoRA."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from megatron.core.extensions.transformer_engine import TELinear
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.peft.lora import LoRALinearSplitQKV
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.models import GPTModelConfig, HybridModelConfig
from megatron.training.peft import LoRAConfig
from megatron.training.peft.transform import apply_lora
from megatron.training.peft.utils import checkpoint_kwargs
from tests.unit_tests.test_utilities import Utils


def test_validation_does_not_modify_recipe():
    config = LoRAConfig(canonical_qkv_projections=True)
    config.target_modules = ["linear_q", "linear_v"]
    before = deepcopy(config)
    config.validate()
    config.validate()
    assert config == before
    config.dropout = 1.0
    before = deepcopy(config)
    with pytest.raises(ValueError, match="dropout"):
        config.validate()
    assert config == before


@pytest.mark.parametrize(
    "feature,message",
    [
        ("qk_clip", "QK clipping"),
        ("moe_virtual_expert_load_balance", "MoonEP"),
        ("delay_wgrad_compute", "deferred weight-gradient"),
        ("overlap_dispatch_backward_with_experts_wgrad", "deferred weight-gradient"),
    ],
)
def test_peft_rejects_operations_that_bypass_adapters(run_config, feature, message):
    run_config.model.peft = LoRAConfig()
    run_config.checkpoint.pretrained_checkpoint = "/unused/base"
    run_config.checkpoint.ckpt_format = "torch_dist"
    setattr(run_config.model.transformer, feature, True)
    with pytest.raises(ValueError, match=message):
        run_config.validate()


def test_lora_freezes_base_and_updates_only_adapter():
    torch.manual_seed(123)
    model = nn.Sequential(nn.Linear(8, 4))
    x = torch.randn(3, 8)
    expected = model(x).detach()
    base = model[0].weight.detach().clone()
    apply_lora(model, LoRAConfig(target_modules=["0"], dim=2), pg_collection=None)
    torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.1)
    model(x).square().sum().backward()
    assert model[0].to_wrap.weight.grad is None
    assert model[0].adapter.linear_out.weight.grad.abs().sum() > 0
    optimizer.step()
    assert torch.equal(model[0].to_wrap.weight, base)
    assert not torch.equal(model(x), expected)
    model[0].disable_adapter_layers()
    torch.testing.assert_close(model(x), expected, rtol=0, atol=0)


def test_target_mutation_and_exclusion_are_applied_at_build_time():
    model = nn.ModuleDict({"first": nn.Linear(4, 4), "second": nn.Linear(4, 4)})
    config = LoRAConfig(target_modules=["not_present"])
    config.target_modules = ["*"]
    config.exclude_modules = ["second"]
    apply_lora(model, config, pg_collection=None)
    assert hasattr(model["first"], "adapter")
    assert isinstance(model["second"], nn.Linear)
    assert not model["second"].weight.requires_grad


def test_float32_adapters_survive_bfloat16_wrapping():
    model = nn.Sequential(nn.Linear(4, 4))
    transformer = TransformerConfig(num_layers=1, hidden_size=4, num_attention_heads=1, bf16=True)
    custom_finalizer = lambda *args: None
    transformer.finalize_model_grads_func = custom_finalizer
    model.config = transformer
    apply_lora(
        model, LoRAConfig(target_modules=["0"], dim=2, lora_dtype=torch.float32), pg_collection=None
    )
    wrapped = Float16Module(transformer, model)
    assert transformer.finalize_model_grads_func is custom_finalizer
    assert wrapped.module[0].to_wrap.weight.dtype == torch.bfloat16
    assert all(p.dtype == torch.float32 for p in wrapped.module[0].adapter.parameters())
    output = wrapped.module(torch.randn(2, 4, dtype=torch.bfloat16))
    output.float().sum().backward()
    assert output.dtype == torch.bfloat16
    assert wrapped.module[0].adapter.linear_out.weight.grad is not None


@pytest.mark.parametrize("model_cls", [GPTModelConfig, HybridModelConfig])
def test_peft_config_roundtrip_and_checkpoint_selection(run_config, model_cls):
    run_config.model = model_cls(transformer=run_config.model.transformer)
    run_config.model.peft = LoRAConfig(
        target_modules=["0"], dim=2, canonical_qkv_projections=True, experts_shared_outer_loras=True
    )
    restored = type(run_config).from_dict(run_config.to_dict())
    assert restored.model.peft == run_config.model.peft
    restored_model = model_cls.from_dict(run_config.model.as_dict())
    assert restored_model.peft == run_config.model.peft
    restored_model.peft.dropout = 1.0
    with pytest.raises(ValueError, match="dropout"):
        restored_model.validate()
    model = nn.Sequential(nn.Linear(4, 4))
    apply_lora(model, run_config.model.peft, pg_collection=None)
    select = checkpoint_kwargs(model, run_config)["adapter_key_filter"]
    selected = {name for name in model.state_dict() if select(name)}
    assert selected == {"0.adapter.linear_in.weight", "0.adapter.linear_out.weight"}
    assert not select("0._extra_state")
    run_config.model.transformer.fp8 = "hybrid"
    assert not select("0._extra_state")  # A plain linear has no FP8 history.


@pytest.mark.parametrize("canonical", [False, True, "query_only", "gated_qkv", "gated_query"])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_parallel_qkv_adapter_matches_explicit_delta(canonical, tp_size):
    if Utils.world_size < tp_size:
        pytest.skip("Requires two ranks")
    Utils.initialize_model_parallel(tp_size, 1)
    previous_precision = torch.get_float32_matmul_precision()
    try:
        # The explicit sum below assumes FP32, not TF32-rounded GEMM inputs.
        torch.set_float32_matmul_precision("highest")
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        transformer = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=4,
            num_query_groups=2,
            use_cpu_initialization=True,
            tensor_model_parallel_size=tp_size,
            sequence_parallel=tp_size > 1,
            attention_output_gate=canonical in ("gated_qkv", "gated_query"),
        )
        model = nn.Module()
        model.linear_qkv = ColumnParallelLinear(
            8,
            24 if transformer.attention_output_gate else 16,
            config=transformer,
            init_method=transformer.init_method,
            bias=False,
            gather_output=False,
            tp_group=groups.tp,
        )
        x = torch.randn(2, 1, 8, device="cuda")
        model.cuda()
        baseline = model.linear_qkv(x)[0].detach()
        apply_lora(
            model,
            LoRAConfig(
                target_modules=[
                    "linear_q" if canonical in ("query_only", "gated_query") else "linear_qkv"
                ],
                dim=2,
                alpha=2,
                canonical_qkv_projections=bool(canonical),
            ),
            pg_collection=groups,
        )
        model.cuda()
        wrapper = model.linear_qkv
        adapters = (
            [a for a in wrapper.adapter.values() if a is not None]
            if canonical
            else [wrapper.adapter]
        )
        with torch.no_grad():
            for index, adapter in enumerate(adapters):
                adapter.linear_in.weight.fill_(0.125)
                adapter.linear_out.weight.fill_(index + 1)
        output = wrapper(x)[0]
        if canonical:
            assert isinstance(wrapper, LoRALinearSplitQKV)
            # Two GQA groups, each ordered Q0,Q1,K,V (two channels per head).
            group_scale = (
                [1, 1, 1, 1, 0, 0, 0, 0]
                if canonical in ("query_only", "gated_query")
                else [1, 1, 1, 1, 2, 2, 3, 3]
            )
            if transformer.attention_output_gate:
                group_scale[4:4] = [0, 0, 0, 0]
            scale = x.new_tensor(group_scale * (2 // tp_size))
        else:
            scale = x.new_ones(16 // tp_size)
        if tp_size > 1:
            from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

            x = gather_from_sequence_parallel_region(x, group=groups.tp)
        delta = x.sum(dim=-1, keepdim=True) * 0.25 * scale
        torch.testing.assert_close(output, baseline + delta)
        output.square().mean().backward()
        assert all(adapter.linear_out.weight.grad is not None for adapter in adapters)
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        Utils.destroy_model_parallel()


def test_row_parallel_adapter_accepts_unsharded_input():
    if Utils.world_size < 2:
        pytest.skip("Requires two TP ranks")
    Utils.initialize_model_parallel(2, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=4,
            tensor_model_parallel_size=2,
            use_cpu_initialization=True,
            gradient_accumulation_fusion=False,
        )
        model = nn.Module()
        model.linear_proj = RowParallelLinear(
            8,
            8,
            config=cfg,
            input_is_parallel=False,
            bias=False,
            skip_bias_add=False,
            init_method=torch.nn.init.zeros_,
            tp_group=groups.tp,
        )
        apply_lora(
            model, LoRAConfig(target_modules=["linear_proj"], dim=2, alpha=2), pg_collection=groups
        )
        model.cuda()
        with torch.no_grad():
            model.linear_proj.adapter.linear_in.weight.fill_(1)
            model.linear_proj.adapter.linear_out.weight.fill_(0.25)
        x = torch.arange(8, device="cuda", dtype=torch.float32).reshape(1, 1, 8)
        x.requires_grad_()
        output, _ = model.linear_proj(x)
        torch.testing.assert_close(output, x.sum(-1, keepdim=True).expand_as(output) * 0.5)
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 4))
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("feature", ["shared_expert_overlap", "mtp_detach_heads", "replicated"])
def test_selected_projections_reject_unsupported_execution_modes(feature):
    if Utils.world_size < 2:
        pytest.skip("Requires two TP ranks")
    Utils.initialize_model_parallel(2, 1)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        model_parallel_cuda_manual_seed(123)
        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=4,
            tensor_model_parallel_size=2,
            use_cpu_initialization=True,
        )
        model = nn.Module()
        if feature == "shared_expert_overlap":
            layer = RowParallelLinear(
                8,
                8,
                config=cfg,
                input_is_parallel=True,
                bias=False,
                skip_bias_add=False,
                init_method=cfg.init_method,
                tp_group=groups.tp,
            )
            layer.explicit_expert_comm = True
            name, message = "linear_fc2", "overlapped TP communication"
        elif feature == "mtp_detach_heads":
            cfg.mtp_num_layers, cfg.mtp_detach_heads = 1, True
            layer = ColumnParallelLinear(
                8,
                8,
                config=cfg,
                bias=False,
                gather_output=False,
                init_method=cfg.init_method,
                tp_group=groups.tp,
            )
            name, message = "output_layer", "mtp_detach_heads"
        else:
            layer = TELinear(
                8,
                8,
                config=cfg,
                parallel_mode="duplicated",
                bias=False,
                init_method=cfg.init_method,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
                tp_group=None,
            )
            name = "linear_q_down_proj"
        model.add_module(name, layer)
        if feature == "replicated":
            model.cuda()
            x = torch.ones(2, 1, 8, device="cuda")
            expected = layer(x)[0].detach()
            apply_lora(model, LoRAConfig(target_modules=[name]), pg_collection=groups)
            model.cuda()
            torch.testing.assert_close(getattr(model, name)(x)[0], expected)
            return
        with pytest.raises(NotImplementedError, match=message):
            apply_lora(model, LoRAConfig(target_modules=[name]), pg_collection=groups)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("gather,runtime_gather", [(True, None), (False, True), (True, False)])
@pytest.mark.parametrize("external_weight", [False, True], ids=["last_pp_stage", "embedding_stage"])
def test_tied_output_adapter_matches_base_plus_one_delta(gather, runtime_gather, external_weight):
    if Utils.world_size < 2:
        pytest.skip("Requires two TP ranks")
    Utils.initialize_model_parallel(2, 1)
    previous_precision = torch.get_float32_matmul_precision()
    try:
        # The explicit sum below assumes FP32, not TF32-rounded GEMM inputs.
        torch.set_float32_matmul_precision("highest")
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=4,
            tensor_model_parallel_size=2,
            use_cpu_initialization=True,
        )
        model = nn.Module()
        model.output_layer = ColumnParallelLinear(
            8,
            16,
            config=cfg,
            init_method=cfg.init_method,
            bias=False,
            gather_output=gather,
            skip_weight_param_allocation=external_weight,
            tp_group=groups.tp,
        )
        model.cuda()
        base = torch.randn(8, 8, device="cuda") if external_weight else model.output_layer.weight
        x = torch.randn(2, 1, 8, device="cuda", requires_grad=True)
        expected_base = model.output_layer(x, weight=base, runtime_gather_output=runtime_gather)[
            0
        ].detach()
        apply_lora(
            model, LoRAConfig(target_modules=["output_layer"], dim=2, alpha=2), pg_collection=groups
        )
        model.cuda()
        wrapper = model.output_layer
        with torch.no_grad():
            wrapper.adapter.linear_in.weight.fill_(0.125)
            wrapper.adapter.linear_out.weight.fill_(0.25)
        weight = base if external_weight else wrapper.weight
        output = wrapper(x, weight=weight, runtime_gather_output=runtime_gather)[0]
        expected_delta = x.sum(dim=-1, keepdim=True) * 0.0625
        torch.testing.assert_close(output, expected_base + expected_delta)
        output.sum().backward()
        assert wrapper.adapter.linear_out.weight.grad.abs().sum() > 0
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("target", ["selected", "missing"])
def test_pipeline_targets_are_checked_across_stages(target):
    if Utils.world_size < 2:
        pytest.skip("Requires two pipeline ranks")
    Utils.initialize_model_parallel(1, 2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        name = "selected" if groups.pp.rank() == 0 else "other"
        model = nn.ModuleDict({name: nn.Linear(4, 4).cuda()})
        config = LoRAConfig(target_modules=[target], dim=2)
        if target == "missing":
            with pytest.raises(ValueError, match="No modules matched"):
                apply_lora(model, config, pg_collection=groups)
        else:
            apply_lora(model, config, pg_collection=groups)
            assert any(p.requires_grad for p in model.parameters()) == (groups.pp.rank() == 0)
    finally:
        Utils.destroy_model_parallel()
