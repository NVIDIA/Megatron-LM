# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Small numerical and config checks for native LoRA."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.extensions.transformer_engine import TEColumnParallelGroupedLinear, TELinear
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.optimizer import _get_param_groups
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention_layer_config import AttentionLayerConfig
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.moe.moe_layer_config import MoELayerConfig
from megatron.core.transformer.peft.lora import LoRALinearSplitQKV
from megatron.core.transformer.peft.utils import finalize_model_grads_with_expert_adapter_sync
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.models import FreezeConfig, GPTModelConfig, HybridModelConfig
from megatron.training.models.mimo import MimoBuildConfig
from megatron.training.peft import LoRAConfig
from megatron.training.peft.transform import apply_lora
from megatron.training.peft.utils import checkpoint_kwargs, selected_components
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


def test_full_recompute_preserves_lora_gradients_with_frozen_inputs():
    """Frozen embeddings must not disconnect adapters inside checkpointed layers."""
    Utils.initialize_model_parallel()
    try:
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            gradient_accumulation_fusion=False,
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
        )
        block = TransformerBlock(
            config, get_gpt_layer_with_transformer_engine_spec(), pg_collection=groups
        ).cuda()
        apply_lora(block, LoRAConfig(dim=4, lora_B_init_method="normal"), pg_collection=groups)
        block.cuda()
        # Like frozen embedding output, this is a leaf with no gradient history.
        hidden = torch.randn(8, 1, 64, device="cuda")
        output_grad = torch.randn_like(hidden)
        adapters = {name: p for name, p in block.named_parameters() if p.requires_grad}
        results = []
        for recompute in (None, "full"):
            config.recompute_granularity = recompute
            block.zero_grad(set_to_none=True)
            output = block(hidden_states=hidden, attention_mask=None)
            assert output.requires_grad
            output.backward(output_grad)
            assert adapters and all(
                p.grad is not None and p.grad.abs().sum() > 0 for p in adapters.values()
            )
            results.append(
                (output.detach(), {name: p.grad.clone() for name, p in adapters.items()})
            )
            assert all(p.grad is None for p in block.parameters() if not p.requires_grad)
            assert not hidden.requires_grad and hidden.grad is None
        ordinary, checkpointed = results
        torch.testing.assert_close(checkpointed, ordinary)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "feature,message",
    [
        ("qk_clip", "QK clipping"),
        ("moe_virtual_expert_load_balance", "MoonEP"),
        ("delay_wgrad_compute", "deferred weight-gradient"),
        ("overlap_dispatch_backward_with_experts_wgrad", "deferred weight-gradient"),
        ("freeze_base_model_for_mtp", "freeze_base_model_for_mtp"),
    ],
)
def test_peft_rejects_operations_that_bypass_adapters(run_config, feature, message):
    run_config.model.peft = LoRAConfig()
    run_config.checkpoint.pretrained_checkpoint = "/unused/base"
    run_config.checkpoint.ckpt_format = "torch_dist"
    setattr(run_config.model.transformer, feature, True)
    if feature == "freeze_base_model_for_mtp":
        run_config.model.transformer.mtp_num_layers = 1
    with pytest.raises(ValueError, match=message):
        run_config.validate()


@pytest.mark.parametrize(
    "feature,message",
    [
        (None, None),
        ("moe_virtual_expert_load_balance", "MoonEP"),
        ("delay_wgrad_compute", "deferred weight-gradient"),
        ("overlap_dispatch_backward_with_experts_wgrad", "deferred weight-gradient"),
    ],
)
def test_lora_checks_hybrid_expert_configs(run_config, feature, message):
    expert = MoELayerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        expert_model_parallel_size=2,
        bf16=True,
        params_dtype=torch.bfloat16,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        gradient_accumulation_fusion=True,
        moe_grouped_gemm=True,
        moe_use_grouped_tensor=True,
        moe_router_dtype="fp32",
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_hybridep_routing_map_mode="indices",
        moe_virtual_expert_load_balance=feature == "moe_virtual_expert_load_balance",
        overlap_moe_expert_parallel_comm=feature == "delay_wgrad_compute",
        delay_wgrad_compute=feature == "delay_wgrad_compute",
        overlap_dispatch_backward_with_experts_wgrad=(
            feature == "overlap_dispatch_backward_with_experts_wgrad"
        ),
    )
    root = TransformerConfig.from_config(expert)
    root.moe_virtual_expert_load_balance = False
    root.delay_wgrad_compute = False
    root.overlap_dispatch_backward_with_experts_wgrad = False
    root.overlap_moe_expert_parallel_comm = False
    run_config.model = HybridModelConfig(
        transformer=root,
        hybrid_layer_config_list=[AttentionLayerConfig.from_config(root), expert],
        peft=LoRAConfig(
            target_modules=(
                ["linear_qkv"]
                if feature in (None, "moe_virtual_expert_load_balance")
                else ["linear_fc1"]
            )
        ),
    )
    run_config.checkpoint.pretrained_checkpoint = "/unused/base"
    run_config.checkpoint.ckpt_format = "torch_dist"
    if message:
        with pytest.raises(ValueError, match=message):
            run_config.validate()
    else:
        run_config.validate()


@pytest.mark.parametrize("shared_outer", [False, True])
def test_peft_rejects_embedding_gradient_deferral(run_config, shared_outer):
    # The frozen output head fails even without an output-layer adapter;
    # shared-outer FC1 additionally lacks the required activation buffers.
    run_config.model.peft = LoRAConfig(experts_shared_outer_loras=shared_outer)
    run_config.checkpoint.pretrained_checkpoint = "/unused/base"
    run_config.checkpoint.ckpt_format = "torch_dist"
    transformer = run_config.model.transformer
    transformer.pipeline_model_parallel_size = 2
    transformer.pipeline_dtype = torch.float32
    transformer.gradient_accumulation_fusion = True
    transformer.defer_embedding_wgrad_compute = True
    with pytest.raises(ValueError, match="embedding-gradient deferral"):
        run_config.validate()
    assert transformer.defer_embedding_wgrad_compute


@pytest.mark.parametrize("training", [True, False])
def test_vlm_language_adapter_and_trainable_projector_resume(
    run_config, training, request, tmp_path_dist_ckpt
):
    Utils.initialize_model_parallel()
    request.addfinalizer(Utils.destroy_model_parallel)
    torch.manual_seed(123)

    def build():
        model = nn.Module()
        model.vision_model = nn.Linear(4, 4)
        model.vision_projection = nn.Linear(4, 4)
        model.language_model = nn.Linear(4, 4)
        return model

    policy = LoRAConfig(target_modules=["language_model"], dim=2)
    freeze = FreezeConfig(target_modules=["vision_model"], exclude_modules=["vision_projection"])
    run_config.model.freeze = freeze
    run_config.model.peft = policy
    restored = type(run_config).from_dict(run_config.to_dict()).model
    assert restored.freeze == freeze
    assert restored.peft == policy
    model = build()
    base = deepcopy(model.state_dict())
    apply_lora(model, policy, pg_collection=None, freeze=freeze)
    x = torch.ones(1, 4)

    def forward(chunk):
        return chunk.language_model(chunk.vision_projection(chunk.vision_model(x)))

    forward(model).sum().backward()
    assert model.language_model.adapter.linear_out.weight.grad is not None
    assert model.vision_projection.weight.grad is not None
    assert model.language_model.to_wrap.weight.grad is None
    assert model.vision_model.weight.grad is None

    groups = _get_param_groups([model], run_config.optimizer, None)
    params = [p for group in groups for p in group["params"]]
    assert set(params) == set(model.language_model.adapter.parameters()) | set(
        model.vision_projection.parameters()
    )
    torch.optim.SGD(params, lr=0.1).step()

    def checkpoint_state(chunk):
        select = checkpoint_kwargs(chunk, run_config)["adapter_key_filter"]
        return {
            key: ShardedTensor.from_rank_offsets(key, value, replica_id=Utils.rank)
            for key, value in chunk.state_dict().items()
            if select(key)
        }

    delta = checkpoint_state(model)
    assert set(delta) == {
        "vision_projection.weight",
        "vision_projection.bias",
        "language_model.adapter.linear_in.weight",
        "language_model.adapter.linear_out.weight",
    }
    dist_checkpointing.save(delta, str(tmp_path_dist_ckpt))
    resumed = build()
    resumed.load_state_dict(base)
    apply_lora(
        resumed, restored.peft, pg_collection=None, training=training, freeze=restored.freeze
    )
    assert any(p.requires_grad for p in resumed.parameters()) is training
    loaded = dist_checkpointing.load(checkpoint_state(resumed), str(tmp_path_dist_ckpt))
    resumed.load_state_dict(loaded, strict=False)
    torch.testing.assert_close(forward(resumed), forward(model))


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


@pytest.mark.parametrize("use_peft", [False, True])
def test_mimo_peft_rejected_before_building(run_config, use_peft):
    run_config.model = MimoBuildConfig(
        transformer=run_config.model.transformer,
        seq_length=128,
        peft=LoRAConfig() if use_peft else None,
    )
    run_config.checkpoint.pretrained_checkpoint = "/unused/base"
    run_config.checkpoint.ckpt_format = "torch_dist"
    if use_peft:
        with pytest.raises(ValueError, match="PEFT does not support MIMO"):
            run_config.validate()
    else:
        run_config.validate()


@pytest.mark.parametrize("mode", ["lora", "shared_experts", "mixed", "forward_only", "freeze_only"])
def test_setup_can_rebuild_one_peft_recipe(monkeypatch, run_config, request, mode):
    shared_experts = mode == "shared_experts"
    from megatron.training import training

    Utils.initialize_model_parallel()
    request.addfinalizer(Utils.destroy_model_parallel)
    model_parallel_cuda_manual_seed(123)
    transformer = run_config.model.transformer
    transformer.num_moe_experts = 2
    transformer.gradient_accumulation_fusion = False

    class BuiltModel(Exception):
        pass

    models = []
    finalizers = []

    class Builder:
        def __init__(self, config):
            self.config = config

        def build_distributed_models(self, **kwargs):
            model = nn.Module()
            model.config = self.config.transformer
            model.pg_collection = ProcessGroupCollection.use_mpu_process_groups()
            if shared_experts:
                model.mlp = nn.Module()
                model.mlp.experts = nn.Module()
                model.mlp.experts.linear_fc1 = TEColumnParallelGroupedLinear(
                    2,
                    32,
                    64,
                    config=model.config,
                    init_method=model.config.init_method,
                    bias=False,
                    skip_bias_add=True,
                    is_expert=True,
                    pg_collection=model.pg_collection,
                )
            else:
                model.proj = nn.Linear(4, 4)
                model.projector = nn.Linear(4, 4)
            chunks = [model]
            for hook in self.config.pre_wrap_hooks:
                chunks = hook(chunks)
            models.append(chunks[0])
            finalizers.append(model.config.finalize_model_grads_func)
            # Stop before optimizer and checkpoint-resume setup; hooks run for real.
            raise BuiltModel

    user_hook = Mock(side_effect=lambda chunks: chunks)
    run_config.model.pre_wrap_hooks = [user_hook]
    run_config.model.peft = LoRAConfig(
        target_modules=["linear_fc1" if shared_experts else "proj"], dim=2
    )
    if mode in ("mixed", "forward_only", "freeze_only"):
        run_config.model.freeze = FreezeConfig(exclude_modules=["projector"])
    if mode == "freeze_only":
        run_config.model.peft = None
    run_config.train.freeze_all_layers = mode == "forward_only"
    monkeypatch.setattr(GPTModelConfig, "get_builder_cls", lambda self: Builder)
    monkeypatch.setattr(training, "get_args", lambda: SimpleNamespace())
    monkeypatch.setattr(training, "get_train_state", lambda: SimpleNamespace())
    monkeypatch.setattr(training, "get_timers", Mock())
    monkeypatch.setattr(training, "get_one_logger", lambda: None)
    monkeypatch.setattr("megatron.training.utils.start_memory_history_recording", Mock())
    monkeypatch.setattr("megatron.training.peft.utils.load_base_weights", Mock())

    for _ in range(2):
        with pytest.raises(BuiltModel):
            training.setup_model_and_optimizer(None, cfg_container=run_config)
    assert user_hook.call_count == 2
    assert run_config.model.pre_wrap_hooks == [user_hook]
    for model in models:
        if not shared_experts:
            assert model.projector.weight.requires_grad == (mode in ("mixed", "freeze_only"))
        if mode == "forward_only":
            assert not any(p.requires_grad for p in model.parameters())
            assert checkpoint_kwargs(model, run_config)["adapter_key_filter"]("projector.weight")
        if mode == "freeze_only":
            assert not model.proj.weight.requires_grad
    if mode == "freeze_only":
        return
    layers = [model.mlp.experts.linear_fc1 if shared_experts else model.proj for model in models]
    assert layers[0].adapter is not layers[1].adapter
    for layer in layers:
        assert all(not p.requires_grad for p in layer.to_wrap.parameters())
        assert layer.adapter.linear_out.weight.requires_grad == (mode != "forward_only")
    if shared_experts:
        assert finalizers[0] is not finalizers[1]
        for model, finalizer in zip(models, finalizers):
            assert finalizer.func is finalize_model_grads_with_expert_adapter_sync
            assert finalizer.keywords["pg_collection"] is model.pg_collection
            assert finalizer.keywords["ep_group"] is model.pg_collection.ep
        custom_finalizer = Mock()
        transformer.finalize_model_grads_func = custom_finalizer
        with pytest.raises(ValueError, match="cannot replace a custom gradient finalizer"):
            training.setup_model_and_optimizer(None, cfg_container=run_config)
        assert transformer.finalize_model_grads_func is custom_finalizer


def test_setup_resumes_adapter_state_from_custom_storage(monkeypatch, run_config):
    from megatron.training import training

    Utils.initialize_model_parallel()
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        run_config.validation.skip_train = True
        run_config.model.peft = LoRAConfig(target_modules=["0"], dim=2)
        run_config.checkpoint.load = "memory://adapter-run"
        run_config.checkpoint.pretrained_checkpoint = "/base/already-loaded"
        state = SimpleNamespace(iteration=0, consumed_train_samples=0, effective_finetune=False)

        def make_builder(config):
            model = nn.Sequential(nn.Linear(4, 4))
            model.pg_collection = groups
            chunks = [model]
            for hook in config.pre_wrap_hooks:
                chunks = hook(chunks)
            return SimpleNamespace(build_distributed_models=lambda **kwargs: chunks)

        class MemoryManager:
            def load(self, ctx):
                with torch.no_grad():
                    for name, parameter in ctx.model[0].named_parameters():
                        if ctx.adapter_key_filter(name):
                            parameter.fill_(0.25)
                ctx.train_state.consumed_train_samples = 56
                return 7, 1234

        monkeypatch.setattr(GPTModelConfig, "get_builder_cls", lambda self: make_builder)
        monkeypatch.setattr(training, "get_checkpoint_manager", MemoryManager)
        monkeypatch.setattr(training, "get_args", lambda: SimpleNamespace())
        monkeypatch.setattr(training, "get_train_state", lambda: state)
        monkeypatch.setattr(training, "get_timers", Mock())
        monkeypatch.setattr(training, "get_one_logger", lambda: None)
        monkeypatch.setattr(training, "has_nvidia_modelopt", False)
        monkeypatch.setattr(training, "report_memory", Mock())
        monkeypatch.setattr(training, "get_num_microbatches", lambda: 1)
        monkeypatch.setattr(training, "get_current_global_batch_size", lambda: 1)
        monkeypatch.setattr(training, "update_num_microbatches", Mock())
        monkeypatch.setattr("megatron.training.utils.start_memory_history_recording", Mock())
        monkeypatch.setattr("megatron.training.peft.utils.load_base_weights", Mock())
        model, _, _ = training.setup_model_and_optimizer(None, cfg_container=run_config)
        assert state.iteration == state.resume_iteration == 7
        assert state.consumed_train_samples == 56
        assert state.num_floating_point_operations_so_far == 1234
        assert not state.effective_finetune
        for parameter in model[0][0].adapter.parameters():
            torch.testing.assert_close(parameter, torch.full_like(parameter, 0.25))
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("projections", [("gate",), ("up",), ("gate", "up")])
def test_canonical_mlp_outputs_gradients_and_checkpoint(projections, tmp_path_dist_ckpt):
    Utils.initialize_model_parallel(1, 1)
    previous_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        model_parallel_cuda_manual_seed(123)
        torch.manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        transformer = TransformerConfig(
            num_layers=1,
            hidden_size=4,
            num_attention_heads=1,
            ffn_hidden_size=8,
            gated_linear_unit=True,
            gradient_accumulation_fusion=False,
        )
        model = nn.Module()
        model.linear_fc1 = ColumnParallelLinear(
            4,
            16,
            config=transformer,
            init_method=transformer.init_method,
            bias=False,
            gather_output=False,
            tp_group=groups.tp,
        )
        apply_lora(
            model,
            LoRAConfig(
                target_modules=[f"linear_fc1_{projection}" for projection in projections],
                dim=2,
                alpha=4,
                canonical_mlp_projections=True,
            ),
            pg_collection=groups,
        )
        model.cuda()
        wrapper = model.linear_fc1
        x = torch.randn(3, 1, 4, device="cuda", requires_grad=True)
        ref_x = x.detach().clone().requires_grad_()
        reference_weights, deltas = {}, []
        for projection in ("gate", "up"):
            adapter = wrapper.adapter[f"adapter_{projection}"]
            if projection not in projections:
                assert adapter is None
                deltas.append(ref_x.new_zeros(3, 1, 8))
                continue
            with torch.no_grad():
                adapter.linear_out.weight.normal_(std=0.1)
            a = adapter.linear_in.weight.detach().clone().requires_grad_()
            b = adapter.linear_out.weight.detach().clone().requires_grad_()
            reference_weights[projection] = (a, b)
            deltas.append(F.linear(F.linear(ref_x, a), b) * 2)
        expected = F.linear(ref_x, wrapper.to_wrap.weight) + torch.cat(deltas, dim=-1)
        actual = wrapper(x)[0]
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(x.grad, ref_x.grad)
        for projection, (a, b) in reference_weights.items():
            adapter = wrapper.adapter[f"adapter_{projection}"]
            torch.testing.assert_close(adapter.linear_in.weight.grad, a.grad)
            torch.testing.assert_close(adapter.linear_out.weight.grad, b.grad)

        metadata = {"dp_cp_group": groups.dp_cp}
        state = wrapper.adapter.sharded_state_dict(metadata=metadata)
        for projection in projections:
            # Each projection is already one half of FC1; no extra SwiGLU split.
            shard = state[f"adapter_{projection}.linear_out.weight"]
            assert isinstance(shard, ShardedTensor)
            assert shard.global_shape == (8, 2)
        saved = {name: p.detach().clone() for name, p in wrapper.adapter.named_parameters()}
        dist_checkpointing.save(state, str(tmp_path_dist_ckpt))
        with torch.no_grad():
            for parameter in wrapper.adapter.parameters():
                parameter.zero_()
        loaded = dist_checkpointing.load(
            wrapper.adapter.sharded_state_dict(metadata=metadata), str(tmp_path_dist_ckpt)
        )
        wrapper.adapter.load_state_dict(loaded)
        for name, parameter in wrapper.adapter.named_parameters():
            torch.testing.assert_close(parameter, saved[name], rtol=0, atol=0)
        torch.testing.assert_close(wrapper(x)[0], actual.detach(), rtol=0, atol=0)
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        Utils.destroy_model_parallel()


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


@pytest.mark.parametrize("dynamic", [False, True], ids=["full_logits", "last_tokens_with_sp"])
@torch.inference_mode()
def test_gpt_inference_output_head_lora(dynamic):
    if Utils.world_size < 2:
        pytest.skip("Requires two TP ranks")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            tensor_model_parallel_size=2,
            sequence_parallel=dynamic,
            gradient_accumulation_fusion=False,
        )
        model = GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=128,
            max_sequence_length=8,
            share_embeddings_and_output_weights=False,
            pg_collection=groups,
        ).cuda()
        model.output_layer.weight.zero_()
        apply_lora(
            model,
            LoRAConfig(target_modules=["output_layer"], dim=2, alpha=2),
            pg_collection=groups,
            training=False,
        )
        model.cuda()
        head = model.output_layer
        head.adapter.linear_in.weight.fill_(0.125)
        head.adapter.linear_out.weight.fill_(0.25)
        hidden = (torch.arange(256, device="cuda", dtype=torch.float32) / 256).reshape(4, 1, 64)
        context = None
        local_hidden = hidden
        selected = hidden
        if dynamic:
            # Two requests end at token indices 1 and 3. Exercise GPT's real gather,
            # selection, temporary SP override, and restoration without a KV cache.
            context = SimpleNamespace(
                config=SimpleNamespace(materialize_only_last_token_logits=True),
                is_static_batching=lambda: False,
                is_dynamic_batching=lambda: True,
                num_speculative_tokens=0,
                last_token_logits=lambda value: value[0, [1, 3]],
            )
            local_hidden = hidden.chunk(2)[groups.tp.rank()].contiguous()
            selected = hidden[[1, 3]]
        with InferenceMode.active():
            logits = model._postprocess(
                local_hidden,
                input_ids=None,
                position_ids=None,
                labels=None,
                rotary_pos_emb=None,
                rotary_pos_cos=None,
                rotary_pos_sin=None,
                inference_context=context,
                runtime_gather_output=True,
            )
        expected = (selected.sum(-1, keepdim=True) * 0.0625).expand(-1, 1, 128)
        torch.testing.assert_close(logits, expected.transpose(0, 1), rtol=0, atol=0)
        assert logits.dtype == torch.float32
        assert head.config is config
        assert head.sequence_parallel == head.to_wrap.sequence_parallel == dynamic
        assert head.adapter.disable_sequence_parallel_comm == (not dynamic)
        assert config.sequence_parallel == dynamic
    finally:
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


@pytest.mark.parametrize("freeze_field", ["target_modules", "exclude_modules"])
@pytest.mark.parametrize("lora_field", ["target_modules", "exclude_modules"])
@pytest.mark.parametrize("key", ["vision_model", "vision_model.*.linear_qkv"])
def test_freeze_and_lora_reject_duplicate_selectors(run_config, freeze_field, lora_field, key):
    freeze = FreezeConfig(**{freeze_field: [key]})
    lora = LoRAConfig(**{lora_field: [key]})
    run_config.model.freeze = freeze
    run_config.model.peft = lora
    with pytest.raises(ValueError, match="share selectors") as error:
        run_config.model.validate()
    assert key in str(error.value)

    model = nn.ModuleDict({"vision_model": nn.Linear(4, 4)})
    with pytest.raises(ValueError, match="share selectors"):
        apply_lora(model, lora, freeze=freeze, pg_collection=None)
    assert model.vision_model.weight.requires_grad
    assert not hasattr(model.vision_model, "adapter")


@pytest.mark.parametrize("selector", ["target_modules", "exclude_modules"])
def test_freeze_conflicts_with_broad_lora_targets(selector):
    model = nn.ModuleDict(
        {
            tower: nn.ModuleDict({"linear_qkv": nn.Linear(4, 4)})
            for tower in ("language_model", "vision_model")
        }
    )
    freeze = FreezeConfig(**{selector: ["vision_model"]})
    policy = LoRAConfig(target_modules=["linear_qkv"])
    with pytest.raises(ValueError, match="overlaps LoRA target 'vision_model.linear_qkv'"):
        apply_lora(model, policy, freeze=freeze, pg_collection=None)
    assert all(p.requires_grad for p in model.parameters())
    policy.target_modules = ["language_model.linear_qkv"]
    apply_lora(model, policy, freeze=freeze, pg_collection=None)
    assert model.language_model.linear_qkv.adapter.linear_in.weight.requires_grad
    assert model.vision_model.linear_qkv.weight.requires_grad == (selector == "exclude_modules")


@pytest.mark.parametrize("target", ["linear_qkv", "*.layers.*.linear_qkv"])
def test_freeze_and_lora_share_target_and_exclusion_matching(target):
    def build():
        return nn.ModuleDict(
            {
                tower: nn.ModuleDict(
                    {"layers": nn.ModuleList([nn.ModuleDict({"linear_qkv": nn.Linear(4, 4)})])}
                )
                for tower in ("language", "vision")
            }
        )

    selection = dict(target_modules=[target], exclude_modules=["vision"])
    model = build()
    FreezeConfig(**selection).apply([model])
    assert not model.language.layers[0].linear_qkv.weight.requires_grad
    assert model.vision.layers[0].linear_qkv.weight.requires_grad

    model = build()
    apply_lora(model, LoRAConfig(**selection), pg_collection=None)
    assert model.language.layers[0].linear_qkv.adapter.linear_in.weight.requires_grad
    assert isinstance(model.vision.layers[0].linear_qkv, nn.Linear)


def test_freeze_exclusions_train_full_weights_alongside_lora():
    model = nn.ModuleDict({"vision": nn.Linear(4, 4), "language": nn.Linear(4, 4)})
    freeze = FreezeConfig(target_modules=["vision"], exclude_modules=["vision.bias"])
    apply_lora(model, LoRAConfig(target_modules=["language"]), pg_collection=None, freeze=freeze)
    assert model.language.adapter.linear_in.weight.requires_grad
    assert not model.language.to_wrap.weight.requires_grad
    assert model.vision.bias.requires_grad
    assert not model.vision.weight.requires_grad
    assert model._peft_trainable_base_keys == {"vision.bias"}


def test_freeze_exclusions_preserve_gradient_flags_and_reject_partial_lora_overlap():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    model[1].weight.requires_grad_(False)
    freeze = FreezeConfig(target_modules=["0", "1"], exclude_modules=["0.bias", "1"])
    with pytest.raises(ValueError, match="overlaps LoRA"):
        apply_lora(model, LoRAConfig(target_modules=["[0]"]), pg_collection=None, freeze=freeze)
    freeze.apply([model])
    assert [name for name, p in model.named_parameters() if p.requires_grad] == ["0.bias", "1.bias"]
    with pytest.raises(ValueError, match="missing"):
        FreezeConfig(exclude_modules=["missing"]).apply([model])


def test_canonical_lora_exclusions_match_physical_and_logical_names():
    config = LoRAConfig(
        target_modules=["linear_qkv"], exclude_modules=["linear_k"], canonical_qkv_projections=True
    )
    assert selected_components(config, "attn.linear_qkv") == (
        {"linear_q", "linear_v"},
        {"linear_qkv"},
    )
    config.target_modules = ["linear_q"]
    config.exclude_modules = ["attn.linear_qkv"]
    assert selected_components(config, "attn.linear_qkv") == (set(), set())


@pytest.mark.parametrize("targets", [[], ["*"]])
def test_freeze_without_lora_preserves_full_checkpoint(run_config, targets):
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    run_config.model.freeze = FreezeConfig(target_modules=targets, exclude_modules=["1.weight"])
    run_config.model.freeze.apply([model], pg_collection=None)
    model(torch.ones(1, 4)).sum().backward()
    assert [name for name, p in model.named_parameters() if p.grad is not None] == ["1.weight"]
    assert checkpoint_kwargs(model, run_config) == {}
    assert set(model.state_dict()) == {"0.weight", "0.bias", "1.weight", "1.bias"}


def test_freeze_validates_each_selector_and_tied_parameters():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    model[1].weight = model[0].weight
    with pytest.raises(ValueError, match="missing"):
        FreezeConfig(target_modules=["0", "missing"]).apply([model], pg_collection=None)
    with pytest.raises(ValueError, match="both freezing and training"):
        FreezeConfig(target_modules=["0"], exclude_modules=["1.weight"]).apply(
            [model], pg_collection=None
        )
    with pytest.raises(ValueError, match="overlaps LoRA"):
        apply_lora(
            model,
            LoRAConfig(target_modules=["1"]),
            pg_collection=None,
            freeze=FreezeConfig(target_modules=["0.weight"]),
        )


@pytest.mark.parametrize("shorthand", [False, True])
def test_freeze_config_forward_only(run_config, shorthand):
    run_config.train.micro_batch_size = 1
    run_config.train.global_batch_size = 8
    if shorthand:
        run_config.train.freeze_all_layers = True
    else:
        run_config.model.freeze = FreezeConfig(freeze_all=True)
    run_config.validate()
    assert run_config.train.freeze_all_layers == shorthand
    run_config.finalize()
    assert run_config.train.freeze_all_layers
    assert run_config.model.freeze == FreezeConfig(freeze_all=True)
    assert not run_config.optimizer.use_distributed_optimizer


def test_freeze_config_rejects_conflicting_forward_only(run_config):
    run_config.train.freeze_all_layers = True
    run_config.model.freeze = FreezeConfig(exclude_modules=["decoder"])
    with pytest.raises(ValueError, match="freeze_all_layers conflicts"):
        run_config.validate()
    with pytest.raises(ValueError, match="cannot be combined"):
        FreezeConfig(freeze_all=True, target_modules=["decoder"]).validate()


def test_freeze_base_model_for_mtp_preserves_mtp_router_updates():
    from megatron.training.training import _freeze_base_model_for_mtp

    model = nn.Module()
    model.decoder = nn.Linear(2, 2)
    model.mtp = nn.Module()
    model.mtp.layers = nn.ModuleList([nn.Linear(2, 2)])
    for router in (model.decoder, model.mtp.layers[0]):
        router.expert_bias = torch.zeros(2)
    _freeze_base_model_for_mtp([model])
    assert model.decoder.frozen_expert_bias
    assert not model.decoder.weight.requires_grad
    assert not model.mtp.layers[0].frozen_expert_bias
    assert model.mtp.layers[0].weight.requires_grad


def test_freeze_config_rejects_mtp_override(run_config):
    run_config.model.freeze = FreezeConfig(exclude_modules=["decoder"])
    run_config.model.transformer.freeze_base_model_for_mtp = True
    run_config.model.transformer.mtp_num_layers = 1
    with pytest.raises(ValueError, match="freeze_base_model_for_mtp"):
        run_config.validate()


def test_freeze_and_lora_pipeline_conflict_reported_on_all_ranks():
    if Utils.world_size < 2:
        pytest.skip("Requires two pipeline ranks")
    Utils.initialize_model_parallel(1, 2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        name = "vision" if groups.pp.rank() == 0 else "language"
        model = nn.ModuleDict({name: nn.ModuleDict({"linear_qkv": nn.Linear(4, 4).cuda()})})
        freeze = FreezeConfig(target_modules=["vision"])
        with pytest.raises(ValueError, match="overlaps LoRA"):
            apply_lora(model, LoRAConfig(), pg_collection=groups, freeze=freeze)
        apply_lora(
            model,
            LoRAConfig(target_modules=["language.linear_qkv"]),
            pg_collection=groups,
            freeze=freeze,
        )
        assert any(p.requires_grad for p in model.parameters()) == (name == "language")
    finally:
        Utils.destroy_model_parallel()
