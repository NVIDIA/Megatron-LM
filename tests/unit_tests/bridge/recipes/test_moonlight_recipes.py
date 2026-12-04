# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Moonlight-16B-A3B recipes build, serialize and finalize as native MLM configs."""

from copy import deepcopy

import pytest
import torch

from megatron.bridge.models.deepseek.attention import MLASelfAttentionWithoutQueryNorm
from megatron.bridge.recipes.moonlight import (
    moonlight_16b_pretrain_8gpu_h100_bf16_config,
    moonlight_16b_pretrain_16gpu_h100_bf16_config,
    moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config,
)
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.models.gpt import GPTModelConfig

RECIPES = [
    pytest.param(moonlight_16b_pretrain_8gpu_h100_bf16_config, 8, id="8gpu"),
    pytest.param(moonlight_16b_pretrain_16gpu_h100_bf16_config, 16, id="16gpu"),
    pytest.param(
        moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config, 16, id="16gpu-deterministic"
    ),
]


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the launch size a recipe is written for, not this test's ranks."""

    def set_size(world_size):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)

    return set_size


@pytest.mark.parametrize("recipe,world_size", RECIPES)
def test_recipe_validates_serializes_and_finalizes(
    recipe, world_size, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    cfg = recipe()
    # scripts/run_recipe.py selects the text forward step only for this exact model type.
    assert type(cfg.model) is GPTModelConfig
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.model.transformer.max_seq_length_per_sample == 4096
    assert restored.ddp.use_distributed_optimizer and restored.ddp.overlap_param_gather
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("recipe,world_size", RECIPES)
def test_rotary_base_reaches_mla_attention(recipe, world_size, launch_size):
    # GPTModelConfig declares rotary_base too and copies its own value into the MLA config.
    launch_size(world_size)
    cfg = recipe()
    assert cfg.model.transformer.rotary_base == 50000.0
    cfg.validate()
    cfg.finalize()
    assert cfg.model.transformer.rotary_base == 50000.0
    assert (cfg.model.transformer.rope_type, cfg.model.transformer.rotary_scaling_factor) == (
        "yarn",
        1.0,
    )


@pytest.mark.xfail(
    strict=True,
    reason="GPTModelConfig serializes its own rotary_base default (10000), which from_dict copies "
    "over the MLA transformer config's value",
)
def test_round_trip_keeps_rotary_base():
    cfg = moonlight_16b_pretrain_8gpu_h100_bf16_config()
    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert restored.model.transformer.rotary_base == 50000.0


def test_attention_has_no_query_norm(launch_size):
    """Without a query LoRA the conversion bridge's spec adds no query norm, as in the HF model."""
    launch_size(8)
    cfg = moonlight_16b_pretrain_8gpu_h100_bf16_config()
    assert cfg.model.transformer.q_lora_rank is None
    assert cfg.model.transformer.moe_layer_freq == [0] + [1] * 26  # The first layer is dense.
    cfg.finalize()
    spec = cfg.model.transformer_layer_spec(cfg.model.transformer, vp_stage=None, pp_rank=0)
    assert len(spec.layer_specs) == 27
    assert all(
        layer.submodules.self_attention.module is MLASelfAttentionWithoutQueryNorm
        for layer in spec.layer_specs
    )


@pytest.mark.parametrize(
    "recipe,world_size,batch,iters,warmup,decay",
    [
        pytest.param(
            moonlight_16b_pretrain_8gpu_h100_bf16_config,
            8,
            (2048, 1),
            500_000,
            2000,
            500_000,
            id="8gpu",
        ),
        pytest.param(
            moonlight_16b_pretrain_16gpu_h100_bf16_config, 16, (1024, 2), 100, 40, 100, id="16gpu"
        ),
    ],
)
def test_recipe_keeps_bridge_convergence_settings(
    recipe, world_size, batch, iters, warmup, decay, launch_size
):
    """Data, batch, optimizer, schedule, precision and routing match Bridge's recipe."""
    launch_size(world_size)
    cfg = recipe()
    cfg.finalize()
    model = cfg.model.transformer
    assert (cfg.train.global_batch_size, cfg.train.micro_batch_size) == batch
    assert cfg.train.train_iters == iters
    assert cfg.data.dataset.sequence_length == cfg.model.seq_length == 4096
    assert (cfg.data.dataset.random_seed, cfg.rng.seed, cfg.data.dataset.split) == (
        1234,
        1234,
        "99990,8,2",
    )
    assert cfg.tokenizer.vocab_size == cfg.model.vocab_size == 163840

    optimizer, scheduler = cfg.optimizer, cfg.scheduler
    assert (optimizer.optimizer, optimizer.lr, optimizer.min_lr) == ("adam", 3e-4, 3e-5)
    assert (optimizer.adam_beta1, optimizer.adam_beta2, optimizer.adam_eps) == (0.9, 0.95, 1e-8)
    assert optimizer.clip_grad == 1.0
    # Bridge's scheduler holds weight decay at 0.033 although its optimizer field says 0.1.
    assert scheduler.start_weight_decay == scheduler.end_weight_decay == 0.033
    assert (scheduler.lr_decay_style, scheduler.lr_warmup_iters, scheduler.lr_decay_iters) == (
        "cosine",
        warmup,
        decay,
    )
    assert scheduler.lr_warmup_init == 0.0

    assert model.bf16 and model.params_dtype is torch.bfloat16 and optimizer.bf16
    assert optimizer.use_precision_aware_optimizer
    assert optimizer.main_params_dtype is torch.float32
    assert optimizer.main_grads_dtype is torch.bfloat16
    assert optimizer.exp_avg_dtype is optimizer.exp_avg_sq_dtype is torch.bfloat16
    # FP8 is off; with Bridge's recipe name Megatron Core keeps the FP32 main params and
    # gradients (under "delayed", Transformer Engine's Adam would, with BF16 gradients).
    assert model.fp8 is None and optimizer.fp8_recipe == model.fp8_recipe == "tensorwise"
    assert not optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8
    assert not cfg.ddp.grad_reduce_in_fp32

    assert model.init_method_std == 0.02
    assert (model.moe_router_topk, model.moe_router_num_groups, model.moe_router_group_topk) == (
        6,
        1,
        1,
    )
    assert model.moe_router_topk_scaling_factor == 2.446
    assert model.moe_router_score_function == "sigmoid" and model.moe_router_enable_expert_bias
    assert (model.moe_router_load_balancing_type, model.moe_aux_loss_coeff) == (
        "seq_aux_loss",
        0.001,
    )
    assert model.moe_router_dtype == "fp32" and not model.moe_router_force_load_balancing
    assert model.mtp_num_layers is None


@pytest.mark.parametrize(
    "recipe,world_size,decay",
    [
        pytest.param(moonlight_16b_pretrain_8gpu_h100_bf16_config, 8, 500_000, id="8gpu"),
        pytest.param(moonlight_16b_pretrain_16gpu_h100_bf16_config, 16, 100, id="16gpu"),
    ],
)
def test_shorter_runs_keep_the_decay_horizon(recipe, world_size, decay, launch_size):
    """Bridge fixes lr_decay_iters when it builds the recipe; a train_iters override keeps it."""
    launch_size(world_size)
    cfg = recipe()
    cfg.train.train_iters = 30
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == decay


def test_16gpu_recipe_uses_hybridep_with_expert_overlap(launch_size):
    launch_size(16)
    cfg = moonlight_16b_pretrain_16gpu_h100_bf16_config()
    cfg.finalize()
    model = cfg.model.transformer
    assert (model.tensor_model_parallel_size, model.expert_model_parallel_size) == (1, 8)
    assert not model.sequence_parallel and model.recompute_granularity is None
    assert (model.moe_token_dispatcher_type, model.moe_flex_dispatcher_backend) == (
        "flex",
        "hybridep",
    )
    assert model.moe_flex_dispatcher_num_sms == 32 and model.moe_router_fusion
    assert model.overlap_moe_expert_parallel_comm and model.delay_wgrad_compute
    # DDP hooks the delayed weight gradients only when its own copy of the flag is set.
    assert cfg.ddp.delay_wgrad_compute
    assert model.high_priority_a2a_comm_stream and not model.moe_shared_expert_overlap
    assert cfg.checkpoint.load is None and cfg.checkpoint.save_interval == 50


def test_deterministic_recipe_changes_only_determinism_settings():
    base = moonlight_16b_pretrain_16gpu_h100_bf16_config()
    cfg = moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config()
    model = cfg.model.transformer
    assert model.deterministic_mode and not model.tp_comm_overlap
    assert not model.cross_entropy_loss_fusion and model.moe_router_aux_loss_fusion is False
    expected = base.to_dict()
    expected["model"]["transformer"].update(
        deterministic_mode=True, cross_entropy_loss_fusion=False, moe_router_aux_loss_fusion=False
    )
    assert cfg.to_dict() == expected
