# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GPT-OSS recipes build, serialize and finalize as native MLM configs."""

from copy import deepcopy

import pytest
import torch
from transformers import GptOssConfig

from megatron.bridge.models.gpt_oss.recipes.h100.gpt_oss import (
    gpt_oss_20b_pretrain_16gpu_h100_bf16_config,
    gpt_oss_20b_pretrain_16gpu_h100_fp8cs_config,
    gpt_oss_120b_pretrain_64gpu_h100_bf16_config,
)
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.models.gpt import GPTModelConfig

RECIPES = [
    pytest.param(gpt_oss_20b_pretrain_16gpu_h100_bf16_config, 16, id="20b"),
    pytest.param(gpt_oss_120b_pretrain_64gpu_h100_bf16_config, 64, id="120b"),
    pytest.param(gpt_oss_20b_pretrain_16gpu_h100_fp8cs_config, 16, id="20b-fp8cs"),
]

# The checkpoints' Hugging Face configs (values from each repository's config.json), served at
# AutoBridge's config-loading boundary so the tests stay offline.
_GPT_OSS = dict(
    architectures=["GptOssForCausalLM"],
    attention_bias=True,
    attention_dropout=0.0,
    eos_token_id=200002,
    experts_per_token=4,
    head_dim=64,
    hidden_act="silu",
    hidden_size=2880,
    initial_context_length=4096,
    initializer_range=0.02,
    intermediate_size=2880,
    max_position_embeddings=131072,
    num_attention_heads=64,
    num_experts_per_tok=4,
    num_key_value_heads=8,
    output_router_logits=False,
    pad_token_id=199999,
    rms_norm_eps=1e-5,
    rope_scaling=dict(
        beta_fast=32.0,
        beta_slow=1.0,
        factor=32.0,
        original_max_position_embeddings=4096,
        rope_type="yarn",
        truncate=False,
    ),
    rope_theta=150000,
    router_aux_loss_coef=0.9,
    sliding_window=128,
    swiglu_limit=7.0,
    tie_word_embeddings=False,
    vocab_size=201088,
)


def _gpt_oss(layers, experts):
    layer_types = ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(layers)]
    return dict(
        _GPT_OSS, num_hidden_layers=layers, num_local_experts=experts, layer_types=layer_types
    )


HF_CONFIGS = {"openai/gpt-oss-20b": _gpt_oss(24, 32), "openai/gpt-oss-120b": _gpt_oss(36, 128)}


@pytest.fixture(autouse=True)
def offline_hf_configs(monkeypatch):
    """Keep the tests offline while exercising the real Bridge config conversion."""
    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry",
        lambda path, *args, **kwargs: GptOssConfig(**HF_CONFIGS[path]),
    )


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
    assert isinstance(cfg.model, GPTModelConfig)
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    assert restored.model.transformer.activation_func is quick_gelu
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.model.transformer.max_seq_length_per_sample == 4096
    assert restored.ddp.use_distributed_optimizer and restored.ddp.overlap_param_gather
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize(
    "recipe,world_size,num_layers,num_experts,expert_parallel,data_parallel",
    [
        pytest.param(gpt_oss_20b_pretrain_16gpu_h100_bf16_config, 16, 24, 32, 4, 2, id="20b"),
        pytest.param(gpt_oss_120b_pretrain_64gpu_h100_bf16_config, 64, 36, 128, 16, 8, id="120b"),
    ],
)
def test_recipe_keeps_bridge_architecture_and_layout(
    recipe, world_size, num_layers, num_experts, expert_parallel, data_parallel, launch_size
):
    """Architecture and parallel layout match Bridge's GPT-OSS recipe and the converted model."""
    launch_size(world_size)
    cfg = recipe()
    cfg.finalize()
    model = cfg.model.transformer
    assert (model.num_layers, model.hidden_size, model.ffn_hidden_size) == (num_layers, 2880, 2880)
    assert (model.num_attention_heads, model.num_query_groups, model.kv_channels) == (64, 8, 64)
    assert model.normalization == "RMSNorm" and model.layernorm_epsilon == 1e-5
    assert model.add_bias_linear and model.add_qkv_bias
    assert model.softmax_type == "learnable"
    assert tuple(model.window_size) == (127, 0) and model.window_attn_skip_freq == 2
    assert cfg.model.position_embedding_type == "yarn" and cfg.model.rotary_base == 150000
    assert (model.yarn_rotary_scaling_factor, model.yarn_original_max_position_embeddings) == (
        32.0,
        4096,
    )
    assert (model.yarn_beta_fast, model.yarn_beta_slow) == (32.0, 1.0)
    assert model.gated_linear_unit and model.activation_func is quick_gelu
    assert (model.activation_func_clamp_value, model.glu_linear_offset) == (7.0, 1.0)
    assert (model.num_moe_experts, model.moe_ffn_hidden_size, model.moe_router_topk) == (
        num_experts,
        2880,
        4,
    )
    # Bridge's tokenizer-owned vocabulary: the 32000-token NullTokenizer sizes the model.
    assert cfg.model.vocab_size is None
    assert (cfg.tokenizer.tokenizer_type, cfg.tokenizer.vocab_size) == ("NullTokenizer", 32000)
    assert not cfg.model.share_embeddings_and_output_weights

    assert (model.tensor_model_parallel_size, model.pipeline_model_parallel_size) == (2, 4)
    assert (model.expert_model_parallel_size, model.expert_tensor_parallel_size) == (
        expert_parallel,
        1,
    )
    assert model.sequence_parallel and model.context_parallel_size == 1
    assert cfg.get_data_parallel_size() == data_parallel
    assert model.deallocate_pipeline_outputs
    assert model.moe_token_dispatcher_type == "alltoall"
    assert model.moe_grouped_gemm and model.moe_permute_fusion and not model.moe_router_fusion


@pytest.mark.parametrize("recipe,world_size", RECIPES)
def test_recipe_keeps_bridge_convergence_settings(recipe, world_size, launch_size):
    """Data, batch, optimizer, schedule, precision, loss and routing match Bridge's recipe."""
    launch_size(world_size)
    cfg = recipe()
    cfg.finalize()
    model = cfg.model.transformer
    assert (cfg.train.global_batch_size, cfg.train.micro_batch_size) == (512, 1)
    assert cfg.train.train_iters == 1_000_000
    assert cfg.data.dataset.sequence_length == cfg.model.seq_length == 4096
    assert (cfg.data.dataset.random_seed, cfg.rng.seed, cfg.data.dataset.split) == (
        1234,
        1234,
        "9999,8,2",
    )

    optimizer, scheduler = cfg.optimizer, cfg.scheduler
    assert (optimizer.optimizer, optimizer.lr, optimizer.min_lr) == ("adam", 3e-4, 3e-5)
    assert (optimizer.adam_beta1, optimizer.adam_beta2, optimizer.adam_eps) == (0.9, 0.95, 1e-8)
    assert optimizer.clip_grad == 1.0
    # Bridge's scheduler holds weight decay at 0.033 although its optimizer field says 0.1.
    assert scheduler.start_weight_decay == scheduler.end_weight_decay == 0.033
    assert scheduler.weight_decay_incr_style == "constant"
    assert (scheduler.lr_decay_style, scheduler.lr_warmup_iters, scheduler.lr_decay_iters) == (
        "cosine",
        2000,
        1_000_000,
    )
    assert scheduler.lr_warmup_init == 0.0

    assert model.bf16 and model.params_dtype is torch.bfloat16 and optimizer.bf16
    assert model.pipeline_dtype is torch.bfloat16
    assert not optimizer.use_precision_aware_optimizer
    assert optimizer.main_params_dtype is optimizer.main_grads_dtype is torch.float32
    assert optimizer.exp_avg_dtype is optimizer.exp_avg_sq_dtype is torch.float32
    assert cfg.ddp.grad_reduce_in_fp32 and cfg.ddp.data_parallel_sharding_strategy == "no_shard"

    # Per-token loss needs the collective's sum rather than its average.
    assert model.calculate_per_token_loss and not cfg.ddp.average_in_collective
    assert model.moe_router_load_balancing_type == "none"
    assert not model.moe_router_pre_softmax and not model.moe_router_force_load_balancing
    assert (model.hidden_dropout, model.attention_dropout) == (0.0, 0.0)


def test_fp8cs_recipe_changes_only_precision_settings(launch_size):
    """FP8 current scaling: BF16 first and last layers, FP8 parameter gather, padded routing."""
    base = gpt_oss_20b_pretrain_16gpu_h100_bf16_config()
    cfg = gpt_oss_20b_pretrain_16gpu_h100_fp8cs_config()
    expected = base.to_dict()
    expected["model"]["transformer"].update(
        fp8="hybrid",
        fp8_recipe="tensorwise",
        first_last_layers_bf16=True,
        num_layers_at_start_in_bf16=1,
        num_layers_at_end_in_bf16=1,
        moe_router_padding_for_quantization=True,
    )
    expected["ddp"]["fp8_param_gather"] = True
    assert cfg.to_dict() == expected

    launch_size(16)
    cfg.finalize()
    assert cfg.model.transformer.fp8_param  # Copied from ddp.fp8_param_gather.
    assert cfg.optimizer.fp8_recipe == "tensorwise"


@pytest.mark.parametrize(
    "name",
    [
        "gpt_oss_20b_pretrain_16gpu_h100_bf16_config",
        "gpt_oss_120b_pretrain_64gpu_h100_bf16_config",
        "gpt_oss_20b_pretrain_16gpu_h100_fp8cs_config",
    ],
)
def test_runner_dry_run_with_text_step(name, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    run_recipe.main(
        [
            "--recipe",
            f"megatron.bridge.models.gpt_oss.recipes.h100.gpt_oss:{name}",
            "--forward-step",
            "megatron.training.forward_steps.llm_step:forward_step",
            "--dry-run",
        ]
    )
    assert "Recipe config (not finalized)" in capsys.readouterr().out
