# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""DeepSeek-V3 recipes build, serialize and finalize as native MLM configs."""

from copy import deepcopy

import pytest
import torch

from megatron.bridge.models.common.gpt.model_config import BridgeGPTMLAModelConfig
from megatron.bridge.models.deepseek.deepseek_v3.modeling.attention import (
    get_deepseek_decoder_block_spec,
)
from megatron.bridge.models.deepseek.deepseek_v3.recipes.h100.deepseek_v3 import (
    deepseek_v3_pretrain_256gpu_h100_bf16_32nodes_config,
    deepseek_v3_pretrain_1024gpu_h100_bf16_config,
)
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer
from megatron.training.vocab_utils import build_tokenizer_and_pad_vocab_size

RECIPES = [
    pytest.param(deepseek_v3_pretrain_1024gpu_h100_bf16_config, 1024, 16, id="1024gpu"),
    pytest.param(deepseek_v3_pretrain_256gpu_h100_bf16_32nodes_config, 256, 8, id="256gpu"),
]


@pytest.mark.parametrize("recipe,world_size,stages", RECIPES)
def test_recipe_validates_serializes_and_finalizes(
    recipe, world_size, stages, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    cfg = recipe()
    # The conversion bridge's config for the Hugging Face architecture.
    assert type(cfg.model) is BridgeGPTMLAModelConfig
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    model = restored.model.transformer
    assert restored.data.dataset_type is MockGPTDataset
    assert model.max_seq_length_per_sample == restored.data.dataset.sequence_length == 4096
    assert model.pipeline_model_parallel_size == stages
    assert model.moe_token_dispatcher_type == "flex"
    assert model.moe_flex_dispatcher_backend == "hybridep"
    assert not model.moe_shared_expert_overlap
    assert restored.ddp.use_distributed_optimizer and restored.ddp.overlap_param_gather
    assert restored.ddp.data_parallel_sharding_strategy == "no_shard"
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("recipe,world_size,stages", RECIPES)
def test_recipe_names_the_text_forward_step(recipe, world_size, stages):
    assert recipe().forward_step == "megatron.training.forward_steps.llm_step:forward_step"


@pytest.mark.parametrize("recipe,world_size,stages", RECIPES)
def test_recipe_keeps_bridge_convergence_settings(recipe, world_size, stages, launch_size):
    """Data, batch, optimizer, schedule, precision and routing match Bridge's recipe."""
    launch_size(world_size)
    cfg = recipe()
    cfg.finalize()
    model = cfg.model.transformer
    assert (cfg.train.global_batch_size, cfg.train.micro_batch_size) == (4096, 1)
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
    assert (scheduler.lr_decay_style, scheduler.lr_warmup_iters, scheduler.lr_decay_iters) == (
        "cosine",
        2000,
        1_000_000,
    )
    assert scheduler.lr_warmup_init == 0.0

    assert model.bf16 and model.params_dtype is torch.bfloat16 and optimizer.bf16
    assert optimizer.use_precision_aware_optimizer
    assert optimizer.main_params_dtype is torch.float32
    assert optimizer.main_grads_dtype is torch.bfloat16
    assert optimizer.exp_avg_dtype is optimizer.exp_avg_sq_dtype is torch.bfloat16
    assert model.fp8 is None and not cfg.ddp.grad_reduce_in_fp32

    assert model.init_method_std == 0.006
    assert (model.moe_router_topk, model.moe_router_num_groups, model.moe_router_group_topk) == (
        8,
        8,
        4,
    )
    assert model.moe_router_topk_scaling_factor == 2.5
    assert model.moe_router_score_function == "sigmoid" and model.moe_router_enable_expert_bias
    assert (model.moe_router_load_balancing_type, model.moe_aux_loss_coeff) == (
        "seq_aux_loss",
        0.0001,
    )
    assert model.moe_router_dtype == "fp32" and not model.moe_router_force_load_balancing
    assert (model.mtp_num_layers, model.mtp_loss_scaling_factor) == (1, 0.1)
    assert (model.rope_type, model.rotary_base, model.rotary_scaling_factor) == (
        "yarn",
        10000.0,
        40,
    )
    assert (model.mscale, model.mscale_all_dim) == (1.0, 1.0)


@pytest.mark.parametrize("recipe,world_size,stages", RECIPES)
def test_pipeline_layout_places_every_layer(recipe, world_size, stages):
    cfg = recipe()
    model = cfg.model.transformer
    layout = model.pipeline_model_parallel_layout
    assert len(layout) == stages == model.pipeline_model_parallel_size
    assert layout[0][0] == "embedding" and layout[-1][-2:] == ["mtp", "loss"]
    assert sum(stage.count("decoder") for stage in layout) == model.num_layers == 61
    # Stages are separate lists, so editing one stage cannot change another.
    assert len({id(stage) for stage in layout}) == len(layout)


@pytest.mark.parametrize("recipe,world_size,stages", RECIPES)
def test_architecture_comes_from_the_hf_config(recipe, world_size, stages):
    cfg = recipe()
    model = cfg.model.transformer
    assert (model.num_layers, model.hidden_size, model.num_attention_heads) == (61, 7168, 128)
    assert model.moe_layer_freq == [0] * 3 + [1] * 58  # The first three layers are dense.
    assert (model.num_moe_experts, model.moe_ffn_hidden_size) == (256, 2048)
    assert (model.q_lora_rank, model.kv_lora_rank) == (1536, 512)
    # The conversion bridge's block spec, so recipe and converted checkpoints share one layout.
    assert cfg.model.transformer_layer_spec.func is get_deepseek_decoder_block_spec
    assert cfg.model.position_embedding_type == "rope"  # MLA applies YaRN itself.
    assert not cfg.model.share_embeddings_and_output_weights
    assert cfg.model.extra_checkpoint_metadata == {"hf_model_id": "deepseek-ai/DeepSeek-V3"}


@pytest.mark.parametrize("recipe,world_size,stages", RECIPES)
def test_mock_vocabulary_comes_from_the_tokenizer(recipe, world_size, stages, launch_size):
    """As in Bridge, the model takes the 32000-token NullTokenizer's size, padded to 1280 x TP."""
    launch_size(world_size)
    cfg = recipe()
    assert cfg.model.vocab_size is None
    assert (cfg.tokenizer.tokenizer_type, cfg.tokenizer.vocab_size) == ("NullTokenizer", 32000)
    cfg.finalize()
    # What MLM does at startup: build the tokenizer, then bind its padded size to the model.
    tensor_parallel = cfg.model.transformer.tensor_model_parallel_size
    build_tokenizer_and_pad_vocab_size(
        cfg.tokenizer, cfg.model.make_vocab_size_divisible_by, tensor_parallel
    )
    resolve_tokenizer_vocab_size(cfg)
    assert cfg.model.vocab_size == 33280
