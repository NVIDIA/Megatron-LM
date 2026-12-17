# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Moonlight-16B-A3B pretraining, SFT and PEFT recipes build, serialize and finalize as native MLM
configs."""

from copy import deepcopy

import pytest
import torch

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.models.common.gpt.model_config import BridgeGPTMLAModelConfig
from megatron.bridge.models.deepseek.deepseek_v3.modeling.attention import (
    MLASelfAttentionWithoutQueryNorm,
)
from megatron.bridge.models.deepseek.deepseek_v3.recipes.h100.moonlight import (
    moonlight_16b_peft_2gpu_h100_bf16_config,
    moonlight_16b_peft_4gpu_h100_bf16_config,
    moonlight_16b_pretrain_8gpu_h100_bf16_config,
    moonlight_16b_pretrain_16gpu_h100_bf16_config,
    moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config,
    moonlight_16b_sft_8gpu_h100_bf16_8k_config,
    moonlight_16b_sft_8gpu_h100_bf16_config,
    moonlight_16b_sft_8gpu_h100_bf16_tp1_config,
)
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.training.config import PretrainConfigContainer
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.peft import LoRAConfig

RECIPES = [
    pytest.param(moonlight_16b_pretrain_8gpu_h100_bf16_config, 8, id="8gpu"),
    pytest.param(moonlight_16b_pretrain_16gpu_h100_bf16_config, 16, id="16gpu"),
    pytest.param(
        moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config, 16, id="16gpu-deterministic"
    ),
]
# SFT recipe, packed row width, (TP, PP, CP, EP), packing pad multiple, model vocabulary rows.
SFT_RECIPES = [
    pytest.param(moonlight_16b_sft_8gpu_h100_bf16_config, 2048, (4, 2, 1, 4), 4, 163844, id="sft"),
    pytest.param(
        moonlight_16b_sft_8gpu_h100_bf16_tp1_config, 8192, (1, 1, 1, 8), 1, 163842, id="sft-tp1"
    ),
    pytest.param(
        moonlight_16b_sft_8gpu_h100_bf16_8k_config, 8192, (2, 1, 2, 8), 4, 163842, id="sft-8k"
    ),
]
# PEFT recipe, launch size, packed row width, expert parallelism, packing pad multiple.
PEFT_RECIPES = [
    pytest.param(moonlight_16b_peft_2gpu_h100_bf16_config, 2, 4096, 2, 1, id="peft-2gpu"),
    pytest.param(moonlight_16b_peft_4gpu_h100_bf16_config, 4, 2048, 4, 4, id="peft-4gpu"),
]
# The four MLA attention projections of a Moonlight layer (no query LoRA, so no linear_q_*_proj).
MLA_PROJECTIONS = {
    "self_attention.linear_q_proj",
    "self_attention.linear_kv_down_proj",
    "self_attention.linear_kv_up_proj",
    "self_attention.linear_proj",
}


@pytest.mark.parametrize("recipe,world_size", RECIPES)
def test_recipe_validates_serializes_and_finalizes(
    recipe, world_size, launch_size, tmp_path, monkeypatch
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
    restored.finalize()
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.model.transformer.max_seq_length_per_sample == 4096
    assert restored.ddp.use_distributed_optimizer and restored.ddp.overlap_param_gather
    assert restored.ddp.data_parallel_sharding_strategy == "no_shard"
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("recipe,world_size", RECIPES)
def test_recipe_names_the_text_forward_step(recipe, world_size):
    assert recipe().forward_step == "megatron.training.forward_steps.llm_step:forward_step"


@pytest.mark.parametrize("recipe,world_size", RECIPES)
def test_rotary_base_reaches_mla_attention(recipe, world_size, launch_size):
    # The Hugging Face rope_theta, which MLA attention reads from its transformer config.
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


def test_round_trip_keeps_rotary_base():
    """A saved run config restores the MLA transformer config's RoPE base."""
    cfg = moonlight_16b_pretrain_8gpu_h100_bf16_config()
    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert restored.model.transformer.rotary_base == 50000.0


def test_model_config_comes_from_the_pinned_hf_config():
    cfg = moonlight_16b_pretrain_8gpu_h100_bf16_config()
    assert cfg.model.extra_checkpoint_metadata == {
        "hf_model_id": "moonshotai/Moonlight-16B-A3B",
        "hf_model_revision": "476b36a473d4467f94469414bef6cee75c9c8172",
    }
    model = cfg.model.transformer
    assert (model.num_layers, model.hidden_size, model.num_attention_heads) == (27, 2048, 16)
    assert (model.num_moe_experts, model.moe_ffn_hidden_size) == (64, 1408)
    assert model.moe_shared_expert_intermediate_size == 2816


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
    assert model.fp8 is None and not cfg.ddp.grad_reduce_in_fp32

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
        pytest.param(moonlight_16b_sft_8gpu_h100_bf16_config, 8, 100, id="sft"),
        pytest.param(moonlight_16b_sft_8gpu_h100_bf16_tp1_config, 8, 100, id="sft-tp1"),
        pytest.param(moonlight_16b_sft_8gpu_h100_bf16_8k_config, 8, 20, id="sft-8k"),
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


@pytest.mark.parametrize("recipe,width,layout,pad,vocab", SFT_RECIPES)
def test_sft_recipe_validates_serializes_and_finalizes(
    recipe, width, layout, pad, vocab, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(8)
    cfg = recipe()
    assert type(cfg.model) is BridgeGPTMLAModelConfig
    before = deepcopy(cfg.to_dict())
    assert before["forward_step"] == "megatron.training.forward_steps.llm_step:forward_step"
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    model = restored.model.transformer
    # Offline packing: fixed-width rows of the recipe's sequence length that carry sequence boundaries.
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig) and restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == model.max_seq_length_per_sample == width
    assert restored.data.dataset.offline_packing_specs.pad_seq_to_mult == pad
    assert (
        model.tensor_model_parallel_size,
        model.pipeline_model_parallel_size,
        model.context_parallel_size,
        model.expert_model_parallel_size,
    ) == layout
    assert model.sequence_parallel is (layout[0] > 1)
    # Moonlight's tokenizer has 163842 rows; the model keeps them all, padded to a multiple of TP.
    assert restored.model.vocab_size == vocab and not restored.model.should_pad_vocab
    assert restored.tokenizer.tokenizer_model == "moonshotai/Moonlight-16B-A3B"
    assert restored.tokenizer.trust_remote_code
    assert model.rotary_base == 50000.0
    assert model.bf16 and restored.optimizer.bf16 and model.params_dtype is torch.bfloat16
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("recipe,width,layout,pad,vocab", SFT_RECIPES)
def test_offline_packed_sft_recipe_feeds_one_pack_per_micro_batch(
    recipe, width, layout, pad, vocab, launch_size
):
    """Core joins a micro batch's packed rows as if each row's boundaries reached the full width,
    so offline packs need micro_batch_size 1; Bridge rejects anything else at config time."""
    launch_size(8)
    cfg = recipe()
    cfg.finalize()
    assert cfg.data.dataset.enable_offline_packing
    assert cfg.train.micro_batch_size == 1


@pytest.mark.parametrize(
    "recipe,iters,batch,adam,warmup,evals,bf16_moments",
    [
        pytest.param(
            moonlight_16b_sft_8gpu_h100_bf16_config,
            100,
            32,
            (5e-6, 0.95, 1e-8),
            10,
            (50, 10),
            False,
            id="sft",
        ),
        pytest.param(
            moonlight_16b_sft_8gpu_h100_bf16_tp1_config,
            100,
            8,
            (5e-6, 0.95, 1e-8),
            10,
            (50, 10),
            True,
            id="sft-tp1",
        ),
        pytest.param(
            moonlight_16b_sft_8gpu_h100_bf16_8k_config,
            20,
            128,
            (1e-6, 0.98, 1e-5),
            2,
            (0, 0),
            True,
            id="sft-8k",
        ),
    ],
)
def test_sft_recipe_keeps_bridge_convergence_settings(
    recipe, iters, batch, adam, warmup, evals, bf16_moments, launch_size
):
    """Data, batch, optimizer, schedule, precision and loss match Bridge's recipe."""
    launch_size(8)
    cfg = recipe()
    cfg.finalize()
    model = cfg.model.transformer
    assert (cfg.train.train_iters, cfg.train.global_batch_size) == (iters, batch)
    assert (cfg.validation.eval_interval, cfg.validation.eval_iters) == evals
    dataset = cfg.data.dataset
    assert dataset.hf_dataset.dataset_name == "squad"
    assert (dataset.seed, cfg.rng.seed) == (1234, 5678)

    optimizer, scheduler = cfg.optimizer, cfg.scheduler
    lr, beta2, eps = adam
    assert (optimizer.optimizer, optimizer.lr, optimizer.min_lr) == ("adam", lr, 0.0)
    assert (optimizer.adam_beta1, optimizer.adam_beta2, optimizer.adam_eps) == (0.9, beta2, eps)
    assert optimizer.clip_grad == 1.0
    # Bridge's scheduler holds weight decay at 0.033 although its optimizer field says 0.1.
    assert scheduler.start_weight_decay == scheduler.end_weight_decay == 0.033
    assert (scheduler.lr_decay_style, scheduler.lr_warmup_iters, scheduler.lr_decay_iters) == (
        "cosine",
        warmup,
        iters,
    )
    assert scheduler.lr_warmup_init == 0.0

    # The TP1 and 8K recipes keep BF16 gradients and Adam moments; the TP4 recipe keeps FP32.
    moments = torch.bfloat16 if bf16_moments else torch.float32
    assert optimizer.use_precision_aware_optimizer is bf16_moments
    assert optimizer.main_params_dtype is torch.float32
    assert optimizer.main_grads_dtype is optimizer.exp_avg_dtype is moments
    assert optimizer.exp_avg_sq_dtype is moments
    assert cfg.ddp.grad_reduce_in_fp32 is not bf16_moments
    assert model.fp8 is None

    long_context = recipe is moonlight_16b_sft_8gpu_h100_bf16_8k_config
    assert model.calculate_per_token_loss is long_context
    assert cfg.ddp.average_in_collective is not long_context
    assert model.moe_aux_loss_coeff == 0.001 and not model.moe_router_force_load_balancing


def test_tp1_sft_recipe_uses_hybridep_with_expert_overlap(launch_size):
    launch_size(8)
    cfg = moonlight_16b_sft_8gpu_h100_bf16_tp1_config()
    cfg.finalize()
    model = cfg.model.transformer
    assert model.recompute_granularity is None and model.moe_router_fusion
    assert (model.moe_token_dispatcher_type, model.moe_flex_dispatcher_backend) == (
        "flex",
        "hybridep",
    )
    assert model.moe_flex_dispatcher_num_sms == 32
    # Packed rows reach HybridEP eagerly, so dispatch pads uneven inputs, as in Bridge.
    assert model.moe_hybridep_pad_uneven_dispatch_inputs
    assert model.overlap_moe_expert_parallel_comm and model.delay_wgrad_compute
    # DDP hooks the delayed weight gradients only when its own copy of the flag is set.
    assert cfg.ddp.delay_wgrad_compute
    assert model.high_priority_a2a_comm_stream and not model.moe_shared_expert_overlap
    assert cfg.get_data_parallel_size() == 8
    assert cfg.ddp.overlap_grad_reduce and cfg.ddp.overlap_param_gather
    assert cfg.ddp.bucket_size == 128 * 1024 * 1024


def test_pipelined_sft_recipe_splits_the_layers_as_bridge(launch_size):
    launch_size(8)
    cfg = moonlight_16b_sft_8gpu_h100_bf16_config()
    cfg.finalize()
    model = cfg.model.transformer
    assert model.pipeline_model_parallel_layout.input_data == [
        ["embedding"] + ["decoder"] * 14,
        ["decoder"] * 13 + ["loss"],
    ]
    assert model.recompute_granularity == "selective" and model.recompute_modules == ["core_attn"]
    assert model.moe_token_dispatcher_type == "alltoall" and model.moe_shared_expert_overlap
    # Data parallelism is 1 here, where Bridge's communication-overlap setup turns DDP overlap off.
    assert cfg.get_data_parallel_size() == 1
    assert not (cfg.ddp.overlap_grad_reduce or cfg.ddp.overlap_param_gather)


@pytest.mark.parametrize("recipe,world_size,width,ep,pad", PEFT_RECIPES)
def test_peft_recipe_validates_serializes_and_finalizes(
    recipe, world_size, width, ep, pad, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    cfg = recipe()
    assert type(cfg.model) is BridgeGPTMLAModelConfig
    # The adapters train on a frozen base that the user supplies, as in Bridge.
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        cfg.validate()
    base = str(tmp_path / "moonlight_16b")
    cfg.checkpoint.pretrained_checkpoint = base
    before = deepcopy(cfg.to_dict())
    assert before["forward_step"] == "megatron.training.forward_steps.llm_step:forward_step"
    cfg.validate()
    assert cfg.to_dict() == before
    fresh = recipe()  # Every call builds fresh config sections.
    fresh.checkpoint.pretrained_checkpoint = base
    assert fresh.to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    # The saved run config restores the adapter settings.
    assert isinstance(restored.model.peft, LoRAConfig) and restored.model.peft == cfg.model.peft
    model = restored.model.transformer
    # One offline pack per micro batch, as for the SFT recipes.
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig) and restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == model.max_seq_length_per_sample == width
    assert restored.data.dataset.offline_packing_specs.pad_seq_to_mult == pad
    assert restored.train.micro_batch_size == 1
    assert (
        model.tensor_model_parallel_size,
        model.pipeline_model_parallel_size,
        model.context_parallel_size,
        model.expert_model_parallel_size,
    ) == (1, 1, 1, ep)
    assert not model.sequence_parallel
    assert restored.model.vocab_size == 163842 and not restored.model.should_pad_vocab
    assert restored.tokenizer.tokenizer_model == "moonshotai/Moonlight-16B-A3B"
    assert restored.tokenizer.trust_remote_code
    # Every GPU is a data-parallel rank, so Bridge's communication-overlap setup keeps the DDP
    # overlaps on with its bucket size.
    assert restored.get_data_parallel_size() == world_size
    assert restored.ddp.overlap_grad_reduce and restored.ddp.overlap_param_gather
    assert restored.ddp.bucket_size == 128 * 1024 * 1024
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize(
    "recipe,world_size,iters,batch,adam,warmup,evals,seed,fp32_moments",
    [
        pytest.param(
            moonlight_16b_peft_2gpu_h100_bf16_config,
            2,
            1000,
            128,
            (0.98, 1e-5),
            50,
            (50, 32),
            5678,
            False,
            id="peft-2gpu",
        ),
        pytest.param(
            moonlight_16b_peft_4gpu_h100_bf16_config,
            4,
            100,
            32,
            (0.95, 1e-8),
            10,
            (50, 10),
            1234,
            True,
            id="peft-4gpu",
        ),
    ],
)
def test_peft_recipe_keeps_bridge_convergence_settings(
    recipe, world_size, iters, batch, adam, warmup, evals, seed, fp32_moments, launch_size, tmp_path
):
    """Data, batch, optimizer, schedule and precision match Bridge's recipe."""
    launch_size(world_size)
    cfg = recipe()
    cfg.checkpoint.pretrained_checkpoint = str(tmp_path / "moonlight_16b")
    cfg.finalize()
    model = cfg.model.transformer
    assert (cfg.train.train_iters, cfg.train.global_batch_size) == (iters, batch)
    assert (cfg.validation.eval_interval, cfg.validation.eval_iters) == evals
    dataset = cfg.data.dataset
    assert dataset.hf_dataset.dataset_name == "squad"
    assert (dataset.seed, cfg.rng.seed) == (seed, 5678)

    optimizer, scheduler = cfg.optimizer, cfg.scheduler
    beta2, eps = adam
    assert (optimizer.optimizer, optimizer.lr, optimizer.min_lr) == ("adam", 1e-4, 0.0)
    assert (optimizer.adam_beta1, optimizer.adam_beta2, optimizer.adam_eps) == (0.9, beta2, eps)
    assert optimizer.clip_grad == 1.0
    # Bridge's scheduler holds weight decay at 0.033 although its optimizer field says 0.1.
    assert scheduler.start_weight_decay == scheduler.end_weight_decay == 0.033
    assert (scheduler.lr_decay_style, scheduler.lr_warmup_iters, scheduler.lr_decay_iters) == (
        "cosine",
        warmup,
        iters,
    )
    assert scheduler.lr_warmup_init == 0.0

    # The 2-GPU recipe keeps BF16 gradients and Adam moments; the 4-GPU recipe keeps FP32.
    moments = torch.float32 if fp32_moments else torch.bfloat16
    assert optimizer.use_precision_aware_optimizer is not fp32_moments
    assert optimizer.main_params_dtype is torch.float32
    assert optimizer.main_grads_dtype is optimizer.exp_avg_dtype is moments
    assert optimizer.exp_avg_sq_dtype is moments
    assert cfg.ddp.grad_reduce_in_fp32 is fp32_moments
    assert model.bf16 and model.fp8 is None
    assert model.moe_aux_loss_coeff == 0.001 and not model.moe_router_force_load_balancing

    # Bridge fixes lr_decay_iters when it builds the recipe; a train_iters override keeps it.
    shorter = recipe()
    shorter.checkpoint.pretrained_checkpoint = cfg.checkpoint.pretrained_checkpoint
    shorter.train.train_iters = 30
    shorter.finalize()
    assert shorter.scheduler.lr_decay_iters == iters


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds Transformer Engine layers")
@pytest.mark.parametrize(
    "recipe,dense_layer,moe_layer,rank",
    [
        pytest.param(
            moonlight_16b_peft_2gpu_h100_bf16_config,
            {"self_attention.linear_proj", "mlp.linear_fc1", "mlp.linear_fc2"},
            {
                "self_attention.linear_proj",
                "mlp.shared_experts.linear_fc1",
                "mlp.shared_experts.linear_fc2",
                "mlp.experts.linear_fc1",
                "mlp.experts.linear_fc2",
            },
            32,
            id="peft-2gpu",
        ),
        pytest.param(
            moonlight_16b_peft_4gpu_h100_bf16_config,
            MLA_PROJECTIONS,
            MLA_PROJECTIONS,
            8,
            id="peft-4gpu",
        ),
    ],
)
def test_peft_recipe_adapts_the_modules_bridge_adapts(
    recipe, dense_layer, moe_layer, rank, launch_size, tmp_path
):
    """The recipe's LoRA adapts the same Moonlight projections as Bridge's LoRA.

    Bridge's default targets also name linear_qkv, which MLA does not have. Routed experts share
    one adapter, as with Bridge's default share_expert_adapters.
    """
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.peft.adapters import ParallelLinearAdapter
    from megatron.core.transformer.peft.wrappers import AdapterWrapper
    from megatron.training.peft.transform import apply_lora
    from tests.unit_tests.test_utilities import Utils

    launch_size(1)
    cfg = recipe()
    cfg.checkpoint.pretrained_checkpoint = str(tmp_path / "moonlight_16b")
    # Moonlight's dense first layer and one MoE layer, with smaller MLPs and vocabulary.
    cfg.model.vocab_size = 1024
    transformer = cfg.model.transformer
    transformer.num_layers = 2
    transformer.moe_layer_freq = [0, 1]
    transformer.ffn_hidden_size = 512
    transformer.num_moe_experts = 8
    transformer.moe_ffn_hidden_size = 64
    transformer.moe_shared_expert_intermediate_size = 128
    transformer.expert_model_parallel_size = 1
    cfg.finalize()
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        model = cfg.model.get_builder_cls()(cfg.model).build_model(
            groups, pre_process=True, post_process=True
        )
        apply_lora(model, cfg.model.peft, pg_collection=groups)
        adapted = {
            name for name, module in model.named_modules() if isinstance(module, AdapterWrapper)
        }
        assert adapted == {f"decoder.layers.0.{name}" for name in dense_layer} | {
            f"decoder.layers.1.{name}" for name in moe_layer
        }
        assert {model.get_submodule(name).adapter.dim for name in adapted} == {rank}
        if "mlp.experts.linear_fc1" in moe_layer:
            experts = model.decoder.layers[1].mlp.experts
            assert type(experts.linear_fc1.adapter) is ParallelLinearAdapter
            assert type(experts.linear_fc2.adapter) is ParallelLinearAdapter
        trainable = [name for name, param in model.named_parameters() if param.requires_grad]
        assert trainable and all(".adapter." in name for name in trainable)
    finally:
        Utils.destroy_model_parallel()
