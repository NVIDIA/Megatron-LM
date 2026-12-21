# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The MiniMax-M3 pretraining and SFT recipes build, serialize and finalize as native MLM configs, offline."""

import functools
from copy import deepcopy

import pytest
import torch
from transformers import MiniMaxM3VLConfig

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.models.minimax.minimax_m3.minimax_m3_config import MiniMaxM3ModelConfig
from megatron.bridge.models.minimax.minimax_m3.recipes.h100.minimax_m3 import (
    minimax_m3_pretrain_256gpu_h100_bf16_config,
    minimax_m3_sft_128gpu_h100_bf16_config,
)
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.transformer.enums import AttnBackend
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.vocab_utils import build_tokenizer_and_pad_vocab_size

MODEL_ID = "MiniMaxAI/MiniMax-M3"
# MiniMax-M3's release config (Hub revision 8f110167) differs from the defaults of Transformers'
# native config only in these values; the converter turns both into the same model config.
RELEASE_CONFIG = {
    "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
    "text_config": {
        "hidden_act": "swigluoai",
        "max_position_embeddings": 1048576,
        "moe_layer_freq": [0] * 3 + [1] * 57,
        "n_shared_experts": 1,
        "partial_rotary_factor": 0.5,
        "rope_theta": 5000000,
    },
}


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the recipe's Hugging Face config locally and record which configs it reads."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append(str(path))
        # Like Bridge, the recipe reads the repository's default revision. It needs no remote
        # code: Transformers has a native config for the architecture.
        assert kwargs.get("revision") is None and not kwargs.get("trust_remote_code")
        return MiniMaxM3VLConfig.from_dict(deepcopy(RELEASE_CONFIG))

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture(autouse=True)
def launch_size(monkeypatch):
    """Finalize against the 256 GPUs the recipe is written for, not this test's ranks."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: 256)


def test_recipe_validates_serializes_and_finalizes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = minimax_m3_pretrain_256gpu_h100_bf16_config()
    # As in Bridge, the language model alone, as MiniMax-M3's converter config describes it.
    assert type(cfg.model) is MiniMaxM3ModelConfig
    # The recipe also names the step it trains with.
    assert cfg.forward_step == "megatron.training.forward_steps.llm_step:forward_step"
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert minimax_m3_pretrain_256gpu_h100_bf16_config().to_dict() == before

    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert restored.to_dict() == before
    restored.finalize()
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.model.transformer.max_seq_length_per_sample == 4096
    assert restored.data.dataset.sequence_length == restored.model.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


# Bridge's finalized values (d88be3081) for the convergence and execution settings.
BRIDGE_SETTINGS = {
    "train.micro_batch_size": 1,
    "train.global_batch_size": 2048,
    "train.train_iters": 1_000_000,
    "train.manual_gc": True,
    "train.manual_gc_interval": 5,
    "validation.eval_interval": 2000,
    "validation.eval_iters": 32,
    "data.dataset.sequence_length": 4096,
    "data.dataset.random_seed": 1234,
    "data.dataset.split": "9999,8,2",
    "data.dataloader.num_workers": 8,
    "rng.seed": 1234,
    "optimizer.optimizer": "adam",
    "optimizer.lr": 3e-4,
    "optimizer.min_lr": 3e-5,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.adam_eps": 1e-8,
    "optimizer.clip_grad": 1.0,
    # Bridge's constant scheduler weight decay (0.033) overrides its optimizer field.
    "optimizer.weight_decay": 0.033,
    "optimizer.bf16": True,
    "optimizer.params_dtype": torch.bfloat16,
    "optimizer.use_distributed_optimizer": True,
    "optimizer.use_precision_aware_optimizer": True,
    "optimizer.main_params_dtype": torch.float32,
    "optimizer.main_grads_dtype": torch.float32,
    "optimizer.exp_avg_dtype": torch.bfloat16,
    "optimizer.exp_avg_sq_dtype": torch.bfloat16,
    "scheduler.lr_decay_style": "cosine",
    "scheduler.lr_decay_iters": 1_000_000,
    "scheduler.lr_warmup_iters": 2000,
    "scheduler.lr_warmup_init": 0.0,
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.overlap_grad_reduce": True,
    "ddp.overlap_param_gather": True,
    "ddp.average_in_collective": True,
    "ddp.check_for_nan_in_grad": True,
    "ddp.data_parallel_sharding_strategy": "no_shard",
    "ddp.bucket_size": 128 * 1024 * 1024,
    "model.seq_length": 4096,
    "model.share_embeddings_and_output_weights": False,
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.tensor_model_parallel_size": 2,
    "model.transformer.pipeline_model_parallel_size": 4,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.expert_model_parallel_size": 32,
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.sequence_parallel": True,
    "model.transformer.account_for_embedding_in_pipeline_split": False,
    "model.transformer.account_for_loss_in_pipeline_split": False,
    "model.transformer.overlap_p2p_comm": False,
    "model.transformer.batch_p2p_comm": True,
    "model.transformer.deallocate_pipeline_outputs": True,
    "model.transformer.transformer_impl": "transformer_engine",
    "model.transformer.attention_backend": AttnBackend.auto,
    "model.transformer.attention_dropout": 0.1,
    "model.transformer.hidden_dropout": 0.0,
    "model.transformer.moe_token_dispatcher_type": "flex",
    "model.transformer.moe_flex_dispatcher_backend": "hybridep",
    "model.transformer.moe_flex_dispatcher_num_sms": 16,
    "model.transformer.moe_permute_fusion": True,
    "model.transformer.moe_permute_fusion_into_hybridep": False,
    "model.transformer.moe_grouped_gemm": True,
    "model.transformer.moe_router_force_load_balancing": False,
    "model.transformer.moe_router_dtype": "fp32",
    "model.transformer.moe_shared_expert_overlap": False,
    "model.transformer.cross_entropy_loss_fusion": True,
    "model.transformer.cross_entropy_fusion_impl": "te",
    "model.transformer.recompute_granularity": "selective",
    "model.transformer.recompute_modules": ["moe_act"],
    "model.transformer.recompute_method": None,
    "model.transformer.cuda_graph_impl": "none",
    "model.transformer.tp_comm_overlap": False,
    "model.transformer.delay_wgrad_compute": False,
    "model.transformer.overlap_moe_expert_parallel_comm": False,
    "checkpoint.save_interval": 2000,
    "checkpoint.async_save": False,
    "logger.log_interval": 10,
    "tokenizer.tokenizer_type": "NullTokenizer",
    "tokenizer.vocab_size": 32000,
}

# Deliberate differences from Bridge's finalized values. Bridge reduces gradients in BF16; on
# Megatron-LM main the precision-aware optimizer's gradient norm fails on mixed BF16/FP32
# gradients (#10375), so the recipe reduces them in FP32.
DIFFERENCES_FROM_BRIDGE = {"ddp.grad_reduce_in_fp32": True}


def _get(cfg, dotted):
    return functools.reduce(getattr, dotted.split("."), cfg)


def test_recipe_keeps_bridge_settings():
    """Batch, data, optimizer, schedule, precision, routing and parallelism match Bridge.

    The only differences are the recorded ones in DIFFERENCES_FROM_BRIDGE.
    """
    cfg = minimax_m3_pretrain_256gpu_h100_bf16_config()
    cfg.finalize()
    assert {key: _get(cfg, key) for key in BRIDGE_SETTINGS} == BRIDGE_SETTINGS
    assert {key: _get(cfg, key) for key in DIFFERENCES_FROM_BRIDGE} == DIFFERENCES_FROM_BRIDGE


def test_architecture_comes_from_the_hf_config(hf_config_reads):
    cfg = minimax_m3_pretrain_256gpu_h100_bf16_config()
    assert hf_config_reads == [MODEL_ID]
    assert cfg.model.extra_checkpoint_metadata == {"hf_model_id": MODEL_ID}
    model = cfg.model.transformer
    assert (model.num_layers, model.hidden_size, model.ffn_hidden_size) == (60, 6144, 12288)
    assert (model.num_attention_heads, model.num_query_groups, model.kv_channels) == (64, 4, 128)
    assert (model.num_moe_experts, model.moe_router_topk, model.moe_ffn_hidden_size) == (
        128,
        4,
        3072,
    )
    assert model.moe_shared_expert_intermediate_size == 3072
    # The first three layers are dense; the rest are MoE.
    assert model.moe_layer_freq == [0] * 3 + [1] * 57
    assert model.moe_router_score_function == "sigmoid" and model.moe_router_enable_expert_bias
    assert model.moe_router_topk_scaling_factor == 2.0
    # SwiGLU-OAI: clamped quick-GELU gate with a +1 offset on the linear branch.
    assert model.activation_func is quick_gelu
    assert (model.activation_func_clamp_value, model.glu_linear_offset) == (7.0, 1.0)
    assert (cfg.model.rotary_percent, cfg.model.rotary_base) == (0.5, 5000000)


def test_mock_vocabulary_is_the_tokenizer_vocabulary():
    """As in Bridge, the embedding has the 32000-token NullTokenizer's rows, not MiniMax-M3's."""
    cfg = minimax_m3_pretrain_256gpu_h100_bf16_config()
    assert cfg.model.vocab_size is None
    cfg.finalize()
    # What MLM does at startup: build the tokenizer, then bind its padded size to the model.
    tokenizer = build_tokenizer_and_pad_vocab_size(
        cfg.tokenizer,
        cfg.model.make_vocab_size_divisible_by,
        cfg.model.transformer.tensor_model_parallel_size,
    )
    resolve_tokenizer_vocab_size(cfg)
    assert cfg.model.vocab_size == 32000 and tokenizer.eod == 31999


def test_sft_recipe_validates_serializes_and_finalizes(hf_config_reads, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(container, "safe_get_world_size", lambda: 128)
    cfg = minimax_m3_sft_128gpu_h100_bf16_config()
    assert hf_config_reads == [MODEL_ID]
    assert type(cfg.model) is MiniMaxM3ModelConfig
    assert cfg.forward_step == "megatron.training.forward_steps.llm_step:forward_step"
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert minimax_m3_sft_128gpu_h100_bf16_config().to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    # Offline packing: fixed-width 4096-token rows that carry sequence boundaries.
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig) and restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == 4096
    assert restored.model.transformer.max_seq_length_per_sample == 4096
    # The bf16_mixed preset resolves at finalize.
    assert restored.model.transformer.bf16 and restored.optimizer.bf16
    assert restored.model.transformer.params_dtype is torch.bfloat16
    assert not (tmp_path / "megatron_experiments").exists()


def test_offline_packed_sft_recipe_feeds_one_pack_per_micro_batch(monkeypatch):
    """Core joins a micro batch's packed rows as if each row's boundaries reached the full width,
    so offline packs need micro_batch_size 1, and every data-parallel rank gets whole packs."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: 128)
    cfg = minimax_m3_sft_128gpu_h100_bf16_config()
    cfg.finalize()
    assert cfg.data.dataset.enable_offline_packing
    assert cfg.train.micro_batch_size == 1
    assert cfg.train.global_batch_size % cfg.get_data_parallel_size() == 0
