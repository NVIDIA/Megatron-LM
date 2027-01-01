# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Amazon Ergo training at 128K context on 128 GB300 GPUs."""

from dataclasses import asdict

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.core.optimizer import OptimizerConfig
from megatron.training.config import PretrainConfigContainer, SchedulerConfig
from megatron.training.datasets.sft_dataset import SFTDatasetConfig

_CONTEXT_LENGTH = 131072


def _ergo_128k_config() -> PretrainConfigContainer:
    """Shared model and training settings for 128K THD batches."""
    from transformers import ErgoConfig

    cfg = _pretrain_common()
    # Build the release architecture from metadata without resolving a checkpoint.
    source = ErgoConfig(
        architectures=["ErgoForCausalLM"],
        num_hidden_layers=64,
        head_dim=128,
        max_position_embeddings=1048576,
    )
    cfg.model = AutoBridge.from_hf_config(source).get_model_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 1
    transformer.pipeline_model_parallel_size = 1
    transformer.context_parallel_size = 8
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.sequence_parallel = False
    transformer.attention_softmax_in_fp32 = False
    transformer.bias_activation_fusion = False
    transformer.bias_dropout_fusion = False
    transformer.moe_layer_freq = [int(symbol == "E") for symbol in cfg.model.hybrid_layer_pattern]
    transformer.moe_single_grouped_weight = False
    transformer.max_seq_length_per_sample = _CONTEXT_LENGTH
    # Ulysses distributes Ergo's eight KV heads one per CP rank.
    transformer.cp_comm_type = "a2a"
    # NCCL EP packs aligned expert rows for the grouped GEMMs and fused output RMSNorm.
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "ncclep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_use_grouped_tensor = True
    # TE's grouped MLP op fuser requires ScaledSReLU for Ergo's non-gated experts.
    # Ergo applies the actual routing weights after expert output normalization.
    transformer.use_transformer_engine_op_fuser = True
    transformer.use_fused_weighted_squared_relu = True
    transformer.moe_router_fusion = True
    transformer.moe_router_aux_loss_fusion = True
    transformer.init_model_with_meta_device = True
    transformer.perform_initialization = True
    transformer.calculate_per_token_loss = True
    transformer.gradient_accumulation_fusion = False
    transformer.cross_entropy_loss_fusion = True
    transformer.cross_entropy_fusion_impl = "te"
    # Recompute two Ergo blocks (attention and dense or MoE in each) per segment.
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 4

    cfg.train.train_iters = 25
    cfg.train.micro_batch_size = 1
    cfg.train.global_batch_size = 16
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0
    cfg.validation.eval_iters = 0
    cfg.validation.eval_interval = None

    # MFSDP owns the optimizer shards. Use a constant LR for the short benchmark.
    cfg.optimizer = OptimizerConfig(
        optimizer="adam", lr=1e-5, min_lr=1e-5, bf16=True, params_dtype=torch.bfloat16
    )
    cfg.scheduler = SchedulerConfig(lr_decay_style="constant")
    cfg.ddp.use_megatron_fsdp = True
    cfg.ddp.megatron_fsdp_version = 2
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.ddp.check_for_nan_in_grad = False
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.megatron_fsdp_grad_comm_dtype = torch.bfloat16
    cfg.ddp.megatron_fsdp_main_grads_dtype = torch.float32
    # Prefetching a second expert bank can exhaust memory at 128K.
    cfg.ddp.suggested_communication_unit_size = 0

    cfg.data.dataset.sequence_length = _CONTEXT_LENGTH
    cfg.data.dataset.split = "1,0,0"
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.tokenizer.padded_vocab_size = cfg.model.vocab_size
    cfg.tokenizer.null_tokenizer_pad_id = 0
    cfg.tokenizer.null_tokenizer_eod_id = 1
    cfg.checkpoint.ckpt_format = "fsdp_dtensor"
    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.checkpoint.save_interval = None
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.logger.enable_one_logger = False
    cfg.logger.tensorboard_dir = None
    cfg.logger.log_timers_to_tensorboard = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def ergo_128k_pretrain_config() -> PretrainConfigContainer:
    """Pretrain on 128K GPT samples with THD boundaries between documents."""
    cfg = _ergo_128k_config()
    cfg.data.dataset.inter_document_masking = True
    # CP pads each document to a multiple of 2 * CP. Give NCCL EP a common
    # dispatch bound across ranks, with room for padding short documents.
    transformer = cfg.model.transformer
    transformer.sequence_packing_scheduler = "dp_balanced"
    transformer.variable_seq_lengths = True
    transformer.max_seqlen_per_dp_cp_rank = (
        _CONTEXT_LENGTH // transformer.context_parallel_size + 256
    )
    transformer.pad_packed_seq_alignment = 2
    return cfg


def ergo_128k_sft_config() -> PretrainConfigContainer:
    """Fine-tune on packed 128K conversations, with mock SFT data by default."""
    cfg = _ergo_128k_config()
    # SFTDataset supplies THD boundaries for the conversations in each pack.
    cfg.data.dataset = SFTDatasetConfig(**asdict(cfg.data.dataset))
    # Use the model's own chat template when switching to the real SFT tokenizer.
    cfg.tokenizer.sft_tokenizer_prompt_format = "default"
    return cfg
