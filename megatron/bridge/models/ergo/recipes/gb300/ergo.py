# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Amazon Ergo training at 128K context on 128 GB300 GPUs."""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.ergo.ergo_config import ErgoConfig
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig
from megatron.training.config import (
    CheckpointConfig,
    DataConfig,
    LoggerConfig,
    PretrainConfigContainer,
    SchedulerConfig,
    TokenizerConfig,
    TrainingConfig,
    ValidationConfig,
)
from megatron.training.datasets.sft_dataset import SFTDatasetConfig

_CONTEXT_LENGTH = 131072


def _ergo_128k_config(dataset_cls: type[GPTDatasetConfig]) -> PretrainConfigContainer:
    # Build the release architecture from metadata without resolving a checkpoint.
    source = ErgoConfig(
        architectures=["ErgoForCausalLM"],
        num_hidden_layers=64,
        head_dim=128,
        max_position_embeddings=1048576,
    )
    model = AutoBridge.from_hf_config(source).get_model_config()
    transformer = model.transformer
    transformer.tensor_model_parallel_size = 1
    transformer.pipeline_model_parallel_size = 1
    transformer.context_parallel_size = 32
    transformer.expert_model_parallel_size = 16
    transformer.expert_tensor_parallel_size = 1
    transformer.sequence_parallel = False
    transformer.max_seq_length_per_sample = _CONTEXT_LENGTH
    transformer.cp_comm_type = "all_gather"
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
    # Each Ergo block is an attention layer followed by a dense or MoE layer.
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 2

    return PretrainConfigContainer(
        model=model,
        train=TrainingConfig(train_iters=25, micro_batch_size=1, global_batch_size=4),
        validation=ValidationConfig(eval_iters=0),
        optimizer=OptimizerConfig(
            optimizer="adam", lr=1e-5, min_lr=1e-5, bf16=True, params_dtype=torch.bfloat16
        ),
        scheduler=SchedulerConfig(lr_decay_style="constant"),
        ddp=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy="optim_grads_params",
            # Reduce in BF16 while keeping the sharded main gradients in FP32.
            grad_reduce_in_fp32=False,
            megatron_fsdp_grad_comm_dtype=torch.bfloat16,
            megatron_fsdp_main_grads_dtype=torch.float32,
            # Prefetching a second expert bank can exhaust memory at 128K.
            suggested_communication_unit_size=0,
        ),
        checkpoint=CheckpointConfig(ckpt_format="fsdp_dtensor"),
        data=DataConfig(
            dataset=dataset_cls(
                random_seed=1234,
                sequence_length=_CONTEXT_LENGTH,
                split="1,0,0",
                reset_position_ids=False,
                reset_attention_mask=False,
                eod_mask_loss=False,
                create_attention_mask=False,
            )
        ),
        tokenizer=TokenizerConfig(
            tokenizer_type="NullTokenizer",
            vocab_size=model.vocab_size,
            padded_vocab_size=model.vocab_size,
            null_tokenizer_pad_id=0,
            null_tokenizer_eod_id=1,
        ),
        logger=LoggerConfig(log_interval=1, log_throughput=True, enable_one_logger=False),
        forward_step="megatron.training.forward_steps.llm_step:forward_step",
    )


def ergo_128k_pretrain_config() -> PretrainConfigContainer:
    """Pretrain on 128K GPT samples. An unset dataset blend selects mock data."""
    return _ergo_128k_config(GPTDatasetConfig)


def ergo_128k_sft_config() -> PretrainConfigContainer:
    """Fine-tune on packed 128K conversations, with mock SFT data by default."""
    cfg = _ergo_128k_config(SFTDatasetConfig)
    # Use the model's own chat template when switching to the real SFT tokenizer.
    cfg.tokenizer.sft_tokenizer_prompt_format = "default"
    return cfg
