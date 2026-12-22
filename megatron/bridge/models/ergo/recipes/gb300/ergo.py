# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Amazon Ergo 128K fine-tuning on 128 GB300 GPUs."""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _sft_fsdp_common
from megatron.core.optimizer import OptimizerConfig
from megatron.training.config import PretrainConfigContainer, SchedulerConfig


def ergo_128k_sft_config() -> PretrainConfigContainer:
    """Fine-tune on CoderForge conversations packed offline into 128K rows."""
    from transformers import ErgoConfig

    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig, resolve_hf_dataset_source
    from megatron.bridge.models.ergo.modeling.tokenizer import ErgoSFTTokenizer

    sequence_length = 131072
    cfg = _sft_fsdp_common()
    hf_config = ErgoConfig(
        architectures=["ErgoForCausalLM"],
        dtype=torch.bfloat16,
        num_hidden_layers=64,
        head_dim=128,
        max_position_embeddings=1048576,
    )
    cfg.model = AutoBridge.from_hf_config(hf_config).get_model_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 1
    transformer.pipeline_model_parallel_size = 1
    transformer.context_parallel_size = 8
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.sequence_parallel = False
    transformer.max_seq_length_per_sample = sequence_length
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
    # Two offline-packed rows per DP replica on 128 GPUs with CP8.
    cfg.train.global_batch_size = 32
    cfg.validation.eval_iters = 0
    cfg.validation.eval_interval = None

    # MFSDP owns the optimizer shards. Use a constant LR for the short benchmark.
    cfg.optimizer = OptimizerConfig(
        optimizer="adam", lr=1e-5, min_lr=1e-5, bf16=True, params_dtype=torch.bfloat16
    )
    cfg.scheduler = SchedulerConfig(lr_decay_style="constant")
    # Prefetching a second expert bank can exhaust memory at 128K.
    cfg.ddp.suggested_communication_unit_size = 0

    cfg.tokenizer.tokenizer_model = "Amazon-FMR/Ergo"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.tokenizer.padded_vocab_size = cfg.model.vocab_size
    cfg.tokenizer.metadata_path = {
        "library": "huggingface",
        "class_path": ErgoSFTTokenizer.__module__,
        "class_name": ErgoSFTTokenizer.__name__,
    }
    # MCore requires this for tokenizer classes defined outside megatron.core.
    cfg.tokenizer.trust_remote_class = True

    # Expose path_or_dataset and subset for runs using locally staged Parquet shards.
    source = HFDatasetSourceConfig(
        dataset_name="coderforge",
        load_kwargs={
            "revision": "060fca96cf723b2ebab3181e9e59fafd273df3cb",
            "data_files": {"SWE_Rebench": "trajectories/SWE_Rebench-*.parquet"},
            "verification_mode": "no_checks",
        },
    )
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=sequence_length,
        hf_dataset=resolve_hf_dataset_source(source),
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(
            packed_sequence_size=sequence_length,
            pad_seq_to_mult=2 * transformer.context_parallel_size,
            num_tokenizer_workers=8,
        ),
        do_validation=False,
        do_test=False,
    )
    cfg.rng.seed = 1234
    cfg.data.dataloader.num_workers = 2
    cfg.data.dataloader.persistent_workers = True

    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.checkpoint.save_interval = None

    cfg.logger.log_throughput = True
    cfg.logger.enable_one_logger = False
    cfg.logger.tensorboard_dir = None
    cfg.logger.log_timers_to_tensorboard = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg
