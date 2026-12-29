# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/jingqiny-99/Megatron-Bridge
# Revision: 80890a212a6e7ed76d42721323967a1c22e3cfcd
# Source file: src/megatron/bridge/recipes/ernie/ernie55.py
# Additional sources at the same revision:
# src/megatron/bridge/recipes/ernie/gb200/ernie55.py
# src/megatron/bridge/recipes/ernie/h100/ernie55.py
# Source license: Apache-2.0.

"""Native ERNIE 5.5 SFT and packed pretraining recipes.

The Hugging Face directory supplies architecture and tokenization metadata. Set
checkpoint.pretrained_checkpoint to a torch_dist checkpoint from AutoBridge for fine-tuning.
Without a local HF config the built-in architecture is a synthetic proxy for configuration
checks.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from transformers import AutoConfig
from transformers.configuration_utils import PretrainedConfig

from megatron.bridge import AutoBridge
from megatron.bridge.models.ernie import Ernie55Config
from megatron.bridge.models.ernie.ernie55_data import Ernie55DataConfig, Ernie55SFTDatasetConfig
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import (
    CheckpointConfig,
    DataloaderConfig,
    LoggerConfig,
    PretrainConfigContainer,
    RNGConfig,
    SchedulerConfig,
    TokenizerConfig,
    TrainingConfig,
    ValidationConfig,
)

__all__ = [
    "ERNIE55_FULL_SIZE_HF_CONFIG",
    "ERNIE55_HF_PATH_ENV",
    "ernie55_pretrain_256k_64gpu_gb300_bf16_config",
    "ernie55_sft_64gpu_gb300_bf16_config",
    "ernie55_sft_64gpu_gb200_bf16_config",
    "ernie55_sft_128gpu_h100_bf16_config",
]

ERNIE55_HF_PATH_ENV = "ERNIE55_HF_PATH"
"""Environment variable naming the ``config.json`` source when a recipe gets no ``hf_path``."""

ERNIE55_FULL_SIZE_HF_CONFIG: dict[str, Any] = {
    "architectures": ["Ernie5_5_MoeForCausalLM"],
    "dtype": "bfloat16",
    "vocab_size": 200027,
    "hidden_size": 4096,
    "num_hidden_layers": 43,
    "intermediate_size": 12288,
    "first_k_dense_replace": 0,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-06,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
    "attention_bias": False,
    "mlp_bias": False,
    "attention_dropout": 0.0,
    "initializer_range": 0.02,
    "num_attention_heads": 64,
    "num_key_value_heads": 1,
    "head_dim": 512,
    "v_head_dim": 512,
    "qk_rope_head_dim": 64,
    "qk_nope_head_dim": 448,
    "q_lora_rank": 1024,
    "o_groups": 8,
    "o_lora_rank": 1024,
    "rope_theta": 8000000.0,
    "compress_rope_theta": 160000.0,
    "sliding_window": 128,
    "compress_ratios": [128, -2] * 21 + [-2, -2],
    "csa_dense_mode": True,
    "hca_rope_type": "rope",
    "rotary_scaling_factor": 1.0,
    "original_max_position_embeddings": 4096,
    "hybrid_mla_attention": "mqa_dsa",
    "hybrid_mla_num_attention_heads": 64,
    "hybrid_mla_q_lora_rank": 1024,
    "hybrid_mla_kv_lora_rank": 512,
    "hybrid_mla_qk_nope_head_dim": 448,
    "hybrid_mla_qk_rope_head_dim": 64,
    "hybrid_mla_v_head_dim": 256,
    "mqa_latent_rope_adjacent_pairing": True,
    "index_n_heads": 64,
    "index_head_dim": 128,
    "index_topk": 2048,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "n_routed_experts": 256,
    "num_experts_per_tok": 6,
    "moe_intermediate_size": 2048,
    "n_shared_experts": 1,
    "scoring_func": "sigmoid",
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.5,
    "latent_moe_use_norm": False,
    "num_nextn_predict_layers": 1,
    "mtp_shared_last_layer": True,
    "sigmoid_gate_fusion": False,
    "use_qk_norm": True,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "pad_token_id": 151643,
}
"""A placeholder full-size ``config.json``, not taken from a released checkpoint, that the recipe
builds when it gets no ``hf_path``: 21 alternating H and D layers, one more D layer and one
shared-body D-layer MTP depth, all MoE with 256 routed experts (DeepSeek-V4-Flash backbone
sizes), with the reference's vocabulary and attention geometry. Pass ``hf_path`` to build the
model from a real checkpoint's ``config.json``.
"""

_PRODUCTION_SEQ_LENGTH = 262144
# Synthetic tokens stay below the reference tokenizer's special tokens, which start at 151643.
_SYNTHETIC_TOKEN_RANGE = (1, 151643)


def _ernie55_hf_config(hf_path: str | None) -> tuple[PretrainedConfig, str | None]:
    """The ERNIE 5.5 ``config.json`` of ``hf_path``, of ``$ERNIE55_HF_PATH``, or
    :data:`ERNIE55_FULL_SIZE_HF_CONFIG`.

    Returns:
        The Hugging Face config and the path it was read from (``None`` for the built-in
        config).
    """
    path = hf_path or os.environ.get(ERNIE55_HF_PATH_ENV) or None
    if path is not None:
        return AutoConfig.from_pretrained(path), path
    return Ernie55Config(**ERNIE55_FULL_SIZE_HF_CONFIG), None


def _ernie55_common_config(
    hf_config: PretrainedConfig,
    *,
    seq_length: int,
    context_parallel_size: int,
    expert_model_parallel_size: int,
    train_iters: int,
    lr_warmup_iters: int,
    global_batch_size: int,
) -> PretrainConfigContainer:
    """Model, loss, optimizer, schedule, DDP, precision and tokenizer settings of the ERNIE 5.5
    recipe.

    The caller owns the paths, launcher environment and hardware-specific overrides.
    """
    model = AutoBridge.from_hf_config(hf_config).get_model_config()
    model.max_seq_length_per_sample = seq_length
    model.make_vocab_size_divisible_by = 1
    model.should_pad_vocab = False
    model.bf16 = True
    model.fp16 = False
    model.params_dtype = torch.bfloat16
    model.pipeline_dtype = torch.bfloat16

    # Parallelism: no tensor or pipeline parallelism; experts over EP, the sequence over CP.
    model.tensor_model_parallel_size = 1
    model.pipeline_model_parallel_size = 1
    model.virtual_pipeline_model_parallel_size = None
    model.context_parallel_size = context_parallel_size
    model.expert_model_parallel_size = expert_model_parallel_size
    model.expert_tensor_parallel_size = 1
    model.sequence_parallel = False
    model.seq_length = seq_length

    # Kernels: the cuDNN DSA backend, no fused kernel besides the grouped expert GEMM and the
    # reference's Triton
    # kernels (SiTU-GLU, multimax, context-parallel RoPE).
    model.ernie_fused_ops = True
    # Transformer Engine's RMSNorm; model.ernie_reference_rmsnorm=true switches to the reference's
    # eager arithmetic.
    model.ernie_reference_rmsnorm = False
    model.attention_backend = AttnBackend.local
    model.dsa_kernel_backend = "cudnn"
    model.apply_rope_fusion = False
    model.masked_softmax_fusion = False
    model.bias_activation_fusion = False
    model.bias_dropout_fusion = False
    model.gradient_accumulation_fusion = False
    model.persist_layer_norm = False
    model.cross_entropy_loss_fusion = False
    model.use_fused_mhc = False
    model.cuda_graph_impl = "none"

    # MoE: all-to-all dispatch, fp32 router, no capacity, no auxiliary loss; the z loss is tracked
    # at 0.
    model.moe_token_dispatcher_type = "alltoall"
    model.moe_grouped_gemm = True
    model.moe_permute_fusion = False
    model.moe_router_fusion = False
    model.moe_router_aux_loss_fusion = False
    model.moe_router_dtype = "fp32"
    model.moe_expert_capacity_factor = None
    model.moe_pad_expert_input_to_capacity = False
    model.moe_aux_loss_coeff = 0.0
    model.moe_z_loss_coeff = 0.0
    model.moe_router_bias_update_rate = 1e-4
    model.moe_router_skip_muon = True
    model.moe_shared_expert_overlap = False

    # Losses: per-row LM and MTP losses, MTP at 0.1, the sparse indexer KL at 0.01.
    model.ernie_per_row_loss = True
    model.calculate_per_token_loss = False
    model.mtp_loss_scaling_factor = 0.1
    model.dsa_indexer_loss_coeff = 0.01
    model.dsa_indexer_use_sparse_loss = True

    # Activations: recompute every layer.
    model.recompute_granularity = "full"
    model.recompute_method = "uniform"
    model.recompute_num_layers = 1

    # Muon (layer-wise distributed) for the matrices; AdamW for the embedding, the output layer,
    # the router matrices,
    # the compressors' APE and 1-D tensors.
    optimizer = OptimizerConfig(
        optimizer="muon",
        use_layer_wise_distributed_optimizer=True,
        layer_wise_param_layout="compact",
        bf16=True,
        params_dtype=torch.bfloat16,
        muon_momentum=0.95,
        muon_nesterov=True,
        muon_scale_mode="spectral",
        muon_fp32_matmul_prec="medium",
        muon_num_ns_steps=5,
        muon_tp_mode="blockwise",
        muon_extra_scale_factor=0.2,
        muon_scalar_optimizer="adam",
        muon_coefficient_type="quintic",
        # Preserve the model's row-block layout, including tall gate and up blocks.
        muon_split_qkv=True,
        muon_split_qkv_per_head=False,
        muon_split_mla_qkv=False,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        decoupled_weight_decay=True,
        apply_wd_to_qk_layernorm=False,
        weight_decay=0.1,
        lr=2e-5,
        min_lr=2e-6,
        clip_grad=1.0,
    )
    scheduler = SchedulerConfig(
        lr_warmup_iters=lr_warmup_iters,
        lr_decay_iters=train_iters,
        lr_decay_style="cosine",
        override_opt_param_scheduler=True,
    )
    ddp = DistributedDataParallelConfig(
        check_for_nan_in_grad=True,
        grad_reduce_in_fp32=True,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
        average_in_collective=False,
    )
    if context_parallel_size > 1:
        model.attention_cp_layout = model.cp_partition_mode = "contiguous"
    data = Ernie55DataConfig(
        ernie55=Ernie55SFTDatasetConfig(
            seq_length=seq_length,
            pad_token_id=hf_config.pad_token_id,
            vocab_size=hf_config.vocab_size,
            truncation="split",
            pad_to_multiple_of=2 * context_parallel_size,
            mock_document_lengths=(seq_length,),
            mock_prompt_fraction=0.25,
            mock_token_range=(1, min(_SYNTHETIC_TOKEN_RANGE[1], hf_config.vocab_size)),
            seed=42,
        ),
        dataloader=DataloaderConfig(
            dataloader_type="single", num_workers=0, persistent_workers=False
        ),
    )
    return PretrainConfigContainer(
        model=model,
        train=TrainingConfig(
            train_iters=train_iters, global_batch_size=global_batch_size, micro_batch_size=1
        ),
        data=data,
        optimizer=optimizer,
        scheduler=scheduler,
        ddp=ddp,
        tokenizer=TokenizerConfig(
            tokenizer_type="NullTokenizer", vocab_size=model.vocab_size, pad_vocab_size=False
        ),
        rng=RNGConfig(seed=42),
        validation=ValidationConfig(eval_iters=0),
        logger=LoggerConfig(log_interval=1),
        checkpoint=CheckpointConfig(
            save_interval=train_iters,
            save_optim=False,
            save_rng=False,
            finetune=True,
            # A mistyped weight directory must not start fine-tuning from random parameters.
            exit_on_missing_checkpoint=True,
        ),
    )


def ernie55_sft_64gpu_gb300_bf16_config(*, hf_path: str | None = None) -> PretrainConfigContainer:
    """Build the CP64 EP64 SFT recipe with 256K-token rows and native distributed Muon."""
    hf_config, _ = _ernie55_hf_config(hf_path)
    return _ernie55_common_config(
        hf_config,
        seq_length=_PRODUCTION_SEQ_LENGTH,
        context_parallel_size=64,
        expert_model_parallel_size=64,
        train_iters=2065,
        lr_warmup_iters=103,
        global_batch_size=2,
    )


def ernie55_sft_64gpu_gb200_bf16_config(*, hf_path: str | None = None) -> PretrainConfigContainer:
    """Use CP8 EP64 and pack 16K-token rows to distribute optimizer state across DP8."""
    hf_config, _ = _ernie55_hf_config(hf_path)
    cfg = _ernie55_common_config(
        hf_config,
        seq_length=16384,
        context_parallel_size=8,
        expert_model_parallel_size=64,
        train_iters=2065,
        lr_warmup_iters=103,
        global_batch_size=32,
    )
    cfg.data.ernie55.pack = True
    cfg.dist.distributed_backend = "cpu:gloo,cuda:nccl"
    return cfg


def ernie55_sft_128gpu_h100_bf16_config(*, hf_path: str | None = None) -> PretrainConfigContainer:
    """Use PP8 EP16 and exchange the FP32 residual streams between stages."""
    hf_config, _ = _ernie55_hf_config(hf_path)
    cfg = _ernie55_common_config(
        hf_config,
        seq_length=4096,
        context_parallel_size=1,
        expert_model_parallel_size=16,
        train_iters=8260,
        lr_warmup_iters=412,
        global_batch_size=32,
    )
    cfg.model.pipeline_model_parallel_size = 8
    cfg.model.pipeline_dtype = torch.float32
    cfg.data.ernie55.pack = True
    return cfg


def ernie55_pretrain_256k_64gpu_gb300_bf16_config(
    *, hf_path: str | None = None
) -> PretrainConfigContainer:
    """Benchmark one 256K-token THD row per replica with eager BF16 MoK + MoonEP on 64 GB300
    GPUs.

    The input file contains one tokenized document per JSONL line. The default packing limit
    accommodates twelve documents per row, each padded to a multiple of 32 tokens. Set
    ``checkpoint.pretrained_checkpoint`` to the distributed checkpoint converted from the same
    release as ``ERNIE55_HF_PATH``. Invoke in pretraining mode with ``ernie55_step``.
    """
    cfg = ernie55_sft_64gpu_gb300_bf16_config(hf_path=hf_path)
    cfg.checkpoint.finetune = False
    cfg.checkpoint.exit_on_missing_checkpoint = False
    model = cfg.model
    model.context_parallel_size = 16
    model.attention_cp_layout = model.cp_partition_mode = "zigzag"
    model.max_seqlen_per_dp_cp_rank = 16_384
    model.thd_max_packed_sequences = 12
    model.moe_token_dispatcher_type = "flex"
    model.moe_flex_dispatcher_backend = "hybridep"
    model.moe_megakernel_backend = "mok"
    model.moe_megakernel_backend_config = {
        "macrobatch_size": 16_384,
        "schedule_capacity_multiplier": 0.5,
    }
    model.moe_virtual_expert_load_balance = True
    model.moe_use_grouped_tensor = False
    model.moe_router_force_load_balancing = False
    model.ernie_router_force_balance = False
    model.ernie_fused_mhc = True
    model.ernie_vha_batched_mix = True
    model.ernie_muon_ns_batch_size = 32
    model.gradient_accumulation_fusion = True
    model.use_te_rng_tracker = True
    model.cuda_graph_impl = "none"
    model.fine_grained_activation_offloading = False
    model.offload_modules = []
    model.recompute_granularity = "full"
    model.recompute_method = "uniform"
    model.recompute_num_layers = 2
    model.recompute_modules = []
    model.ernie_chunked_head_rows = 4096
    model.ernie_chunked_head_backend = "cuda"
    model.ernie_head_save_projection = True
    cfg.rng.te_rng_tracker = True
    cfg.train.global_batch_size = 32
    cfg.train.train_iters = 12
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 50
    cfg.data.ernie55.pack = True
    cfg.data.ernie55.pad_to_multiple_of = 32
    cfg.data.dataloader.num_workers = 2
    cfg.data.dataloader.persistent_workers = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.bucket_size = 1_000_000_000
    cfg.optimizer.lr = cfg.optimizer.min_lr = 1e-5
    cfg.scheduler.lr_warmup_iters = 5
    cfg.scheduler.lr_decay_iters = 12
    cfg.scheduler.lr_decay_style = "constant"
    cfg.profiling.use_nsys_profiler = False
    cfg.profiling.nvtx_ranges = False
    cfg.checkpoint.save_interval = None
    cfg.logger.log_throughput = True
    cfg.logger.log_device_memory_used = True
    return cfg
