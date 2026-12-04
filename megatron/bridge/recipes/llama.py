# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# The *_h100_* recipes are adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0. Source:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/llama/h100/llama3.py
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

"""Llama 3 pretraining using MLM config types and MLM's training loop.

The architecture and training settings follow Bridge's Llama 3 8B BF16 recipe
(eea53e431a8b0b4e9c4f47a76784c6f3200c9a1f). No Bridge package is required.
This recipe keeps Llama 3's 128256-token architecture vocabulary. Mock data and
a NullTokenizer support from-scratch training without downloading weights.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

The ``*_h100_*`` recipes follow the Megatron Bridge H100 recipes of the same
name. Their architectures are written out as ``LlamaBridge`` converts the
Llama 3, 3.1 and 3.2 Hugging Face configs, so building a recipe downloads
nothing, and they keep the 128256-token vocabulary as well.

Native configs carry no process environment. Bridge launches the H100 recipes
with the variables below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

import copy

import torch
import torch.nn.functional as F

from megatron.bridge.models.transformer_config import TransformerConfig
from megatron.bridge.recipes.common import _pretrain_common
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import (
    CheckpointConfig,
    DataConfig,
    DataloaderConfig,
    LoggerConfig,
    PretrainConfigContainer,
    SchedulerConfig,
    TokenizerConfig,
    TrainingConfig,
    ValidationConfig,
)
from megatron.training.models.gpt import GPTModelConfig


def llama3_8b_pretrain_config() -> PretrainConfigContainer:
    """Return the Llama 3 8B mock pretraining recipe as native MLM configuration."""
    transformer = TransformerConfig(
        num_layers=32,
        hidden_size=4096,
        ffn_hidden_size=14336,
        num_attention_heads=32,
        num_query_groups=8,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
        tensor_model_parallel_size=2,
        sequence_parallel=True,
        max_seq_length_per_sample=8192,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    return PretrainConfigContainer(
        model=GPTModelConfig(
            transformer=transformer,
            vocab_size=128256,
            seq_length=8192,
            position_embedding_type="rope",
            rotary_base=500000,
            share_embeddings_and_output_weights=False,
        ),
        train=TrainingConfig(
            train_iters=1168251,
            global_batch_size=512,
            micro_batch_size=1,
            manual_gc=True,
            manual_gc_interval=100,
        ),
        validation=ValidationConfig(eval_interval=2000, eval_iters=32),
        optimizer=OptimizerConfig(
            optimizer="adam",
            lr=3e-4,
            min_lr=3e-5,
            adam_beta1=0.9,
            adam_beta2=0.95,
            weight_decay=0.033,
            clip_grad=1.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=True,
            overlap_param_gather=True,
        ),
        scheduler=SchedulerConfig(lr_decay_style="cosine", lr_warmup_iters=2000),
        ddp=DistributedDataParallelConfig(
            use_distributed_optimizer=True,
            overlap_grad_reduce=True,
            overlap_param_gather=True,
            grad_reduce_in_fp32=True,
            average_in_collective=True,
            check_for_nan_in_grad=True,
        ),
        data=DataConfig(
            dataset=GPTDatasetConfig(
                random_seed=1234,
                sequence_length=8192,
                split="9999,8,2",
                reset_position_ids=False,
                reset_attention_mask=False,
                eod_mask_loss=False,
                create_attention_mask=False,
            ),
            dataset_type=MockGPTDataset,
            dataloader=DataloaderConfig(num_workers=8),
        ),
        tokenizer=TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=128256),
        logger=LoggerConfig(log_interval=10, log_throughput=True),
        checkpoint=CheckpointConfig(save_interval=500, ckpt_format="torch_dist"),
    )


# Bridge's userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset: Transformer Engine
# userbuffers settings for each tensor-parallel GEMM, passed to Transformer Engine as a dict.
# Recipes copy it.
_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192 = {
    "qkv_dgrad": {"method": "bulk", "num_sm": 4, "cga_size": 2, "set_sm_margin": False},
    "qkv_wgrad": {"method": "bulk", "num_sm": 24, "cga_size": 2, "set_sm_margin": False},
    "fc1_dgrad": {"method": "bulk", "num_sm": 2, "cga_size": 2, "set_sm_margin": False},
    "fc1_wgrad": {"method": "bulk", "num_sm": 4, "cga_size": 2, "set_sm_margin": False},
    "qkv_fprop": {
        "method": "ring_exchange",
        "num_sm": 1,
        "cga_size": 1,
        "set_sm_margin": False,
        "aggregate": False,
        "atomic_gemm": False,
        "fp8_buf": False,
    },
    "proj_dgrad": {
        "method": "ring_exchange",
        "num_sm": 1,
        "cga_size": 1,
        "set_sm_margin": False,
        "aggregate": False,
        "atomic_gemm": False,
        "fp8_buf": False,
    },
    "fc1_fprop": {
        "method": "ring_exchange",
        "num_sm": 1,
        "cga_size": 1,
        "set_sm_margin": False,
        "aggregate": False,
        "atomic_gemm": False,
        "fp8_buf": False,
    },
    "fc2_dgrad": {
        "method": "ring_exchange",
        "num_sm": 1,
        "cga_size": 1,
        "set_sm_margin": False,
        "aggregate": False,
        "atomic_gemm": False,
        "fp8_buf": False,
    },
    "proj_fprop": {
        "method": "pipeline",
        "num_sm": 24,
        "cga_size": 2,
        "num_splits": 4,
        "set_sm_margin": True,
        "atomic_gemm": False,
        "fp8_buf": False,
    },
    "fc2_fprop": {
        "method": "pipeline",
        "num_sm": 16,
        "cga_size": 2,
        "num_splits": 4,
        "set_sm_margin": True,
        "atomic_gemm": False,
        "fp8_buf": False,
    },
}

# Bridge's userbuffers_bf16_h100_h16384_tp8_cp2_mbs1_seqlen8192 preset: Transformer Engine
# userbuffers settings for each tensor-parallel GEMM, passed to Transformer Engine as a dict.
# Recipes copy it.
_USERBUFFERS_BF16_H100_H16384_TP8_CP2_MBS1_SEQLEN8192 = {
    "qkv_dgrad": {"method": "bulk", "num_sm": 2, "cga_size": 2, "set_sm_margin": False},
    "qkv_wgrad": {"method": "bulk", "num_sm": 24, "cga_size": 2, "set_sm_margin": False},
    "fc1_dgrad": {"method": "bulk", "num_sm": 2, "cga_size": 2, "set_sm_margin": False},
    "fc1_wgrad": {"method": "bulk", "num_sm": 2, "cga_size": 2, "set_sm_margin": False},
    "qkv_fprop": {
        "method": "ring_exchange",
        "num_sm": 1,
        "cga_size": 1,
        "set_sm_margin": False,
        "aggregate": False,
        "atomic_gemm": False,
        "fp8_buf": False,
    },
    "proj_dgrad": {
        "method": "ring_exchange",
        "num_sm": 1,
        "cga_size": 1,
        "set_sm_margin": False,
        "aggregate": False,
        "atomic_gemm": False,
        "fp8_buf": False,
    },
    "fc1_fprop": {
        "method": "ring_exchange",
        "num_sm": 1,
        "cga_size": 1,
        "set_sm_margin": False,
        "aggregate": False,
        "atomic_gemm": False,
        "fp8_buf": False,
    },
    "fc2_dgrad": {
        "method": "ring_exchange",
        "num_sm": 1,
        "cga_size": 1,
        "set_sm_margin": False,
        "aggregate": False,
        "atomic_gemm": False,
        "fp8_buf": False,
    },
    "proj_fprop": {
        "method": "pipeline",
        "num_sm": 24,
        "cga_size": 2,
        "num_splits": 4,
        "set_sm_margin": True,
        "atomic_gemm": False,
        "fp8_buf": False,
    },
    "fc2_fprop": {
        "method": "pipeline",
        "num_sm": 8,
        "cga_size": 2,
        "num_splits": 4,
        "set_sm_margin": True,
        "atomic_gemm": False,
        "fp8_buf": False,
    },
}


# =============================================================================
# Llama 3.2 Pretrain Configs
# =============================================================================


def llama32_1b_pretrain_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.2 1B.

    Recommended parallelism: TP=1, PP=1, CP=1.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3.2 1B as LlamaBridge converts meta-llama/Llama-3.2-1B
    # (revision 4e20de362430cd3b72f300e6b0f18e50e7166e08).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=16,
            hidden_size=2048,
            ffn_hidden_size=8192,
            num_attention_heads=32,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        # Llama 3 RoPE frequency scaling (factor 32, low/high frequency factors 1 and 4,
        # original context 8192)
        rope_scaling=True,
        rope_scaling_factor=32.0,
        share_embeddings_and_output_weights=True,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 8192

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.seq_length = 8192

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    return cfg


def llama32_3b_pretrain_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.2 3B.

    Recommended parallelism: TP=1, PP=1, CP=1.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3.2 3B as LlamaBridge converts meta-llama/Llama-3.2-3B
    # (revision 13afe5124825b4f3751f836b40dafda64c1ed062).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=28,
            hidden_size=3072,
            ffn_hidden_size=8192,
            num_attention_heads=24,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        # Llama 3 RoPE frequency scaling (factor 32, low/high frequency factors 1 and 4,
        # original context 8192)
        rope_scaling=True,
        rope_scaling_factor=32.0,
        share_embeddings_and_output_weights=True,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 8192

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.seq_length = 8192

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    return cfg


# =============================================================================
# Llama 3 8B Pretrain Configs
# =============================================================================


def llama3_8b_pretrain_2gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 8B.

    Recommended parallelism: TP=1, PP=1, CP=2.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3 8B as LlamaBridge converts meta-llama/Meta-Llama-3-8B
    # (revision 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=32,
            hidden_size=4096,
            ffn_hidden_size=14336,
            num_attention_heads=32,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 8192

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 2
    cfg.model.sequence_parallel = False
    cfg.model.seq_length = 8192

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    return cfg


def llama3_8b_pretrain_16gpu_h100_bf16_16k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 8B 16K.

    Recommended parallelism: TP=4, PP=2, CP=2, SP=True.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3 8B as LlamaBridge converts meta-llama/Meta-Llama-3-8B
    # (revision 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=32,
            hidden_size=4096,
            ffn_hidden_size=14336,
            num_attention_heads=32,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 16384

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_size = 2
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 2
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 16384
    # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
    cfg.model.deallocate_pipeline_outputs = True

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    return cfg


def llama3_8b_pretrain_32gpu_h100_bf16_64k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 8B 64K.

    Recommended parallelism: TP=4, PP=2, CP=4, SP=True.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3 8B as LlamaBridge converts meta-llama/Meta-Llama-3-8B
    # (revision 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=32,
            hidden_size=4096,
            ffn_hidden_size=14336,
            num_attention_heads=32,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 65536

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_size = 2
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 4
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 65536
    # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
    cfg.model.deallocate_pipeline_outputs = True

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    return cfg


def llama3_8b_pretrain_64gpu_h100_bf16_128k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 8B 128K.

    Recommended parallelism: TP=4, PP=2, CP=8, SP=True.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3 8B as LlamaBridge converts meta-llama/Meta-Llama-3-8B
    # (revision 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=32,
            hidden_size=4096,
            ffn_hidden_size=14336,
            num_attention_heads=32,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 131072

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_size = 2
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 8
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 131072
    # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
    cfg.model.deallocate_pipeline_outputs = True

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    return cfg


def llama3_8b_pretrain_2gpu_h100_fp8cs_config() -> PretrainConfigContainer:
    """Return a FP8 current-scaling pre-training config for Llama 3 8B on H100.

    Recommended parallelism: TP=1, PP=1, CP=2.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3 8B as LlamaBridge converts meta-llama/Meta-Llama-3-8B
    # (revision 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=32,
            hidden_size=4096,
            ffn_hidden_size=14336,
            num_attention_heads=32,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 8192

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 2
    cfg.model.sequence_parallel = False
    cfg.model.seq_length = 8192

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 768
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 with FP8 per-tensor current scaling, as Bridge's
    # "bf16_with_fp8_current_scaling_mixed": the first and last layers stay in BF16, and
    # parameters are gathered in FP8 (finalization copies ddp.fp8_param_gather to the model).
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.model.fp8 = "hybrid"
    cfg.model.fp8_recipe = "tensorwise"
    cfg.model.first_last_layers_bf16 = True
    cfg.model.num_layers_at_start_in_bf16 = 1
    cfg.model.num_layers_at_end_in_bf16 = 1
    cfg.ddp.fp8_param_gather = True

    # Low precision specific optimizer params
    cfg.optimizer.lr = 6e-4
    cfg.optimizer.min_lr = 6e-6
    cfg.optimizer.adam_eps = 1e-8
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    return cfg


# =============================================================================
# Llama 3 70B Pretrain Configs
# =============================================================================


def llama3_70b_pretrain_32gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 70B.

    Recommended parallelism: TP=4, PP=4, VPP=5, CP=2, SP=True with CommOverlap.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3 70B as LlamaBridge converts meta-llama/Meta-Llama-3-70B
    # (revision c82494877ce7f6d7d317c56ec081328e382c72fe).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=80,
            hidden_size=8192,
            ffn_hidden_size=28672,
            num_attention_heads=64,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 8192

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = 5
    cfg.model.context_parallel_size = 2
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 8192
    # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
    cfg.model.deallocate_pipeline_outputs = True

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP. Bridge's communication-overlap setup turns
    # data-parallel overlap off at this recipe's data-parallel size of 1.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    # Communication overlap for 70B: tensor-parallel overlap with Bridge's
    # userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset. Pipeline sends and receives
    # overlap with compute across the interleaved stages.
    cfg.model.tp_comm_overlap = True
    cfg.model.tp_comm_overlap_cfg = copy.deepcopy(_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192)
    cfg.model.overlap_p2p_comm = True
    cfg.model.batch_p2p_comm = False

    return cfg


def llama3_70b_pretrain_32gpu_h100_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return a deterministic pre-training config for Llama 3 70B.

    Wraps :func:`llama3_70b_pretrain_32gpu_h100_bf16_config` with Bridge's determinism
    overrides. MLM's runtime sets the matching environment (NCCL_ALGO=Ring,
    CUBLAS_WORKSPACE_CONFIG=:4096:8, NVTE_ALLOW_NONDETERMINISTIC_ALGO=0) when
    deterministic_mode is on.
    """
    cfg = llama3_70b_pretrain_32gpu_h100_bf16_config()

    # Deterministic mode: no fused cross-entropy, and no tensor-parallel communication overlap,
    # whose NCCL collectives are not deterministic.
    cfg.model.deterministic_mode = True
    cfg.model.cross_entropy_loss_fusion = False
    cfg.model.tp_comm_overlap = False

    return cfg


def llama3_70b_pretrain_32gpu_h100_bf16_16k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 70B 16K.

    Recommended parallelism: TP=8, PP=2, CP=2, SP=True with CommOverlap.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3 70B as LlamaBridge converts meta-llama/Meta-Llama-3-70B
    # (revision c82494877ce7f6d7d317c56ec081328e382c72fe).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=80,
            hidden_size=8192,
            ffn_hidden_size=28672,
            num_attention_heads=64,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 16384

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 8
    cfg.model.pipeline_model_parallel_size = 2
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 2
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 16384
    # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
    cfg.model.deallocate_pipeline_outputs = True

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP. Bridge's communication-overlap setup turns
    # data-parallel overlap off at this recipe's data-parallel size of 1.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    # Communication overlap for 70B: tensor-parallel overlap with Bridge's
    # userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset. Pipeline sends and receives
    # are batched: there are no interleaved stages to overlap them with.
    cfg.model.tp_comm_overlap = True
    cfg.model.tp_comm_overlap_cfg = copy.deepcopy(_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192)
    cfg.model.overlap_p2p_comm = False
    cfg.model.batch_p2p_comm = True

    return cfg


def llama3_70b_pretrain_256gpu_h100_bf16_64k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 70B 64K.

    Recommended parallelism: TP=8, PP=4, CP=8, SP=True with CommOverlap.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3 70B as LlamaBridge converts meta-llama/Meta-Llama-3-70B
    # (revision c82494877ce7f6d7d317c56ec081328e382c72fe).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=80,
            hidden_size=8192,
            ffn_hidden_size=28672,
            num_attention_heads=64,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 65536

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 8
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 8
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 65536
    # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
    cfg.model.deallocate_pipeline_outputs = True

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP. Bridge's communication-overlap setup turns
    # data-parallel overlap off at this recipe's data-parallel size of 1.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    # Communication overlap for 70B: tensor-parallel overlap with Bridge's
    # userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset. Pipeline sends and receives
    # are batched: there are no interleaved stages to overlap them with.
    cfg.model.tp_comm_overlap = True
    cfg.model.tp_comm_overlap_cfg = copy.deepcopy(_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192)
    cfg.model.overlap_p2p_comm = False
    cfg.model.batch_p2p_comm = True

    return cfg


# =============================================================================
# Llama 3.1 Pretrain Configs
# =============================================================================


def llama31_8b_pretrain_2gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.1 8B.

    Recommended parallelism: TP=1, PP=1, CP=2.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3.1 8B as LlamaBridge converts meta-llama/Llama-3.1-8B
    # (revision d04e592bb4f6aa9cfee91e2e20afa771667e1d4b).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=32,
            hidden_size=4096,
            ffn_hidden_size=14336,
            num_attention_heads=32,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        # Llama 3 RoPE frequency scaling (factor 8, low/high frequency factors 1 and 4,
        # original context 8192)
        rope_scaling=True,
        rope_scaling_factor=8.0,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 8192

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 2
    cfg.model.sequence_parallel = False
    cfg.model.seq_length = 8192

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    return cfg


def llama31_70b_pretrain_32gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.1 70B.

    Recommended parallelism: TP=4, PP=4, VPP=5, CP=2, SP=True with CommOverlap, seq=128K.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3.1 70B as LlamaBridge converts meta-llama/Llama-3.1-70B
    # (revision 349b2ddb53ce8f2849a6c168a81980ab25258dac).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=80,
            hidden_size=8192,
            ffn_hidden_size=28672,
            num_attention_heads=64,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        # Llama 3 RoPE frequency scaling (factor 8, low/high frequency factors 1 and 4,
        # original context 8192)
        rope_scaling=True,
        rope_scaling_factor=8.0,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 131072

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = 5
    cfg.model.context_parallel_size = 2
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 131072
    # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
    cfg.model.deallocate_pipeline_outputs = True

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP. Bridge's communication-overlap setup turns
    # data-parallel overlap off at this recipe's data-parallel size of 1.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    # Communication overlap for 70B: tensor-parallel overlap with Bridge's
    # userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset. Pipeline sends and receives
    # overlap with compute across the interleaved stages.
    cfg.model.tp_comm_overlap = True
    cfg.model.tp_comm_overlap_cfg = copy.deepcopy(_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192)
    cfg.model.overlap_p2p_comm = True
    cfg.model.batch_p2p_comm = False

    return cfg


def llama31_405b_pretrain_256gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.1 405B.

    Recommended parallelism: TP=8, PP=8, VPP=2, CP=4, SP=True with CommOverlap, seq=128K.
    """
    cfg = _pretrain_common()

    # Model config: Llama 3.1 405B as LlamaBridge converts meta-llama/Llama-3.1-405B
    # (revision b906e4dc842aa489c962f9db26554dcfdde901fe).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=126,
            hidden_size=16384,
            ffn_hidden_size=53248,
            num_attention_heads=128,
            num_query_groups=8,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=True,
        ),
        vocab_size=128256,
        position_embedding_type="rope",
        rotary_base=500000,
        # Llama 3 RoPE frequency scaling (factor 8, low/high frequency factors 1 and 4,
        # original context 8192)
        rope_scaling=True,
        rope_scaling_factor=8.0,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataset.sequence_length = 131072

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 8
    cfg.model.pipeline_model_parallel_size = 8
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = 2
    cfg.model.context_parallel_size = 4
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 131072
    # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
    cfg.model.deallocate_pipeline_outputs = True

    # Large model specific pipeline split configurations
    cfg.model.account_for_embedding_in_pipeline_split = True
    cfg.model.account_for_loss_in_pipeline_split = True

    # Training config
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # Logger config
    cfg.logger.log_timers_to_tensorboard = True

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Checkpoint config
    cfg.checkpoint.save_interval = 500
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override them, set
    # them here. Ex: cfg.checkpoint.save = "path/to/save"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP. Bridge's communication-overlap setup turns
    # data-parallel overlap off at this recipe's data-parallel size of 1.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    # Communication overlap for 405B: tensor-parallel overlap with Bridge's
    # userbuffers_bf16_h100_h16384_tp8_cp2_mbs1_seqlen8192 preset. Pipeline sends and receives
    # overlap with compute across the interleaved stages.
    cfg.model.tp_comm_overlap = True
    cfg.model.tp_comm_overlap_cfg = copy.deepcopy(
        _USERBUFFERS_BF16_H100_H16384_TP8_CP2_MBS1_SEQLEN8192
    )
    cfg.model.overlap_p2p_comm = True
    cfg.model.batch_p2p_comm = False

    return cfg


def llama31_405b_pretrain_256gpu_h100_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return a deterministic pre-training config for Llama 3.1 405B.

    Wraps :func:`llama31_405b_pretrain_256gpu_h100_bf16_config` with Bridge's determinism
    overrides. MLM's runtime sets the matching environment (NCCL_ALGO=Ring,
    CUBLAS_WORKSPACE_CONFIG=:4096:8, NVTE_ALLOW_NONDETERMINISTIC_ALGO=0) when
    deterministic_mode is on.
    """
    cfg = llama31_405b_pretrain_256gpu_h100_bf16_config()

    # Deterministic mode: no fused cross-entropy, and no tensor-parallel communication overlap,
    # whose NCCL collectives are not deterministic.
    cfg.model.deterministic_mode = True
    cfg.model.cross_entropy_loss_fusion = False
    cfg.model.tp_comm_overlap = False

    return cfg
