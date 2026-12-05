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

The ``*_h100_*`` recipes follow the Bridge H100 Llama recipes of the same name
(98c436ee3a9a484643e40cc6814dcd1e531073ef). Their architectures are written out
as ``LlamaBridge`` converts the Llama 3, 3.1 and 3.2 Hugging Face configs, so
building a recipe downloads nothing, and they keep the 128256-token vocabulary
as well.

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
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.training.config import PretrainConfigContainer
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
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=8192,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.scheduler.lr_wsd_decay_style = "exponential"
    cfg.scheduler.override_opt_param_scheduler = False
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.overlap_param_gather = True
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset_type = MockGPTDataset
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataloader.dataloader_type = None
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    cfg.logger.log_throughput = True
    # Keep this recipe's existing opt-in logging/checkpoint paths, not the common defaults.
    cfg.logger.tensorboard_dir = None
    cfg.logger.log_timers_to_tensorboard = False
    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    return cfg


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


def llama32_1b_pretrain_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.2 1B.

    Recommended parallelism: TP=1, PP=1, CP=1.
    """
    # Llama 3.2 1B as LlamaBridge converts meta-llama/Llama-3.2-1B
    # (revision 4e20de362430cd3b72f300e6b0f18e50e7166e08).
    transformer = TransformerConfig(
        num_layers=16,
        hidden_size=2048,
        ffn_hidden_size=8192,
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
        pipeline_dtype=torch.bfloat16,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=8192,
        position_embedding_type="rope",
        rotary_base=500000,
        # Llama 3 RoPE frequency scaling: factor 32, low/high frequency factors 1 and 4,
        # original context 8192.
        rope_scaling=True,
        rope_scaling_factor=32.0,
        share_embeddings_and_output_weights=True,
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama32_3b_pretrain_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.2 3B.

    Recommended parallelism: TP=1, PP=1, CP=1.
    """
    # Llama 3.2 3B as LlamaBridge converts meta-llama/Llama-3.2-3B
    # (revision 13afe5124825b4f3751f836b40dafda64c1ed062).
    transformer = TransformerConfig(
        num_layers=28,
        hidden_size=3072,
        ffn_hidden_size=8192,
        num_attention_heads=24,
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
        pipeline_dtype=torch.bfloat16,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=8192,
        position_embedding_type="rope",
        rotary_base=500000,
        # Llama 3 RoPE frequency scaling: factor 32, low/high frequency factors 1 and 4,
        # original context 8192.
        rope_scaling=True,
        rope_scaling_factor=32.0,
        share_embeddings_and_output_weights=True,
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama3_8b_pretrain_2gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 8B.

    Recommended parallelism: TP=1, PP=1, CP=2.
    """
    # Llama 3 8B as LlamaBridge converts meta-llama/Meta-Llama-3-8B
    # (revision 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920).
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
        pipeline_dtype=torch.bfloat16,
        context_parallel_size=2,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=8192,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama3_8b_pretrain_16gpu_h100_bf16_16k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 8B 16K.

    Recommended parallelism: TP=4, PP=2, CP=2, SP=True.
    """
    # Llama 3 8B as LlamaBridge converts meta-llama/Meta-Llama-3-8B
    # (revision 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920).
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
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=4,
        pipeline_model_parallel_size=2,
        context_parallel_size=2,
        sequence_parallel=True,
        # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
        deallocate_pipeline_outputs=True,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=16384,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.data.dataset.sequence_length = 16384
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama3_8b_pretrain_32gpu_h100_bf16_64k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 8B 64K.

    Recommended parallelism: TP=4, PP=2, CP=4, SP=True.
    """
    # Llama 3 8B as LlamaBridge converts meta-llama/Meta-Llama-3-8B
    # (revision 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920).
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
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=4,
        pipeline_model_parallel_size=2,
        context_parallel_size=4,
        sequence_parallel=True,
        # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
        deallocate_pipeline_outputs=True,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=65536,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.data.dataset.sequence_length = 65536
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama3_8b_pretrain_64gpu_h100_bf16_128k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 8B 128K.

    Recommended parallelism: TP=4, PP=2, CP=8, SP=True.
    """
    # Llama 3 8B as LlamaBridge converts meta-llama/Meta-Llama-3-8B
    # (revision 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920).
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
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=4,
        pipeline_model_parallel_size=2,
        context_parallel_size=8,
        sequence_parallel=True,
        # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
        deallocate_pipeline_outputs=True,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=131072,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.data.dataset.sequence_length = 131072
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama3_8b_pretrain_2gpu_h100_fp8cs_config() -> PretrainConfigContainer:
    """Return a FP8 current-scaling pre-training config for Llama 3 8B on H100.

    Recommended parallelism: TP=1, PP=1, CP=2.
    """
    # Llama 3 8B as LlamaBridge converts meta-llama/Meta-Llama-3-8B
    # (revision 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920).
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
        pipeline_dtype=torch.bfloat16,
        # Bridge's bf16_with_fp8_current_scaling_mixed: FP8 per-tensor current scaling with the
        # first and last layers in BF16, and parameters gathered in FP8 (ddp.fp8_param_gather).
        fp8="hybrid",
        fp8_recipe="tensorwise",
        first_last_layers_bf16=True,
        context_parallel_size=2,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=8192,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 768
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.lr = 6e-4
    cfg.optimizer.min_lr = 6e-6
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.fp8_param_gather = True
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama3_70b_pretrain_32gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 70B.

    Recommended parallelism: TP=4, PP=4, VPP=5, CP=2, SP=True with CommOverlap.
    """
    # Llama 3 70B as LlamaBridge converts meta-llama/Meta-Llama-3-70B
    # (revision c82494877ce7f6d7d317c56ec081328e382c72fe).
    transformer = TransformerConfig(
        num_layers=80,
        hidden_size=8192,
        ffn_hidden_size=28672,
        num_attention_heads=64,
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
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=4,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=5,
        context_parallel_size=2,
        sequence_parallel=True,
        # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
        deallocate_pipeline_outputs=True,
        # Bridge's communication-overlap settings at this layout: tensor-parallel overlap, and
        # pipeline sends and receives overlapped with compute across the interleaved stages.
        tp_comm_overlap=True,
        overlap_p2p_comm=True,
        batch_p2p_comm=False,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=8192,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
        # Bridge's userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset.
        tp_comm_overlap_cfg=copy.deepcopy(_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192),
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    # Bridge turns data-parallel overlap off at this layout's data-parallel size of 1.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.overlap_grad_reduce = False
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama3_70b_pretrain_32gpu_h100_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return a deterministic pre-training config for Llama 3 70B.

    Wraps :func:`llama3_70b_pretrain_32gpu_h100_bf16_config` with Bridge's determinism
    overrides. MLM's runtime sets the matching environment (NCCL_ALGO=Ring,
    CUBLAS_WORKSPACE_CONFIG=:4096:8, NVTE_ALLOW_NONDETERMINISTIC_ALGO=0) when
    deterministic_mode is on.
    """
    cfg = llama3_70b_pretrain_32gpu_h100_bf16_config()
    # No fused cross-entropy, and no tensor-parallel communication overlap, whose NCCL
    # collectives are not deterministic.
    cfg.model.deterministic_mode = True
    cfg.model.cross_entropy_loss_fusion = False
    cfg.model.tp_comm_overlap = False
    return cfg


def llama3_70b_pretrain_32gpu_h100_bf16_16k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 70B 16K.

    Recommended parallelism: TP=8, PP=2, CP=2, SP=True with CommOverlap.
    """
    # Llama 3 70B as LlamaBridge converts meta-llama/Meta-Llama-3-70B
    # (revision c82494877ce7f6d7d317c56ec081328e382c72fe).
    transformer = TransformerConfig(
        num_layers=80,
        hidden_size=8192,
        ffn_hidden_size=28672,
        num_attention_heads=64,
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
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=8,
        pipeline_model_parallel_size=2,
        context_parallel_size=2,
        sequence_parallel=True,
        # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
        deallocate_pipeline_outputs=True,
        # Bridge's communication-overlap settings at this layout: tensor-parallel overlap.
        tp_comm_overlap=True,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=16384,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
        # Bridge's userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset.
        tp_comm_overlap_cfg=copy.deepcopy(_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192),
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    # Bridge turns data-parallel overlap off at this layout's data-parallel size of 1.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.overlap_grad_reduce = False
    cfg.data.dataset.sequence_length = 16384
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama3_70b_pretrain_256gpu_h100_bf16_64k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 70B 64K.

    Recommended parallelism: TP=8, PP=4, CP=8, SP=True with CommOverlap.
    """
    # Llama 3 70B as LlamaBridge converts meta-llama/Meta-Llama-3-70B
    # (revision c82494877ce7f6d7d317c56ec081328e382c72fe).
    transformer = TransformerConfig(
        num_layers=80,
        hidden_size=8192,
        ffn_hidden_size=28672,
        num_attention_heads=64,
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
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=8,
        pipeline_model_parallel_size=4,
        context_parallel_size=8,
        sequence_parallel=True,
        # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
        deallocate_pipeline_outputs=True,
        # Bridge's communication-overlap settings at this layout: tensor-parallel overlap.
        tp_comm_overlap=True,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=65536,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
        # Bridge's userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset.
        tp_comm_overlap_cfg=copy.deepcopy(_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192),
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    # Bridge turns data-parallel overlap off at this layout's data-parallel size of 1.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.overlap_grad_reduce = False
    cfg.data.dataset.sequence_length = 65536
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama31_8b_pretrain_2gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.1 8B.

    Recommended parallelism: TP=1, PP=1, CP=2.
    """
    # Llama 3.1 8B as LlamaBridge converts meta-llama/Llama-3.1-8B
    # (revision d04e592bb4f6aa9cfee91e2e20afa771667e1d4b).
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
        pipeline_dtype=torch.bfloat16,
        context_parallel_size=2,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=8192,
        position_embedding_type="rope",
        rotary_base=500000,
        # Llama 3 RoPE frequency scaling: factor 8, low/high frequency factors 1 and 4,
        # original context 8192.
        rope_scaling=True,
        rope_scaling_factor=8.0,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama31_70b_pretrain_32gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.1 70B.

    Recommended parallelism: TP=4, PP=4, VPP=5, CP=2, SP=True with CommOverlap, seq=128K.
    """
    # Llama 3.1 70B as LlamaBridge converts meta-llama/Llama-3.1-70B
    # (revision 349b2ddb53ce8f2849a6c168a81980ab25258dac).
    transformer = TransformerConfig(
        num_layers=80,
        hidden_size=8192,
        ffn_hidden_size=28672,
        num_attention_heads=64,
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
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=4,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=5,
        context_parallel_size=2,
        sequence_parallel=True,
        # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
        deallocate_pipeline_outputs=True,
        # Bridge's communication-overlap settings at this layout: tensor-parallel overlap, and
        # pipeline sends and receives overlapped with compute across the interleaved stages.
        tp_comm_overlap=True,
        overlap_p2p_comm=True,
        batch_p2p_comm=False,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=131072,
        position_embedding_type="rope",
        rotary_base=500000,
        # Llama 3 RoPE frequency scaling: factor 8, low/high frequency factors 1 and 4,
        # original context 8192.
        rope_scaling=True,
        rope_scaling_factor=8.0,
        share_embeddings_and_output_weights=False,
        # Bridge's userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset.
        tp_comm_overlap_cfg=copy.deepcopy(_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192),
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    # Bridge turns data-parallel overlap off at this layout's data-parallel size of 1.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.overlap_grad_reduce = False
    cfg.data.dataset.sequence_length = 131072
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama31_405b_pretrain_256gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.1 405B.

    Recommended parallelism: TP=8, PP=8, VPP=2, CP=4, SP=True with CommOverlap, seq=128K.
    """
    # Llama 3.1 405B as LlamaBridge converts meta-llama/Llama-3.1-405B
    # (revision b906e4dc842aa489c962f9db26554dcfdde901fe).
    transformer = TransformerConfig(
        num_layers=126,
        hidden_size=16384,
        ffn_hidden_size=53248,
        num_attention_heads=128,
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
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=8,
        pipeline_model_parallel_size=8,
        virtual_pipeline_model_parallel_size=2,
        context_parallel_size=4,
        sequence_parallel=True,
        account_for_embedding_in_pipeline_split=True,
        account_for_loss_in_pipeline_split=True,
        # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
        deallocate_pipeline_outputs=True,
        # Bridge's communication-overlap settings at this layout: tensor-parallel overlap, and
        # pipeline sends and receives overlapped with compute across the interleaved stages.
        tp_comm_overlap=True,
        overlap_p2p_comm=True,
        batch_p2p_comm=False,
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=131072,
        position_embedding_type="rope",
        rotary_base=500000,
        # Llama 3 RoPE frequency scaling: factor 8, low/high frequency factors 1 and 4,
        # original context 8192.
        rope_scaling=True,
        rope_scaling_factor=8.0,
        share_embeddings_and_output_weights=False,
        # Bridge's userbuffers_bf16_h100_h16384_tp8_cp2_mbs1_seqlen8192 preset.
        tp_comm_overlap_cfg=copy.deepcopy(_USERBUFFERS_BF16_H100_H16384_TP8_CP2_MBS1_SEQLEN8192),
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    # Bridge turns data-parallel overlap off at this layout's data-parallel size of 1.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.overlap_grad_reduce = False
    cfg.data.dataset.sequence_length = 131072
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    return cfg


def llama31_405b_pretrain_256gpu_h100_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return a deterministic pre-training config for Llama 3.1 405B.

    Wraps :func:`llama31_405b_pretrain_256gpu_h100_bf16_config` with Bridge's determinism
    overrides. MLM's runtime sets the matching environment (NCCL_ALGO=Ring,
    CUBLAS_WORKSPACE_CONFIG=:4096:8, NVTE_ALLOW_NONDETERMINISTIC_ALGO=0) when
    deterministic_mode is on.
    """
    cfg = llama31_405b_pretrain_256gpu_h100_bf16_config()
    # No fused cross-entropy, and no tensor-parallel communication overlap, whose NCCL
    # collectives are not deterministic.
    cfg.model.deterministic_mode = True
    cfg.model.cross_entropy_loss_fusion = False
    cfg.model.tp_comm_overlap = False
    return cfg
