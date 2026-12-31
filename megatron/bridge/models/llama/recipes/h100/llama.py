# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# The *_h100_* recipes are adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0. Sources:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/7ba8133b3ea091f6a528d9b5c5d84b7315a7fa9d/src/megatron/bridge/recipes/llama/h100/llama3.py
# (pretraining) and
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/llama/h100/llama3.py
# (SFT and PEFT).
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

"""Llama 3 pretraining, SFT and LoRA fine-tuning using MLM config types and MLM's training loop.

The settings follow Bridge's llama3_8b_pretrain_2gpu_h100_bf16_config at
d08b4895d3ddf091b1dd05a52a910c62b8283eb2, adapted to native MLM config ownership.
No separate Bridge package is required. This is a from-scratch mock training
preset with TP=1, CP=2 and a 32000-token NullTokenizer, not the pretrained
Llama checkpoint's vocabulary. Model weights are not downloaded.
Constructing the recipe reads the gated Hugging Face model config, so access
to meta-llama/Meta-Llama-3-8B (or its cached config) is required.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

The ``*_pretrain_*_h100_*`` recipes follow Bridge's H100 Llama recipes of the same name at
7ba8133b3ea091f6a528d9b5c5d84b7315a7fa9d, adapted the same way. Each reads only the
Hugging Face config of the checkpoint Bridge's recipe names (the gated meta-llama
repositories, or their cached configs); no weights are downloaded. Like
llama3_8b_pretrain_config, which is Bridge's llama3_8b_pretrain_2gpu_h100_bf16_config,
they are from-scratch mock training presets with a 32000-token NullTokenizer.

The ``*_sft_*`` recipes follow Bridge's H100 Llama SFT recipes of the same name at
c935cf1354b6b5e953b5fddc2d031e6237374be6: full fine-tuning on SQuAD, packed offline by
_sft_common() into rows of the recipe's sequence length, with the checkpoint's own
tokenizer and vocabulary. Training reads that tokenizer and the SQuAD dataset from the
Hugging Face Hub (or their caches). Set cfg.checkpoint.pretrained_checkpoint to a Megatron
checkpoint of the same model to fine-tune it; without one, training starts from random
weights.

The ``*_peft_*`` recipes follow Bridge's H100 Llama PEFT recipes of the same name at the
same commit: LoRA adapters (cfg.model.peft) on a frozen base, trained on the same packed
SQuAD data as the SFT recipes. LoRA requires the base: set cfg.checkpoint.pretrained_checkpoint
to a torch_dist Megatron checkpoint of the same model. Adapter checkpoints hold the adapters
and training state only, so keep the base available to resume.

Run a recipe with MLM's examples/bridge/recipes/run_recipe.py, launched with
torch.distributed.run on the recipe's GPU count:

    --recipe megatron.bridge.models.llama.recipes.h100.llama:<recipe name>

Native configs carry no process environment. Bridge launches these recipes
with the variables below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

import copy

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common, _sft_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import bf16_mixed
from megatron.training.peft import LoRAConfig


def llama3_8b_pretrain_config() -> PretrainConfigContainer:
    """Return the Llama 3 8B mock pretraining recipe as native MLM configuration."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-8B").get_model_config()
    # Match Bridge's tokenizer-owned vocabulary policy for from-scratch pretraining.
    # MLM binds the padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    # Use the shared bf16_mixed preset here once #10043 is available.
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 1
    transformer.context_parallel_size = 2
    transformer.sequence_parallel = False
    transformer.max_seq_length_per_sample = 8192
    transformer.cross_entropy_loss_fusion = True
    transformer.cross_entropy_fusion_impl = "te"
    transformer.attention_backend = None
    transformer.recompute_modules = None
    transformer.offload_modules = None
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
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
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Llama-3.2-1B").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.attention_backend = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.offload_modules = None
    cfg.model.seq_length = 8192
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama32_3b_pretrain_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.2 3B.

    Recommended parallelism: TP=1, PP=1, CP=1.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Llama-3.2-3B").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.attention_backend = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.offload_modules = None
    cfg.model.seq_length = 8192
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama3_8b_pretrain_16gpu_h100_bf16_16k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 8B 16K.

    Recommended parallelism: TP=4, PP=2, CP=2, SP=True.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-8B").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 2
    transformer.context_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.attention_backend = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.offload_modules = None
    cfg.model.seq_length = 16384
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 16384
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama3_8b_pretrain_32gpu_h100_bf16_64k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 8B 64K.

    Recommended parallelism: TP=4, PP=2, CP=4, SP=True.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-8B").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 2
    transformer.context_parallel_size = 4
    transformer.sequence_parallel = True
    transformer.attention_backend = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.offload_modules = None
    cfg.model.seq_length = 65536
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 65536
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama3_8b_pretrain_64gpu_h100_bf16_128k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 8B 128K.

    Recommended parallelism: TP=4, PP=2, CP=8, SP=True.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-8B").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 2
    transformer.context_parallel_size = 8
    transformer.sequence_parallel = True
    transformer.attention_backend = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.offload_modules = None
    cfg.model.seq_length = 131072
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 131072
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama3_8b_pretrain_2gpu_h100_fp8cs_config() -> PretrainConfigContainer:
    """Return a FP8 current-scaling pre-training config for Llama 3 8B on H100.

    Recommended parallelism: TP=1, PP=1, CP=2.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-8B").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    # Bridge's bf16_with_fp8_current_scaling_mixed: FP8 per-tensor current scaling with the
    # first and last layers in BF16, and parameters gathered in FP8 (ddp.fp8_param_gather).
    transformer.fp8 = "hybrid"
    transformer.fp8_recipe = "tensorwise"
    transformer.first_last_layers_bf16 = True
    transformer.context_parallel_size = 2
    transformer.attention_backend = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.offload_modules = None
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 768
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.lr = 6e-4
    cfg.optimizer.min_lr = 6e-6
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.fp8_param_gather = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama3_70b_pretrain_32gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 70B.

    Recommended parallelism: TP=4, PP=4, VPP=5, CP=2, SP=True with CommOverlap.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-70B").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    transformer.virtual_pipeline_model_parallel_size = 5
    transformer.context_parallel_size = 2
    transformer.sequence_parallel = True
    # Bridge's communication-overlap settings at this layout: tensor-parallel overlap, and
    # pipeline sends and receives overlapped with compute across the interleaved stages.
    transformer.tp_comm_overlap = True
    transformer.overlap_p2p_comm = True
    transformer.batch_p2p_comm = False
    transformer.attention_backend = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.offload_modules = None
    # Bridge's userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset.
    cfg.model.tp_comm_overlap_cfg = copy.deepcopy(_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192)
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    # Bridge turns data-parallel overlap off at this layout's data-parallel size of 1.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama3_70b_pretrain_32gpu_h100_bf16_16k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 70B 16K.

    Recommended parallelism: TP=8, PP=2, CP=2, SP=True with CommOverlap.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-70B").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 8
    transformer.pipeline_model_parallel_size = 2
    transformer.context_parallel_size = 2
    transformer.sequence_parallel = True
    # Bridge's communication-overlap settings at this layout: tensor-parallel overlap.
    transformer.tp_comm_overlap = True
    transformer.attention_backend = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.offload_modules = None
    cfg.model.seq_length = 16384
    # Bridge's userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset.
    cfg.model.tp_comm_overlap_cfg = copy.deepcopy(_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192)
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    # Bridge turns data-parallel overlap off at this layout's data-parallel size of 1.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 16384
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama3_70b_pretrain_256gpu_h100_bf16_64k_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3 70B 64K.

    Recommended parallelism: TP=8, PP=4, CP=8, SP=True with CommOverlap.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-70B").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 8
    transformer.pipeline_model_parallel_size = 4
    transformer.context_parallel_size = 8
    transformer.sequence_parallel = True
    # Bridge's communication-overlap settings at this layout: tensor-parallel overlap.
    transformer.tp_comm_overlap = True
    transformer.attention_backend = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.offload_modules = None
    cfg.model.seq_length = 65536
    # Bridge's userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset.
    cfg.model.tp_comm_overlap_cfg = copy.deepcopy(_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192)
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    # Bridge turns data-parallel overlap off at this layout's data-parallel size of 1.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 65536
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama31_8b_pretrain_2gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.1 8B.

    Recommended parallelism: TP=1, PP=1, CP=2.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3.1-8B").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.context_parallel_size = 2
    transformer.attention_backend = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.offload_modules = None
    cfg.model.seq_length = 8192
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama31_70b_pretrain_32gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.1 70B.

    Recommended parallelism: TP=4, PP=4, VPP=5, CP=2, SP=True with CommOverlap, seq=128K.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3.1-70B").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    transformer.virtual_pipeline_model_parallel_size = 5
    transformer.context_parallel_size = 2
    transformer.sequence_parallel = True
    # Bridge's communication-overlap settings at this layout: tensor-parallel overlap, and
    # pipeline sends and receives overlapped with compute across the interleaved stages.
    transformer.tp_comm_overlap = True
    transformer.overlap_p2p_comm = True
    transformer.batch_p2p_comm = False
    transformer.attention_backend = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.offload_modules = None
    # Bridge's userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 preset.
    cfg.model.tp_comm_overlap_cfg = copy.deepcopy(_USERBUFFERS_BF16_H100_H8192_TP4_MBS1_SEQLEN8192)
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    # Bridge turns data-parallel overlap off at this layout's data-parallel size of 1.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 131072
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama31_405b_pretrain_256gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Llama 3.1 405B.

    Recommended parallelism: TP=8, PP=8, VPP=2, CP=4, SP=True with CommOverlap, seq=128K.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3.1-405B").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 8
    transformer.pipeline_model_parallel_size = 8
    transformer.virtual_pipeline_model_parallel_size = 2
    transformer.context_parallel_size = 4
    transformer.sequence_parallel = True
    transformer.account_for_embedding_in_pipeline_split = True
    transformer.account_for_loss_in_pipeline_split = True
    # Bridge's communication-overlap settings at this layout: tensor-parallel overlap, and
    # pipeline sends and receives overlapped with compute across the interleaved stages.
    transformer.tp_comm_overlap = True
    transformer.overlap_p2p_comm = True
    transformer.batch_p2p_comm = False
    transformer.attention_backend = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.offload_modules = None
    # Bridge's userbuffers_bf16_h100_h16384_tp8_cp2_mbs1_seqlen8192 preset.
    cfg.model.tp_comm_overlap_cfg = copy.deepcopy(
        _USERBUFFERS_BF16_H100_H16384_TP8_CP2_MBS1_SEQLEN8192
    )
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    # Bridge turns data-parallel overlap off at this layout's data-parallel size of 1.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 131072
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama32_1b_sft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a full SFT config for Llama 3.2 1B.

    Recommended parallelism: TP=1, PP=1.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Llama-3.2-1B").get_model_config()
    transformer = cfg.model.transformer
    transformer.attention_backend = None
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.checkpoint.save_interval = 50
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "meta-llama/Llama-3.2-1B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama32_3b_sft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a full SFT config for Llama 3.2 3B.

    Recommended parallelism: TP=1, PP=1.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Llama-3.2-3B").get_model_config()
    transformer = cfg.model.transformer
    transformer.attention_backend = None
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.checkpoint.save_interval = 50
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "meta-llama/Llama-3.2-3B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama3_8b_sft_2gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a full SFT config for Llama 3 8B.

    Recommended parallelism: TP=2, PP=1.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-8B").get_model_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.attention_backend = None
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.checkpoint.save_interval = 50
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "meta-llama/Meta-Llama-3-8B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama31_8b_sft_2gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a full SFT config for Llama 3.1 8B.

    Recommended parallelism: TP=2, PP=1.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3.1-8B").get_model_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.attention_backend = None
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.checkpoint.save_interval = 50
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "meta-llama/Meta-Llama-3.1-8B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama3_70b_sft_32gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a full SFT config for Llama 3 70B.

    Recommended parallelism: TP=8, PP=4.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-70B").get_model_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 8
    transformer.pipeline_model_parallel_size = 4
    transformer.attention_backend = None
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.checkpoint.save_interval = 50
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "meta-llama/Meta-Llama-3-70B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama31_70b_sft_32gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a full SFT config for Llama 3.1 70B.

    Recommended parallelism: TP=8, PP=4.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3.1-70B").get_model_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 8
    transformer.pipeline_model_parallel_size = 4
    transformer.attention_backend = None
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.checkpoint.save_interval = 50
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "meta-llama/Meta-Llama-3.1-70B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama31_405b_sft_128gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a full SFT config for Llama 3.1 405B.

    Recommended parallelism: TP=8, PP=16, SP=True with tensor-parallel communication overlap.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3.1-405B").get_model_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 8
    transformer.pipeline_model_parallel_size = 16
    transformer.sequence_parallel = True
    transformer.account_for_embedding_in_pipeline_split = True
    transformer.account_for_loss_in_pipeline_split = True
    # Bridge's communication-overlap settings at this layout: tensor-parallel overlap with
    # Transformer Engine's default userbuffers settings, and the embedding's weight-gradient
    # GEMMs deferred. Bridge leaves data-parallel overlap off at the data-parallel size of 1.
    transformer.tp_comm_overlap = True
    transformer.defer_embedding_wgrad_compute = True
    transformer.wgrad_deferral_limit = 22
    transformer.attention_backend = None
    transformer.offload_modules = None
    cfg.model.seq_length = 2048
    # The preset applies at finalize and owns the DDP gradient-reduction dtype.
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.train.global_batch_size = 16
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.checkpoint.save_interval = 50
    cfg.ddp.average_in_collective = True
    cfg.tokenizer.tokenizer_model = "meta-llama/Meta-Llama-3.1-405B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama32_1b_peft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a LoRA fine-tuning config for Llama 3.2 1B.

    Rank-32 adapters on every attention and MLP projection of the frozen base.

    Recommended parallelism: TP=1, PP=1.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Llama-3.2-1B").get_model_config()
    transformer = cfg.model.transformer
    transformer.attention_backend = None
    transformer.cross_entropy_loss_fusion = False
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.model.peft = LoRAConfig()
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_distributed_optimizer = False
    cfg.checkpoint.save_interval = 50
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "meta-llama/Llama-3.2-1B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama32_3b_peft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a LoRA fine-tuning config for Llama 3.2 3B.

    Rank-32 adapters on every attention and MLP projection of the frozen base.

    Recommended parallelism: TP=1, PP=1.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Llama-3.2-3B").get_model_config()
    transformer = cfg.model.transformer
    transformer.attention_backend = None
    transformer.cross_entropy_loss_fusion = False
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.model.peft = LoRAConfig()
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_distributed_optimizer = False
    cfg.checkpoint.save_interval = 50
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "meta-llama/Llama-3.2-3B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama3_8b_peft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a LoRA fine-tuning config for Llama 3 8B.

    Rank-8 adapters on every attention and MLP projection of the frozen base.

    Recommended parallelism: TP=1, PP=1.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-8B").get_model_config()
    transformer = cfg.model.transformer
    transformer.attention_backend = None
    transformer.cross_entropy_loss_fusion = False
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.model.peft = LoRAConfig(dim=8, alpha=16)
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_distributed_optimizer = False
    cfg.checkpoint.save_interval = 50
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "meta-llama/Meta-Llama-3-8B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama31_8b_peft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a LoRA fine-tuning config for Llama 3.1 8B.

    Rank-8 adapters on every attention and MLP projection of the frozen base.

    Recommended parallelism: TP=1, PP=1.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3.1-8B").get_model_config()
    transformer = cfg.model.transformer
    transformer.attention_backend = None
    transformer.cross_entropy_loss_fusion = False
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.model.peft = LoRAConfig(dim=8, alpha=16)
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_distributed_optimizer = False
    cfg.checkpoint.save_interval = 50
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "meta-llama/Meta-Llama-3.1-8B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama3_70b_peft_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a LoRA fine-tuning config for Llama 3 70B.

    Rank-16 adapters on every attention and MLP projection of the frozen base.

    Recommended parallelism: TP=8, PP=1.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-70B").get_model_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 8
    transformer.attention_backend = None
    transformer.cross_entropy_loss_fusion = False
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.model.peft = LoRAConfig(dim=16, alpha=32)
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_distributed_optimizer = False
    cfg.checkpoint.save_interval = 50
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "meta-llama/Meta-Llama-3-70B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama31_70b_peft_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a LoRA fine-tuning config for Llama 3.1 70B.

    Rank-16 adapters on every attention and MLP projection of the frozen base.

    Recommended parallelism: TP=8, PP=1.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3.1-70B").get_model_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 8
    transformer.attention_backend = None
    transformer.cross_entropy_loss_fusion = False
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.model.peft = LoRAConfig(dim=16, alpha=32)
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_distributed_optimizer = False
    cfg.checkpoint.save_interval = 50
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "meta-llama/Meta-Llama-3.1-70B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def llama31_405b_peft_32gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a LoRA fine-tuning config for Llama 3.1 405B.

    Rank-16 adapters on the attention QKV projections of the frozen base.

    Recommended parallelism: TP=4, PP=8, VPP=8, SP=True.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3.1-405B").get_model_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 8
    transformer.virtual_pipeline_model_parallel_size = 8
    transformer.sequence_parallel = True
    transformer.account_for_embedding_in_pipeline_split = True
    transformer.account_for_loss_in_pipeline_split = True
    # Bridge's communication-overlap settings at this layout: no tensor-parallel overlap, and
    # pipeline sends and receives overlapped with compute across the interleaved stages.
    transformer.overlap_p2p_comm = True
    transformer.batch_p2p_comm = False
    transformer.attention_backend = None
    transformer.cross_entropy_loss_fusion = False
    transformer.offload_modules = None
    cfg.model.seq_length = 2048
    cfg.model.peft = LoRAConfig(target_modules=["linear_qkv"], dim=16, alpha=32)
    # The preset applies at finalize and owns the DDP gradient-reduction dtype.
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 30
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_distributed_optimizer = False
    cfg.checkpoint.save_interval = 50
    cfg.tokenizer.tokenizer_model = "meta-llama/Meta-Llama-3.1-405B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg
