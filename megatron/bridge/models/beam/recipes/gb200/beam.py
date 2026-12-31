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

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0. Sources:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b690617f90af2419fcaf372dd31dda4a5712ce90/src/megatron/bridge/recipes/beam/gb200/beam.py
# (pretraining) and
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/beam/gb200/beam.py
# (SFT and PEFT).

"""Beam 1.0 501B-A23B GB200 pretraining, SFT and LoRA with MLM config types and training loop.

The pretraining recipe follows Bridge's beam_pretrain_64gpu_gb200_bf16_config at
b690617f90af2419fcaf372dd31dda4a5712ce90, adapted to native MLM config ownership. No
separate Bridge package is required. It is a from-scratch mock training preset for 64 GB200
GPUs in one NVLink domain: TP4 with sequence parallelism, EP64 through HybridEP, FP32
gradients, master weights and Adam moments, Transformer Engine CUDA graphs of the attention
and the router, and selective recompute of the expert activations. As in Bridge, expert
biases are frozen (`moe_router_bias_update_rate=0`), so a run from scratch keeps them at zero.

The SFT recipe follows Bridge's beam_sft_64gpu_gb200_bf16_config at
c935cf1354b6b5e953b5fddc2d031e6237374be6, adapted the same way. It fine-tunes every
parameter on the first 10,000 rows of allenai/tulu-3-sft-mixture at the revision Bridge pins,
rendered with the tokenizer's chat template, with the loss on the assistant turns. The rows
are packed offline into 8192-token sequences, each conversation padded to a multiple of 8, and
training runs 100 steps of eight packed sequences. It uses TP8 with sequence parallelism and
EP64 through HybridEP, with FP32 gradients, master weights and Adam moments and no activation
recompute. Set cfg.checkpoint.pretrained_checkpoint to a Megatron checkpoint of Beam to
fine-tune it; without one, training starts from random weights.

The LoRA recipe follows Bridge's beam_peft_32gpu_gb200_bf16_config at
c935cf1354b6b5e953b5fddc2d031e6237374be6. It keeps the SFT recipe's data, schedule and
precision with a learning rate of 1e-4, and trains rank-8 adapters (alpha 16, no dropout) on the
attention projections linear_qkv, whose output also carries Beam's attention output gate, and
linear_proj; the base model stays frozen. It uses 32 GB200 GPUs: TP4 with sequence
parallelism and EP32 through HybridEP, so each conversation is padded to a multiple of 4.
Native LoRA loads the frozen base from cfg.checkpoint.pretrained_checkpoint, which must name a
torch_dist Megatron checkpoint of Beam; the recipe leaves it unset, as Bridge's does.

Constructing a recipe reads only the Hugging Face config of reflection/Beam-1.0-501B-A23B
at the revision Bridge pins (or its cached copy); no weights are downloaded. Training loads
that repository's tokenizer; MLM's tokenizer config has no revision field, so it is read from
the repository's default branch. SFT and LoRA training also read the Tulu 3 rows from the Hugging
Face Hub (or their cache).

Run a recipe with MLM's examples/bridge/recipes/run_recipe.py, launched with
torch.distributed.run on 64 GPUs (32 for LoRA):

    --recipe megatron.bridge.models.beam.recipes.gb200.beam:beam_pretrain_64gpu_gb200_bf16_config
    --recipe megatron.bridge.models.beam.recipes.gb200.beam:beam_sft_64gpu_gb200_bf16_config
    --recipe megatron.bridge.models.beam.recipes.gb200.beam:beam_peft_32gpu_gb200_bf16_config
        checkpoint.pretrained_checkpoint=<torch_dist checkpoint of Beam>

Replace the pretraining recipe's cfg.data to train it on tokenized real data.

Native configs carry no process environment. Bridge launches these recipes with the variables
below; export them before launching. The LoRA recipe's HybridEP domain has 32 ranks, so for it
set NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=32 instead.

    CUDA_DEVICE_MAX_CONNECTIONS=32 NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=64 NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128
    NVLINK_DOMAIN_SIZE=72 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NCCL_AVOID_RECORD_STREAMS=1
    TORCH_NCCL_HIGH_PRIORITY=1 USE_MNNVL=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common, _sft_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.peft import LoRAConfig

BEAM_HF_MODEL_ID = "reflection/Beam-1.0-501B-A23B"
BEAM_HF_MODEL_REVISION = "06641076793dad51b8907f7eb2a14f4e08fd3ec8"  # pragma: allowlist secret
TULU3_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"  # pragma: allowlist secret


def beam_pretrain_64gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Beam BF16 pretraining recipe for 64 GB200 GPUs (TP4, EP64, HybridEP)."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        BEAM_HF_MODEL_ID, revision=BEAM_HF_MODEL_REVISION
    ).get_model_config()
    # As Bridge does for from-scratch pretraining, size the vocabulary from the tokenizer;
    # MLM pads it for tensor parallelism at startup.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.expert_model_parallel_size = 64
    transformer.sequence_parallel = True
    # Beam's sliding-window and NoPE layers need all-to-all context parallelism when CP > 1.
    transformer.cp_comm_type = "a2a"
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_hybridep_num_sms_preprocessing = 32
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["moe_act"]
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "moe_router"]
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 1e-5
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    # Bridge's data-parallel overlap preset; the recipe always runs at DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.ddp.check_for_large_grads = True
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = BEAM_HF_MODEL_ID
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def beam_sft_64gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Beam BF16 full SFT recipe for 64 GB200 GPUs (TP8, EP64, HybridEP)."""
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        BEAM_HF_MODEL_ID, revision=BEAM_HF_MODEL_REVISION
    ).get_model_config()
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 8
    transformer.expert_model_parallel_size = 64
    transformer.sequence_parallel = True
    # Beam's sliding-window and NoPE layers need all-to-all context parallelism when CP > 1.
    transformer.cp_comm_type = "a2a"
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_hybridep_num_sms_preprocessing = 32
    # Bridge pads HybridEP dispatch inputs to equal token counts when eager HybridEP runs on
    # packed (THD) data.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.scheduler.lr_warmup_iters = 10
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    # Bridge's data-parallel overlap preset; the recipe always runs at DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.ddp.average_in_collective = True
    cfg.ddp.check_for_large_grads = True
    cfg.checkpoint.load = None
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=8192,
        hf_dataset=HFDatasetSourceConfig(
            dataset_name="tulu3", split="train[:10000]", load_kwargs={"revision": TULU3_REVISION}
        ),
        do_validation=False,
        do_test=False,
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(packed_sequence_size=8192, pad_seq_to_mult=8),
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = BEAM_HF_MODEL_ID
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def beam_peft_32gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Beam BF16 LoRA recipe for 32 GB200 GPUs (TP4, EP32, HybridEP).

    Set cfg.checkpoint.pretrained_checkpoint to the frozen base, a torch_dist checkpoint of Beam.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        BEAM_HF_MODEL_ID, revision=BEAM_HF_MODEL_REVISION
    ).get_model_config()
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.expert_model_parallel_size = 32
    transformer.sequence_parallel = True
    # Beam's sliding-window and NoPE layers need all-to-all context parallelism when CP > 1.
    transformer.cp_comm_type = "a2a"
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_hybridep_num_sms_preprocessing = 32
    # Bridge pads HybridEP dispatch inputs to equal token counts when eager HybridEP runs on
    # packed (THD) data.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.scheduler.lr_warmup_iters = 10
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    # Bridge's data-parallel overlap preset; the recipe always runs at DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.ddp.average_in_collective = True
    cfg.ddp.check_for_large_grads = True
    cfg.checkpoint.load = None
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=8192,
        hf_dataset=HFDatasetSourceConfig(
            dataset_name="tulu3", split="train[:10000]", load_kwargs={"revision": TULU3_REVISION}
        ),
        do_validation=False,
        do_test=False,
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(packed_sequence_size=8192, pad_seq_to_mult=4),
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = BEAM_HF_MODEL_ID
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    cfg.model.peft = LoRAConfig(target_modules=["linear_qkv", "linear_proj"], dim=8, alpha=16)
    return cfg


__all__ = [
    "beam_pretrain_64gpu_gb200_bf16_config",
    "beam_sft_64gpu_gb200_bf16_config",
    "beam_peft_32gpu_gb200_bf16_config",
]
