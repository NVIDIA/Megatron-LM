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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b690617f90af2419fcaf372dd31dda4a5712ce90/src/megatron/bridge/recipes/exaone/h100/exaone_moe.py
# (pretraining) and
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/exaone/h100/exaone_moe.py
# (SFT and PEFT).

"""K-EXAONE 2.0 pretraining, SFT and LoRA using MLM config types and MLM's training loop.

The pretraining and SFT recipes are early recipes: not yet tuned for performance. They recompute
the activations of every layer in the backward pass (full recompute).

The pretraining recipe follows Bridge's exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config
at b690617f90af2419fcaf372dd31dda4a5712ce90, adapted to native MLM config ownership. No
separate Bridge package is required. It is a from-scratch mock training preset: model weights
are not downloaded. Constructing the recipe reads the Hugging Face config of
LGAI-EXAONE/K-EXAONE-2.0-750B-A37B (or its cached copy), and training loads that repository's
tokenizer, whose 153,600 tokens size the embedding, as in Bridge.

Replace cfg.data with K-EXAONE-tokenized data to train on real data.

The SFT recipe follows Bridge's exaone_moe_2_0_750b_a37_sft_512gpu_h100_bf16_config at
c935cf1354b6b5e953b5fddc2d031e6237374be6, adapted the same way: full fine-tuning on SQuAD,
packed offline by _sft_common() into 2,048-token rows, with the checkpoint's own tokenizer and
vocabulary. Training reads that tokenizer and the SQuAD dataset from the Hugging Face Hub (or
their caches). Set cfg.checkpoint.pretrained_checkpoint to a Megatron checkpoint of
K-EXAONE 2.0 to fine-tune it; without one, training starts from random weights.

The LoRA recipe follows Bridge's exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config at the same
commit: the SFT recipe's packed SQuAD data and 100-iteration schedule at a learning rate of 1e-4.
It trains rank-8 adapters on the attention projections of every decoder layer and of the MTP
layer, and keeps the base model frozen. It needs checkpoint.pretrained_checkpoint, a Megatron
(torch_dist) checkpoint of K-EXAONE 2.0; configuration checks reject the recipe without one.
Adapter checkpoints are saved to and resumed from checkpoint.save and checkpoint.load.

Launch with MLM's examples/bridge/recipes/run_recipe.py. On each of the 64 nodes, for example:

    MODULE=megatron.bridge.models.exaone.exaone_moe.recipes.h100.exaone_moe
    python -m torch.distributed.run --nnodes=64 --nproc-per-node=8 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config

Pass the SFT recipe's name to --recipe to fine-tune instead. The LoRA recipe runs on 16 nodes:

    python -m torch.distributed.run --nnodes=16 --nproc-per-node=8 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config \\
        checkpoint.pretrained_checkpoint=<Megatron checkpoint of K-EXAONE 2.0>

The pretraining and SFT pipeline layouts are written for 16 pipeline stages, the LoRA layout
for 8. Bridge's runner rebuilds the layout when pipeline_model_parallel_size or
virtual_pipeline_model_parallel_size is overridden; MLM's does not, so set
model.transformer.pipeline_model_parallel_layout to match any other split.

Native configs carry no process environment. Bridge launches these recipes with the variables
below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1

Also export CUDA_DEVICE_MAX_CONNECTIONS=1, as Megatron-LM requires for tensor parallelism on
Hopper: with it unset, DeepEP's dispatch can hang while the backward pass recomputes a layer.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common, _sft_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.peft import LoRAConfig


def exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the K-EXAONE 2.0 750B-A37B pretraining recipe for 512 H100 GPUs (TP4, PP16, EP32).

    Early recipe: not yet tuned for performance (full recompute).
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "LGAI-EXAONE/K-EXAONE-2.0-750B-A37B"
    ).get_model_config()
    # Bridge sizes the embedding from the tokenizer for from-scratch pretraining.
    # MLM binds the padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.sequence_parallel = True
    transformer.pipeline_model_parallel_size = 16
    # The first stage adds the embedding to 6 decoder layers, 14 stages hold 5 decoder layers
    # each, and the last stage holds the last 2 decoder layers, the 4 MTP steps and the loss.
    transformer.pipeline_model_parallel_layout = (
        [["embedding"] + ["decoder"] * 6]
        + [["decoder"] * 5 for _ in range(14)]
        + [["decoder"] * 2 + ["mtp"] * 4 + ["loss"]]
    )
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "deepep"
    # Bridge's moe_hybridep_num_sms, under its current Core name.
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.moe_shared_expert_overlap = False
    transformer.cross_entropy_fusion_impl = "te"
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.train.micro_batch_size = 1
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = "LGAI-EXAONE/K-EXAONE-2.0-750B-A37B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def exaone_moe_2_0_750b_a37_sft_512gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the K-EXAONE 2.0 750B-A37B full SFT recipe for 512 H100 GPUs (TP4, PP16, EP32).

    Early recipe: not yet tuned for performance (full recompute).
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "LGAI-EXAONE/K-EXAONE-2.0-750B-A37B"
    ).get_model_config()
    cfg.model.seq_length = 2048
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.sequence_parallel = True
    transformer.pipeline_model_parallel_size = 16
    # The pretraining recipe's layout: 6 decoder layers after the embedding, 14 stages of 5,
    # and a last stage with 2 decoder layers, the 4 MTP steps and the loss.
    transformer.pipeline_model_parallel_layout = (
        [["embedding"] + ["decoder"] * 6]
        + [["decoder"] * 5 for _ in range(14)]
        + [["decoder"] * 2 + ["mtp"] * 4 + ["loss"]]
    )
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "deepep"
    # Bridge's moe_hybridep_num_sms, under its current Core name.
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.moe_shared_expert_overlap = False
    transformer.cross_entropy_fusion_impl = "te"
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 32
    cfg.train.train_iters = 100
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 50
    cfg.validation.eval_iters = 10
    cfg.scheduler.lr_warmup_iters = 10
    cfg.scheduler.lr_decay_iters = 100
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.average_in_collective = True
    cfg.tokenizer.tokenizer_model = "LGAI-EXAONE/K-EXAONE-2.0-750B-A37B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the K-EXAONE 2.0 750B-A37B LoRA recipe for 128 H100 GPUs (TP4, PP8, EP16).

    Rank-8 adapters on the attention projections of every decoder layer and of the MTP layer;
    the base model stays frozen. Set checkpoint.pretrained_checkpoint to the base checkpoint.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "LGAI-EXAONE/K-EXAONE-2.0-750B-A37B"
    ).get_model_config()
    cfg.model.seq_length = 2048
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.sequence_parallel = True
    transformer.pipeline_model_parallel_size = 8
    # Bridge's balanced split over 8 stages: 11 decoder layers after the embedding, 6 stages of
    # 10, and a last stage with 7 decoder layers, the 4 MTP steps and the loss.
    transformer.pipeline_model_parallel_layout = (
        [["embedding"] + ["decoder"] * 11]
        + [["decoder"] * 10 for _ in range(6)]
        + [["decoder"] * 7 + ["mtp"] * 4 + ["loss"]]
    )
    transformer.expert_model_parallel_size = 16
    transformer.expert_tensor_parallel_size = 1
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "deepep"
    # Bridge's moe_hybridep_num_sms, under its current Core name.
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.moe_shared_expert_overlap = False
    transformer.cross_entropy_fusion_impl = "te"
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["core_attn", "moe", "shared_experts"]
    # Bridge's adapters: its LoRA defaults with dim, alpha and the targets set by its recipe. The
    # MTP layer's attention projections match these names too.
    cfg.model.peft = LoRAConfig(target_modules=["linear_qkv", "linear_proj"], dim=8, alpha=16)
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 32
    cfg.train.train_iters = 100
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 50
    cfg.validation.eval_iters = 10
    cfg.scheduler.lr_warmup_iters = 10
    cfg.scheduler.lr_decay_iters = 100
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.average_in_collective = True
    cfg.tokenizer.tokenizer_model = "LGAI-EXAONE/K-EXAONE-2.0-750B-A37B"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


__all__ = [
    "exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config",
    "exaone_moe_2_0_750b_a37_sft_512gpu_h100_bf16_config",
    "exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config",
]
