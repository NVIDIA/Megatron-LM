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

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0. Source:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b690617f90af2419fcaf372dd31dda4a5712ce90/src/megatron/bridge/recipes/muse_spark_open/gb200/muse_spark_open.py

"""Muse Spark Open GB200 pretraining recipes using MLM config types and MLM's training loop.

Each recipe follows Bridge's recipe of the same name at
b690617f90af2419fcaf372dd31dda4a5712ce90 (recipes/muse_spark_open/gb200/muse_spark_open.py),
adapted to native MLM config ownership. No separate Bridge package is required. They are 100-step
bounded text pretraining recipes on mock text data, with the vision and audio towers frozen: the
192- and 256-GPU recipes train the full model, and the 16-GPU proxy trains its first six decoder
blocks at full width, deterministically. Constructing a recipe reads the Hugging Face config of
meta-models/Muse-Spark-Open-816B-A42B (a gated repository) or its cached copy, and training loads
the tokenizer from the same place; no weights are downloaded. To start from natural expert
routing, pass the imported checkpoint (for the proxy, one cut to its six blocks) as
checkpoint.pretrained_checkpoint.

As in Bridge, the recipes run MLM's VLM forward step: the Muse model takes full sequences and
partitions them for context parallelism itself, and text batches carry no visual inputs. The step
reads its own batch on every rank, so the recipes build the GPT datasets on every rank
(cfg.data.dataloader.build_on_every_rank).

Every recipe dispatches the 256 routed experts with HybridEP, which needs each expert-parallel
group inside one NVL72 NVLink domain (16 nodes of 4 GPUs); allocate nodes in 16-node segments.
Launch with MLM's examples/bridge/recipes/run_recipe.py on the recipe's GPU count. For the 192-GPU
recipe, on each of the 48 nodes, for example:

    MODULE=megatron.bridge.models.muse.recipes.gb200.muse_spark_open
    python -m torch.distributed.run --nnodes=48 --nproc-per-node=4 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:muse_spark_open_pretrain_192gpu_gb200_bf16_config

Native configs carry no process environment. Bridge launches these recipes with the variables
below; export them before launching, with NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=16 for the
proxy's EP16 group.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=32 NVLINK_DOMAIN_SIZE=72 USE_MNNVL=1

For the proxy Bridge also exports its determinism variables. MLM's deterministic mode sets
NCCL_ALGO=Ring, CUBLAS_WORKSPACE_CONFIG=:4096:8, NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 and
NCCL_EP_HT_EM_AG_SCAN_MODE=1 itself; export MAMBA_DETERMINISTIC=1 CAUSAL_CONV1D_DETERMINISTIC=1
as Bridge does.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer

_MODEL_ID = "meta-models/Muse-Spark-Open-816B-A42B"


def muse_spark_open_pretrain_192gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the 100-step bounded Muse Spark Open text pretraining recipe for 192 GB200 GPUs.

    TP1/PP6/EP32 gives every GPU a unique slice of the experts, and each EP32 group is one pipeline
    stage's 32 contiguous ranks (8 nodes) in one NVL72 domain. Every layer recomputes its
    activations in the backward pass.

    The peak learning rate is 3e-5, decaying to 3e-6, instead of the bounded pretraining
    contract's from-scratch 3e-4: at 3e-4 the warm-started model's loss rises until the learning
    rate decays, while at 3e-5 it falls.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    # As in Bridge, the tokenizer sizes the vocabulary, not the Hugging Face config. MLM binds the
    # padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    # Decoder blocks per stage; the first and last stages also hold the embedding with the
    # perception towers and the output layer.
    cfg.model.hybrid_layer_pattern = "|".join("*E" * blocks for blocks in (9, 11, 11, 11, 11, 9))
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_audio_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 6
    transformer.expert_model_parallel_size = 32
    transformer.cp_comm_type = "a2a"
    transformer.cross_entropy_loss_fusion = True
    transformer.bias_activation_fusion = True
    transformer.gradient_accumulation_fusion = True
    transformer.apply_rope_fusion = True
    transformer.moe_router_fusion = True
    transformer.deallocate_pipeline_outputs = True
    # Recomputing only the MoE layers is slightly faster, but leaves the second stage too little
    # memory to resume from a checkpoint.
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    # HybridEP: each EP32 group is one pipeline stage's 32 contiguous ranks (8 nodes).
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 3e-5
    cfg.optimizer.min_lr = 3e-6
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 40
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    # The VLM forward step reads its own batch on every tensor-parallel rank and pipeline stage.
    cfg.data.dataloader.build_on_every_rank = True
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    return cfg


def muse_spark_open_pretrain_256gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the 100-step bounded Muse Spark Open text pretraining recipe for 256 GB200 GPUs.

    TP1/PP8/EP32 makes each pipeline stage's 32 contiguous ranks (8 nodes) one HybridEP group
    inside one NVL72 domain and gives every GPU a unique slice of the experts. The data-parallel
    size is 32, as in the 192-GPU recipe, so both see the same batches. Every layer recomputes its
    activations in the backward pass.

    The peak learning rate is 3e-5, decaying to 3e-6, instead of the bounded pretraining
    contract's from-scratch 3e-4: at 3e-4 the warm-started model's loss rises until the learning
    rate decays, while at 3e-5 it falls.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    # As in Bridge, the tokenizer sizes the vocabulary, not the Hugging Face config. MLM binds the
    # padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    # Decoder blocks per stage; the first and last stages also hold the embedding with the
    # perception towers and the output layer.
    cfg.model.hybrid_layer_pattern = "|".join("*E" * blocks for blocks in (7, 8, 8, 8, 8, 8, 8, 7))
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_audio_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 8
    transformer.expert_model_parallel_size = 32
    transformer.cp_comm_type = "a2a"
    transformer.cross_entropy_loss_fusion = True
    transformer.bias_activation_fusion = True
    transformer.gradient_accumulation_fusion = True
    transformer.apply_rope_fusion = True
    transformer.moe_router_fusion = True
    transformer.deallocate_pipeline_outputs = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    # HybridEP: each EP32 group is one pipeline stage's 32 contiguous ranks (8 nodes).
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 3e-5
    cfg.optimizer.min_lr = 3e-6
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 40
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    # The VLM forward step reads its own batch on every tensor-parallel rank and pipeline stage.
    cfg.data.dataloader.build_on_every_rank = True
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    return cfg


def muse_spark_open_pretrain_16gpu_gb200_bf16_proxy_config() -> PretrainConfigContainer:
    """Return the deterministic six-block Muse Spark Open proxy for 16 GB200 GPUs (EP16).

    The proxy keeps the first six of the 62 decoder blocks at full width, with their attention
    schedule: sliding-window attention with RoPE in blocks 0, 2, 3 and 4, and full attention
    without RoPE in blocks 1 and 5. TP1/PP1/EP16 makes the 16 GPUs one HybridEP group inside one
    NVL72 domain, and the 16 data-parallel replicas run 16 microbatches each per step at GBS 256.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    # As in Bridge, the tokenizer sizes the vocabulary, not the Hugging Face config. MLM binds the
    # padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    # The first six decoder blocks: each is an attention position followed by an MoE position.
    cfg.model.hybrid_layer_pattern = "*E" * 6
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_audio_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.num_layers = 12
    # Per position: sliding-window attention in blocks 0, 2, 3 and 4, and no RoPE in the
    # full-attention blocks 1 and 5.
    transformer.window_attn_skip_freq = [1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0]
    transformer.no_rope_freq = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0]
    transformer.expert_model_parallel_size = 16
    transformer.cp_comm_type = "a2a"
    # Deterministic mode requires the unfused router aux-loss kernels.
    transformer.deterministic_mode = True
    transformer.moe_router_aux_loss_fusion = False
    transformer.bias_activation_fusion = True
    transformer.gradient_accumulation_fusion = True
    transformer.apply_rope_fusion = True
    transformer.moe_router_fusion = True
    transformer.deallocate_pipeline_outputs = True
    # HybridEP: the EP16 group is all 16 ranks (4 nodes) in one NVL72 domain.
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 40
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    # The VLM forward step reads its own batch on every tensor-parallel rank and pipeline stage.
    cfg.data.dataloader.build_on_every_rank = True
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    return cfg
