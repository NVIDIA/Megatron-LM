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

"""Muse Spark Open GB200 proxy pretraining recipe using MLM config types and MLM's training loop.

The recipe follows Bridge's recipe of the same name at
b690617f90af2419fcaf372dd31dda4a5712ce90 (recipes/muse_spark_open/gb200/muse_spark_open.py),
adapted to native MLM config ownership. No separate Bridge package is required. It is a 100-step
bounded text pretraining recipe on mock text data, with the vision and audio towers frozen: the
16-GPU proxy trains the model's first six decoder blocks at full width, deterministically.
Constructing the recipe reads the Hugging Face config of meta-models/Muse-Spark-Open-816B-A42B (a
gated repository) or its cached copy, and training loads the tokenizer from the same place; no
weights are downloaded. To start from natural expert routing, pass the imported checkpoint, cut to
the proxy's six blocks, as checkpoint.pretrained_checkpoint.

As in Bridge, the recipe runs MLM's VLM forward step: the Muse model takes full sequences and
partitions them for context parallelism itself, and text batches carry no visual inputs. The step
reads its own batch on every rank, so MLM's config entry point builds the GPT datasets on every
rank for it.

The recipe dispatches the 256 routed experts with HybridEP, which needs the expert-parallel group
inside one NVL72 NVLink domain (16 nodes of 4 GPUs). Launch with MLM's
examples/bridge/recipes/run_recipe.py on 16 GPUs. On each of the 4 nodes, for example:

    MODULE=megatron.bridge.models.muse.muse_spark_open.recipes.gb200.muse_spark_open
    python -m torch.distributed.run --nnodes=4 --nproc-per-node=4 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:muse_spark_open_pretrain_16gpu_gb200_bf16_proxy_config

Native configs carry no process environment. Bridge launches this recipe with the variables
below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=16 NVLINK_DOMAIN_SIZE=72 USE_MNNVL=1

Bridge also exports its determinism variables. MLM's deterministic mode sets
NCCL_ALGO=Ring, CUBLAS_WORKSPACE_CONFIG=:4096:8, NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 and
NCCL_EP_HT_EM_AG_SCAN_MODE=1 itself; export MAMBA_DETERMINISTIC=1 CAUSAL_CONV1D_DETERMINISTIC=1
as Bridge does.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer

_MODEL_ID = "meta-models/Muse-Spark-Open-816B-A42B"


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
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    return cfg
