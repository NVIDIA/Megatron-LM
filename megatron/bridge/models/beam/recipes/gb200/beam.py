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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b690617f90af2419fcaf372dd31dda4a5712ce90/src/megatron/bridge/recipes/beam/gb200/beam.py

"""Beam 1.0 501B-A23B GB200 pretraining using MLM config types and MLM's training loop.

The recipe follows Bridge's beam_pretrain_64gpu_gb200_bf16_config at
b690617f90af2419fcaf372dd31dda4a5712ce90, adapted to native MLM config ownership. No
separate Bridge package is required. It is a from-scratch mock training preset for 64 GB200
GPUs in one NVLink domain: TP4 with sequence parallelism, EP64 through HybridEP, FP32
gradients, master weights and Adam moments, Transformer Engine CUDA graphs of the attention
and the router, and selective recompute of the expert activations. As in Bridge, expert
biases are frozen (`moe_router_bias_update_rate=0`), so a run from scratch keeps them at zero.

Constructing the recipe reads only the Hugging Face config of reflection/Beam-1.0-501B-A23B
at the revision Bridge pins (or its cached copy); no weights are downloaded. Training loads
that repository's tokenizer; MLM's tokenizer config has no revision field, so it is read from
the repository's default branch.

Run the recipe with MLM's examples/bridge/recipes/run_recipe.py, launched with
torch.distributed.run on 64 GPUs:

    --recipe megatron.bridge.models.beam.recipes.gb200.beam:beam_pretrain_64gpu_gb200_bf16_config

Replace cfg.data to train on tokenized real data.

Native configs carry no process environment. Bridge launches this recipe with the variables
below; export them before launching.

    CUDA_DEVICE_MAX_CONNECTIONS=32 NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=64 NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128
    NVLINK_DOMAIN_SIZE=72 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NCCL_AVOID_RECORD_STREAMS=1
    TORCH_NCCL_HIGH_PRIORITY=1 USE_MNNVL=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer

BEAM_HF_MODEL_ID = "reflection/Beam-1.0-501B-A23B"
BEAM_HF_MODEL_REVISION = "06641076793dad51b8907f7eb2a14f4e08fd3ec8"  # pragma: allowlist secret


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


__all__ = ["beam_pretrain_64gpu_gb200_bf16_config"]
