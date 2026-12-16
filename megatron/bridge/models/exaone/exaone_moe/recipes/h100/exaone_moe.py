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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b690617f90af2419fcaf372dd31dda4a5712ce90/src/megatron/bridge/recipes/exaone/h100/exaone_moe.py

"""K-EXAONE 2.0 pretraining using MLM config types and MLM's training loop.

Early recipe: not yet tuned for performance. It recomputes the activations of every layer in
the backward pass (full recompute).

The recipe follows Bridge's exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config at
b690617f90af2419fcaf372dd31dda4a5712ce90, adapted to native MLM config ownership. No separate
Bridge package is required. It is a from-scratch mock training preset: model weights are not
downloaded. Constructing the recipe reads the Hugging Face config of
LGAI-EXAONE/K-EXAONE-2.0-750B-A37B (or its cached copy), and training loads that repository's
tokenizer, whose 153,600 tokens size the embedding, as in Bridge.

Replace cfg.data with K-EXAONE-tokenized data to train on real data.

Launch with MLM's examples/bridge/recipes/run_recipe.py. On each of the 64 nodes, for example:

    MODULE=megatron.bridge.models.exaone.exaone_moe.recipes.h100.exaone_moe
    python -m torch.distributed.run --nnodes=64 --nproc-per-node=8 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config

The pipeline layout is written for 16 pipeline stages. Bridge's runner rebuilds it when
pipeline_model_parallel_size or virtual_pipeline_model_parallel_size is overridden; MLM's
does not, so set model.transformer.pipeline_model_parallel_layout to match any other split.

Native configs carry no process environment. Bridge launches this recipe with the variables
below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1

Also export CUDA_DEVICE_MAX_CONNECTIONS=1, as Megatron-LM requires for tensor parallelism on
Hopper: with it unset, DeepEP's dispatch can hang while the backward pass recomputes a layer.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer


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


__all__ = ["exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config"]
