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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b690617f90af2419fcaf372dd31dda4a5712ce90/src/megatron/bridge/recipes/inkling/gb200/inkling2.py

"""Inkling 2 Small GB200 text pretraining using MLM config types and MLM's training loop.

The recipe follows the Megatron Bridge recipe of the same name at
b690617f90af2419fcaf372dd31dda4a5712ce90, adapted to native MLM config ownership. No separate
Bridge package is required. It is a bounded 100-iteration text run on mock data, with the image
encoder and its projection frozen: text batches never run them. Constructing the recipe reads the
Hugging Face config of thinkingmachines/Inkling-2-Small; no weights are downloaded. Training
loads the release's tokenizer with <|endoftext|> as the end-of-document token, as in Bridge.

Launch with MLM's examples/bridge/recipes/run_recipe.py. On each of the 32 nodes, for example:

    MODULE=megatron.bridge.models.inkling.inkling2.recipes.gb200.inkling2
    python -m torch.distributed.run --nnodes=32 --nproc-per-node=4 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:inkling2_small_pretrain_128gpu_gb200_bf16_config

As in Bridge, the 3e-5 peak learning rate assumes the run continues the released model from its
imported checkpoint (checkpoint.pretrained_checkpoint; the recipe leaves it unset). The recipe's
model takes the tokenizer's vocabulary (200,064 rows), and an imported checkpoint has the
release's 201,024 rows, so set cfg.model.vocab_size = 201024 to load one. Replace cfg.data to
train on tokenized data.

Native configs carry no process environment. Bridge launches this recipe with the variables
below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=32 NVLINK_DOMAIN_SIZE=72 USE_MNNVL=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.inkling.inkling2.inkling2_tokenizer import inkling2_tokenizer_metadata
from megatron.training.config import PretrainConfigContainer

_MODEL_ID = "thinkingmachines/Inkling-2-Small"


def inkling2_small_pretrain_128gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Inkling 2 Small BF16 text pretraining recipe for 128 GB200 GPUs (TP1, PP2, EP32).

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    Each pipeline stage is 64 GPUs in one NVL72 domain, with two EP32 groups that dispatch the
    experts with HybridEP. The stages hold 26 and 22 decoder blocks.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    # As in Bridge, the embedding and output layer take the tokenizer's vocabulary (200,058
    # tokens, padded to 200,064 rows), not the release's 201,024; MLM binds it at startup.
    cfg.model.vocab_size = None
    # Later blocks cost more and the last stage also computes the loss, so the first stage holds
    # more blocks.
    cfg.model.hybrid_layer_pattern = "|".join("*E" * blocks for blocks in (26, 22))
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.pipeline_model_parallel_size = 2
    transformer.expert_model_parallel_size = 32
    # Run the AttnRes mixtures, short convolutions, clips and SiTU activations as compiled, fused
    # kernels.
    transformer.inkling2_compile_ops = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 3e-5
    cfg.optimizer.min_lr = 3e-6
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    # Bridge's recipe turns on the precision-aware optimizer with FP32 master weights and moments;
    # with FP8 off, Bridge keeps the master weights in the distributed optimizer. Since #10043,
    # Megatron-LM keeps them in Transformer Engine's FusedAdam, where the gradient norm fails on
    # Inkling 2's mixed BF16/FP32 gradients (Core bug, fix in #10375). Turned off, the optimizer
    # takes Bridge's path, with the same numerics and memory.
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 40
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.tokenizer.metadata_path = inkling2_tokenizer_metadata()
    # The metadata selects Inkling2MegatronTokenizer, a non-core class that build_tokenizer refuses otherwise.
    cfg.tokenizer.trust_remote_class = True
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


__all__ = ["inkling2_small_pretrain_128gpu_gb200_bf16_config"]
