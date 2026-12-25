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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/exaone/h100/exaone_moe.py

"""K-EXAONE 2.0 LoRA on 128 H100 GPUs with MLM's training loop.

The recipe reads the Hugging Face config of LGAI-EXAONE/K-EXAONE-2.0-750B-A37B. Training
uses that model's tokenizer and SQuAD packed offline into 2,048-token rows. It runs for
100 iterations at a learning rate of 1e-4, training rank-8 adapters on the attention
projections of every decoder layer and the MTP layer. Set checkpoint.pretrained_checkpoint
to a torch_dist Megatron checkpoint of K-EXAONE 2.0 for the frozen base.
Adapter checkpoints are saved to and resumed from checkpoint.save and checkpoint.load.

Launch with MLM's examples/bridge/recipes/run_recipe.py on each of 16 nodes:

    MODULE=megatron.bridge.models.exaone.exaone_moe.recipes.h100.exaone_moe
    python -m torch.distributed.run --nnodes=16 --nproc-per-node=8 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config \\
        checkpoint.pretrained_checkpoint=<Megatron checkpoint of K-EXAONE 2.0>

The pipeline layout uses eight stages. Bridge's runner rebuilds the layout when
pipeline_model_parallel_size or virtual_pipeline_model_parallel_size is overridden.
Set model.transformer.pipeline_model_parallel_layout to match any other split in MLM.

Native configs carry no process environment. Bridge launches this recipe with the variables
below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1

Also export CUDA_DEVICE_MAX_CONNECTIONS=1 for tensor parallelism on Hopper.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _sft_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.peft import LoRAConfig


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


__all__ = ["exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config"]
