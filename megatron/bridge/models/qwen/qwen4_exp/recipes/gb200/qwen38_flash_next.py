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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b690617f90af2419fcaf372dd31dda4a5712ce90/src/megatron/bridge/recipes/qwen/gb200/qwen38_flash_next.py

"""EARLY, UNOPTIMIZED Qwen3.8-Flash-Next text training with frozen n-gram tables and Muon.

The recipe follows Bridge's recipe of the same name at
b690617f90af2419fcaf372dd31dda4a5712ce90, adapted to native MLM config ownership.
No separate Bridge package is required. It trains the text-only model of
Qwen/Qwen3.8-Flash-Next; constructing it reads that repository's Hugging Face config
at a pinned revision, not its weights.

Run it with MLM's examples/bridge/recipes/run_recipe.py on 32 GB200 GPUs, for example
on each of 8 nodes:

    MODULE=megatron.bridge.models.qwen.qwen4_exp.recipes.gb200.qwen38_flash_next
    RECIPE=qwen38_flash_next_text_frozen_ngram_pretrain_32gpu_gb200_bf16_muon_config
    python -m torch.distributed.run --nnodes=8 --nproc-per-node=4 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py --recipe $MODULE:$RECIPE \\
        checkpoint.pretrained_checkpoint=<imported text-only checkpoint>

Training starts a fresh optimizer from the weights of a text-only Megatron checkpoint.
Import one at the recipe's pinned revision with examples/bridge/conversion/run_conversion.py
import --text-only --hf-revision <revision>. Bridge can also initialize from a Hugging
Face snapshot directory; MLM's training cannot. Set the blend in cfg.data.dataset to
train on indexed text; without one, the recipe trains on mock data.

MLM's tokenizer config cannot pin a revision, so the tokenizer comes from hf_path's
default revision. Pass a local snapshot as hf_path to pin both the config and the
tokenizer.

Native configs carry no process environment. Bridge measured this recipe with
OMP_NUM_THREADS=8; export it before launching.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.common.recipes.optimizer_utils import (
    distributed_muon_with_cosine_annealing,
)
from megatron.training.config import PretrainConfigContainer


def qwen38_flash_next_text_frozen_ngram_pretrain_32gpu_gb200_bf16_muon_config(
    *, hf_path: str = "Qwen/Qwen3.8-Flash-Next"
) -> PretrainConfigContainer:
    """Return the EARLY, UNOPTIMIZED 4K frozen n-gram Muon recipe for 32 GB200 GPUs.

    Uses TP2 with sequence parallelism, EP32/ETP1, HybridEP and fused MoE operations
    with natural routing. Only the hashed n-gram tables of the per-layer embedding are
    frozen and sharded across expert-parallel ranks; its projections, norms and
    convolution stay trainable.

    Muon uses layer-wise distribution and full-matrix, duplicated tensor-parallel
    orthogonalization; non-matrix and embedding weights use its Adam fallback. The
    30-update schedule (five-step learning-rate warmup) is for performance bring-up,
    not convergence; updates 21-30 are the timing window. CUDA graphs, recomputation,
    checkpoint saving and evaluation stay disabled.

    Args:
        hf_path: Public model ID or local snapshot with the config and tokenizer
            assets. Supply the pretrained weights separately at launch.

    Returns:
        Text-only training configuration with frozen EP-sharded n-gram tables.
    """
    revision = "de4b8e4d43b917e7706784d8bb445c9af86a3540"
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        hf_path, revision=revision, text_only=True
    ).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.ple_freeze_ngram_embeddings = True
    transformer.ple_embedding_sharding = "ep"
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.expert_model_parallel_size = 32
    transformer.gradient_accumulation_fusion = True
    transformer.bias_activation_fusion = True
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_permute_fusion_into_hybridep = True
    transformer.moe_router_fusion = True
    transformer.moe_aux_loss_coeff = 0.0
    transformer.calculate_per_token_loss = True
    cfg.train.train_iters = 30
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_iters = 0
    cfg.validation.eval_interval = cfg.train.train_iters + 1
    cfg.optimizer, cfg.scheduler = distributed_muon_with_cosine_annealing(
        muon_momentum=0.95,
        muon_use_nesterov=True,
        muon_scale_mode="unit_rms_norm",
        muon_fp32_matmul_prec="medium",
        muon_num_ns_steps=5,
        muon_tp_mode="duplicated",
        muon_extra_scale_factor=0.2,
        muon_scalar_optimizer="adam",
        lr_warmup_iters=5,
        lr_decay_iters=cfg.train.train_iters,
        weight_decay=0.0,
        max_lr=1e-4,
        min_lr=1e-4,
        clip_grad=1.0,
    )
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.muon_split_qkv = False
    # Bridge's dist_muon resolves to these three: Muon distributed layer-wise (each matrix is
    # updated on one data-parallel rank) with use_distributed_optimizer off, in Bridge's
    # compact buffer layout.
    cfg.optimizer.use_distributed_optimizer = False
    cfg.optimizer.use_layer_wise_distributed_optimizer = True
    cfg.optimizer.layer_wise_param_layout = "compact"
    cfg.scheduler.lr_decay_style = "constant"
    cfg.ddp.overlap_grad_reduce = False
    # Must be False with calculate_per_token_loss.
    cfg.ddp.average_in_collective = False
    cfg.data.dataset.split = "100,0,0"
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.checkpoint.save_interval = 0
    cfg.checkpoint.finetune = True
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.logger.log_throughput_to_tensorboard = True
    cfg.logger.tensorboard_dir = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg
