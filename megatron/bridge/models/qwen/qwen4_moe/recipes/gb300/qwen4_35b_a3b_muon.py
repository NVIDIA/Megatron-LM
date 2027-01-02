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

"""Qwen4-35B-A3B text-only packed SFT with distributed Muon on 16 GB300 GPUs.

Use the prepared packs, text checkpoint and launch command from ``qwen4_35b_a3b``
with these two substitutions.

    MODULE=megatron.bridge.models.qwen.qwen4_moe.recipes.gb300.qwen4_35b_a3b_muon
    RECIPE=qwen4_35b_a3b_text_128k_thd_sft_frozen_ngram_16gpu_gb300_bf16_muon_config
"""

from megatron.bridge.models.qwen.qwen4_moe.recipes.gb300 import qwen4_35b_a3b
from megatron.training.config import PretrainConfigContainer


def qwen4_35b_a3b_text_128k_thd_sft_frozen_ngram_16gpu_gb300_bf16_muon_config(
    *, hf_path: str = "Qwen/Qwen4-35B-A3B"
) -> PretrainConfigContainer:
    """Use Muon for trainable hidden matrices and AdamW for the remaining parameters.

    Use four packed rows per update and the same warmup and decay horizon as
    the AdamW recipe. The 5e-5 peak learning rate was tested on a short
    CoderForge run. Align the offline packs to 16 tokens for CP8. Batched
    Newton-Schulz requires ``emerging-optimizers>=0.3.0``.
    """
    cfg = qwen4_35b_a3b.qwen4_35b_a3b_text_128k_thd_sft_frozen_ngram_16gpu_gb300_bf16_config(
        hf_path=hf_path, context_parallel_size=8
    )
    # Keep grouped GEMMs, exposing each expert matrix separately for orthogonalization.
    cfg.model.transformer.expert_model_parallel_size = 16
    cfg.model.transformer.moe_single_grouped_weight = False
    opt = cfg.optimizer
    cfg.train.global_batch_size = 4
    opt.optimizer = "muon"
    opt.lr = 5e-5
    opt.min_lr = 5e-6
    # Distributed Muon assigns whole matrices to DP ranks. Compact avoids padding
    # the gradient buffer to the size of the largest shard on every rank.
    opt.use_distributed_optimizer = True
    opt.layer_wise_param_layout = "compact"
    opt.muon_nesterov = True
    opt.muon_scale_mode = "unit_rms_norm"
    opt.muon_extra_scale_factor = 0.2
    opt.muon_split_qkv = False
    opt.muon_tp_mode = "layer_sharded"
    # Batch up to one layer's 16 local experts per projection at EP16.
    opt.muon_ns_batch_size = 16
    return cfg
