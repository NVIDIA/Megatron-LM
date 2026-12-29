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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/7ba8133b3ea091f6a528d9b5c5d84b7315a7fa9d/src/megatron/bridge/recipes/gpt_oss/h100/gpt_oss.py

"""GPT-OSS pretraining recipes using MLM config types and MLM's training loop.

Each recipe follows Bridge's H100 GPT-OSS recipe of the same name at
7ba8133b3ea091f6a528d9b5c5d84b7315a7fa9d, adapted to native MLM config ownership.
No separate Bridge package is required. Constructing a recipe reads only the
Hugging Face config of openai/gpt-oss-20b or openai/gpt-oss-120b (or its cached
copy); no weights are downloaded. These are from-scratch mock training presets
with a 32000-token NullTokenizer, not the released checkpoints' vocabulary.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

Run a recipe with MLM's examples/bridge/recipes/run_recipe.py, launched with
torch.distributed.run on the recipe's GPU count:

    --recipe megatron.bridge.models.gpt_oss.recipes.h100.gpt_oss:<recipe name>

Native configs carry no process environment. Bridge launches these recipes
with the variables below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer


def gpt_oss_20b_pretrain_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for GPT-OSS 20B variant.

    Recommended parallelism: TP=2, PP=4, EP=4
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("openai/gpt-oss-20b").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 2
    transformer.pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 4
    transformer.expert_tensor_parallel_size = 1
    transformer.sequence_parallel = True
    # Keep context-parallel overrides working: per-token loss across CP ranks, and all-to-all
    # CP communication, which TE attention needs with learnable softmax.
    transformer.calculate_per_token_loss = True
    transformer.cp_comm_type = "a2a"
    transformer.attention_backend = None
    # Bridge's moe_hybridep_num_sms, under its current Core name.
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.train.train_iters = 1000000
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 2000
    # Must be False with calculate_per_token_loss.
    cfg.ddp.average_in_collective = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def gpt_oss_120b_pretrain_64gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for GPT-OSS 120B variant.

    Recommended parallelism: TP=2, PP=4, EP=16
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("openai/gpt-oss-120b").get_model_config()
    # Bridge trains on its 32000-token NullTokenizer; MLM sizes the vocabulary from it at startup.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 2
    transformer.pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 16
    transformer.expert_tensor_parallel_size = 1
    transformer.sequence_parallel = True
    # Keep context-parallel overrides working: per-token loss across CP ranks, and all-to-all
    # CP communication, which TE attention needs with learnable softmax.
    transformer.calculate_per_token_loss = True
    transformer.cp_comm_type = "a2a"
    transformer.attention_backend = None
    # Bridge's moe_hybridep_num_sms, under its current Core name.
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.train.train_iters = 1000000
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 2000
    # Must be False with calculate_per_token_loss.
    cfg.ddp.average_in_collective = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def gpt_oss_20b_pretrain_16gpu_h100_fp8cs_config() -> PretrainConfigContainer:
    """Return a pre-training config for GPT-OSS 20B with Hopper FP8 current scaling."""
    cfg = gpt_oss_20b_pretrain_16gpu_h100_bf16_config()
    # Bridge's bf16_with_fp8_current_scaling_mixed: FP8 per-tensor current scaling with the first
    # and last layers in BF16, and parameters gathered in FP8.
    cfg.model.fp8 = "hybrid"
    cfg.model.fp8_recipe = "tensorwise"
    cfg.model.first_last_layers_bf16 = True
    cfg.model.moe_router_padding_for_quantization = True
    cfg.ddp.fp8_param_gather = True
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg
