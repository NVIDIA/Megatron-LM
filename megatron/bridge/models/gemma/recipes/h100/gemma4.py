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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b690617f90af2419fcaf372dd31dda4a5712ce90/src/megatron/bridge/recipes/gemma/h100/gemma4.py

"""Gemma 4 E4B pretraining recipe using MLM config types and MLM's training loop.

The recipe follows Bridge's H100 Gemma 4 recipe of the same name at
b690617f90af2419fcaf372dd31dda4a5712ce90, adapted to native MLM config ownership.
No separate Bridge package is required. Constructing the recipe reads only the
Hugging Face config of google/gemma-4-E4B-it (or its cached copy); no weights are
downloaded. That checkpoint is a vision-language model; as in Bridge, the recipe
builds its dense language model. It is a from-scratch mock training preset with a
NullTokenizer the size of the checkpoint's 262,144-token vocabulary.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

Run the recipe with MLM's examples/bridge/recipes/run_recipe.py, launched with
torch.distributed.run on 8 GPUs (its docstring explains why 2 are not enough):

    --recipe megatron.bridge.models.gemma.recipes.h100.gemma4:<recipe name>

Native configs carry no process environment. Bridge launches this recipe with
the variables below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

import os

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer


def gemma4_e4b_pretrain_2gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Gemma 4 E4B, the dense language model of gemma-4-E4B-it.

    Architecture: 42 layers, hidden size 2560, five sliding-window layers per global layer, dual
    RoPE, per-layer embeddings, and the last 18 layers reusing earlier layers' keys and values.
    The dense layers use the local (non-Transformer Engine) layer spec.

    Parallelism: TP=2 with sequence parallelism, PP=1, 4096-token sequences.

    Memory: sequence parallelism and selective ``core_attn`` recompute keep the peak at
    about 67 GB per GPU on 8 H100 80GB GPUs (TP=2, DP=4). On 2 GPUs (DP=1) the
    distributed optimizer cannot shard the FP32 main parameters and Adam moments,
    which adds about 34 GB per GPU and exceeds an 80 GB H100; train on 8 GPUs or
    reduce optimizer memory, for example with optimizer CPU offload.
    """
    cfg = _pretrain_common()
    # gemma-4-E4B-it is a vision-language checkpoint. As in Bridge, build its language model only:
    # the Gemma 4 bridge converts the text model while GEMMA4_CONVERSION_MODE is "text".
    conversion_mode = os.environ.get("GEMMA4_CONVERSION_MODE")
    os.environ["GEMMA4_CONVERSION_MODE"] = "text"
    try:
        cfg.model = AutoBridge.from_hf_pretrained("google/gemma-4-E4B-it").get_model_config()
    finally:
        if conversion_mode is None:
            del os.environ["GEMMA4_CONVERSION_MODE"]
        else:
            os.environ["GEMMA4_CONVERSION_MODE"] = conversion_mode
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.transformer_impl = "local"
    transformer.masked_softmax_fusion = False
    transformer.gradient_accumulation_fusion = False
    # The local spec's unfused attention keeps every layer's s x s scores; recompute it.
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["core_attn"]
    transformer.offload_modules = None
    cfg.model.seq_length = 4096
    cfg.train.train_iters = 1000
    cfg.train.global_batch_size = 8
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 200
    cfg.validation.eval_iters = 10
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 100
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    # Like Bridge, keep the checkpoint's vocabulary for the mock data's tokenizer.
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg
