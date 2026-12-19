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

"""Layout shared by the Qwen4-35B-A3B recipes: frozen, EP-sharded n-gram tables.

Constructing it reads the Hugging Face config of Qwen/Qwen4-35B-A3B at a pinned revision,
not its weights. Training starts a fresh optimizer from the weights of a Megatron
checkpoint; import one at that revision with examples/bridge/conversion/run_conversion.py
import --hf-revision <revision>, adding --text-only for the text model.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def _frozen_ngram_pretrain_config(hf_path: str, *, text_only: bool) -> PretrainConfigContainer:
    """Build the shared layout; the caller sets ``cfg.forward_step``.

    TP1 and EP32/ETP1, 1,024-token mock token IDs drawn from the model vocabulary, AdamW
    and a 100-update bring-up schedule. Only the hashed n-gram tables of the per-layer
    embedding are frozen and sharded across expert-parallel ranks; its projections, norms
    and convolution stay trainable. Checkpoint saving and evaluation stay disabled.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        hf_path, revision=REVISION, text_only=text_only
    ).get_model_config()
    cfg.model.seq_length = 4096
    cfg.data.dataset.sequence_length = 1024
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.ple_freeze_ngram_embeddings = True
    transformer.ple_embedding_sharding = "ep"
    transformer.tensor_model_parallel_size = 1
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.calculate_per_token_loss = True
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_iters = 0
    cfg.validation.eval_interval = cfg.train.train_iters + 1
    cfg.optimizer.lr = 1e-5
    cfg.optimizer.min_lr = 1e-6
    cfg.scheduler.lr_warmup_iters = 10
    # Fixed when the recipe is built, so overriding train_iters keeps the decay horizon.
    cfg.scheduler.lr_decay_iters = cfg.train.train_iters
    # Must be False with calculate_per_token_loss.
    cfg.ddp.average_in_collective = False
    cfg.data.dataset.split = "100,0,0"
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.checkpoint.save_interval = 0
    cfg.checkpoint.finetune = True
    cfg.logger.log_interval = 1
    cfg.logger.tensorboard_dir = None
    return cfg
