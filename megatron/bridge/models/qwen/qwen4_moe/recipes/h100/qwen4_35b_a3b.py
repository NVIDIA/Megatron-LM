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

"""EARLY, UNOPTIMIZED Qwen4-35B-A3B training with frozen n-gram tables on H100.

Two recipes share one layout for 32 H100 GPUs: the text-only model of Qwen/Qwen4-35B-A3B,
and its image + text model on synthetic images. Constructing either reads that
repository's Hugging Face config at a pinned revision, not its weights.

Run one with MLM's examples/bridge/recipes/run_recipe.py, for example on each of 4 nodes:

    MODULE=megatron.bridge.models.qwen.qwen4_moe.recipes.h100.qwen4_35b_a3b
    RECIPE=qwen4_35b_a3b_text_frozen_ngram_pretrain_32gpu_h100_bf16_config
    python -m torch.distributed.run --nnodes=4 --nproc-per-node=8 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py --recipe $MODULE:$RECIPE \\
        checkpoint.pretrained_checkpoint=<imported checkpoint>

Training starts a fresh optimizer from the weights of a Megatron checkpoint. Import one at
the recipes' pinned revision with examples/bridge/conversion/run_conversion.py import
--hf-revision <revision>, adding --text-only for the text recipe. On 80 GB GPUs import with
--tp 2 (--ep 4 on 8 GPUs): at TP1 the n-gram table does not fit while it is copied in.

Both recipes train on mock token IDs drawn from the model vocabulary, so they need no
tokenizer files. The released tokenizer is custom code (trust_remote_code); to train on
indexed text, replace cfg.data and cfg.tokenizer together.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer


def _frozen_ngram_pretrain_config(hf_path: str, *, text_only: bool) -> PretrainConfigContainer:
    """Build the layout both recipes share; the caller sets ``cfg.forward_step``."""
    revision = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        hf_path, revision=revision, text_only=text_only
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


def qwen4_35b_a3b_text_frozen_ngram_pretrain_32gpu_h100_bf16_config(
    *, hf_path: str = "Qwen/Qwen4-35B-A3B"
) -> PretrainConfigContainer:
    """Return the EARLY, UNOPTIMIZED 1K frozen n-gram AdamW recipe for 32 H100 GPUs.

    Uses TP1 and EP32/ETP1 with the all-to-all token dispatcher, natural routing and the
    router's auxiliary loss. Only the hashed n-gram tables of the per-layer embedding are
    frozen and sharded across expert-parallel ranks; its projections, norms and
    convolution stay trainable. Each rank then holds 8 of the 256 experts and 1/32 of the
    160M-row n-gram table.

    Sequences are 1,024 tokens. At 4,096 this layout runs out of 80 GB in the first
    forward pass; the model itself accepts up to cfg.model.seq_length tokens.

    The 100-update schedule is for bring-up, not convergence or performance. Pipeline
    parallelism is not supported by this model yet. Context parallelism is, for the text
    model at TP=1, and has been checked on a small proxy only; this recipe does not use
    it. Recomputation, checkpoint saving and evaluation stay disabled.

    Args:
        hf_path: Public model ID or local snapshot with the config. Supply the
            pretrained weights separately at launch.

    Returns:
        Text-only training configuration with frozen EP-sharded n-gram tables.
    """
    cfg = _frozen_ngram_pretrain_config(hf_path, text_only=True)
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def qwen4_35b_a3b_synthetic_image_text_frozen_ngram_pretrain_32gpu_h100_bf16_config(
    *, hf_path: str = "Qwen/Qwen4-35B-A3B"
) -> PretrainConfigContainer:
    """Return the EARLY, UNOPTIMIZED image + text bring-up recipe for 32 H100 GPUs.

    The layout, data and schedule are those of the text recipe, on the image + text
    model: the vision tower and its merger train along with the language model, and the
    n-gram tables stay frozen. MLM's native entrypoint has no image dataset, so the
    recipe's forward step overwrites 198 tokens of every 1,024-token mock text sample
    with the block of one 448 x 448 synthetic image and supplies that image's pixels.

    The images are unrelated to the text and the loss covers text targets only. The
    recipe shows that image + text training runs and saves; it does not train the model
    on images. For that, replace cfg.data with a loader that yields visual_inputs and
    set cfg.forward_step to megatron.training.forward_steps.vlm_step:forward_step.

    Args:
        hf_path: Public model ID or local snapshot with the config. Supply the
            pretrained weights separately at launch.

    Returns:
        Image + text training configuration with frozen EP-sharded n-gram tables.
    """
    cfg = _frozen_ngram_pretrain_config(hf_path, text_only=False)
    cfg.forward_step = "megatron.bridge.models.qwen.qwen4_moe.synthetic_image_step:forward_step"
    return cfg


__all__ = [
    "qwen4_35b_a3b_synthetic_image_text_frozen_ngram_pretrain_32gpu_h100_bf16_config",
    "qwen4_35b_a3b_text_frozen_ngram_pretrain_32gpu_h100_bf16_config",
]
