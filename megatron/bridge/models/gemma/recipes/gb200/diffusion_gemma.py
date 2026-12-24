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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/80fc68fa221d39099dcd4359751eceabe3778f68/src/megatron/bridge/recipes/diffusion_gemma/diffusion_gemma.py
# Source license: Apache-2.0.

"""DiffusionGemma 26B-A4B block-diffusion SFT, with MLM config types and MLM's training loop.

The settings follow Megatron Bridge's ``diffusion_gemma_26b_sft_config``: one 8-GPU node, EP=8,
BF16, full per-layer recompute, self-conditioning with probability 0.5 and the clean-target encoder
loss. Train it with ``pretrain_diffusion_gemma(config, data)``
(``megatron.bridge.models.gemma.diffusion_gemma.training``), not
``examples/bridge/recipes/run_recipe.py``, which builds GPT datasets.

Fine-tuning starts from the released weights: convert the Hugging Face checkpoint to torch_dist
(``AutoBridge.import_ckpt``, or ``examples/bridge/conversion/convert.sh``) and set
``cfg.checkpoint.pretrained_checkpoint`` to it. The first launch, whose load directory has no
checkpoint yet, loads those weights only (iteration 0, a new optimizer); restarts resume the run's
own checkpoint with its iteration and optimizer state. Constructing the recipe reads the Hugging
Face model config.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.gemma.diffusion_gemma.data import DiffusionGemmaDataConfig
from megatron.training.config import PretrainConfigContainer

HF_MODEL_ID = "google/diffusiongemma-26B-A4B-it"


def diffusion_gemma_26b_sft_config(hf_model_path: str = HF_MODEL_ID) -> PretrainConfigContainer:
    """Return the DiffusionGemma 26B-A4B block-diffusion SFT recipe as native MLM configuration."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(hf_model_path).get_model_config()
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 1
    transformer.pipeline_model_parallel_size = 1
    transformer.context_parallel_size = 1
    transformer.expert_model_parallel_size = 8
    transformer.expert_tensor_parallel_size = 1
    transformer.sequence_parallel = False
    # Full per-layer recompute keeps long multimodal prompts within memory; the single-pass forward
    # replays exactly under it.
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    # Device-side expert group sizes: no host sync per MoE layer, bitwise-identical results.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_aux_loss_coeff = 0.0

    cfg.model.diffusion_loss_variant = "base-sft"
    cfg.model.diffusion_self_conditioning_prob = 0.5
    cfg.model.diffusion_decoder_loss_weight = 1.0
    cfg.model.diffusion_encoder_loss_weight = 1.0

    cfg.train.train_iters = 1000
    cfg.train.global_batch_size = 8
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 100
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 5e-5
    cfg.optimizer.min_lr = 5e-6
    cfg.optimizer.weight_decay = 0.0
    # Megatron Bridge's recipe keeps Megatron Core's Adam beta2, not _pretrain_common's 0.95.
    cfg.optimizer.adam_beta2 = 0.999
    cfg.scheduler.lr_warmup_iters = 20
    cfg.scheduler.lr_decay_iters = 1000
    cfg.scheduler.lr_decay_style = "cosine"
    cfg.scheduler.start_weight_decay = 0.0
    cfg.scheduler.end_weight_decay = 0.0
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    # As in Megatron Bridge's recipe: a text-only microbatch leaves the trainable vision tower
    # without gradients, and overlapped reduction waits for every parameter of a bucket.
    cfg.ddp.overlap_grad_reduce = False
    cfg.optimizer.overlap_param_gather = False
    cfg.checkpoint.save_interval = 100

    # DiffusionGemma brings its own datasets (see diffusion_gemma_data_config).
    cfg.data.dataset = None
    cfg.data.dataloader.dataloader_type = "cyclic"
    cfg.data.dataloader.num_workers = 0
    cfg.data.dataloader.persistent_workers = False
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.transformer.text_config.vocab_size
    return cfg


def diffusion_gemma_data_config(
    train_path: str | None = None,
    validation_path: str | None = None,
    test_path: str | None = None,
    hf_processor_path: str = HF_MODEL_ID,
) -> DiffusionGemmaDataConfig:
    """Return the recipe's data: JSONL split files, or synthetic examples without ``train_path``."""
    return DiffusionGemmaDataConfig(
        train_path=train_path,
        validation_path=validation_path,
        test_path=test_path,
        hf_processor_path=hf_processor_path if train_path is not None else None,
    )


__all__ = ["HF_MODEL_ID", "diffusion_gemma_26b_sft_config", "diffusion_gemma_data_config"]
