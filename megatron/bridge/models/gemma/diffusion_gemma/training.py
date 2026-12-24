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

"""Entry point that trains DiffusionGemma with MLM's training loop.

``megatron.training.api.pretrain`` builds GPT datasets, so DiffusionGemma brings its own dataset
provider and forward step and calls the training loop directly.
"""

from megatron.bridge.models.gemma.diffusion_gemma.data import (
    DiffusionGemmaDataConfig,
    diffusion_gemma_datasets_provider,
)
from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_config import (
    DiffusionGemmaModelConfig,
)
from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_step import forward_step
from megatron.core.enums import ModelType
from megatron.training.callbacks import Callback, CallbackManager
from megatron.training.config import PretrainConfigContainer
from megatron.training.global_vars import set_run_config
from megatron.training.training import pretrain as pretrain_loop


def pretrain_diffusion_gemma(
    config: PretrainConfigContainer,
    data: DiffusionGemmaDataConfig,
    callbacks: list[Callback] | CallbackManager | None = None,
) -> None:
    """Train DiffusionGemma on ``data`` with the block-diffusion SFT step.

    Args:
        config: MLM configuration with a ``DiffusionGemmaModelConfig`` model and no GPT dataset
            (``config.data.dataset`` is None; ``config.data.dataloader`` still applies).
        data: The DiffusionGemma data: JSONL split files, or synthetic examples.
        callbacks: Native MLM training callbacks.

    Raises:
        TypeError: If ``config`` or its model config has another type.
        ValueError: If ``config`` sets a GPT dataset, a training or evaluation micro-batch size
            other than one, or a checkpoint format other than torch_dist.
    """
    if not isinstance(config, PretrainConfigContainer):
        raise TypeError("config must be an MLM PretrainConfigContainer")
    if not isinstance(config.model, DiffusionGemmaModelConfig):
        raise TypeError("pretrain_diffusion_gemma requires a DiffusionGemmaModelConfig")
    if config.data.dataset is not None:
        raise ValueError(
            "DiffusionGemma brings its own data: set config.data.dataset to None and pass `data`"
        )
    if config.train.micro_batch_size != 1:
        raise ValueError(
            "DiffusionGemma examples have different prompt widths; use micro_batch_size=1"
        )
    if config.validation.eval_micro_batch_size not in (None, 1):
        raise ValueError(
            "DiffusionGemma examples have different prompt widths; use eval_micro_batch_size=1"
        )
    if config.checkpoint.ckpt_format != "torch_dist":
        raise ValueError("DiffusionGemma training supports torch_dist checkpoints")
    data.validate()
    transformer = config.model.transformer
    if transformer.max_seq_length_per_sample is None:
        # MLM sizes its startup kernel warmup from this; without a GPT dataset nothing fills it.
        transformer.max_seq_length_per_sample = data.max_sequence_length()
    config.validate()
    set_run_config(config)
    pretrain_loop(
        config,
        diffusion_gemma_datasets_provider(data),
        ModelType.encoder_or_decoder,
        forward_step,
        callbacks=callbacks,
    )


__all__ = ["pretrain_diffusion_gemma"]
