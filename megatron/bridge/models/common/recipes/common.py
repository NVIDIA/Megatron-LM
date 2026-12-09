# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0.
# Source: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/recipes/common.py

"""Shared pretraining settings; model-specific recipes fill in the model and tokenizer."""

import os

from megatron.bridge.models.common.recipes.optimizer_utils import (
    distributed_fused_adam_with_cosine_annealing,
)
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.training.config import (
    CheckpointConfig,
    DataConfig,
    DataloaderConfig,
    LoggerConfig,
    PretrainConfigContainer,
    RNGConfig,
    TokenizerConfig,
    TrainingConfig,
    ValidationConfig,
)


def _pretrain_common() -> PretrainConfigContainer:
    """Build a fresh, editable native pretraining template, matching Bridge's recipe pattern.

    The caller MUST set cfg.model and configure cfg.tokenizer before validation or
    training. Set model precision on cfg.model.transformer and data length on
    cfg.data.dataset.sequence_length. Every call creates fresh config sections.
    No validation/finalization, tokenizer downloads, directory creation or global
    initialization occurs here. Recipes can also edit the default checkpoint and
    TensorBoard paths under ./megatron_experiments/default.

    Returns:
        A PretrainConfigContainer with mock GPT data until a blend is supplied.
        cfg.data resolves the real/mock dataset class during runtime finalization.
    """
    run_dir = os.path.join(os.getcwd(), "megatron_experiments", "default")
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    optimizer, scheduler = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=500, lr_decay_iters=None, max_lr=3e-4, min_lr=3e-5
    )
    # Optimizer policy is authoritative; container finalization derives the DDP copies.
    optimizer.overlap_param_gather = True

    return PretrainConfigContainer(
        model=None,  # type: ignore[arg-type]  # Filled by the model-specific recipe before use.
        train=TrainingConfig(
            train_iters=300000,
            global_batch_size=32,
            micro_batch_size=2,
            manual_gc=True,
            manual_gc_interval=100,
            manual_gc_eval=True,
        ),
        validation=ValidationConfig(eval_interval=500, eval_iters=32),
        optimizer=optimizer,
        scheduler=scheduler,
        ddp=DistributedDataParallelConfig(
            check_for_nan_in_grad=True,
            grad_reduce_in_fp32=True,
            overlap_grad_reduce=True,
            average_in_collective=True,
            data_parallel_sharding_strategy="optim_grads_params",
        ),
        data=DataConfig(
            dataset=GPTDatasetConfig(
                random_seed=1234,
                sequence_length=4096,
                reset_attention_mask=False,
                reset_position_ids=False,
                eod_mask_loss=False,
                num_dataset_builder_threads=1,
                split="9999,8,2",
                create_attention_mask=False,
            ),
            dataloader=DataloaderConfig(data_sharding=True, dataloader_type="single"),
        ),
        logger=LoggerConfig(
            log_interval=10,
            tensorboard_dir=os.path.join(run_dir, "tb_logs"),
            log_timers_to_tensorboard=True,
        ),
        tokenizer=TokenizerConfig(tokenizer_type="HuggingFaceTokenizer"),
        checkpoint=CheckpointConfig(
            save_interval=500,
            save=checkpoint_dir,
            load=checkpoint_dir,
            ckpt_format="torch_dist",
            fully_parallel_save=True,
        ),
        rng=RNGConfig(seed=1234),
    )
