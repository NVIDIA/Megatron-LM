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

"""Shared pretraining and SFT settings; recipes supply native model and data configs."""

import os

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
from megatron.training.models.base import ModelConfig
from megatron.training.recipes.utils.optimizer_utils import (
    distributed_fused_adam_with_cosine_annealing,
)


def _pretrain_common(
    model: ModelConfig,
    *,
    seq_length: int = 4096,
    tokenizer: TokenizerConfig | None = None,
    output_dir: str | os.PathLike | None = None,
) -> PretrainConfigContainer:
    """Build a fresh, editable native pretraining recipe without initializing runtime services.

    Unlike Bridge's template, the caller supplies a native model config (including
    transformer precision). The model and an explicitly supplied tokenizer are retained
    by reference; all other sections are new objects. No validation/finalization,
    tokenizer downloads, directory creation or global initialization occurs here.

    Args:
        model: GPT/Hybrid or another native builder-backed model config. Set its
            transformer precision and positional capacity in the model-specific recipe.
        seq_length: Dataset content length, independent of model positional capacity.
        tokenizer: Tokenizer configuration. If omitted, fill in
            cfg.tokenizer.tokenizer_model before running with the HF tokenizer.
        output_dir: Run directory for checkpoints and TensorBoard. Defaults to
            ./nemo_experiments/default, matching Bridge.

    Returns:
        A PretrainConfigContainer with mock GPT data until a blend is supplied.
        cfg.data resolves the real/mock dataset class during runtime finalization.
    """
    run_dir = (
        os.fspath(output_dir)
        if output_dir is not None
        else os.path.join(os.getcwd(), "nemo_experiments", "default")
    )
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    optimizer, scheduler = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=500, lr_decay_iters=None, max_lr=3e-4, min_lr=3e-5
    )
    # Optimizer policy is authoritative; container finalization derives the DDP copies.
    optimizer.overlap_param_gather = True

    return PretrainConfigContainer(
        model=model,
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
        ),
        data=DataConfig(
            dataset=GPTDatasetConfig(
                random_seed=1234,
                sequence_length=seq_length,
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
        tokenizer=(
            tokenizer
            if tokenizer is not None
            else TokenizerConfig(tokenizer_type="HuggingFaceTokenizer")
        ),
        checkpoint=CheckpointConfig(
            save_interval=500,
            save=checkpoint_dir,
            load=checkpoint_dir,
            ckpt_format="torch_dist",
            fully_parallel_save=True,
        ),
        rng=RNGConfig(seed=1234),
    )


def _sft_common(
    model: ModelConfig,
    *,
    data: DataConfig,
    tokenizer: TokenizerConfig | None = None,
    output_dir: str | os.PathLike | None = None,
) -> PretrainConfigContainer:
    """Build editable full-finetuning settings around an explicit native dataset.

    Uses Bridge's full-SFT training defaults, without importing its SQuAD
    preprocessing or offline-packing pipeline. The caller supplies the dataset,
    loader and sequence-length settings through ``data`` (for example, an
    SFTDatasetConfig for native messages JSONL). No data is downloaded or built.

    Args:
        model: Native model config, including transformer precision and capacity.
        data: Native data config, retained by reference like model and tokenizer.
            Recipes may edit these objects before runtime finalization.
        tokenizer: Tokenizer config suitable for the supplied SFT dataset. If
            omitted, configure the Hugging Face tokenizer before training.
        output_dir: Run directory for checkpoints and TensorBoard, as in
            _pretrain_common. Set cfg.checkpoint.pretrained_checkpoint to load
            initial pretrained weights; cfg.checkpoint.load is the resume path.

    Returns:
        An unfinalized PretrainConfigContainer for full-parameter SFT, without PEFT.
    """
    cfg = _pretrain_common(model, tokenizer=tokenizer, output_dir=output_dir)
    cfg.data = data
    cfg.train = TrainingConfig(train_iters=1000, global_batch_size=128, micro_batch_size=1)
    cfg.validation = ValidationConfig(eval_interval=100, eval_iters=32)
    cfg.optimizer, cfg.scheduler = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=50, lr_decay_iters=None, max_lr=5e-6, min_lr=0.0, adam_beta2=0.98
    )
    cfg.ddp = DistributedDataParallelConfig(check_for_nan_in_grad=True, grad_reduce_in_fp32=True)
    cfg.logger.log_interval = 1
    cfg.checkpoint.save_interval = 100
    cfg.rng = RNGConfig(seed=5678)
    return cfg
