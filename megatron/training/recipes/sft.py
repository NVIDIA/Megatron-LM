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

# Dataset defaults: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/recipes/utils/dataset_utils.py

"""Editable SFT recipe defaults using native training and loader configs."""

from pathlib import Path

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig
from megatron.training.config import (
    CheckpointConfig,
    DataConfig,
    DataloaderConfig,
    LoggerConfig,
    PretrainConfigContainer,
    RNGConfig,
    SchedulerConfig,
    TokenizerConfig,
    TrainingConfig,
    ValidationConfig,
)


def _sft_common() -> PretrainConfigContainer:
    """Return a fresh SFT template; recipes supply the model and tokenizer before use.

    Data preparation is deferred until training. Dataset settings stay in Bridge;
    loader, tokenizer, training and optimizer settings use MLM's native classes.
    This helper does not construct runtime assets or validate/finalize the recipe.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import PromptCompletionSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    run_dir = Path.cwd() / "nemo_experiments" / "default"
    return PretrainConfigContainer(
        model=None,  # Filled by the model-specific recipe.
        train=TrainingConfig(train_iters=1000, global_batch_size=128, micro_batch_size=1),
        validation=ValidationConfig(eval_interval=100, eval_iters=32),
        optimizer=OptimizerConfig(
            optimizer="adam",
            lr=5e-6,
            min_lr=0.0,
            weight_decay=0.1,
            adam_beta1=0.9,
            adam_beta2=0.98,
            adam_eps=1e-8,
            use_distributed_optimizer=True,
            clip_grad=1.0,
        ),
        scheduler=SchedulerConfig(
            lr_decay_style="cosine",
            lr_warmup_iters=50,
            lr_decay_iters=None,
            override_opt_param_scheduler=True,
        ),
        ddp=DistributedDataParallelConfig(check_for_nan_in_grad=True, grad_reduce_in_fp32=True),
        data=DataConfig(
            dataset=GPTSFTDatasetConfig(
                seq_length=2048,
                hf_dataset=HFDatasetSourceConfig(dataset_name="squad"),
                hf_validation_proportion=0.1,
                do_test=False,
                preprocessing=PromptCompletionSFTPreprocessingConfig(
                    prompt_column="input", completion_column="output", separator=" "
                ),
                enable_offline_packing=True,
                offline_packing_specs=PackedSequenceSpecs(
                    packed_sequence_size=2048, pad_seq_to_mult=1
                ),
                dataset_kwargs={"pad_to_max_length": True},
                seed=5678,
            ),
            dataloader=DataloaderConfig(
                dataloader_type="cyclic", num_workers=1, persistent_workers=False
            ),
        ),
        tokenizer=TokenizerConfig(tokenizer_type="HuggingFaceTokenizer"),
        logger=LoggerConfig(
            log_interval=1, tensorboard_dir=str(run_dir / "tb_logs"), log_timers_to_tensorboard=True
        ),
        checkpoint=CheckpointConfig(
            save_interval=100,
            save=str(run_dir / "checkpoints"),
            load=str(run_dir / "checkpoints"),
            ckpt_format="torch_dist",
            fully_parallel_save=True,
        ),
        rng=RNGConfig(seed=5678),
    )
