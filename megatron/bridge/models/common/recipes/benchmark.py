# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#
# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0.
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/_common.py

"""Opt-in synthetic throughput measurements for native pretraining recipes."""

from megatron.training.config import PretrainConfigContainer, TokenizerConfig


def apply_benchmark_defaults(cfg: PretrainConfigContainer) -> None:
    """Switch a GPT pretraining config to a short mock run, preserving its model shape."""
    if cfg.model.vocab_size is None:
        raise ValueError("Set the model vocabulary before applying benchmark defaults")
    cfg.tokenizer = TokenizerConfig(
        tokenizer_type="NullTokenizer", vocab_size=cfg.tokenizer.vocab_size or cfg.model.vocab_size
    )
    cfg.data.dataset.blend = None
    cfg.data.dataset.blend_per_split = None
    cfg.data.dataset.sequence_length = cfg.model.seq_length
    cfg.data.dataset_type = None  # Native DataConfig selects MockGPTDataset without a blend.
    if cfg.model.transformer.num_moe_experts:
        cfg.model.transformer.moe_router_force_load_balancing = True

    cfg.train.train_iters = 50
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.scheduler.lr_decay_iters = cfg.train.train_iters
    cfg.scheduler.lr_warmup_iters = 10
    cfg.validation.eval_iters = 0
    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.logger.tensorboard_dir = None
    cfg.ddp.check_for_nan_in_grad = False
    cfg.ddp.check_for_large_grads = False
    cfg.rerun_state_machine.check_for_nan_in_loss = False
