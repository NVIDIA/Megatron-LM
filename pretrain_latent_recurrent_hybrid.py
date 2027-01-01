# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
"""Pretrain a latent-recurrent (looped) Hybrid model.

Reuse the upstream hybrid training pipeline with a recurrent model builder.
"""

import time
from functools import partial

_PROGRAM_START_TIME = time.time()

import pretrain_hybrid as hybrid  # isort: skip

from megatron.core.enums import ModelType
from megatron.training import inprocess_restart, pretrain, set_startup_timestamps
from megatron.training.argument_utils import (
    gpt_data_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_and_validate_args
from megatron.training.global_vars import set_run_config
from megatron.training.losses import build_loss_func
from megatron.training.models.latent_recurrent_hybrid import (
    add_latent_recurrent_args,
    latent_recurrent_hybrid_config_from_args,
)


def _extra_args_provider(parser):
    if hybrid.has_nvidia_modelopt:
        hybrid.add_modelopt_args(parser)
    return add_latent_recurrent_args(parser)


if __name__ == "__main__":
    _MAIN_ENTRY_TIME = time.time()
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=_MAIN_ENTRY_TIME)

    # Temporary for transition to core datasets
    setattr(hybrid.train_valid_test_datasets_provider, "is_distributed", True)

    # Optionally enable inprocess restart on pretrain
    pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    args = parse_and_validate_args(
        extra_args_provider=_extra_args_provider,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
    )
    model_cfg = latent_recurrent_hybrid_config_from_args(args)
    full_config = pretrain_cfg_container_from_args(
        args, model_cfg, data_cfg=gpt_data_config_from_args(args)
    )
    if hybrid.has_nvidia_modelopt and hybrid.should_use_modelopt_config(args):
        hybrid.apply_modelopt_model_config(full_config.model, args)
        full_config.distillation = hybrid.distillation_config_from_args(args, full_config.model)
    set_run_config(full_config)
    pretrain(
        full_config,
        hybrid.train_valid_test_datasets_provider,
        ModelType.encoder_or_decoder,
        partial(hybrid.forward_step, loss_func=build_loss_func(full_config)),
        store=store,
    )
