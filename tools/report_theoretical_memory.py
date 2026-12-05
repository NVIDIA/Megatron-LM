# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

"""Computes theoretical memory footprint for model training without instantiating
a model and running training iterations on GPU(s)."""

from megatron.training.argument_utils import (
    gpt_config_from_args,
    gpt_data_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_and_validate_args
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.initialize import initialize_megatron
from megatron.training.theoretical_memory_usage import report_theoretical_memory

if __name__ == "__main__":
    args = parse_and_validate_args()
    # No tokenizer is built, so the vocabulary size must come from --vocab-size.
    model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=False)
    set_run_config(
        pretrain_cfg_container_from_args(args, model_cfg, data_cfg=gpt_data_config_from_args(args))
    )
    initialize_megatron(allow_no_cuda=True, skip_mpu_initialization=True, build_tokenizer=False)

    report_theoretical_memory(
        get_run_config(), sequence_length=args.seq_length, micro_batch_size=args.micro_batch_size,
        data_parallel_size=args.data_parallel_size, world_size=args.world_size, verbose=True,
    )
