# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Pretrain a spec-selected DiT on cached audio/video latents."""

import time

_PROGRAM_START_TIME = time.time()

from megatron.rank_log_setup import suppress_duplicate_logs_off_rank0

suppress_duplicate_logs_off_rank0()

from functools import partial

import torch

from megatron.core.enums import ModelType
from megatron.core.models.dit.context_parallel import shard_dit_batch
from megatron.core.models.dit.loss import dit_loss
from megatron.core.package_info import __version__ as mcore_version
from megatron.core.utils import (
    StragglerDetector,
    get_attr_wrapped_model,
    get_te_version,
    get_torch_version,
)
from megatron.training import (
    get_timers,
    inprocess_restart,
    pretrain,
    print_rank_0,
    set_startup_timestamps,
)
from megatron.training.argument_utils import (
    dit_config_from_args,
    dit_data_config_from_args,
    dit_training_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_and_validate_args
from megatron.training.datasets.dit_provider import build_dit_datasets
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.losses import validate_loss
from megatron.training.yaml_arguments import parse_yaml_args

stimer = StragglerDetector()


def _add_dit_arguments(parser):
    group = parser.add_argument_group("DiT")
    group.add_argument(
        "--dit-timestep-distribution",
        choices=("uniform", "logit-normal"),
        default="uniform",
        help=(
            "Distribution of the shared base noise fraction u before modality shifts; "
            "the selected model specification defines the timestep convention."
        ),
    )
    group.add_argument(
        "--dit-logit-mean",
        type=float,
        default=0.0,
        help="Normal-distribution mean before sigmoid when using logit-normal sampling.",
    )
    group.add_argument(
        "--dit-logit-std",
        type=float,
        default=1.0,
        help="Normal-distribution standard deviation before sigmoid for logit-normal sampling.",
    )
    group.add_argument("--dit-video-shift", type=float, default=1.0)
    group.add_argument("--dit-audio-shift", type=float, default=1.0)
    group.add_argument("--dit-num-refiner-layers", type=int, default=None)
    group.add_argument("--dit-in-channels", type=int, required=True)
    group.add_argument("--dit-audio-in-channels", type=int, required=True)
    group.add_argument("--dit-text-dim", type=int, required=True)
    group.add_argument("--dit-patch-size", type=int, nargs=3, required=True)
    group.add_argument("--dit-freq-dim", type=int, default=None)
    group.add_argument(
        "--dit-time-embed-hidden-dim",
        type=int,
        default=None,
        help="Hidden width of the timestep MLP; defaults to --hidden-size.",
    )
    group.add_argument("--dit-time-embed-dim", type=int, default=None)
    group.add_argument(
        "--dit-moe-head-parallel-size",
        type=int,
        default=1,
        help=(
            "Ulysses-style head-parallel size across latent MoE heads; divides "
            "--expert-model-parallel-size into (head_parallel, inner_expert_parallel)."
        ),
    )
    group.add_argument(
        "--dit-rope-dims",
        type=int,
        nargs=3,
        default=None,
        metavar=("T", "H", "W"),
        help=(
            "Rotating channels for time/height/width: nonnegative even values whose "
            "sum is at most the head dimension; zero disables an axis."
        ),
    )
    return parser


def add_dit_args(parser):
    """Register DiT dimensions and defaults for either CLI or grouped YAML input."""
    parser.set_defaults(
        hidden_dropout=0.0,
        attention_dropout=0.0,
        position_embedding_type="none",
        tokenizer_type="NullTokenizer",
        vocab_size=1,
        make_vocab_size_divisible_by=1,
        gradient_accumulation_fusion=False,
        bias_swiglu_fusion=False,
        dataloader_type="single",
        split="1,0,0",
    )
    return _add_dit_arguments(parser)


def _parse_dit_args(parser, ignore_unknown_args=False):
    """Resolve YAML/CLI options before native validation and checkpoint loading."""
    args = parse_yaml_args(parser, ignore_unknown_args=ignore_unknown_args)
    if args.use_checkpoint_args:
        raise ValueError(
            "DiT does not support --use-checkpoint-args; "
            "use --load with the complete model, data, and noise configuration"
        )
    return args


def loss_func(batch, dp_group, outputs, non_loss_data=False, *, dp_cp_group=None):
    """Return modality-normalized loss and native loss/FLOPs reporting pairs."""
    if non_loss_data:
        return tuple(output.detach() for output in outputs)
    loss, report = dit_loss(batch, outputs, dp_group, dp_cp_group=dp_cp_group)
    # Native training reduces local reporting pairs across DP and CP exactly once.
    # Count each independent packed document from its actual lengths, rather
    # than charging attention to a nominal length or the whole concatenation.
    model = get_run_config().model
    sample_flops = model.estimate_flops(batch)
    # CP duplicates both values below, so their ratio still describes one full
    # logical sample. Padding and CP ranks do not inflate model FLOPs per sample.
    report["dit model FLOPs per sample"] = torch.tensor(
        [sample_flops, batch.num_samples], dtype=torch.float64, device=outputs[0].device
    )
    validate_loss(loss, get_run_config().rerun_state_machine)
    return loss, report


def get_batch(data_iterator, pg_collection):
    """Prepare flow inputs, shard documents over CP, and transfer one batch to CUDA."""
    cfg = get_run_config()
    samples = next(data_iterator)
    batch = cfg.model.prepare_batch(samples, noise_config=cfg.train.noise)
    if batch.max_seqlen > cfg.model.seq_length:
        raise ValueError(
            f"Packed DiT document length {batch.max_seqlen} "
            f"exceeds --seq-length {cfg.model.seq_length}"
        )
    if pg_collection is None or pg_collection.dp is None:
        raise ValueError("DiT training requires an explicit data-parallel process group")
    cp_size = cfg.model.transformer.context_parallel_size
    if cp_size > 1:
        if (
            pg_collection.cp is None
            or pg_collection.cp.size() != cp_size
            or pg_collection.dp_cp is None
        ):
            raise ValueError("DiT CP requires matching explicit CP and DP-with-CP groups")
        batch = shard_dit_batch(batch, cp_size, pg_collection.cp.rank())
    return batch.to(torch.device("cuda", torch.cuda.current_device()))


def forward_step(data_iterator, model, return_schedule_plan=False, *, loss_func=loss_func):
    """Run a timed native-loader batch and model forward with its loss callback."""
    if return_schedule_plan:
        raise ValueError("DiT currently supports the ordinary eager training schedule")
    timers = get_timers()
    timers("batch-generator", log_level=2).start()
    with stimer(bdata=True):
        groups = get_attr_wrapped_model(model, "pg_collection")
        batch = get_batch(data_iterator, groups)
    timers("batch-generator").stop()
    with stimer:
        outputs = model(batch)
    cp_size = get_run_config().model.transformer.context_parallel_size
    return outputs, partial(
        loss_func, batch, groups.dp, dp_cp_group=groups.dp_cp if cp_size > 1 else None
    )


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build the train, validation and test datasets from the run config's cfg.data.

    The shared DiT provider returns the training dataset and no validation/test splits.
    """
    return build_dit_datasets(train_val_test_num_samples, vp_stage=vp_stage)


def main():
    """Initialize native training configuration and start DiT pretraining."""
    main_entry_time = time.time()
    print_rank_0(f"> PyTorch version ................ {get_torch_version()}")
    print_rank_0(f"> Megatron-Core version .......... {mcore_version}")
    print_rank_0(f"> Transformer Engine version ... {get_te_version()}")
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=main_entry_time)

    # Use the same distributed-aware dataset-provider convention as the GPT entrypoint.
    setattr(train_valid_test_datasets_provider, "is_distributed", True)

    args = parse_and_validate_args(
        extra_args_provider=add_dit_args, yaml_args_provider=_parse_dit_args
    )
    train, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain, args=args)
    model_cfg = dit_config_from_args(args)
    full_config = pretrain_cfg_container_from_args(
        args,
        model_cfg,
        data_cfg=dit_data_config_from_args(args),
        train_cfg=dit_training_config_from_args(args),
    )
    full_config.data.validate()
    set_run_config(full_config)
    print_rank_0(f"DiT dataset root: {full_config.data.path}.")
    print_rank_0(
        f"DiT: sequence capacity={model_cfg.seq_length}; "
        "training DiT on pre-encoded latents (video and audio MSE normalized separately)."
    )
    train(
        full_config,
        train_valid_test_datasets_provider,
        ModelType.encoder_or_decoder,
        partial(forward_step, loss_func=loss_func),
        build_tokenizer=False,
        store=store,
    )


if __name__ == "__main__":
    main()
