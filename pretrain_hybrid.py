# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
"""Pretrain and SFT Hybrid."""

# Capture the true program start time BEFORE any heavy imports.
import time

_PROGRAM_START_TIME = time.time()

import json
import os

from megatron.rank_log_setup import suppress_duplicate_logs_off_rank0

# Quiet the duplicate warnings before the heavy imports below: torch raises its
# own deprecations while it is being imported, so a filter installed any later
# cannot reach them.
suppress_duplicate_logs_off_rank0()

from functools import lru_cache, partial
from typing import Any, List, Optional, Tuple

import torch

from hybrid_builders import hybrid_builder
from megatron.core import mpu
from megatron.core.context_parallel import ContextParallelBatch, get_batches_on_this_cp_rank
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.data_schedule import get_batch_on_this_rank_for_sequence_packing
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig, MockGPTDataset
from megatron.core.enums import ModelType
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.package_info import __version__ as mcore_version
from megatron.core.parallel_state import (
    get_context_parallel_group,
    get_hybrid_data_context_parallel_groups,
)
from megatron.core.pipeline_parallel.pipeline_payload import PipelineDataIterator
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.core.transformer.multi_token_prediction import (
    mtp_on_this_rank as mtp_on_this_rank_func,
)
from megatron.core.utils import (
    StragglerDetector,
    flatten_batch_for_packed_sequences,
    get_attr_wrapped_model,
    get_batch_on_this_tp_rank,
    get_te_version,
    get_torch_version,
)
from megatron.training import (
    get_args,
    get_timers,
    inprocess_restart,
    pretrain,
    print_rank_0,
    set_startup_timestamps,
)
from megatron.training.argument_utils import (
    hybrid_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import core_transformer_config_from_args, parse_and_validate_args
from megatron.training.datasets.sft_dataset import SFTDataset
from megatron.training.datasets.varlen_dataset import MockVarlenDataset, VarlenDataset
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.training import update_seqlen_stats_from_cu_seqlens
from megatron.training.utils import get_blend_and_blend_per_split, is_first_or_last_pipeline_stage
from model_provider import model_provider

try:
    from megatron.post_training.arguments import add_modelopt_args
    from megatron.post_training.loss_func import loss_func as loss_func_modelopt
    from megatron.post_training.model_builder import ModelOptHybridModelConfig
    from megatron.post_training.utils import maybe_enable_modelopt

    has_nvidia_modelopt = True
except ImportError:
    has_nvidia_modelopt = False

stimer = StragglerDetector()

# Canonical, ordered batch schema. Kept alphabetical to match the
# historical ``sorted(batch.keys())`` order.
BATCH_KEYS = [
    "attention_mask",
    "cu_seqlens",
    "cu_seqlens_padded",
    "hybrid_cp_group",
    "labels",
    "local_cp_size",
    "loss_mask",
    "max_seqlen",
    "position_ids",
    "tokens",
]

# The (args, transformer config) pair last built by _cached_transformer_config.
_TRANSFORMER_CONFIG_CACHE: Optional[Tuple[Any, Any]] = None


def _cached_transformer_config(args):
    """Build the transformer config once per args namespace instead of once per microbatch.

    Each build validates the whole config and, for V4.1, re-reads ``--engram-config``. The
    callers read only fields that are fixed once the arguments are validated, so the config is
    cached by the identity of ``args`` and a different namespace rebuilds it. ``lru_cache``
    cannot key on an unhashable Namespace, and holding ``args`` keeps its id from being reused.
    """
    global _TRANSFORMER_CONFIG_CACHE
    if _TRANSFORMER_CONFIG_CACHE is None or _TRANSFORMER_CONFIG_CACHE[0] is not args:
        _TRANSFORMER_CONFIG_CACHE = (args, core_transformer_config_from_args(args))
    return _TRANSFORMER_CONFIG_CACHE[1]


def get_batch(data_iterator, vp_stage=None):
    """Generate a batch."""

    args = get_args()
    config = _cached_transformer_config(args)

    if args.sequence_packing_scheduler is not None:
        v41 = getattr(args, 'dsv4_version', 'v4') == 'v4.1'
        (
            tokens,
            labels,
            loss_mask,
            attention_mask,
            position_ids,
            packed_seq_params,
            padding_mask,
        ) = get_batch_on_this_rank_for_sequence_packing(
            data_iterator,
            vpp_size=config.virtual_pipeline_model_parallel_size,
            mtp_on_this_rank=mtp_on_this_rank_func(
                layout=config.pipeline_model_parallel_layout,
                mtp_num_layers=config.mtp_num_layers,
                ignore_virtual=False,
                vp_stage=vp_stage,
            ),
            vp_stage=vp_stage,
            cp_layout=config.linear_cp_layout if v41 else 'zigzag',
            use_logical_qkv_seqlens=v41,
        )
        return ContextParallelBatch.from_single_layout(
            config.linear_cp_layout,
            {
                "tokens": tokens,
                "labels": labels,
                "loss_mask": loss_mask,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "padding_mask": padding_mask,
                **({"cu_seqlens": packed_seq_params.cu_seqlens_q} if v41 else {}),
            },
            packed_seq_params,
        )

    cp_size = args.context_parallel_size
    tp_rank = mpu.get_tensor_model_parallel_rank()
    is_sft = args.sft
    has_cu_seqlens = is_sft or args.dataloader_inter_document_masking
    create_attention_mask_in_dataloader = args.create_attention_mask_in_dataloader
    mtp_on_this_rank = mtp_on_this_rank_func(
        layout=config.pipeline_model_parallel_layout,
        mtp_num_layers=config.mtp_num_layers,
        ignore_virtual=False,
        vp_stage=vp_stage,
    )
    is_hybrid_cp = args.hybrid_context_parallel

    if (
        not is_first_or_last_pipeline_stage(vp_stage)
        and not mtp_on_this_rank
        and not has_cu_seqlens
    ):
        return ContextParallelBatch(
            boundary_layout=config.linear_cp_layout,
            batches_by_layout={config.linear_cp_layout: dict.fromkeys(BATCH_KEYS)},
            packed_seq_params_by_layout={config.linear_cp_layout: None},
        )

    batch = {}
    if tp_rank == 0:
        batch = next(data_iterator)
        for key in BATCH_KEYS:
            batch[key] = (
                batch[key].cuda(non_blocking=True)
                if key in batch and batch[key] is not None
                else None
            )

    batch = get_batch_on_this_tp_rank(
        batch,
        broadcast_src_rank=mpu.get_tensor_model_parallel_src_rank(),
        broadcast_group=mpu.get_tensor_model_parallel_group(),
        has_cu_seqlens=has_cu_seqlens,
        is_hybrid_cp=is_hybrid_cp,
        create_attention_mask_in_dataloader=create_attention_mask_in_dataloader,
        cp_size=cp_size,
        tp_rank=tp_rank,
        micro_batch_size=args.micro_batch_size,
        seq_length=args.seq_length,
        mtp_on_this_rank=mtp_on_this_rank,
        pipeline_model_parallel_size=args.pipeline_model_parallel_size,
        is_pipeline_first_stage=mpu.is_pipeline_first_stage(),
        is_pipeline_last_stage=mpu.is_pipeline_last_stage(),
    )

    batch = flatten_batch_for_packed_sequences(batch)

    if not is_first_or_last_pipeline_stage(vp_stage) and not mtp_on_this_rank:
        assert has_cu_seqlens
        batch = {
            **dict.fromkeys(BATCH_KEYS),
            'cu_seqlens': batch['cu_seqlens'],
            'cu_seqlens_padded': batch['cu_seqlens_padded'],
            'max_seqlen': batch['max_seqlen'],
        }

    additional_layouts = set()
    if cp_size > 1 and config.linear_cp_layout != config.attention_cp_layout:
        additional_layouts.add(config.attention_cp_layout)
    return get_batches_on_this_cp_rank(
        batch,
        boundary_layout=config.linear_cp_layout,
        is_hybrid_cp=is_hybrid_cp,
        cp_group=get_context_parallel_group(),
        additional_layouts=additional_layouts,
        hybrid_cp_group_func=get_hybrid_data_context_parallel_groups,
        use_per_sequence_balancing=args.dataloader_inter_document_masking and not is_sft,
        sequence_parallel=config.sequence_parallel,
        tp_group=mpu.get_tensor_model_parallel_group(),
        tp_cp_group=(
            mpu.get_tensor_and_context_parallel_group()
            if config.sequence_parallel and config.tensor_model_parallel_size > 1
            else None
        ),
        tokens_per_sample=args.seq_length,
    )


# define spiky loss as a loss that's 10x the max loss observed
SPIKY_LOSS_FACTOR = 10


@lru_cache(maxsize=1)
def _build_cached_logits_loss_func(
    logprobs_dir, decode_threads, prefetch_factor, msc_prefetch_depth, kd_loss_alpha, ignore_errors
):
    """Build (once) the offline knowledge-distillation loss callable for cached logits.

    Memoized so the teacher log-probability reader is constructed a single time per
    process, replacing the previous module-level mutable global.
    """
    from megatron.training.distillation import LossFuncCallable

    return LossFuncCallable(
        logprobs_dir=logprobs_dir,
        decode_threads=decode_threads,
        prefetch_factor=prefetch_factor,
        msc_prefetch_depth=msc_prefetch_depth,
        kd_loss_alpha=kd_loss_alpha,
        ignore_errors=ignore_errors,
    )


def loss_func(
    loss_mask: torch.Tensor, output_tensor: torch.Tensor, model: Optional[HybridModel] = None
):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        output_tensor (torch.Tensor): The tensor with the losses

    Returns:
        the loss scalar for this micro-batch
        the number of non-padded tokens in this microbatch
        a dict containing reporting metrics on the loss and number of tokens across
            the data parallel ranks
    """
    args = get_args()
    if args.logits_load_dir is not None:
        # Offline knowledge distillation loss using cached teacher log-probabilities.
        loss_func_cached_logits = _build_cached_logits_loss_func(
            logprobs_dir=args.logits_load_dir,
            decode_threads=args.logits_load_decode_threads,
            prefetch_factor=args.logits_load_prefetch_factor,
            msc_prefetch_depth=args.logits_load_msc_prefetch_depth,
            kd_loss_alpha=args.logits_load_kd_loss_alpha,
            ignore_errors=args.logits_load_ignore_errors,
        )
        loss, num_tokens, report = loss_func_cached_logits(loss_mask, output_tensor, model=model)
    elif has_nvidia_modelopt and getattr(args, 'modelopt_enabled', False):  # [ModelOpt]
        loss, num_tokens, report = loss_func_modelopt(loss_mask, output_tensor, model=model)
    else:
        losses = output_tensor.view(-1).float()
        loss_mask = loss_mask.view(-1).float()
        loss = torch.sum(losses * loss_mask)

        num_tokens = loss_mask.sum().clone().detach().to(torch.int)
        report = {'lm loss': torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])}

    # Check individual rank losses are not NaN prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    if args.check_for_nan_in_loss_and_grad:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are deterministic
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are deterministic
            fatal=True,
        )
    # Check for spiky loss
    if args.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=SPIKY_LOSS_FACTOR,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,  # forward pass calculations are deterministic
            fatal=False,
        )

    return loss, num_tokens, report


def forward_step(data_iterator, model: HybridModel):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model (HybridModel): The Hybrid Model
    """
    timers = get_timers()

    # Get the batch.
    timers('batch-generator', log_level=2).start()

    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        if isinstance(data_iterator, PipelineDataIterator):
            cp_batch, model_kwargs = data_iterator.next_with_model_kwargs()
        else:
            cp_batch, model_kwargs = get_batch(data_iterator, vp_stage), {}
        if getattr(get_args(), 'dsv4_version', 'v4') == 'v4.1':
            from megatron.training.datasets.v41_pipeline import normalize_v41_batch

            cp_batch = normalize_v41_batch(cp_batch)
        batch = cp_batch.get_batch()
        attention_mask = batch.get("attention_mask")
        cu_seqlens = batch.get("cu_seqlens")
        labels = batch.get("labels")
        loss_mask = batch.get("loss_mask")
        position_ids = batch.get("position_ids")
        tokens = batch.get("tokens")
        packed_seq_params = cp_batch.get_packed_seq_params()
        padding_mask = batch.get("padding_mask")
        # The packing scheduler already supplies global real-token FLOPs statistics.
        if cu_seqlens is not None and get_args().sequence_packing_scheduler is None:
            update_seqlen_stats_from_cu_seqlens(cu_seqlens.squeeze(0))

    timers('batch-generator').stop()

    with stimer:
        output_tensor = model(
            tokens,
            position_ids,
            attention_mask,
            labels=labels,
            packed_seq_params=packed_seq_params,
            loss_mask=loss_mask,
            padding_mask=padding_mask,
            cp_batch=cp_batch,
            **model_kwargs,
        )

    # [ModelOpt]: model is needed to access ModelOpt distillation losses
    return output_tensor, partial(loss_func, loss_mask, model=model)


def _prepare_full_graph_inputs(
    data_iterator,
    model,
    num_microbatches,
    *,
    static_loader,
    forward_only=False,
    capture_pending=False,
):
    """Bind V4.1 input and lookup storage before entering full graph capture."""
    args = get_args()
    if getattr(args, 'dsv4_version', 'v4') != 'v4.1':
        return None
    from megatron.training.datasets.v41_pipeline import prepare_v41_full_graph_inputs

    return prepare_v41_full_graph_inputs(
        data_iterator,
        model,
        num_microbatches,
        args=args,
        get_batch=get_batch,
        static_loader=static_loader,
        forward_only=forward_only,
        capture_pending=capture_pending,
    )


def _prepare_pipeline_inputs(iterator, model, num_microbatches, *, forward_only=False):
    """Prepare typed V4.1 plans before the schedule posts receives."""
    args = get_args()
    if getattr(args, 'dsv4_version', 'v4') != 'v4.1':
        return iterator
    from megatron.training.datasets.v41_pipeline import prepare_v41_pipeline_inputs

    return prepare_v41_pipeline_inputs(
        iterator,
        model,
        num_microbatches,
        args=args,
        get_batch=get_batch,
        forward_only=forward_only,
        hold_table_reads=True,
    )


def _finish_pipeline_inputs(iterator, model):
    """End model-owned input lifetimes after the complete pipeline schedule."""
    if getattr(get_args(), 'dsv4_version', 'v4') != 'v4.1':
        return
    from megatron.training.datasets.v41_pipeline import finish_v41_pipeline_inputs

    finish_v41_pipeline_inputs(iterator, model)


forward_step.prepare_full_graph_inputs = _prepare_full_graph_inputs
forward_step.prepare_pipeline_inputs = _prepare_pipeline_inputs
forward_step.finish_pipeline_inputs = _finish_pipeline_inputs


def is_dataset_built_on_rank(vp_stage=None, is_packed_sequence=False):
    """Whether the dataset should be built on the current rank."""
    args = get_args()
    config = _cached_transformer_config(args)
    if mpu.get_tensor_model_parallel_rank() != 0:
        return False
    elif is_packed_sequence:
        return True
    return is_first_or_last_pipeline_stage(vp_stage) or mtp_on_this_rank_func(
        layout=config.pipeline_model_parallel_layout,
        mtp_num_layers=config.mtp_num_layers,
        ignore_virtual=False,
        vp_stage=vp_stage,
    )


def core_gpt_dataset_config_from_args(args: Any) -> GPTDatasetConfig:
    """Build the GPT dataset config from parsed CLI args."""
    cfg = get_run_config()
    tokenizer = build_tokenizer(args)

    # Sometimes --data-path is too long, instead we parse it from a file.
    blend: Optional[Tuple[List[str], Optional[List[float]]]]
    blend_per_split: Optional[List[Optional[Tuple[List[str], Optional[List[float]]]]]]
    blend, blend_per_split = get_blend_and_blend_per_split(args)

    sequences_per_dataset = None
    if args.per_dataset_sequences_path is not None:
        with open(args.per_dataset_sequences_path, "r") as f:
            sequences_per_dataset = json.load(f)

    return GPTDatasetConfig(
        random_seed=cfg.rng.seed,
        sequence_length=args.seq_length,
        blend=blend,
        blend_per_split=blend_per_split,
        split=args.split,
        multiple_validation_sets=args.multiple_validation_sets,
        full_validation=args.full_validation,
        num_dataset_builder_threads=args.num_dataset_builder_threads,
        path_to_cache=args.data_cache_path,
        mmap_bin_files=args.mmap_bin_files,
        tokenizer=tokenizer,
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=args.eod_mask_loss,
        create_attention_mask=args.create_attention_mask_in_dataloader,
        object_storage_cache_path=args.object_storage_cache_path,
        mid_level_dataset_surplus=args.mid_level_dataset_surplus,
        allow_ambiguous_pad_tokens=args.allow_ambiguous_pad_tokens,
        fast_cache_load=args.dataloader_fast_cache_load,
        sequences_per_dataset=sequences_per_dataset,
        defer_npy_index_mmap=args.dataloader_defer_npy_index_mmap,
        context_parallel_size=args.context_parallel_size,
        data_parallel_size=args.data_parallel_size,
        sequence_parallel_size=args.tensor_model_parallel_size * args.sequence_parallel,
        hybrid_context_parallel=args.hybrid_context_parallel,
        inter_document_masking=args.dataloader_inter_document_masking,
        varlen_mock_dataset_config_json=args.varlen_mock_dataset_config_json,
        varlen_sbhd_validation=args.varlen_sbhd_validation,
    )


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build the train test and validation datasets.

    Args:
        train_val_test_num_samples : A list containing the number of samples in train test and validation.
    """
    args = get_args()
    config = core_gpt_dataset_config_from_args(args)

    is_packed_sequence = False
    if args.sft:
        dataset_type = SFTDataset
        is_packed_sequence = True  # SFT always uses packed sequence
    elif args.use_varlen_dataset:
        # Variable-length packed (THD) dataset, independent of --sft.
        # Reuses SFTDataset's THD packing internally but is gated
        # by its own top-level flag.
        if args.mock_data:
            dataset_type = MockVarlenDataset
        else:
            dataset_type = VarlenDataset
        # SBHD validation mode runs the non-packed pipeline; THD mode
        # is the packed-sequence path.
        is_packed_sequence = not args.varlen_sbhd_validation
    else:
        if args.mock_data:
            dataset_type = MockGPTDataset
        else:
            dataset_type = GPTDataset

    print_rank_0("> building train, validation, and test datasets for GPT ...")

    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        dataset_type,
        train_val_test_num_samples,
        partial(is_dataset_built_on_rank, vp_stage=vp_stage, is_packed_sequence=is_packed_sequence),
        config,
    ).build()

    print_rank_0("> finished creating GPT datasets ...")

    return train_ds, valid_ds, test_ds


if __name__ == "__main__":
    # Timestamp right after entering __main__ block (after all imports/library setup)
    _MAIN_ENTRY_TIME = time.time()

    print_rank_0(f'> PyTorch version ................ {get_torch_version()}')
    print_rank_0(f'> Megatron-Core version .......... {mcore_version}')
    print_rank_0(f'> Transformer Engine version ... {get_te_version()}')

    # Optional: the sbatch launch script's own timestamps, if it passed them
    # through env vars (see megatron.startup.launch_script_setup/.container_load
    # in training.py). Not every entry point is launched this way, so both are
    # None by default rather than required.
    def _env_float(name):
        val = os.environ.get(name, '').strip()
        try:
            return float(val) if val else None
        except ValueError:
            return None

    _LAUNCH_SCRIPT_START_TIME = _env_float('LENS_LAUNCH_SCRIPT_START_TIME')
    _LAUNCH_SCRIPT_PRESRUN_TIME = _env_float('LENS_LAUNCH_SCRIPT_PRESRUN_TIME')

    # Under NVRx/ft_launcher the batch script's launch_script_start is captured ONCE, outside the
    # single srun, and is STALE for every restart -- re-using it backdates a restart's startup all the
    # way to t0 (a promoted spare then shows a fake ~580s "startup" spanning its standby wait). The
    # ft_launcher agent hands each worker cohort a FRESH in-srun launch stamp via NVRX_LAUNCH_TIME.
    #
    # The agent sets NVRX_LAUNCH_TIME on EVERY cohort, cycle 0 included, so this override must be
    # RESTART-ONLY (audit section K): on cycle 0 the sbatch stamp is the correct, non-stale anchor,
    # and it is also where the agent starts nvrx.cold_start. Overriding it there made pre_startup end
    # at worker-spawn instead of at the launch script's first line, so pre_startup OVERLAPPED
    # cold_start by the whole cold-start window (~16.7s in smoke 2938524) instead of tiling with it.
    # On cycles >= 1 the override is right and stays: the restart's launch anchor is this cohort's
    # spawn instant, not t0.
    #
    # presrun is an outside-srun/one-shot concept and never applies under NVRx, on ANY cycle: the
    # launch_script_start -> python window is owned by the agent's own spans (nvrx.cold_start on
    # cycle 0, the restart-cycle tree afterwards). Dropping presrun on every NVRx cohort is what
    # suppresses megatron.startup.launch_script / .container_load in training.py (both are
    # None-guarded), so we never double-count that window. Non-NVRx runs have no NVRX_LAUNCH_TIME
    # and behave exactly as before.
    _NVRX_LAUNCH_TIME = _env_float('NVRX_LAUNCH_TIME')
    _NVRX_CYCLE = os.environ.get('NVRX_CYCLE', '').strip()
    # A restart cohort: NVRX_CYCLE > 0. NVRX_CYCLE_START_TIME is only ever stamped on cycles >= 1,
    # so its mere presence is a compatible fallback signal for an agent that predates NVRX_CYCLE.
    _NVRX_CYCLE_START = _env_float('NVRX_CYCLE_START_TIME')
    _IS_NVRX_RESTART = (
        _NVRX_CYCLE not in ('', '0') and _NVRX_CYCLE.isdigit()
    ) or _NVRX_CYCLE_START is not None
    if _NVRX_LAUNCH_TIME is not None:
        _LAUNCH_SCRIPT_PRESRUN_TIME = None
        if _IS_NVRX_RESTART:
            _LAUNCH_SCRIPT_START_TIME = _NVRX_LAUNCH_TIME

    # SLURM_JOB_START_TIME is set by Slurm itself for the whole job (every
    # process in it, not just the launch script) -- Slurm's own record of when
    # the job was actually granted its allocation and started, which can be
    # earlier than LENS_LAUNCH_SCRIPT_START_TIME if there's prolog/scheduling
    # overhead before the launch script's first line even runs. Unlike the
    # LENS_LAUNCH_SCRIPT_* vars, this needs no cooperation from the launch
    # script -- it's just already there.
    _SLURM_JOB_START_TIME = _env_float('SLURM_JOB_START_TIME')
    # pre_startup (slurm_job_start_time -> launch_script_start) is the coarse in-process fallback for
    # the SLURM job-start -> launch-script gap (queue tail / prolog / node setup). Under NVRx the
    # ft_launcher AGENT owns this window: it emits pre_startup itself at cold start (once per node),
    # alongside nvrx.cold_start, so the whole pre-Python scheduling envelope has a single owner and
    # megatron never fights the agent over it. Megatron only emits pre_startup on the bare (no
    # ft_launcher) path. So drop the stamp on ANY NVRx cohort -- not just restarts -- which drops
    # megatron's span (training.py only emits pre_startup when slurm_job_start_time is present and
    # precedes launch_script_start). NVRX_LAUNCH_TIME is set on every ft_launcher cohort (cycle 0
    # included), so its presence is the "under NVRx" signal.
    if _NVRX_LAUNCH_TIME is not None:
        _SLURM_JOB_START_TIME = None
    # Register startup timestamps for timing report in pretrain()
    set_startup_timestamps(
        program_start=_PROGRAM_START_TIME,
        main_entry=_MAIN_ENTRY_TIME,
        launch_script_start=_LAUNCH_SCRIPT_START_TIME,
        launch_script_presrun=_LAUNCH_SCRIPT_PRESRUN_TIME,
        slurm_job_start_time=_SLURM_JOB_START_TIME,
    )

    # Temporary for transition to core datasets
    setattr(train_valid_test_datasets_provider, "is_distributed", True)

    # Optionally enable inprocess restart on pretrain
    pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    args = parse_and_validate_args(
        extra_args_provider=add_modelopt_args if has_nvidia_modelopt else None,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
    )
    if has_nvidia_modelopt:
        maybe_enable_modelopt(args)
    if has_nvidia_modelopt and getattr(args, "modelopt_enabled", False):
        model_cfg = hybrid_config_from_args(
            args, model_config_cls=ModelOptHybridModelConfig, vocab_size_from_tokenizer=True
        )
    else:
        model_cfg = hybrid_config_from_args(args, vocab_size_from_tokenizer=True)
    full_config = pretrain_cfg_container_from_args(args, model_cfg)
    set_run_config(full_config)
    pretrain(
        full_config,
        train_valid_test_datasets_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        store=store,
    )
