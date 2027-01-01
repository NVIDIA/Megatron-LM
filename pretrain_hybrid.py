# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Pretrain and SFT Hybrid."""

# Capture the true program start time BEFORE any heavy imports.
import time

_PROGRAM_START_TIME = time.time()

import os

from megatron.rank_log_setup import suppress_duplicate_logs_off_rank0

# Quiet the duplicate warnings before the heavy imports below: torch raises its
# own deprecations while it is being imported, so a filter installed any later
# cannot reach them.
suppress_duplicate_logs_off_rank0()

from functools import partial
from typing import Optional

import torch

from hybrid_builders import hybrid_builder
from megatron.core import mpu
from megatron.core.context_parallel import ContextParallelBatch, get_batches_on_this_cp_rank
from megatron.core.context_parallel.module import get_cp_boundary_layout
from megatron.core.datasets.data_schedule import get_batch_on_this_rank_for_sequence_packing
from megatron.core.datasets.data_schedule_utils import get_local_real_seqlen_stats
from megatron.core.enums import ModelType
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.package_info import __version__ as mcore_version
from megatron.core.parallel_state import get_context_parallel_group
from megatron.core.process_groups_config import ProcessGroupCollection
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
    gpt_data_config_from_args,
    hybrid_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_and_validate_args
from megatron.training.datasets.providers import build_gpt_datasets, is_dataset_built_on_rank
from megatron.training.datasets.utils import get_dataset_input_length
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.losses import build_loss_func, language_model_loss
from megatron.training.training import (
    accumulate_seqlen_stats,
    update_seqlen_stats_from_padding_mask,
)
from megatron.training.utils import is_first_or_last_pipeline_stage, prepare_packed_seq_params

try:
    from megatron.post_training.arguments import add_modelopt_args
    from megatron.post_training.model_config import (
        apply_modelopt_model_config,
        distillation_config_from_args,
    )
    from megatron.post_training.utils import should_use_modelopt_config

    has_nvidia_modelopt = True
except ImportError as error:
    missing_module = error.name or ""
    if missing_module != "modelopt" and not missing_module.startswith("modelopt."):
        raise
    has_nvidia_modelopt = False

stimer = StragglerDetector()

# Canonical, ordered batch schema. Kept alphabetical to match the
# historical ``sorted(batch.keys())`` order.
BATCH_KEYS = [
    "attention_mask",
    "cu_seqlens",
    "cu_seqlens_padded",
    "dynamic_cp_group",
    "labels",
    "local_cp_size",
    "loss_mask",
    "max_seqlen",
    # Dev-only varlen SBHD validation field; see needs_padding_mask in get_batch.
    "padding_mask",
    "position_ids",
    "tokens",
]


def get_batch(
    data_iterator,
    vp_stage=None,
    pg_collection: Optional[ProcessGroupCollection] = None,
    required_cp_layouts=None,
    *,
    collect_seqlen_stats=False,
):
    """Generate a batch."""

    cfg = get_run_config()

    if cfg.model.transformer.sequence_packing_scheduler is not None:
        if pg_collection is None:
            # Compatibility for direct entrypoint callers; Core receives explicit groups.
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=["tp", "pp", "cp", "tp_cp", "dynamic_cp", "dynamic_tp_cp"]
            )
        cp_batch = get_batch_on_this_rank_for_sequence_packing(
            data_iterator,
            vpp_size=cfg.model.transformer.virtual_pipeline_model_parallel_size,
            mtp_on_this_rank=mtp_on_this_rank_func(
                layout=cfg.model.transformer.pipeline_model_parallel_layout,
                mtp_num_layers=cfg.model.transformer.mtp_num_layers,
                ignore_virtual=False,
                vp_stage=vp_stage,
                pp_group=pg_collection.pp,
                vp_size=cfg.model.transformer.virtual_pipeline_model_parallel_size or 1,
            ),
            vp_stage=vp_stage,
            dynamic_cp=cfg.model.transformer.dynamic_context_parallel,
            pg_collection=pg_collection,
            config=cfg.model.transformer,
            return_context_parallel_batch=True,
            required_cp_layouts=required_cp_layouts,
        )
        # NOTE(nightly-sync 26_10_2026): restored dev-only frontend hook, dropped by main's
        # DCP V2 rewrite (ea99fdfce). Main never had prepare_packed_seq_params, so this is a
        # merge accident rather than an intentional removal. Main's structure is kept:
        # return_context_parallel_batch=True is main-only API that four of its own test files
        # depend on, so the callee still builds the ContextParallelBatch and the hook runs on
        # the metadata it carries (dev applied it before wrapping, which is now the callee's
        # job). prepare_packed_seq_params finalizes CP routes in place, matching the
        # discard-the-return form dev itself used in forward_step.
        prepare_packed_seq_params(
            cp_batch.get_packed_seq_params(), cfg.model.transformer, cp_group=pg_collection.cp
        )
        return cp_batch

    # The data section's predicates and the dataset's fields; the packing path above needs
    # neither them nor the length.
    cp_size = cfg.model.transformer.context_parallel_size
    boundary_layout = get_cp_boundary_layout(cfg.model.transformer)
    tp_rank = mpu.get_tensor_model_parallel_rank()
    has_cu_seqlens = cfg.data.has_cu_seqlens()
    # NOTE(nightly-sync 26_10_2026): restored dev-only plumbing. Main's DCP V2 rewrite of
    # this function (ea99fdfce) dropped it, but the callee in megatron/core/utils.py still
    # takes needs_padding_mask ("Broadcast a batch-first padding mask on every PP stage")
    # and dev's tests/unit_tests/data/test_get_batch.py::
    # test_hybrid_sbhd_validation_broadcasts_padding_mask_on_all_pp_stages still asserts
    # the behaviour, so the caller was the only side that lost it.
    args = get_args()
    needs_padding_mask = getattr(args, "use_varlen_dataset", False) and getattr(
        args, "varlen_sbhd_validation", False
    )
    # Use the caller's pipeline group when it is given, so a model on its own grid places MTP by
    # the same group the model uses (GPTModel/HybridModel read pg_collection.pp).
    pp_group = pg_collection.pp if pg_collection is not None else None
    if pp_group is None:
        pp_group = mpu.get_pipeline_model_parallel_group()
    mtp_on_this_rank = mtp_on_this_rank_func(
        layout=cfg.model.transformer.pipeline_model_parallel_layout,
        mtp_num_layers=cfg.model.transformer.mtp_num_layers,
        ignore_virtual=False,
        vp_stage=vp_stage,
        pp_group=pp_group,
    )
    # Dynamic CP always uses the sequence-packing path above.
    assert not cfg.model.transformer.dynamic_context_parallel

    if (
        not is_first_or_last_pipeline_stage(vp_stage)
        and not mtp_on_this_rank
        and not has_cu_seqlens
        and not needs_padding_mask
    ):
        return ContextParallelBatch(
            boundary_layout=boundary_layout,
            batches_by_layout={boundary_layout: dict.fromkeys(BATCH_KEYS)},
            packed_seq_params_by_layout={boundary_layout: None},
        )

    # The dataset's row width (the derived pack width for SFT).
    seq_length = get_dataset_input_length(cfg.data.dataset)
    batch = {}
    if tp_rank == 0:
        batch = next(data_iterator).copy()
        for key in BATCH_KEYS:
            batch[key] = (
                batch[key].cuda(non_blocking=True)
                if key in batch and batch[key] is not None
                else None
            )

    # Read after the early return above: an intermediate stage without cu_seqlens never looks at
    # the dataset (a loader-only section has none).
    create_attention_mask_in_dataloader = cfg.data.creates_attention_mask()
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_src_rank = mpu.get_tensor_model_parallel_src_rank()
    batch = get_batch_on_this_tp_rank(
        batch,
        broadcast_src_rank=tp_src_rank,
        broadcast_group=tp_group,
        has_cu_seqlens=has_cu_seqlens,
        dynamic_cp=False,
        create_attention_mask_in_dataloader=create_attention_mask_in_dataloader,
        cp_size=cp_size,
        tp_rank=tp_rank,
        micro_batch_size=cfg.train.micro_batch_size,
        seq_length=seq_length,
        mtp_on_this_rank=mtp_on_this_rank,
        pipeline_model_parallel_size=cfg.model.transformer.pipeline_model_parallel_size,
        is_pipeline_first_stage=mpu.is_pipeline_first_stage(),
        is_pipeline_last_stage=mpu.is_pipeline_last_stage(),
        needs_padding_mask=needs_padding_mask,
    )
    # Non-validation TP receivers do not allocate this optional field.
    batch.setdefault("padding_mask", None)
    if needs_padding_mask and (vp_stage is None or vp_stage == 0):
        # Padded SBHD validation: feed the real per-sample lengths to the FLOPs
        # accounting once per pipeline rank and micro-batch (first virtual stage),
        # using the CP-unsliced [micro_batch_size, seq_length] mask, so the
        # reported TFLOP/s count useful work only, like the packed THD path.
        update_seqlen_stats_from_padding_mask(batch["padding_mask"])

    batch = flatten_batch_for_packed_sequences(batch)
    if collect_seqlen_stats and batch['cu_seqlens'] is not None:
        stats = get_local_real_seqlen_stats([batch], batch['cu_seqlens'].device)
        if tp_group.size() > 1 and cfg.data.is_sft():
            # Only the dataloader rank has SFT's pre-padding counts.
            torch.distributed.broadcast(stats, tp_src_rank, group=tp_group)
        accumulate_seqlen_stats(stats)
    batch.pop('packed_seqlen_stats', None)

    if not is_first_or_last_pipeline_stage(vp_stage) and not mtp_on_this_rank:
        # needs_padding_mask makes this branch reachable with has_cu_seqlens False, so
        # read the packing fields defensively (dev's shape) instead of indexing them.
        assert has_cu_seqlens or needs_padding_mask
        batch = {
            **dict.fromkeys(BATCH_KEYS),
            'cu_seqlens': batch.get('cu_seqlens'),
            'cu_seqlens_padded': batch.get('cu_seqlens_padded'),
            'max_seqlen': batch.get('max_seqlen'),
            'padding_mask': batch.get('padding_mask'),
        }

    additional_layouts = set()
    if required_cp_layouts is not None:
        additional_layouts.update(required_cp_layouts)
    elif cp_size > 1:
        additional_layouts.update(
            (
                cfg.model.transformer.linear_attention_cp_layout,
                cfg.model.transformer.attention_cp_layout,
            )
        )
    additional_layouts.discard(boundary_layout)
    cp_batch = get_batches_on_this_cp_rank(
        batch,
        boundary_layout=boundary_layout,
        dynamic_cp=False,
        cp_group=get_context_parallel_group(),
        additional_layouts=additional_layouts,
        sequence_parallel=cfg.model.transformer.sequence_parallel,
        tp_group=tp_group,
        tp_cp_group=(
            mpu.get_tensor_and_context_parallel_group()
            if (
                cfg.model.transformer.sequence_parallel
                and cfg.model.transformer.tensor_model_parallel_size > 1
            )
            else None
        ),
        tokens_per_sample=seq_length,
    )
    cp_batch.prepare_module_layouts()
    return cp_batch


def forward_step(
    data_iterator,
    model: HybridModel,
    return_schedule_plan: bool = False,
    *,
    loss_func=language_model_loss,
):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model (HybridModel): The Hybrid Model
        return_schedule_plan (bool): Whether to return the schedule plan instead of output tensor.
    """
    cfg = get_run_config()
    timers = get_timers()

    # Get the batch.
    timers('batch-generator', log_level=2).start()

    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        cp_batch = get_batch(
            data_iterator,
            vp_stage,
            pg_collection=get_attr_wrapped_model(model, "pg_collection"),
            required_cp_layouts=get_attr_wrapped_model(model, "cp_required_layouts"),
            collect_seqlen_stats=vp_stage in (None, 0)
            and get_attr_wrapped_model(model, "training"),
        )
        batch = cp_batch.get_batch()
        attention_mask = batch.get("attention_mask")
        labels = batch.get("labels")
        loss_mask = batch.get("loss_mask")
        position_ids = batch.get("position_ids")
        tokens = batch.get("tokens")
        packed_seq_params = cp_batch.get_packed_seq_params()
        padding_mask = batch.get("padding_mask")
        # With a sequence packing scheduler, get_batch already prepared the packed metadata,
        # so preparing it again would only rebuild the THD routes and DSA layout tables. It
        # stays for the get_batch path that builds its batch locally. The scheduler setting
        # is read from the run config, as get_batch and train_step read it.
        if (
            packed_seq_params is not None
            and get_run_config().model.transformer.sequence_packing_scheduler is None
        ):
            # NOTE(nightly-sync 26_10_2026): restored dev-only hook (dev's forward_step
            # carried it as well as get_batch). This covers the non-packing get_batch path,
            # whose ContextParallelBatch is built locally and so never passes through the
            # scheduler branch that prepares the metadata.
            prepare_packed_seq_params(
                packed_seq_params,
                get_attr_wrapped_model(model, "config"),
                cp_group=getattr(get_attr_wrapped_model(model, "pg_collection"), "cp", None),
            )

        from megatron.training.distillation.utils import prepare_cached_logits_batch

        prepare_cached_logits_batch(
            cp_batch, pg_collection=get_attr_wrapped_model(model, "pg_collection")
        )

        prepare_cached_logits_batch(
            cp_batch, pg_collection=get_attr_wrapped_model(model, "pg_collection")
        )

    timers('batch-generator').stop()

    with stimer:
        if return_schedule_plan:
            assert (
                cfg.model.transformer.overlap_moe_expert_parallel_comm
            ), "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
            output_tensor = model.build_schedule_plan(
                tokens,
                position_ids,
                attention_mask,
                labels=labels,
                packed_seq_params=packed_seq_params,
                loss_mask=loss_mask,
                padding_mask=padding_mask,
            )
        else:
            output_tensor = model(
                tokens,
                position_ids,
                attention_mask,
                labels=labels,
                packed_seq_params=packed_seq_params,
                loss_mask=loss_mask,
                padding_mask=padding_mask,
                cp_batch=cp_batch,
            )

    return output_tensor, partial(loss_func, loss_mask, model=model)


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build the train, validation and test datasets from the run config's ``cfg.data``.

    The provider body is ``megatron.training.datasets.providers.build_gpt_datasets``, shared with
    ``pretrain_gpt.py`` and ``pretrain_hybrid_flex.py``, called with the shared rank
    predicate.
    """
    return build_gpt_datasets(
        train_val_test_num_samples, vp_stage, built_on_rank=is_dataset_built_on_rank
    )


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
    model_cfg = hybrid_config_from_args(args, vocab_size_from_tokenizer=True)
    full_config = pretrain_cfg_container_from_args(
        args, model_cfg, data_cfg=gpt_data_config_from_args(args)
    )
    if has_nvidia_modelopt and should_use_modelopt_config(args):
        apply_modelopt_model_config(full_config.model, args)
        full_config.distillation = distillation_config_from_args(args, full_config.model)
    set_run_config(full_config)
    pretrain(
        full_config,
        train_valid_test_datasets_provider,
        ModelType.encoder_or_decoder,
        partial(forward_step, loss_func=build_loss_func(full_config)),
        store=store,
    )
