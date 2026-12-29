# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pretrain utilities."""

# ``_TRAIN_START_TIME`` must be captured before the (expensive) imports below so
# that it reflects the true start time of the process.
import time

_TRAIN_START_TIME = time.time()  # The earliest we can measure the start time.

# Standard library.
import copy
import dataclasses
import functools
import gc
import inspect
import logging
import math
import os
import sys
from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Third-party.
import torch
import torch.distributed

# Configure logging before importing first-party modules so that the MCore log
# filter is installed before those modules emit any records at import time.
from megatron.training.log_handler import CustomHandler

logging.basicConfig(handlers=[CustomHandler()], level=logging.INFO)

# ``_LEGACY_TRAIN_START_TIME`` is captured here, before the heavy first-party
# imports below, to preserve the historical "time to initialize megatron"
# measurement (kept for backwards compatibility).
_LEGACY_TRAIN_START_TIME = time.time()  # NOTE(asolergi-nv): Legacy timestamp

from megatron.core import mpu, tensor_parallel
from megatron.core._rank_utils import safe_get_rank, safe_get_world_size
from megatron.core.datasets.data_schedule import (
    prepare_thd_static_batch_for_full_iteration_cuda_graph,
    wrap_data_iterator,
)
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import (
    DistributedDataParallelConfig,
    TorchFullyShardedDataParallelConfig,
    finalize_model_grads,
)
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import (
    FullyShardedDataParallel,
    FullyShardedDataParallelV1,
    FullyShardedDataParallelV2,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
    RuntimePolicy,
    fully_shard_context,
)
from megatron.core.enums import ModelType
from megatron.core.fp8_utils import correct_amax_history_if_needed
from megatron.core.full_cuda_graph import FullCudaGraphWrapper, get_shared_capture_stream
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    is_gated_delta_net_variant,
    is_linear_attention_variant,
)
from megatron.core.msc_utils import maybe_msc
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    get_current_global_batch_size,
    get_current_running_global_batch_size,
    get_num_microbatches,
    update_num_microbatches,
)
from megatron.core.optimizer import (
    OptimizerConfig,
    ParamKey,
    get_megatron_optimizer,
    get_mup_config_overrides,
    get_standard_config_overrides,
)
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.layer_wise_optimizer import (
    LayerWiseDistributedOptimizer,
    tag_params_for_buffer_routing,
)
from megatron.core.optimizer.optimizer import param_group_identifier_keys
from megatron.core.optimizer.optimizer_cuda_graph import OptimizerCudaGraphWrapper
from megatron.core.optimizer.qk_clip import clip_qk
from megatron.core.optimizer_param_scheduler import (
    OptimizerParamScheduler,
    get_canonical_lr_for_logging,
)
from megatron.core.parallel_state import (
    create_all_gather_groups,
    destroy_global_memory_buffer,
    destroy_model_parallel,
    get_context_parallel_group,
    get_dynamic_data_context_parallel_groups,
    update_pg_timeout,
)
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.parallel_prewarm import prewarm_pipeline_model_parallel
from megatron.core.pipeline_parallel.utils import (
    get_pp_last_rank,
    is_pp_first_stage,
    is_pp_last_stage,
    is_vp_first_stage,
    is_vp_last_stage,
)
from megatron.core.process_groups_config import (
    MultiModuleProcessGroupCollection,
    ProcessGroupCollection,
)
from megatron.core.rerun_state_machine import (
    RerunDataIterator,
    RerunMode,
    destroy_rerun_state_machine,
    get_rerun_state_machine,
)
from megatron.core.transformer.cuda_graphs import TECudaGraphHelper
from megatron.core.transformer.experimental_attention_variant.dsa import is_dsa_skip_topk_layer
from megatron.core.transformer.experimental_attention_variant.dsa_logging import (
    DSAIndexerLossLoggingHelper,
    initialize_dsa_metric_tracker,
    resolve_dsa_metric_pg_collection,
)
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.moe import upcycling_utils
from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
from megatron.core.transformer.moe.paged_stash import PagedStashRunner
from megatron.core.transformer.moe.router_trace import get_moe_router_tracer, init_moe_router_tracer
from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper
from megatron.core.tuning import maybe_verify_choices
from megatron.core.utils import (
    StragglerDetector,
    check_param_hashes_across_dp_replicas,
    configure_nvtx_profiling,
    get_attr_wrapped_model,
    get_batch_on_this_cp_rank,
    get_batch_on_this_tp_rank,
    get_model_config,
    get_pg_rank,
    get_pg_size,
    unwrap_model,
)
from megatron.training.callbacks import (
    Callback,
    CallbackContext,
    CallbackManager,
    normalize_callbacks,
)
from megatron.training.checkpointing import (
    checkpoint_exists,
    get_loaded_iteration,
    load_checkpoint,
    save_checkpoint,
    save_grads,
)
from megatron.training.config import TrainingConfig, ValidationConfig
from megatron.training.config.container import PretrainConfigContainer
from megatron.training.datasets.data_samplers import build_pretraining_data_loader
from megatron.training.initialize import (
    initialize_megatron,
    set_jit_fusion_options,
    write_args_to_tensorboard,
)
from megatron.training.kernel_warmup import warmup_training_kernels
from megatron.training.logging.dsa_flops import _dsa_indexer_flops as _dsa_kpool_indexer_flops
from megatron.training.logging.dsa_flops import _dsa_kpool_attention_scale

# Retain the training.py import path used by existing multimodal callers.
from megatron.training.logging.packed_sequence_stats import (
    consume_packed_sequence_stats_in_iteration,
    update_packed_sequence_stats,
)
from megatron.training.models import ModelConfig
from megatron.training.utils import is_gtp_remat_active, is_hybrid_model

# Local.
from . import ft_integration, one_logger_utils
from .activation_logging import (
    disable_activation_logging,
    disable_tokens_per_expert_logging,
    enable_activation_logging,
    enable_tokens_per_expert_logging,
    save_activations,
    save_tokens_per_expert,
)
from .async_utils import maybe_finalize_async_save
from .dgrad_logging import disable_dgrad_logging, enable_dgrad_logging, save_dgrads
from .global_vars import (
    destroy_global_vars,
    get_args,
    get_energy_monitor,
    get_one_logger,
    get_run_config,
    get_signal_handler,
    get_telemetry,
    get_tensorboard_writer,
    get_timers,
    get_train_state,
    get_wandb_writer,
)
from .theoretical_memory_usage import report_theoretical_memory
from .utils import (
    append_to_progress_log,
    calc_params_l2_norm,
    check_adlr_autoresume_termination,
    is_last_rank,
    logical_and_across_model_parallel_group,
    print_rank_0,
    print_rank_last,
    reduce_max_stat_across_model_parallel_group,
    report_memory,
    to_empty_if_meta_device,
)

_TensorMetricObserverCallback = Callable[..., None]

# Optional dependencies. Each is guarded so the module imports cleanly when the
# dependency is unavailable; the ``has_*``/``HAVE_*`` flags gate later usage.
try:
    from modelopt.torch.distill.plugins.megatron import get_tensor_shapes_adjust_fn_for_distillation

    from megatron.post_training.utils import maybe_enable_modelopt

    has_nvidia_modelopt = True
except ImportError:
    has_nvidia_modelopt = False

try:
    from megatron.core.distributed import TorchFullyShardedDataParallel as torch_FSDP

    HAVE_FSDP2 = True
except ImportError:
    HAVE_FSDP2 = False

# Module-level globals.
# Startup timestamps for tracking program initialization phases.
_STARTUP_TIMESTAMPS = {
    'slurm_job_start_time': None,  # Set by Slurm itself (SLURM_JOB_START_TIME env var)
    'launch_script_start': None,  # Set by the sbatch script, its own first line
    'launch_script_presrun': None,  # Set by the sbatch script, right before srun
    'program_start': None,  # Set by entry script before imports
    'main_entry': None,  # Set by entry script at start of __main__
    'pretrain_entry': None,  # Set at top of pretrain()
}

stimer = StragglerDetector()

# Per-iteration packed-sequence (THD) accumulator. The tensor holds TWO stats,
# both computed from the REAL ``cu_seqlens`` (i.e. unpadded sub-sequence lengths
# -- ``cu_seqlens_padded`` is intentionally ignored so that neither the
# per-chunk CP alignment padding nor any end-of-sequence padding is counted as
# useful work):
#   index 0 -> ``sum_i(L_i)``   (total real tokens; used for token-linear FLOPs:
#                               projections, MLP, MoE, MTP, logits)
#   index 1 -> ``sum_i(L_i**2)`` (used for core-attention FLOPs)
# Lives on GPU as fp64 so per-micro-batch updates run as fused kernels with
# no host sync; the only host sync happens once at ``consume`` time after a
# single 2-element all-reduce. ``_seqlen_stats_active`` flips to ``True`` the
# first time an update lands this iteration and is the gate that decides
# whether ``consume_*`` issues a collective at all -- unpacked BSHD runs
# never call ``update_*`` so the flag stays ``False`` and no collective fires.
# Right-padded SBHD validation (``--varlen-sbhd-validation``) feeds its real
# per-sample lengths through ``update_seqlen_stats_from_padding_mask`` so the
# padding tail is not reported as useful work either.
_seqlen_stats_in_iteration: Optional[torch.Tensor] = None
_seqlen_stats_active: bool = False
_seqlen_stats_are_global: bool = False

# Per-iteration vision-work stats, accumulated from the actual ``grid_thw``
# tensors consumed by multimodal forward steps:
#   index 0 -> total input patches, ``sum_i(T_i * H_i * W_i)``
#   index 1 -> bidirectional attention work, ``sum_i(T_i * (H_i * W_i) ** 2)``
#   index 2 -> total output tokens after spatial patch merging
#   index 3 -> "this rank saw runtime grid data" flag (0.0 / 1.0)
#   index 4 -> count of malformed grid rows seen (see ``update_*``)
#
# Slots 3 and 4 ride along in the same tensor so the whole protocol costs one
# all-reduce and one host sync per iteration. Slot 3 is summed and tested
# ``> 0``: it distinguishes "some rank reported vision work" from "every
# microbatch this iteration was text-only" (legitimately all-zero stats) and
# from "nothing was ever reported".
#
# As with language packed-sequence stats, every model-parallel rank sees the
# same grids while data-parallel ranks see different samples. ``consume_*``
# therefore all-reduces once and removes TP/CP/PP replication. Unlike the
# language decoder, the vision encoder itself is NOT partitioned by context
# parallelism -- it runs before ``_cp_split_for_forward`` and is forced onto a
# size-1 attention group, so every CP rank redundantly computes the entire
# vision forward. Dividing by ``cp_size`` here is still correct for a MODEL
# FLOPs metric (redundant compute is not useful work), it just means vision
# and language replicate across CP for different reasons -- the vision
# encoder isn't actually doing 1/cp_size of the work per rank the way the
# decoder is.
_VISION_FLOPS_STATS_SLOTS = 5
_VISION_FLOPS_PATCHES_SLOT = 0
_VISION_FLOPS_ATTN_SLOT = 1
_VISION_FLOPS_MERGED_SLOT = 2
_VISION_FLOPS_REPORTED_SLOT = 3
_VISION_FLOPS_INVALID_SLOT = 4
_vision_flops_stats_in_iteration: Optional[torch.Tensor] = None

# Only report memory for first 3 checkpoint saves.
num_checkpoints_memory_reported = 0
MAX_NUM_CHECKPOINTS_MEMORY_REPORTED = 3


def set_startup_timestamps(
    program_start=None,
    main_entry=None,
    launch_script_start=None,
    launch_script_presrun=None,
    slurm_job_start_time=None,
):
    """Set startup timestamps from the entry script.

    Call this after imports but before calling pretrain() to register
    the program start time and main entry time.

    Args:
        program_start: Timestamp captured at very start of program, before any imports.
        main_entry: Timestamp captured right after entering __main__ block.
        launch_script_start: Timestamp captured at the very top of the sbatch launch
            script, before any of its own setup work (mkdir, checkpoint symlinking,
            etc). Optional -- only meaningful if the launch script actually passes
            it through an env var; entry points that don't have no way to know this.
        launch_script_presrun: Timestamp captured by the launch script right before
            it invokes srun. The gap to program_start is container/scheduler
            overhead the launch script itself can't observe from inside Python.
        slurm_job_start_time: Slurm's own record of when the job was granted its
            allocation and started (SLURM_JOB_START_TIME env var, set by Slurm for
            every process in the job -- no cooperation from the launch script
            needed). Can be earlier than launch_script_start if there's
            prolog/scheduling overhead before the launch script's first line runs.
    """
    global _TRAIN_START_TIME, _STARTUP_TIMESTAMPS
    if program_start is not None:
        _TRAIN_START_TIME = program_start
        _STARTUP_TIMESTAMPS['program_start'] = program_start
    if main_entry is not None:
        _STARTUP_TIMESTAMPS['main_entry'] = main_entry
    if launch_script_start is not None:
        _STARTUP_TIMESTAMPS['launch_script_start'] = launch_script_start
    if launch_script_presrun is not None:
        _STARTUP_TIMESTAMPS['launch_script_presrun'] = launch_script_presrun
    if slurm_job_start_time is not None:
        _STARTUP_TIMESTAMPS['slurm_job_start_time'] = slurm_job_start_time


# OTel: module-level helpers imported once at startup.
try:
    from nemo.lens.helpers import managed_span as _otel_managed_span
    from nemo.lens.helpers import safe_set_span_attributes as _otel_safe_set_attrs
    from nemo.lens.helpers import trace_fn as _otel_trace_fn
    from nemo.lens.state import is_span_group_enabled as _otel_sg_enabled
except ImportError:
    from megatron.core.telemetry.fallbacks import is_span_group_enabled as _otel_sg_enabled
    from megatron.core.telemetry.fallbacks import managed_span as _otel_managed_span
    from megatron.core.telemetry.fallbacks import safe_set_span_attributes as _otel_safe_set_attrs
    from megatron.core.telemetry.fallbacks import trace_fn as _otel_trace_fn


# OTel: module-level state for the job-level spans -- module level rather than
# closures local to pretrain(), because train()'s own early-exit path (a few
# thousand lines away, a different function) needs to reach the same
# end-spans-then-shutdown sequence. Closures defined inside pretrain() aren't
# callable from there; these are.
#
# Structure (audit section L: NO run-long umbrellas). An incarnation emits a set of
# SEGMENTED traces rather than one tree, because a run-long root span is dead weight
# (its children live in their own traces anyway) and is LOST outright when a fault kill
# arrives before it can be ended and exported. There is deliberately no in-process
# 'workload' / 'megatron.pretrain' span: the authoritative run envelope is the
# reckoner's out-of-band slurm.job (from sacct), and every span here carries run
# identity (run_uuid / slurm.sluid / nvrx.cycle) on its RESOURCE attributes, which is
# what actually stitches the traces back together.
#
#   trace A: pre_startup            (top-level, fully backdated, CYCLE 0 / non-NVRx only:
#                                    SLURM_JOB_START_TIME -> launch_script_start, i.e. the
#                                    queue tail / prolog before our first line. Ends exactly
#                                    where the agent's nvrx.cold_start begins, so the two
#                                    tile instead of overlapping -- audit section K.)
#   trace B: megatron.startup       (own trace, fresh trace_id via an empty Context())
#            |- megatron.startup.launch_script   (backdated; plain-srun path only)
#            |- megatron.startup.container_load  (backdated; plain-srun path only)
#            |- megatron.startup.imports / .arg_parse / .inprocess_setup /
#            |  .in_job_setup / .initialize_megatron / .jit_fusion_options (backdated)
#            `- whatever runs live before train()'s loop (weight-hash check, sniff test,
#               cuda-graph setup) -- they attach to the current context
#   trace C_n: megatron.train       (one per checkpoint interval, each its own trace --
#              see _reroot_otel_interval; C_0 Links back to trace B, C_n Links to C_n-1)
#
# The launch_script/container_load children are only emitted when this process actually
# owns that window (the launch script passed presrun through AND we're not under NVRx,
# where nvrx.cold_start covers it -- see pretrain_hybrid.py). When they are emitted the
# startup trace is anchored at launch_script_start so they tile inside it; otherwise it
# is anchored at program_start.
_otel_startup_span = None
_otel_startup_span_ctx = None  # kept after the span ends, for the first interval's Link
_otel_ctx_module = None
_otel_startup_ctx_token = None
_otel_shutdown_done = False
# Trace segmentation: the steady-state loop is emitted as a series of megatron.train
# spans -- one per checkpoint interval -- instead of one run-long umbrella. Each is a
# compact [N iterations + checkpoint (+eval/sniff)] unit in its own trace, so it stays
# short and survives a fault-kill (it .end()s at the next boundary; a single umbrella
# only ends at loop exit, which a SIGKILL'd cycle never reaches). _otel_interval_span
# is the current block's root (a fresh trace_id, Linked back to the prior block -- and,
# for the first block, to this incarnation's megatron.startup trace);
# _otel_trace_interval_step is a dedicated per-loop counter (not
# `iteration`, which carries the resume offset) driving the save_interval-boundary
# re-root. Iterations/checkpoint/eval/sniff nest under it via _otel_managed_span.
_otel_interval_span = None
_otel_interval_ctx_token = None
_otel_trace_interval_step = 0
# Set once the atexit hook + SIGTERM handler have been installed, so a second
# pretrain() call in the same process can't stack duplicate registrations.
_otel_exit_hooks_installed = False


def _otel_telemetry_active():
    """True only when telemetry is initialized AND actually exporting.

    Gates the process-global side effects (the atexit hook, the SIGTERM handler) that
    exist purely to flush telemetry. With telemetry off there is nothing to flush, and
    installing them anyway would change the process's signal semantics -- a Python-level
    SIGTERM handler makes syscalls EINTR-restartable-through-Python and inserts us into
    the torchelastic/ft_launcher handler chain -- for a run that asked for none of it.

    Returns False both when nemo-lens is absent (get_telemetry() is None) and when it is
    present but disabled (the handle exists but is not exporting).
    """
    handle = get_telemetry()
    return handle is not None and bool(getattr(handle, 'is_exporting', False))


def _start_otel_job_spans(model_type, program_start):
    """Emit pre_startup and open this incarnation's megatron.startup trace.

    See the module comment above for the full picture. There are no run-long
    umbrella spans any more (audit section L): 'workload' and 'megatron.pretrain'
    used to wrap everything, but their children live in their own segmented traces,
    the goodput denominator is the reckoner's out-of-band slurm.job, and a run-long
    span is exactly the thing a fault SIGKILL destroys before it can be exported.
    So this function now does just two things:

      1. pre_startup -- fully backdated, top-level (emitted before any context is
         attached, so it roots its own trace). Only when the SLURM->launch-script gap
         is real; pretrain_hybrid.py suppresses it on NVRx restart cohorts.
      2. megatron.startup -- opened in an EMPTY Context() so it becomes the ROOT of a
         fresh trace instead of inheriting whatever is ambient, the same technique
         _reroot_otel_interval uses for the per-interval blocks. It uses the explicit
         span API (start_span + context.attach) rather than managed_span because it
         must stay open past the end of this function -- it closes in train(), just
         before the loop (see _end_otel_startup_span).

    Its backdated children (launch_script/container_load/imports/arg_parse/...) are
    already fully elapsed by the time we get here -- no tracer existed during imports
    and arg parsing, telemetry isn't initialized until parse_and_validate_args()
    returns -- so they are created-and-closed with explicit timestamps rather than
    being live spans; see _backdated_otel_span.
    """
    global _otel_startup_span, _otel_startup_span_ctx, _otel_ctx_module
    global _otel_startup_ctx_token

    if not _otel_sg_enabled('job'):
        return

    from nemo.lens.helpers import safe_set_span_attributes as _otel_set_attrs
    from opentelemetry import context as _otel_ctx
    from opentelemetry import trace as _otel_trace
    from opentelemetry.context import Context as _OtelContext

    _otel_ctx_module = _otel_ctx
    _otel_tracer = get_telemetry().tracer

    launch_script_start = _STARTUP_TIMESTAMPS.get('launch_script_start')
    launch_script_presrun = _STARTUP_TIMESTAMPS.get('launch_script_presrun')
    slurm_job_start_time = _STARTUP_TIMESTAMPS.get('slurm_job_start_time')
    _program_start_ns = int(program_start * 1e9) if program_start is not None else None

    # pre_startup: the gap between Slurm marking the job started and our own launch
    # script's first line actually running -- queue tail / prolog scripts / node setup.
    # Kept as a COARSE fallback for when the out-of-band SLURM reckoner isn't available
    # (that reconstructs this authoritatively from sacct). Emitted here, before anything
    # is attached to the context, so it is a top-level span in its own trace.
    #
    # It ends at launch_script_start, which on cycle 0 is the sbatch script's first line
    # -- the exact instant the NVRx agent starts nvrx.cold_start -- so pre_startup and
    # cold_start TILE. (They used to overlap by the whole cold-start window because
    # pretrain_hybrid.py overrode launch_script_start with the worker-spawn stamp on
    # every cohort including cycle 0; that override is now restart-only. Audit sect. K.)
    # On restart cohorts pretrain_hybrid.py drops slurm_job_start_time entirely, so the
    # guard below skips pre_startup: the agent's restart tree owns that window instead.
    if (
        launch_script_start is not None
        and slurm_job_start_time is not None
        and slurm_job_start_time < launch_script_start
    ):
        _backdated_otel_span('pre_startup', slurm_job_start_time, launch_script_start)

    # Do we own the pre-Python launch window (launch script start -> interpreter up)?
    # Only on the plain-srun path: the launch script has to have passed its pre-srun
    # stamp through, AND we must not be under NVRx (where the agent's nvrx.cold_start /
    # restart-cycle spans already describe that window -- pretrain_hybrid.py signals
    # this by dropping presrun on every NVRx cohort). When we do own it, fold it into
    # the startup trace: anchor the trace at launch_script_start so launch_script and
    # container_load tile inside it ahead of imports. Otherwise the startup trace starts
    # at program_start, as before, and neither child is emitted.
    _fold_launch_phases = (
        launch_script_start is not None
        and launch_script_presrun is not None
        and program_start is not None
        and launch_script_start <= launch_script_presrun <= program_start
    )
    _startup_start_ns = int(launch_script_start * 1e9) if _fold_launch_phases else _program_start_ns

    # Empty Context() -> no parent -> megatron.startup roots its OWN trace.
    _otel_startup_span = _otel_tracer.start_span(
        "megatron.startup", context=_OtelContext(), start_time=_startup_start_ns
    )
    _otel_mark_goodput(_otel_startup_span)
    # model_type used to ride on megatron.pretrain; keep it on the startup root now that
    # the umbrella is gone, so it is still queryable per incarnation.
    _otel_set_attrs(_otel_startup_span, {'megatron.model_type': str(model_type)})
    try:
        _otel_startup_span_ctx = _otel_startup_span.get_span_context()
    except Exception:  # noqa: BLE001 -- telemetry must never break training
        _otel_startup_span_ctx = None
    _otel_startup_ctx_token = _otel_ctx.attach(_otel_trace.set_span_in_context(_otel_startup_span))

    if _fold_launch_phases:
        _backdated_otel_span(
            'megatron.startup.launch_script', launch_script_start, launch_script_presrun
        )
        _backdated_otel_span(
            'megatron.startup.container_load', launch_script_presrun, program_start
        )


def _otel_mark_goodput(span):
    """Mark a manually created span as a goodput boundary.

    The job/startup structural spans are created via the explicit start_span API
    (they must outlive the function that opens them), so they cannot pass
    attributes through a managed_span call and are stamped by hand instead.
    Absent this attribute a span is profiling-only, which is the default for
    everything except the resiliency-accounting boundaries.
    """
    try:
        span.set_attribute('is_goodput_span', True)
    except Exception:  # noqa: BLE001 -- telemetry must never break training
        pass


def _backdated_otel_span(name, start, end):
    """Record an already-elapsed phase as a closed span with explicit timestamps."""
    if not _otel_sg_enabled('job') or start is None or end is None:
        return
    _otel_tracer = get_telemetry().tracer
    _s = _otel_tracer.start_span(name, start_time=int(start * 1e9))
    _otel_mark_goodput(_s)
    _s.end(end_time=int(end * 1e9))


def _end_otel_startup_span():
    """End the megatron.startup trace root and detach its token.

    This closes (and therefore exports) the whole startup trace. Safe to call more
    than once -- the None check makes it idempotent, since it may run once explicitly
    inside train() (after the preamble, before the loop) and again later via
    _end_otel_job_spans() if that first call never happened (early crash).

    _otel_startup_span_ctx is deliberately NOT cleared: the first interval block Links
    back to the startup trace, and by then the span itself is gone.
    """
    global _otel_startup_span
    if _otel_startup_span is not None:
        try:
            if _otel_ctx_module is not None and _otel_startup_ctx_token is not None:
                _otel_ctx_module.detach(_otel_startup_ctx_token)
        except Exception:  # noqa: BLE001 -- telemetry must never break training
            pass
        try:
            _otel_startup_span.end()
        except Exception:  # noqa: BLE001
            pass
        _otel_startup_span = None


def _start_otel_train_span():
    """Prepare the steady-state training loop's tracing.

    The loop is emitted as one megatron.train span per checkpoint interval rather
    than a single umbrella span; see the trace-segmentation note at the top of this
    module for why. This just resets the per-interval counter; the first loop pass
    opens the first megatron.train interval.

    Called after _end_otel_startup_span() (so the startup trace is closed and detached;
    the interval blocks root their own traces regardless, and the first one Links back
    to the startup trace via the span context kept in _otel_startup_span_ctx).
    """
    global _otel_trace_interval_step
    if not _otel_sg_enabled('job'):
        return
    _otel_trace_interval_step = 0  # restart the per-interval trace counter for this loop


def _reroot_otel_interval():
    """Close the current interval span and open the next as a new megatron.train
    span in a new trace (empty context -> fresh trace_id). See the trace-segmentation
    note at the top of this module for why the loop is segmented this way.

    Each interval is Linked to the prior interval (a chain), and the FIRST interval of
    this incarnation is Linked to its megatron.startup trace instead -- so a backend can
    walk startup -> block -> block -> ... even though they are all separate traces. There
    is no run-long span to link to any more (audit section L); run identity
    (run_uuid/sluid/nvrx.cycle) rides the resource attrs on every span, which is the
    primary correlation key. Iterations/checkpoint/eval/sniff nest under the block
    because they use _otel_managed_span, which attaches to the current context."""
    global _otel_interval_span, _otel_interval_ctx_token
    if get_telemetry() is None or not _otel_sg_enabled('job'):
        return
    from opentelemetry import context as _octx
    from opentelemetry import trace as _otr
    from opentelemetry.context import Context
    from opentelemetry.trace import Link

    prev = _otel_interval_span
    links = []
    try:
        if prev is not None:
            links.append(Link(prev.get_span_context()))
        elif _otel_startup_span_ctx is not None:
            # First block of this incarnation -> chain it to the startup trace.
            links.append(Link(_otel_startup_span_ctx))
    except Exception:  # noqa: BLE001
        links = []
    # Close the prior interval (detach its context, end the span) before opening the next.
    if prev is not None:
        try:
            if _otel_interval_ctx_token is not None:
                _octx.detach(_otel_interval_ctx_token)
        except Exception:  # noqa: BLE001
            pass
        try:
            prev.end()
        except Exception:  # noqa: BLE001
            pass
        _otel_interval_span = None
        _otel_interval_ctx_token = None
    try:
        sp = get_telemetry().tracer.start_span('megatron.train', context=Context(), links=links)
        _otel_mark_goodput(sp)
        _otel_interval_span = sp
        _otel_interval_ctx_token = _octx.attach(_otr.set_span_in_context(sp))
    except Exception:  # noqa: BLE001
        _otel_interval_span = None
        _otel_interval_ctx_token = None


def _maybe_reroot_otel_interval():
    """Called once at the top of each training-loop pass. Re-roots the trace at each
    checkpoint-frequency boundary using a dedicated counter (so groups are clean
    save_interval-sized chunks regardless of the resume offset in `iteration`).
    save_interval<=0 (no checkpointing) -> never re-roots (single trace, as before)."""
    global _otel_trace_interval_step
    freq = get_run_config().checkpoint.save_interval or 0
    if freq > 0 and (_otel_trace_interval_step % freq == 0):
        _reroot_otel_interval()
    _otel_trace_interval_step += 1


def _end_otel_interval_span():
    """Close the final interval root (loop exit / teardown). Idempotent."""
    global _otel_interval_span, _otel_interval_ctx_token
    if _otel_interval_span is not None:
        try:
            from opentelemetry import context as _octx

            if _otel_interval_ctx_token is not None:
                _octx.detach(_otel_interval_ctx_token)
        except Exception:  # noqa: BLE001
            pass
        try:
            _otel_interval_span.end()
        except Exception:  # noqa: BLE001
            pass
        _otel_interval_span = None
        _otel_interval_ctx_token = None


def _end_otel_train_span():
    """Close the final megatron.train interval span. Idempotent -- called on
    train()'s normal return and via _end_otel_job_spans() on the sys.exit() path
    (before the telemetry shutdown, so the last block survives)."""
    _end_otel_interval_span()


def _end_otel_job_spans():
    """Close whatever is still open (the current interval block, and startup if a
    crash/early-exit skipped its normal end point), then flush+shutdown telemetry.

    Since the run-long umbrellas are gone (audit section L) this is a short list --
    which is the point: there is no longer a long-lived span that a fault SIGKILL can
    destroy in the window between "training died" and "exporter flushed".

    This is the single place that does all of this, and every exit path --
    pretrain()'s own normal completion, train()'s early-exit
    (--exit-interval/duration/signal, which calls sys.exit() directly from inside
    train(), never returning control to the rest of pretrain()), the uncaught-exception
    path, the hard-terminate SIGTERM handler, and the atexit fallback -- must call this
    same function rather than reimplementing the sequence. Ending the spans before
    shutdown() matters: shutdown() flushes and tears down the provider, so anything
    ended afterward has nowhere left to export into. Safe to call more than once (e.g.
    once from train()'s early exit, again via atexit) -- span-ending is idempotent via
    the None checks in the two helpers, and the shutdown() call is separately guarded
    so it only actually fires once.
    """
    global _otel_shutdown_done

    _end_otel_train_span()  # end innermost first (train() sys.exit() path)
    _end_otel_startup_span()

    if not _otel_shutdown_done:
        _otel_handle = get_telemetry()
        if _otel_handle is not None:
            _otel_handle.shutdown()
        _otel_shutdown_done = True


def destroy_global_state():
    destroy_global_vars()
    destroy_num_microbatches_calculator()
    destroy_global_memory_buffer()
    SymmetricMemoryManager.destroy()
    destroy_model_parallel()
    destroy_rerun_state_machine()


def print_datetime(string, override_timestamp=None):
    """Note that this call will sync across all ranks. Use override_timestamp if provided;
    otherwise use current timestamp."""
    torch.distributed.barrier()
    if override_timestamp is None:
        time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')
    else:
        time_str = datetime.fromtimestamp(override_timestamp).strftime('%Y-%m-%d %H:%M:%S.%f')
    print_rank_0(f'[{string}] datetime: {time_str} ')


def update_seqlen_stats_from_cu_seqlens(cu_seqlens):
    """Add ``sum(L_i)`` and ``sum(L_i ** 2)`` from one micro-batch's REAL ``cu_seqlens``.

    Args:
        cu_seqlens: 1-D ``int32`` tensor of cumulative REAL (unpadded) sequence
            lengths (``[0, L_1, L_1 + L_2, ...]``). Pass the unpadded
            ``cu_seqlens`` rather than ``cu_seqlens_padded`` so the FLOPs
            metric reports useful work only, not work on CP-alignment or
            end-of-sequence padding tokens.

    Every rank in the same data-parallel group sees the same ``cu_seqlens`` (it is
    broadcast across TP/CP/PP). The per-micro-batch reduction stays on device --
    no ``.item()`` -- so this is a fused kernel launch with no host sync. The
    ``_seqlen_stats_active`` flag is set so that ``consume_*`` knows to issue
    the all-reduce; BSHD callers that never invoke this function leave the
    flag at ``False`` and pay zero collective cost.
    """
    global _seqlen_stats_in_iteration, _seqlen_stats_active, _seqlen_stats_are_global
    # Packing has already supplied the complete global batch, including all
    # microbatches. Forward calls on PP/VPP stages must not count it again.
    if _seqlen_stats_are_global:
        return
    if cu_seqlens is None or cu_seqlens.numel() < 2:
        return
    # Pin the accumulator to the current CUDA device when available so the
    # eventual all-reduce can use NCCL even if a caller passed a CPU tensor
    # (e.g. unit tests). Production always supplies a CUDA tensor.
    if _seqlen_stats_in_iteration is None:
        device = (
            torch.device(f'cuda:{torch.cuda.current_device()}')
            if torch.cuda.is_available()
            else cu_seqlens.device
        )
        _seqlen_stats_in_iteration = torch.zeros(2, dtype=torch.float64, device=device)
    seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(
        device=_seqlen_stats_in_iteration.device, dtype=torch.float64
    )
    _seqlen_stats_in_iteration[0] += seqlens.sum()
    _seqlen_stats_in_iteration[1] += (seqlens * seqlens).sum()
    _seqlen_stats_active = True
    _seqlen_stats_are_global = False


def set_seqlen_stats_in_iteration(total_real_tokens, seqlen_squared_sum):
    """Seed per-iteration THD FLOPs stats that were already computed globally."""
    global _seqlen_stats_in_iteration, _seqlen_stats_active, _seqlen_stats_are_global
    if total_real_tokens is None or seqlen_squared_sum is None:
        return
    if _seqlen_stats_in_iteration is None:
        device = (
            torch.device(f'cuda:{torch.cuda.current_device()}')
            if torch.cuda.is_available()
            else 'cpu'
        )
        _seqlen_stats_in_iteration = torch.zeros(2, dtype=torch.float64, device=device)
    _seqlen_stats_in_iteration[0] = float(total_real_tokens)
    _seqlen_stats_in_iteration[1] = float(seqlen_squared_sum)
    _seqlen_stats_active = True
    _seqlen_stats_are_global = True


def reset_seqlen_stats_in_iteration():
    """Discard any per-iteration sequence statistics accumulated so far.

    The producers run inside ``get_batch`` / ``forward_step``, so they also fire during
    evaluation forwards and in every forward/backward attempt the rerun state machine
    repeats for one logical iteration, while :func:`consume_seqlen_stats_in_iteration`
    drains the accumulator only once per training iteration. ``train_step`` calls this at
    the start of every attempt and ``evaluate`` on entry and exit, so a training
    iteration's FLOPs only ever see the micro-batches of its own, final attempt. The
    tensor stays allocated.
    """
    global _seqlen_stats_in_iteration, _seqlen_stats_active, _seqlen_stats_are_global
    if _seqlen_stats_in_iteration is not None:
        _seqlen_stats_in_iteration.zero_()
    _seqlen_stats_active = False
    _seqlen_stats_are_global = False


def update_seqlen_stats_from_padding_mask(padding_mask):
    """Add ``sum(L_i)`` and ``sum(L_i ** 2)`` from one right-padded SBHD micro-batch.

    Args:
        padding_mask: ``[micro_batch_size, seq_length]`` boolean tensor with
            ``True`` at padded positions (the layout emitted by
            ``VarlenDataset`` under ``--varlen-sbhd-validation``). The real
            length of sample ``i`` is its number of ``False`` entries.

    Padded SBHD validation runs every sample through the model at full
    ``seq_length``, but only the real tokens are useful work, so the reported
    FLOPs would otherwise count the padding tail (about 80% of the tokens for
    ~14K-token documents in a 64K window). Feeding the real lengths here makes
    the SBHD reference report the same useful-work FLOPs as its packed THD
    counterpart. Pass the CP-unsliced mask, and call this once per pipeline
    rank and micro-batch, like the packed-sequence callers of
    :func:`update_seqlen_stats_from_cu_seqlens`.
    """
    if padding_mask is None:
        return
    real_lens = (~padding_mask).sum(dim=1).to(torch.int32)
    cu_seqlens = torch.zeros(real_lens.numel() + 1, dtype=torch.int32, device=real_lens.device)
    cu_seqlens[1:] = torch.cumsum(real_lens, dim=0)
    update_seqlen_stats_from_cu_seqlens(cu_seqlens)


def consume_seqlen_stats_in_iteration() -> Tuple[Optional[float], Optional[float]]:
    """Read, reset and globally reduce the per-iteration packed-sequence stats.

    Returns:
        ``(total_real_tokens, seqlen_squared_sum)`` summed across the whole
        global batch (all DP ranks combined) for packed (THD) iterations.
        Both are ``None`` if no update happened this iteration -- the BSHD
        path -- so the caller forwards them straight to
        ``num_floating_point_operations`` and takes its closed-form
        ``batch_size * seq_length`` / ``batch_size * seq_length ** 2`` defaults
        without paying for a collective.

        ``sum(L_i)`` and ``sum(L_i ** 2)`` are mathematically independent (you
        cannot derive one from the other), so both must be tracked. Computing
        them in tandem costs essentially nothing: the per-micro-batch updates
        fuse onto one device tensor and consume issues a single 2-element
        all-reduce.

    Sync cost: exactly ONE all-reduce of a 2-element ``float64`` tensor and ONE
    host sync (``tolist()``). Skipped entirely when the flag is ``False``.

    All ranks within one DP group accumulated identical values (``cu_seqlens`` is
    replicated across TP/CP/PP); the world all-reduce therefore overcounts by a
    factor of ``TP * CP * PP``, which we divide out.
    """
    global _seqlen_stats_in_iteration, _seqlen_stats_active, _seqlen_stats_are_global
    if not _seqlen_stats_active:
        # BSHD path: never allocated the tensor; tell the caller to use the
        # closed-form defaults.
        return None, None
    t = _seqlen_stats_in_iteration
    if _seqlen_stats_are_global:
        dedup = 1
    elif torch.distributed.is_initialized() and mpu.model_parallel_is_initialized():
        torch.distributed.all_reduce(t)
        tp_size = max(mpu.get_tensor_model_parallel_world_size(), 1)
        cp_size = max(mpu.get_context_parallel_world_size(), 1)
        pp_size = max(mpu.get_pipeline_model_parallel_world_size(), 1)
        dedup = tp_size * cp_size * pp_size
    else:
        # No model-parallel state -> treat as a single rank, no reduction.
        # This is the standalone unit-test path; production always initializes mpu.
        dedup = 1
    # Single host sync drains both stats at once.
    total_real_tokens, seqlen_squared_sum = t.tolist()
    # Reset for the next iteration. Keep the tensor allocated so subsequent
    # iterations reuse it without reallocating.
    t.zero_()
    _seqlen_stats_active = False
    _seqlen_stats_are_global = False
    return total_real_tokens / dedup, seqlen_squared_sum / dedup


def _dsa_sparse_core_scale(total_real_tokens, seqlen_squared_sum, dsa_indexer_topk):
    """Fraction of dense causal (query, key) pairs that DSA actually attends to.

    A DSA layer scores every past position with the indexer but runs attention
    only over the ``dsa_indexer_topk`` highest-scoring keys, so its core
    attention cost is ``sum_i(min(i, topk))`` pairs per sequence instead of the
    dense causal ``L^2 / 2``. Returns the ratio between the two, i.e. the
    factor the dense core-attention coefficient must be scaled by.

    The caller only has the batch aggregates ``sum_i(L_i)`` and
    ``sum_i(L_i ** 2)``, not the individual sequence lengths, so the ratio is
    evaluated at the length-weighted mean ``sum(L^2) / sum(L)``. That is exact
    when every sequence in the batch has the same length (the usual packed-THD
    benchmark case) and, for ragged batches, weights toward the long sequences
    that dominate attention cost. Collapses to ``1.0`` when the sequences are
    no longer than ``topk``, where top-k selects everything and attention is
    dense.
    """
    if not dsa_indexer_topk or total_real_tokens <= 0 or seqlen_squared_sum <= 0:
        return 1.0
    mean_seqlen = seqlen_squared_sum / total_real_tokens
    # Average attended KV entries per query: ``min(i, topk)`` averaged over the
    # sequence, approximated as ``eff * (1 - eff / (2 * L))`` with
    # ``eff = min(topk, floor(L))``. The exact discrete average has ``eff - 1``
    # in the correction term; the O(1/L) difference is below the precision of
    # this estimate.
    eff = min(dsa_indexer_topk, math.floor(mean_seqlen))
    attended = eff * (1 - eff / (2 * mean_seqlen))
    # Dense causal attention averages ~``mean_seqlen / 2`` keys per query.
    return attended / (mean_seqlen / 2)


def _logit_flops_per_token(hidden_size, vocab_size, mtp_num_layers=0, mtp_detach_heads=False):
    """Return training FLOPs per token for the final and MTP logit projections.

    The final language-model head always participates in forward, dgrad, and
    wgrad. MTP draft heads do the same by default, but ``mtp_detach_heads``
    detaches their shared output weight and therefore removes only wgrad; the
    draft hidden states still require dgrad for the MTP layer parameters.
    """
    fma_expansion_factor = 2
    forward_backward_expansion_factor = 3
    mtp_forward_backward_expansion_factor = (
        2 if mtp_detach_heads else forward_backward_expansion_factor
    )
    return (
        fma_expansion_factor
        * hidden_size
        * vocab_size
        * (
            forward_backward_expansion_factor
            + mtp_num_layers * mtp_forward_backward_expansion_factor
        )
    )


def _dsa_indexer_flops(
    *,
    hidden_size,
    q_lora_rank,
    n_heads,
    head_dim,
    num_indexer_layers,
    dsa_indexer_loss_enabled: bool,
    dsa_indexer_use_sparse_loss=False,
    sparse_core_scale=1.0,
    total_tokens=0,
    seqlen_squared_sum=0,
    dsa_indexer_topk=None,
    dsa_indexer_kpool=1,
):
    """DSA lightning-indexer FLOPs coefficients, fwd/bwd expansion included.

    Counts the indexer's projections (a Q projection off the shared ``q_lora``
    residual, the ``linear_wk`` key path, and the per-head ``weights_proj``)
    plus its dense scoring pass of every query against every past token under
    a causal mask. Scoring is ``O(L^2)`` even though the attention consuming
    it is sparse. The indexer KL loss (``dsa_indexer_loss_coeff``) and the
    top-k selection itself are NOT counted: like everywhere else in this file
    only the model's defining GEMMs enter the estimate, not auxiliary-loss or
    sorting work.

    Only ``num_indexer_layers`` indexer executions pay: with cross-layer index
    sharing (``dsa_indexer_topk_freq``) the layers in between reuse the most
    recent top-k (see ``is_dsa_skip_topk_layer``). Repeated MTP may execute the
    same physical indexer multiple times.

    The indexer does NOT get the global fwd+bwd factor of 3. It is trained
    only by its own KL loss, so ``DSAttention.forward`` runs it under
    ``torch.no_grad()`` unless ``dsa_indexer_loss_coeff > 0`` (which defaults
    to None), and even then ``x`` / ``qr`` are detached so no gradient leaves
    the indexer:

      * loss off -> forward only, everything is 1x.
      * loss on  -> the projections (wq_b / wk / weights_proj) read a detached
        input, so autograd skips their dgrad and they pay fwd + wgrad = 2x.
        The scoring GEMM has two activation operands that both need gradients
        to reach those weights, so it pays fwd + dq + dk. Forward scoring is
        always dense (top-k selection needs every score). How much of the
        backward is dense depends on the loss variant:

          - dense KL (``dsa_indexer_use_sparse_loss=False``, the default):
            every causal (query, key) pair carries a gradient, so
            dq + dk are dense too and the scoring pays 3x.
          - sparse KL (``dsa_indexer_use_sparse_loss=True``): the KL is
            taken over the selected top-k keys only, so the score gradient is
            zero outside them and dq + dk span just the top-k pairs. The
            scoring pays ``1 + 2 * sparse_core_scale``, with
            ``sparse_core_scale`` the same top-k / dense pair ratio that
            ``_dsa_sparse_core_scale`` applies to core attention. The fused
            cuDNN backend (``_compute_sparse_indexer_loss_and_grads``)
            executes exactly this sparse backward; the reference PyTorch path
            multiplies a dense zero-padded gradient instead, which is an
            implementation detail and, like the dense-masked reference
            attention, does not enter the model FLOPs count.

    Whether the indexer is trained is part of the training procedure rather
    than the kernel schedule, so it belongs in this model-FLOPs count.
    The caller derives ``dsa_indexer_loss_enabled`` from the configured loss
    coefficient; its magnitude affects gradients but not the FLOPs count.

    Returns ``(token_linear, core)`` INCLUDING the fwd/bwd and FMA factors.
    Multiply ``token_linear`` by the real token count and ``core`` by
    ``sum_i(L_i ** 2)``.

    With KPool (``dsa_indexer_kpool > 1``) the indexer scores complete key pools
    plus a per-token gate: forward only when frozen, and with the backward of
    the sparse pool-level loss when trained (KPool rejects the dense loss);
    that case delegates to the shared counter in
    ``megatron.training.logging.dsa_flops``, which needs the batch statistics
    ``total_tokens`` and ``seqlen_squared_sum``.
    """
    if dsa_indexer_kpool > 1:
        return _dsa_kpool_indexer_flops(
            total_tokens=total_tokens,
            seqlen_squared_sum=seqlen_squared_sum,
            hidden_size=hidden_size,
            q_lora_rank=q_lora_rank,
            n_heads=n_heads,
            head_dim=head_dim,
            num_indexer_layers=num_indexer_layers,
            dsa_indexer_loss_enabled=dsa_indexer_loss_enabled,
            dsa_indexer_use_sparse_loss=dsa_indexer_use_sparse_loss,
            dsa_indexer_topk=dsa_indexer_topk,
            dsa_indexer_kpool=dsa_indexer_kpool,
        )
    if num_indexer_layers <= 0:
        return 0, 0
    if q_lora_rank is None:
        # Mirrors DSAIndexer's own fallback when the model has no q lora rank.
        q_lora_rank = hidden_size
    index_dim = n_heads * head_dim
    token_linear = num_indexer_layers * (
        q_lora_rank * index_dim  # wq_b
        + hidden_size * head_dim  # wk
        + hidden_size * n_heads  # weights_proj
    )
    # Scoring each query against every past token under a causal mask (/2).
    core = num_indexer_layers * index_dim / 2
    fma_expansion_factor = 2
    if not dsa_indexer_loss_enabled:
        token_expansion, core_expansion = 1, 1
    else:
        # Projections: fwd + wgrad (input is detached, no dgrad).
        token_expansion = 2
        # Scoring: dense fwd + dq + dk, where dq/dk cover only the top-k pairs
        # under the sparse KL loss (see docstring).
        core_expansion = 1 + 2 * (sparse_core_scale if dsa_indexer_use_sparse_loss else 1.0)
    return (
        token_expansion * fma_expansion_factor * token_linear,
        core_expansion * fma_expansion_factor * core,
    )


def _standard_layer_numbers_for_execution(
    num_decoder_layers, *, mtp_num_layers=0, mtp_use_repeated_layer=False
):
    """Return standard-model layer numbers in their runtime execution order.

    Decoder layers use global numbers ``1..N``. Independent MTP layers use
    ``N+1..N+D``, while repeated MTP builds only layer ``N+1`` and executes it
    ``D`` times.
    """
    layer_numbers = list(range(1, num_decoder_layers + 1))
    mtp_num_layers = mtp_num_layers or 0
    if mtp_use_repeated_layer and mtp_num_layers > 0:
        layer_numbers.extend([num_decoder_layers + 1] * mtp_num_layers)
    else:
        layer_numbers.extend(range(num_decoder_layers + 1, num_decoder_layers + mtp_num_layers + 1))
    return layer_numbers


def _num_dsa_indexer_layers(
    num_decoder_layers,
    skip_topk_offset,
    topk_freq,
    *,
    mtp_num_layers=0,
    mtp_use_repeated_layer=False,
    mtp_shares_sparse_attention_index=False,
):
    """Count DSA indexer executions on the standard-model path.

    Cross-layer top-k sharing is tied to the physical layer number, so repeated
    MTP normally executes its one indexer ``D`` times. When repeated MTP shares
    its sparse-attention index, only depth 0 executes the indexer.
    """

    def computes_index(layer_number):
        return not is_dsa_skip_topk_layer(layer_number, skip_topk_offset or 0, topk_freq or 1)

    layer_numbers = _standard_layer_numbers_for_execution(
        num_decoder_layers,
        mtp_num_layers=mtp_num_layers,
        mtp_use_repeated_layer=mtp_use_repeated_layer,
    )
    if mtp_use_repeated_layer and mtp_num_layers > 0 and mtp_shares_sparse_attention_index:
        layer_numbers = layer_numbers[: num_decoder_layers + 1]
    return sum(computes_index(layer_number) for layer_number in layer_numbers)


def _vision_flops_stats_tensor(reference: torch.Tensor | None = None) -> torch.Tensor:
    """Return the per-iteration vision stats buffer, allocating it on first use."""
    global _vision_flops_stats_in_iteration
    if _vision_flops_stats_in_iteration is None:
        if torch.cuda.is_available():
            device = torch.device(f'cuda:{torch.cuda.current_device()}')
        elif reference is not None:
            device = reference.device
        else:
            device = torch.device("cpu")
        _vision_flops_stats_in_iteration = torch.zeros(
            _VISION_FLOPS_STATS_SLOTS, dtype=torch.float64, device=device
        )
    return _vision_flops_stats_in_iteration


def update_vision_model_flops_stats(grid_thw: torch.Tensor | None, spatial_merge_size: int) -> None:
    """Accumulate vision-token shape statistics for one microbatch.

    Args:
        grid_thw: ``[num_images_or_videos, 3]`` tensor containing the
            post-patch-embedding ``(T, H, W)`` grid for each vision input.
            ``None`` records an explicit text-only microbatch.
        spatial_merge_size: Spatial patch-merger factor used by the vision
            encoder.

    Must be called by every rank on every microbatch whenever
    ``args.count_vision_model_flops`` is set -- including for text-only or
    empty microbatches, for which ``grid_thw=None`` records an explicit zero.
    ``consume_vision_model_flops_stats`` decides whether to enter its
    collective from that config flag alone, so a rank that silently skipped
    the update would not desync the job, but it would drop its share of the
    global batch from the reported FLOPs.

    The update stays on device and records the three sufficient statistics
    needed by the Qwen3.5-VL FLOPs formula. Each temporal frame is a separate
    bidirectional-attention sequence, matching the encoder's packed THD
    ``cu_seqlens`` construction. Malformed grid values are accumulated into a
    device-side counter rather than checked eagerly, so production CUDA grids
    are validated with the same strictness as CPU ones at no extra host sync;
    ``consume_*`` raises on the reduced counter.
    """
    if spatial_merge_size is None or spatial_merge_size <= 0:
        raise ValueError(f"vision spatial_merge_size must be positive, got {spatial_merge_size}")
    stats = _vision_flops_stats_tensor(grid_thw)
    if grid_thw is None or grid_thw.numel() == 0:
        # An explicit text-only (or vision-free) microbatch still counts as a
        # report: the iteration's vision work is genuinely zero, which is a
        # different statement from "no runtime grids were ever available".
        stats[_VISION_FLOPS_REPORTED_SLOT] += 1.0
        return
    if grid_thw.ndim != 2 or grid_thw.shape[1] != 3:
        raise ValueError(
            "vision grid_thw must have shape [num_images_or_videos, 3], "
            f"got {tuple(grid_thw.shape)}"
        )

    grid = grid_thw.to(device=stats.device, dtype=torch.float64)
    temporal, height, width = grid.unbind(dim=1)
    # Device-side validation: non-positive extents, or an H/W that the patch
    # merger's ``view(-1, merge_dim)`` reshape could not consume. Counted, not
    # raised, to keep this path free of a device-to-host sync.
    not_positive = (grid <= 0).any(dim=1)
    not_mergeable = (torch.remainder(grid[:, 1:], spatial_merge_size) != 0).any(dim=1)
    invalid = not_positive | not_mergeable
    stats[_VISION_FLOPS_INVALID_SLOT] += invalid.to(torch.float64).sum()

    patches_per_frame = height * width
    merged_height = torch.div(height, spatial_merge_size, rounding_mode='floor')
    merged_width = torch.div(width, spatial_merge_size, rounding_mode='floor')
    stats[_VISION_FLOPS_PATCHES_SLOT] += (temporal * patches_per_frame).sum()
    stats[_VISION_FLOPS_ATTN_SLOT] += (temporal * patches_per_frame * patches_per_frame).sum()
    stats[_VISION_FLOPS_MERGED_SLOT] += (temporal * merged_height * merged_width).sum()
    stats[_VISION_FLOPS_REPORTED_SLOT] += 1.0


def consume_vision_model_flops_stats(
    count_vision_model_flops: bool,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Read, reset, and globally reduce per-iteration vision shape stats.

    Args:
        count_vision_model_flops: ``args.count_vision_model_flops`` -- a
            config value identical on every rank. Whether to enter the
            distributed all-reduce is decided by THIS value alone, never by
            whether ``update_vision_model_flops_stats`` happened to be called
            locally this iteration: a rank whose data iterator ran dry (or
            whose model wrapper lacks a ``.training`` attribute) must still
            enter the same collective its peers enter, or the job desyncs.
            Ranks with nothing to report contribute a zero tensor, and the
            "did anyone report" flag is reduced inside the same collective.

    Returns:
        ``(total_patches, attention_seqlen_squared_sum, merged_tokens)`` for
        the global batch. Returns ``(None, None, None)`` when vision FLOPs
        counting is disabled, or when it is enabled but no rank supplied any
        runtime grid this iteration.

    Raises:
        ValueError: if any rank accumulated a malformed ``grid_thw`` row.
    """
    if not count_vision_model_flops:
        return None, None, None

    stats = _vision_flops_stats_tensor()
    if torch.distributed.is_initialized() and mpu.model_parallel_is_initialized():
        # Unconditional when the feature is on, so collective participation is
        # a global invariant rather than a function of local activity.
        torch.distributed.all_reduce(stats)
        tp_size = max(mpu.get_tensor_model_parallel_world_size(), 1)
        cp_size = max(mpu.get_context_parallel_world_size(), 1)
        pp_size = max(mpu.get_pipeline_model_parallel_world_size(), 1)
        dedup = tp_size * cp_size * pp_size
    else:
        # No model-parallel state -> single-rank path (standalone unit tests;
        # production always initializes mpu).
        dedup = 1

    # Single host sync drains every slot at once.
    total_patches, attention_seqlen_squared_sum, merged_tokens, num_reported, num_invalid = (
        stats.tolist()
    )
    # Reset for the next iteration, keeping the tensor allocated.
    stats.zero_()

    if num_invalid > 0:
        raise ValueError(
            f"{int(num_invalid)} vision grid_thw row(s) this iteration had a non-positive "
            "extent, or a height/width not divisible by vision_spatial_merge_size"
        )
    if num_reported == 0:
        return None, None, None
    return (total_patches / dedup, attention_seqlen_squared_sum / dedup, merged_tokens / dedup)


def _num_hybrid_dsa_indexer_layers(
    hybrid_layer_pattern, num_layers, skip_topk_offset, topk_freq, main_layer_numbers=None
):
    """Count DSA indexer executions at actual main and nested-MTP layer numbers (the main
    layers restricted to ``main_layer_numbers`` when given: ``loop_metric_layer_numbers``)."""
    from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols, parse_hybrid_pattern

    parsed = parse_hybrid_pattern(hybrid_layer_pattern)
    main_pattern = (parsed.main_pattern or "").replace(Symbols.PIPE, "")

    def is_indexer(layer_type, layer_number):
        return layer_type == Symbols.DS_ATTENTION and not is_dsa_skip_topk_layer(
            layer_number, skip_topk_offset or 0, topk_freq or 1
        )

    count = sum(
        is_indexer(layer_type, layer_number)
        for layer_number, layer_type in enumerate(main_pattern, start=1)
        if main_layer_numbers is None or layer_number in main_layer_numbers
    )
    if parsed.mtp_pattern is not None:
        indexers_per_mtp_depth = sum(
            is_indexer(layer_type, num_layers + inner_layer_number)
            for inner_layer_number, layer_type in enumerate(parsed.mtp_pattern, start=1)
        )
        count += indexers_per_mtp_depth * parsed.mtp_num_depths
    return count


def _dsv4_hybrid_self_attention_flops(
    *,
    hidden_size,
    num_attention_heads,
    v_head_dim,
    q_lora_rank,
    o_groups,
    o_lora_rank,
    csa_window_size,
    seq_length,
    n_layers_r0,
    n_layers_r4,
    n_layers_r128,
    dsa_indexer_n_heads,
    dsa_indexer_head_dim,
    dsa_indexer_topk,
    csa_dense_mode=False,
):
    """Per-iteration DSv4-hybrid self-attention FLOPs coefficients.

    DSv4 attention layers are MLA-based but replace full ``O(L^2)`` core
    attention with sparse attention (sliding window + compressed-KV), plus a
    main compressor and, on ``ratio==4`` layers, a learned indexer (DSA). This
    is the SINGLE SOURCE OF TRUTH shared by the standard-model path
    (``transformer_flops``) and the hybrid-model path (``hybrid_flops``): the
    two differ only in how they obtain the per-ratio attention-layer counts
    (a ``csa_compress_ratios`` list vs. Window/CSA/HCA pattern symbols).

    Layer-type ratios:
      * ``r==0``   (Window): window-only attention; no compressor / indexer.
      * ``r==4``   (CSA):    window + learned-topk over compressed KV
        (compressor + indexer).
      * ``r==128`` (HCA):    window + all compressed KV (compressor only).

    ``csa_dense_mode`` makes ``r==4`` layers attend to every compressed key
    (an ``L^2`` term) with no indexer. ``seq_length`` caps the learned top-k;
    the hybrid path passes the token-weighted mean real sequence length when DSv4
    is detected from the layer pattern alone.

    Returns ``(token_linear, core)`` WITHOUT the fwd+bwd (x3) or FMA (x2)
    expansion factors -- the caller applies those. Multiply ``token_linear`` by
    the real (unpadded) token count and ``core`` by ``sum_i(L_i ** 2)``.
    """
    n_attn_layers = n_layers_r0 + n_layers_r4 + n_layers_r128

    # ---- MLA projections (token-linear, per attention layer) ----
    # DSv4 hybrid MLA: ``qk_head_dim + qk_pos_emb_head_dim == v_head_dim`` and the
    # joint KV is a single ``hidden -> v_head_dim`` projection; the output uses a
    # grouped low-rank ``(o_groups x o_lora_rank)`` projection (NOT the dense
    # ``num_heads * v_head_dim -> hidden`` projection of plain MLA).
    q_term = q_lora_rank * (hidden_size + num_attention_heads * v_head_dim + 1)
    kv_term = hidden_size * v_head_dim + v_head_dim
    o_term = num_attention_heads * v_head_dim * o_lora_rank + o_groups * o_lora_rank * hidden_size
    mla_proj_term = (q_term + kv_term + o_term) * n_attn_layers

    # ---- Sparse attention (replaces full core attention) ----
    # Split into token-linear parts (window attention, constant per token) and
    # L^2 parts (compressed-KV attention, scales with sequence length) so THD
    # packed sequences get correct ``seqlen_squared_sum`` scaling.
    # r=0: window-only, fixed per-token cost.
    sparse_attn_r0 = n_layers_r0 * num_attention_heads * csa_window_size * v_head_dim * 2
    # r=128: window (token-linear) + all compressed KV (L^2). Compressed
    # positions per token ~= L/(128*2) (causal /2), x2 for QK^T + softmax@V ->
    # L^2 coefficient ``num_heads * v_head_dim / 128``.
    sparse_attn_r128_window = n_layers_r128 * num_attention_heads * csa_window_size * v_head_dim * 2
    sparse_attn_r128_core = n_layers_r128 * num_attention_heads * v_head_dim / 128

    # ---- Main compressor (ratio > 0 layers) ----
    # Two projections per layer (wkv + wgate): ``hidden -> coff * v_head_dim``.
    # ratio == 4: coff = 2 (overlapping windows); ratio == 128: coff = 1.
    main_compressor_term = (
        n_layers_r4 * hidden_size * (2 * v_head_dim) * 2
        + n_layers_r128 * hidden_size * (1 * v_head_dim) * 2
    )

    # ---- r=4 layers: sparse attention + indexer ----
    if n_layers_r4 > 0 and csa_dense_mode:
        # Dense CSA: window (token-linear) + all ~L/4 compressed keys (L^2), no indexer.
        sparse_attn_r4 = n_layers_r4 * num_attention_heads * csa_window_size * v_head_dim * 2
        sparse_attn_r4_core = n_layers_r4 * num_attention_heads * v_head_dim / 4
        indexer_token_term = 0
        indexer_scoring_core = 0
    elif n_layers_r4 > 0:
        assert (
            dsa_indexer_n_heads is not None
        ), "dsa_indexer_n_heads must be set for dsv4_hybrid with ratio==4 layers."
        assert (
            dsa_indexer_head_dim is not None
        ), "dsa_indexer_head_dim must be set for dsv4_hybrid with ratio==4 layers."
        assert (
            dsa_indexer_topk is not None
        ), "dsa_indexer_topk must be set for dsv4_hybrid with ratio==4 layers."
        effective_topk_4 = min(dsa_indexer_topk, seq_length // 4)
        avg_comp_4 = effective_topk_4 * (1 - effective_topk_4 * 4 / (2 * seq_length))
        sparse_attn_r4 = (
            n_layers_r4 * num_attention_heads * (csa_window_size + avg_comp_4) * v_head_dim * 2
        )
        # Indexer token-linear: compressor (coff=2, wkv + wgate), Q proj, weights proj.
        indexer_token_term = (
            n_layers_r4 * hidden_size * (2 * dsa_indexer_head_dim) * 2
            + n_layers_r4 * q_lora_rank * dsa_indexer_n_heads * dsa_indexer_head_dim
            + n_layers_r4 * hidden_size * dsa_indexer_n_heads
        )
        # Indexer L^2: scoring each query against ~L/4 compressed positions.
        indexer_scoring_core = n_layers_r4 * dsa_indexer_n_heads * dsa_indexer_head_dim / 4
        sparse_attn_r4_core = 0
    else:
        sparse_attn_r4 = 0
        sparse_attn_r4_core = 0
        indexer_token_term = 0
        indexer_scoring_core = 0

    token_linear = (
        mla_proj_term
        + sparse_attn_r0
        + sparse_attn_r4
        + sparse_attn_r128_window
        + main_compressor_term
        + indexer_token_term
    )
    core = sparse_attn_r128_core + sparse_attn_r4_core + indexer_scoring_core
    return token_linear, core


_vision_flops_missing_runtime_stats_warned: bool = False


def validate_vision_flops_metadata(args) -> None:
    """Validate ``count_vision_model_flops`` metadata and precompute derived scalars.

    Call this once, at model-construction time, right after a model
    registry's ``vision_flops_fn`` sets ``args.count_vision_model_flops`` and
    the ``vision_*`` fields (see
    ``examples/multimodal_dev/pretrain_multimodal.py:model_provider``, which
    calls this centrally right after ``vision_flops_fn`` -- individual
    ``vision_flops_fn`` implementations, e.g.
    ``examples/multimodal_dev/models/qwen35_vl/factory.py:set_vision_flops_metadata``,
    do not need to call it themselves).
    Doing this eagerly means a misconfigured variant or missing/invalid field
    raises before the dataloader and optimizer are built, instead of at
    iteration 1 inside the training loop. It also means
    ``_num_multimodal_extra_floating_point_operations`` -- which runs every
    iteration, from both the train loop and ``training_log``'s throughput
    computation -- only has to do arithmetic on the precomputed scalars set
    here, not re-validate config that cannot change after model construction.
    """
    if not getattr(args, "count_vision_model_flops", False):
        return

    vision_flops_variant = getattr(args, "vision_flops_variant", None)
    if vision_flops_variant != "qwen35_vl":
        raise ValueError(f"Unsupported vision FLOPs variant: {vision_flops_variant!r}")

    required_fields = (
        "vision_num_layers",
        "vision_hidden_size",
        "vision_ffn_hidden_size",
        "vision_num_attention_heads",
        "vision_patch_size",
        "vision_temporal_patch_size",
        "vision_spatial_merge_size",
        "vision_in_channels",
        "vision_out_hidden_size",
    )
    missing_fields = [field for field in required_fields if getattr(args, field, None) is None]
    if missing_fields:
        raise ValueError("Missing Qwen3.5-VL vision FLOPs metadata: " + ", ".join(missing_fields))

    hidden_size = args.vision_hidden_size
    num_attention_heads = args.vision_num_attention_heads
    spatial_merge_size = args.vision_spatial_merge_size
    positive_fields = {
        "vision_num_layers": args.vision_num_layers,
        "vision_hidden_size": hidden_size,
        "vision_ffn_hidden_size": args.vision_ffn_hidden_size,
        "vision_num_attention_heads": num_attention_heads,
        "vision_patch_size": args.vision_patch_size,
        "vision_temporal_patch_size": args.vision_temporal_patch_size,
        "vision_spatial_merge_size": spatial_merge_size,
        "vision_in_channels": args.vision_in_channels,
        "vision_out_hidden_size": args.vision_out_hidden_size,
    }
    invalid_fields = [f"{field}={value}" for field, value in positive_fields.items() if value <= 0]
    if invalid_fields:
        raise ValueError(
            "Qwen3.5-VL vision FLOPs metadata must be positive: " + ", ".join(invalid_fields)
        )

    kv_channels = getattr(args, "vision_kv_channels", None)
    if kv_channels is None:
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                "vision_hidden_size must be divisible by vision_num_attention_heads "
                "when vision_kv_channels is unset"
            )
        kv_channels = hidden_size // num_attention_heads
    elif kv_channels <= 0:
        raise ValueError(f"vision_kv_channels must be positive, got {kv_channels}")

    # Derived scalars fixed at model-construction time; the per-iteration
    # path below reads these directly instead of recomputing them.
    args.vision_projection_size = kv_channels * num_attention_heads
    args.vision_patch_dim = (
        args.vision_in_channels
        * args.vision_temporal_patch_size
        * args.vision_patch_size
        * args.vision_patch_size
    )
    args.vision_merge_dim = hidden_size * spatial_merge_size**2


def _num_multimodal_extra_floating_point_operations(
    args,
    vision_total_tokens_in_batch=None,
    vision_seqlen_squared_sum_in_batch=None,
    vision_merged_tokens_in_batch=None,
):
    """Estimate training FLOPs outside the language decoder stack.

    This follows the existing decoder convention: count the dominant
    projections and attention matrix multiplications, including forward,
    weight-gradient, and data-gradient work, while omitting comparatively
    small elementwise operations such as normalization, GELU, RoPE, and
    residual additions.

    Metadata validation and derived-scalar precomputation happen once, at
    model-construction time, in ``validate_vision_flops_metadata`` -- see
    there. This function assumes that already ran successfully whenever
    ``count_vision_model_flops`` is set.

    The vision terms are driven exclusively by the runtime ``grid_thw``
    statistics the forward step reported. When an entry point does not report
    them, the vision contribution is omitted (and a one-time warning is
    logged) rather than synthesised from nominal architecture metadata: a
    fabricated-but-plausible number would silently feed MFU comparisons and
    perf regression tracking.
    """
    if not getattr(args, "count_vision_model_flops", False):
        return 0

    global _vision_flops_missing_runtime_stats_warned

    projection_size = getattr(args, "vision_projection_size", None)
    if projection_size is None:
        # The derived scalars are only ever set by validate_vision_flops_metadata.
        # An entry point that sets count_vision_model_flops itself, without
        # routing through that validator, would otherwise fail here with a bare
        # AttributeError at the first training iteration.
        raise ValueError(
            "count_vision_model_flops is set but the vision FLOPs metadata was never "
            "validated. Call megatron.training.training.validate_vision_flops_metadata(args) "
            "at model-construction time (see "
            "examples/multimodal_dev/pretrain_multimodal.py:model_provider)."
        )
    hidden_size = args.vision_hidden_size
    ffn_hidden_size = args.vision_ffn_hidden_size
    patch_dim = args.vision_patch_dim
    merge_dim = args.vision_merge_dim

    vision_stats = (
        vision_total_tokens_in_batch,
        vision_seqlen_squared_sum_in_batch,
        vision_merged_tokens_in_batch,
    )
    if any(value is not None for value in vision_stats) and not all(
        value is not None for value in vision_stats
    ):
        raise ValueError(
            "vision_total_tokens_in_batch, vision_seqlen_squared_sum_in_batch, "
            "and vision_merged_tokens_in_batch must be provided together"
        )
    if all(value is not None for value in vision_stats) and any(
        value < 0 for value in vision_stats
    ):
        raise ValueError(
            "runtime vision FLOPs statistics must be non-negative, " f"got {vision_stats}"
        )

    if vision_total_tokens_in_batch is None:
        if not _vision_flops_missing_runtime_stats_warned:
            print_rank_0(
                "[vision FLOPs] count_vision_model_flops is enabled but no runtime "
                "image_grid_thw was reported, so vision-encoder work is EXCLUDED from "
                "the reported FLOPs/TFLOP-per-s. Entry points must call "
                "megatron.training.training.update_vision_model_flops_stats() from "
                "their forward step (see examples/multimodal_dev/forward_step.py). "
                "Logged once."
            )
            _vision_flops_missing_runtime_stats_warned = True
        return 0

    # Every weight-bearing matmul runs once in forward and twice in backward.
    forward_backward_expansion_factor = 3
    fma_expansion_factor = 2
    training_matmul_factor = forward_backward_expansion_factor * fma_expansion_factor

    # NOTE: uses the same forward+weight-grad+data-grad factor as the other
    # terms even though pixel_values is a leaf input with no data-gradient
    # (factor 4 would be exact here, not 6). Deliberate ~0.4% over-count for
    # formula uniformity across terms; not worth a separate constant.
    patch_embed_flops = (
        training_matmul_factor * vision_total_tokens_in_batch * patch_dim * hidden_size
    )

    # Per layer: dense QKV + output projections, a two-linear GELU MLP, and
    # bidirectional QK^T / attention-value matmuls over each temporal frame.
    vision_projection_flops = (
        training_matmul_factor
        * vision_total_tokens_in_batch
        * (
            hidden_size * (3 * projection_size)
            + projection_size * hidden_size
            + hidden_size * ffn_hidden_size
            + ffn_hidden_size * hidden_size
        )
    )
    vision_core_attention_flops = (
        forward_backward_expansion_factor * 4 * vision_seqlen_squared_sum_in_batch * projection_size
    )
    vision_transformer_flops = args.vision_num_layers * (
        vision_projection_flops + vision_core_attention_flops
    )

    patch_merger_flops = (
        training_matmul_factor
        * vision_merged_tokens_in_batch
        * (merge_dim * merge_dim + merge_dim * args.vision_out_hidden_size)
    )
    return patch_embed_flops + vision_transformer_flops + patch_merger_flops


def num_floating_point_operations(
    model_config,
    batch_size,
    *,
    sequence_length,
    seqlen_squared_sum_in_batch=None,
    total_real_tokens_in_batch=None,
    vision_total_tokens_in_batch=None,
    vision_seqlen_squared_sum_in_batch=None,
    vision_merged_tokens_in_batch=None,
    vision_args=None,
    loop_flops_in_batch=None,
):
    """Compute the number of floating-point operations for one global batch.

    Args:
        model_config: Model configuration containing the resolved TransformerConfig.
        sequence_length: Actual data/decoder length, distinct from position capacity.
        batch_size: Global batch size (samples per iteration). Only used to
            compute the default token counts for the BSHD path -- with THD
            both ``total_real_tokens_in_batch`` and ``seqlen_squared_sum_in_batch``
            are passed in explicitly and ``batch_size`` is irrelevant.
        seqlen_squared_sum_in_batch: ``sum_i(L_i ** 2)`` across all REAL
            (unpadded) sub-sequences in the global batch. Drives the
            core-attention L^2 FLOPs. For BSHD this equals
            ``batch_size * llm_seq_length ** 2`` (the default when ``None``).
            For THD it is the actual ragged sum and is strictly less than the
            BSHD value, reflecting per-chunk causal masking AND the fact that
            padding tokens do not contribute to attention scores.
        total_real_tokens_in_batch: ``sum_i(L_i)``, the TOTAL REAL (unpadded)
            token count across the global batch. Drives all token-linear FLOPs
            (QKV+output projections, MLP, MoE, MTP norms/projs, logits). For
            BSHD this equals ``batch_size * llm_seq_length`` (the default when
            ``None``). For THD it equals the real token count -- strictly less
            than ``batch_size * llm_seq_length`` whenever the dataloader added
            CP-alignment padding or end-of-sequence padding, so neither kind of
            padding shows up in the reported FLOPs.
        vision_total_tokens_in_batch: Total pre-merger vision patch tokens
            from the actual ``grid_thw`` values in the global batch.
        vision_seqlen_squared_sum_in_batch: ``sum_i(T_i * (H_i * W_i)^2)``
            for bidirectional vision attention, where each temporal frame is
            one packed attention sequence.
        vision_merged_tokens_in_batch: Total vision tokens after spatial patch
            merging. The three vision statistics must be supplied together.
            When omitted, the vision-encoder contribution is excluded from the
            result (with a one-time warning) rather than estimated from
            nominal architecture metadata.
        vision_args: Namespace carrying the vision-encoder FLOPs metadata that
            ``validate_vision_flops_metadata`` validated (``count_vision_model_flops``
            and the ``vision_*`` fields). ``None`` excludes the vision encoder.
    """
    if loop_flops_in_batch is not None:
        return loop_flops_in_batch

    from megatron.core.activations import situlu
    from megatron.training.vocab_utils import model_vocab_size

    transformer_cfg = model_config.transformer
    llm_seq_length = sequence_length
    group_query_attention = transformer_cfg.num_query_groups != transformer_cfg.num_attention_heads
    swiglu = transformer_cfg.gated_linear_unit and transformer_cfg.activation_func is torch.nn.functional.silu
    situ_glu = transformer_cfg.gated_linear_unit and transformer_cfg.activation_func is situlu
    vocab_size = model_vocab_size(
        model_config.vocab_size,
        should_pad_vocab=model_config.should_pad_vocab,
        make_vocab_size_divisible_by=model_config.make_vocab_size_divisible_by,
        tensor_model_parallel_size=transformer_cfg.tensor_model_parallel_size,
    )

    # Defaults: BSHD layout assumption (full causal mask, every sample length =
    # llm_seq_length, no padding). For BSHD ``total_real_tokens = batch * s`` and
    # ``seqlen_squared_sum = batch * s^2`` recover the original closed-form.
    if seqlen_squared_sum_in_batch is None:
        seqlen_squared_sum_in_batch = batch_size * llm_seq_length * llm_seq_length
    if total_real_tokens_in_batch is None:
        total_real_tokens_in_batch = batch_size * llm_seq_length

    def mlp_layer_flops(total_tokens, hidden_size, expansion=4.0, swiglu=False):
        """Calculate FLOPs for an MLP layer."""
        scale_factor = 3.0 / 2.0 if swiglu else 1.0
        return 4 * expansion * scale_factor * total_tokens * hidden_size**2

    def moe_layer_flops(
        total_tokens,
        hidden_size,
        moe_ffn_hidden_size,
        shared_expert_ffn_hidden_size,
        num_experts_routed_to,
        moe_latent_size=None,
        swiglu=False,
    ):
        """Calculate FLOPs for an MoE layer."""
        scale_factor = 3.0 / 2.0 if swiglu else 1.0
        if moe_latent_size is None:
            routed_flops = (
                4
                * total_tokens
                * hidden_size
                * moe_ffn_hidden_size
                * num_experts_routed_to
                * scale_factor
            )
        else:
            # Routed experts run on moe_latent_size.
            routed_flops = (
                4
                * total_tokens
                * moe_latent_size
                * moe_ffn_hidden_size
                * num_experts_routed_to
                * scale_factor
            )
            # Up proj and down proj.
            routed_flops += 4 * total_tokens * hidden_size * moe_latent_size
        shared_flops = 4 * total_tokens * hidden_size * shared_expert_ffn_hidden_size * scale_factor
        return routed_flops + shared_flops

    def attn_layer_flops(
        total_tokens,
        seqlen_squared_sum,
        hidden_size,
        num_heads,
        gqa=True,
        gqa_groups=8,
        kv_channels=None,
        attention_output_gate=False,
        gated_attention_proj_granularity="elementwise",
    ):
        """Calculate FLOPs for an attention layer.

        Two parts:
          - Token-linear (QKV + output projections): scales with ``total_tokens``
            (= ``sum_i(L_i)``). Padding tokens are excluded by passing the real
            (unpadded) token count.
          - Core attention (``QK^T`` and ``softmax(QK^T) V``): scales with
            ``seqlen_squared_sum`` (= ``sum_i(L_i ** 2)``).
        """
        p = (kv_channels * num_heads / hidden_size) if kv_channels else 1
        g = gqa_groups if gqa else num_heads
        gate_projection_size = 0
        if attention_output_gate:
            if gated_attention_proj_granularity == "elementwise":
                gate_projection_size = hidden_size * p
            elif gated_attention_proj_granularity == "headwise":
                gate_projection_size = num_heads
            else:
                raise ValueError(
                    "gated_attention_proj_granularity must be either 'elementwise' or "
                    f"'headwise', got {gated_attention_proj_granularity!r}."
                )
        # 4 * total_tokens * h * p * (h + h*(g/n)): QKV + output projections (fwd*3, with FMA*2).
        # The output gate contributes one additional hidden_size -> gate_size projection.
        # 2 * sum(L^2) * h * p: core attention (causal mask -> /2 cancels with FMA *2).
        return (
            4 * total_tokens * hidden_size * p * (hidden_size + hidden_size * (g / num_heads))
            + 2 * total_tokens * hidden_size * gate_projection_size
            + 2 * seqlen_squared_sum * hidden_size * p
        )

    def mla_attn_layer_flops(
        total_tokens,
        seqlen_squared_sum,
        hidden_size,
        num_heads,
        q_lora_rank,
        kv_lora_rank,
        qk_head_dim,
        qk_pos_emb_head_dim,
        v_head_dim,
        attention_output_gate=False,
        gated_attention_proj_granularity="elementwise",
        absorbed=False,
        sparse_core_scale=1.0,
    ):
        """Calculate FLOPs for a Multi-Latent Attention (MLA) layer.

        Mirrors the MLA term in ``transformer_flops`` so the hybrid estimate
        matches the standard-model estimate per attention layer (the DSv4
        attention layers -- Window/CSA/HCA -- are all MLA-based). The generic
        ``attn_layer_flops`` above assumes dense MHA/GQA QKV projections and
        badly overcounts MLA, whose Q/KV go through low-rank ``lora`` ranks.

        ``absorbed=True`` counts core attention over the compressed KV latent,
        as the absorbed MLA of a DSA layer executes it, and ``sparse_core_scale``
        scales it from dense causal pairs to the attended (top-k) pairs. The
        token-linear part is unchanged: absorption only relocates the K/V
        up-projection GEMMs to the query and output side at the same cost.

        Returns a forward-equivalent value (FMA factor 2 baked in, no
        forward/backward factor): hybrid_flops applies the global factor 3.
        """
        fma = 2
        if q_lora_rank is None:
            q_term = hidden_size * num_heads * (qk_head_dim + qk_pos_emb_head_dim)
        else:
            q_term = q_lora_rank * (
                hidden_size + num_heads * (qk_head_dim + qk_pos_emb_head_dim) + 1
            )
        gate_projection_size = 0
        if attention_output_gate:
            if gated_attention_proj_granularity == "elementwise":
                gate_projection_size = num_heads * v_head_dim
            elif gated_attention_proj_granularity == "headwise":
                gate_projection_size = num_heads
            else:
                raise ValueError(
                    "gated_attention_proj_granularity must be either 'elementwise' or "
                    f"'headwise', got {gated_attention_proj_granularity!r}."
                )
        # Token-linear part (q lora+rope+norm, kv lora+rope+norm, output proj).
        token_linear = fma * (
            q_term
            + kv_lora_rank * (hidden_size + num_heads * (qk_head_dim + v_head_dim) + 1)
            + hidden_size * qk_pos_emb_head_dim
            + (num_heads * v_head_dim) * hidden_size
            + hidden_size * gate_projection_size
        )
        # Core attention (L^2) part: QK^T and (softmax(QK^T))V. /2 (causal) cancels *2 (FMA).
        core_qk_dim = kv_lora_rank if absorbed else qk_head_dim
        core_v_dim = kv_lora_rank if absorbed else v_head_dim
        core = (
            fma
            * (num_heads * (core_qk_dim + qk_pos_emb_head_dim) / 2 + num_heads * core_v_dim / 2)
            * sparse_core_scale
        )
        return token_linear * total_tokens + core * seqlen_squared_sum

    def mamba_layer_flops(
        total_tokens, hidden_size, state_dim=16, head_dim=64, num_groups=1, num_heads=128
    ):
        """Calculate FLOPs for a Mamba layer."""
        # Note (rwaleffe): flops estimate for scan should be updated based on new SSD kernels,
        # but small percent of overall layer flops
        d_in = 2 * hidden_size
        if num_heads:
            nheads = num_heads
        else:
            nheads = d_in // head_dim
        return (
            (
                2 * total_tokens * hidden_size * (2 * d_in + 2 * num_groups * state_dim + nheads)
            )  # in_proj
            + (7 * total_tokens * d_in * state_dim)  # scan
            + (2 * total_tokens * d_in * hidden_size)  # out_proj
        )

    def gated_delta_product_layer_flops(
        total_tokens,
        hidden_size,
        num_householder,
        state_dim=128,
        head_dim=64,
        num_groups=8,
        num_heads=None,
        conv_kernel_dim=4,
    ):
        """Calculate FLOPs for a Gated Delta Product (GDP) layer."""
        if num_heads is None:
            d_inner = 2 * hidden_size
            num_heads = d_inner // head_dim
        else:
            d_inner = num_heads * head_dim
        in_proj_dim = (
            d_inner * (1 + num_householder)
            + num_groups * state_dim * (1 + num_householder)
            + num_heads * (1 + num_householder)
        )
        conv_dim = d_inner * num_householder + num_groups * state_dim * (1 + num_householder)
        non_core_flops = (
            2
            * total_tokens
            * (hidden_size * in_proj_dim + conv_kernel_dim * conv_dim + d_inner * hidden_size)
        )
        # Best-case recurrent GDP core estimate. The FLA chunk kernel may do additional
        # score/solve/WY work, but this keeps the implementation-agnostic lower bound explicit.
        core_flops = (4 * num_householder + 3) * total_tokens * d_inner * state_dim
        return non_core_flops + core_flops

    def gdn_layer_flops(
        total_tokens,
        hidden_size,
        qk_head_dim=128,
        v_head_dim=128,
        num_qk_heads=16,
        num_v_heads=32,
        conv_kernel_dim=4,
        use_gdn2=False,
    ):
        """Calculate FLOPs for a Gated Delta Net (GDN) layer."""
        qk_dim = qk_head_dim * num_qk_heads
        v_dim = v_head_dim * num_v_heads
        if use_gdn2:
            # GDN2 in_proj: hidden_size -> (4*qk_dim + 3*v_dim) for q, k, v, z, f, b, w
            in_proj_dim = 4 * qk_dim + 3 * v_dim
        else:
            # GDN in_proj: hidden_size -> (2*qk_dim + 2*v_dim + 2*num_v_heads)
            in_proj_dim = 2 * qk_dim + 2 * v_dim + 2 * num_v_heads
        return (
            2
            * total_tokens
            * (
                # in_proj
                hidden_size * in_proj_dim
                # conv1d
                + conv_kernel_dim * (2 * qk_dim + v_dim)
                # gated delta rule: KK^T, VK^T, S(a(I-bKK^T)), and SQ
                + num_v_heads * (v_head_dim**2) * 4
                # out_proj: v_dim -> hidden_size
                + hidden_size * v_dim
            )
        )

    def kda_layer_flops(
        total_tokens,
        hidden_size,
        qk_head_dim=128,
        v_head_dim=128,
        num_qk_heads=16,
        num_v_heads=16,
        conv_kernel_dim=4,
        f_lora_rank=None,
        gate_lora_rank=None,
    ):
        """Calculate projection FLOPs for a Kimi Delta Attention layer."""
        if num_qk_heads != num_v_heads or qk_head_dim != v_head_dim:
            raise ValueError(
                "KDA FLOPs require the equal K/V head layout enforced by KimiDeltaAttention."
            )
        qk_dim = qk_head_dim * num_qk_heads
        v_dim = v_head_dim * num_v_heads
        f_projection_flops = hidden_size * qk_dim
        if f_lora_rank is not None:
            if f_lora_rank <= 0:
                raise ValueError(
                    f"KDA F-decay projection rank must be positive, got {f_lora_rank=}."
                )
            f_projection_flops = hidden_size * f_lora_rank + f_lora_rank * qk_dim
        gate_projection_flops = hidden_size * v_dim
        if gate_lora_rank is not None:
            if gate_lora_rank <= 0:
                raise ValueError(
                    f"KDA output-gate projection rank must be positive, got {gate_lora_rank=}."
                )
            gate_projection_flops = hidden_size * gate_lora_rank + gate_lora_rank * v_dim
        projection_flops = (
            hidden_size * (2 * qk_dim + v_dim + num_qk_heads)
            + f_projection_flops
            + gate_projection_flops
            + hidden_size * v_dim
        )
        non_core_flops = (
            2 * total_tokens * (projection_flops + conv_kernel_dim * (2 * qk_dim + v_dim))
        )
        state_update_flops = num_v_heads * (qk_head_dim**2 + 3 * qk_head_dim * v_head_dim)
        core_flops = 2 * total_tokens * state_update_flops
        return non_core_flops + core_flops

    def attention_residual_flops(
        total_tokens,
        hidden_size,
        num_layers,
        block_layers,
        transformer_layer_layout=False,
        mtp_num_layers=0,
        mtp_num_sublayers=2,
    ):
        """Calculate forward-equivalent FLOPs for Attention Residual aggregations.

        The FLOPs estimator follows the same convention as core attention: it
        counts the two hidden-width contractions for every depth
        source (query-key scoring and weighted value accumulation), with the
        FMA factor baked in. RMSNorm and depth softmax are omitted by convention,
        like the softmax in ``attn_layer_flops``. This is a nominal model-FLOPs
        estimate, independent of backend fusion or the single-source identity
        shortcut. The caller adds the global forward/backward factor.

        ``block_layers`` counts Transformer layers in the standard GPT layout,
        where each layer has attention and MLP aggregations. In the hybrid
        layout it counts pattern entries, each of which has one aggregation.
        ``num_layers`` counts only the trunk. Each MTP depth has
        ``mtp_num_sublayers`` aggregations plus its own output aggregation.
        """
        if not isinstance(block_layers, int) or isinstance(block_layers, bool) or block_layers < 1:
            raise ValueError(
                "Attention Residual FLOPs require attn_res_block_layers to be a "
                f"positive integer, got {block_layers!r}."
            )

        total_source_arity = 0
        for layer_number in range(1, num_layers + 1):
            completed_sources = (layer_number - 1) // block_layers + 1
            is_block_start = (layer_number - 1) % block_layers == 0

            # A block-start aggregation consumes completed block sources only;
            # all other aggregations also consume the running partial block.
            total_source_arity += completed_sources + (not is_block_start)
            if transformer_layer_layout:
                # The MLP aggregation always follows the attention output, so a
                # non-empty running partial block is present at every layer.
                total_source_arity += completed_sources + 1

        # The trunk output aggregates every completed source and its trailing
        # partial block before the final norm.
        final_source_arity = (num_layers - 1) // block_layers + 2
        total_source_arity += final_source_arity

        # Every MTP aggregation sees the fixed trunk history plus that depth's
        # fresh partial. MTP entries never open new residual blocks, even when
        # their count exceeds block_layers. GPT has two sublayers per depth;
        # hybrid MTP has one per nested pattern entry. Both add an output head.
        total_source_arity += mtp_num_layers * (mtp_num_sublayers + 1) * (final_source_arity + 1)

        # Two contractions per source, each counted as one multiply-add.
        return 4 * total_tokens * hidden_size * total_source_arity

    def hybrid_flops(
        total_tokens,
        seqlen_squared_sum,
        hidden_size,
        num_attn_layers,
        num_mla_layers,
        num_kda_layers,
        num_mamba_layers,
        num_mlp_layers,
        num_moe_layers,
        gdp_num_householder,
        num_dsa_layers=0,
        num_gdn_layers=0,
        mamba_state_dim=128,
        mamba_head_dim=64,
        mamba_num_groups=8,
        mamba_num_heads=128,
        num_attn_heads=32,
        gqa=True,
        gqa_groups=8,
        kv_channels=None,
        mlp_expansion=4.0,
        swiglu=False,
        moe_latent_size=None,
        moe_ffn_hidden_size=2048,
        shared_expert_ffn_hidden_size=2048,
        num_experts_routed_to=1,
        use_gated_delta_product=False,
        gdn_qk_head_dim=128,
        gdn_v_head_dim=128,
        gdn_num_qk_heads=16,
        gdn_num_v_heads=32,
        gdn_conv_kernel_dim=4,
        gdn_use_gdn2=False,
        kda_qk_head_dim=128,
        kda_v_head_dim=128,
        kda_num_qk_heads=16,
        kda_num_v_heads=16,
        kda_conv_kernel_dim=4,
        kda_f_lora_rank=None,
        kda_gate_lora_rank=None,
        vocab_size=256000,
        mtp_num_layers=0,
        mtp_loss_type="cross_entropy",
        mtp_detach_heads=False,
        q_lora_rank=None,
        kv_lora_rank=0,
        qk_head_dim=0,
        qk_pos_emb_head_dim=0,
        v_head_dim=0,
        attention_output_gate=False,
        gated_attention_proj_granularity="elementwise",
        experimental_attention_variant=None,
        dsv4_n_layers_r0=0,
        dsv4_n_layers_r4=0,
        dsv4_n_layers_r128=0,
        o_groups=None,
        o_lora_rank=None,
        csa_window_size=None,
        csa_dense_mode=False,
        seq_length=None,
        dsa_indexer_n_heads=None,
        dsa_indexer_head_dim=None,
        dsa_indexer_topk=None,
        enable_attention_residuals=False,
        attn_res_block_layers=None,
        hybrid_layer_pattern=None,
        num_dsa_indexer_layers=0,
        dsa_indexer_loss_coeff=None,
        dsa_indexer_use_sparse_loss=False,
        dsa_indexer_kpool=1,
        dsa_indexer_kpool_always_select_tail=True,
    ):
        """Calculate total FLOPs for the hybrid model."""
        # Self-attention (already summed over all attention layers, fwd-equivalent
        # with the FMA factor baked in; the global ``* 3`` below adds fwd+bwd).
        if experimental_attention_variant == "dsv4_hybrid":
            # DSv4 uses sparse MLA attention. Keep the shared helper as the
            # single source of truth for both HybridModel and GPTModel.
            dsv4_token_term, dsv4_core_term = _dsv4_hybrid_self_attention_flops(
                hidden_size=hidden_size,
                num_attention_heads=num_attn_heads,
                v_head_dim=v_head_dim,
                q_lora_rank=q_lora_rank,
                o_groups=o_groups,
                o_lora_rank=o_lora_rank,
                csa_window_size=csa_window_size,
                csa_dense_mode=csa_dense_mode,
                seq_length=seq_length,
                n_layers_r0=dsv4_n_layers_r0,
                n_layers_r4=dsv4_n_layers_r4,
                n_layers_r128=dsv4_n_layers_r128,
                dsa_indexer_n_heads=dsa_indexer_n_heads,
                dsa_indexer_head_dim=dsa_indexer_head_dim,
                dsa_indexer_topk=dsa_indexer_topk,
            )
            attn_flops_total = 2 * (
                dsv4_token_term * total_tokens + dsv4_core_term * seqlen_squared_sum
            )
        else:
            # HybridStack assigns '*' to regular attention and '+' to MLA independently of the
            # model-wide multi_latent_attention flag.
            plain_attn_layer_flops = attn_layer_flops(
                total_tokens,
                seqlen_squared_sum,
                hidden_size,
                num_attn_heads,
                gqa,
                gqa_groups,
                kv_channels,
                attention_output_gate,
                gated_attention_proj_granularity,
            )
            attn_flops_total = num_attn_layers * plain_attn_layer_flops
            if num_mla_layers:
                attn_flops_total += num_mla_layers * mla_attn_layer_flops(
                    total_tokens,
                    seqlen_squared_sum,
                    hidden_size,
                    num_attn_heads,
                    q_lora_rank,
                    kv_lora_rank,
                    qk_head_dim,
                    qk_pos_emb_head_dim,
                    v_head_dim,
                    attention_output_gate,
                    gated_attention_proj_granularity,
                )

        dsa_indexer_flops_total = 0
        if num_dsa_layers:
            # Explicit 'D' layers: the same terms as the DSA branch of
            # ``transformer_flops``, i.e. absorbed MLA over the top-k pairs (or the
            # selected KPool pools) plus the lightning indexer.
            dsa_sparse_core_scale = _dsa_sparse_core_scale(
                total_tokens, seqlen_squared_sum, dsa_indexer_topk
            )
            if dsa_indexer_kpool > 1:
                dsa_attention_core_scale = _dsa_kpool_attention_scale(
                    total_tokens,
                    seqlen_squared_sum,
                    dsa_indexer_topk,
                    dsa_indexer_kpool,
                    dsa_indexer_kpool_always_select_tail,
                )
            else:
                dsa_attention_core_scale = dsa_sparse_core_scale
            attn_flops_total += num_dsa_layers * mla_attn_layer_flops(
                total_tokens,
                seqlen_squared_sum,
                hidden_size,
                num_attn_heads,
                q_lora_rank,
                kv_lora_rank,
                qk_head_dim,
                qk_pos_emb_head_dim,
                v_head_dim,
                attention_output_gate,
                gated_attention_proj_granularity,
                absorbed=True,
                sparse_core_scale=dsa_attention_core_scale,
            )
            indexer_token_linear, indexer_core = _dsa_indexer_flops(
                hidden_size=hidden_size,
                q_lora_rank=q_lora_rank,
                n_heads=dsa_indexer_n_heads,
                head_dim=dsa_indexer_head_dim,
                num_indexer_layers=num_dsa_indexer_layers,
                dsa_indexer_loss_enabled=(dsa_indexer_loss_coeff or 0.0) > 0,
                dsa_indexer_use_sparse_loss=dsa_indexer_use_sparse_loss,
                sparse_core_scale=dsa_sparse_core_scale,
                total_tokens=total_tokens,
                seqlen_squared_sum=seqlen_squared_sum,
                dsa_indexer_topk=dsa_indexer_topk,
                dsa_indexer_kpool=dsa_indexer_kpool,
            )
            # The indexer carries its own forward/backward factor (forward only
            # unless its KL loss is on; with KPool only the sparse KL is
            # allowed), so it is added after the global factor 3 below rather
            # than inside it.
            dsa_indexer_flops_total = (
                indexer_token_linear * total_tokens + indexer_core * seqlen_squared_sum
            )

        kda_flops_total = 0
        if num_kda_layers:
            kda_flops_total = num_kda_layers * kda_layer_flops(
                total_tokens,
                hidden_size,
                kda_qk_head_dim,
                kda_v_head_dim,
                kda_num_qk_heads,
                kda_num_v_heads,
                kda_conv_kernel_dim,
                kda_f_lora_rank,
                kda_gate_lora_rank,
            )

        attn_res_flops_total = 0
        if enable_attention_residuals:
            from megatron.core.models.hybrid.hybrid_layer_allocation import parse_hybrid_pattern

            # The per-type counts above include MTP entries. Only trunk entries
            # grow the depth history, so preserve the pattern's trunk/MTP split.
            parsed_pattern = parse_hybrid_pattern(hybrid_layer_pattern)
            attn_res_flops_total = attention_residual_flops(
                total_tokens=total_tokens,
                hidden_size=hidden_size,
                num_layers=len((parsed_pattern.main_pattern or "").replace("|", "")),
                block_layers=attn_res_block_layers,
                mtp_num_layers=parsed_pattern.mtp_num_depths,
                mtp_num_sublayers=len(parsed_pattern.mtp_pattern or ""),
            )

        mamba_flops = (
            gated_delta_product_layer_flops(
                total_tokens,
                hidden_size,
                gdp_num_householder,
                mamba_state_dim,
                mamba_head_dim,
                mamba_num_groups,
                mamba_num_heads,
            )
            if use_gated_delta_product
            else mamba_layer_flops(
                total_tokens,
                hidden_size,
                mamba_state_dim,
                mamba_head_dim,
                mamba_num_groups,
                mamba_num_heads,
            )
        )
        flops_fwd = (
            attn_flops_total
            + kda_flops_total
            + attn_res_flops_total
            + num_mlp_layers * mlp_layer_flops(total_tokens, hidden_size, mlp_expansion, swiglu)
            + num_mamba_layers * mamba_flops
            + num_moe_layers
            * moe_layer_flops(
                total_tokens,
                hidden_size,
                moe_ffn_hidden_size,
                shared_expert_ffn_hidden_size,
                num_experts_routed_to,
                moe_latent_size,
                swiglu,
            )
            + num_gdn_layers
            * gdn_layer_flops(
                total_tokens,
                hidden_size,
                gdn_qk_head_dim,
                gdn_v_head_dim,
                gdn_num_qk_heads,
                gdn_num_v_heads,
                gdn_conv_kernel_dim,
                gdn_use_gdn2,
            )
            +
            # MTP norms (eh_norm + final_norm) and eh projection (2 * h^2).
            2 * mtp_num_layers * (3 * hidden_size + 2 * hidden_size * hidden_size) * total_tokens
        )
        logit_flops = total_tokens * _logit_flops_per_token(
            hidden_size,
            vocab_size,
            mtp_num_layers=mtp_num_layers,
            mtp_detach_heads=mtp_detach_heads,
        )
        # E2E TV projects the frozen backbone once to produce target logits.
        # This projection has no backward pass because the target distribution
        # is detached. Softmax/overlap elementwise work is omitted consistently
        # with the existing cross-entropy FLOPs convention.
        e2e_tv_target_projection_flops = (
            2 * total_tokens * hidden_size * vocab_size if mtp_loss_type == "e2e_tv" else 0
        )
        return (
            flops_fwd * 3 + dsa_indexer_flops_total + logit_flops + e2e_tv_target_projection_flops
        )

    def transformer_flops():
        """Calculate FLOPs for a standard Transformer model."""
        # TODO(helenn/dnarayanan): Refactor this to reuse the helper methods.
        # Group Query Attention.
        if not group_query_attention:
            transformer_cfg.num_query_groups = transformer_cfg.num_attention_heads
        # MoE.
        if transformer_cfg.num_moe_experts is None:
            # Every Transformer MLP is dense.
            num_dense_layers = transformer_cfg.num_layers
            num_moe_layers = 0
            num_experts_routed_to = 0
            last_layer_is_moe = 0
        else:
            # Calculate number of dense and MoE Transformer MLPs.
            if isinstance(transformer_cfg.moe_layer_freq, int):
                moe_layer_pattern = [
                    1 if (i % transformer_cfg.moe_layer_freq == 0) else 0 for i in range(transformer_cfg.num_layers)
                ]
            elif isinstance(transformer_cfg.moe_layer_freq, list):
                moe_layer_pattern = transformer_cfg.moe_layer_freq
            else:
                raise RuntimeError("Illegal --moe-layer-freq argument provided!")
            assert len(moe_layer_pattern) == transformer_cfg.num_layers, (
                f"Invalid length of moe_layer_pattern: {len(moe_layer_pattern)}, "
                f"expected {transformer_cfg.num_layers}, "
                f"current moe layer pattern: {transformer_cfg.moe_layer_freq}"
            )
            num_moe_layers = sum(moe_layer_pattern)  # Number of 1s in `moe_layer_pattern`.
            num_dense_layers = transformer_cfg.num_layers - num_moe_layers
            num_experts_routed_to = transformer_cfg.moe_router_topk
            last_layer_is_moe = moe_layer_pattern[-1]

        if transformer_cfg.mtp_num_layers is not None:
            mtp_num_layers = transformer_cfg.mtp_num_layers
            num_moe_layers += last_layer_is_moe * mtp_num_layers
            num_dense_layers += (1 - last_layer_is_moe) * mtp_num_layers
            num_layers = transformer_cfg.num_layers + mtp_num_layers
        else:
            mtp_num_layers = 0
            num_layers = transformer_cfg.num_layers

        mtp_use_repeated_layer = getattr(transformer_cfg, "mtp_use_repeated_layer", False)
        mtp_shared_components = frozenset(
            getattr(transformer_cfg, "mtp_repeated_layer_shared_components", None) or ()
        )

        moe_ffn_hidden_size = (
            transformer_cfg.moe_ffn_hidden_size
            if transformer_cfg.moe_ffn_hidden_size is not None
            else transformer_cfg.ffn_hidden_size
        )
        moe_latent_size = transformer_cfg.moe_latent_size
        shared_expert_ffn_hidden_size = (
            0
            if transformer_cfg.moe_shared_expert_intermediate_size is None
            else transformer_cfg.moe_shared_expert_intermediate_size
        )

        # - 3x: Each GEMM in the model needs to be performed 3 times (forward pass,
        #       backward wgrad [weight gradient], backward dgrad [data gradient]).
        forward_backward_expansion_factor = 3
        # - 2x: A GEMM of a m*n tensor with a n*k tensor requires 2mnk floating-point operations.
        fma_expansion_factor = 2
        # - 3x (gated GLU): h->2*ffn_h GEMM and ffn_h->h GEMM are stacked.
        # - 2x (non-gated): h->ffn_h GEMM and ffn_h->h GEMM are stacked.
        ffn_expansion_factor = 3 if (swiglu or situ_glu) else 2

        # self_attn is split into a token-linear part (projections, multiplied by
        # ``batch_size * llm_seq_length`` like all other token-linear work) and a
        # core-attention part (``QK^T`` and ``softmax(QK^T) V``) whose compute scales
        # with ``sum_i(L_i ** 2)`` instead of ``batch * seq^2``. With unpacked BSHD the
        # two are equal, so the BSHD result is unchanged. With THD/packed sequences
        # ``seqlen_squared_sum_in_batch`` is strictly smaller, reflecting the per-chunk
        # causal mask of packed attention.
        if transformer_cfg.multi_latent_attention:
            assert not group_query_attention
            '''
            Basic arithmetic
            let B is batch size, s is seq_len, h is embedding dim,
            for one self_attnetion block (prenorm is not included)
            qkv projection:  6Bsh^2
            attn:            2Bs^2h
            attn over value: 2Bs^2h
            oproj:           2Bsh^2

            references
            https://arxiv.org/abs/2305.10403
            https://arxiv.org/abs/2205.05198
            '''
            if transformer_cfg.experimental_attention_variant == "dsv4_hybrid":
                ## DSv4 hybrid: the MLA projections AND the sparse attention that
                ## replaces full core attention are both computed together by
                ## ``_dsv4_hybrid_self_attention_flops`` in the dsv4_hybrid branch
                ## below (the single source of truth shared with ``hybrid_flops``).
                ## Zero the standard MLA terms here so they are not double-counted.
                standard_self_attn_term = 0
                standard_self_attn_core_term = 0
            else:
                ## MLA
                if transformer_cfg.q_lora_rank is None:
                    q_term = (
                        transformer_cfg.hidden_size
                        * transformer_cfg.num_attention_heads
                        * (transformer_cfg.qk_head_dim + transformer_cfg.qk_pos_emb_head_dim)
                    )
                else:
                    q_term = transformer_cfg.q_lora_rank * (
                        transformer_cfg.hidden_size
                        + transformer_cfg.num_attention_heads * (transformer_cfg.qk_head_dim + transformer_cfg.qk_pos_emb_head_dim)
                        + 1
                    )
                gate_projection_size = 0
                if transformer_cfg.attention_output_gate:
                    gate_granularity = getattr(
                        transformer_cfg, "gated_attention_proj_granularity", "elementwise"
                    )
                    if gate_granularity == "elementwise":
                        gate_projection_size = transformer_cfg.num_attention_heads * transformer_cfg.v_head_dim
                    elif gate_granularity == "headwise":
                        gate_projection_size = transformer_cfg.num_attention_heads
                    else:
                        raise ValueError(
                            "gated_attention_proj_granularity must be either 'elementwise' or "
                            f"'headwise', got {gate_granularity!r}."
                        )
                # Token-linear part of MLA self-attention (lora projs, kv proj, RoPE, output proj).
                standard_self_attn_term = (
                    forward_backward_expansion_factor
                    * fma_expansion_factor
                    * (
                        ## q lora + rope + q norm
                        q_term
                        ## kv lora + rope + kv norm
                        + transformer_cfg.kv_lora_rank
                        * (
                            transformer_cfg.hidden_size
                            + transformer_cfg.num_attention_heads * (transformer_cfg.qk_head_dim + transformer_cfg.v_head_dim)
                            + 1
                        )
                        + transformer_cfg.hidden_size * transformer_cfg.qk_pos_emb_head_dim
                        ## o proj
                        + (transformer_cfg.num_attention_heads * transformer_cfg.v_head_dim) * transformer_cfg.hidden_size
                        ## output gate proj
                        + gate_projection_size * transformer_cfg.hidden_size
                    )
                )
                # Core-attention (L^2) part: ``QK^T`` and ``(softmax(QK^T)) V``. The
                # ``/2`` accounts for the causal mask and the ``*2`` cancels it via FMA.
                standard_self_attn_core_term = (
                    forward_backward_expansion_factor
                    * fma_expansion_factor
                    * (
                        transformer_cfg.num_attention_heads * (transformer_cfg.qk_head_dim + transformer_cfg.qk_pos_emb_head_dim) / 2
                        + transformer_cfg.num_attention_heads * transformer_cfg.v_head_dim / 2
                    )
                )

        else:
            ## MHA or GQA
            query_projection_size = transformer_cfg.kv_channels * transformer_cfg.num_attention_heads
            key_projection_size = transformer_cfg.kv_channels * transformer_cfg.num_query_groups
            value_projection_size = transformer_cfg.kv_channels * transformer_cfg.num_query_groups
            gate_projection_size = query_projection_size if transformer_cfg.attention_output_gate else 0
            # Token-linear part of self-attention (QKV projection + output projection).
            standard_self_attn_term = (
                forward_backward_expansion_factor
                * fma_expansion_factor
                * (
                    ## qkv proj
                    transformer_cfg.hidden_size
                    * (
                        query_projection_size
                        + key_projection_size
                        + value_projection_size
                        + gate_projection_size
                    )
                    ## out proj
                    + query_projection_size * transformer_cfg.hidden_size
                )
            )
            # Core-attention (L^2) part: ``QK^T`` and ``(softmax(QK^T)) V``.
            standard_self_attn_core_term = (
                forward_backward_expansion_factor
                * fma_expansion_factor
                * query_projection_size
                / 2  # causal mask (only half of the mask is non-zero)
                * 2  # QK^T and (QK^T)V
            )

        dsv4_hybrid_extra_term = 0
        dsv4_hybrid_extra_core_term = 0
        dsa_extra_term = 0
        dsa_extra_core_term = 0
        dsa_repeated_mtp_saved_term = 0
        if is_linear_attention_variant(transformer_cfg.experimental_attention_variant):
            # The attention pattern describes only the main decoder layers.
            if isinstance(transformer_cfg.linear_attention_freq, int):
                linear_attention_pattern = [
                    # [1,1,...,1,0,1,1,...,1,0,...]
                    0 if ((i + 1) % transformer_cfg.linear_attention_freq == 0) else 1
                    for i in range(transformer_cfg.num_layers)
                ]
            elif isinstance(transformer_cfg.linear_attention_freq, list):
                linear_attention_pattern = transformer_cfg.linear_attention_freq
                assert len(linear_attention_pattern) == transformer_cfg.num_layers, (
                    f"Invalid length of linear_attention_pattern: {len(linear_attention_pattern)}, "
                    f"expected {transformer_cfg.num_layers}, "
                    f"current linear attention pattern: {transformer_cfg.linear_attention_freq}"
                )
            elif transformer_cfg.linear_attention_freq is None:
                # This should be caught by config validation, but raise here as a safety check
                raise ValueError(
                    f"Linear attention type {transformer_cfg.experimental_attention_variant} is specified "
                    "but linear_attention_freq is None. "
                    "Please set linear_attention_freq to specify the LA/SDPA layer pattern."
                )
            else:
                raise ValueError(
                    f"Invalid linear_attention_freq: {type(transformer_cfg.linear_attention_freq)},"
                    f" {transformer_cfg.linear_attention_freq}"
                )
            # MTP repeats the last decoder layer's attention type, not the pattern.
            num_linear_attention_layers = (
                sum(linear_attention_pattern) + linear_attention_pattern[-1] * mtp_num_layers
            )
            num_standard_attention_layers = num_layers - num_linear_attention_layers

            if transformer_cfg.experimental_attention_variant == "kda":
                linear_self_attn_term = forward_backward_expansion_factor * kda_layer_flops(
                    total_tokens=1,
                    hidden_size=transformer_cfg.hidden_size,
                    f_lora_rank=getattr(transformer_cfg, "kda_f_lora_rank", None),
                    gate_lora_rank=getattr(transformer_cfg, "kda_gate_lora_rank", None),
                    qk_head_dim=transformer_cfg.linear_key_head_dim,
                    v_head_dim=transformer_cfg.linear_value_head_dim,
                    num_qk_heads=transformer_cfg.linear_num_key_heads,
                    num_v_heads=transformer_cfg.linear_num_value_heads,
                    conv_kernel_dim=transformer_cfg.linear_conv_kernel_dim,
                )
            elif is_gated_delta_net_variant(transformer_cfg.experimental_attention_variant):
                # Calculate the FLOPs for the gated delta net attention.
                qk_head_dim = transformer_cfg.linear_key_head_dim
                v_head_dim = transformer_cfg.linear_value_head_dim
                num_qk_heads = transformer_cfg.linear_num_key_heads
                num_v_heads = transformer_cfg.linear_num_value_heads
                qk_dim = qk_head_dim * num_qk_heads
                v_dim = v_head_dim * num_v_heads
                if transformer_cfg.experimental_attention_variant == "gdn2":
                    # GDN2 in_proj: q, k, v, z, f, b, w
                    in_proj_dim = 4 * qk_dim + 3 * v_dim
                else:
                    in_proj_dim = 2 * qk_dim + 2 * v_dim + 2 * num_v_heads
                linear_self_attn_term = (
                    forward_backward_expansion_factor
                    * fma_expansion_factor
                    * (
                        ## in proj
                        transformer_cfg.hidden_size * in_proj_dim
                        ## conv1d
                        + transformer_cfg.linear_conv_kernel_dim * (2 * qk_dim + v_dim)
                        ## gated delta rule
                        + num_v_heads * (v_head_dim**2) * 4  # KK^T, VK^T, S(a(I-bKK^T)), and SQ
                        ## out proj
                        + transformer_cfg.hidden_size * v_dim
                    )
                )
            else:
                raise ValueError(
                    "Invalid experimental_attention_variant: "
                    f"{transformer_cfg.experimental_attention_variant}"
                )
        elif transformer_cfg.experimental_attention_variant == "dsv4_hybrid":
            # DSv4 hybrid: MLA projections + sparse attention (window /
            # compressed-KV), main compressor, and learned indexer (DSA) are all
            # computed by the shared ``_dsv4_hybrid_self_attention_flops`` helper.
            # The standard MLA terms were zeroed above to avoid double-counting.
            num_linear_attention_layers = 0
            linear_self_attn_term = 0
            num_standard_attention_layers = num_layers

            compress_ratios = transformer_cfg.csa_compress_ratios
            assert compress_ratios is not None, "csa_compress_ratios must be set for dsv4_hybrid"
            assert len(compress_ratios) == num_layers, (
                f"Invalid length of csa_compress_ratios: {len(compress_ratios)}, "
                f"expected num_layers + mtp_num_layers ({num_layers})."
            )
            compress_ratios = [
                compress_ratios[layer_number - 1]
                for layer_number in _standard_layer_numbers_for_execution(
                    transformer_cfg.num_layers,
                    mtp_num_layers=mtp_num_layers,
                    mtp_use_repeated_layer=getattr(transformer_cfg, "mtp_use_repeated_layer", False),
                )
            ]
            # ratio == 0: window-only; ratio == 4: window + topk compressed KV
            # (compressor + indexer); ratio == 128: window + all compressed KV.
            dsv4_token_term, dsv4_core_term = _dsv4_hybrid_self_attention_flops(
                hidden_size=transformer_cfg.hidden_size,
                num_attention_heads=transformer_cfg.num_attention_heads,
                v_head_dim=transformer_cfg.v_head_dim,
                q_lora_rank=transformer_cfg.q_lora_rank,
                o_groups=transformer_cfg.o_groups,
                o_lora_rank=transformer_cfg.o_lora_rank,
                csa_window_size=transformer_cfg.csa_window_size,
                seq_length=llm_seq_length,
                n_layers_r0=sum(1 for r in compress_ratios if r == 0),
                n_layers_r4=sum(1 for r in compress_ratios if r == 4),
                n_layers_r128=sum(1 for r in compress_ratios if r == 128),
                dsa_indexer_n_heads=transformer_cfg.dsa_indexer_n_heads,
                dsa_indexer_head_dim=transformer_cfg.dsa_indexer_head_dim,
                dsa_indexer_topk=transformer_cfg.dsa_indexer_topk,
            )
            dsv4_hybrid_extra_term = (
                forward_backward_expansion_factor * fma_expansion_factor * dsv4_token_term
            )
            dsv4_hybrid_extra_core_term = (
                forward_backward_expansion_factor * fma_expansion_factor * dsv4_core_term
            )
        elif transformer_cfg.experimental_attention_variant == "dsa":
            # DSA (e.g. GLM-5.2). The MLA projections are unchanged -- absorption
            # relocates the same W_UK/W_UV GEMMs (per-token K/V up-projection
            # becomes per-token q-side and output-side absorption of identical
            # cost) -- so the standard token-linear term computed above still
            # applies. Core attention differs from plain MLA in two ways:
            #   * DSA always executes the absorbed-MLA path
            #     (``AbsorbedMLASelfAttention``): ``QK^T`` is formed over the
            #     compressed KV latent, spanning
            #     ``kv_lora_rank + qk_pos_emb_head_dim`` per head, and ``AV``
            #     spans ``kv_lora_rank`` -- not the up-projected
            #     (``qk_head_dim``, ``v_head_dim``) counted for plain MLA
            #     above. Each branch counts the form its variant executes.
            #   * Attention runs over the indexer's top-k keys instead of the
            #     full causal mask, so the dense causal coefficient is scaled
            #     down to the top-k pair count.
            # The indexer itself adds projections plus its own dense O(L^2)
            # scoring pass; it carries its own (KL-loss-dependent) fwd/bwd
            # expansion instead of the global factor of 3 -- see
            # ``_dsa_indexer_flops``.
            num_linear_attention_layers = 0
            linear_self_attn_term = 0
            num_standard_attention_layers = num_layers

            dsa_sparse_core_scale = _dsa_sparse_core_scale(
                total_real_tokens_in_batch, seqlen_squared_sum_in_batch, transformer_cfg.dsa_indexer_topk
            )
            dsa_indexer_kpool = getattr(transformer_cfg, "dsa_indexer_kpool", 1) or 1
            if dsa_indexer_kpool > 1:
                # KPool attends to the selected complete pools, expanded to their
                # original tokens, plus (optionally) the incomplete tail pool.
                dsa_attention_core_scale = _dsa_kpool_attention_scale(
                    total_real_tokens_in_batch,
                    seqlen_squared_sum_in_batch,
                    transformer_cfg.dsa_indexer_topk,
                    dsa_indexer_kpool,
                    getattr(transformer_cfg, "dsa_indexer_kpool_always_select_tail", True),
                )
            else:
                dsa_attention_core_scale = dsa_sparse_core_scale
            standard_self_attn_core_term = (
                forward_backward_expansion_factor
                * fma_expansion_factor
                * (
                    transformer_cfg.num_attention_heads * (transformer_cfg.kv_lora_rank + transformer_cfg.qk_pos_emb_head_dim) / 2
                    + transformer_cfg.num_attention_heads * transformer_cfg.kv_lora_rank / 2
                )
                * dsa_attention_core_scale
            )
            dsa_extra_term, dsa_extra_core_term = _dsa_indexer_flops(
                hidden_size=transformer_cfg.hidden_size,
                q_lora_rank=transformer_cfg.q_lora_rank,
                n_heads=transformer_cfg.dsa_indexer_n_heads,
                head_dim=transformer_cfg.dsa_indexer_head_dim,
                num_indexer_layers=_num_dsa_indexer_layers(
                    transformer_cfg.num_layers,
                    transformer_cfg.dsa_indexer_skip_topk_offset,
                    transformer_cfg.dsa_indexer_topk_freq,
                    mtp_num_layers=mtp_num_layers,
                    mtp_use_repeated_layer=mtp_use_repeated_layer,
                    mtp_shares_sparse_attention_index=(
                        "sparse_attention_index" in mtp_shared_components
                    ),
                ),
                dsa_indexer_loss_enabled=(transformer_cfg.dsa_indexer_loss_coeff or 0.0) > 0,
                dsa_indexer_use_sparse_loss=getattr(transformer_cfg, "dsa_indexer_use_sparse_loss", False),
                sparse_core_scale=dsa_sparse_core_scale,
                total_tokens=total_real_tokens_in_batch,
                seqlen_squared_sum=seqlen_squared_sum_in_batch,
                dsa_indexer_topk=transformer_cfg.dsa_indexer_topk,
                dsa_indexer_kpool=dsa_indexer_kpool,
            )
            if mtp_use_repeated_layer and "latent_kv" in mtp_shared_components:
                # Later depths reuse the normalized, post-RoPE latent KV from depth 0.
                # They still execute the absorbed K/V up-projection work on their query
                # and attention output. Runtime also skips key RoPE and communication,
                # which this FLOPs model does not count; only the KV down projection and
                # norm disappear from the modeled standard MLA token-linear term.
                dsa_repeated_mtp_saved_term = (
                    forward_backward_expansion_factor
                    * fma_expansion_factor
                    * max(mtp_num_layers - 1, 0)
                    * (
                        transformer_cfg.hidden_size
                        * (transformer_cfg.kv_lora_rank + transformer_cfg.qk_pos_emb_head_dim)
                        + transformer_cfg.kv_lora_rank
                    )
                )
        else:
            num_linear_attention_layers = 0
            linear_self_attn_term = 0
            num_standard_attention_layers = num_layers

        # Token-linear self-attention work (projections + linear-attention variants).
        # Linear attention has no L^2 term, so it stays entirely token-linear.
        self_attn_term = (
            linear_self_attn_term * num_linear_attention_layers
            + standard_self_attn_term * num_standard_attention_layers
            + dsv4_hybrid_extra_term
            + dsa_extra_term
            - dsa_repeated_mtp_saved_term
        )
        # Core attention (L^2) FLOPs. Standard attention has a uniform per-layer
        # coefficient; DSv4 sparse attention varies by layer type and is pre-summed.
        # For DSA the standard coefficient is already the top-k-scaled absorbed
        # form, and the extra term carries the indexer's dense scoring.
        self_attn_core_term = (
            standard_self_attn_core_term * num_standard_attention_layers
            + dsv4_hybrid_extra_core_term
            + dsa_extra_core_term
        )

        attention_residual_term = 0
        if getattr(transformer_cfg, "enable_attention_residuals", False):
            attention_residual_term = forward_backward_expansion_factor * attention_residual_flops(
                total_tokens=1,
                hidden_size=transformer_cfg.hidden_size,
                num_layers=transformer_cfg.num_layers,
                block_layers=transformer_cfg.attn_res_block_layers,
                transformer_layer_layout=True,
                mtp_num_layers=mtp_num_layers,
            )

        # Token-linear FLOPs scale with the real (unpadded) token count.
        # For BSHD this falls back to ``batch_size * seq_length`` (no padding).
        total_floating_point_operations = (
            total_real_tokens_in_batch
            * (
                # MLP
                forward_backward_expansion_factor
                * fma_expansion_factor
                * transformer_cfg.hidden_size
                * (
                    # dense layer (deepseek v2, v3 style)
                    (transformer_cfg.ffn_hidden_size * ffn_expansion_factor) * num_dense_layers
                    # routed experts
                    + (
                        (moe_ffn_hidden_size * num_experts_routed_to * ffn_expansion_factor)
                        if moe_latent_size is None
                        else (
                            (
                                moe_ffn_hidden_size
                                * num_experts_routed_to
                                * ffn_expansion_factor
                                * moe_latent_size
                                / transformer_cfg.hidden_size
                            )  # Routed experts run on moe_latent_size.
                            + 2 * moe_latent_size  # Up proj and down proj.
                        )
                    )
                    * num_moe_layers
                    # Shared Experts.
                    + (shared_expert_ffn_hidden_size * ffn_expansion_factor) * num_moe_layers
                )
                # Self Attention (token-linear part).
                + self_attn_term
                # Attention Residual depth scoring and value aggregation.
                + attention_residual_term
                # MTP norms and proj
                + forward_backward_expansion_factor
                * fma_expansion_factor
                * mtp_num_layers
                * (
                    # MTP eh norm + final nrom
                    3 * transformer_cfg.hidden_size
                    # MTH eh proj
                    + 2 * transformer_cfg.hidden_size * transformer_cfg.hidden_size
                )
                # Logit.
                + _logit_flops_per_token(
                    transformer_cfg.hidden_size,
                    vocab_size,
                    mtp_num_layers=mtp_num_layers,
                    mtp_detach_heads=getattr(transformer_cfg, "mtp_detach_heads", False),
                )
                # E2E TV target distribution: one frozen forward-only output projection.
                + fma_expansion_factor
                * transformer_cfg.hidden_size
                * vocab_size
                * int(getattr(transformer_cfg, "mtp_loss_type", "cross_entropy") == "e2e_tv")
            )
            # Self Attention (core L^2 part). For BSHD the default
            # ``seqlen_squared_sum_in_batch = batch_size * seq_length^2`` recovers the
            # original ``batch * seq^2 * Q_proj`` term; for THD this uses the actual
            # ragged ``sum(L_i^2)`` and so undercounts the BSHD figure correctly.
            + seqlen_squared_sum_in_batch * self_attn_core_term
        )
        return total_floating_point_operations

    def _uses_gated_delta_product_spec():
        """Return whether the hybrid stack uses GatedDeltaProductMixer.

        Used to select the gated-delta-product FLOPs calculation.
        """
        from megatron.core.ssm.gated_delta_product import GatedDeltaProductMixer

        spec = getattr(model_config, "hybrid_stack_spec", None)
        layer = getattr(getattr(spec, "submodules", None), "mamba_layer", None)
        mixer = getattr(getattr(layer, "submodules", None), "mixer", None)
        return getattr(mixer, "module", None) is GatedDeltaProductMixer

    # Main entrypoint for FLOPs calculation.
    if is_hybrid_model(model_config):
        from megatron.core.models.hybrid.hybrid_layer_allocation import (
            Symbols,
            get_hybrid_layer_counts,
            parse_hybrid_pattern,
        )

        layer_counts = get_hybrid_layer_counts(model_config.hybrid_layer_pattern)
        num_mamba_layers = layer_counts[Symbols.MAMBA]
        num_gdn_layers = layer_counts[Symbols.GDN]
        num_kda_layers = layer_counts[Symbols.KDA]
        num_mlp_layers = layer_counts[Symbols.MLP]
        num_moe_layers = layer_counts[Symbols.MOE]

        # Prefer the canonical DSv4 output-projection names. validate_args mirrors them
        # onto the legacy o_groups / o_lora_rank aliases, but not every caller runs it.
        dsv4_o_groups = getattr(transformer_cfg, "output_projection_groups", None)
        if dsv4_o_groups is None:
            dsv4_o_groups = getattr(transformer_cfg, "o_groups", None)
        dsv4_o_lora_rank = getattr(transformer_cfg, "output_projection_lora_rank", None)
        if dsv4_o_lora_rank is None:
            dsv4_o_lora_rank = getattr(transformer_cfg, "o_lora_rank", None)

        # The static C/H/W specs select DSv4 even when the CLI variant is inferred
        # only on the layer config (argument_utils writes it into the config kwargs,
        # never back onto ``args``), so key off the layer pattern as well. Pattern-only
        # detection also needs the DSv4 output-projection dims; callers that leave them
        # unset (for example, args built without validate_args) keep the dense-MLA
        # estimate for C/H/W layers instead of failing inside the DSv4 attention helper.
        has_dsv4_layers = any(layer_counts[symbol] for symbol in Symbols.DSV4_COMPRESS_RATIO_MAP)
        is_dsv4_hybrid = transformer_cfg.experimental_attention_variant == "dsv4_hybrid" or (
            has_dsv4_layers and dsv4_o_groups is not None and dsv4_o_lora_rank is not None
        )

        # DSv4 D/C/H/W layers are MLA variants, but their
        # sparse attention FLOPs are handled by the DSv4 branch.
        dsv4_mla_symbols = Symbols.MLA_ATTENTION - {Symbols.MLA}
        dsv4_mla_layers = sum(layer_counts[symbol] for symbol in dsv4_mla_symbols)
        num_mla_layers = layer_counts[Symbols.MLA]
        num_dsa_layers = 0
        if is_dsv4_hybrid:
            num_attn_layers = layer_counts[Symbols.ATTENTION] + dsv4_mla_layers
        else:
            num_attn_layers = layer_counts[Symbols.ATTENTION]
            # Outside DSv4, 'D' layers are DSA over absorbed MLA, counted separately.
            num_dsa_layers = layer_counts[Symbols.DS_ATTENTION]
            num_mla_layers += dsv4_mla_layers - num_dsa_layers

        dsv4_n_layers_r0 = layer_counts[Symbols.WINDOW]
        dsv4_n_layers_r4 = layer_counts[Symbols.CSA]
        dsv4_n_layers_r128 = layer_counts[Symbols.HCA]
        if is_dsv4_hybrid:
            assert num_mla_layers == 0, "dsv4_hybrid does not support dense + MLA layers"
            assert num_attn_layers == (dsv4_n_layers_r0 + dsv4_n_layers_r4 + dsv4_n_layers_r128), (
                "dsv4_hybrid expects all attention layers to be Window/CSA/HCA; "
                f"got {num_attn_layers} attention layers but only "
                f"{dsv4_n_layers_r0 + dsv4_n_layers_r4 + dsv4_n_layers_r128} are W/C/H."
            )

        # DSA is counted from the explicit 'D' layers of the pattern, not from
        # ``transformer_cfg.experimental_attention_variant``: a 'D' pattern sets the variant
        # only in the config kwargs (``arguments.py``/``argument_utils.py`` write it into
        # ``kw_args``), so the attribute alone may be ``None`` here. A model-wide 'dsa'
        # variant without 'D' layers binds DSA to other attention symbols through a custom
        # spec (e.g. DSA over GQA), which has no FLOPs model here, so it stays rejected
        # rather than being counted as dense attention.
        assert transformer_cfg.experimental_attention_variant != "dsa" or num_dsa_layers > 0, (
            "num_floating_point_operations supports DSA on the hybrid-model path "
            "(--hybrid-layer-pattern) only through explicit 'D' layers."
        )
        if num_dsa_layers and transformer_cfg.experimental_attention_variant not in (None, "dsa"):
            raise ValueError(
                "Hybrid DSA FLOPs for 'D' layers require experimental_attention_variant "
                f"None or 'dsa', got {transformer_cfg.experimental_attention_variant!r}."
            )

        mtp_num_layers = transformer_cfg.mtp_num_layers
        if mtp_num_layers is None:
            mtp_num_layers = 0
        if is_dsv4_hybrid:
            # The pattern owns the DSv4 MTP depth; transformer_cfg.mtp_num_layers may be unset.
            mtp_num_layers = parse_hybrid_pattern(model_config.hybrid_layer_pattern).mtp_num_depths
        # CSA top-k saturation depends on the real sequence length. An explicit dsv4_hybrid
        # variant keeps the standard-model estimate, which caps top-k with llm_seq_length,
        # so the two paths stay bit-identical. DSv4 detected from the static C/H/W pattern
        # alone uses the token-weighted mean real length because packed statistics keep no
        # per-document lengths (llm_seq_length for BSHD).
        if transformer_cfg.experimental_attention_variant == "dsv4_hybrid":
            dsv4_seq_length = llm_seq_length
        elif total_real_tokens_in_batch:
            dsv4_seq_length = seqlen_squared_sum_in_batch / total_real_tokens_in_batch
        else:
            dsv4_seq_length = llm_seq_length

        # Compute hybrid decoder FLOPs.
        total_floating_point_operations = hybrid_flops(
            total_tokens=total_real_tokens_in_batch,
            seqlen_squared_sum=seqlen_squared_sum_in_batch,
            hidden_size=transformer_cfg.hidden_size,
            num_attn_layers=num_attn_layers,
            num_mla_layers=num_mla_layers,
            num_dsa_layers=num_dsa_layers,
            num_kda_layers=num_kda_layers,
            num_mamba_layers=num_mamba_layers,
            num_mlp_layers=num_mlp_layers,
            num_moe_layers=num_moe_layers,
            num_gdn_layers=num_gdn_layers,
            mamba_state_dim=transformer_cfg.mamba_state_dim,
            mamba_head_dim=transformer_cfg.mamba_head_dim,
            mamba_num_groups=transformer_cfg.mamba_num_groups,
            mamba_num_heads=transformer_cfg.mamba_num_heads,
            gdp_num_householder=transformer_cfg.gdp_num_householder,
            num_attn_heads=transformer_cfg.num_attention_heads,
            gqa=group_query_attention,
            gqa_groups=transformer_cfg.num_query_groups,
            kv_channels=transformer_cfg.kv_channels,
            mlp_expansion=transformer_cfg.ffn_hidden_size / transformer_cfg.hidden_size,
            swiglu=(swiglu or situ_glu),
            use_gated_delta_product=_uses_gated_delta_product_spec(),
            moe_latent_size=transformer_cfg.moe_latent_size,
            moe_ffn_hidden_size=(
                transformer_cfg.moe_ffn_hidden_size
                if transformer_cfg.moe_ffn_hidden_size is not None
                else transformer_cfg.ffn_hidden_size
            ),
            shared_expert_ffn_hidden_size=(
                0
                if transformer_cfg.moe_shared_expert_intermediate_size is None
                else transformer_cfg.moe_shared_expert_intermediate_size
            ),
            num_experts_routed_to=transformer_cfg.moe_router_topk,
            gdn_qk_head_dim=transformer_cfg.linear_key_head_dim or 128,
            gdn_v_head_dim=transformer_cfg.linear_value_head_dim or 128,
            gdn_num_qk_heads=transformer_cfg.linear_num_key_heads or 16,
            gdn_num_v_heads=transformer_cfg.linear_num_value_heads or 32,
            gdn_conv_kernel_dim=transformer_cfg.linear_conv_kernel_dim or 4,
            kda_qk_head_dim=transformer_cfg.linear_key_head_dim or 128,
            kda_v_head_dim=transformer_cfg.linear_value_head_dim or 128,
            kda_num_qk_heads=transformer_cfg.linear_num_key_heads or 16,
            kda_num_v_heads=transformer_cfg.linear_num_value_heads or 16,
            kda_conv_kernel_dim=transformer_cfg.linear_conv_kernel_dim or 4,
            gdn_use_gdn2=(transformer_cfg.experimental_attention_variant == "gdn2"),
            kda_f_lora_rank=getattr(transformer_cfg, "kda_f_lora_rank", None),
            kda_gate_lora_rank=getattr(transformer_cfg, "kda_gate_lora_rank", None),
            vocab_size=vocab_size,
            mtp_num_layers=mtp_num_layers,
            mtp_loss_type=getattr(transformer_cfg, "mtp_loss_type", "cross_entropy"),
            mtp_detach_heads=getattr(transformer_cfg, "mtp_detach_heads", False),
            # MLA fields exist only on MLATransformerConfig; the defaults match the
            # --q-lora-rank/--qk-head-dim/--qk-pos-emb-head-dim/--v-head-dim CLI defaults.
            q_lora_rank=getattr(transformer_cfg, "q_lora_rank", None),
            kv_lora_rank=getattr(transformer_cfg, "kv_lora_rank", 0),
            qk_head_dim=getattr(transformer_cfg, "qk_head_dim", 128),
            qk_pos_emb_head_dim=getattr(transformer_cfg, "qk_pos_emb_head_dim", 64),
            v_head_dim=getattr(transformer_cfg, "v_head_dim", 128),
            attention_output_gate=getattr(transformer_cfg, "attention_output_gate", False),
            gated_attention_proj_granularity=getattr(
                transformer_cfg, "gated_attention_proj_granularity", "elementwise"
            ),
            experimental_attention_variant=(
                "dsv4_hybrid" if is_dsv4_hybrid else transformer_cfg.experimental_attention_variant
            ),
            dsv4_n_layers_r0=dsv4_n_layers_r0,
            dsv4_n_layers_r4=dsv4_n_layers_r4,
            dsv4_n_layers_r128=dsv4_n_layers_r128,
            o_groups=dsv4_o_groups,
            o_lora_rank=dsv4_o_lora_rank,
            csa_window_size=getattr(transformer_cfg, "csa_window_size", None),
            csa_dense_mode=getattr(transformer_cfg, "csa_dense_mode", False),
            seq_length=dsv4_seq_length,
            dsa_indexer_n_heads=getattr(transformer_cfg, "dsa_indexer_n_heads", None),
            dsa_indexer_head_dim=getattr(transformer_cfg, "dsa_indexer_head_dim", None),
            dsa_indexer_topk=getattr(transformer_cfg, "dsa_indexer_topk", None),
            enable_attention_residuals=getattr(transformer_cfg, "enable_attention_residuals", False),
            attn_res_block_layers=getattr(transformer_cfg, "attn_res_block_layers", None),
            hybrid_layer_pattern=model_config.hybrid_layer_pattern,
            # Indexer executions at the physical main and MTP layer numbers that
            # DSAttention's cross-layer top-k sharing uses.
            num_dsa_indexer_layers=(
                _num_hybrid_dsa_indexer_layers(
                    model_config.hybrid_layer_pattern,
                    transformer_cfg.num_layers,
                    getattr(transformer_cfg, "dsa_indexer_skip_topk_offset", 0),
                    getattr(transformer_cfg, "dsa_indexer_topk_freq", 1),
                )
                if num_dsa_layers
                else 0
            ),
            dsa_indexer_loss_coeff=getattr(transformer_cfg, "dsa_indexer_loss_coeff", None),
            dsa_indexer_use_sparse_loss=getattr(
                transformer_cfg, "dsa_indexer_use_sparse_loss", False
            ),
            dsa_indexer_kpool=getattr(transformer_cfg, "dsa_indexer_kpool", 1) or 1,
            dsa_indexer_kpool_always_select_tail=getattr(
                transformer_cfg, "dsa_indexer_kpool_always_select_tail", True
            ),
        )
    else:
        # Compute standard Transformer model FLOPs.
        total_floating_point_operations = transformer_flops()

    return int(
        total_floating_point_operations
        + _num_multimodal_extra_floating_point_operations(
            vision_args,
            vision_total_tokens_in_batch=vision_total_tokens_in_batch,
            vision_seqlen_squared_sum_in_batch=vision_seqlen_squared_sum_in_batch,
            vision_merged_tokens_in_batch=vision_merged_tokens_in_batch,
        )
    )


def get_start_time_from_progress_log():
    """
    Gets start time of earliest job with same world size. Also returns the number
    of floating-point operations completed in last saved checkpoint.
    """
    return _get_start_time_from_progress_log(get_run_config().checkpoint.save, safe_get_world_size())


# The start time will not change across multiple calls, so we can cache it.
@functools.cache
def _get_start_time_from_progress_log(save_dir: str, world_size: int):
    """
    Gets start time of earliest job in the specified save directory with the
    specified world size. Also returns the number of floating-point operations
    completed in last saved checkpoint.

    Implementation function cached on save_dir and world_size arguments.
    """
    assert save_dir is not None
    progress_log_filename = os.path.join(save_dir, "progress.txt")

    # start_time is time when job with same world size started.
    # start_num_floating_point_operations is the number of floating-point operations
    # completed when this job started.
    # latest_num_floating_point_operations is the number of floating-point operations
    # completed in most recent saved checkpoint.
    start_time = None
    start_num_floating_point_operations = None
    latest_num_floating_point_operations = 0
    latest_num_floating_point_operations_uncommitted = None

    def _get_field(string, type):
        return type(string.split(': ')[1])

    with maybe_msc.open(progress_log_filename, 'r') as f:
        for line in f:
            line = line.strip()
            line_tokens = line.split('\t')
            world_size_in_line = _get_field(line_tokens[2], int)
            if line_tokens[3] == "Saved checkpoint":
                latest_num_floating_point_operations = _get_field(line_tokens[7], float)
            elif line_tokens[3] == "Saving async checkpoint":
                # Checkpoint hasn't committed yet, so store for now in a different variable.
                latest_num_floating_point_operations_uncommitted = _get_field(line_tokens[7], float)
            elif line_tokens[3] == "Saved async checkpoint":
                # Checkpoint has committed, so can update latest_num_floating_point_operations to
                # value from latest 'Saving async checkpoint' message.
                # Note: latest_num_floating_point_operations_uncommitted can be None if
                # save_checkpoint was called directly (without save_checkpoint_and_time),
                # which writes "Saved async checkpoint" but not "Saving async checkpoint".
                if latest_num_floating_point_operations_uncommitted is not None:
                    latest_num_floating_point_operations = (
                        latest_num_floating_point_operations_uncommitted
                    )
                    latest_num_floating_point_operations_uncommitted = None
            if world_size_in_line != world_size:
                # Re-start search if we see a different world size.
                start_time = None
                start_num_floating_point_operations = None
                continue
            if line_tokens[3] == "Starting job":
                if start_time is None:
                    start_time = line_tokens[0]
                    start_num_floating_point_operations = latest_num_floating_point_operations
    assert (
        start_time is not None and start_num_floating_point_operations is not None
    ), "Should have seen at least one 'Starting job' entry with same world_size"
    print_rank_0(
        f"megatron.training.get_start_time_from_progress_log: "
        f"{start_time=}, {start_num_floating_point_operations=}"
    )
    return datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S'), start_num_floating_point_operations


def preprocess_common_state_dict(common_state_dict):
    import copy

    # Convert args key of type namespace to dictionary
    preprocessed_common_state_dict = copy.deepcopy(common_state_dict)
    preprocessed_common_state_dict['args'] = vars(preprocessed_common_state_dict['args'])
    # Remove rank and local rank from state dict if it exists, since they are expected to be different
    preprocessed_common_state_dict['args'].pop('local_rank', None)
    preprocessed_common_state_dict['args'].pop('rank', None)
    if (
        preprocessed_common_state_dict['args']['use_distributed_optimizer']
        and "optimizer" in preprocessed_common_state_dict
    ):

        def reorder_inner_param_groups(optimizer_state_dict):
            # When distributed optimizer loading, source param groups will be reordered,
            # so we reorder the param groups here to prevent warning.

            # Pop empty param_state.
            if "param_state" in optimizer_state_dict and not optimizer_state_dict["param_state"]:
                optimizer_state_dict.pop("param_state")

            # Reorder param groups.
            if "optimizer" not in optimizer_state_dict:
                return
            inner_optimizer = optimizer_state_dict["optimizer"]
            if "param_groups" not in inner_optimizer:
                return
            param_groups = inner_optimizer["param_groups"]

            # Treat missing and explicit None identifier values as equivalent.
            # Wrap each component so None never compares directly with floats or strings.
            def key_fn(pg):
                return [
                    (value is not None, value)
                    for value in (pg.get(key) for key in param_group_identifier_keys)
                ]

            param_groups.sort(key=key_fn)
            inner_optimizer["param_groups"] = param_groups

        optimizer_state_dict = preprocessed_common_state_dict['optimizer']
        if "optimizer" in optimizer_state_dict:
            # Only 1 optimizer in chained optimizer.
            reorder_inner_param_groups(optimizer_state_dict)
        else:
            # Multiple optimizers in chained optimizer.
            for i in range(len(optimizer_state_dict)):
                if i in optimizer_state_dict.keys():
                    reorder_inner_param_groups(optimizer_state_dict[i])

    return preprocessed_common_state_dict


def _get_train_full_dataset_sample_count(args, dataset_provider):
    """Measure the training horizon without restoring a temporary dataloader.

    Opt-in providers must accept ``restore_dataloader_state=False`` and expose
    the finite loader through ``_dataloader`` on ranks that own training data.
    Actual restoration happens after model setup resolves the checkpoint iteration.
    """
    cfg = get_run_config()
    if not getattr(dataset_provider, 'supports_train_full_dataset', False):
        raise ValueError(
            "--train-full-dataset requires a dataset provider that declares "
            "supports_train_full_dataset"
        )
    if cfg.train.train_iters is not None or cfg.train.train_samples is not None:
        raise ValueError(
            "--train-full-dataset cannot be combined with --train-iters or --train-samples"
        )

    train_data_iterator, _, _ = dataset_provider(None, restore_dataloader_state=False)
    local_num_samples = (
        len(train_data_iterator._dataloader)
        if hasattr(train_data_iterator, '_dataloader')
        else None
    )
    total_num_samples = reduce_max_stat_across_model_parallel_group(
        _reduce_sum_across_data_parallel_group(
            local_num_samples,
            with_context_parallel=getattr(
                args, 'deduplicate_dataloader_across_context_parallel', False
            ),
        )
    )
    if total_num_samples is None:
        raise ValueError("--train-full-dataset resolved to an empty training dataset")
    return int(total_num_samples)


def pretrain(
    cfg_container: PretrainConfigContainer,
    train_valid_test_dataset_provider,
    model_type,
    forward_step_func,
    model_provider=None,
    process_non_loss_data_func=None,
    get_embedding_ranks=None,
    get_position_embedding_ranks=None,
    non_loss_data_func=None,
    store=None,
    inprocess_call_wrapper: Optional[Any] = None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[ProcessGroupCollection | MultiModuleProcessGroupCollection] = None,
    skip_model_parallel_init=False,
    callbacks: list[Callback] | CallbackManager | None = None,
    tensor_metric_observer: _TensorMetricObserverCallback | None = None,
    *,
    build_tokenizer: bool = True,
    next_train_iterator: Optional[Callable[[int, Any], Any]] = None,
    run_eval: Optional[Callable[..., None]] = None,
    run_train_loop_without_updates: bool = False,
    suppress_microbatch_rampup_handling: bool = False,
):
    """Main training program.

    This function will run the followings in the order provided:
        1) initialize Megatron.
        2) setup model, optimizer and lr schedule using the model_provider.
        3) call train_val_test_data_provider to get train/val/test datasets.
        4) train the model using the forward_step_func.

    Args:
        train_valid_test_dataset_provider: a function that takes the size of
            train/valid/test dataset and returns `train, valid, test` datasets.
            May be None when a caller-provided `next_train_iterator` supplies the training data;
            validation and test data are then absent too (a caller-supplied `run_eval` may still
            evaluate), and --train-full-dataset (which samples the provider) raises.
        model_provider: a function that returns a vanilla version of the
            model. By vanilla we mean a simple model on cpu with no fp16 or ddp.
        model_type: an enum that specifies the type of model being trained.
        forward_step_func: a function that takes a `data iterator` and `model`,
            and returns a `loss` scalar with a dictionary with key:values being
            the info we would like to monitor during training, for example
            `lm-loss: value`. We also require that this function add
            `batch generator` to the timers class.
        process_non_loss_data_func: a function to post process outputs of the
            network. It can be used for dumping output tensors (e.g images) to
            tensorboard. It takes `collected data`(list of tensors),
            `current iteration index` and `tensorboard writer` as arguments.
        extra_args_provider: a function that takes a parser and adds arguments
            to it. It is used for programs to add their own arguments.
        args_defaults: a dictionary from argument-name to argument-value. It
            to set already parse arguments.
        get_embedding_ranks: a function that takes a list of ranks for a pipeline
            group and returns those ranks that should have word embeddings.
            For most models, these are the first and last pipeline stages.
            If None, defaults to returning the first and last pipeline stages.
        get_position_embedding_ranks: a function that takes a list of ranks for
            a pipeline group and returns those ranks that should have position
            embeddings. For most models, this is only the first pipeline stage.
            If None, defaults to returning only the first pipeline stage.
        non_loss_data_func (callable): A custom function to call during evaluation.
            It can run e.g. benchmarks.
        store: an optional instance of torch.distributed.Store, to be used by
            torch.distributed.init_process_group
        inprocess_call_wrapper: an optional instance of inprocess.CallWrapper,
            it is automatically injected when in-process restart is in use
        tensor_metric_observer: Optional callback invoked immediately before each optimizer step.
            Observers exposing `observe_forward_backward` also receive a context around the
            forward-backward execution. The callback runs on every rank and owns tensor selection,
            metric execution, and sinks. It overrides any observer selected by
            `cfg_container.logger.tensor_metrics`.
        build_tokenizer: whether startup builds the shared tokenizer. Disable for
            workloads that provide their own tokenization, such as heterogeneous MiMo.
        next_train_iterator: the loop's data hook (see `train`); defaults to the provider-built
            iterators. A caller-provided hook replaces only the training dataloader; the
            validation/test dataloaders (and the default run_eval over them) are still built
            when a dataset provider is given.
        run_eval: the loop's evaluation hook (see `train`); defaults to evaluate_and_print_results.
        run_train_loop_without_updates: iterate the training loop without optimizer updates.
        suppress_microbatch_rampup_handling: skip the automatic checkpoint on mid-loop
            microbatch changes (for data sources that reconfigure microbatches every iteration).
    """
    # Capture timestamp right at top of pretrain, before initialize_megatron
    global _STARTUP_TIMESTAMPS
    _STARTUP_TIMESTAMPS['pretrain_entry'] = time.time()

    cfg_container.validate()

    callback_manager = normalize_callbacks(callbacks)

    if inprocess_call_wrapper is not None:
        iteration = inprocess_call_wrapper.iteration
        store = torch.distributed.PrefixStore(str(iteration), store)

    timestamp_after_inprocess_setup = time.time()

    # Finalize the registered configuration before anything reads it: fault tolerance captures
    # the checkpoint policy (save directory, async mode) and must see the derived values.
    # initialize_megatron() re-enters the idempotent finalize later.
    cfg_container.finalize()

    # Early fault tolerance setup - must be done before initialize_megatron
    # to enable monitoring of the initialization process
    ft_integration.setup(
        cfg_container.fault_tolerance,
        checkpoint_dir=cfg_container.checkpoint.save,
        async_save=cfg_container.checkpoint.async_save,
    )
    timestamp_after_in_job_setup = time.time()

    # Multimodal MiMo seeds each module's RNG in its builder; a plain collection seeds stock here.
    skip_random_seed = isinstance(pg_collection, MultiModuleProcessGroupCollection)

    # Initalize and get arguments, timers, and Tensorboard writer.
    initialize_megatron(
        training=True,
        build_tokenizer=build_tokenizer,
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
        store=store,
        skip_model_parallel_init=skip_model_parallel_init,
        skip_random_seed=skip_random_seed,
        seed_pp_group=getattr(pg_collection, "pp", None),
        seed_dp_group=getattr(pg_collection, "dp", None),
        seed_tp_group=getattr(pg_collection, "tp", None),
        seed_ep_group=getattr(pg_collection, "ep", None),
        seed_etp_group=getattr(pg_collection, "expt_tp", None),
    )

    timestamp_after_initialize_megatron = time.time()

    # Temporary args/config duplication during the training-loop refactor:
    # migrated settings use cfg_container; remaining settings still use legacy args.
    args = get_args()
    train_state = get_train_state()
    timers = get_timers()

    if tensor_metric_observer is None and cfg_container.logger.tensor_metrics:
        from .tensor_metrics.observer import build_tensor_metric_observer

        tensor_metric_observer = build_tensor_metric_observer(cfg_container.logger.tensor_metrics)

    # OTel span setup (_start_otel_job_spans) is deferred until after
    # kernel warmup below, where program_start/main_entry/pretrain_entry
    # and the other startup timestamps are all available -- see the block right
    # after those are extracted from _STARTUP_TIMESTAMPS.

    if cfg_container.model.transformer.fine_grained_activation_offloading:
        from megatron.core.pipeline_parallel.utils import set_ideal_affinity_for_current_gpu

        try:
            set_ideal_affinity_for_current_gpu()
        except Exception as exc:  # pylint: disable=broad-except
            # The NUMA-affinity hint speeds up the offload copies but is not required for
            # correctness. It fails per rank, e.g. when the job's cgroup (SLURM cpus-per-task)
            # holds no CPU of this GPU's socket, so the pinned buffers land on the remote socket
            # and the D2H/H2D copies run at the cross-socket bandwidth. Warn from every rank.
            allowed = len(os.sched_getaffinity(0))
            print(
                f"[rank {torch.distributed.get_rank()}] WARNING: could not set the GPU-local CPU "
                f"affinity for fine-grained offloading ({exc}); the process may use {allowed} "
                f"CPU(s) that are not on this GPU's socket, which slows the offload copies.",
                flush=True,
            )

    if cfg_container.logger.log_progress:
        append_to_progress_log(cfg_container.checkpoint.save, "Starting job")

    set_jit_fusion_options(
        cfg_container.model.transformer,
        sequence_length=args.seq_length,
        micro_batch_size=cfg_container.train.micro_batch_size,
        tp_size=cfg_container.model.transformer.tensor_model_parallel_size,
    )

    # MIMO hands a per-module collection, which holds one ProcessGroupCollection
    # per module and has no tp of its own. The cross-entropy warmup is vocab
    # parallel, so it belongs to the language model's tensor-parallel group;
    # a rank carrying only encoders warms its own module's shapes instead.
    if isinstance(pg_collection, MultiModuleProcessGroupCollection):
        warmup_pg_collection = (
            pg_collection.get_language_model_collection()
            if pg_collection.has_language_model()
            else next(iter(pg_collection))
        )
        warmup_tp_group = warmup_pg_collection.tp
    elif pg_collection is not None:
        warmup_tp_group = pg_collection.tp
    else:
        warmup_tp_group = mpu.get_tensor_model_parallel_group()
    warmup_training_kernels(
        cfg_container.model,
        warmup_tp_group,
        seq_length=args.seq_length,
        micro_batch_size=cfg_container.train.micro_batch_size,
    )
    print_rank_0("Finished training-kernel warmup.")

    timestamp_after_set_jit_fusion_options = time.time()

    # Adjust the startup time so it reflects the global minimum.
    # This will be closer to what scheduler will see (outside of
    # image ... launches).
    program_start = _STARTUP_TIMESTAMPS.get('program_start')
    main_entry = _STARTUP_TIMESTAMPS.get('main_entry')
    pretrain_entry = _STARTUP_TIMESTAMPS.get('pretrain_entry')

    # OTel: emit the backdated pre_startup span and open this incarnation's
    # megatron.startup trace (its own trace_id -- there are no run-long umbrella spans;
    # see _start_otel_job_spans()'s docstring and the module comment above it for the
    # full picture and why these use the explicit span API and backdating instead of
    # managed_span). The megatron.startup.* spans below then nest inside that trace.
    # The per-interval megatron.train blocks are separate traces again, chained by
    # Links -- see _end_otel_startup_span(), called right before train()'s loop.
    _start_otel_job_spans(model_type, program_start)

    _backdated_otel_span('megatron.startup.imports', program_start, main_entry)
    _backdated_otel_span('megatron.startup.arg_parse', main_entry, pretrain_entry)
    _backdated_otel_span(
        'megatron.startup.inprocess_setup', pretrain_entry, timestamp_after_inprocess_setup
    )
    _backdated_otel_span(
        'megatron.startup.in_job_setup',
        timestamp_after_inprocess_setup,
        timestamp_after_in_job_setup,
    )
    _backdated_otel_span(
        'megatron.startup.initialize_megatron',
        timestamp_after_in_job_setup,
        timestamp_after_initialize_megatron,
    )
    _backdated_otel_span(
        'megatron.startup.jit_fusion_options',
        timestamp_after_initialize_megatron,
        timestamp_after_set_jit_fusion_options,
    )

    # Both hooks below exist ONLY to flush telemetry, and both are process-global side
    # effects, so they are installed only when telemetry is actually active. With it off
    # there is nothing to flush and Megatron must behave exactly as it does upstream --
    # in particular it must NOT grow a Python-level SIGTERM handler it never had, which
    # would change EINTR behaviour and splice us into the ft_launcher/torchelastic
    # handler chain. _otel_exit_hooks_installed keeps the installation itself idempotent.
    global _otel_exit_hooks_installed
    if _otel_telemetry_active() and not _otel_exit_hooks_installed:
        _otel_exit_hooks_installed = True

        # An atexit fallback in case pretrain() exits via unhandled exception --
        # ensures both spans still get ended and telemetry flushed. Idempotent, so
        # this doesn't double-flush if _end_otel_job_spans() already ran normally.
        import atexit

        atexit.register(_end_otel_job_spans)

        # atexit does NOT run on SIGTERM (CPython terminates without unwinding), and the
        # ft_launcher tears down ranks with SIGTERM-then-SIGKILL on a fault/restart -- so
        # without a SIGTERM handler, megatron.train (and the open span tree) leaks as a
        # never-exported span in exactly the faulted runs we care about.
        import signal as _signal

        _otel_prev_sigterm = _signal.getsignal(_signal.SIGTERM)
        # with --exit-signal-handler, SIGTERM means "finish the current iteration, save a final
        # checkpoint, then exit" (DistributedSignalHandler drain -> should_exit). We must not end
        # spans / shut down the provider in that case -- that truncates megatron.train and drops the
        # final-iteration + final-checkpoint spans; the normal should_exit path runs
        # _end_otel_job_spans. There we only bounded-flush so nothing already-ended is lost if
        # SIGKILL beats the drain.
        # For an immediate/hard terminate (SIG_DFL / ft hard kill) we end + export the tree now.
        _otel_graceful_drain = cfg_container.train.exit_signal_handler
        _otel_sigterm_fired = [False]  # re-entry guard so a 2nd SIGTERM can't re-enter shutdown()

        def _otel_force_flush():
            try:
                from opentelemetry import trace as _ot

                _prov = _ot.get_tracer_provider()
                if hasattr(_prov, 'force_flush'):
                    _prov.force_flush()
            except Exception:
                pass

        def _otel_sigterm_handler(signum, frame):
            if not _otel_sigterm_fired[0]:
                _otel_sigterm_fired[0] = True
                try:
                    if _otel_graceful_drain:
                        _otel_force_flush()  # graceful drain: flush only, keep provider alive
                    else:
                        _end_otel_job_spans()  # hard terminate: end + export the tree now
                except Exception:
                    pass
            # chain to whatever handler was already installed (ft/torchelastic drain, or default)
            if callable(_otel_prev_sigterm):
                _otel_prev_sigterm(signum, frame)
            elif _otel_prev_sigterm == _signal.SIG_DFL:
                _signal.signal(_signal.SIGTERM, _signal.SIG_DFL)
                os.kill(os.getpid(), signum)
            # SIG_IGN: previous handler ignored SIGTERM -> nothing more to do.

        try:
            _signal.signal(_signal.SIGTERM, _otel_sigterm_handler)
        except (ValueError, OSError):
            # Not the main thread / platform unsupported -> atexit remains the fallback.
            pass

    # Initialize program_start_global with a fallback value in case set_startup_timestamps() wasn't called
    program_start_global = _TRAIN_START_TIME
    if _STARTUP_TIMESTAMPS['program_start'] is not None:
        program_start_global = torch.tensor(
            [_STARTUP_TIMESTAMPS['program_start']], dtype=torch.double, device='cuda'
        )
        torch.distributed.all_reduce(program_start_global, op=torch.distributed.ReduceOp.MIN)
        program_start_global = program_start_global.item()
    set_startup_timestamps(program_start=program_start_global)

    global _LEGACY_TRAIN_START_TIME
    start_time_tensor = torch.tensor([_LEGACY_TRAIN_START_TIME], dtype=torch.double, device='cuda')
    torch.distributed.all_reduce(start_time_tensor, op=torch.distributed.ReduceOp.MIN)
    _LEGACY_TRAIN_START_TIME = start_time_tensor.item()

    # Capture megatron init end time (matches original time.time() placement)
    megatron_init_end = time.time()

    app_metrics = {}
    app_metrics['app_start_time'] = round(program_start_global * 1000.0)
    app_metrics['app_model_init_start_time'] = round(program_start_global * 1000.0)

    # Print basic megatron init time (using global min start)
    # NOTE(asolergi-nv): This is not entirely accurate, but we keep it for backwards compatibility.
    print_rank_0(
        'time to initialize megatron (seconds): {:.3f}'.format(
            megatron_init_end - _LEGACY_TRAIN_START_TIME
        )
    )

    # Note, not entirely accurate as rank 0 might not be the first or last to hit these timestamps
    print_datetime(
        'after in-process setup and before initialize_megatron', timestamp_after_inprocess_setup
    )
    print_datetime(
        'after in-job setup and before initialize_megatron', timestamp_after_in_job_setup
    )

    if program_start is not None and main_entry is not None and pretrain_entry is not None:
        # Inject startup deltas into timers
        startup_timers = {
            'startup-program-entry-spread': program_start
            - program_start_global,  # Local program start timestamp vs the global earliest program start timestamp
            'startup-library-setup': main_entry - program_start,  # Local library imports
            'startup-program-setup': pretrain_entry
            - main_entry,  # Local __main__ entry to pretrain entry
            'startup-in-process-setup': timestamp_after_inprocess_setup
            - pretrain_entry,  # Local in-process setup
            'startup-in-job-setup': timestamp_after_in_job_setup
            - timestamp_after_inprocess_setup,  # Local in-job setup
            'startup-initialize-megatron': timestamp_after_initialize_megatron
            - timestamp_after_in_job_setup,  # Local initialize megatron
            'startup-set-jit-fusion-options': timestamp_after_set_jit_fusion_options
            - timestamp_after_initialize_megatron,  # Local set JIT fusion options
            'all-reduce-start-timestamps-tensor': megatron_init_end
            - timestamp_after_set_jit_fusion_options,  # 2x All-reduce, first collective call
            'startup-megatron-init-local': megatron_init_end
            - pretrain_entry,  # Local megatron init
            'startup-megatron-init-global': megatron_init_end
            - program_start_global,  # Local megatron init vs the global earliest program start timestamp
        }
        for name, delta in startup_timers.items():
            timers(name, log_level=0).set_elapsed(delta)
        timers.log(list(startup_timers.keys()), barrier=True)

        # Print rank 0's absolute timestamps
        startup_timestamps = {
            'before library-setup': program_start,
            'after library-setup': main_entry,
            'before megatron-init': pretrain_entry,
        }
        for name, ts in startup_timestamps.items():
            ts_str = datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S.%f')
            print_rank_0(f'[{name}] datetime: {ts_str}')

    print_datetime('after megatron is initialized')
    app_metrics['app_model_init_finish_time'] = one_logger_utils.get_timestamp_in_ms()

    # Track E2E metrics on pretrain start
    one_logger_utils.on_pretrain_start()

    # Context used for persisting some state between checkpoint saves.
    if cfg_container.checkpoint.non_persistent_ckpt_type == 'local':
        try:
            from nvidia_resiliency_ext.checkpointing.local.ckpt_managers.local_manager import (
                LocalCheckpointManager,
            )
            from nvidia_resiliency_ext.checkpointing.local.replication.group_utils import (
                GroupWrapper,
                parse_group_sequence,
            )
            from nvidia_resiliency_ext.checkpointing.local.replication.strategies import (
                CliqueReplicationStrategy,
            )
        except ModuleNotFoundError:
            raise RuntimeError(
                "The 'nvidia_resiliency_ext' module is required for local "
                "checkpointing but was not found. Please ensure it is installed."
            )

        if cfg_container.checkpoint.replication:
            repl_strategy = CliqueReplicationStrategy.from_replication_params(
                cfg_container.checkpoint.replication_jump,
                cfg_container.checkpoint.replication_factor,
            )
        else:
            repl_strategy = None

        checkpointing_context = {
            'local_checkpoint_manager': LocalCheckpointManager(
                cfg_container.checkpoint.non_persistent_local_ckpt_dir, repl_strategy=repl_strategy
            )
        }
    else:
        checkpointing_context = {}

    callback_manager.callback_context.train_state = train_state
    callback_manager.callback_context.checkpointing_context = checkpointing_context
    callback_manager.trigger("on_setup_start")

    if args.train_full_dataset:
        # The scheduler must know the training horizon before model and optimizer setup.
        cfg_container.train.train_samples = _get_train_full_dataset_sample_count(
            args, train_valid_test_dataset_provider
        )

    # Model, optimizer, and learning rate.
    timers('model-and-optimizer-setup', log_level=0).start(barrier=True)
    with _otel_managed_span('model_init', 'megatron.startup.model_init', is_goodput_span=True):
        model, optimizer, opt_param_scheduler = setup_model_and_optimizer(
            model_type,
            model_provider_func=model_provider,
            checkpointing_context=checkpointing_context,
            cfg_container=cfg_container,
            # TODO (@maanug): temporary until initialize.py builds a pgcollection as bridge does.
            pg_collection=(
                pg_collection
                if pg_collection is not None
                else ProcessGroupCollection.use_mpu_process_groups()
            ),
            run_train_loop_without_updates=run_train_loop_without_updates,
        )
    timers('model-and-optimizer-setup').stop()
    print_datetime('after model, optimizer, and learning rate ' 'scheduler are built')
    model_cfg = get_model_config(model[0])

    callback_manager.callback_context.model = model
    callback_manager.callback_context.optimizer = optimizer
    callback_manager.callback_context.scheduler = opt_param_scheduler
    callback_manager.trigger("on_data_init_start")

    # Data stuff. Dataset index / dataloader construction (GPTDataset/BlendedDataset
    # index building or loading from the cache) can be a multi-second chunk of
    # startup on its own -- the 'data_loading' span group exists exactly for this.
    # This shares scope with the existing perfetto-native trace_region; the two
    # tracing systems are independent.
    app_metrics['app_build_dataiters_start_time'] = one_logger_utils.get_timestamp_in_ms()
    timers('train/valid/test-data-iterators-setup', log_level=0).start(barrier=True)
    if next_train_iterator is None or train_valid_test_dataset_provider is not None:
        with _otel_managed_span(
            'data_loading', 'megatron.startup.dataloader', is_goodput_span=True
        ):
            # A caller-provided next_train_iterator owns the training data;
            # the provider's validation/test data (and the default run_eval over it) still works.
            build_train = next_train_iterator is None
            if cfg_container.model.transformer.virtual_pipeline_model_parallel_size is not None:
                train_data_iterator = []
                valid_data_iterator = []
                test_data_iterator = []
                for vp_stage in range(len(model)):
                    dataset_provider_parameters = inspect.signature(
                        train_valid_test_dataset_provider
                    ).parameters
                    assert (
                        "vp_stage" in dataset_provider_parameters
                    ), "vp_stage must be a kwarg in train_valid_test_dataset_provider when using virtual pipeline parallelism"
                    vp_stage_train_valid_test_dataset_provider = functools.partial(
                        train_valid_test_dataset_provider, vp_stage=vp_stage
                    )
                    if getattr(train_valid_test_dataset_provider, 'is_distributed', False):
                        vp_stage_train_valid_test_dataset_provider.is_distributed = True
                    iterators = build_train_valid_test_data_iterators(
                        vp_stage_train_valid_test_dataset_provider,
                        build_train_dataloader=build_train,
                    )
                    train_data_iterator.append(iterators[0])
                    valid_data_iterator.append(iterators[1])
                    test_data_iterator.append(iterators[2])
            else:
                train_data_iterator, valid_data_iterator, test_data_iterator = (
                    build_train_valid_test_data_iterators(
                        train_valid_test_dataset_provider, build_train_dataloader=build_train
                    )
                )
            if not build_train:
                train_data_iterator = None
    else:
        # Caller-managed training data with no datasets at all (e.g. RL rollouts).
        # The flags follow the hooks: train when there are iterations, validate only when
        # the caller supplied run_eval (no data exists for the default one), never test.
        backfill_consumed_samples_from_iteration()
        train_data_iterator = valid_data_iterator = test_data_iterator = None
        broadcast_data_flags(
            do_train=(cfg_container.train.train_iters or 0) > 0,
            do_valid=run_eval is not None
            and (
                cfg_container.validation.full_validation or cfg_container.validation.eval_iters > 0
            ),
            do_test=False,
        )
    timers('train/valid/test-data-iterators-setup').stop()
    print_datetime('after dataloaders are built')
    app_metrics['app_build_dataiters_finish_time'] = one_logger_utils.get_timestamp_in_ms()

    # The dataloader path's hooks:
    # keep the iterator the loop started with and validate with evaluate_and_print_results.
    if next_train_iterator is None:

        def next_train_iterator(iteration, current_iterator):
            return current_iterator

    if run_eval is None:
        run_eval = functools.partial(
            evaluate_and_print_results,
            forward_step_func=forward_step_func,
            data_iterator=valid_data_iterator,
            model=model,
            process_non_loss_data_func=process_non_loss_data_func,
            config=model_cfg,
            non_loss_data_func=non_loss_data_func,
            pg_collection=pg_collection,
            p2p_communicator=p2p_communicator,
            callback_manager=callback_manager,
            is_test=False,
        )

    # Track if training is enabled. Can only be done once train_state.do_train is assigned after dataloader is built.
    one_logger_utils.track_config_flags(
        cfg_container.train.train_iters,
        cfg_container.validation.skip_train,
        train_state.do_train,
        train_state.do_valid,
        train_state.do_test,
        args.dataloader_type,
    )

    # Print setup timing.
    print_rank_0('done with setup ...')
    timers.log(['model-and-optimizer-setup', 'train/valid/test-data-iterators-setup'], barrier=True)

    one_logger = get_one_logger()
    one_logger and one_logger.log_metrics(app_metrics)

    wandb_writer = get_wandb_writer()
    if wandb_writer:
        # Add job name to the wandb config to make it easier to run more singleton dependency jobs.
        # A relaunch resumes the same wandb run, which may hold an earlier job name.
        wandb_writer.config.update(
            {'slurm_job_name': os.getenv("SLURM_JOB_NAME", "N/A")}, allow_val_change=True
        )

    # OTel: megatron.startup deliberately stays open into train() -- its
    # preamble (weight-hash check, sniff test, cuda-graph setup) is init, not
    # the loop, so it should parent to startup. train() ends startup and starts
    # megatron.train itself, right before its loop. If train() isn't called
    # (do_train False), _end_otel_job_spans() ends startup as an idempotent
    # fallback.

    # --skip-train never enters the loop; rollout-only iterates it without updates.
    if not cfg_container.validation.skip_train:
        if run_train_loop_without_updates:
            print_rank_0('rollout-only mode: entering the train loop without updates ...')
        else:
            print_rank_0('training ...')

        iteration = 0
        args.curr_iteration = iteration
        # Mirrors train()'s own loop-entry condition, so the "misaligned save_interval"
        # fallback below can skip when there was nothing left to train this invocation
        # (e.g. resubmitting an already-finished job) instead of redoing a redundant save.
        has_iterations_remaining = train_state.iteration < (cfg_container.train.train_iters or 0)
        if train_state.do_train and (cfg_container.train.train_iters or 0) > 0:
            try:
                iteration, num_floating_point_operations_so_far = train(
                    forward_step_func,
                    model,
                    optimizer,
                    opt_param_scheduler,
                    train_data_iterator,
                    model_cfg,
                    checkpointing_context,
                    next_train_iterator=next_train_iterator,
                    run_eval=run_eval,
                    p2p_communicator=p2p_communicator,
                    pg_collection=pg_collection,
                    callback_manager=callback_manager,
                    tensor_metric_observer=tensor_metric_observer,
                    run_train_loop_without_updates=run_train_loop_without_updates,
                    suppress_microbatch_rampup_handling=suppress_microbatch_rampup_handling,
                )
            except Exception:
                # OTel: an uncaught training exception (a real hardware/CUDA/NCCL
                # fault, or an injected fault) would skip the _end_otel_job_spans()
                # at the bottom of pretrain(), leaving the in-flight megatron.train block
                # unended -> unexported (only the graceful-SIGTERM and normal-exit paths
                # flush it today). End + flush the open spans here, then re-raise so the
                # process still dies exactly as before. Idempotent -> no double-flush.
                # (SystemExit from the exit-interval path is NOT caught here; it already
                # flushed before sys.exit(). SIGKILL is unrecoverable regardless.)
                _end_otel_job_spans()
                raise

        print_datetime('after training is done')

        # Without a periodic interval the end of training is the one save of the run.
        if (
            # No updates, nothing new to save.
            not run_train_loop_without_updates
            and cfg_container.checkpoint.save
            and iteration != 0
            and has_iterations_remaining
            and (
                not cfg_container.checkpoint.save_interval
                or iteration % cfg_container.checkpoint.save_interval != 0
            )
        ):
            save_checkpoint_and_time(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpointing_context,
                train_data_iterator=train_data_iterator,
                callback_manager=callback_manager,
            )

        one_logger and one_logger.log_metrics(
            {'app_train_loop_finish_time': one_logger_utils.get_timestamp_in_ms()}
        )

    else:
        print_rank_0('skipping training (--skip-train is on) ...')

        iteration = train_state.iteration

    if train_state.do_valid:
        prefix = f'iteration {iteration} on validation set'
        run_eval(
            prefix=prefix,
            iteration=iteration,
            verbose=True,
            write_to_tensorboard=not cfg_container.validation.skip_train,
        )

    if train_state.do_test:
        prefix = f'iteration {iteration} on test set'
        evaluate_and_print_results(
            prefix,
            forward_step_func,
            test_data_iterator,
            model,
            iteration,
            process_non_loss_data_func,
            model_cfg,
            verbose=True,
            write_to_tensorboard=not cfg_container.validation.skip_train,
            non_loss_data_func=non_loss_data_func,
            pg_collection=pg_collection,
            p2p_communicator=p2p_communicator,
            callback_manager=callback_manager,
            is_test=True,
        )

    wandb_writer = get_wandb_writer()
    if wandb_writer:
        wandb_writer.finish()

    ft_integration.on_checkpointing_start()
    maybe_finalize_async_save(blocking=True, terminate=True)
    ft_integration.on_checkpointing_end(is_async_finalization=True)

    one_logger and one_logger.log_metrics(
        {'app_finish_time': one_logger_utils.get_timestamp_in_ms()}
    )

    if cfg_container.model.transformer.cuda_graph_impl == "full_iteration":
        # Captured graphs (including graph-captured NCCL P2P for PP) must be
        # destroyed before communicator/process teardown, otherwise interpreter
        # shutdown can hang until the NCCL watchdog aborts the process.
        torch.cuda.synchronize()
        FullCudaGraphWrapper.reset_cuda_graph()

    if (
        cfg_container.model.transformer.gtp_remat_nccl_ub
        or cfg_container.model.transformer.gtp_expert_remat_nccl_ub
    ):
        from megatron.core.tensor_parallel.gtp_api import deregister_and_clear_gtp_symm_pools

        # Deregister the GTP symmetric-memory pools: windows left registered when the
        # process groups are destroyed make NCCL abort.
        deregister_and_clear_gtp_symm_pools()

    ft_integration.shutdown()
    one_logger_utils.finish()

    # OTel: close any still-open span (interval block / startup) and flush all pending
    # telemetry data.
    _end_otel_job_spans()


def wrap_model_chunks_with_ddp(
    model_chunks,
    config,
    ddp_config,
    *,
    use_layer_wise_distributed_optimizer=False,
    DP=DDP,
    pg_collection=None,
    bucket_sizes=None,
    disable_bucketing_per_chunk=None,
):
    """Wrap each model chunk in DDP, pre-computing per-chunk param layouts as needed.

    Centralises the DDP-wrapping wiring shared between :func:`get_model` and
    unit tests.

    For ``use_layer_wise_distributed_optimizer=True``: forces
    ``ddp_config.use_distributed_optimizer=True`` (mutated in place; needed for reduce-scatter)
    and computes per-chunk layouts via
    :meth:`LayerWiseDistributedOptimizer.compute_full_param_layout`. That method picks the
    padded shard-aligned LayerWise layout or the compact decoupled layout per
    ``ddp_config.use_layer_wise_param_layout`` (True → padded, False → compact, with LayerWise
    buffers treated as non-DistOpt and synced via legacy ``allgather_params``).

    For non-layerwise with ``ddp_config.use_distributed_optimizer=True``:
    computes per-chunk byte-level layouts via
    :meth:`DistributedOptimizer.compute_full_param_layout`.

    Otherwise: no layouts are computed.

    Layouts are only computed when ``DP is DDP`` (i.e. the standard
    ``DistributedDataParallel``); FSDP variants don't accept
    ``full_param_layout``.

    Args:
        model_chunks: List of model chunks to wrap (un-DDP-wrapped).
        config: :class:`TransformerConfig`.
        ddp_config: :class:`DistributedDataParallelConfig`. Mutated in place when
            ``use_layer_wise_distributed_optimizer=True``. Its ``use_layer_wise_param_layout``
            field selects the padded vs compact decoupled LayerWise layout (default).
        use_layer_wise_distributed_optimizer: Whether the layerwise wiring runs.
        DP: The DDP class to construct (``DistributedDataParallel`` or an FSDP
            variant).
        pg_collection: Optional :class:`ProcessGroupCollection`. When provided,
            forwarded to both standard DDP and FSDP variants, and used to source
            DP world sizes for layout computation.
        bucket_sizes: Optional per-chunk bucket size override; defaults to
            ``[ddp_config.bucket_size] * len(model_chunks)``.
        disable_bucketing_per_chunk: Optional per-chunk disable_bucketing flag;
            defaults to ``[False] * len(model_chunks)``.

    Returns:
        List of DDP-wrapped chunks.
    """
    n = len(model_chunks)
    if bucket_sizes is None:
        bucket_sizes = [ddp_config.bucket_size] * n
    if disable_bucketing_per_chunk is None:
        disable_bucketing_per_chunk = [False] * n

    # Compute per-chunk layouts (DDP only).
    per_chunk_layouts = [None] * n
    if DP is DDP:
        if use_layer_wise_distributed_optimizer:
            # LayerWise (Muon) optimizer. Force use_distributed_optimizer=True so sibling
            # non-LayerWise buffers (embeddings, biases, layernorm) shard with the byte-level
            # DistributedOptimizer layout, and tag params so DDP buffer grouping routes
            # LayerWise-managed matrices (Muon's Newton-Schulz domain) to a separate buffer.
            # The padded-vs-compact LayerWise layout decision is made inside
            # compute_full_param_layout / _ParamAndGradBuffer from use_layer_wise_param_layout:
            # by default (compact) LayerWise buffers get the no-padding layout and the per-buffer
            # override flips use_distributed_optimizer off for them; with
            # --use-layer-wise-param-layout they stay on the padded DistOpt layout.
            ddp_config.use_distributed_optimizer = True
            compute_layout = LayerWiseDistributedOptimizer.compute_full_param_layout
            tag_params_for_buffer_routing(model_chunks)
        elif not use_layer_wise_distributed_optimizer and ddp_config.use_distributed_optimizer:
            compute_layout = DistributedOptimizer.compute_full_param_layout
        else:
            compute_layout = None
        if compute_layout is not None:
            layout_pgs = (
                pg_collection
                if pg_collection is not None
                else ProcessGroupCollection.use_mpu_process_groups()
            )
            assert layout_pgs.dp_cp is not None, (
                "wrap_model_chunks_with_ddp requires a dp_cp process group to size "
                "the distributed-optimizer parameter layout"
            )
            # The distributed optimizer shards each bucket over the intra-instance group, which
            # is what DDP hands to the buffer as its data_parallel_group. Size the layout by that
            # same group, otherwise the layout reports more shards than the reduce-scatter uses
            # and the trailing shards of every bucket end up owned by no rank. intra_dp_cp is
            # the full dp_cp when num_distributed_optimizer_instances is 1, so this only differs
            # when there are several instances.
            intra_dp_cp_group = getattr(layout_pgs, "intra_dp_cp", None)
            intra_expt_dp_group = getattr(layout_pgs, "intra_expt_dp", None)
            data_parallel_world_size = get_pg_size(
                intra_dp_cp_group if intra_dp_cp_group is not None else layout_pgs.dp_cp
            )
            expert_data_parallel_world_size = get_pg_size(
                intra_expt_dp_group
                if intra_expt_dp_group is not None
                else getattr(layout_pgs, "expt_dp", None)
            )
            for i, (chunk, bucket_size) in enumerate(zip(model_chunks, bucket_sizes)):
                all_params = [
                    p for p in chunk.parameters()
                    if p.requires_grad and not getattr(p, "loop_core_replica", False)
                ]
                per_chunk_layouts[i] = compute_layout(
                    all_params,
                    bucket_size,
                    data_parallel_world_size,
                    ddp_config,
                    expert_data_parallel_world_size=expert_data_parallel_world_size,
                )

    # Wrap each chunk.
    # MFSDP v2 rejects ``disable_bucketing=True`` (see
    # FullyShardedDataParallelV2._validate_config) and does not use the classic per-chunk
    # disabling that the DDP/distributed-optimizer path relies on to size only the first
    # chunk's parameter layout. Each VPP chunk is sharded independently over its own
    # FsdpModule, so bucketing must stay enabled for every chunk; otherwise a multi-chunk
    # (VPP) wrap sets ``disable_bucketing=True`` on non-first chunks and fails validation.
    #
    # For MFSDP v2 the adapter joins whatever FsdpContext is already active and only opens
    # one when none is (see ``current_fully_shard_context``), so opening one ambient context
    # around the loop below puts every chunk of this call on the same context, sharing
    # communication streams and prefetch orders. This scope owns the single finalize call.
    is_mfsdp_v2 = (
        DP is FullyShardedDataParallel or DP is FullyShardedDataParallelV2
    ) and ddp_config.megatron_fsdp_version == 2
    construction_context = (
        fully_shard_context(
            FsdpContext(
                gradient_finalization_mode=GradientFinalizationMode.REDUCE_OUTER,
                runtime_policy=RuntimePolicy(
                    use_symmetric_memory=ddp_config.nccl_ub,
                    overlap_outer_communication=ddp_config.overlap_outer_communication,
                )
            )
        )
        if is_mfsdp_v2
        else nullcontext()
    )
    wrapped = []
    with construction_context:
        for chunk, layout, disable_bucketing in zip(
            model_chunks, per_chunk_layouts, disable_bucketing_per_chunk
        ):
            chunk_kwargs = {}
            # TorchFSDP takes process_group, not pg_collection.
            if pg_collection is not None and not (HAVE_FSDP2 and DP is torch_FSDP):
                chunk_kwargs["pg_collection"] = pg_collection
            if layout is not None:
                chunk_kwargs["full_param_layout"] = layout
            wrapped.append(
                DP(
                    config=config,
                    ddp_config=ddp_config,
                    module=chunk,
                    disable_bucketing=False if is_mfsdp_v2 else disable_bucketing,
                    **chunk_kwargs,
                )
            )
    return wrapped


def _freeze_all_model_chunks(model_list):
    """Freeze all parameters in a list of model chunks (for logits-saving runs)."""
    for model_module in model_list:
        model_module.requires_grad_(False)
        # Additionally freeze expert biases of routers
        for module in model_module.modules():
            if hasattr(module, "frozen_expert_bias"):
                module.frozen_expert_bias = True
    return model_list


def _freeze_base_model_for_mtp(model_list):
    """Freeze backbone parameters and router bias updates while keeping MTP trainable."""
    frozen_params = 0
    trainable_params = 0
    frozen_router_biases = 0

    for model_module in model_list:
        for name, param in model_module.named_parameters():
            is_mtp_parameter = 'mtp.layers.' in name
            param.requires_grad_(is_mtp_parameter)
            if is_mtp_parameter:
                trainable_params += param.numel()
            else:
                frozen_params += param.numel()

        for name, module in model_module.named_modules():
            if hasattr(module, 'expert_bias'):
                freeze_router_bias = 'mtp.layers.' not in name
                module.frozen_expert_bias = freeze_router_bias
                if freeze_router_bias:
                    frozen_router_biases += 1

    print_rank_0(
        f'[freeze-base-model-for-mtp] Frozen {frozen_params:,} backbone parameters and '
        f'{frozen_router_biases:,} backbone router expert-bias buffers. '
        f'Trainable MTP parameters: {trainable_params:,}.'
    )
    return model_list


def _add_model_freeze_pre_wrap_hook(model_config, *, freeze_all_layers, freeze_base_model_for_mtp):
    """Install the requested freeze hook before a config-built model is wrapped."""
    freeze_hook = None
    if freeze_all_layers:
        freeze_hook = _freeze_all_model_chunks
    elif freeze_base_model_for_mtp:
        freeze_hook = _freeze_base_model_for_mtp

    if freeze_hook is not None and freeze_hook not in model_config.pre_wrap_hooks:
        model_config.pre_wrap_hooks.append(freeze_hook)


def _forward_backward_grad_context(args):
    """Grad context for a train step's forward/backward pass.

    Returns a tuple of (grad_context, forward_only).
    grad_context is ``torch.no_grad()`` when all layers are frozen (e.g. teacher logits
    dumps), no parameter needs gradients, so there is no reason to build the
    autograd graph. Otherwise returns a no-op context.
    forward_only is True when all layers are frozen, False otherwise.
    """
    grad_context = torch.no_grad() if getattr(args, "freeze_all_layers", False) else nullcontext()
    forward_only = getattr(args, "freeze_all_layers", False)
    return grad_context, forward_only


def get_model(
    model_provider_func,
    model_type=ModelType.encoder_or_decoder,
    wrap_with_ddp=True,
    config=None,
    pg_collection=None,
    ddp_config=None,
):
    """Build the model using a supplied or registered finalized wrapper configuration."""
    cfg = get_run_config()
    if ddp_config is None and isinstance(cfg, PretrainConfigContainer):
        ddp_config = cfg.ddp
    args = get_args()
    if config is None:
        config = cfg.model.transformer
    args.model_type = model_type
    if pg_collection is None:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()

        if wrap_with_ddp and ddp_config.create_all_gather_group:
            timeout = (
                timedelta(minutes=cfg.dist.distributed_timeout_minutes)
                if cfg.dist.distributed_timeout_minutes
                else None
            )
            dp_cp_ag, expt_dp_ag = create_all_gather_groups(
                for_expert_parallelism=(config.expert_model_parallel_size > 1),
                timeout=timeout,
            )
            pg_collection.dp_cp_ag = dp_cp_ag
            pg_collection.expt_dp_ag = expt_dp_ag

            print_rank_0("> created all-gather process groups for AG/RS overlap")
            if expt_dp_ag is not None:
                print_rank_0(">   including expert parallelism AG group")

    if has_nvidia_modelopt:
        maybe_enable_modelopt(args, checkpoint=cfg.checkpoint)

    # The loop parameter store (z > 1) uses the GTP-remat grid as a grid only: the model is
    # built with the gtp axes of its collection nulled (no module attaches GTPShardedParam),
    # the store is installed below before the DDP wrap, and DDP gets the full collection.
    model_pg_collection = pg_collection
    if getattr(args, "loop_param_store_shard_size", 1) > 1:
        from megatron.training.loop_param_store_setup import loop_model_pg_collection

        model_pg_collection = loop_model_pg_collection(pg_collection)

    # Build model.
    def build_model():
        if (
            get_pg_size(pg_collection.pp) > 1
            and config.virtual_pipeline_model_parallel_size is not None
        ):
            model = []
            vp_size = config.virtual_pipeline_model_parallel_size
            for i in range(vp_size):
                # Set pre_process and post_process only after virtual rank is set.
                pre_process = is_pp_first_stage(pg_collection.pp) and is_vp_first_stage(
                    vp_stage=i, vp_size=vp_size
                )
                post_process = is_pp_last_stage(pg_collection.pp) and is_vp_last_stage(
                    vp_stage=i, vp_size=vp_size
                )
                this_model = model_provider_func(
                    pre_process=pre_process,
                    post_process=post_process,
                    vp_stage=i,
                    config=config,
                    pg_collection=pg_collection,
                )
                this_model.model_type = model_type
                this_model.vp_stage = i
                model.append(this_model)
        else:
            pre_process = is_pp_first_stage(pg_collection.pp)
            post_process = is_pp_last_stage(pg_collection.pp)
            model = model_provider_func(
                pre_process=pre_process,
                post_process=post_process,
                config=config,
                pg_collection=model_pg_collection,
            )
            model.model_type = model_type
        return model

    if config.init_model_with_meta_device:
        with torch.device('meta'):
            model = build_model()
    else:
        model = build_model()

    if not isinstance(model, list):
        model = [model]

    # For rare operations like post-training logits saving
    if args.freeze_all_layers:
        _freeze_all_model_chunks(model)
    elif config.freeze_base_model_for_mtp:
        _freeze_base_model_for_mtp(model)

    # Set tensor model parallel attributes if not set.
    # Only parameters that are already tensor model parallel have these
    # attributes set for them. We should make sure the default attributes
    # are set for all params so the optimizer can use them.
    for model_module in model:
        for param in model_module.parameters():
            tensor_parallel.set_defaults_if_not_set_tensor_model_parallel_attributes(param)

    # Print number of parameters.
    num_parameters = sum(
        [sum([p.nelement() for p in model_module.parameters()]) for model_module in model]
    )
    if get_pg_rank(pg_collection.dp) == 0 and get_pg_rank(pg_collection.cp) == 0:
        print(
            ' > number of parameters on (tensor, gtp_weight_remat, pipeline) '
            'model parallel rank ({}, {}, {}): {}'.format(
                get_pg_rank(pg_collection.tp),
                get_pg_rank(pg_collection.gtp_remat),
                get_pg_rank(pg_collection.pp),
                num_parameters,
            ),
            flush=True,
        )
        from megatron.training.models.dist_utils import logical_num_params_message

        logical_message = logical_num_params_message(model, model_pg_collection)
        if logical_message is not None:
            print(logical_message, flush=True)

    # GPU allocation.
    # For FSDP2, we don't allocate GPU memory here. We allocate GPU memory
    # in the fully_shard function of FSDP2 instead.
    if (
        not (
            ddp_config is not None
            and isinstance(ddp_config, TorchFullyShardedDataParallelConfig)
            and config.use_cpu_initialization
        )
        and not config.init_model_with_meta_device
    ):
        for model_module in model:
            model_module.cuda(torch.cuda.current_device())

    # Fp16 conversion.
    if config.fp16 or config.bf16:
        config = get_model_config(model[0])
        model = [Float16Module(config, model_module) for model_module in model]

    # Materialize tensors on meta device (GPU allocation) if not using FSDP2 and not using Megatron FSDP.
    if config.init_model_with_meta_device and not (
        ddp_config is not None
        and (
            isinstance(ddp_config, TorchFullyShardedDataParallelConfig)
            or ddp_config.use_megatron_fsdp
        )
    ):
        model = [
            to_empty_if_meta_device(model_module, device=torch.device("cuda"))
            for model_module in model
        ]

    # Before TE2.x: The model_module.bfloat16()/model_module.half() above will call the inplace
    #               copy of TE's Float8Tensor, which will write an unwanted value (amax calculated
    #               from the current fp8 param) to its amax_history. The below function will correct
    #               the amax_history back.
    # After TE2.x: Below function is an empty function and does nothing.
    correct_amax_history_if_needed(model)

    if getattr(config, "loop_schedule", None) == "contiguous":
        from megatron.core.transformer.loop.core_replica import CorePipelineReplica

        if ddp_config is not None and (
            ddp_config.overlap_grad_reduce or ddp_config.overlap_param_gather
            or ddp_config.param_name_patterns_for_fp32_local_accumulation
        ):
            raise ValueError(
                "Contiguous tied PP requires synchronous DP gradient/parameter sync "
                "and a uniform local gradient dtype."
            )
        for chunk in model:
            decoder = get_attr_wrapped_model(chunk, "decoder")
            layers = decoder.loop_shared_core_layers
            decoder.loop_core_replica = (
                CorePipelineReplica(
                    layers, pg_collection.pp,
                    grad_reduce_in_fp32=bool(ddp_config and ddp_config.grad_reduce_in_fp32),
                ) if layers else None
            )

    if model_pg_collection is not pg_collection:
        from megatron.training.loop_param_store_setup import install_loop_param_store

        install_loop_param_store(model, args, pg_collection)

    if wrap_with_ddp:
        if isinstance(ddp_config, TorchFullyShardedDataParallelConfig):
            assert HAVE_FSDP2, "Torch FSDP2 requires torch>=2.4.0"
            DP = torch_FSDP
        elif ddp_config.use_megatron_fsdp:
            DP = FullyShardedDataParallel
        else:
            DP = DDP

        config = get_model_config(model[0])

        if not isinstance(ddp_config, TorchFullyShardedDataParallelConfig):
            # In the Megatron FSDP and DDP use path, we need to initialize the bucket size.
            ddp_config.resolve_bucket_size(
                num_parameters=num_parameters,
                data_parallel_size=get_pg_size(pg_collection.dp_cp),
            )

        # Compute per-chunk bucket sizes / disable_bucketing flags. Bucketing is
        # disabled for non-first chunks, when overlap_param_gather_with_optimizer_step
        # is on, or for non-zero pipeline-parallel ranks.
        pp_rank = get_pg_rank(pg_collection.pp)
        per_chunk_disable_bucketing = [
            (chunk_idx > 0) or cfg.optimizer.overlap_param_gather_with_optimizer_step
            for chunk_idx in range(len(model))
        ]
        per_chunk_bucket_sizes = [
            None if (disable or pp_rank > 0) else ddp_config.bucket_size
            for disable in per_chunk_disable_bucketing
        ]

        current_stream = torch.cuda.current_stream()
        if config.cuda_graph_impl == "full_iteration":
            # DDP initialization must use the full-iteration capture stream so its retained
            # AccumulateGrad nodes do not reference a different, non-capturing stream.
            ddp_stream = get_shared_capture_stream()
        elif config.cuda_graph_impl == "none":
            # Eager initialization is serialized with the current stream. A one-shot side stream
            # can leave cached blocks unavailable to later allocations on the current stream.
            ddp_stream = current_stream
        else:
            # Preserve a dedicated initialization stream for all other implementations.
            ddp_stream = torch.cuda.Stream()
        if ddp_stream is not current_stream:
            ddp_stream.wait_stream(current_stream)

        with torch.cuda.stream(ddp_stream):
            model = wrap_model_chunks_with_ddp(
                model,
                config,
                ddp_config,
                use_layer_wise_distributed_optimizer=cfg.optimizer.use_layer_wise_distributed_optimizer,
                DP=DP,
                pg_collection=pg_collection if ddp_config.use_megatron_fsdp else None,
                bucket_sizes=per_chunk_bucket_sizes,
                disable_bucketing_per_chunk=per_chunk_disable_bucketing,
            )
        # Ensure side-stream initialization completes before touching params on the current stream.
        if ddp_stream is not current_stream:
            current_stream.wait_stream(ddp_stream)

        # Broadcast params from data parallel src rank to other data parallel ranks.
        if cfg.rng.data_parallel_random_init:
            for model_module in model:
                model_module.broadcast_params()

    return model


def get_optimizer_param_scheduler(optimizer):
    """Build the learning rate scheduler."""
    cfg = get_run_config()
    args = get_args()

    if cfg.train.train_iters is None and cfg.train.train_samples is None:
        raise Exception('either train-iters or train-samples should be provided.')

    opt_param_scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=cfg.scheduler.lr_warmup_init,
        max_lr=cfg.optimizer.lr,
        min_lr=cfg.optimizer.min_lr,
        lr_warmup_steps=cfg.scheduler.lr_warmup_steps,
        lr_decay_steps=cfg.scheduler.lr_decay_steps,
        lr_decay_style=cfg.scheduler.lr_decay_style,
        start_wd=cfg.scheduler.start_weight_decay,
        end_wd=cfg.scheduler.end_weight_decay,
        wd_incr_steps=cfg.scheduler.wd_incr_steps,
        wd_incr_style=cfg.scheduler.weight_decay_incr_style,
        use_checkpoint_opt_param_scheduler=cfg.scheduler.use_checkpoint_opt_param_scheduler,
        override_opt_param_scheduler=cfg.scheduler.override_opt_param_scheduler,
        wsd_decay_steps=cfg.scheduler.wsd_decay_steps,
        lr_wsd_decay_style=cfg.scheduler.lr_wsd_decay_style,
        step_lr_rescale_schedule=cfg.scheduler.step_lr_rescale_schedule,
        step_lr_rescale_warmup_samples=cfg.scheduler.step_lr_rescale_warmup_samples,
    )

    return opt_param_scheduler


def _reduce_sum_across_data_parallel_group(
    stat: float | None, with_context_parallel: bool = False
) -> float | None:
    """Sum an optional scalar across the data-parallel group, optionally including CP."""
    value = 0.0 if stat is None else stat
    value = torch.tensor([value], dtype=torch.float32, device=torch.cuda.current_device())
    torch.distributed.all_reduce(
        value,
        op=torch.distributed.ReduceOp.SUM,
        group=mpu.get_data_parallel_group(with_context_parallel=with_context_parallel),
    )
    return None if value.item() == 0.0 else value.item()


def _build_loop_param_store_models(builder, cfg, args, pg_collection, wrap_with_ddp):
    """The config-container model build with the loop parameter store: the builder's chunks
    built with the gtp axes of the collection nulled and wrapped for mixed precision (no DDP),
    the store installed, then the DDP wrap over the full collection (the replicate group)."""
    from megatron.training.loop_param_store_setup import (
        install_loop_param_store,
        loop_model_pg_collection,
    )
    from megatron.training.models.dist_utils import _ddp_wrap

    if pg_collection is None:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    model = builder.build_distributed_models(
        pg_collection=loop_model_pg_collection(pg_collection),
        ddp_config=cfg.ddp,
        overlap_param_gather_with_optimizer_step=cfg.optimizer.overlap_param_gather_with_optimizer_step,
        use_megatron_fsdp=cfg.ddp.use_megatron_fsdp,
        use_torch_fsdp2=isinstance(cfg.ddp, TorchFullyShardedDataParallelConfig),
        wrap_with_ddp=False,
        data_parallel_random_init=cfg.rng.data_parallel_random_init,
        use_layer_wise_distributed_optimizer=cfg.optimizer.use_layer_wise_distributed_optimizer,
    )
    install_loop_param_store(model, args, pg_collection)
    if not wrap_with_ddp:
        return model
    return _ddp_wrap(
        model,
        cfg.rng.data_parallel_random_init,
        cfg.ddp,
        cfg.optimizer.overlap_param_gather_with_optimizer_step,
        use_megatron_fsdp=cfg.ddp.use_megatron_fsdp,
        use_torch_fsdp2=isinstance(cfg.ddp, TorchFullyShardedDataParallelConfig),
        pg_collection=pg_collection,
        use_layer_wise_distributed_optimizer=cfg.optimizer.use_layer_wise_distributed_optimizer,
    )


def _loads_loop_model_before_megatron_fsdp_wrap(args) -> bool:
    """A loop model on Megatron-FSDP with ``--load``: the checkpoint's weights are loaded into
    the built chunks before the Megatron-FSDP wrap (``_build_loop_megatron_fsdp_models``)."""
    return (
        getattr(args, "loop_architecture", "none") != "none"
        and bool(getattr(args, "use_megatron_fsdp", False))
        and args.load is not None
        and not args.moe_use_upcycling
    )


def _load_loop_model_before_megatron_fsdp_wrap(model, args, checkpointing_context=None):
    """Load a torch_dist checkpoint's weights into the built chunks of a loop model that trains
    on Megatron-FSDP, before the Megatron-FSDP wrap. Returns ``load_checkpoint``'s (iteration,
    floating-point operations so far).

    Megatron-FSDP saves and loads ``fsdp_dtensor`` checkpoints (``--ckpt-format fsdp_dtensor`` is
    required with it), whose model state is the wrapper's sharded parameters; a torch_dist
    checkpoint cannot be loaded into the wrapped model. The loop's Megatron-FSDP rules admit a
    model-only load (``--finetune --no-load-optim``, ``guards.FSDP_CHECKPOINTING``), so the weights
    are loaded here into the chunks as built and wrapped for mixed precision, through
    ``load_checkpoint``'s torch_dist path with the run's checkpoint policy and an explicit
    ``ckpt_format="torch_dist"`` for the call: the sharded state dict, ``--dist-ckpt-strictness``, the
    sharding-integrity validation and the log lines of a DDP run's load. The Megatron-FSDP wrap
    then copies the loaded weights into its buffers, its fp32 main weights from the loaded bf16
    weights (what ``reload_model_params`` gives the distributed optimizer after a model-only
    load; under Megatron-FSDP that call is a no-op). Training's own load after the wrap is
    skipped (``setup_model_and_optimizer``).
    """
    # pylint: disable=import-outside-toplevel
    from megatron.training.checkpointing import CheckpointType, _load_base_checkpoint

    _, checkpoint_name, _, ckpt_type = _load_base_checkpoint(args.load, args, rank0=True)
    if ckpt_type not in (None, CheckpointType.GLOBAL):
        raise RuntimeError(
            f"A loop model on Megatron-FSDP loads model weights from a torch_dist checkpoint "
            f"only (before the Megatron-FSDP wrap); {checkpoint_name} is {ckpt_type}"
        )
    print_rank_0(
        " > loop model on Megatron-FSDP: loading the model weights of a torch_dist "
        "checkpoint before the Megatron-FSDP wrap"
    )
    pgc = getattr(unwrap_model(model)[0], "pg_collection", None)
    return load_checkpoint(
        model,
        None,
        None,
        checkpointing_context=checkpointing_context,
        restore_training_state=True,
        record_finetune=True,
        ckpt_format="torch_dist",
        tp_group=pgc.tp if pgc is not None else None,
        pp_group=pgc.pp if pgc is not None else None,
        dp_cp_group=getattr(pgc, "dp_cp_gtp_remat", None),
        dp_group=pgc.dp if pgc is not None else None,
        expt_dp_group=pgc.expt_dp if pgc is not None else None,
        rng_state_key_prefix=getattr(unwrap_model(model)[0], "rng_state_key_prefix", ""),
    )


def _build_loop_megatron_fsdp_models(
    builder, cfg, args, pg_collection, wrap_with_ddp, checkpointing_context
):
    """The config-container model build of a loop model on Megatron-FSDP with ``--load``: the
    builder's chunks built and wrapped for mixed precision (no data-parallel wrapper), the
    checkpoint's weights loaded into them (``_load_loop_model_before_megatron_fsdp_wrap``), then
    the Megatron-FSDP wrap. Returns the chunks and the load's (iteration, floating-point
    operations so far)."""
    from megatron.training.models.dist_utils import _ddp_wrap

    if pg_collection is None:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    model = builder.build_distributed_models(
        pg_collection=pg_collection,
        ddp_config=cfg.ddp,
        overlap_param_gather_with_optimizer_step=cfg.optimizer.overlap_param_gather_with_optimizer_step,
        use_megatron_fsdp=cfg.ddp.use_megatron_fsdp,
        use_torch_fsdp2=isinstance(cfg.ddp, TorchFullyShardedDataParallelConfig),
        wrap_with_ddp=False,
        data_parallel_random_init=cfg.rng.data_parallel_random_init,
        use_layer_wise_distributed_optimizer=cfg.optimizer.use_layer_wise_distributed_optimizer,
    )
    loaded = _load_loop_model_before_megatron_fsdp_wrap(model, args, checkpointing_context)
    if wrap_with_ddp:
        model = _ddp_wrap(
            model,
            cfg.rng.data_parallel_random_init,
            cfg.ddp,
            cfg.optimizer.overlap_param_gather_with_optimizer_step,
            use_megatron_fsdp=cfg.ddp.use_megatron_fsdp,
            use_torch_fsdp2=isinstance(cfg.ddp, TorchFullyShardedDataParallelConfig),
            pg_collection=pg_collection,
            use_layer_wise_distributed_optimizer=cfg.optimizer.use_layer_wise_distributed_optimizer,
        )
    return model, loaded


def loop_optimizer_param_group_lines(model, config, config_overrides):
    """The optimizer's parameter groups of ``model`` (chunks) as log lines: per group its
    weight-decay and LR multipliers, the expert flag, the numbers of parameters and elements,
    a digest of the member names and the names themselves, wrapper prefixes (``module.``)
    stripped, so runs under different data-parallel wrappers (DDP, Megatron-FSDP) can be diffed
    (the DSv4 Flash loop experiment's G2 checks the optimizer's parameter-group membership).

    The groups are recomputed by the optimizer's own grouping (``_get_param_groups`` over every
    chunk, ``config_overrides`` as given to ``get_megatron_optimizer``; None: its standard
    overrides), which gathers the group keys over the default process group: every rank calls
    this. Element counts are global for Megatron-FSDP's sharded (DTensor) parameters.
    """
    # pylint: disable=import-outside-toplevel
    import hashlib
    import re

    from megatron.core.optimizer import _get_param_groups, get_standard_config_overrides

    if config_overrides is None:
        config_overrides = get_standard_config_overrides(config)
    groups = _get_param_groups(model, config, config_overrides)
    names = {}
    for chunk in model:
        for name, param in chunk.named_parameters():
            names.setdefault(id(param), re.sub(r"^(module\.)+", "", name))
    lines = []
    for index, group in enumerate(groups):
        members = sorted(names[id(param)] for param in group["params"])
        digest = hashlib.sha256("\n".join(members).encode()).hexdigest()[:16]
        lines.append(
            f" > optimizer parameter group {index}: wd_mult {group['wd_mult']}, "
            f"lr_mult {group['lr_mult']}, is_expert_parallel {group['is_expert_parallel']}, "
            f"parameters {len(members)}, elements {sum(p.numel() for p in group['params'])}, "
            f"names sha256 {digest}"
        )
        lines.append(f" > optimizer parameter group {index} names: {' '.join(members)}")
    return lines


def _offload_optimizer_after_setup(optimizer, config):
    """Release selected optimizer storage after load when model parameters are ready."""
    if (
        optimizer is None
        or not config.chunked_optimizer_state_offload
        or config.optimizer_state_offload_fraction == 0
        or config.overlap_param_gather
        or optimizer.optimizer_state_offload_requires_pre_forward_param_sync()
    ):
        return
    optimizer.offload_optimizer_state_for_forward()
    # The copies run on a D2H stream. Release the completed allocator blocks
    # before startup collectives ask CUDA for their communicator buffers.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def setup_model_and_optimizer(
    model_type,
    model_provider_func=None,
    checkpointing_context=None,
    *,
    cfg_container: PretrainConfigContainer | None = None,
    pg_collection: ProcessGroupCollection | MultiModuleProcessGroupCollection | None = None,
    run_train_loop_without_updates: bool = False,
):
    """Setup model and optimizer."""
    # Temporary args/config duplication during the training-loop refactor:
    # migrated settings use cfg_container; remaining settings still use legacy args.
    cfg = cfg_container if cfg_container is not None else get_run_config()
    args = get_args()
    train_state = get_train_state()
    timers = get_timers()
    one_logger = get_one_logger()

    build_optimizer = not cfg.validation.skip_train and not (
        run_train_loop_without_updates and not cfg.checkpoint.load_optim
    )
    wrap_with_ddp = build_optimizer

    if has_nvidia_modelopt:
        maybe_enable_modelopt(args, checkpoint=cfg.checkpoint)

    # A typed model config owns inputs without replacing an explicit application callback.
    use_model_builder = (
        model_provider_func is None and cfg_container is not None and isinstance(cfg.model, ModelConfig)
    )

    # A loop model on Megatron-FSDP loads its weights before the wrap (the load's iteration and
    # floating-point operations, set by _build_model_wrapper); training's load below is skipped.
    loaded_before_wrap = []

    def _build_model_wrapper(wrap_with_ddp: bool, transformer_config=None):
        if use_model_builder:
            from megatron.training.utils import start_memory_history_recording

            start_memory_history_recording(cfg_container.profiling)

            model_config = cfg.model
            builder_cls = model_config.get_builder_cls()
            builder = builder_cls(model_config)

            # Inject selective/all-layer freezing before wrapping so DDP/FSDP only allocates
            # gradient storage for parameters that remain trainable (matching get_model behavior).
            _add_model_freeze_pre_wrap_hook(
                model_config,
                freeze_all_layers=args.freeze_all_layers,
                freeze_base_model_for_mtp=cfg.model.transformer.freeze_base_model_for_mtp,
            )

            if getattr(args, "loop_param_store_shard_size", 1) > 1:
                return _build_loop_param_store_models(
                    builder, cfg, args, pg_collection, wrap_with_ddp
                )

            if _loads_loop_model_before_megatron_fsdp_wrap(args):
                model, loaded = _build_loop_megatron_fsdp_models(
                    builder, cfg, args, pg_collection, wrap_with_ddp, checkpointing_context
                )
                loaded_before_wrap.append(loaded)
                return model

            return builder.build_distributed_models(
                pg_collection=pg_collection,
                ddp_config=cfg.ddp,
                overlap_param_gather_with_optimizer_step=cfg.optimizer.overlap_param_gather_with_optimizer_step,
                use_megatron_fsdp=cfg.ddp.use_megatron_fsdp,
                use_torch_fsdp2=isinstance(cfg.ddp, TorchFullyShardedDataParallelConfig),
                wrap_with_ddp=wrap_with_ddp,
                data_parallel_random_init=cfg.rng.data_parallel_random_init,
                use_layer_wise_distributed_optimizer=cfg.optimizer.use_layer_wise_distributed_optimizer,
            )
        else:
            assert (
                model_provider_func is not None
            ), "Must provide a model config via config_container or a model_provider_func."
            if _loads_loop_model_before_megatron_fsdp_wrap(args):
                raise NotImplementedError(
                    "A loop model on Megatron-FSDP loads a checkpoint only on the config-container "
                    "build path (its weights are loaded before the Megatron-FSDP wrap)"
                )
            return get_model(
                model_provider_func,
                model_type,
                wrap_with_ddp=wrap_with_ddp,
                pg_collection=pg_collection,
                config=transformer_config if transformer_config is not None else cfg.model.transformer,
                ddp_config=cfg.ddp,
            )

    # Configure GTP weight-remat padding/loss reduction before model construction (pad
    # alignment governs how dim-0 shards are built). Placed here (not in get_model) so it
    # also covers the config-container builder path, which does not call get_model.
    if is_gtp_remat_active(cfg.model.transformer):
        from megatron.core.process_groups_config import resolve_gtp_remat_group
        from megatron.core.tensor_parallel.gtp_api import (
            configure_gtp_remat_from_recipe,
            register_gtp_symm_pool,
        )

        configure_gtp_remat_from_recipe(
            fp4=cfg.model.transformer.fp4 is not None,
            fp8_recipe=cfg.model.transformer.fp8_recipe,
            fp8=cfg.model.transformer.fp8 is not None,
            calculate_per_token_loss=cfg.model.transformer.calculate_per_token_loss,
            reduce_scatter_with_fp32_accumulation=cfg.ddp.gtp_remat_reduce_scatter_with_fp32_accumulation,
        )

        if cfg.model.transformer.gtp_remat_nccl_ub:
            register_gtp_symm_pool(
                resolve_gtp_remat_group(pg_collection, is_expert=False),
                collectives=cfg.model.transformer.gtp_remat_nccl_ub,
            )
        if cfg.model.transformer.gtp_expert_remat_nccl_ub:
            register_gtp_symm_pool(
                resolve_gtp_remat_group(pg_collection, is_expert=True),
                collectives=cfg.model.transformer.gtp_expert_remat_nccl_ub,
            )

    model = _build_model_wrapper(wrap_with_ddp)
    unwrapped_model = unwrap_model(model)

    # Loop parameter store: its residency modes (explicit or auto) before the planner's report
    # reads them; under --loop-planner apply the planner sets them instead.
    if getattr(args, "loop_param_store_shard_size", 1) > 1:
        from megatron.training.loop_param_store_setup import configure_loop_param_store

        configure_loop_param_store(args, model)

    # RSBF loop planner: plans (and in apply mode sets) the item form, stride, waves, D42 and
    # Adam to Grace on the built model's config and args, before the optimizer config is read
    # (with the store also its dense layout and the moves E / M).
    if getattr(args, "loop_planner", "off") != "off":
        from megatron.training.loop_rsbf_planning import plan_loop_rsbf

        plan = plan_loop_rsbf(args, model, apply=args.loop_planner == "apply")
        if args.loop_planner == "apply" and plan is not None and plan.optimizer_offload:
            cfg.optimizer.optimizer_cpu_offload = args.optimizer_cpu_offload
            cfg.optimizer.optimizer_offload_fraction = args.optimizer_offload_fraction

    # Hybrid loop checkpoints: every parameter and persistent buffer has a sharded entry, checked
    # here so a chained job fails at setup, not at its first save (a no-op for other models).
    if (getattr(args, "save", None) or getattr(args, "load", None)) and getattr(
        args, "ckpt_format", None
    ) == "torch_dist":
        from megatron.training.loop_checkpoint import check_loop_sharded_state_dict

        check_loop_sharded_state_dict(model, when="setup")

    # Hybrid loop models: the unique-parameter census (every chunk of every pipeline rank counted
    # once; a pipeline all-reduce on every rank), printed by rank 0 (a no-op for other models).
    if getattr(args, "loop_schedule", "standard") == "ring":
        from megatron.training.loop_ring_report import log_loop_param_census

        log_loop_param_census(model, args)

    # Register default GTP prefetch chains and finalize capture scopes after DDP wrap, before the
    # first forward. Placed here (not in get_model) so it also covers the config-container
    # builder path.
    if is_gtp_remat_active(cfg.model.transformer):
        from megatron.core.tensor_parallel.gtp_api import (
            classify_gtp_remat_chains,
            move_gtp_weights_to_symm_pool,
        )

        move_gtp_weights_to_symm_pool(model)
        classify_gtp_remat_chains(
            model,
            cuda_graph_modules=cfg.model.transformer.cuda_graph_modules,
            moe_shared_expert_overlap=cfg.model.transformer.moe_shared_expert_overlap,
            cuda_graph_impl=cfg.model.transformer.cuda_graph_impl,
        )

    if args.logits_save_dir is not None and mpu.is_pipeline_last_stage():
        from megatron.training.distillation import LogitsSaverHooks

        logits_saver = LogitsSaverHooks(
            save_dir=args.logits_save_dir,
            k=args.logits_save_top_k,
            p=args.logits_save_top_p,
            min_k=args.logits_save_top_p_min_k,
            save_dtype=args.logits_save_dtype,
        )
        logits_saver.attach_hooks(unwrapped_model[-1])

    if args.logits_load_dir is not None and mpu.is_pipeline_last_stage():
        from megatron.training.distillation import StudentLogitsCapture

        student_logits_capture = StudentLogitsCapture()
        student_logits_capture.attach_hooks(unwrapped_model[-1])

    one_logger and one_logger.log_metrics(
        {"app_build_optimzer_start_time": one_logger_utils.get_timestamp_in_ms()}
    )
    if not build_optimizer:
        optimizer, opt_param_scheduler = None, None
    else:
        optim_cfg = cfg.optimizer
        optim_cfg_overrides = get_standard_config_overrides(optim_cfg)
        optim_cfg.timers = timers
        if cfg.model.transformer.use_mup:
            model_config_source = (
                unwrapped_model[0] if isinstance(unwrapped_model, list) else unwrapped_model
            )
            model_config = get_model_config(model_config_source)
            mup_overrides = get_mup_config_overrides(
                config=optim_cfg,
                mup_width_mult=model_config.mup_width_mult,
                optimizer_type=optim_cfg.optimizer,
            )
            if mup_overrides:
                optim_cfg_overrides = {**(optim_cfg_overrides or {}), **mup_overrides}

        optimizer = get_megatron_optimizer(
            optim_cfg,
            model,
            config_overrides=optim_cfg_overrides,
            use_gloo_process_groups=cfg.dist.use_gloo_process_groups,
            dump_param_to_param_group_map=args.dump_param_to_param_group_map,
        )
        opt_param_scheduler = get_optimizer_param_scheduler(optimizer)
        if getattr(args, "loop_architecture", "none") != "none":
            # Loop models: the optimizer's parameter groups, comparable across wrappers.
            for line in loop_optimizer_param_group_lines(model, optim_cfg, optim_cfg_overrides):
                print_rank_0(line)

    one_logger and one_logger.log_metrics(
        {"app_build_optimzer_finish_time": one_logger_utils.get_timestamp_in_ms()}
    )
    # Memory at the setup boundaries. The in-loop report_memory() calls only fire once an
    # iteration has completed, so a run that dies during startup (e.g., an OOM while loading
    # a checkpoint into a grid that fits fine from scratch) otherwise leaves no memory trace.
    setup_dp_group = _get_memory_report_dp_group(_get_model_pg_collection(model[0]))
    report_memory("(after model and optimizer build)", process_group=setup_dp_group)

    if args.moe_use_upcycling:
        torch.distributed.barrier()
        assert not checkpoint_exists(cfg.checkpoint.save), (
            "The upcycling destination directory already exists. "
            "Please check if --moe-use-upcycling is mistakenly enabled. "
            "Upcycling should only be set for the first run when converting the dense model. "
            "All subsequent runs should remove this flag. "
        )
        # before changing moe related global args, save them in local variables
        num_experts = args.num_experts
        expert_model_parallel_size = args.expert_model_parallel_size
        moe_ffn_hidden_size = args.ffn_hidden_size

        # set dense model related args in to global args before getting dense model
        args.num_experts = None
        args.expert_model_parallel_size = 1
        args.ffn_hidden_size = moe_ffn_hidden_size * args.moe_upcycling_granularity

        # get dense model
        dense_transformer_config = None
        if not use_model_builder:
            # Preserve callback upcycling without mutating the live MoE config.
            # Native-builder upcycling and its legacy policy remain a separate follow-up.
            dense_transformer_config = copy.deepcopy(cfg.model.transformer)
            dense_transformer_config.num_moe_experts = None
            dense_transformer_config.expert_model_parallel_size = 1
            dense_transformer_config.ffn_hidden_size *= args.moe_upcycling_granularity
        dense_model_for_upcycling = _build_model_wrapper(
            wrap_with_ddp=True, transformer_config=dense_transformer_config
        )

        # recover moe upcycling related args in global args before executing upcycling
        args.num_experts = num_experts
        args.expert_model_parallel_size = expert_model_parallel_size
        args.ffn_hidden_size = moe_ffn_hidden_size

        # execute upcycling
        _, train_state.num_floating_point_operations_so_far = (
            upcycling_utils.load_and_upcycle_model(
                load_checkpoint,
                unwrapped_model,
                dense_model_for_upcycling,
                load_kwargs={
                    'model': dense_model_for_upcycling,
                    'optimizer': None,
                    'opt_param_scheduler': None,
                    'restore_training_state': True,
                },
            )
        )
        train_state.iteration = 1
        train_state.resume_iteration = 1
        train_state.resume_num_floating_point_operations = (
            train_state.num_floating_point_operations_so_far
        )
        update_num_microbatches(consumed_samples=train_state.consumed_train_samples, verbose=True)
        save_checkpoint(
            train_state.iteration,
            model,
            None,
            None,
            train_state.num_floating_point_operations_so_far,
        )
        torch.distributed.barrier()
        del dense_model_for_upcycling
        if (cfg.model.transformer.fp16 or cfg.model.transformer.bf16) and optimizer is not None:
            optimizer.reload_model_params()
        print_rank_0(f'Upcycled checkpoint saved to {cfg.checkpoint.save}')

    if loaded_before_wrap:
        # A loop model on Megatron-FSDP: its weights were loaded before the wrap
        # (_load_loop_model_before_megatron_fsdp_wrap, model only); no second load.
        train_state.iteration, train_state.num_floating_point_operations_so_far = (
            loaded_before_wrap[0]
        )
        train_state.resume_iteration = train_state.iteration
        train_state.resume_num_floating_point_operations = (
            train_state.num_floating_point_operations_so_far
        )
        update_num_microbatches(consumed_samples=train_state.consumed_train_samples, verbose=True)
    elif (
        cfg.checkpoint.load is not None or cfg.checkpoint.pretrained_checkpoint is not None
    ) and not args.moe_use_upcycling:
        one_logger and one_logger.log_metrics(
            {'load_checkpoint_start_time': one_logger_utils.get_timestamp_in_ms()}
        )
        timers('load-checkpoint', log_level=0).start(barrier=True)
        with _otel_managed_span(
            'load_checkpoint', 'megatron.checkpoint.load', is_goodput_span=True
        ):

            ckpt_pgc = getattr(unwrapped_model[0], "pg_collection", None)
            train_state.iteration, train_state.num_floating_point_operations_so_far = (
                load_checkpoint(
                    model,
                    optimizer,
                    opt_param_scheduler,
                    checkpointing_context=checkpointing_context,
                    restore_training_state=True,
                    record_finetune=True,
                    skip_load_to_model_and_opt=HAVE_FSDP2
                    and isinstance(cfg.ddp, TorchFullyShardedDataParallelConfig)
                    and cfg.checkpoint.ckpt_format == "torch_dist",
                    tp_group=ckpt_pgc.tp if ckpt_pgc is not None else None,
                    pp_group=ckpt_pgc.pp if ckpt_pgc is not None else None,
                    # Replica_id must match the save path (see save_checkpoint_and_time): use the
                    # gtp_remat-inclusive group, not replicate dp_cp, or gtp_remat peers collide.
                    dp_cp_group=getattr(ckpt_pgc, "dp_cp_gtp_remat", None),
                    dp_group=ckpt_pgc.dp if ckpt_pgc is not None else None,
                    expt_dp_group=ckpt_pgc.expt_dp if ckpt_pgc is not None else None,
                    rng_state_key_prefix=getattr(unwrapped_model[0], "rng_state_key_prefix", ""),
                )
            )
            train_state.resume_iteration = train_state.iteration
            train_state.resume_num_floating_point_operations = (
                train_state.num_floating_point_operations_so_far
            )
            # Checkpoint loading restores progress; training owns the runtime calculator.
            update_num_microbatches(
                consumed_samples=train_state.consumed_train_samples, verbose=True
            )
        # Barrier + min/max all-reduce right after the load. Unlike the checkpoint
        # SAVE (ragged writers -> cross-rank skew at timers.log), the fully-parallel
        # LOAD is uniform across ranks (~ms spread), so no meaningful skew
        # serializes here -- left unspanned; megatron.checkpoint.load covers the
        # (uniform) restart cost.
        timers('load-checkpoint').stop(barrier=True)
        timers.log(['load-checkpoint'])
        one_logger and one_logger.log_metrics(
            {
                'load_checkpoint_finish_time': one_logger_utils.get_timestamp_in_ms(),
                'load_checkpoint_time': timers('load-checkpoint').active_time(),
            }
        )
    else:
        train_state.iteration = 0
        train_state.resume_iteration = 0
        train_state.num_floating_point_operations_so_far = 0
        train_state.resume_num_floating_point_operations = 0.0
    # Paired with the report after the model/optimizer build: the delta is what loading the
    # checkpoint cost. On the from-scratch path, iteration is 0 and this is the baseline.
    report_memory(
        f"(after checkpoint load, iteration {train_state.iteration})", process_group=setup_dp_group
    )
    # Clear temporary allocations created by load_checkpoint. Run this here to allow for
    # re-claim from objects created within the scope of load_checkpoint.
    torch.cuda.empty_cache()
    report_memory(
        f"(after empty_cache after checkpoint load, iteration {train_state.iteration})",
        process_group=setup_dp_group,
    )

    # [ModelOpt]: Load the teacher checkpoint for ModelOpt distillation if applicable.
    # Import locally to prevent circular import: megatron.post_training.checkpointing
    # imports `get_args` from megatron.training at module scope.
    if has_nvidia_modelopt:
        from megatron.post_training.checkpointing import load_kd_teacher_checkpoint

        load_kd_teacher_checkpoint(model)

    # Validate that the world size can accommodate the current batch size.
    # This catches the case where GPUs were scaled up mid-training but the
    # current position in the batch size schedule yields a batch size that
    # is too small for the number of data-parallel replicas.
    num_microbatches = get_num_microbatches()
    current_global_batch_size = get_current_global_batch_size()
    data_parallel_size = (
        mpu.get_data_parallel_world_size()
        if mpu.model_parallel_is_initialized()
        else cfg.get_batch_parallel_size()
    )
    assert num_microbatches is not None and num_microbatches >= 1, (
        f'current global batch size ({current_global_batch_size}) is too small for '
        f'micro_batch_size ({cfg.train.micro_batch_size}) * data_parallel_size ({data_parallel_size}) = '
        f'{cfg.train.micro_batch_size * data_parallel_size}. The world size cannot accommodate the '
        f'batch size. This can happen when resuming with more GPUs than the current batch size '
        f'schedule entry supports.'
    )

    # get model without FP16 and/or DDP wrappers
    if (
        train_state.iteration == 0
        and len(unwrapped_model) == 1
        and hasattr(unwrapped_model[0], 'init_state_dict_from_bert')
    ):
        print_rank_0("Initializing ICT from pretrained BERT model")
        unwrapped_model[0].init_state_dict_from_bert()
        if cfg.model.transformer.fp16:
            optimizer.reload_model_params()

    # Convert checkpoint format: one save under the target format and directory, passed to this
    # save only; the registered section and the arguments are left as they are.
    if cfg.checkpoint.ckpt_convert_format is not None:
        converted_format = cfg.checkpoint.ckpt_convert_format
        save_checkpoint(
            train_state.iteration,
            model,
            optimizer,
            opt_param_scheduler,
            train_state.num_floating_point_operations_so_far,
            preprocess_common_state_dict_fn=preprocess_common_state_dict,
            save=os.path.join(cfg.checkpoint.ckpt_convert_save, converted_format),
            ckpt_format=converted_format,
            verify_integrity=cfg.checkpoint.verify_integrity and converted_format == "torch_dist",
        )

        print_rank_0(
            "> converted checkpoint: %s -> %s." % (cfg.checkpoint.ckpt_format, converted_format)
        )
        torch.distributed.barrier()
        exit()

    _offload_optimizer_after_setup(optimizer, cfg.optimizer)

    # Match training_log's activation gate so every enabled writer is reduced and cleared once
    # per step. Establish its PP-agreed capacity before the first forward/capture.
    if (getattr(args, "dsa_indexer_loss_coeff", None) or 0.0) > 0:
        initialize_dsa_metric_tracker(unwrapped_model, pg_collection)

    # --loop-param-checksums: the loaded (or initial) weights of a hybrid loop model, one line per
    # tensor keyed by its PP = 1 name, and with an optimizer every parameter's optimizer group
    # (collectives on every rank; printed by rank 0).
    if getattr(args, "loop_param_checksums", False):
        from megatron.training.loop_ring_report import (
            log_loop_optimizer_groups,
            log_loop_param_checksums,
        )

        log_loop_param_checksums(model)
        log_loop_optimizer_groups(model, optimizer)

    return model, optimizer, opt_param_scheduler


def dummy_train_step(data_iterator):
    """Single dummy training step."""
    cfg = get_run_config()
    args = get_args()
    tp_rank = mpu.get_tensor_model_parallel_rank()
    has_cu_seqlens = getattr(args, 'sft', False) or getattr(
        args, 'dataloader_inter_document_masking', False
    )
    dynamic_cp = cfg.model.transformer.dynamic_context_parallel

    BATCH_KEYS = [
        "tokens",
        "labels",
        "loss_mask",
        "position_ids",
        "attention_mask",
        "cu_seqlens",
        "cu_seqlens_padded",
        "max_seqlen",
        "local_cp_size",
        "dynamic_cp_group",
    ]

    num_microbatches = get_num_microbatches()
    rerun_state_machine = get_rerun_state_machine()
    while rerun_state_machine.should_run_forward_backward(data_iterator):
        for _ in range(num_microbatches):
            # Re-use methods used in get_batch() from pretrain_{gpt, mamba}.py.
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
                dynamic_cp=dynamic_cp,
                create_attention_mask_in_dataloader=args.create_attention_mask_in_dataloader,
                cp_size=cfg.model.transformer.context_parallel_size,
                tp_rank=tp_rank,
                micro_batch_size=cfg.train.micro_batch_size,
                seq_length=args.seq_length,
                mtp_on_this_rank=False,
                pipeline_model_parallel_size=cfg.model.transformer.pipeline_model_parallel_size,
                is_pipeline_first_stage=mpu.is_pipeline_first_stage(),
                is_pipeline_last_stage=mpu.is_pipeline_last_stage(),
            )
            batch = get_batch_on_this_cp_rank(
                batch,
                dynamic_cp=dynamic_cp,
                cp_group=get_context_parallel_group(),
                dynamic_cp_group_func=get_dynamic_data_context_parallel_groups,
            )


def _pop_samples_seen(losses_reduced):
    """Remove and sum per-microbatch sample-count metadata from reduced losses."""
    samples_seen = [loss.pop("_samples_seen") for loss in losses_reduced if "_samples_seen" in loss]
    if not samples_seen:
        return None
    if len(samples_seen) != len(losses_reduced):
        raise ValueError("_samples_seen must be reported by every microbatch or none of them")

    total = sum(samples_seen)
    if isinstance(total, torch.Tensor) and total.numel() != 1:
        raise ValueError("_samples_seen must be a scalar")
    return total


def _get_samples_seen_in_iteration(losses_reduced, args, pg_collection):
    """Return the global sample count and synchronize it across pipeline stages."""
    cfg = get_run_config()
    local_samples_seen = _pop_samples_seen(losses_reduced)
    is_last_stage = is_pp_last_stage(pg_collection.pp)

    if is_last_stage and local_samples_seen is not None:
        samples_seen = torch.as_tensor(local_samples_seen).detach().to(dtype=torch.int64).view(1)
        torch.distributed.all_reduce(
            samples_seen,
            op=torch.distributed.ReduceOp.SUM,
            group=mpu.get_data_parallel_group(with_context_parallel=False),
        )
    else:
        samples_seen = torch.tensor([-1], dtype=torch.int64, device=torch.cuda.current_device())

    if get_pg_size(pg_collection.pp) > 1:
        torch.distributed.broadcast(
            samples_seen, src=get_pp_last_rank(pg_collection.pp), group=pg_collection.pp
        )

    samples_seen_value = samples_seen.item()
    if samples_seen_value >= 0:
        return int(samples_seen_value)
    return get_num_microbatches() * cfg.train.micro_batch_size * cfg.get_batch_parallel_size()


def _get_optimizer_param_scheduler_increment(args, samples_seen_in_iteration):
    """Return the scheduler increment for the configured training horizon."""
    cfg = get_run_config()
    if cfg.train.train_iters and cfg.train.train_samples is None:
        # Keep iteration-based schedules tied to optimizer steps. The requested
        # global batch size may be rounded down when batch-size decrease is enabled.
        return get_current_running_global_batch_size()
    return samples_seen_in_iteration


def _get_memory_report_dp_group(
    pg_collection: ProcessGroupCollection | MultiModuleProcessGroupCollection | None,
):
    """Resolve the DP group that gates report_memory's rank-0 print.

    A MultiModuleProcessGroupCollection carries no axes of its own, so unwrap it to the
    language model's collection first, or, on a rank that owns only encoders, to that
    rank's own module. Mirrors the cross-entropy warmup resolution in pretrain().
    """
    if isinstance(pg_collection, MultiModuleProcessGroupCollection):
        pg_collection = (
            pg_collection.get_language_model_collection()
            if pg_collection.has_language_model()
            else next(iter(pg_collection))
        )
    return pg_collection.dp if pg_collection is not None else None


def _get_model_pg_collection(
    model_chunk,
) -> ProcessGroupCollection | MultiModuleProcessGroupCollection:
    """Return a model's process groups, falling back to the MPU compatibility collection."""
    while not hasattr(model_chunk, "pg_collection"):
        model_chunk = getattr(model_chunk, "module", None)
        if model_chunk is None:
            return ProcessGroupCollection.use_mpu_process_groups()

    pg_collection = model_chunk.pg_collection
    if pg_collection is None:
        return ProcessGroupCollection.use_mpu_process_groups()
    return pg_collection


def train_step(
    forward_step_func,
    data_iterator,
    model,
    optimizer,
    opt_param_scheduler,
    config,
    forward_backward_func,
    iteration=None,
    pg_collection: Optional[ProcessGroupCollection | MultiModuleProcessGroupCollection] = None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    tensor_metric_observer: _TensorMetricObserverCallback | None = None,
):
    """Single training step.

    pg_collection: optional carrier forwarded to the schedule for the cross-grid case; None
        preserves the default behavior. Reductions source per-rank groups from the model.
    p2p_communicator: optional communicator forwarded to the schedule for cross-grid P2P; None
        preserves the default behavior.
    tensor_metric_observer: optional callback invoked after backward and immediately before the
        optimizer step. The callback sees finalized but not necessarily unscaled gradients.
        Observers exposing `observe_forward_backward` also receive a context around the
        forward-backward execution for short-lived tensors.
    """
    cfg = get_run_config()
    args = get_args()
    timers = get_timers()
    num_microbatches = get_num_microbatches()

    optimizer_config = getattr(optimizer, 'config', None)
    chunked_optimizer_state_offload = bool(
        optimizer_config is not None
        and getattr(optimizer_config, 'chunked_optimizer_state_offload', False)
        and getattr(optimizer_config, 'optimizer_state_offload_fraction', 1.0) > 0.0
    )
    pre_forward_param_sync_before_master_offload = (
        chunked_optimizer_state_offload
        and optimizer.optimizer_state_offload_requires_pre_forward_param_sync()
    )
    delay_master_offload_for_param_buffer = (
        chunked_optimizer_state_offload
        and args.reuse_grad_buf_for_mxfp8_param_ag
        and args.overlap_param_gather
    )
    if chunked_optimizer_state_offload and args.cuda_graph_impl != 'full_iteration':
        # Prefetch masters and the first state chunk as late as possible so H2D overlaps
        # gradient finalization. Skip under full_iteration CUDA graphs so dynamic H2D staging
        # is never captured inside the forward-backward graph (optimizer.step() restores outside).
        finalize_model_grads_func = getattr(config, 'finalize_model_grads_func', None)
        if (
            getattr(
                finalize_model_grads_func,
                '_chunked_optimizer_state_offload_wrapped_optimizer',
                None,
            )
            is not optimizer
        ):
            base_finalize_model_grads_func = getattr(
                finalize_model_grads_func,
                '_chunked_optimizer_state_offload_base_finalize_model_grads_func',
                None,
            )
            if base_finalize_model_grads_func is None:
                base_finalize_model_grads_func = finalize_model_grads_func or finalize_model_grads

            def finalize_model_grads_with_state_reload(*fmg_args, **fmg_kwargs):
                if not getattr(optimizer_config, "optimizer_offload_expert_grad_buffers", False):
                    optimizer.prefetch_optimizer_state_for_gradient_finalization()
                return base_finalize_model_grads_func(*fmg_args, **fmg_kwargs)

            setattr(
                finalize_model_grads_with_state_reload,
                '_chunked_optimizer_state_offload_wrapped_optimizer',
                optimizer,
            )
            setattr(
                finalize_model_grads_with_state_reload,
                '_chunked_optimizer_state_offload_base_finalize_model_grads_func',
                base_finalize_model_grads_func,
            )
            config.finalize_model_grads_func = finalize_model_grads_with_state_reload

    # OTel: set up per-step sub-span support.
    _otel_step_tracer = None
    if _otel_sg_enabled('forward_backward') or _otel_sg_enabled('optimizer'):
        from nemo.lens.helpers import safe_set_span_attributes as _otel_set_attrs
        from nemo.lens.helpers import span_cm

        _otel_step_tracer = get_telemetry().tracer

    rerun_state_machine = get_rerun_state_machine()
    packed_data_iterator = None
    has_wrapped_data_iterator = False
    scheduled_num_microbatches = get_num_microbatches()
    rerun_data_iterator = data_iterator
    checkpoint = cfg.checkpoint
    save_params_in_this_iteration = (
        checkpoint.save_params_interval is not None
        and (iteration + 1) % checkpoint.save_params_interval == 0
    )
    save_activations_in_this_iteration = (
        checkpoint.save_activations_interval is not None
        and (iteration + 1) % checkpoint.save_activations_interval == 0
    )
    save_tpe_in_this_iteration = (
        checkpoint.save_tokens_per_expert_interval is not None
        and (iteration + 1) % checkpoint.save_tokens_per_expert_interval == 0
    )
    save_wgrads_in_this_iteration = (
        checkpoint.save_wgrads_interval is not None
        and (iteration + 1) % checkpoint.save_wgrads_interval == 0
    )
    save_dgrads_in_this_iteration = (
        checkpoint.save_dgrads_interval is not None
        and (iteration + 1) % checkpoint.save_dgrads_interval == 0
    )
    online_decoder = None
    if (getattr(args, "loop_exit_criterion", None) == "online"
            and args.loop_schedule == "standard"):
        from megatron.training.loop_checkpoint import loop_hybrid_model

        online_decoder = loop_hybrid_model(model).decoder
    while rerun_state_machine.should_run_forward_backward(rerun_data_iterator):
        # Sequence statistics are attempt-scoped: a retried forward/backward replaces, not
        # adds to, the statistics of the superseded attempt, and nothing accumulated outside
        # train_step (e.g. by evaluation forwards) reaches this iteration's consumer.
        reset_seqlen_stats_in_iteration()
        if online_decoder is not None:
            # Drop abandoned attempts before the rerun's first real microbatch.
            online_decoder.take_online_exit_records()
        # Start D2H before zeroing gradients. In the MXFP8 staging path, updated masters
        # remain readable until their delayed D2H after the main-param copy below.
        if chunked_optimizer_state_offload and not pre_forward_param_sync_before_master_offload:
            optimizer.offload_optimizer_state_for_forward(
                offload_master=not delay_master_offload_for_param_buffer
            )

        # Set grad to zero.
        for model_chunk in model:
            model_chunk.zero_grad_buffer()
            # If saving main_grads in this iteration, then all-reduce instead of reduce-scatter.
            model_chunk.force_all_reduce = save_wgrads_in_this_iteration
        optimizer.zero_grad()

        if pre_forward_param_sync_before_master_offload:
            # Compact LayerWise FP8 gather consumes fp32 masters. Finish the normally
            # overlapped gather after grad-buffer reset. If a sibling DistOpt still needs
            # MXFP8 staging, keep masters until that copy below completes.
            optimizer.ensure_master_weights_for_pre_forward_param_sync()
            optimizer.start_param_sync_for_bucket_group_subset(force_sync=True)
            optimizer.offload_optimizer_state_for_forward(
                offload_master=not delay_master_offload_for_param_buffer
            )

        if has_nvidia_modelopt and getattr(args, "modelopt_enabled", False):
            # Distillation shape-adjust reads parallel_state; only for modelopt-enabled runs.
            adjust_tensor_shapes_fn = get_tensor_shapes_adjust_fn_for_distillation(
                model,
                seq_length=args.seq_length,
                micro_batch_size=cfg.train.micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
            )
        else:
            adjust_tensor_shapes_fn = None

        # For the mxfp8_param with reuse_grad_buf_for_mxfp8_param_ag and dp_ag_overlap,
        # we need to call the _copy_main_params_to_param_buffer() after the grad buffer
        # is zeroed by zero_grad_buffer() because param and grad buffer are shared.
        #
        # However, we should skip this on the first iteration when forward_pre_hook is disabled,
        # because:
        # 1. The first iteration's params are already in param.data (from init or checkpoint).
        # 2. Without forward_pre_hook, finish_param_sync() won't be called to zero the grad buffer,
        #    so the main grads will be polluted by the main params.
        #
        # Exception: when a full-iteration CUDA graph has been captured, the all-gather
        # and subsequent param_data zero are baked into the graph and replay
        # unconditionally. We must populate param_data so the replayed AG gathers
        # correct weights, even when forward pre-hooks are disabled.
        # A model component's DDP config may differ from the global args. Check the
        # DistributedOptimizer config that owns the buffers and hooks; non-overlapped
        # optimizers stage during optimizer.step().
        optimizer_instances = getattr(optimizer, 'chained_optimizers', [optimizer])
        mxfp8_overlap_optimizers = [
            optim_instance
            for optim_instance in optimizer_instances
            if (
                isinstance(optim_instance, DistributedOptimizer)
                and optim_instance.ddp_config.reuse_grad_buf_for_mxfp8_param_ag
                and optim_instance.ddp_config.overlap_param_gather
            )
        ]
        if mxfp8_overlap_optimizers:
            # Check if forward_pre_hook is enabled by checking if hooks are registered.
            forward_pre_hook_enabled = len(model[0].remove_forward_pre_hook_handles) > 0
            full_cg_captured = FullCudaGraphWrapper.cuda_graph.get("training") is not None
            if forward_pre_hook_enabled or full_cg_captured:
                for optim_instance in mxfp8_overlap_optimizers:
                    optim_instance._copy_main_params_to_param_buffer()

        if getattr(config, 'sequence_packing_scheduler', None) is not None:
            # Dynamic-CP / sequence packing must happen after the rerun state machine has
            # observed the original RerunDataIterator. The scheduler returns another
            # RerunDataIterator containing the packed microbatches for this step.
            if not has_wrapped_data_iterator:
                (
                    packed_data_iterator,
                    num_microbatches,
                    seqlen_sum_this_global_batch,
                    seqlen_squared_sum_this_global_batch,
                ) = wrap_data_iterator(
                    data_iterator,
                    config,
                    get_num_microbatches(),
                    pg_collection=get_attr_wrapped_model(model[0], "pg_collection"),
                )
                has_wrapped_data_iterator = True
                rerun_data_iterator = packed_data_iterator
            forward_backward_data_iterator = packed_data_iterator
        else:
            num_microbatches = get_num_microbatches()
            seqlen_sum_this_global_batch = args.seq_length * cfg.train.global_batch_size
            seqlen_squared_sum_this_global_batch = args.seq_length**2 * cfg.train.global_batch_size
            forward_backward_data_iterator = data_iterator

        scheduled_num_microbatches = num_microbatches
        if getattr(config, "sequence_packing_scheduler", None) is not None:
            set_seqlen_stats_in_iteration(
                seqlen_sum_this_global_batch, seqlen_squared_sum_this_global_batch
            )

        # In the delayed MXFP8 path, optimizer state was offloaded above while masters
        # remained resident for main-param staging. Start master D2H after that copy.
        if delay_master_offload_for_param_buffer:
            optimizer.offload_optimizer_state_for_forward()

        # Forward pass.
        if save_activations_in_this_iteration:
            enable_activation_logging(model, checkpoint.save)
        if save_tpe_in_this_iteration:
            enable_tokens_per_expert_logging(model, checkpoint.save)
        if save_dgrads_in_this_iteration:
            enable_dgrad_logging(model, checkpoint.save)

        if getattr(config, "mtp_num_layers", None):
            # Writer objects only exist on the last rank, so use globally consistent
            # configuration flags to keep the acceptance collective branch rank-aligned.
            has_acceptance_consumer = bool(cfg.logger.tensorboard_dir or cfg.logger.wandb_project)
            MTPLossLoggingHelper.configure_acceptance_collection(enabled=has_acceptance_consumer)
        grad_context, forward_only = _forward_backward_grad_context(args)
        _fb_cm = (
            span_cm(
                "megatron.train.iteration.forward_backward",
                tracer=_otel_step_tracer,
                num_microbatches=scheduled_num_microbatches,
            )
            if _otel_sg_enabled('forward_backward') and _otel_step_tracer is not None
            else nullcontext()
        )
        tensor_metric_context = nullcontext()
        observe_forward_backward = getattr(
            tensor_metric_observer, "observe_forward_backward", None
        )
        if observe_forward_backward is not None:
            metric_pg_collection = _get_model_pg_collection(model[0])
            tensor_metric_context = observe_forward_backward(
                model=model,
                iteration=iteration,
                pg_collection=metric_pg_collection,
            )
        # MFSDP v2 chunks share one context. Keep reductions asynchronous until the
        # schedule's final wait, after all backward work including delayed wgrad.
        gradient_finalization_context = (
            model[0].module.context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER)
            if isinstance(model[0], FullyShardedDataParallelV2)
            else nullcontext()
        )
        with grad_context, tensor_metric_context, _fb_cm, gradient_finalization_context:
            losses_reduced = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=forward_backward_data_iterator,
                model=model,
                num_microbatches=scheduled_num_microbatches,
                seq_length=args.seq_length,
                micro_batch_size=cfg.train.micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
                forward_only=forward_only,
                adjust_tensor_shapes_fn=adjust_tensor_shapes_fn,
                force_all_reduce=save_wgrads_in_this_iteration,
                p2p_communicator=p2p_communicator,
                pg_collection=pg_collection,
            )
        if save_activations_in_this_iteration:
            save_activations(iteration + 1)
            disable_activation_logging()
        if save_tpe_in_this_iteration:
            save_tokens_per_expert(iteration + 1)
            disable_tokens_per_expert_logging()
        if save_dgrads_in_this_iteration:
            save_dgrads(iteration + 1)
            disable_dgrad_logging()

        # Advance the router tracer step if active.
        tracer = get_moe_router_tracer()
        if tracer is not None:
            tracer.advance_step(iteration)

        # Reset force_all_reduce field.
        for model_chunk in model:
            model_chunk.force_all_reduce = False

    def _save_state_dict(attr_name, label):
        # Collect state_dict of the given attribute for each parameter.
        state_dict = defaultdict(dict)
        for model_chunk_id, model_chunk in enumerate(model):
            model_chunk_name = f"model_chunk{model_chunk_id}"
            unwrapped_model_chunk = unwrap_model(model_chunk)
            for param_name, param in unwrapped_model_chunk.named_parameters():
                if getattr(param, attr_name, None) is not None:
                    tensor_on_cpu = getattr(param, attr_name).cpu()
                    state_dict[model_chunk_name][param_name] = tensor_on_cpu

        # iteration is 0-indexed, move to 1-indexed for checkpoint name and logging.
        save_grads(checkpoint.save, state_dict, iteration + 1, label)

    # Checkpoint wgrads with parameter names.
    if save_wgrads_in_this_iteration:
        _save_state_dict(attr_name="main_grad", label="wgrads")

    should_checkpoint, should_exit, exit_code = rerun_state_machine.should_checkpoint_and_exit()
    if should_exit:
        return (
            {},
            True,
            should_checkpoint,
            should_exit,
            exit_code,
            None,
            None,
            None,
            num_microbatches,
            seqlen_sum_this_global_batch,
            seqlen_squared_sum_this_global_batch,
            None,
            scheduled_num_microbatches,
        )

    # Empty unused memory.
    if cfg.train.empty_unused_memory_level >= 1:
        torch.cuda.empty_cache()

    # Vision gradients.
    if cfg.train.vision_pretraining_type == "dino":
        unwrapped_model = unwrap_model(model[0])
        unwrapped_model.cancel_gradients_last_layer(get_train_state().iteration)

    model_pg_collection = get_attr_wrapped_model(model[0], "pg_collection")
    if model_pg_collection is None:
        model_pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    samples_seen_in_iteration = _get_samples_seen_in_iteration(
        losses_reduced, args, model_pg_collection
    )

    if tensor_metric_observer is not None:
        metric_pg_collection = _get_model_pg_collection(model[0])
        tensor_metric_observer(
            model=model,
            optimizer=optimizer,
            iteration=iteration,
            pg_collection=metric_pg_collection,
        )

    # Update parameters.

    timers('optimizer', log_level=1).start(barrier=config.barrier_with_L1_time)
    _opt_cm = (
        span_cm("megatron.train.iteration.optimizer", tracer=_otel_step_tracer)
        if _otel_sg_enabled('optimizer') and _otel_step_tracer is not None
        else nullcontext()
    )
    with _opt_cm as _opt_span:
        update_window = nullcontext()
        if getattr(optimizer_config, "optimizer_offload_expert_grad_buffers", False):
            from megatron.core.optimizer.cpu_offloading.expert_grad_buffers import (
                expert_grad_buffer_window,
            )

            update_window = expert_grad_buffer_window(optimizer)
        with update_window:
            update_successful, grad_norm, num_zeros_in_grad = optimizer.step()
        if _opt_span is not None:
            _otel_set_attrs(_opt_span, {"megatron.update_successful": bool(update_successful)})

    # get max attention logit for logging and run clip_qk()
    # Part of MuonClip Optimizer step
    log_max_attention_logit = 0
    if cfg.model.transformer.qk_clip or config.log_max_attention_logit:
        log_max_attention_logit = clip_qk(model, log_max_only=not cfg.model.transformer.qk_clip)

    timers('optimizer').stop()

    # Checkpoint params with parameter names.
    if save_params_in_this_iteration:
        _save_state_dict(attr_name="data", label="params")

    # Reductions source per-rank groups from the model (encoder rank -> encoder groups).
    pg_collection = _get_model_pg_collection(model[0])
    for _required in ("mp", "pp", "dp_cp"):
        assert (
            getattr(pg_collection, _required, None) is not None
        ), f"model pg_collection used by train_step must define {_required}"
    mp_group = pg_collection.mp
    # gtp_remat-inclusive: the reported global per-token loss must cover gtp_remat peers' distinct
    # tokens (replicate dp_cp would report a 1/gtp_remat subsample -> per-step noisy). Display-only.
    dp_cp_group = getattr(pg_collection, 'dp_cp_gtp_remat', None) or pg_collection.dp_cp
    is_last_stage = is_pp_last_stage(pg_collection.pp)
    # when freezing sub-models we may have a mixture of successful and unsucessful ranks,
    # so we must gather across mp ranks
    update_successful = logical_and_across_model_parallel_group(update_successful, group=mp_group)
    # grad_norm and num_zeros_in_grad will be None on ranks without trainable params,
    # so we must gather across mp ranks
    grad_norm = reduce_max_stat_across_model_parallel_group(grad_norm, group=mp_group)
    if cfg.optimizer.log_num_zeros_in_grad:
        num_zeros_in_grad = reduce_max_stat_across_model_parallel_group(
            num_zeros_in_grad, group=mp_group
        )

    # Vision momentum.
    if cfg.train.vision_pretraining_type == "dino":
        unwrapped_model = unwrap_model(model[0])
        unwrapped_model.update_momentum(get_train_state().iteration)

    # Update learning rate.
    if update_successful:
        increment = _get_optimizer_param_scheduler_increment(args, samples_seen_in_iteration)
        opt_param_scheduler.step(increment=increment)
        skipped_iter = 0
    else:
        skipped_iter = 1

    # Empty unused memory.
    if cfg.train.empty_unused_memory_level >= 2:
        torch.cuda.empty_cache()

    if is_last_stage and losses_reduced:
        # Average loss across microbatches.
        # Last stage may have no loss (e.g. MIMO encoder-grid ranks).
        loss_reduced = {}
        for key in losses_reduced[0].keys():
            val = [x[key].view(-1) for x in losses_reduced]
            if val[0].numel() == 2:
                if args.sft and args.sft_loss_log_mode == 'microbatch':
                    # Some CP shards can legitimately contain no trainable tokens.
                    # Average only the valid per-microbatch losses.
                    val = torch.vstack(val)
                    numerators = val[:, 0]
                    denominators = val[:, 1]
                    valid = denominators > 0
                    if valid.any():
                        local_sum = (numerators[valid] / denominators[valid]).sum()
                        local_count = torch.tensor(
                            float(valid.sum().item()),
                            dtype=local_sum.dtype,
                            device=local_sum.device,
                        )
                    else:
                        local_sum = torch.zeros_like(numerators[0])
                        local_count = torch.zeros_like(denominators[0])

                    torch.distributed.all_reduce(local_sum, group=dp_cp_group)
                    torch.distributed.all_reduce(local_count, group=dp_cp_group)
                    loss_reduced[key] = torch.where(
                        local_count > 0,
                        local_sum / local_count.clamp(min=1),
                        torch.zeros_like(local_sum),
                    )
                elif args.sft:
                    # Average over the total number of tokens across the global batch.
                    val = torch.vstack(val).sum(dim=0)
                    torch.distributed.all_reduce(val, group=dp_cp_group)
                    loss_reduced[key] = torch.where(
                        val[1] > 0, val[0] / val[1].clamp(min=1), torch.zeros_like(val[0])
                    )
                else:
                    val = torch.vstack(val).sum(dim=0)
                    torch.distributed.all_reduce(val, group=dp_cp_group)
                    loss_reduced[key] = val[0] / val[1]
            elif val[0].numel() == 1:
                # legacy behavior, we average over the number of microbatches
                val = torch.cat(val).mean()
                loss_reduced[key] = val
            else:
                raise ValueError(f"Invalid value shape: {val[0].shape} for key {key}")
        return (
            loss_reduced,
            skipped_iter,
            should_checkpoint,
            should_exit,
            exit_code,
            grad_norm,
            num_zeros_in_grad,
            log_max_attention_logit,
            num_microbatches,
            seqlen_sum_this_global_batch,
            seqlen_squared_sum_this_global_batch,
            samples_seen_in_iteration,
            scheduled_num_microbatches,
        )
    return (
        {},
        skipped_iter,
        should_checkpoint,
        should_exit,
        exit_code,
        grad_norm,
        num_zeros_in_grad,
        log_max_attention_logit,
        num_microbatches,
        seqlen_sum_this_global_batch,
        seqlen_squared_sum_this_global_batch,
        samples_seen_in_iteration,
        scheduled_num_microbatches,
    )


def _get_indexer_logging_layer_counts(model_config) -> tuple[int, int | None]:
    """Return tracker slots and active CSA indexer modules for loss logging."""
    transformer_cfg = model_config.transformer
    tracker_layers = transformer_cfg.num_layers + (transformer_cfg.mtp_num_layers or 0)
    if transformer_cfg.csa_compress_ratios is None:
        return tracker_layers, None

    ratios = transformer_cfg.csa_compress_ratios
    if is_hybrid_model(model_config):
        from megatron.core.models.hybrid.hybrid_layer_allocation import parse_hybrid_pattern

        parsed_pattern = parse_hybrid_pattern(model_config.hybrid_layer_pattern)
        mtp_pattern_layers = len(parsed_pattern.mtp_pattern or "")
        tracker_layers = transformer_cfg.num_layers + mtp_pattern_layers
        metric_layers = loop_metric_layer_numbers(transformer_cfg, model_config.hybrid_layer_pattern)
        if metric_layers is None:
            main_indexers = sum(ratio == 4 for ratio in ratios[: transformer_cfg.num_layers])
        else:
            # An untied core counts the core once (loop_metric_layer_numbers).
            main_indexers = sum(ratios[n - 1] == 4 for n in metric_layers)
        mtp_indexers_per_depth = sum(
            ratio == 4 for ratio in ratios[transformer_cfg.num_layers : tracker_layers]
        )
        mtp_indexer_repeats = 1 if transformer_cfg.mtp_use_repeated_layer else parsed_pattern.mtp_num_depths
        indexer_layers = main_indexers + (mtp_indexers_per_depth * mtp_indexer_repeats)
    else:
        indexer_layers = sum(ratio == 4 for ratio in ratios[:tracker_layers])

    return tracker_layers, 0 if transformer_cfg.csa_dense_mode else indexer_layers


def metric_data_parallel_group(pg_collection):
    """The data-parallel group a per-rank metric is averaged over: every rank holding distinct
    microbatches. Under the GTP-remat grid (the loop parameter store's shard axis) that is
    ``dp_gtp_remat`` (replicate ``dp`` x ``gtp_remat``); ``pg_collection.dp`` is then only the
    replicate group. Without the grid (the two have the same size) ``dp``, as before."""
    full = getattr(pg_collection, "dp_gtp_remat", None)
    if full is not None and get_pg_size(full) != get_pg_size(pg_collection.dp):
        return full
    return pg_collection.dp


def training_log(
    loss_dict,
    total_loss_dict,
    learning_rate: float | None,
    iteration,
    loss_scale,
    report_memory_flag,
    skipped_iter,
    grad_norm,
    params_norm,
    num_zeros_in_grad,
    max_attention_logit,
    pg_collection=None,
    is_first_iteration=False,
    seqlen_squared_sum_in_batch: float | None = None,
    total_real_tokens_in_batch: float | None = None,
    vision_total_tokens_in_batch: float | None = None,
    vision_seqlen_squared_sum_in_batch: float | None = None,
    vision_merged_tokens_in_batch: float | None = None,
    num_microbatches: int | None = None,
    schedule_pg_collection=None,
    model=None,
    callback_manager: CallbackManager | None = None,
    packed_sequence_stats: Optional[Dict[str, float]] = None,
    embedding_min_norm_metrics: Dict[str, float] | None = None,
):
    """Log training information such as losses, timing, ...."""
    callback_manager = normalize_callbacks(callback_manager)
    args = get_args()
    train_state = get_train_state()
    # Temporary args/config duplication during the training-loop refactor:
    # migrated settings use config; remaining settings still use legacy args.
    cfg = get_run_config()
    timers = get_timers()
    writer = get_tensorboard_writer()
    wandb_writer = get_wandb_writer()
    one_logger = get_one_logger()
    energy_monitor = get_energy_monitor()

    # total_loss_dict sums over a log interval and is reset once printed. The first
    # iteration always prints: under --log-interval 100 that is an extra line inside an
    # interval still accumulating, so it must not reset; under --log-interval 1 that line
    # *is* the interval, so it must, or the next print covers two iterations.
    should_reset = not is_first_iteration or iteration % cfg.logger.log_interval == 0

    # Advanced, skipped, and Nan iterations.
    advanced_iters_key = 'advanced iterations'
    skipped_iters_key = 'skipped iterations'
    nan_iters_key = 'nan iterations'
    # Advanced iterations.
    if not skipped_iter:
        total_loss_dict[advanced_iters_key] = total_loss_dict.get(advanced_iters_key, 0) + 1
    else:
        if advanced_iters_key not in total_loss_dict:
            total_loss_dict[advanced_iters_key] = 0
    # Skipped iterations.
    total_loss_dict[skipped_iters_key] = total_loss_dict.get(skipped_iters_key, 0) + skipped_iter
    # Update losses and set nan iterations
    got_nan = False
    for key in loss_dict:
        if not skipped_iter:
            total_loss_dict[key] = (
                total_loss_dict.get(key, torch.tensor([0.0], dtype=torch.float, device='cuda'))
                + loss_dict[key]
            )
        else:
            value = loss_dict[key].float().sum().item()
            is_nan = value == float('inf') or value == -float('inf') or value != value
            got_nan = got_nan or is_nan
    total_loss_dict[nan_iters_key] = total_loss_dict.get(nan_iters_key, 0) + int(got_nan)

    # Logging.
    timers_to_log = []
    if cfg.logger.timing_log_level >= 1:
        timers_to_log.extend(
            [
                'dataloader-next',
                'batch-generator',
                'forward-backward',
                'tensor-metrics',
                'layernorm-grads-all-reduce',
                'embedding-grads-all-reduce',
                'all-grads-sync',
                'params-all-gather',
                'optimizer-copy-to-main-grad',
                'optimizer-unscale-and-check-inf',
                'optimizer-clip-main-grad',
                'optimizer-count-zeros',
                'optimizer-inner-step',
                'optimizer-copy-main-to-model-params',
                'optimizer',
            ]
        )
    if cfg.logger.timing_log_level >= 2:
        timers_to_log.extend(
            [
                'forward-compute',
                'backward-compute',
                'forward-recv',
                'forward-send',
                'backward-recv',
                'backward-send',
                'forward-send-forward-recv',
                'forward-send-backward-recv',
                'backward-send-forward-recv',
                'backward-send-backward-recv',
                'forward-backward-send-forward-backward-recv',
            ]
        )
    # Count independent sequences; weight-sharding ranks may share a sequence through CP.
    batch_size = cfg.train.micro_batch_size * cfg.get_batch_parallel_size() * get_num_microbatches()

    # Track app tag & app tag ID
    one_logger_utils.track_app_tag(batch_size, safe_get_world_size(), args.seq_length)

    total_iterations = total_loss_dict[advanced_iters_key] + total_loss_dict[skipped_iters_key]
    if packed_sequence_stats and wandb_writer:
        wandb_writer.log(packed_sequence_stats, iteration)

    # learning rate will be None on ranks without trainable params, so we must gather across mp ranks
    _lr_mp_group = pg_collection.mp if pg_collection is not None else None
    learning_rate: float | None = reduce_max_stat_across_model_parallel_group(
        learning_rate, group=_lr_mp_group
    )
    if learning_rate is None and args.freeze_all_layers:
        learning_rate = 0.0
    # Tensorboard values.
    if (
        (writer or wandb_writer)
        and getattr(args, "_loop_exit_counts", None)
        and cfg.logger.tensorboard_log_interval
        and iteration % cfg.logger.tensorboard_log_interval == 0
    ):
        from megatron.training.loop_rsbf_planning import log_loop_exit_histogram

        log_loop_exit_histogram(args, iteration, writer, wandb_writer)
    if writer and (iteration % cfg.logger.tensorboard_log_interval == 0):
        if wandb_writer:
            wandb_writer.log({'samples vs steps': train_state.consumed_train_samples}, iteration)
        if learning_rate is not None:
            writer.add_scalar('learning-rate', learning_rate, iteration)
            writer.add_scalar(
                'learning-rate vs samples', learning_rate, train_state.consumed_train_samples
            )
            if wandb_writer:
                wandb_writer.log({'learning-rate': learning_rate}, iteration)
        if train_state.skipped_train_samples > 0:
            writer.add_scalar('skipped-train-samples', train_state.skipped_train_samples, iteration)
            if wandb_writer:
                wandb_writer.log(
                    {'skipped-train-samples': train_state.skipped_train_samples}, iteration
                )
        writer.add_scalar('batch-size', batch_size, iteration)
        writer.add_scalar('batch-size vs samples', batch_size, train_state.consumed_train_samples)
        if wandb_writer:
            wandb_writer.log({'batch-size': batch_size}, iteration)
        for key in loss_dict:
            writer.add_scalar(key, loss_dict[key], iteration)
            writer.add_scalar(
                key + ' vs samples', loss_dict[key], train_state.consumed_train_samples
            )
            if wandb_writer:
                wandb_writer.log({key: loss_dict[key]}, iteration)
        if cfg.logger.log_loss_scale_to_tensorboard:
            writer.add_scalar('loss-scale', loss_scale, iteration)
            writer.add_scalar(
                'loss-scale vs samples', loss_scale, train_state.consumed_train_samples
            )
            if wandb_writer:
                wandb_writer.log({'loss-scale': loss_scale}, iteration)
        if cfg.logger.log_world_size_to_tensorboard:
            writer.add_scalar('world-size', safe_get_world_size(), iteration)
            writer.add_scalar(
                'world-size vs samples', safe_get_world_size(), train_state.consumed_train_samples
            )
            if wandb_writer:
                wandb_writer.log({'world-size': safe_get_world_size()}, iteration)
        if grad_norm is not None:
            writer.add_scalar('grad-norm', grad_norm, iteration)
            writer.add_scalar('grad-norm vs samples', grad_norm, train_state.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'grad-norm': grad_norm}, iteration)
        if num_zeros_in_grad is not None:
            writer.add_scalar('num-zeros', num_zeros_in_grad, iteration)
            writer.add_scalar(
                'num-zeros vs samples', num_zeros_in_grad, train_state.consumed_train_samples
            )
            if wandb_writer:
                wandb_writer.log({'num-zeros': num_zeros_in_grad}, iteration)
        if params_norm is not None:
            writer.add_scalar('params-norm', params_norm, iteration)
            writer.add_scalar(
                'params-norm vs samples', params_norm, train_state.consumed_train_samples
            )
            if wandb_writer:
                wandb_writer.log({'params-norm': params_norm}, iteration)
        if cfg.logger.log_memory_to_tensorboard:
            mem_stats = torch.cuda.memory_stats()
            writer.add_scalar(
                "mem-reserved-bytes", mem_stats["reserved_bytes.all.current"], iteration
            )
            writer.add_scalar(
                "mem-allocated-bytes", mem_stats["allocated_bytes.all.current"], iteration
            )
            writer.add_scalar(
                "mem-max-allocated-bytes", mem_stats["allocated_bytes.all.peak"], iteration
            )
            writer.add_scalar("mem-allocated-count", mem_stats["allocation.all.current"], iteration)
        if getattr(args, "_loop_carrier_diagnostics", None):
            from megatron.training.loop_diagnostics import log_loop_carrier_diagnostics

            log_loop_carrier_diagnostics(args, iteration, writer, wandb_writer)
        model_config = (
            get_model_config(model[0]) if model else getattr(cfg.model, 'transformer', None)
        )
        if model_config is not None and model_config.log_max_attention_logit:
            writer.add_scalar('max_attention_logit', max_attention_logit, iteration)
            if wandb_writer:
                wandb_writer.log({'max_attention_logit': max_attention_logit}, iteration)
        callback_manager.callback_context.batch_size = batch_size
        callback_manager.trigger("on_tensorboard_log")
    # Log MoE metrics.
    moe_log_string = ""
    if cfg.model.transformer.num_moe_experts is not None:
        moe_loss_scale = 1 / (num_microbatches or get_num_microbatches())
        track_names = []
        if "aux_loss" in cfg.model.transformer.moe_router_load_balancing_type:
            track_names.append("load_balancing_loss")
        if "seq_aux_loss" in cfg.model.transformer.moe_router_load_balancing_type:
            track_names.append("seq_load_balancing_loss")
        if "global_aux_loss" in cfg.model.transformer.moe_router_load_balancing_type:
            track_names.append("global_load_balancing_loss")
        if cfg.model.transformer.moe_z_loss_coeff is not None:
            track_names.append("z_loss")

        moe_layer_freq = cfg.model.transformer.moe_layer_freq
        mtp_num_layers = cfg.model.transformer.mtp_num_layers
        if is_hybrid_model(cfg.model):
            from megatron.core.models.hybrid.hybrid_layer_allocation import (
                Symbols,
                parse_hybrid_pattern,
            )

            parsed_pattern = parse_hybrid_pattern(cfg.model.hybrid_layer_pattern)
            main_pattern = parsed_pattern.main_pattern or ""
            mtp_pattern = parsed_pattern.mtp_pattern or ""
            main_moe_layers = _hybrid_metric_moe_layers(args, main_pattern)
            # Hybrid hash counts select leading MoE positions, excluding MTP.
            num_hash_layers = min(main_moe_layers, max(cfg.model.transformer.moe_num_hash_layers, 0))
            mtp_moe_layers_per_depth = mtp_pattern.count(Symbols.MOE)
            if parsed_pattern.mtp_num_depths > 0 and mtp_moe_layers_per_depth > 0:
                mtp_moe_layers = (
                    mtp_moe_layers_per_depth
                    if cfg.model.transformer.mtp_use_repeated_layer
                    else mtp_moe_layers_per_depth * parsed_pattern.mtp_num_depths
                )
            else:
                mtp_moe_layers = 0
            num_moe_layers = main_moe_layers + mtp_moe_layers
        else:
            if cfg.model.transformer.moe_layer_freq is None:
                moe_layer_pattern = [1] * cfg.model.transformer.num_layers
            elif isinstance(cfg.model.transformer.moe_layer_freq, int):
                moe_layer_pattern = [
                    1 if (i % cfg.model.transformer.moe_layer_freq == 0) else 0 for i in range(cfg.model.transformer.num_layers)
                ]
            elif isinstance(cfg.model.transformer.moe_layer_freq, list):
                moe_layer_pattern = cfg.model.transformer.moe_layer_freq
            else:
                raise ValueError(f"Invalid moe_layer_freq: {cfg.model.transformer.moe_layer_freq}")
            main_moe_layers = sum(moe_layer_pattern)
            # Other stacks select hash routing by transformer-layer number.
            num_hash_layers = sum(moe_layer_pattern[: max(cfg.model.transformer.moe_num_hash_layers, 0)])
            mtp_moe_layers = 0
            if cfg.model.transformer.mtp_num_layers and moe_layer_pattern[-1]:
                mtp_moe_layers = 1 if cfg.model.transformer.mtp_use_repeated_layer else cfg.model.transformer.mtp_num_layers
            num_moe_layers = main_moe_layers + mtp_moe_layers

        layers = cfg.model.transformer.num_layers + (cfg.model.transformer.mtp_num_layers or 0)

        moe_log_string = get_moe_metrics_tracker().report(
            loss_scale=moe_loss_scale,
            iteration=iteration,
            writer=writer,
            wandb_writer=wandb_writer,
            per_layer_logging=cfg.model.transformer.moe_per_layer_logging,
            force_initialize=True,
            track_names=track_names,
            num_layers=layers,
            num_moe_layers=num_moe_layers,
            moe_layer_freq=cfg.model.transformer.moe_layer_freq,
            num_hash_layers=num_hash_layers,
            pg_collection=pg_collection,
            total_loss_dict=total_loss_dict,
            loop_rounds=loop_metric_rounds(args),
        )

    # Log MTP metrics.
    if cfg.model.transformer.mtp_num_layers is not None:
        if cfg.model.transformer.calculate_per_token_loss:
            # The tracker already reduces raw loss sums and token counts into a
            # per-token loss, matching the main loss normalization path.
            mtp_loss_scale = 1.0
        else:
            # Legacy mode accumulates microbatch-normalized losses, so average
            # by the scheduled microbatch count for this step.
            mtp_loss_scale = 1 / (num_microbatches or get_num_microbatches())
        MTPLossLoggingHelper.track_mtp_metrics(
            mtp_loss_scale, iteration, writer, wandb_writer, total_loss_dict
        )

    # Track sparse attention indexer loss.
    should_track_dsa, dsa_metric_pg_collection = resolve_dsa_metric_pg_collection(
        pg_collection, schedule_pg_collection=schedule_pg_collection
    )
    dsa_transformer_cfg = cfg.model.transformer
    if (
        dsa_transformer_cfg.dsa_indexer_loss_coeff is not None
        and dsa_transformer_cfg.dsa_indexer_loss_coeff > 0
        and should_track_dsa
    ):
        # Sequence packing may pass the physical packed microbatch count to training_log, but
        # Dynamic-CP metric reduction reconstructs equal weighting over the nominal global-batch
        # samples. Normalize by the calculator's nominal scheduled count deliberately.
        indexer_loss_scale = 1 / get_num_microbatches()
        if dsa_metric_pg_collection is None:
            dsa_metric_pg_collection = ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=(
                    ['pp', 'dp', 'dp_cp']
                    if dsa_transformer_cfg.dynamic_context_parallel
                    else ['pp', 'dp']
                )
            )
        pp_group = None
        dp_group = None
        dynamic_cp_parent_group = None
        if dsa_metric_pg_collection is not None:
            pp_group = dsa_metric_pg_collection.pp
            dp_group = (
                (
                    getattr(dsa_metric_pg_collection, "dp_gtp_remat", None)
                    or dsa_metric_pg_collection.dp
                )
                if dsa_transformer_cfg.dynamic_context_parallel
                else metric_data_parallel_group(dsa_metric_pg_collection)
            )
        if dsa_transformer_cfg.dynamic_context_parallel:
            if dsa_metric_pg_collection is not None:
                dynamic_cp_parent_group = (
                    getattr(dsa_metric_pg_collection, "dp_cp_gtp_remat", None)
                    or dsa_metric_pg_collection.dp_cp
                )
            else:
                # Legacy training entry points without a process-group collection.
                dynamic_cp_parent_group = mpu.get_data_parallel_group(with_context_parallel=True)
        tracked_layers = dsa_transformer_cfg.num_layers + (dsa_transformer_cfg.mtp_num_layers or 0)
        if dsa_transformer_cfg.csa_compress_ratios is not None:
            compress_ratios = dsa_transformer_cfg.csa_compress_ratios
            if not is_hybrid_model(cfg.model):
                compress_ratios = [
                    compress_ratios[layer_number - 1]
                    for layer_number in _standard_layer_numbers_for_execution(
                        dsa_transformer_cfg.num_layers,
                        mtp_num_layers=dsa_transformer_cfg.mtp_num_layers,
                        mtp_use_repeated_layer=dsa_transformer_cfg.mtp_use_repeated_layer,
                    )
                ]
            num_indexer_layers = sum(ratio == 4 for ratio in compress_ratios)
        elif is_hybrid_model(cfg.model):
            num_indexer_layers = _num_hybrid_dsa_indexer_layers(
                cfg.model.hybrid_layer_pattern,
                dsa_transformer_cfg.num_layers,
                dsa_transformer_cfg.dsa_indexer_skip_topk_offset,
                dsa_transformer_cfg.dsa_indexer_topk_freq,
                main_layer_numbers=loop_metric_layer_numbers(args),
            )
        else:
            num_indexer_layers = _num_dsa_indexer_layers(
                dsa_transformer_cfg.num_layers,
                dsa_transformer_cfg.dsa_indexer_skip_topk_offset,
                dsa_transformer_cfg.dsa_indexer_topk_freq,
                mtp_num_layers=dsa_transformer_cfg.mtp_num_layers,
                mtp_use_repeated_layer=dsa_transformer_cfg.mtp_use_repeated_layer,
                mtp_shares_sparse_attention_index=(
                    "sparse_attention_index"
                    in (
                        getattr(dsa_transformer_cfg, "mtp_repeated_layer_shared_components", None)
                        or ()
                    )
                ),
            )
        if dsa_transformer_cfg.csa_compress_ratios is not None and is_hybrid_model(cfg.model):
            tracked_layers, num_indexer_layers = _get_indexer_logging_layer_counts(cfg.model)
        if dsa_transformer_cfg.csa_dense_mode:
            num_indexer_layers = 0
        DSAIndexerLossLoggingHelper.track_indexer_metrics(
            loss_scale=indexer_loss_scale,
            iteration=iteration,
            writer=writer,
            pg_collection=pg_collection,
            wandb_writer=wandb_writer,
            total_loss_dict=total_loss_dict,
            num_layers=tracked_layers,
            num_indexer_layers=num_indexer_layers,
            preserve_groups=dsa_transformer_cfg.cuda_graph_impl != "none",
            dynamic_cp_parent_group=dynamic_cp_parent_group,
            configured_cp_size=dsa_transformer_cfg.context_parallel_size,
            pp_group=pp_group,
            dp_group=dp_group,
            loop_rounds=loop_metric_rounds(args),
        )

    # Dump memory snapshot and print metrics to stdout.
    if iteration % cfg.logger.log_interval == 0 or is_first_iteration:
        should_prof_rank = (
            cfg.profiling.profile_ranks == [] or safe_get_rank() in cfg.profiling.profile_ranks
        )  # [] is all ranks
        if cfg.profiling.record_memory_history and (
            should_prof_rank or torch.distributed.get_backend() == 'fake'
        ):
            rank = safe_get_rank()
            base, ext = os.path.splitext(cfg.profiling.memory_snapshot_path)
            snapshot_filename = f"{base}_{rank}{ext}"
            torch.cuda.memory._dump_snapshot(snapshot_filename)

        elapsed_time = timers('interval-time').elapsed(barrier=True, reset=should_reset)
        elapsed_time_per_iteration = elapsed_time / total_iterations
        llm_world_size = cfg.get_model_world_size()

        if getattr(args, "loop_architecture", "none") != "none":
            # Loop work varies per iteration (sampled depth, token-choice MoR).
            # Average the FLOPs over the same interval as the time, rather than
            # pairing the last iteration's work with the interval-average time.
            loop_flops_per_iteration = (
                getattr(args, "_loop_flops_in_log_interval", 0.0) / total_iterations
            )
            if should_reset:
                args._loop_flops_in_log_interval = 0.0
            throughput = loop_flops_per_iteration / (
                elapsed_time_per_iteration * 10**12 * llm_world_size
            )
        else:
            throughput = num_floating_point_operations(
                cfg.model,
                batch_size,
                sequence_length=args.decoder_seq_length if args.decoder_seq_length is not None else args.seq_length,
                seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
                total_real_tokens_in_batch=total_real_tokens_in_batch,
                vision_total_tokens_in_batch=vision_total_tokens_in_batch,
                vision_seqlen_squared_sum_in_batch=vision_seqlen_squared_sum_in_batch,
                vision_merged_tokens_in_batch=vision_merged_tokens_in_batch,
                vision_args=args,
            ) / (elapsed_time_per_iteration * 10**12 * llm_world_size)

        one_logger_utils.track_e2e_metrics(cfg.logger.log_throughput, throughput)

        # We log to stdout after the first iteration (controlled by `is_first_iteration`)
        # to document initialization overhead. Log statistics to TensorBoard and
        # WandB according to the regular schedule.
        if cfg.logger.log_timers_to_tensorboard and not is_first_iteration:
            if writer:
                writer.add_scalar('iteration-time', elapsed_time_per_iteration, iteration)
            if wandb_writer:
                wandb_writer.log({'iteration-time': elapsed_time_per_iteration}, iteration)
        log_string = f" [{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')}]"
        log_string += ' iteration {:8d}/{:8d} |'.format(iteration, cfg.train.train_iters)
        if cfg.train.train_samples:
            log_string += ' consumed samples: {:12d}/{:12d} ({:.2f}%) |'.format(
                train_state.consumed_train_samples,
                cfg.train.train_samples,
                train_state.consumed_train_samples / cfg.train.train_samples * 100,
            )
        else:
            log_string += ' consumed samples: {:12d} |'.format(train_state.consumed_train_samples)
        if train_state.skipped_train_samples > 0:
            log_string += ' skipped samples: {:12d} |'.format(train_state.skipped_train_samples)
        log_string += ' elapsed time per iteration (ms): {:.1f} |'.format(
            elapsed_time_per_iteration * 1000.0
        )
        if cfg.logger.log_throughput:
            log_string += f' throughput per GPU (TFLOP/s/GPU): {throughput:.1f} |'
            if cfg.logger.log_timers_to_tensorboard:
                if writer:
                    writer.add_scalar('throughput', throughput, iteration)
                if wandb_writer:
                    wandb_writer.log({'throughput': throughput}, iteration)
        if cfg.logger.log_energy:
            energy = (energy_monitor.lap() / total_iterations) / safe_get_world_size()
            power = energy / elapsed_time_per_iteration
            log_string += f' energy per GPU (J/iter/GPU): {energy:.1f} |'
            log_string += f' power per GPU (W/GPU): {power:.1f} |'
            if writer:
                writer.add_scalar('iter-energy/gpu', energy, iteration)
                writer.add_scalar('power/gpu', power, iteration)
            if wandb_writer:
                wandb_writer.log({'iter-energy/gpu': energy}, iteration)
                wandb_writer.log({'power/gpu': power}, iteration)
        # Decoupled_learning_rate should be not None only on first and last pipeline stage.
        if learning_rate is not None:
            log_string += f' learning rate: {learning_rate:.6E} |'
        log_string += f' global batch size: {batch_size:5d} |'

        # OTel: snapshot the accumulator state BEFORE it is torn down. The loop directly
        # below zeroes each loss tensor when should_reset, and the should_reset block
        # further down zeroes advanced/skipped/nan_iters -- so anything read after that
        # point sees 0.0 loss and 0 skipped iterations on EVERY export, which is exactly
        # what the metrics emission (further below, where the other emission inputs like
        # `throughput` are in scope) used to do. Take the values here and emit them there.
        # The .item() is a device sync, so it stays inside the telemetry guard and is not
        # paid at all when telemetry is off -- the same guard the emission itself uses.
        _otel_telemetry_log = get_telemetry()
        _otel_loss_snapshot = None
        _otel_skipped_iters_snapshot = 0
        if _otel_telemetry_log is not None and _otel_telemetry_log.is_exporting:
            _meta_keys = (advanced_iters_key, skipped_iters_key, nan_iters_key)
            _loss_keys = [k for k in total_loss_dict if k not in _meta_keys]
            if _loss_keys:
                _otel_loss_snapshot = total_loss_dict[_loss_keys[0]].item() / float(
                    max(1, total_loss_dict.get(advanced_iters_key, 1))
                )
            _otel_skipped_iters_snapshot = int(total_loss_dict.get(skipped_iters_key, 0))

        for key in total_loss_dict:
            if key not in [advanced_iters_key, skipped_iters_key, nan_iters_key]:
                avg = total_loss_dict[key].item() / float(
                    max(1, total_loss_dict[advanced_iters_key])
                )
                if avg >= 0.0:
                    log_string += ' {}: {:.6E} |'.format(key, avg)
                if should_reset:
                    total_loss_dict[key] = torch.tensor([0.0], dtype=torch.float, device='cuda')
        if cfg.model.transformer.num_moe_experts is not None and moe_log_string:
            log_string += moe_log_string
        if getattr(args, "_loop_exit_counts_interval", None) is not None:
            # The log interval's exit-depth histogram (RSBF), reset with the interval.
            from megatron.training.loop_rsbf_planning import loop_exit_histogram_log_string

            log_string += loop_exit_histogram_log_string(args, reset=should_reset)
        log_string += f' loss scale: {loss_scale:.1f} |'
        if grad_norm is not None:
            log_string += f' grad norm: {grad_norm:.3f} |'
        if num_zeros_in_grad is not None:
            log_string += f' num zeros: {num_zeros_in_grad} |'
        if params_norm is not None:
            log_string += f' params norm: {params_norm:.3f} |'
        log_string += ' number of skipped iterations: {:3d} |'.format(
            total_loss_dict[skipped_iters_key]
        )
        log_string += ' number of nan iterations: {:3d} |'.format(total_loss_dict[nan_iters_key])

        if embedding_min_norm_metrics is not None:
            log_string += (
                " embedding norm floor row events: "
                f'{int(embedding_min_norm_metrics["embedding-min-norm/row-events-rescaled"])} |'
                " fraction: "
                f'{embedding_min_norm_metrics["embedding-min-norm/fraction-rescaled"]:.3E} |'
                " delta RMS: "
                f'{embedding_min_norm_metrics["embedding-min-norm/projection-delta-rms"]:.3E} |'
                " zero-row events: "
                f'{int(embedding_min_norm_metrics["embedding-min-norm/zero-row-events"])} |'
            )

        if should_reset:
            total_loss_dict[advanced_iters_key] = 0
            total_loss_dict[skipped_iters_key] = 0
            total_loss_dict[nan_iters_key] = 0

        log_fragments: list[str] = []
        callback_manager.callback_context.log_fragments = log_fragments
        callback_manager.callback_context.timers_to_log = timers_to_log
        callback_manager.callback_context.batch_size = batch_size
        callback_manager.callback_context.elapsed_time_per_iteration = elapsed_time_per_iteration
        callback_manager.callback_context.throughput = (
            throughput if cfg.logger.log_throughput else None
        )
        callback_manager.trigger("on_log")
        log_string += "".join(log_fragments)
        print_rank_last(log_string)

        # OTel: emit training metrics at log interval (export rank only). Loss and
        # skipped-iteration counts come from the snapshot taken above, before the
        # accumulators were reset; everything else is still live at this point.
        if _otel_telemetry_log is not None and _otel_telemetry_log.is_exporting:
            from megatron.core.telemetry.training_metrics import record_training_metrics

            _avg_loss = _otel_loss_snapshot
            _tokens_per_sec = (
                batch_size * args.seq_length / elapsed_time_per_iteration
                if elapsed_time_per_iteration > 0
                else None
            )
            _mem_gb = (
                torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else None
            )
            record_training_metrics(
                meter=_otel_telemetry_log.meter,
                step_duration_ms=elapsed_time_per_iteration * 1000.0,
                loss=_avg_loss,
                throughput_tflops=throughput if cfg.logger.log_throughput else None,
                grad_norm=grad_norm,
                learning_rate=learning_rate,
                skipped_iters=_otel_skipped_iters_snapshot,
                tokens_per_sec=_tokens_per_sec,
                memory_allocated_gb=_mem_gb,
            )

        reported_memory_in_this_iteration = False
        if report_memory_flag:
            # Report memory after optimizer state has been initialized.
            if torch.distributed.get_rank() == 0:
                num_microbatches = get_num_microbatches()
                if getattr(args, "loop_architecture", "none") == "none":
                    report_theoretical_memory(
                        cfg,
                        sequence_length=args.seq_length,
                        micro_batch_size=cfg.train.micro_batch_size,
                        data_parallel_size=cfg.get_data_parallel_size(),
                        world_size=safe_get_world_size(),
                        num_microbatches=num_microbatches,
                        verbose=True,
                    )
                else:
                    print_rank_0(
                        "Static-depth theoretical memory is unavailable for loop models; "
                        "measured CUDA peaks follow."
                    )
            report_memory(
                f'(after {iteration} iterations)',
                process_group=pg_collection.dp if pg_collection is not None else None,
            )
            reported_memory_in_this_iteration = True
            loaded_iteration = max(get_loaded_iteration() or 0, 0)
            if iteration > (loaded_iteration + 1):
                # Make sure the memory after the second iteration is reported to include optimizer state memory.
                report_memory_flag = False
        if (
            cfg.logger.log_memory_interval is not None
            and iteration % cfg.logger.log_memory_interval == 0
            and not reported_memory_in_this_iteration
        ):
            report_memory(
                f'(after {iteration} iterations)',
                process_group=pg_collection.dp if pg_collection is not None else None,
            )
        # Write timers to wandb, don't reset the counts.
        if cfg.logger.log_timers_to_tensorboard:
            timers.write(
                timers_to_log, writer, iteration, normalizer=cfg.logger.log_interval, reset=False
            )
            timers.write(
                timers_to_log,
                wandb_writer,
                iteration,
                normalizer=cfg.logger.log_interval,
                reset=False,
            )
        # Log timers to stdout
        timers.log(timers_to_log, normalizer=cfg.logger.log_interval, reset=should_reset)

    return report_memory_flag


def _should_compute_params_norm(args, iteration, is_first_iteration):
    """Whether this iteration can emit the parameter norm."""
    cfg = get_run_config()
    return cfg.logger.log_params_norm and (
        is_first_iteration
        or iteration % cfg.logger.log_interval == 0
        or (
            bool(cfg.logger.tensorboard_dir)
            and iteration % cfg.logger.tensorboard_log_interval == 0
        )
    )


@torch.no_grad()
def _consume_embedding_min_norm_metrics(optimizer) -> Dict[str, float]:
    """Globally aggregate and reset embedding norm-floor interval statistics."""
    # [rows scaled, rows checked, squared norm delta, exact-zero rows].
    local_stats = torch.zeros(4, dtype=torch.float64, device="cuda")
    leaf_optimizers = (
        getattr(optimizer, "chained_optimizers", [optimizer]) if optimizer is not None else ()
    )
    for current_optimizer in leaf_optimizers:
        consume_stats = getattr(current_optimizer, "_consume_embedding_min_norm_stats", None)
        if consume_stats is not None:
            stats = consume_stats()
            if stats is not None:
                local_stats.add_(stats)

    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(local_stats, op=torch.distributed.ReduceOp.SUM)

    rows_rescaled, rows_checked, norm_delta_squared, zero_rows = local_stats.tolist()
    fraction_rescaled = rows_rescaled / rows_checked if rows_checked > 0.0 else 0.0
    norm_delta_rms = (
        math.sqrt(norm_delta_squared / rows_rescaled) if rows_rescaled > 0.0 else 0.0
    )
    return {
        "embedding-min-norm/row-events-rescaled": rows_rescaled,
        "embedding-min-norm/fraction-rescaled": fraction_rescaled,
        "embedding-min-norm/projection-delta-rms": norm_delta_rms,
        "embedding-min-norm/zero-row-events": zero_rows,
    }


def compute_throughputs_and_append_to_progress_log(iteration, num_floating_point_operations_so_far):
    args = get_args()
    cfg = get_run_config()
    checkpoint = cfg.checkpoint
    train_state = get_train_state()
    if checkpoint.save is None:
        return
    llm_world_size = cfg.get_model_world_size()

    # Compute job throughput.
    # train_state.resume_num_floating_point_operations keeps track of floating-point operations
    # completed at the start of job.
    global _TRAIN_START_TIME
    job_throughput = (
        num_floating_point_operations_so_far - train_state.resume_num_floating_point_operations
    ) / ((time.time() - _TRAIN_START_TIME) * 10**12 * llm_world_size)

    # Compute cumulative throughput since jobs of this world size were launched.
    # `get_start_time_from_progress_log` returns start time and number of floating-point
    # operations of first job of this world size.
    start_time, start_num_floating_point_operations = get_start_time_from_progress_log()
    elapsed_time = (datetime.now() - start_time).total_seconds()
    cumulative_throughput = (
        num_floating_point_operations_so_far - start_num_floating_point_operations
    ) / (elapsed_time * 10**12 * llm_world_size)

    tokens_so_far = train_state.consumed_train_samples * args.seq_length
    saved_ckpt_prefix = 'Saving async checkpoint' if checkpoint.async_save else 'Saved checkpoint'
    append_to_progress_log(
        checkpoint.save,
        f"{saved_ckpt_prefix}\tIteration: {iteration}\t"
        f"Job throughput: {job_throughput:.1f} TFLOP/s/GPU\t"
        f"Cumulative throughput: {cumulative_throughput:.1f} TFLOP/s/GPU\t"
        f"Floating-point operations: {num_floating_point_operations_so_far:.2e}\t"
        f"Tokens (in billions): {tokens_so_far / 10**9:.2f}",
    )


def _assert_param_gather_overlap_model(model_chunk):
    """Assert that a model chunk implements the parameter-gather overlap lifecycle."""
    # MimoModel is a composite wrapper rather than a DDP instance, but delegates this
    # interface to its active inner DDP modules.
    required_methods = ('enable_forward_pre_hook', 'disable_forward_pre_hook', 'start_param_sync')
    missing_methods = [
        method_name
        for method_name in required_methods
        if not callable(getattr(model_chunk, method_name, None))
    ]
    assert not missing_methods, (
        f'{type(model_chunk).__name__} does not support parameter-gather overlap; '
        f'missing callable methods: {", ".join(missing_methods)}'
    )


def enable_forward_pre_hook(model_chunks):
    for model_chunk in model_chunks:
        _assert_param_gather_overlap_model(model_chunk)
        model_chunk.enable_forward_pre_hook()


def disable_forward_pre_hook(model_chunks, optimizer=None, param_sync=True):
    if param_sync and optimizer is not None:
        optimizer.prepare_model_params_for_param_sync()
    for model_chunk in model_chunks:
        _assert_param_gather_overlap_model(model_chunk)
        model_chunk.disable_forward_pre_hook(param_sync=param_sync)


def force_param_sync(model_chunks, optimizer=None) -> None:
    if optimizer is not None:
        optimizer.prepare_model_params_for_param_sync()
    for model_chunk in model_chunks:
        _assert_param_gather_overlap_model(model_chunk)
        model_chunk.start_param_sync(force_sync=True)


def _notify_checkpoint_saved(callback_manager, iteration):
    """Fire on_checkpoint_saved for the checkpoint of ``iteration`` once it is durable."""
    callback_manager.callback_context.durable_iteration = iteration
    callback_manager.trigger("on_checkpoint_saved")


def save_checkpoint_and_time(
    iteration,
    model,
    optimizer,
    opt_param_scheduler,
    num_floating_point_operations_so_far,
    checkpointing_context,
    non_persistent_ckpt=False,
    train_data_iterator=None,
    callback_manager=None,
):
    callback_manager = normalize_callbacks(callback_manager)
    cfg = get_run_config()
    args = get_args()
    timers = get_timers()
    energy_monitor = get_energy_monitor()

    on_saved = None
    if callback_manager.has_callbacks("on_checkpoint_saved"):
        on_saved = functools.partial(_notify_checkpoint_saved, callback_manager, iteration)

    # OTel: single goodput span parenting ALL exposed (main-thread) checkpoint
    # cost -- the total wall-clock the training loop is blocked on the checkpoint:
    # pre-save buffer free, state-dict generation, the async dispatch, AND the
    # post-save cross-rank skew wait at timers.log. Everything below nests under
    # it (megatron.func.save_checkpoint_and_time, megatron.checkpoint.save,
    # timers_log, post_save_barrier). start_span + context attach (not a `with`)
    # so the whole body isn't re-indented; ended explicitly at the function end.
    _exposed_save_span = None
    _exposed_save_token = None
    if _otel_sg_enabled('checkpoint'):
        from opentelemetry import context as _octx
        from opentelemetry import trace as _otr

        _exposed_save_span = get_telemetry().tracer.start_span('megatron.checkpoint.exposed_save')
        _otel_mark_goodput(_exposed_save_span)
        _exposed_save_span.set_attribute('megatron.iteration', iteration)
        _exposed_save_token = _octx.attach(_otr.set_span_in_context(_exposed_save_span))
    try:

        # Synchronize forward pre-hook state before checkpoint save to avoid race conditions
        if should_disable_forward_pre_hook(args, optimizer):
            force_param_sync(model, optimizer=optimizer)

        # Stop timer to get accurate train interval time and exclude checkpointing duration
        timers('interval-time').stop()
        energy_monitor.pause()

        # Log E2E metrics before save-checkpoint
        one_logger_utils.track_e2e_metrics()
        # Free overlap param-gather buffers so that the async checkpoint worker
        # process has enough GPU headroom for D2H tensor transfers.
        with _otel_managed_span(
            'checkpoint', 'megatron.checkpoint.reclaim_memory', is_goodput_span=True
        ):
            for model_chunk in model:
                if hasattr(model_chunk, 'free_overlap_buffers'):
                    model_chunk.free_overlap_buffers()

        # timer.log() reports the min & max time. We do not need a barrier here.
        timer_key = 'save-checkpoint-non-persistent' if non_persistent_ckpt else 'save-checkpoint'
        timers(timer_key, log_level=0).start(barrier=False)

        # Resolve checkpoint groups from this rank's module PGC; None for stock runs
        # falls back to the mpu groups inside save_checkpoint (byte-identical).
        ckpt_pgc = getattr(unwrap_model(model)[0], "pg_collection", None)
        tp_group = getattr(ckpt_pgc, "tp", None) if ckpt_pgc is not None else None
        pp_group = getattr(ckpt_pgc, "pp", None) if ckpt_pgc is not None else None
        cp_group = getattr(ckpt_pgc, "cp", None) if ckpt_pgc is not None else None
        dp_group = getattr(ckpt_pgc, "dp", None) if ckpt_pgc is not None else None
        # Dataloader state is indexed by the rank the loader shards on, which spans gtp_remat.
        dp_gtp_remat_group = (
            getattr(ckpt_pgc, "dp_gtp_remat", None) if ckpt_pgc is not None else None
        )
        # Replica_id needs the gtp_remat-inclusive group (dp_cp_gtp_remat), not replicate dp_cp.
        dp_cp_group = getattr(ckpt_pgc, "dp_cp_gtp_remat", None) if ckpt_pgc is not None else None
        expt_dp_group = getattr(ckpt_pgc, "expt_dp", None) if ckpt_pgc is not None else None
        # Per-grid rng key namespace set by a multi-grid model; '' for stock single-grid.
        rng_state_key_prefix = getattr(unwrap_model(model)[0], "rng_state_key_prefix", "")

        global num_checkpoints_memory_reported, MAX_NUM_CHECKPOINTS_MEMORY_REPORTED
        should_report_memory = num_checkpoints_memory_reported < MAX_NUM_CHECKPOINTS_MEMORY_REPORTED

        if should_report_memory:
            # Track memory before checkpoint save.
            # Gate on the full data-distribution group so gtp_remat peers do not each report.
            report_memory(
                f"(before save_checkpoint for iteration {iteration})",
                process_group=dp_gtp_remat_group,
            )

        # Save checkpoint.
        with _otel_managed_span(
            'checkpoint',
            'megatron.checkpoint.save',
            is_goodput_span=True,
            **{'megatron.iteration': iteration},
        ):
            save_checkpoint(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpointing_context,
                non_persistent_ckpt=non_persistent_ckpt,
                train_data_iterator=train_data_iterator,
                preprocess_common_state_dict_fn=preprocess_common_state_dict,
                tp_group=tp_group,
                pp_group=pp_group,
                dp_cp_group=dp_cp_group,
                dp_group=dp_group,
                dp_gtp_remat_group=dp_gtp_remat_group,
                expt_dp_group=expt_dp_group,
                rng_state_key_prefix=rng_state_key_prefix,
                cp_group=cp_group,
                on_saved=on_saved,
            )

            # Stop timer and compute time elapsed to save checkpoint. Stop timer before timers.log() call as it resets the timer.
            # Since timer.log() reports the min & max time, we do not need a barrier here.
            timers(timer_key).stop(barrier=False)
            save_checkpoint_duration = timers(timer_key).elapsed(reset=False)
        if should_report_memory:
            # Track memory after checkpoint save.
            with _otel_managed_span(
                'checkpoint', 'megatron.checkpoint.report_memory', is_goodput_span=True
            ):
                report_memory(
                    f"(after save_checkpoint for iteration {iteration})",
                    process_group=dp_gtp_remat_group,
                )
        num_checkpoints_memory_reported += 1

        # timers.log reports min & max across ranks -> a collective. Sitting right
        # after the per-rank-imbalanced save (and outside the save spans), it's a
        # prime spot for the fast ranks to serialize waiting for the slowest saver.
        with _otel_managed_span('step', 'megatron.checkpoint.timers_log', is_goodput_span=True):
            timers.log([timer_key])

        # Log E2E metrics after save-checkpoint
        one_logger_utils.track_e2e_metrics()

        one_logger_utils.on_save_checkpoint_end(
            save_checkpoint_duration, iteration, cfg.checkpoint.async_save
        )

        if cfg.logger.log_progress and not non_persistent_ckpt:
            compute_throughputs_and_append_to_progress_log(
                iteration, num_floating_point_operations_so_far
            )

        # Recover timing
        energy_monitor.resume()
        # Interval-time timer restarts with an explicit GLOBAL BARRIER -- the first
        # hard sync after the checkpoint. If the skew didn't already serialize at
        # timers.log above, it serializes HERE: fast ranks block for the slowest
        # saver. Outside every save span, so it read as the dark post-checkpoint gap.
        timers('interval-time', log_level=0).start(barrier=True)

        # OTel: close the exposed-save goodput span that parents all of the above.
    finally:
        if _exposed_save_span is not None:
            from opentelemetry import context as _octx

            _octx.detach(_exposed_save_token)
            _exposed_save_span.end()


def _run_gpu_sniff_test(tag, span_name='megatron.train.sniff_test'):
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.training.gpu_sniff_test import run_gpu_sniff_test

    # Two call sites with distinct span names (span_name): the once-at-start
    # 'megatron.startup.sniff_test' run in train()'s preamble, and the periodic
    # --gpu-sniff-test-interval 'megatron.train.sniff_test' runs in the step
    # loop. The tag attribute additionally records which invocation this is.
    with _otel_managed_span(
        'job', span_name, is_goodput_span=True, **{'megatron.sniff_test.tag': tag}
    ):
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=['ep', 'dp', 'tp']
        )
        print_datetime(f'running GPU sniff test ({tag})')
        timers = get_timers()
        timers('gpu-sniff-test', log_level=0).start(barrier=True)
        run_gpu_sniff_test(tag, pg_collection=pg_collection)
        timers('gpu-sniff-test').stop(barrier=True)
    timers.log(['gpu-sniff-test'])
    print_datetime(f'finished GPU sniff test ({tag})')


def post_training_step_callbacks(
    model,
    optimizer,
    opt_param_scheduler,
    iteration,
    prof,
    num_floating_point_operations_since_last_log_event,
    nsys_nvtx_context=None,
):
    """Run all post-training-step functions (e.g., FT heartbeats, GC)."""
    args = get_args()
    # Temporary args/config duplication during the training-loop refactor:
    # migrated settings use config; remaining settings still use legacy args.
    cfg = get_run_config()

    # Bring CPU and GPU back in sync if on right iteration.
    if cfg.train.train_sync_interval and iteration % cfg.train.train_sync_interval == 0:
        torch.cuda.synchronize()

    # Straggler detector.
    if (
        iteration % cfg.logger.log_interval == 0
        and cfg.straggler is not None
        and cfg.straggler.log_straggler
    ):
        # Use FLOPs accumulated since last log event and then reset the counter
        stimer.report(num_floating_point_operations_since_last_log_event, cfg.logger.log_interval)
        num_floating_point_operations_since_last_log_event = 0.0

    # Check weight hash across DP replicas.
    if (
        cfg.train.check_weight_hash_across_dp_replicas_interval is not None
        and iteration % cfg.train.check_weight_hash_across_dp_replicas_interval == 0
    ):
        if should_disable_forward_pre_hook(args, optimizer):
            disable_forward_pre_hook(model, optimizer=optimizer)
        assert check_param_hashes_across_dp_replicas(
            model, cross_check=True
        ), "Parameter hashes not matching across DP replicas"
        torch.distributed.barrier()
        print_rank_0(f">>> Weight hashes match after {iteration} iterations...")
        if should_disable_forward_pre_hook(args, optimizer):
            enable_forward_pre_hook(model)

    # Autoresume.
    if cfg.fault_tolerance.adlr_autoresume and (
        iteration % cfg.fault_tolerance.adlr_autoresume_interval == 0
    ):
        check_adlr_autoresume_termination(iteration, model, optimizer, opt_param_scheduler)

    # Profiling.
    if (
        (cfg.profiling.use_nsys_profiler or cfg.profiling.use_pytorch_profiler)
        and iteration == cfg.profiling.profile_step_end
        and (
            len(cfg.profiling.profile_ranks) == 0
            or torch.distributed.get_rank() in cfg.profiling.profile_ranks
        )
    ):
        # Disable NVTX range when profiling ends.
        if cfg.profiling.nvtx_ranges:
            configure_nvtx_profiling(False)
        if cfg.profiling.use_pytorch_profiler:
            assert prof is not None
            prof.stop()
            if prof.execution_trace_observer is not None:
                prof.execution_trace_observer.unregister_callback()
        else:
            # Complete work on graph and communication streams before stopping capture.
            torch.cuda.synchronize()
            torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
            if nsys_nvtx_context is not None:
                nsys_nvtx_context.__exit__(None, None, None)

    # GPU sniff test.
    if (
        cfg.train.gpu_sniff_test_interval is not None
        and iteration % cfg.train.gpu_sniff_test_interval == 0
    ):
        _run_gpu_sniff_test(f'iteration {iteration:7d}')

    # Manual garbage collection. With --manual-gc the interpreter's automatic
    # collector is off; this synchronous full collection is the only GC. With
    # manual_gc_interval=0 (the common case) it never fires.
    if cfg.train.manual_gc:
        if cfg.train.manual_gc_interval != 0 and iteration % cfg.train.manual_gc_interval == 0:
            with _otel_managed_span('step', 'megatron.train.gc_collect', is_goodput_span=True):
                gc.collect()

    # Return updated FLOPs accumulator so caller can persist the reset
    return num_floating_point_operations_since_last_log_event


def checkpoint_and_decide_exit(
    model,
    optimizer,
    opt_param_scheduler,
    iteration,
    num_floating_point_operations_so_far,
    checkpointing_context,
    train_data_iterator,
    callback_manager=None,
):
    """Save checkpoint and decide whether to exit based on arguments (e.g., if
    --exit-duration-in-mins is set). Actual exit happens in main training loop
    based on the return value of this function."""
    cfg = get_run_config()
    args = get_args()
    timers = get_timers()

    # Exit based on signal handler.
    saved_checkpoint = False
    if cfg.train.exit_signal_handler:
        signal_handler = get_signal_handler()
        if any(signal_handler.signals_received()):
            if cfg.checkpoint.save:
                save_checkpoint_and_time(
                    iteration,
                    model,
                    optimizer,
                    opt_param_scheduler,
                    num_floating_point_operations_so_far,
                    checkpointing_context,
                    train_data_iterator=train_data_iterator,
                    callback_manager=callback_manager,
                )
            print_datetime('exiting program after receiving SIGTERM.')

            return True

    # Regular save (persistent and non-persistent).
    if (
        cfg.checkpoint.save
        and cfg.checkpoint.save_interval
        and iteration % cfg.checkpoint.save_interval == 0
    ):
        save_checkpoint_and_time(
            iteration,
            model,
            optimizer,
            opt_param_scheduler,
            num_floating_point_operations_so_far,
            checkpointing_context,
            train_data_iterator=train_data_iterator,
            callback_manager=callback_manager,
        )
        saved_checkpoint = True

    elif (
        cfg.checkpoint.save
        and cfg.checkpoint.non_persistent_save_interval
        and iteration % cfg.checkpoint.non_persistent_save_interval == 0
    ):
        save_checkpoint_and_time(
            iteration,
            model,
            optimizer,
            opt_param_scheduler,
            num_floating_point_operations_so_far,
            checkpointing_context,
            non_persistent_ckpt=True,
            train_data_iterator=train_data_iterator,
            callback_manager=callback_manager,
        )
        saved_checkpoint = True

    # Exit based on duration.
    if cfg.train.exit_duration_in_mins:
        train_time = (time.time() - _TRAIN_START_TIME) / 60.0
        done_cuda = torch.tensor(
            [train_time > cfg.train.exit_duration_in_mins], dtype=torch.int, device='cuda'
        )
        # MAX all-reduce so every rank makes the SAME exit decision despite each
        # reading its own wall-clock (a determinism guarantee, not a sync point).
        # ~0.1ms and left unspanned: the GPU is already drained by here, and the
        # real post-checkpoint wait is the cross-rank save skew at timers.log.
        torch.distributed.all_reduce(done_cuda, op=torch.distributed.ReduceOp.MAX)
        done = done_cuda.item()
        if done:
            if cfg.checkpoint.save and not saved_checkpoint:
                save_checkpoint_and_time(
                    iteration,
                    model,
                    optimizer,
                    opt_param_scheduler,
                    num_floating_point_operations_so_far,
                    checkpointing_context,
                    train_data_iterator=train_data_iterator,
                    callback_manager=callback_manager,
                )
            print_datetime(f'exiting program after {train_time} minutes')

            return True

    # Exit based on iterations.
    if (cfg.train.exit_interval and iteration % cfg.train.exit_interval == 0) or (
        args.phase_transition_iterations and iteration in args.phase_transition_iterations
    ):
        if cfg.checkpoint.save and not saved_checkpoint:
            save_checkpoint_and_time(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpointing_context,
                train_data_iterator=train_data_iterator,
                callback_manager=callback_manager,
            )
        print_datetime(f'exiting program at iteration {iteration}')

        return True

    return False


def is_batch_size_transition(
    num_microbatches: int, global_batch_size: int, has_step_batch_size_schedule: bool
) -> bool:
    """Return whether the last unchecked microbatch update moved to a new batch size.

    With a step batch-size schedule, compare the global batch size too: the unchecked
    update rounds the number of microbatches down, so a new batch size that the current
    data-parallel size does not divide (e.g., 8192 -> 12288 at 8192 ranks) can leave it
    unchanged. RL without sequence packing resizes the global batch every step, so the
    comparison is limited to the schedule.
    """
    if get_num_microbatches() != num_microbatches:
        return True
    return has_step_batch_size_schedule and get_current_global_batch_size() != global_batch_size


def _resolve_thd_static_batch_pg_collection(pg_collection, model_pg_collection=None):
    """Resolve the language-model process groups used by THD batch preparation.

    Since DCP V2 the packed-batch path requires a process-group collection. Prefer the
    schedule's carrier; otherwise use the model chunk's groups, which the eager get_batch
    receives from forward_step, and finally the MPU groups that get_batch falls back to.
    """
    if pg_collection is None:
        pg_collection = model_pg_collection
    if isinstance(pg_collection, MultiModuleProcessGroupCollection):
        raise ValueError(
            "THD full-iteration batch preparation does not support "
            "MultiModuleProcessGroupCollection."
        )
    if pg_collection is None:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=["tp", "pp", "cp", "tp_cp", "dynamic_cp", "dynamic_tp_cp"]
        )
    return pg_collection


def loop_metric_rounds(args) -> Optional[int]:
    """The round count of a Huginn hybrid loop (``loop_iterations``), whose MoE and
    indexer-loss trackers also log per-round bins (filled by the loop stack and the RSBF sweep
    inside ``forward_statistics_round``); None for every other model, including a MoR hybrid
    loop (its stack does not bin rounds, so its round keys would all read zero). The condition
    depends on the config only, so every rank issues the same metric collectives."""
    from megatron.core.transformer.loop.guards import is_hybrid_loop_config

    if is_hybrid_loop_config(args) and args.loop_architecture == "huginn":
        return args.loop_iterations
    return None


def _hybrid_metric_moe_layers(args, main_pattern: str) -> int:
    """MoE layers of a hybrid main pattern that the MoE tracker's ``num_moe_layers`` counts:
    every ``E``, or those at ``loop_metric_layer_numbers`` (an untied core counts its core
    once)."""
    from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols

    metric_layers = loop_metric_layer_numbers(args)
    if metric_layers is None:
        return main_pattern.count(Symbols.MOE)
    return sum(main_pattern[n - 1] == Symbols.MOE for n in metric_layers)


def loop_metric_layer_numbers(args, hybrid_layer_pattern=None) -> Optional[list[int]]:
    """The main-stack layer numbers (1-based) whose layers the loss-metric normalizers count
    (``num_moe_layers`` of the MoE tracker, ``num_indexer_layers`` of the indexer-loss
    tracker), or None for every main layer.

    An untied core (``loop_untie_core``, the carrier ablation's plain-inject) holds its R rounds
    as R physical core segments. Its counts take the prelude, the first segment and the coda:
    the layers a tied loop of the same shape counts, so every tracker key (``"{name}"`` and
    ``"{name} round {r}"``) reads the same as the tied loop's for the same per-execution
    values. Counting all R segments would scale them by (P + C + Cd) / (P + R C + Cd). The
    argument guards (UNTIED_CORE_SEGMENTS, no ``|`` in a loop pattern) hold already."""
    from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols, parse_hybrid_pattern
    from megatron.core.transformer.loop.guards import is_hybrid_loop_config

    if not (getattr(args, "loop_untie_core", False) and is_hybrid_loop_config(args)):
        return None
    if hybrid_layer_pattern is None:
        hybrid_layer_pattern = args.hybrid_layer_pattern
    main = (parse_hybrid_pattern(hybrid_layer_pattern).main_pattern or "").replace(
        Symbols.PIPE, ""
    )
    prelude, coda = args.loop_prelude_sublayers, args.loop_coda_sublayers
    segment = (len(main) - prelude - coda) // args.loop_iterations
    return list(range(1, prelude + segment + 1)) + list(range(len(main) - coda + 1, len(main) + 1))


def _with_gtp_visit_prefetch(schedule, agreement_group):
    """Discover the serial schedule once, then replay it in eager mode or at graph capture."""
    from megatron.core.tensor_parallel.gtp_visits import VisitSchedule

    visits = VisitSchedule()

    @functools.wraps(schedule)
    def run(*args, **kwargs):
        if kwargs.get("forward_only", False):
            return schedule(*args, **kwargs)
        capturing = torch.cuda.is_current_stream_capturing()
        with visits.update(kwargs["num_microbatches"], capture=capturing):
            result = schedule(*args, **kwargs)
        if not visits.certified:
            # All ranks must certify the ordered calls before speculative communication.
            # The discovery update does only demand gathers. Never vote inside a graph.
            local = torch.tensor(
                list(bytes.fromhex(visits.signature)),
                dtype=torch.uint8,
                device=torch.cuda.current_device(),
            )
            signatures = local.new_empty(local.numel() * agreement_group.size())
            torch.distributed.all_gather_into_tensor(signatures, local, group=agreement_group)
            if not torch.all(signatures.view(-1, local.numel()) == local).item():
                raise RuntimeError("Dense GTP weight access sequences differ across ranks")
            visits.certify(visits.signature)
        return result

    return run


def get_loop_rsbf_forward_backward_func(config, args):
    """The loop RSBF schedule when the model config opts in (``loop_schedule='rsbf'``), else
    None.

    The RSBF schedule (``forward_backward_loop_rsbf``) replaces the standard schedule for
    training steps only; ``evaluate()`` keeps the standard one. Under a static per-rank MoE
    budget (``moe_expert_rank_capacity_factor``) ``train()`` does not wrap the RSBF schedule in
    ``PagedStashRunner``: the executor reads and reduces the over-budget flags itself
    (``loop_rsbf_over_budget``). Rejected here:

    * the full-iteration CUDA graph wrapper of ``train()`` (the loop guards reject CUDA graphs);
    * sharded data parallelism except fixed-depth, owner-only BF16 MoK with Megatron-FSDP
      v1 optimizer and gradient sharding. Only the lockstep schedule issues the same per-cell
      collectives on every DP rank. The executor also checks the concrete wrapper;
    * the debug-save hooks of ``train_step`` (activations, dgrads, tokens per expert): they
      would also record the executor's replays (the sweep, then the recompute of every
      backward item).
    """
    if getattr(config, "loop_schedule", "standard") != "rsbf":
        return None
    from megatron.core.transformer.loop.guards import lockstep_rsbf_mok_zero2

    debug_saves = (
        "save_activations_interval",
        "save_dgrads_interval",
        "save_tokens_per_expert_interval",
    )
    unsupported = [
        name
        for name, applies in (
            ("cuda_graph_impl=full_iteration", args.cuda_graph_impl == "full_iteration"),
            (
                "use_megatron_fsdp",
                getattr(args, "use_megatron_fsdp", False) and not lockstep_rsbf_mok_zero2(config, args),
            ),
            ("use_torch_fsdp2", getattr(args, "use_torch_fsdp2", False)),
            *((name, getattr(args, name, None) is not None) for name in debug_saves),
        )
        if applies
    ]
    if unsupported:
        raise ValueError(f"loop_schedule='rsbf' does not support {', '.join(unsupported)}")
    from megatron.core.transformer.loop.rsbf_executor import get_loop_rsbf_schedule

    return get_loop_rsbf_schedule()


def get_loop_ring_forward_backward_func(config, args):
    """The loop ring schedule when the model config opts in (``loop_schedule='ring'``), else
    None.

    The ring schedule (``megatron/core/transformer/loop/ring_pp.py``, ``LoopRingSchedule``) runs
    Megatron's interleaved schedule over the R x k round views of the stage's physical chunks;
    ``train()`` and ``evaluate()`` both use it (evaluation runs it forward-only). Rejected here:

    * full-iteration CUDA graphs except for a fixed GLM ring with at least one warmup step;
    * sharded data parallelism (Megatron FSDP, torch FSDP2): the schedule's chunks are the
      parameterless round views, and a sharded wrapper would gather and reduce once per round;
    * the debug-save hooks of ``train_step`` (activations, dgrads, tokens per expert): they
      would also record every round view's call and every recompute replay;
    * ``defer_embedding_wgrad_compute`` (also a config rule): the deferred output-layer wgrad is
      finished on the schedule's model chunks, the round views.

    The iteration wgrad dump (``--save-wgrads-interval``, the main grads after finalize) stays:
    ``force_all_reduce`` passes through to the finalize of the physical chunks.
    """
    if getattr(config, "loop_schedule", "standard") != "ring":
        return None
    from megatron.core.transformer.loop.guards import fixed_glm_ring

    full_graph = args.cuda_graph_impl == "full_iteration"
    debug_saves = (
        "save_activations_interval",
        "save_dgrads_interval",
        "save_tokens_per_expert_interval",
    )
    unsupported = [
        name
        for name, applies in (
            ("cuda_graph_impl=full_iteration", full_graph and not fixed_glm_ring(config)),
            (
                "cuda_graph_warmup_steps=0 (run the ring schedule once before graph capture)",
                full_graph and getattr(config, "cuda_graph_warmup_steps", 0) < 1,
            ),
            ("use_megatron_fsdp", getattr(args, "use_megatron_fsdp", False)),
            ("use_torch_fsdp2", getattr(args, "use_torch_fsdp2", False)),
            *((name, getattr(args, name, None) is not None) for name in debug_saves),
            (
                "defer_embedding_wgrad_compute",
                bool(getattr(config, "defer_embedding_wgrad_compute", False))
                or bool(getattr(args, "defer_embedding_wgrad_compute", False)),
            ),
        )
        if applies
    ]
    if unsupported:
        raise ValueError(f"loop_schedule='ring' does not support {', '.join(unsupported)}")
    from megatron.core.transformer.loop.ring_pp import get_loop_ring_schedule

    return get_loop_ring_schedule()


def loop_rsbf_status_group(args):
    """The Gloo data-parallel group for the multi-EU RSBF status exchange, or None without
    data parallelism or without Gloo process groups (known-depth criteria, the only ones the
    config builds, never exchange status). With the loop parameter store the grid disables
    dev's Gloo groups: a loop-owned Gloo group over the full data-parallel ranks."""
    if not (torch.distributed.is_initialized() and mpu.model_parallel_is_initialized()):
        return None
    if getattr(args, "loop_param_store_shard_size", 1) > 1:
        from megatron.training.loop_param_store_setup import loop_rsbf_status_gloo_group

        return loop_rsbf_status_gloo_group(args)
    if mpu.get_data_parallel_world_size() <= 1 or not getattr(
        args, "use_gloo_process_groups", True
    ):
        return None
    return mpu.get_data_parallel_group_gloo(with_context_parallel=False)


def reduces_grads_during_backward(model_chunk) -> bool:
    """Whether ``model_chunk`` reduces gradients from its backward hooks, so the schedule must
    wrap every microbatch but the last in its ``no_sync()`` (``config.no_sync_func``).

    MFSDP v2 always reduces gradients during backward -- that is how FSDP shards them -- and
    defers only the DP-outer axis to the last microbatch, so it needs no_sync_func to know which
    backward that is. Without it every backward finalizes that axis, the accumulation buffer is
    dropped, and only the last microbatch's gradient survives.

    DDP and MFSDP v1 reduce during backward when their ``ddp_config.overlap_grad_reduce`` is on.
    That is the wrapper's config, not ``args.overlap_grad_reduce``: MFSDP v1 turns it on itself
    for the gradient-sharding strategies (``optim_grads`` / ``optim_grads_params``,
    ``MegatronFSDP.__init__``). There it reduces over DP-Outer (HSDP / HFSDP) only in the
    backward it sees as the last microbatch's (``is_last_microbatch``, set by ``no_sync()``
    on exit), so without no_sync_func the DP-Outer reduction never runs and every instance
    steps on its own instance's gradient sum.
    """
    if isinstance(model_chunk, FullyShardedDataParallelV2):
        return True
    if isinstance(model_chunk, (FullyShardedDataParallelV1, DDP)):
        return bool(model_chunk.ddp_config.overlap_grad_reduce)
    return False


def train(
    forward_step_func,
    model,
    optimizer,
    opt_param_scheduler,
    train_data_iterator,
    config,
    checkpointing_context,
    *,
    next_train_iterator: Callable[[int, Any], Any],
    run_eval: Callable[..., None],
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[ProcessGroupCollection | MultiModuleProcessGroupCollection] = None,
    callback_manager: CallbackManager | None = None,
    tensor_metric_observer: _TensorMetricObserverCallback | None = None,
    run_train_loop_without_updates: bool = False,
    suppress_microbatch_rampup_handling: bool = False,
):
    """Training function: run train_step desired number of times, run validation, checkpoint.

    next_train_iterator(iteration, current_iterator): callback returning the iterator to
        consume this iteration, starting from train_data_iterator; the dataloader path returns
        current_iterator, a rollout source rebuilds it on its own schedule.
    run_eval(prefix=, iteration=, verbose=, write_to_tensorboard=): callback that runs
        validation at the eval points.
    p2p_communicator: optional communicator forwarded to the schedule for cross-grid P2P; None
        preserves the default behavior.
    pg_collection: optional carrier forwarded to the schedule for the cross-grid case; None
        preserves the default behavior.
    tensor_metric_observer: optional callback forwarded to each training step.
    run_train_loop_without_updates: take no optimizer steps.
    suppress_microbatch_rampup_handling: skip the automatic checkpoint on mid-loop microbatch
        changes (for data sources that reconfigure microbatches every iteration).
    """
    callback_manager = normalize_callbacks(callback_manager)
    args = get_args()
    # Temporary args/config duplication during the training-loop refactor:
    # migrated settings use config; remaining settings still use legacy args.
    cfg = get_run_config()
    if config.pipeline_model_parallel_prewarm and (
        cfg.ddp.use_megatron_fsdp or isinstance(cfg.ddp, TorchFullyShardedDataParallelConfig)
    ):
        raise ValueError(
            "pipeline_model_parallel_prewarm does not support Megatron-FSDP or Torch-FSDP2 "
            "because it bypasses the FSDP module hooks. Disable pipeline_model_parallel_prewarm "
            "when using FSDP."
        )

    timers = get_timers()
    train_state = get_train_state()

    fault_injector_config = cfg.fault_tolerance.fault_injector

    _maybe_raise_workload_exception = None
    if fault_injector_config is not None and (
        fault_injector_config.fault_injector_ranks is not None
        or fault_injector_config.fault_injector_num_ranks is not None
    ):
        from megatron.core.fault_injector import (
            maybe_raise_workload_exception as _maybe_raise_workload_exception,
        )
        from megatron.core.fault_injector import (
            setup_fault_injection,
            should_setup_fault_injection_at_iteration,
            should_setup_fault_injection_at_start,
        )

        if should_setup_fault_injection_at_start(fault_injector_config):
            setup_fault_injection(fault_injector_config)

    lang_pgc = (
        pg_collection.get_language_model_collection()
        if isinstance(pg_collection, MultiModuleProcessGroupCollection)
        and pg_collection.has_language_model()
        else None
    )

    def _dp_world_size():
        # Independent-sequence degree, which can differ from the weight-replica degree.
        if lang_pgc is not None:
            sample_group = getattr(lang_pgc, "dp_gtp_remat", None)
            if sample_group is None:
                if cfg.model.transformer.gtp_remat_num_sequence_shards == 1:
                    return lang_pgc.dp.size() * cfg.model.transformer.gtp_weight_remat_size
                raise ValueError("Language process groups must include dp_gtp_remat")
            return sample_group.size()
        if mpu.model_parallel_is_initialized():
            return mpu.get_data_parallel_world_size()
        # Bootstrap fallback before process groups are initialized.
        return cfg.get_batch_parallel_size()

    energy_monitor = get_energy_monitor()
    one_logger = get_one_logger()

    if cfg.profiling.run_workload_inspector_server:
        try:
            import threading

            from workload_inspector.utils.webserver import run_server

            threading.Thread(
                target=run_server, daemon=True, args=(torch.distributed.get_rank(),)
            ).start()
        except ModuleNotFoundError:
            print_rank_0("workload inspector module not found.")

    # Write args to tensorboard
    write_args_to_tensorboard()

    # Turn on training mode which enables dropout.
    for model_module in model:
        model_module.train()

    model_pg_collection = get_attr_wrapped_model(model[0], "pg_collection")

    # Tracking loss.
    total_loss_dict = {}
    if getattr(args, "loop_architecture", "none") != "none":
        # Loop FLOPs share the log interval of total_loss_dict; start it empty too.
        args._loop_flops_in_log_interval = 0.0

    # Iterations.
    iteration = train_state.iteration
    # Make sure rerun_state_machine has the right iteration loaded from checkpoint.
    rerun_state_machine = get_rerun_state_machine()
    if rerun_state_machine.current_iteration != iteration:
        print_rank_0(
            f"Overwriting rerun_state_machine.current_iteration from "
            f"{rerun_state_machine.current_iteration} to {iteration}..."
        )
        rerun_state_machine.current_iteration = iteration

    # Track E2E metrics at the start of training.
    one_logger_utils.on_train_start(
        iteration=iteration,
        consumed_train_samples=train_state.consumed_train_samples,
        train_samples=cfg.train.train_samples,
        seq_length=args.seq_length,
        train_iters=cfg.train.train_iters,
        save=cfg.checkpoint.save,
        async_save=cfg.checkpoint.async_save,
        log_throughput=cfg.logger.log_throughput,
        num_floating_point_operations_so_far=train_state.num_floating_point_operations_so_far,
    )

    # Setup some training config params.
    config.grad_scale_func = optimizer.scale_loss if optimizer is not None else None
    config.timers = timers
    if reduces_grads_during_backward(model[0]):
        assert config.no_sync_func is None, (
            'When overlap_grad_reduce is True, config.no_sync_func must be None; '
            'a custom no_sync_func is not supported when overlapping grad-reduce'
        )
        config.no_sync_func = [model_chunk.no_sync for model_chunk in model]
        if len(model) == 1:
            config.no_sync_func = config.no_sync_func[0]
        if cfg.dist.align_grad_reduce:
            config.grad_sync_func = [model_chunk.start_grad_sync for model_chunk in model]
            if len(model) == 1:
                config.grad_sync_func = config.grad_sync_func[0]
    if cfg.optimizer.overlap_param_gather and cfg.ddp.align_param_gather:
        config.param_sync_func = [model_chunk.start_param_sync for model_chunk in model]
        if len(model) == 1:
            config.param_sync_func = config.param_sync_func[0]
    # Preserve a builder-installed finalize hook; only default it when unset.
    if config.finalize_model_grads_func is None:
        config.finalize_model_grads_func = finalize_model_grads

    if cfg.logger.log_energy:
        energy_monitor.setup()
        energy_monitor.resume()

    timers('interval-time', log_level=0).start(barrier=True)
    print_datetime('before the start of training step')

    # GPU sniff test at start of training.
    if cfg.train.gpu_sniff_test_interval is not None:
        _run_gpu_sniff_test('before training', span_name='megatron.startup.sniff_test')

    # Initialize router trace if requested.  The tracer attaches forward hooks
    # to all TopKRouter modules and writes one JSONL record per (iteration,
    # layer).  advance_step() is called at the end of each train_step().
    if cfg.logger.moe_routing_trace_path:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        max_steps = cfg.logger.moe_routing_trace_max_training_iters or cfg.train.train_iters
        init_moe_router_tracer(
            output_dir=cfg.logger.moe_routing_trace_path,
            max_steps=max_steps,
            rank=rank,
            training_mode=True,
            capture_hidden_states=cfg.logger.moe_routing_trace_capture_hidden_states,
            capture_logits=cfg.logger.moe_routing_trace_capture_logits,
            dump_router_weights=cfg.logger.moe_routing_trace_dump_weights,
        )
        get_moe_router_tracer().register_hooks(model)

    report_memory_flag = True
    pre_hook_enabled = False
    should_exit = False
    exit_code = 0
    is_first_iteration = True

    if cfg.train.manual_gc:
        # Disable the default garbage collector and perform the collection manually.
        # This is to align the timing of garbage collection across ranks.
        assert (
            cfg.train.manual_gc_interval >= 0
        ), 'Manual garbage collection interval should be larger than or equal to 0'
        gc.disable()
        gc.collect()

    # Singleton initialization of straggler detector.
    if cfg.straggler is not None and cfg.straggler.log_straggler:
        global stimer
        world = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        mmcnt = cfg.straggler.straggler_minmax_count
        stimer.configure(
            world,
            rank,
            mmcnt=mmcnt,
            enabled=not cfg.straggler.disable_straggler_on_startup,
            port=cfg.straggler.straggler_ctrlr_port,
        )
    num_floating_point_operations_since_last_log_event = 0.0

    num_microbatches = get_num_microbatches()
    global_batch_size = get_current_global_batch_size()
    eval_duration = 0.0
    eval_iterations = 0
    # Wrap forward_backward_func for Full iteration CUDA graph
    forward_backward_func = get_forward_backward_func(schedule_pg_collection=pg_collection)
    # Hybrid loop with per-sample exit: training steps run through the RSBF executor (the
    # wrappers below cannot apply; the helper checks).
    loop_rsbf_schedule = get_loop_rsbf_forward_backward_func(config, args)
    if loop_rsbf_schedule is not None:
        forward_backward_func = loop_rsbf_schedule
        # Data-parallel ranks are the executor's EUs; online exit criteria and plan checks
        # exchange over a Gloo group of the same ranks.
        loop_rsbf_schedule.configure(status_group=loop_rsbf_status_group(args))
    # Hybrid loop over pipeline stages: the interleaved schedule over the round views (the
    # wrappers below cannot apply; the helper and the ring config rules check).
    loop_ring_schedule = get_loop_ring_forward_backward_func(config, args)
    if loop_ring_schedule is not None:
        forward_backward_func = loop_ring_schedule
    if getattr(cfg.model.transformer, "gtp_visit_prefetch", False):
        forward_backward_func = _with_gtp_visit_prefetch(
            forward_backward_func, torch.distributed.group.WORLD
        )
    if cfg.model.transformer.cuda_graph_impl == "full_iteration":
        thd_batch_preparation_fn = None
        if args.sequence_packing_scheduler is not None:
            # THD full-iteration graphs require every packed microbatch to be
            # canonicalized to graph-static shapes outside the captured region
            # (this path issues TP broadcasts), and a fixed num_microbatches
            # per step (enforced via the wrapper's capture signature).
            thd_pg_collection = _resolve_thd_static_batch_pg_collection(
                pg_collection, model_pg_collection
            )
            thd_batch_preparation_fn = functools.partial(
                prepare_thd_static_batch_for_full_iteration_cuda_graph,
                config=config,
                vpp_size=config.virtual_pipeline_model_parallel_size,
                pg_collection=thd_pg_collection,
            )
        forward_backward_func = FullCudaGraphWrapper(
            forward_backward_func,
            cuda_graph_warmup_steps=cfg.model.transformer.cuda_graph_warmup_steps,
            use_single_mempool=config.cuda_graph_use_single_mempool,
            batch_preparation_fn=thd_batch_preparation_fn,
            require_global_static_metadata_consensus=config.cuda_graph_static_dynamic_cp,
        )
    # Wrap forward_backward_func for overflow handling with moe_expert_rank_capacity_factor
    if cfg.model.transformer.moe_expert_rank_capacity_factor is not None and loop_rsbf_schedule is None:
        copy_main_params = (
            cfg.optimizer.reuse_grad_buf_for_mxfp8_param_ag and cfg.optimizer.overlap_param_gather
        )
        forward_backward_func = PagedStashRunner(
            config, copy_main_params, model, optimizer, forward_backward_func
        )
    if cfg.optimizer.optimizer_cuda_graph:
        optimizer.step = OptimizerCudaGraphWrapper(
            optimizer.step,
            cuda_graph_warmup_steps=cfg.model.transformer.cuda_graph_warmup_steps,
            use_single_mempool=config.cuda_graph_use_single_mempool,
        )

    def get_e2e_base_metrics():
        """Get base metrics values for one-logger to calculate E2E tracking metrics."""
        num_floating_point_operations_since_current_train_start = (
            train_state.num_floating_point_operations_so_far
            - train_state.resume_num_floating_point_operations
        )
        return {
            'iteration': iteration,
            'train_duration': timers('interval-time').active_time(),
            'eval_duration': eval_duration,
            'eval_iterations': eval_iterations,
            'total_flops_since_current_train_start': num_floating_point_operations_since_current_train_start,
            'num_floating_point_operations_so_far': train_state.num_floating_point_operations_so_far,
            'consumed_train_samples': train_state.consumed_train_samples,
            'world_size': cfg.get_model_world_size(),
            'seq_length': args.seq_length,
        }

    # Cache into one-logger for callback.
    if one_logger:
        with one_logger.get_context_manager():
            one_logger.store_set('get_e2e_base_metrics', get_e2e_base_metrics)

    prof = None
    nsys_nvtx_context = None  # reference to context for nsys profiling, so it can be cleaned up
    if cfg.profiling.use_pytorch_profiler and (
        len(cfg.profiling.profile_ranks) == 0
        or torch.distributed.get_rank() in cfg.profiling.profile_ranks
    ):
        if cfg.profiling.pytorch_profiler_collect_chakra:
            et_dir = Path(f"{cfg.logger.tensorboard_dir}/../chakra")
            et_dir.mkdir(parents=True, exist_ok=True)
            et = torch.profiler.ExecutionTraceObserver().register_callback(
                f"{et_dir}/rank-{torch.distributed.get_rank()}.json.gz"
            )
        else:
            et = None

        def trace_handler(p):
            profile_dir = Path(f"{cfg.logger.tensorboard_dir}/../torch_profile")
            profile_dir.mkdir(parents=True, exist_ok=True)
            p.export_chrome_trace(f"{profile_dir}/rank-{torch.distributed.get_rank()}.json.gz")

        prof = torch.profiler.profile(
            schedule=torch.profiler.schedule(
                wait=max(cfg.profiling.profile_step_start - 1, 0),
                warmup=1 if cfg.profiling.profile_step_start > 0 else 0,
                active=cfg.profiling.profile_step_end - cfg.profiling.profile_step_start,
                repeat=1,
            ),
            on_trace_ready=trace_handler,
            record_shapes=cfg.profiling.pytorch_profiler_collect_shapes,
            with_stack=cfg.profiling.pytorch_profiler_collect_callstack,
            execution_trace_observer=et,
        )
        prof.start()

    start_iteration = iteration
    # Disable forward pre-hook to start training to ensure that errors in checkpoint loading
    # or random initialization don't propagate to all ranks in first all-gather (which is a
    # no-op if things work correctly).
    if should_disable_forward_pre_hook(args, optimizer):
        disable_forward_pre_hook(model, param_sync=False)
        # Also remove param_sync_func temporarily so that sync calls made in
        # `forward_backward_func` are no-ops.
        param_sync_func = config.param_sync_func
        config.param_sync_func = None
        pre_hook_enabled = False
    # Also, check weight hash across DP replicas to be very pedantic. This hashes
    # every parameter and all-reduces across DP replicas + a barrier -- it's
    # typically the dominant cost of the train() preamble, so it gets its own
    # span (parented to megatron.startup, still open here).
    if cfg.train.check_weight_hash_across_dp_replicas_interval is not None:
        with _otel_managed_span('job', 'megatron.startup.weight_hash_check', is_goodput_span=True):
            assert check_param_hashes_across_dp_replicas(
                model, cross_check=True
            ), "Parameter hashes not matching across DP replicas"
            torch.distributed.barrier()
        print_rank_0(f">>> Weight hashes match after {iteration} iterations...")

    if config.pipeline_model_parallel_prewarm:
        prewarm_pipeline_model_parallel(
            model=model,
            config=config,
            seq_length=args.seq_length,
            micro_batch_size=cfg.train.micro_batch_size,
            optimizers=[optimizer],
            pg_collection=model_pg_collection,
        )

    # Initialize CUDA Graphs helper.
    if cfg.model.transformer.cuda_graph_impl == "transformer_engine":
        cuda_graph_helper = TECudaGraphHelper(
            model=model,
            config=config,
            seq_length=args.seq_length,
            micro_batch_size=cfg.train.micro_batch_size,
            optimizers=[optimizer],
            pg_collection=model_pg_collection,
            thd_sequence_length_upper_bound=_get_thd_sequence_length_upper_bound(args),
        )

    # OTel: everything above in train() (the preamble: weight-hash check, sniff
    # test, cuda-graph helper init) was init and parented to megatron.startup, which
    # stayed open through it. Close startup now; the steady-state loop below is
    # emitted as one megatron.train span per interval (see
    # _reroot_otel_interval), not one umbrella. _start_otel_train_span just arms the
    # per-interval counter; the first loop pass opens the first block.
    _end_otel_startup_span()
    _start_otel_train_span()

    # Last report before the loop. Weights, optimizer state, any loaded checkpoint and the
    # symmetric-memory pools are all resident by now, so a run that OOMs on iteration 1 still
    # has a number to line up against a healthy run. CUDA graph pools are captured later.
    report_memory(
        "(before first iteration)", process_group=_get_memory_report_dp_group(model_pg_collection)
    )

    def _finished_training(iteration):
        return (cfg.train.train_iters and iteration >= cfg.train.train_iters) or (
            cfg.train.train_samples
            and train_state.consumed_train_samples >= cfg.train.train_samples
        )

    callback_manager.trigger("on_train_start")

    # Run training iterations till done.
    while not _finished_training(iteration):
        # At each checkpoint-interval boundary, re-root into a new trace so this
        # pass's iteration + (this interval's) checkpoint/eval/sniff form one compact
        # trace instead of accreting into a run-long one. Must be the first thing in
        # the pass so everything below nests under the current interval root.
        _maybe_reroot_otel_interval()
        if (cfg.profiling.use_nsys_profiler or cfg.profiling.use_pytorch_profiler) and (
            len(cfg.profiling.profile_ranks) == 0
            or torch.distributed.get_rank() in cfg.profiling.profile_ranks
        ):
            # Enable NVTX range when profiling starts and nvtx_ranges is set.
            if iteration == cfg.profiling.profile_step_start and cfg.profiling.nvtx_ranges:
                configure_nvtx_profiling(True)
            if cfg.profiling.use_pytorch_profiler:
                prof.step()
            elif iteration == cfg.profiling.profile_step_start:
                torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
                if cfg.profiling.record_shapes:
                    nsys_nvtx_context = torch.autograd.profiler.emit_nvtx(
                        record_shapes=cfg.profiling.record_shapes
                    )
                    nsys_nvtx_context.__enter__()

        # Fault-tolerance heartbeat at the top of the loop -- uninstrumented
        # main-thread work that sits in the post-checkpoint gap alongside the
        # exit-duration barrier.
        with _otel_managed_span(
            'checkpoint', 'megatron.checkpoint.ft_heartbeat', is_goodput_span=True
        ):
            ft_integration.on_checkpointing_start()
        # Non-blocking finalize of the *previous* async checkpoint, on the
        # training critical path -- this is the "exposed" cost the async save
        # imposes back on the loop (the flip side of the background write span
        # on the worker), and shows up as a per-iteration gap near checkpoint
        # boundaries. Cheap most iterations, blocks when finalizing.
        with _otel_managed_span(
            'checkpoint', 'megatron.checkpoint.save.finalize', is_goodput_span=True
        ):
            maybe_finalize_async_save(blocking=False)
        ft_integration.on_checkpointing_end(is_async_finalization=True)
        # Update the timeout for all process groups after initialization
        # We update the timeout after the first successful iteration,
        # which takes longer than others usually
        if (
            cfg.dist.distributed_timeout_seconds_after_init is not None
            and iteration == start_iteration + 1
        ):
            # TODO: some dynamic timeout setting is required
            # based on the iteration time considering interval-based steps (e.g. eval, checkpoint)
            # e.g. timeout for normal iterations vs timeout for iterations with checkpoint
            # this timeout is triggered when there's no collective communication
            # for the duration of timeout
            update_pg_timeout(timedelta(seconds=cfg.dist.distributed_timeout_seconds_after_init))
        # Update number of microbatches first without consistency check to decide if a
        # checkpoint should be saved. If the global batch size or the number of microbatches is
        # different from the previous iteration, save a checkpoint. Then run consistency check
        # to make sure training configuration is still valid.
        update_num_microbatches(
            train_state.consumed_train_samples, consistency_check=False, verbose=True
        )
        # A batch-size transition saves a checkpoint and exits for a relaunch unless suppressed.
        # The sequence-packing scheduler intentionally reconfigures microbatches every step,
        # so its microbatch changes never trigger the automatic checkpoint either.
        if iteration != 0 and is_batch_size_transition(
            num_microbatches, global_batch_size, cfg.train.step_batch_size_schedule is not None
        ):
            if suppress_microbatch_rampup_handling or args.sequence_packing_scheduler is not None:
                print_rank_0(
                    f"Skipping automatic checkpoint at iteration {iteration} "
                    f"(microbatch change: {num_microbatches} -> {get_num_microbatches()})"
                )
            else:
                assert get_current_global_batch_size() > global_batch_size, (
                    f"Global batch size should not decrease; "
                    f"going from {global_batch_size} to {get_current_global_batch_size()}"
                )
                if cfg.checkpoint.save is not None:
                    print_rank_0(
                        "[StepBatchsizeNumMicroBatchesCalculator] Reached batch size "
                        "transition, saving checkpoint before exiting."
                    )
                    save_checkpoint_and_time(
                        iteration,
                        model,
                        optimizer,
                        opt_param_scheduler,
                        train_state.num_floating_point_operations_so_far,
                        checkpointing_context,
                        train_data_iterator=train_data_iterator,
                        callback_manager=callback_manager,
                    )
                    print_rank_0(
                        "[StepBatchsizeNumMicroBatchesCalculator] Checkpoint saved, "
                        "exiting so the run can be relaunched at the new batch size."
                    )
                    # Break here rather than leaving it to the `should_exit` check further
                    # down the loop body, which sits after train_step and would run one more
                    # iteration at the new microbatch count before stopping.
                    should_exit = True
                    break
                print_rank_0(
                    "[StepBatchsizeNumMicroBatchesCalculator] Reached batch size "
                    "transition but --save is unset, so there is no checkpoint to "
                    "relaunch from; continuing at the new batch size."
                )
        num_microbatches = get_num_microbatches()
        global_batch_size = get_current_global_batch_size()
        update_num_microbatches(
            train_state.consumed_train_samples, consistency_check=True, verbose=True
        )

        # Capture CUDA Graphs. One-off, at the warmup-step boundary -- the actual
        # graph capture (create_cudagraphs) is a notable one-time cost worth its
        # own span, distinct from the megatron.train.iteration spans around it.
        if (
            cfg.model.transformer.cuda_graph_impl == "transformer_engine"
            and not cuda_graph_helper.capture_finished()
            and iteration - start_iteration == cfg.model.transformer.cuda_graph_warmup_steps
        ):
            with _otel_managed_span(
                'job',
                'megatron.train.cuda_graph_capture',
                is_goodput_span=True,
                **{'megatron.iteration': iteration},
            ):
                if cfg.model.transformer.cuda_graph_warmup_steps > 0 and should_disable_forward_pre_hook(
                    args, optimizer
                ):
                    disable_forward_pre_hook(model, param_sync=False)
                cuda_graph_helper.create_cudagraphs()
                if cfg.model.transformer.cuda_graph_warmup_steps > 0 and should_disable_forward_pre_hook(
                    args, optimizer
                ):
                    enable_forward_pre_hook(model)
                    cuda_graph_helper.cuda_graph_set_manual_hooks()
            if isinstance(forward_backward_func, PagedStashRunner):
                forward_backward_func.mark_te_graph_captured(num_microbatches)

        # Completely skip iteration if needed.
        if (iteration + 1) in cfg.train.iterations_to_skip:
            assert (
                getattr(config, "sequence_packing_scheduler", None) is None
            ), "Sequence packing scheduler is not supported in skip iteration mode"
            # Dummy train_step to fast forward train_data_iterator.
            dummy_train_step(train_data_iterator)
            if iteration == start_iteration:
                start_iteration = iteration + 1
            train_state.iteration += 1
            iteration = train_state.iteration
            batch_size = _dp_world_size() * cfg.train.micro_batch_size * get_num_microbatches()
            train_state.consumed_train_samples += batch_size
            train_state.skipped_train_samples += batch_size
            continue

        # The data hook may replace the iterator each iteration; the dataloader path keeps it.
        train_data_iterator = next_train_iterator(iteration, train_data_iterator)

        if run_train_loop_without_updates:
            # Rollout-only: the data hook collected this iteration's rollouts; no optimizer step.
            loss_dict = {}
            skipped_iter = 0
            should_checkpoint = False
            should_exit = False
            exit_code = 0
            grad_norm = 0.0
            num_zeros_in_grad = 0
            max_attention_logit = None
            num_microbatches = get_num_microbatches()
            seqlen_sum_this_global_batch = None
            seqlen_squared_sum_this_global_batch = None
            samples_seen_in_iteration = None
            scheduled_num_microbatches = get_num_microbatches()
            _step_span = None
        else:

            callback_manager.trigger("on_train_step_start")

            # OTel: dedicated span for the first iteration actually executed in this
            # process (post checkpoint-resume, post iteration-skip) — not iteration 1,
            # just the first one that runs. Kept separate from the per-step span below
            # since it captures one-off warmup costs (compilation, CUDA graph capture,
            # prefetch) that steady-state iterations don't pay.
            _first_iter_span_cm = (
                _otel_managed_span(
                    'first_iteration',
                    'megatron.train.first_iteration',
                    is_goodput_span=True,
                    **{'megatron.iteration': iteration},
                )
                if is_first_iteration
                else nullcontext()
            )
            # OTel: optional per-step span wrapping the real train_step.
            with (
                _first_iter_span_cm,
                _otel_managed_span(
                    'step',
                    'megatron.train.iteration',
                    is_goodput_span=True,
                    **{'megatron.iteration': iteration},
                ) as _step_span,
            ):
                # Iterations that run the periodic router tensor-metrics reduction are timed
                # under a separate, generous section so their (potentially minutes-long) cost is
                # not charged to the tight "step" hang-detection timeout.
                ft_integration.on_training_step_start(
                    is_tensor_metrics_iteration=(
                        tensor_metric_observer is not None
                        and hasattr(tensor_metric_observer, "has_due_metrics")
                        and tensor_metric_observer.has_due_metrics(iteration)
                    )
                )
                if loop_rsbf_schedule is not None:
                    # Sampled depths are keyed by (seed, iteration, global sample index).
                    loop_rsbf_schedule.set_iteration(iteration)
                if loop_ring_schedule is not None:
                    loop_ring_schedule.set_iteration(iteration)
                (
                    loss_dict,
                    skipped_iter,
                    should_checkpoint,
                    should_exit,
                    exit_code,
                    grad_norm,
                    num_zeros_in_grad,
                    max_attention_logit,
                    num_microbatches,
                    seqlen_sum_this_global_batch,
                    seqlen_squared_sum_this_global_batch,
                    samples_seen_in_iteration,
                    scheduled_num_microbatches,
                ) = train_step(
                    forward_step_func,
                    train_data_iterator,
                    model,
                    optimizer,
                    opt_param_scheduler,
                    config,
                    forward_backward_func,
                    iteration=iteration,
                    pg_collection=pg_collection,
                    p2p_communicator=p2p_communicator,
                    tensor_metric_observer=tensor_metric_observer,
                )
                ft_integration.on_training_step_end()
                if _maybe_raise_workload_exception is not None and iteration != start_iteration:
                    _maybe_raise_workload_exception()
                # Fault delay timing can start at the end of iteration N. Self-firing faults
                # (signals, GIL, GPU) may then manifest in iteration N or N+1 depending on the
                # configured delay; workload-exception faults manifest on a later poll.
                if (
                    _maybe_raise_workload_exception is not None
                    and should_setup_fault_injection_at_iteration(fault_injector_config, iteration)
                ):
                    setup_fault_injection(fault_injector_config)
                if _step_span is not None:
                    _otel_safe_set_attrs(_step_span, {'megatron.skipped': bool(skipped_iter)})

            callback_manager.callback_context.loss_dict = loss_dict
            callback_manager.callback_context.grad_norm = grad_norm
            callback_manager.callback_context.skipped_iter = bool(skipped_iter)
            callback_manager.trigger("on_train_step_end")

        if should_checkpoint:
            save_checkpoint_and_time(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                train_state.num_floating_point_operations_so_far,
                checkpointing_context,
                train_data_iterator=train_data_iterator,
                callback_manager=callback_manager,
            )
        if should_exit:
            break

        # Enable forward pre-hooks after first set of forward and backward passes.
        # When running in fp16, skip all NaN iterations until steady-state loss scaling value
        # is reached.
        if iteration == start_iteration:
            if skipped_iter:
                # Only enable forward pre-hook after a training step has successfully run. Relevant
                # for fp16 codepath where first XX iterations are skipped until steady-state loss
                # scale value is reached.
                start_iteration = iteration + 1
            else:
                # Enable forward pre-hook after training step has successfully run. All subsequent
                # forward passes will use the forward pre-hook / `param_sync_func` in
                # `forward_backward_func`. One-time (iteration == start_iteration)
                # param-gather pre-hook re-enable -- runs between the train_step
                # and train_log spans on the first iteration only, which is
                # exactly the ~1.8s post-first-iteration gap.
                if should_disable_forward_pre_hook(args, optimizer):
                    with _otel_managed_span(
                        'first_iteration', 'megatron.train.forward_pre_hook', is_goodput_span=True
                    ):
                        enable_forward_pre_hook(model)
                    config.param_sync_func = param_sync_func
                    pre_hook_enabled = True
                    # Set the manual hooks here since it's not set right after the capturing.
                    if (
                        cfg.model.transformer.cuda_graph_impl == "transformer_engine"
                        and cfg.model.transformer.cuda_graph_warmup_steps == 0
                    ):
                        assert (
                            cuda_graph_helper.capture_finished()
                        ), "CUDA Graph capture should have been finished."
                        cuda_graph_helper.cuda_graph_set_manual_hooks()

        train_state.iteration += 1
        iteration = train_state.iteration

        # Cross-rank agreement on Triton autotune choices, at the cadence
        # AutotunePolicy.verify_every asks for. Off by default; a step boundary
        # is where every rank arrives, which the collective inside requires.
        maybe_verify_choices(iteration)

        # If requested, manually register FSDP communication buffers after a short warmup.
        if (
            cfg.ddp.fsdp_manual_registration
            and cfg.ddp.nccl_ub
            and cfg.ddp.use_megatron_fsdp
            and iteration == start_iteration + 1
        ):
            for model_chunk in model:
                if isinstance(
                    model_chunk, (FullyShardedDataParallelV1, FullyShardedDataParallelV2)
                ) and getattr(model_chunk.ddp_config, "fsdp_manual_registration", False):
                    param_and_grad_buffer = getattr(model_chunk, "param_and_grad_buffer", None)
                    if param_and_grad_buffer is not None:
                        param_and_grad_buffer.manual_buffer_registration()

        if samples_seen_in_iteration is not None:
            iteration_sequences = samples_seen_in_iteration
        else:
            batch_size = _dp_world_size() * cfg.train.micro_batch_size * get_num_microbatches()
            iteration_sequences = batch_size

        # Update consumed samples (always means sequences now)
        train_state.consumed_train_samples += iteration_sequences

        # Use iteration_sequences as batch_size for floating point operations
        batch_size = iteration_sequences

        num_skipped_samples_in_batch = (
            get_current_global_batch_size() - get_current_running_global_batch_size()
        )
        if cfg.train.decrease_batch_size_if_needed:
            assert num_skipped_samples_in_batch >= 0
        else:
            assert num_skipped_samples_in_batch == 0
        train_state.skipped_train_samples += num_skipped_samples_in_batch
        # Drain the per-iteration packed-sequence stats so the FLOPs computation
        # reflects THD per-chunk causal attention AND excludes padding tokens
        # from token-linear work. Returns ``(None, None)`` for unpacked BSHD
        # runs (no collective issued), letting ``num_floating_point_operations``
        # fall back to its closed-form defaults.
        total_real_tokens_in_batch, seqlen_squared_sum_in_batch = (
            consume_seqlen_stats_in_iteration()
        )
        packed_sequence_stats = None
        if cfg.logger.log_packed_sequence_stats:
            if cfg.model.transformer.sequence_packing_scheduler is not None:
                # The scheduler counted original documents before CP sharding,
                # VPP replay and tail padding. These totals are already global.
                packed_sequence_stats = {
                    "packed_sequence/total_tokens": total_real_tokens_in_batch,
                    "packed_sequence/seqlen_squared_sum": seqlen_squared_sum_in_batch,
                    "packed_sequence/input_samples": iteration_sequences,
                }
                if iteration % cfg.logger.log_interval == 0:
                    print_rank_last(
                        f"packed sequence stats iteration {iteration}: "
                        f"tokens={total_real_tokens_in_batch} "
                        f"squared_lengths={seqlen_squared_sum_in_batch} "
                        f"input_samples={iteration_sequences}"
                    )
            else:
                packed_sequence_stats = consume_packed_sequence_stats_in_iteration()
        (
            vision_total_tokens_in_batch,
            vision_seqlen_squared_sum_in_batch,
            vision_merged_tokens_in_batch,
        ) = consume_vision_model_flops_stats(getattr(args, "count_vision_model_flops", False))
        if getattr(args, "loop_architecture", "none") != "none":
            args._loop_flops_in_batch = (
                batch_size
                * args.seq_length
                * sum(
                    float(loss_dict.get(f"loop {phase} flops per token", 0.0))
                    for phase in ("forward", "backward", "recompute")
                )
            )
            # training_log divides by the interval's iteration count and resets this.
            args._loop_flops_in_log_interval = (
                getattr(args, "_loop_flops_in_log_interval", 0.0) + args._loop_flops_in_batch
            )
        if loop_rsbf_schedule is not None:
            # The step's realized exit-depth histogram (host data of every rank, no sync):
            # args attributes for training_log, and the JSONL line of the cost-model reruns.
            from megatron.training.loop_rsbf_planning import record_loop_exit_histogram

            record_loop_exit_histogram(args, loop_rsbf_schedule, model, iteration)
        elif (getattr(args, "loop_exit_criterion", None) == "online"
              and args.loop_schedule == "standard"):
            from megatron.training.loop_online_standard import record_online_step

            record_online_step(
                args, model, iteration, train_state.consumed_train_samples - iteration_sequences,
                iteration_sequences,
            )
        if loop_ring_schedule is not None:
            # G1 every step (the step's own round counters, reduced by the schedule) and, at
            # log steps, the max-over-ranks memory line (a collective on every rank).
            from megatron.training.loop_ring_report import log_loop_ring_step

            log_loop_ring_step(args, loop_ring_schedule, iteration)
        if getattr(args, "loop_carrier_diagnostics", "off") == "full":
            # Every rank, every step; collects at the TensorBoard interval (a DP collective).
            from megatron.training.loop_diagnostics import record_loop_carrier_diagnostics

            record_loop_carrier_diagnostics(args, model, iteration)
        num_floating_point_operations_in_batch = num_floating_point_operations(
            cfg.model,
            batch_size,
            sequence_length=args.decoder_seq_length if args.decoder_seq_length is not None else args.seq_length,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
            vision_total_tokens_in_batch=vision_total_tokens_in_batch,
            vision_seqlen_squared_sum_in_batch=vision_seqlen_squared_sum_in_batch,
            vision_merged_tokens_in_batch=vision_merged_tokens_in_batch,
            vision_args=args,
            loop_flops_in_batch=getattr(args, "_loop_flops_in_batch", None),
        )
        num_floating_point_operations_since_last_log_event += num_floating_point_operations_in_batch
        train_state.num_floating_point_operations_so_far += num_floating_point_operations_in_batch

        # OTel: super-span over the whole post-step REPORTING block (loss-scale
        # sync, param-norm reduction, throughput/tensorboard/wandb logging). One
        # goodput span that captures ALL the exposed reporting overhead --
        # including the loss_scale.item() device sync and misc bookkeeping that
        # would otherwise be dark -- WITHOUT instrumenting each line. params_norm
        # and train.log nest under it; its own uninstrumented time is the blank
        # you'd otherwise see. start_span + attach (no re-indent); closed after
        # training_log below.
        _report_span = None
        _report_token = None
        if _otel_sg_enabled('step'):
            from opentelemetry import context as _octx
            from opentelemetry import trace as _otr

            _report_span = get_telemetry().tracer.start_span('megatron.train.iteration_report')
            _otel_mark_goodput(_report_span)
            _report_token = _octx.attach(_otr.set_span_in_context(_report_span))
        try:

            # Logging.
            if optimizer is not None and not optimizer.is_stub_optimizer:
                # First .item() after the train_step: a device sync draining the
                # iteration's pending GPU queue (captured under iteration_report).
                loss_scale = optimizer.get_loss_scale().item()
            else:
                loss_scale = 1.0
            params_norm = None
            embedding_min_norm_metrics = None

            if (
                getattr(args, "embedding_min_norm", None) is not None
                and iteration % cfg.logger.log_interval == 0
            ):
                embedding_min_norm_metrics = _consume_embedding_min_norm_metrics(optimizer)
                writer = get_tensorboard_writer()
                if writer:
                    for name, value in embedding_min_norm_metrics.items():
                        writer.add_scalar(name, value, iteration)
                wandb_writer = get_wandb_writer()
                if wandb_writer:
                    wandb_writer.log(embedding_min_norm_metrics, iteration)

            if _should_compute_params_norm(args, iteration, is_first_iteration):
                # Cross-rank param L2 norm (--log-params-norm): a full-model reduction
                # + all-reduce that BLOCKS the training loop -- exposed goodput cost
                # (~1.5s cold on the first iteration, ~10ms steady). Kept as a real
                # cost span (it stalls the critical path), unlike passive monitors.
                with _otel_managed_span('step', 'megatron.train.params_norm', is_goodput_span=True):
                    params_norm = calc_params_l2_norm(model, pg_collection=pg_collection)
            if optimizer is not None:
                learning_rate = get_canonical_lr_for_logging(optimizer.param_groups)
            else:
                learning_rate = None
            # Per-iteration logging (throughput calc, tensorboard/wandb writes) --
            # uninstrumented per-iteration overhead outside the train_step span.
            with _otel_managed_span('step', 'megatron.train.log', is_goodput_span=True):
                report_memory_flag = training_log(
                    loss_dict,
                    total_loss_dict,
                    learning_rate,
                    iteration,
                    loss_scale,
                    report_memory_flag,
                    skipped_iter,
                    grad_norm,
                    params_norm,
                    num_zeros_in_grad,
                    max_attention_logit,
                    pg_collection=model_pg_collection,
                    is_first_iteration=is_first_iteration,
                    seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
                    total_real_tokens_in_batch=total_real_tokens_in_batch,
                    vision_total_tokens_in_batch=vision_total_tokens_in_batch,
                    vision_seqlen_squared_sum_in_batch=vision_seqlen_squared_sum_in_batch,
                    vision_merged_tokens_in_batch=vision_merged_tokens_in_batch,
                    schedule_pg_collection=pg_collection,
                    model=model,
                    callback_manager=callback_manager,
                    packed_sequence_stats=packed_sequence_stats,
                    num_microbatches=scheduled_num_microbatches,
                    embedding_min_norm_metrics=embedding_min_norm_metrics,
                )
            # OTel: close the iteration-report super-span (parents params_norm + log;
            # its own uninstrumented time is the loss_scale sync + FLOPs bookkeeping).
        finally:
            if _report_span is not None:
                from opentelemetry import context as _octx

                _octx.detach(_report_token)
                _report_span.end()
        is_first_iteration = False

        # Evaluation.
        if (
            cfg.validation.eval_interval
            and iteration % cfg.validation.eval_interval == 0
            and train_state.do_valid
            and (
                cfg.validation.start_eval_at_iter is None
                or iteration >= cfg.validation.start_eval_at_iter
            )
        ):
            if cfg.logger.log_energy:
                energy_monitor.pause()
            timers('interval-time').stop()
            if should_disable_forward_pre_hook(args, optimizer):
                disable_forward_pre_hook(model, optimizer=optimizer)
                pre_hook_enabled = False
            if cfg.train.manual_gc and cfg.train.manual_gc_eval:
                # Collect all objects.
                gc.collect()
            prefix = f'iteration {iteration}'
            timers('eval-time', log_level=0).start(barrier=True)
            run_eval(prefix=prefix, iteration=iteration, verbose=False, write_to_tensorboard=True)

            eval_duration += timers('eval-time').elapsed()
            eval_iterations += (
                sum(cfg.validation.eval_iters)
                if isinstance(cfg.validation.eval_iters, list)
                else cfg.validation.eval_iters
            )
            timers('eval-time').stop()
            one_logger_utils.track_e2e_metrics()

            if cfg.train.manual_gc and cfg.train.manual_gc_eval:
                # Collect only the objects created and used in evaluation.
                gc.collect(generation=0)
            if should_disable_forward_pre_hook(args, optimizer):
                enable_forward_pre_hook(model)
                pre_hook_enabled = True
            timers('interval-time', log_level=0).start(barrier=True)
            if cfg.logger.log_energy:
                energy_monitor.resume()
            if cfg.model.transformer.num_moe_experts is not None:
                get_moe_metrics_tracker().clear()

        # Miscellaneous post-training-step functions (e.g., FT heartbeats, GC).
        # Some of these only happen at specific iterations. Capture updated FLOPs accumulator
        # (it is reset inside the callback after logging).
        num_floating_point_operations_since_last_log_event = post_training_step_callbacks(
            model,
            optimizer,
            opt_param_scheduler,
            iteration,
            prof,
            num_floating_point_operations_since_last_log_event,
            nsys_nvtx_context,
        )

        # Detect a dead/broken cached-logits-saver async worker promptly: its
        # completion queue only ever reports "done", never "failed", so an
        # uncaught exception there would otherwise stall silently (both future
        # logits and regular checkpoint saves for that rank) rather than
        # surfacing until a much later blocking checkpoint finalize hangs.
        if args.logits_save_dir is not None:
            from megatron.training.distillation import check_logits_saver_failure

            check_logits_saver_failure()

        # Checkpoint and decide whether to exit.
        should_exit = checkpoint_and_decide_exit(
            model,
            optimizer,
            opt_param_scheduler,
            iteration,
            train_state.num_floating_point_operations_so_far,
            checkpointing_context,
            train_data_iterator,
            callback_manager=callback_manager,
        )
        if should_exit:
            break

    # Early-exit paths (exit-duration / exit-interval / signal handler) sys.exit()
    # below before the normal-path logging, so record the train-loop finish time here.
    if should_exit:
        one_logger and one_logger.log_metrics(
            {'app_train_loop_finish_time': one_logger_utils.get_timestamp_in_ms()}
        )

    # Destroy CUDA Graphs.
    if cfg.model.transformer.cuda_graph_impl == "transformer_engine" and cuda_graph_helper.graphs_created():
        cuda_graph_helper.delete_cuda_graphs()

    # Call OptimizerCudaGraph destructor to destroy optimizer CUDA graph
    if cfg.optimizer.optimizer_cuda_graph:
        del optimizer.step

    one_logger_utils.track_e2e_metrics()

    # Flush TensorBoard, WandB writers and one-logger.
    writer = get_tensorboard_writer()
    if writer:
        writer.flush()

    # Close out pre-hooks if using distributed optimizer and overlapped param gather.
    if pre_hook_enabled:
        disable_forward_pre_hook(model, optimizer=optimizer)

    ft_integration.on_checkpointing_start()
    # Finalize all unfinished async requests and terminate the persistent
    # async worker (if enabled) if the code is meant to exit and not return from this
    # function.
    with _otel_managed_span(
        'checkpoint', 'megatron.checkpoint.exit_finalize', is_goodput_span=True
    ):
        maybe_finalize_async_save(blocking=True, terminate=should_exit)
    ft_integration.on_checkpointing_end(is_async_finalization=True)

    if cfg.logger.log_energy:
        energy_monitor.lap()
        total_energy = energy_monitor.get_total()
        print_rank_0(f"Total training energy (GPU): {total_energy / 1e6:.3f} MJ")
        energy_monitor.shutdown()

    callback_manager.trigger("on_train_end")

    # If any exit conditions (signal handler, duration, iterations) have been reached, exit.
    if should_exit:
        # Deregister NCCL user-buffer memory pools before exit.
        # Without this, ProcessGroupNCCL's destructor calls abort() which uses
        # ncclCommDeregister on handles created by ncclCommWindowRegister,
        # causing "NCCL WARN Deregister: Could not find handle" and a crash.
        torch.distributed.barrier()
        if (
            cfg.model.transformer.gtp_remat_nccl_ub
            or cfg.model.transformer.gtp_expert_remat_nccl_ub
        ):
            from megatron.core.tensor_parallel.gtp_api import deregister_and_clear_gtp_symm_pools

            # Deregister the GTP symmetric-memory pools: windows left registered when the
            # process groups are destroyed make NCCL abort.
            deregister_and_clear_gtp_symm_pools()

        for model_module in model:
            if isinstance(model_module, DDP):
                for buf in model_module.buffers + model_module.expert_parallel_buffers:
                    buf.deregister_nccl_mem_pools()
        one_logger and one_logger.log_metrics(
            {'app_finish_time': one_logger_utils.get_timestamp_in_ms()}
        )
        wandb_writer = get_wandb_writer()
        if wandb_writer:
            wandb_writer.finish()
        ft_integration.shutdown()
        one_logger_utils.finish()
        # This sys.exit() bypasses the rest of pretrain() -- including its normal
        # _end_otel_job_spans() call -- so the open megatron.train interval block (and
        # megatron.startup, if it somehow never closed) would otherwise only get ended
        # later via the atexit fallback, which runs AFTER a bare shutdown() here already
        # tore down the provider (nothing left to export into). _end_otel_job_spans()
        # ends the spans first, then shuts down, so it must be this call, not a
        # standalone get_telemetry().shutdown().
        _end_otel_job_spans()
        sys.exit(exit_code)

    # OTel: normal loop completion -- end the final megatron.train interval block here
    # so it doesn't bleed into pretrain()'s post-train eval/test. Those now root their
    # own traces (there is no umbrella left to parent them). The sys.exit() path above
    # ends the block via _end_otel_job_spans() instead.
    _end_otel_train_span()

    return iteration, train_state.num_floating_point_operations_so_far


@_otel_trace_fn('evaluate', 'megatron.evaluate')
def evaluate(
    forward_step_func,
    data_iterator,
    model,
    process_non_loss_data_func,
    config,
    verbose=False,
    non_loss_data_func=None,
    eval_iters=None,
    pg_collection=None,
    p2p_communicator=None,
    callback_manager: CallbackManager | None = None,
    is_test: bool = False,
):
    """Evaluation."""
    callback_manager = normalize_callbacks(callback_manager)
    cfg = get_run_config()
    args = get_args()
    timers = get_timers()
    train_state = get_train_state()
    # Evaluation forwards run the same get_batch / forward_step producers as training, but
    # their sequence statistics must not reach the training FLOPs consumer: start from, and
    # leave behind, an empty accumulator.
    reset_seqlen_stats_in_iteration()

    step_start_event = "on_test_step_start" if is_test else "on_eval_step_start"
    step_end_event = "on_test_step_end" if is_test else "on_eval_step_end"

    timers('evaluate', log_level=0).start(barrier=True)

    # Return training's cached blocks to the driver. Evaluation can route tokens very unevenly
    # across experts, so its allocations do not match the training-shaped cache and would
    # otherwise map new memory on top of it.
    if cfg.validation.eval_empty_cuda_cache:
        torch.cuda.empty_cache()

    # Turn on evaluation mode which disables dropout.
    for model_module in model:
        model_module.eval()

    # Loop parameter store: the Resident / sharded-grads compute copies are stale after an
    # optimizer step; the evaluation's eager visits gather the Layer-window units.
    if getattr(args, "loop_param_store_shard_size", 1) > 1:
        from megatron.training.loop_param_store_setup import refresh_loop_param_store

        refresh_loop_param_store(model)

    # Disable result validation during evaluation
    rerun_state_machine = get_rerun_state_machine()
    rerun_mode = rerun_state_machine.get_mode()
    rerun_state_machine.set_mode(RerunMode.DISABLED)

    total_loss_dict = {}

    # make validation batch size independent from training batch size
    eval_batch_size = cfg.validation.eval_global_batch_size
    eval_micro_batch_size = cfg.validation.eval_micro_batch_size
    # Divide by independently assigned sequences; CP ranks share the same sequence.
    eval_num_microbatches = eval_batch_size // (
        eval_micro_batch_size * cfg.get_batch_parallel_size()
    )
    forward_backward_func = get_forward_backward_func(schedule_pg_collection=pg_collection)
    # Reductions source per-rank groups from the model (encoder rank -> encoder groups).
    eval_pgc = get_attr_wrapped_model(model[0], "pg_collection")
    if eval_pgc is None:
        eval_pgc = ProcessGroupCollection.use_mpu_process_groups()
    # gtp_remat-inclusive, mirroring train_step: gtp_remat peers hold distinct micro-batches, so
    # the reduction must cover every distinct-data rank. Reducing over the replicate dp_cp would
    # average a 1/gtp_remat subsample of the eval batch (768 sequences read, 12 averaged at
    # dp=6/gtp_remat=64) while consumed_valid_samples still books the full eval_batch_size.
    eval_dp_cp_group = getattr(eval_pgc, 'dp_cp_gtp_remat', None) or eval_pgc.dp_cp
    # Hybrid loop over pipeline stages: the ring schedule, forward-only.
    loop_ring_schedule = get_loop_ring_forward_backward_func(config, args)
    if loop_ring_schedule is not None:
        forward_backward_func = loop_ring_schedule
    if (
        cfg.model.transformer.cuda_graph_impl == "full_iteration"
        and args.sequence_packing_scheduler is None
    ):
        # THD sequence packing keeps validation eager: a dedicated fixed-shape
        # validation graph is not implemented yet, and the packed validation
        # schedule may use a different num_microbatches than the captured
        # training graph.
        forward_backward_func = FullCudaGraphWrapper(
            forward_backward_func,
            cuda_graph_warmup_steps=cfg.model.transformer.cuda_graph_warmup_steps,
            use_single_mempool=config.cuda_graph_use_single_mempool,
        )
    # Wrap forward_backward_func for overflow handling with moe_expert_rank_capacity_factor
    if cfg.model.transformer.moe_expert_rank_capacity_factor is not None:
        copy_main_params = (
            cfg.optimizer.reuse_grad_buf_for_mxfp8_param_ag and cfg.optimizer.overlap_param_gather
        )
        forward_backward_func = PagedStashRunner(
            config, copy_main_params, model, None, forward_backward_func
        )

    if has_nvidia_modelopt and getattr(args, "modelopt_enabled", False):
        # [ModelOpt]: Pipeline-parallel Distillation stacks student and teacher tensors
        adjust_tensor_shapes_fn = get_tensor_shapes_adjust_fn_for_distillation(
            model,
            seq_length=args.seq_length,
            micro_batch_size=eval_micro_batch_size,
            decoder_seq_length=args.decoder_seq_length,
        )
    else:
        adjust_tensor_shapes_fn = None

    if eval_iters is None:
        eval_iters = cfg.validation.eval_iters

    with torch.no_grad():
        iteration = 0
        if verbose:
            print_rank_0(f'Evaluating on {eval_iters * eval_batch_size} samples')
        while iteration < eval_iters:
            iteration += 1
            if verbose:
                print_rank_0(f'Evaluating iter {iteration}/{eval_iters}')

            # Don't care about timing during evaluation
            config.timers = None

            if getattr(config, "sequence_packing_scheduler", None) is not None:
                try:
                    packed_data_iterator, scheduled_eval_num_microbatches, _, _ = (
                        wrap_data_iterator(
                            data_iterator, config, eval_num_microbatches, pg_collection=eval_pgc
                        )
                    )
                except StopIteration:
                    # A finite validation iterator can end between scheduled global batches.
                    # No eval step has started yet, so only restore the timers disabled above.
                    config.timers = get_timers()
                    break
            else:
                packed_data_iterator = data_iterator
                scheduled_eval_num_microbatches = eval_num_microbatches

            ft_integration.on_eval_step_start()

            callback_manager.trigger(step_start_event)

            with _otel_managed_span(
                'evaluate', 'megatron.evaluate.step', **{'megatron.eval_iteration': iteration}
            ):
                loss_dicts = forward_backward_func(
                    forward_step_func=forward_step_func,
                    data_iterator=packed_data_iterator,
                    model=model,
                    num_microbatches=scheduled_eval_num_microbatches,
                    seq_length=args.seq_length,
                    micro_batch_size=eval_micro_batch_size,
                    decoder_seq_length=args.decoder_seq_length,
                    forward_only=True,
                    adjust_tensor_shapes_fn=adjust_tensor_shapes_fn,
                    pg_collection=pg_collection,
                    p2p_communicator=p2p_communicator,
                )

            callback_manager.trigger(step_end_event)

            ft_integration.on_eval_step_end()
            config.timers = get_timers()

            # Empty unused memory
            if cfg.train.empty_unused_memory_level >= 1:
                torch.cuda.empty_cache()

            if is_pp_last_stage(eval_pgc.pp) and loss_dicts:
                # Reduce across processes.
                for key in loss_dicts[0].keys():
                    if key not in total_loss_dict:
                        total_loss_dict[key] = torch.tensor(
                            [0.0, 0.0], dtype=torch.float, device='cuda'
                        )
                    val = [x[key].view(-1) for x in loss_dicts]

                    if val[0].numel() == 2:
                        # Preserve loss sums and valid-token counts across microbatches,
                        # DP/CP ranks, and iterations. SFT masks can make counts unequal.
                        val = torch.vstack(val).sum(dim=0)
                        torch.distributed.all_reduce(val, group=eval_dp_cp_group)
                        total_loss_dict[key] += val
                    elif val[0].numel() == 1:
                        val = torch.cat(val).sum()
                        total_loss_dict[key][0] += val
                        total_loss_dict[key][1] += len(loss_dicts)
                    else:
                        raise ValueError(f"Invalid value shape: {val[0].shape} for key {key}")

            train_state.consumed_valid_samples += eval_batch_size

            if cfg.train.exit_duration_in_mins:
                train_time = (time.time() - _TRAIN_START_TIME) / 60.0
                done_cuda = torch.tensor(
                    [train_time > cfg.train.exit_duration_in_mins], dtype=torch.int, device='cuda'
                )
                torch.distributed.all_reduce(done_cuda, op=torch.distributed.ReduceOp.MAX)
                done = done_cuda.item()
                if done:
                    rerun_state_machine.set_mode(rerun_mode)
                    reset_seqlen_stats_in_iteration()
                    print_rank_0('Exiting during evaluation, timelimit reached')
                    return None, None, True

        collected_non_loss_data = None
        if non_loss_data_func is not None:
            collected_non_loss_data = non_loss_data_func(model)
        elif process_non_loss_data_func is not None and is_last_rank():
            collected_non_loss_data = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=eval_num_microbatches,
                seq_length=args.seq_length,
                micro_batch_size=eval_micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
                forward_only=True,
                collect_non_loss_data=True,
                pg_collection=pg_collection,
                p2p_communicator=p2p_communicator,
            )

    # Move model back to the train mode.
    for model_module in model:
        model_module.train()

    # Return evaluation's cached blocks to the driver. The caching allocator frees its cache and
    # retries when its own allocations fail, but NCCL allocates from the driver directly, so a
    # checkpoint save right after evaluation can otherwise fail to allocate collective buffers.
    if cfg.validation.eval_empty_cuda_cache:
        torch.cuda.empty_cache()

    for key in total_loss_dict:
        numerator, denominator = total_loss_dict[key]
        total_loss_dict[key] = numerator / denominator.clamp(min=1)

    timers('evaluate').stop()
    timers.log(['evaluate'])

    rerun_state_machine.set_mode(rerun_mode)
    reset_seqlen_stats_in_iteration()

    # OTel: set eval_iters on the active span started by the @_otel_trace_fn decorator.
    # get_current_span() always returns a NonRecordingSpan (no-op) when no span is active,
    # so this is safe whether or not the group is enabled or the decorator fell back to no-op.
    try:
        from opentelemetry import trace as _ot

        _ot.get_current_span().set_attribute(
            'megatron.eval_iters', eval_iters if eval_iters is not None else 0
        )
    except Exception:  # noqa: BLE001 — OTel must never crash evaluation
        pass

    return total_loss_dict, collected_non_loss_data, False


def evaluate_and_print_results(
    prefix,
    forward_step_func,
    data_iterator,
    model,
    iteration,
    process_non_loss_data_func,
    config,
    verbose=False,
    write_to_tensorboard=True,
    non_loss_data_func=None,
    pg_collection=None,
    p2p_communicator=None,
    callback_manager: CallbackManager | None = None,
    is_test: bool = False,
):
    """Helper function to evaluate and dump results on screen."""
    cfg = get_run_config()
    callback_manager = normalize_callbacks(callback_manager)
    args = get_args()
    train_state = get_train_state()
    if write_to_tensorboard:
        writer = get_tensorboard_writer()
    else:
        writer = None

    start_event = "on_test_start" if is_test else "on_eval_start"
    end_event = "on_test_end" if is_test else "on_eval_end"

    wandb_writer = get_wandb_writer()

    data_iterators = data_iterator if cfg.validation.multiple_validation_sets else [data_iterator]

    if not cfg.validation.multiple_validation_sets:
        eval_iters = [cfg.validation.eval_iters]
    else:
        eval_iters = cfg.validation.eval_iters

    if cfg.validation.full_validation:
        assert len(eval_iters) == len(data_iterators)

        # with full validation we need to distribute eval_iters to all ranks
        if mpu.get_tensor_model_parallel_rank() == 0:
            eval_iters = torch.tensor(cfg.validation.eval_iters, dtype=torch.long, device='cuda')
        else:
            eval_iters = torch.tensor([0] * len(eval_iters), dtype=torch.long, device='cuda')
        torch.distributed.broadcast(eval_iters, 0)
        eval_iters = eval_iters.tolist()
        cfg.validation.eval_iters = (
            eval_iters[0] if not cfg.validation.multiple_validation_sets else eval_iters
        )
    elif not cfg.validation.multiple_validation_sets:
        eval_iters = [cfg.validation.eval_iters]
    else:
        eval_iters = cfg.validation.eval_iters

    if cfg.validation.validation_set_names:
        assert (
            cfg.validation.multiple_validation_sets
        ), "--validation-set-names requires --multiple-validation-sets"
        assert len(cfg.validation.validation_set_names) == len(data_iterators), (
            "Number of --validation-set-names "
            f"({len(cfg.validation.validation_set_names)}) must match "
            f"the number of validation datasets ({len(data_iterators)})"
        )

    callback_manager.trigger(start_event)

    for index, (iterator, iterations) in enumerate(zip(data_iterators, eval_iters)):
        suffix = ""
        if cfg.validation.multiple_validation_sets:
            if cfg.validation.validation_set_names:
                suffix = f"-{cfg.validation.validation_set_names[index]}"
            else:
                suffix = f"-{index}"

        total_loss_dict, collected_non_loss_data, timelimit = evaluate(
            forward_step_func,
            iterator,
            model,
            process_non_loss_data_func,
            config,
            verbose,
            non_loss_data_func,
            eval_iters=iterations,
            pg_collection=pg_collection,
            p2p_communicator=p2p_communicator,
            callback_manager=callback_manager,
            is_test=is_test,
        )
        # Timelimit hit during evaluation
        if timelimit:
            return
        string = f' validation{suffix} loss at {prefix} | '
        for key in total_loss_dict:
            string += '{} value: {:.6E} | '.format(key, total_loss_dict[key].item())
            is_loop_metric = key.startswith(("loop ", "depth "))
            if not is_loop_metric:
                ppl = math.exp(min(20, total_loss_dict[key].item()))
                string += '{} PPL: {:.6E} | '.format(key, ppl)
            if writer:
                writer.add_scalar(
                    '{} validation{}'.format(key, suffix), total_loss_dict[key].item(), iteration
                )
                writer.add_scalar(
                    '{} validation{} vs samples'.format(key, suffix),
                    total_loss_dict[key].item(),
                    train_state.consumed_train_samples,
                )
                if cfg.logger.log_validation_ppl_to_tensorboard and not is_loop_metric:
                    writer.add_scalar('{} validation{} ppl'.format(key, suffix), ppl, iteration)
                    writer.add_scalar(
                        '{} validation{} ppl vs samples'.format(key, suffix),
                        ppl,
                        train_state.consumed_train_samples,
                    )
                if wandb_writer and is_last_rank():
                    wandb_writer.log(
                        {'{} validation{}'.format(key, suffix): total_loss_dict[key].item()},
                        iteration,
                    )

        if process_non_loss_data_func is not None and writer and is_last_rank():
            process_non_loss_data_func(collected_non_loss_data, iteration, writer)

        length = len(string) + 1
        print_rank_last('-' * length)
        print_rank_last(string)
        print_rank_last('-' * length)

    callback_manager.callback_context.total_loss_dict = total_loss_dict
    callback_manager.trigger(end_event)


def cyclic_iter(iterable):
    while True:
        iterator = iter(iterable)
        count = 0
        for x in iterator:
            count += 1
            yield x
        if count == 0:
            # No data was yielded, the iterable is empty
            raise RuntimeError(
                "cyclic_iter: iterable produced no data. "
                "This may indicate the validation dataloader is empty or eval_iters is incorrectly set. "
                "Check that your validation dataset has data and that the dataloader is properly configured."
            )


def get_train_valid_test_num_samples():
    """Train/valid/test num samples."""

    cfg = get_run_config()
    args = get_args()
    train_state = get_train_state()

    return calculate_train_valid_test_num_samples(
        cfg.train,
        cfg.validation,
        phase_transition_iterations=args.phase_transition_iterations,
        iteration=train_state.iteration if train_state is not None else 0,
    )


def calculate_train_valid_test_num_samples(
    train: TrainingConfig,
    validation: ValidationConfig,
    *,
    phase_transition_iterations: list[int] | None,
    iteration: int,
) -> tuple[int, int | None, int]:
    """Calculate dataset sample counts without model or runtime initialization."""
    eval_global_batch_size = validation.eval_global_batch_size
    if eval_global_batch_size is None:
        eval_global_batch_size = train.global_batch_size
    # Number of train/valid/test samples.
    if train.train_samples:
        train_samples = train.train_samples
    else:
        train_samples = train.train_iters * train.global_batch_size
    if validation.full_validation:
        eval_samples = None
    else:
        if validation.skip_train:
            eval_iters = validation.eval_iters
        else:
            assert train.train_iters is not None
            if validation.eval_interval:
                total_eval_points = train.train_iters // validation.eval_interval + 1
                if validation.start_eval_at_iter is not None:
                    skipped_eval_points = validation.start_eval_at_iter // validation.eval_interval
                    total_eval_points = max(0, total_eval_points - skipped_eval_points)
            else:
                # Without eval_interval, validation only runs once, after training.
                total_eval_points = 1
            eval_iters = total_eval_points * validation.eval_iters
        eval_samples = eval_iters * eval_global_batch_size
    test_samples = validation.eval_iters * eval_global_batch_size

    # Get train_samples in current phase.
    if phase_transition_iterations:
        phase_transition_samples = (
            [0]
            + [t * train.global_batch_size for t in phase_transition_iterations]
            + [train.train_samples]
        )
        current_sample = iteration * train.global_batch_size
        last_transition_sample = max(s for s in phase_transition_samples if s <= current_sample)
        next_transition_sample = min(s for s in phase_transition_samples if s > current_sample)
        train_samples_in_current_phase = next_transition_sample - last_transition_sample
    else:
        train_samples_in_current_phase = train_samples

    return (train_samples_in_current_phase, eval_samples, test_samples)


def build_train_valid_test_datasets(
    build_train_valid_test_datasets_provider, train_valid_test_num_samples=None
):
    """Build pretraining datasets."""
    if train_valid_test_num_samples is None:
        train_valid_test_num_samples = get_train_valid_test_num_samples()
    print_rank_0(' > datasets target sizes (minimum size):')
    print_rank_0('    train:      {}'.format(train_valid_test_num_samples[0]))
    print_rank_0('    validation: {}'.format(train_valid_test_num_samples[1]))
    print_rank_0('    test:       {}'.format(train_valid_test_num_samples[2]))
    return build_train_valid_test_datasets_provider(train_valid_test_num_samples)


def build_train_valid_test_data_loaders(
    build_train_valid_test_datasets_provider, *, build_train_dataloader=True
):
    """Build pretraining data loaders."""

    args = get_args()
    train_state = get_train_state()
    # Temporary args/config duplication during the training-loop refactor:
    # migrated settings use config; remaining settings still use legacy args.
    cfg = get_run_config()

    train_dataloader, valid_dataloaders, test_dataloader = (None, None, None)

    print_rank_0('> building train, validation, and test datasets ...')

    backfill_consumed_samples_from_iteration()

    # Get consumed train samples in this phase.
    if args.phase_transition_iterations:
        last_transition = max(
            iteration
            for iteration in (0, *args.phase_transition_iterations)
            if iteration <= train_state.iteration
        )
        consumed_train_samples_in_current_phase = (
            train_state.iteration - last_transition
        ) * cfg.train.global_batch_size
    else:
        consumed_train_samples_in_current_phase = train_state.consumed_train_samples

    # Rely on distributed-aware core datasets, temporary
    is_distributed = getattr(build_train_valid_test_datasets_provider, "is_distributed", False)

    # Construct the data pipeline
    if is_distributed or mpu.get_tensor_model_parallel_rank() == 0:

        # Build datasets.
        train_ds, valid_ds, test_ds = build_train_valid_test_datasets(
            build_train_valid_test_datasets_provider
        )
        valid_ds = [valid_ds] if not isinstance(valid_ds, list) else valid_ds
        if cfg.validation.skip_train or not build_train_dataloader:
            train_dataloader = None
        else:
            train_dataloader = build_pretraining_data_loader(
                train_ds, consumed_train_samples_in_current_phase
            )
        valid_dataloaders = []
        for valid_d in valid_ds:
            if cfg.validation.skip_train or cfg.validation.full_validation:
                valid_dataloaders.append(build_pretraining_data_loader(valid_d, 0))
            else:
                if cfg.validation.multiple_validation_sets:
                    # TODO(bnorick): for multiple validation sets without full validation, args.consumed_valid_samples is not
                    # correct and needs to be calculated/set per validation set
                    raise NotImplementedError(
                        "--multiple-validation-sets currently requires --full-validation"
                    )
                valid_dataloaders.append(
                    build_pretraining_data_loader(valid_d, train_state.consumed_valid_samples)
                )
        if not cfg.validation.multiple_validation_sets:
            assert len(valid_dataloaders) == 1
        test_dataloader = build_pretraining_data_loader(test_ds, 0)
        if build_train_dataloader:
            do_train = train_dataloader is not None and (
                cfg.validation.skip_train or cfg.train.train_iters > 0
            )
        else:
            do_train = (cfg.train.train_iters or 0) > 0
        do_valid = valid_dataloaders is not None and (
            cfg.validation.full_validation or cfg.validation.eval_iters > 0
        )
        do_test = test_dataloader is not None and (
            cfg.validation.full_validation or cfg.validation.eval_iters > 0
        )
    else:
        do_train, do_valid, do_test = False, False, False

    broadcast_data_flags(do_train=do_train, do_valid=do_valid, do_test=do_test)
    return train_dataloader, valid_dataloaders, test_dataloader


def backfill_consumed_samples_from_iteration():
    """Backward compatibility for checkpoints without consumed-sample counts (fixed batch size)."""
    cfg = get_run_config()
    train_state = get_train_state()
    if train_state.iteration > 0 and train_state.consumed_train_samples == 0:
        assert (
            cfg.train.train_samples is None
        ), 'Only backward compatibility support for iteration-based training'

        train_state.consumed_train_samples = train_state.iteration * cfg.train.global_batch_size
    if train_state.iteration > 0 and train_state.consumed_valid_samples == 0:
        # Without eval_interval, no validation runs during training, so none was consumed.
        if cfg.train.train_samples is None and cfg.validation.eval_interval:
            effective_start = (
                cfg.validation.start_eval_at_iter
                if cfg.validation.start_eval_at_iter is not None
                else 0
            )
            skipped_intervals = effective_start // cfg.validation.eval_interval
            train_state.consumed_valid_samples = (
                max(0, train_state.iteration // cfg.validation.eval_interval - skipped_intervals)
                * cfg.validation.eval_iters
                * cfg.validation.eval_global_batch_size
            )


def broadcast_data_flags(*, do_train, do_valid, do_test):
    """Broadcast rank 0's train/valid/test availability flags into the TrainState."""
    flags = torch.tensor(
        [int(do_train), int(do_valid), int(do_test)], dtype=torch.long, device='cuda'
    )
    torch.distributed.broadcast(flags, 0)

    train_state = get_train_state()
    train_state.do_train = train_state.do_train or flags[0].item()
    train_state.do_valid = train_state.do_valid or flags[1].item()
    train_state.do_test = train_state.do_test or flags[2].item()


def build_train_valid_test_data_iterators(
    build_train_valid_test_datasets_provider, *, build_train_dataloader=True
):
    """Build pretraining data iterators."""

    cfg = get_run_config()
    args = get_args()

    # Build loaders.
    train_dataloader, valid_dataloaders, test_dataloader = build_train_valid_test_data_loaders(
        build_train_valid_test_datasets_provider, build_train_dataloader=build_train_dataloader
    )

    # Build iterators.
    dl_type = args.dataloader_type
    assert dl_type in ['single', 'cyclic', 'external']

    def _get_iterator(dataloader_type, dataloader):
        """Return dataset iterator."""
        if dataloader_type == "single":
            return RerunDataIterator(iter(dataloader))
        elif dataloader_type == "cyclic":
            return RerunDataIterator(iter(cyclic_iter(dataloader)))
        elif dataloader_type == "external":
            # External dataloader is passed through. User is expected to define how to iterate.
            if isinstance(dataloader, list):
                return [RerunDataIterator(d) for d in dataloader]
            else:
                return RerunDataIterator(dataloader)
        else:
            raise RuntimeError("unexpected dataloader type")

    if train_dataloader is not None:
        train_data_iterator = _get_iterator(dl_type, train_dataloader)
    else:
        train_data_iterator = None

    if valid_dataloaders is not None:
        # when using full validation, we need to override eval iters with the
        # MAX length across DP ranks so all ranks run the same number of steps
        if cfg.validation.full_validation:
            if cfg.validation.multiple_validation_sets:
                if valid_dataloaders[0] is None:
                    cfg.validation.eval_iters = [None] * len(valid_dataloaders)
                else:
                    local_eval_iters = [len(dl) for dl in valid_dataloaders]
                    eval_iters_tensor = torch.tensor(
                        local_eval_iters, dtype=torch.long, device='cuda'
                    )
                    torch.distributed.all_reduce(
                        eval_iters_tensor,
                        op=torch.distributed.ReduceOp.MAX,
                        group=mpu.get_data_parallel_group(with_context_parallel=True),
                    )
                    cfg.validation.eval_iters = eval_iters_tensor.tolist()
            else:
                local_eval_iters = len(valid_dataloaders[0])
                eval_iters_tensor = torch.tensor(
                    [local_eval_iters], dtype=torch.long, device='cuda'
                )
                torch.distributed.all_reduce(
                    eval_iters_tensor,
                    op=torch.distributed.ReduceOp.MAX,
                    group=mpu.get_data_parallel_group(with_context_parallel=True),
                )
                cfg.validation.eval_iters = eval_iters_tensor.item()

        if cfg.validation.multiple_validation_sets:
            if valid_dataloaders[0] is None:
                valid_data_iterators = [None] * len(valid_dataloaders)
            else:
                valid_dl_type = "cyclic" if cfg.validation.full_validation else dl_type
                valid_data_iterators = [
                    _get_iterator(valid_dl_type, dl) for dl in valid_dataloaders
                ]
        elif valid_dataloaders[0] is not None:
            valid_dl_type = "cyclic" if cfg.validation.full_validation else dl_type
            valid_data_iterators = _get_iterator(valid_dl_type, valid_dataloaders[0])
        else:
            valid_data_iterators = None
    else:
        valid_data_iterators = None

    if test_dataloader is not None:
        test_data_iterator = _get_iterator(dl_type, test_dataloader)
    else:
        test_data_iterator = None

    return train_data_iterator, valid_data_iterators, test_data_iterator


def should_disable_forward_pre_hook(args, optimizer):
    """Block forward pre-hook for certain configurations."""
    # The forward pre-hooks are part of the distributed optimizer's overlapped param-gather;
    # so in order to disable them, we must check that the optimizer actually exists.
    has_optimizer = optimizer is not None
    cfg = get_run_config()
    return (
        has_optimizer
        and not cfg.ddp.use_megatron_fsdp
        and (
            cfg.optimizer.use_distributed_optimizer
            or cfg.optimizer.use_layer_wise_distributed_optimizer
        )
        and cfg.optimizer.overlap_param_gather
    )


def _get_thd_sequence_length_upper_bound(args):
    """Return the padded per-sample THD length upper bound used for graph sizing."""
    max_sequence_length = getattr(args, "seq_length", None)
    mock_config_spec = None
    if getattr(args, "use_varlen_dataset", False):
        mock_config_spec = getattr(args, "varlen_mock_dataset_config_json", None)
    elif getattr(args, "sft", False):
        mock_config_spec = getattr(args, "sft_mock_dataset_config_json", None)

    if mock_config_spec is not None:
        from megatron.training.datasets.utils import load_json_arg

        mock_config = load_json_arg(mock_config_spec)
        if isinstance(mock_config, dict) and mock_config.get("max_seq_len") is not None:
            max_sequence_length = int(mock_config["max_seq_len"])

    if max_sequence_length is None:
        return None

    if getattr(args, "seq_length", None) is not None:
        max_sequence_length = min(int(max_sequence_length), int(args.seq_length))

    cp_size = int(getattr(args, "context_parallel_size", 1) or 1)
    if getattr(args, "dynamic_context_parallel", False):
        cp_pad = int(getattr(args, "data_parallel_size", 1) or 1) * cp_size * 2
    else:
        cp_pad = cp_size * 2 if cp_size > 1 else 1

    sp_pad = (
        int(getattr(args, "tensor_model_parallel_size", 1) or 1)
        if getattr(args, "sequence_parallel", False)
        else 1
    )
    pad_granularity = cp_pad * sp_pad
    return int(math.ceil(max_sequence_length / pad_granularity) * pad_granularity)
