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
import numpy as np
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

# First-party.
from megatron.core._rank_utils import safe_get_rank, safe_get_world_size
from megatron.core.datasets.data_schedule import wrap_data_iterator
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed.finalize_model_grads import (
    defer_step_tail,
    mark_quantile_bounds_validated,
    scale_grads_by_num_tokens,
)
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
from megatron.core.optimizer.clip_grads import multi_tensor_scale_tensor_impl
from megatron.core.optimizer.distrib_optimizer import (
    DistributedOptimizer,
    issue_deferred_param_updates,
)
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
    destroy_global_memory_buffer,
    destroy_model_parallel,
    get_context_parallel_group,
    get_dynamic_data_context_parallel_groups,
    update_pg_timeout,
)
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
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
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossLoggingHelper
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
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.initialize import (
    initialize_megatron,
    set_jit_fusion_options,
    write_args_to_tensorboard,
)
from megatron.training.kernel_warmup import warmup_training_kernels

# Retain the training.py import path used by existing multimodal callers.
from megatron.training.logging.packed_sequence_stats import (
    consume_packed_sequence_stats_in_iteration,
    update_packed_sequence_stats,
)
from megatron.training.models import ModelConfig, T5ModelConfig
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

    from megatron.post_training.utils import is_distillation_model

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
logger = logging.getLogger(__name__)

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
_seqlen_stats_in_iteration: Optional[torch.Tensor] = None
_seqlen_stats_active: bool = False
_seqlen_stats_are_global: bool = False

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
    _startup_start_ns = (
        int(launch_script_start * 1e9) if _fold_launch_phases else _program_start_ns
    )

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
        sp = get_telemetry().tracer.start_span(
            'megatron.train', context=Context(), links=links
        )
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
        device = torch.device(f'cuda:{torch.cuda.current_device()}') if torch.cuda.is_available() else 'cpu'
        _seqlen_stats_in_iteration = torch.zeros(2, dtype=torch.float64, device=device)
    _seqlen_stats_in_iteration[0] = float(total_real_tokens)
    _seqlen_stats_in_iteration[1] = float(seqlen_squared_sum)
    _seqlen_stats_active = True
    _seqlen_stats_are_global = True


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


def _dsv4_attention_flops(transformer_cfg, layer_counts, total_tokens, seqlen_squared_sum):
    """Aggregate the layer-owned DSv4 estimates with the training multiplier."""
    from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        dsv4_attention_flops,
    )

    forward = 0
    for symbol, ratio in Symbols.DSV4_COMPRESS_RATIO_MAP.items():
        if layer_counts[symbol]:
            forward += layer_counts[symbol] * dsv4_attention_flops(
                transformer_cfg,
                compress_ratio=ratio,
                total_real_tokens_in_batch=total_tokens,
                seqlen_squared_sum_in_batch=seqlen_squared_sum,
            )
    return 3 * forward


def num_floating_point_operations(
    model_config,
    batch_size,
    *,
    sequence_length,
    seqlen_squared_sum_in_batch=None,
    total_real_tokens_in_batch=None,
):
    """Compute the number of floating-point operations for one global batch.

    Args:
        model_config: Model configuration containing the resolved TransformerConfig.
        sequence_length: Actual input length, distinct from position capacity. T5 uses its
            configured decoder length when present, preserving the existing FLOPs estimate.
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
    """
    from megatron.core.transformer.attention import self_attention_flops
    from megatron.core.transformer.mlp import mlp_flops
    from megatron.core.transformer.moe.moe_layer import moe_flops
    from megatron.core.transformer.multi_latent_attention import mla_attention_flops
    from megatron.training.vocab_utils import model_vocab_size

    transformer_cfg = model_config.transformer
    llm_seq_length = sequence_length
    if isinstance(model_config, T5ModelConfig) and model_config.decoder_seq_length is not None:
        # Preserve T5's decoder-based estimate without exposing it to pipeline sizing.
        llm_seq_length = model_config.decoder_seq_length
    group_query_attention = transformer_cfg.num_query_groups != transformer_cfg.num_attention_heads
    swiglu = (
        transformer_cfg.gated_linear_unit
        and transformer_cfg.activation_func is torch.nn.functional.silu
    )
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

    batch_stats = dict(
        total_real_tokens_in_batch=total_real_tokens_in_batch,
        seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
    )

    def linear_attention_flops():
        from megatron.core.ssm.gated_delta_net.common import gdn_flops

        return gdn_flops(
            legacy_config,
            total_real_tokens_in_batch,
            use_gdn2=transformer_cfg.experimental_attention_variant == "gdn2",
        )

    def indexer_flops(
        num_layers, *, hybrid_layer_pattern=None, mtp_num_layers=0, mtp_use_repeated_layer=False
    ):
        from megatron.core.transformer.experimental_attention_variant.dsa import (
            dsa_indexer_flops,
            is_dsa_skip_topk_layer,
        )

        if num_layers == 0:
            return 0.0

        def count_indexers(layer_numbers):
            return sum(
                not is_dsa_skip_topk_layer(
                    layer_number,
                    transformer_cfg.dsa_indexer_skip_topk_offset or 0,
                    transformer_cfg.dsa_indexer_topk_freq or 1,
                )
                for layer_number in layer_numbers
            )

        if hybrid_layer_pattern is None:
            mtp_num_layers = mtp_num_layers or 0
            num_indexers = count_indexers(range(1, num_layers - mtp_num_layers + 1))
            # MTP starts numbering at 1; repeated MTP executes layer 1 at every depth.
            num_indexers += (
                mtp_num_layers
                if mtp_use_repeated_layer
                else count_indexers(range(1, mtp_num_layers + 1))
            )
        else:
            from megatron.core.models.hybrid.hybrid_layer_allocation import (
                Symbols,
                parse_hybrid_pattern,
            )

            parsed = parse_hybrid_pattern(hybrid_layer_pattern)

            def count_pattern(pattern):
                # All positions advance numbering; pipeline separators do not.
                return count_indexers(
                    i
                    for i, symbol in enumerate(pattern.replace(Symbols.PIPE, ""), start=1)
                    if symbol == Symbols.DS_ATTENTION
                )

            num_indexers = count_pattern(parsed.main_pattern or "")
            if parsed.mtp_pattern:
                # Each hybrid MTP depth restarts its template's numbering at 1.
                num_indexers += parsed.mtp_num_depths * count_pattern(parsed.mtp_pattern)

        # The detached indexer has loss-dependent backward costs, unlike the layer's x3.
        return num_indexers * dsa_indexer_flops(
            transformer_cfg, include_backward=True, **batch_stats
        )

    def hybrid_flops():
        from megatron.core.models.hybrid.hybrid_layer_allocation import (
            Symbols,
            get_hybrid_layer_counts,
            parse_hybrid_pattern,
        )

        counts = get_hybrid_layer_counts(model_config.hybrid_layer_pattern)
        # Preserve the legacy pattern estimator's gating convention during the move.
        attention_config = copy.copy(legacy_config)
        attention_config.attention_output_gate = False
        forward = 0
        if counts[Symbols.ATTENTION]:
            forward += counts[Symbols.ATTENTION] * self_attention_flops(
                attention_config, **batch_stats
            )
        if counts[Symbols.MLP]:
            forward += counts[Symbols.MLP] * mlp_flops(legacy_config, total_real_tokens_in_batch)
        if counts[Symbols.MOE]:
            forward += counts[Symbols.MOE] * moe_flops(legacy_config, total_real_tokens_in_batch)
        if counts[Symbols.MAMBA]:
            from megatron.core.ssm.gated_delta_product import (
                GatedDeltaProductMixer,
                gated_delta_product_flops,
            )
            from megatron.core.ssm.mamba_mixer import mamba_mixer_flops

            spec = getattr(model_config, "hybrid_stack_spec", None)
            layer = getattr(getattr(spec, "submodules", None), "mamba_layer", None)
            mixer = getattr(getattr(layer, "submodules", None), "mixer", None)
            mixer_flops = (
                gated_delta_product_flops
                if getattr(mixer, "module", None) is GatedDeltaProductMixer
                else mamba_mixer_flops
            )
            forward += counts[Symbols.MAMBA] * mixer_flops(
                legacy_config, total_real_tokens_in_batch
            )
        if counts[Symbols.GDN]:
            forward += counts[Symbols.GDN] * linear_attention_flops()
        expanded = 0
        if counts[Symbols.DS_ATTENTION]:
            from megatron.core.transformer.experimental_attention_variant.dsa import (
                dsa_attention_flops,
            )

            forward += counts[Symbols.DS_ATTENTION] * dsa_attention_flops(
                legacy_config, **batch_stats
            )
            expanded += indexer_flops(
                counts[Symbols.DS_ATTENTION], hybrid_layer_pattern=model_config.hybrid_layer_pattern
            )
        mtp_depths = transformer_cfg.mtp_num_layers or 0
        if any(counts[symbol] for symbol in Symbols.DSV4_COMPRESS_RATIO_MAP):
            mtp_depths = parse_hybrid_pattern(model_config.hybrid_layer_pattern).mtp_num_depths
            expanded += _dsv4_attention_flops(
                transformer_cfg, counts, total_real_tokens_in_batch, seqlen_squared_sum_in_batch
            )
            forward += (
                2
                * total_real_tokens_in_batch
                * mtp_depths
                * (3 * transformer_cfg.hidden_size + 2 * transformer_cfg.hidden_size**2)
            )
        forward += (
            2
            * total_real_tokens_in_batch
            * transformer_cfg.hidden_size
            * vocab_size
            * (1 + mtp_depths)
        )
        return 3 * forward + expanded

    def transformer_flops():
        """Count layer executions and model-level work using Core's forward estimates."""
        # MoE.
        if transformer_cfg.num_moe_experts is None:
            # Every Transformer MLP is dense.
            num_dense_layers = transformer_cfg.num_layers
            num_moe_layers = 0
            last_layer_is_moe = 0
        else:
            # Calculate number of dense and MoE Transformer MLPs.
            if isinstance(transformer_cfg.moe_layer_freq, int):
                moe_layer_pattern = [
                    1 if (i % transformer_cfg.moe_layer_freq == 0) else 0
                    for i in range(transformer_cfg.num_layers)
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
            last_layer_is_moe = moe_layer_pattern[-1]

        if transformer_cfg.mtp_num_layers is not None:
            mtp_num_layers = transformer_cfg.mtp_num_layers
            num_moe_layers += last_layer_is_moe * mtp_num_layers
            num_dense_layers += (1 - last_layer_is_moe) * mtp_num_layers
            num_layers = transformer_cfg.num_layers + mtp_num_layers
        else:
            mtp_num_layers = 0
            num_layers = transformer_cfg.num_layers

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

            if not is_gated_delta_net_variant(transformer_cfg.experimental_attention_variant):
                raise ValueError(
                    "Invalid experimental_attention_variant: "
                    f"{transformer_cfg.experimental_attention_variant}"
                )
            linear_flops = num_linear_attention_layers * linear_attention_flops()
        else:
            linear_flops = 0
            num_standard_attention_layers = num_layers

        if transformer_cfg.multi_latent_attention:
            assert not group_query_attention
        expanded = 0
        if transformer_cfg.experimental_attention_variant == "dsa":
            from megatron.core.transformer.experimental_attention_variant.dsa import (
                dsa_attention_flops,
            )

            attention_flops = dsa_attention_flops
            expanded = indexer_flops(
                num_layers,
                mtp_num_layers=mtp_num_layers,
                mtp_use_repeated_layer=transformer_cfg.mtp_use_repeated_layer,
            )
        else:
            attention_flops = (
                mla_attention_flops
                if transformer_cfg.multi_latent_attention
                else self_attention_flops
            )
        forward = linear_flops
        if num_dense_layers:
            forward += num_dense_layers * mlp_flops(legacy_config, total_real_tokens_in_batch)
        if num_moe_layers:
            forward += num_moe_layers * moe_flops(legacy_config, total_real_tokens_in_batch)
        if num_standard_attention_layers:
            forward += num_standard_attention_layers * attention_flops(legacy_config, **batch_stats)
        # MTP norms/projections and output heads belong to the model, not individual layers.
        hidden_size = transformer_cfg.hidden_size
        forward += (
            2
            * total_real_tokens_in_batch
            * (
                mtp_num_layers * (3 * hidden_size + 2 * hidden_size**2)
                + hidden_size * vocab_size * (1 + mtp_num_layers)
            )
        )
        return 3 * forward + expanded

    # Keep legacy non-SiLU GLU accounting unchanged.
    legacy_config = copy.copy(transformer_cfg)
    legacy_config.gated_linear_unit = swiglu
    return int(hybrid_flops() if is_hybrid_model(model_config) else transformer_flops())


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
                    latest_num_floating_point_operations = latest_num_floating_point_operations_uncommitted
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
    print_rank_0(f"megatron.training.get_start_time_from_progress_log: "
                 f"{start_time=}, {start_num_floating_point_operations=}")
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
    initialized_pg_collection = initialize_megatron(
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
        set_ideal_affinity_for_current_gpu()


    if cfg_container.logger.log_progress:
        append_to_progress_log(cfg_container.checkpoint.save, "Starting job")

    sequence_length = cfg_container.model.transformer.max_seq_length_per_sample
    set_jit_fusion_options(
        cfg_container.model.transformer,
        sequence_length=sequence_length,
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
        seq_length=sequence_length,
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
                        _otel_force_flush()      # graceful drain: flush only, keep provider alive
                    else:
                        _end_otel_job_spans()    # hard terminate: end + export the tree now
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
        program_start_global = torch.tensor([_STARTUP_TIMESTAMPS['program_start']], dtype=torch.double, device='cuda')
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
        'time to initialize megatron (seconds): {:.3f}'.format(megatron_init_end - _LEGACY_TRAIN_START_TIME)
    )

    # Note, not entirely accurate as rank 0 might not be the first or last to hit these timestamps
    print_datetime('after in-process setup and before initialize_megatron', timestamp_after_inprocess_setup)
    print_datetime('after in-job setup and before initialize_megatron', timestamp_after_in_job_setup)

    if program_start is not None and main_entry is not None and pretrain_entry is not None:
        # Inject startup deltas into timers
        startup_timers = {
            'startup-program-entry-spread': program_start - program_start_global, # Local program start timestamp vs the global earliest program start timestamp
            'startup-library-setup': main_entry - program_start, # Local library imports
            'startup-program-setup': pretrain_entry - main_entry, # Local __main__ entry to pretrain entry
            'startup-in-process-setup': timestamp_after_inprocess_setup - pretrain_entry, # Local in-process setup
            'startup-in-job-setup': timestamp_after_in_job_setup - timestamp_after_inprocess_setup, # Local in-job setup
            'startup-initialize-megatron': timestamp_after_initialize_megatron - timestamp_after_in_job_setup, # Local initialize megatron
            'startup-set-jit-fusion-options': timestamp_after_set_jit_fusion_options - timestamp_after_initialize_megatron, # Local set JIT fusion options
            'all-reduce-start-timestamps-tensor': megatron_init_end - timestamp_after_set_jit_fusion_options, # 2x All-reduce, first collective call
            'startup-megatron-init-local': megatron_init_end - pretrain_entry, # Local megatron init
            'startup-megatron-init-global': megatron_init_end - program_start_global, # Local megatron init vs the global earliest program start timestamp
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
                cfg_container.checkpoint.replication_jump, cfg_container.checkpoint.replication_factor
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

    # Retain bootstrap groups for model setup without changing the schedule's
    # caller-provided pg_collection/p2p_communicator pair.
    model_pg_collection = pg_collection
    if isinstance(initialized_pg_collection, ProcessGroupCollection):
        if model_pg_collection is None:
            model_pg_collection = initialized_pg_collection
        elif cfg_container.dist.create_separate_param_all_gather_groups:
            model_pg_collection.dp_cp_ag = initialized_pg_collection.dp_cp_ag
            model_pg_collection.expt_dp_ag = initialized_pg_collection.expt_dp_ag

    # Model, optimizer, and learning rate.
    timers('model-and-optimizer-setup', log_level=0).start(barrier=True)
    with _otel_managed_span('model_init', 'megatron.startup.model_init', is_goodput_span=True):
        model, optimizer, opt_param_scheduler = setup_model_and_optimizer(
            model_type,
            model_provider_func=model_provider,
            checkpointing_context=checkpointing_context,
            cfg_container=cfg_container,
            pg_collection=(
                model_pg_collection
                if model_pg_collection is not None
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
                    dataset_provider_parameters = inspect.signature(train_valid_test_dataset_provider).parameters
                    assert "vp_stage" in dataset_provider_parameters, \
                        "vp_stage must be a kwarg in train_valid_test_dataset_provider when using virtual pipeline parallelism"
                    vp_stage_train_valid_test_dataset_provider = \
                        functools.partial(train_valid_test_dataset_provider, vp_stage=vp_stage)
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
        cfg_container.data.dataloader.dataloader_type or 'single',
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

    if cfg_container.model.transformer.gtp_remat_nccl_ub or cfg_container.model.transformer.gtp_expert_remat_nccl_ub:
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
    use_layer_wise_param_layout=True,
    DP=DDP,
    pg_collection=None,
    bucket_sizes=None,
    disable_bucketing_per_chunk=None,
):
    """Wrap each model chunk in DDP, pre-computing per-chunk param layouts as needed.

    Centralises the DDP-wrapping wiring shared between :func:`get_model` and
    unit tests.

    For ``use_layer_wise_distributed_optimizer=True`` and ``use_layer_wise_param_layout=True``:
    forces ``ddp_config.use_distributed_optimizer=True`` (mutated in place; needed
    for reduce-scatter), and computes per-chunk shard-aligned layouts via
    :meth:`LayerWiseDistributedOptimizer.compute_full_param_layout`. With
    ``use_layer_wise_param_layout=False``, no layout is supplied and LayerWise falls back
    to its legacy ``allgather_params`` sync path.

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
            ``use_layer_wise_distributed_optimizer=True`` and ``use_layer_wise_param_layout=True``.
        use_layer_wise_distributed_optimizer: Whether the layerwise wiring runs.
        use_layer_wise_param_layout: When ``use_layer_wise_distributed_optimizer=True``,
            controls whether to compute and supply a shard-aligned param layout
            to DDP. ``False`` keeps LayerWise on its legacy sync path.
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
        if use_layer_wise_distributed_optimizer and use_layer_wise_param_layout:
            ddp_config.use_distributed_optimizer = True
            compute_layout = LayerWiseDistributedOptimizer.compute_full_param_layout
            # Tag params so DDP buffer grouping routes LayerWise-managed matrices
            # (Muon's Newton-Schulz domain) to a shard-aligned buffer and routes
            # everything else (embeddings, biases, layernorm) to a separate
            # DistOpt-style buffer.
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
                all_params = [p for p in chunk.parameters() if p.requires_grad]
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


def _forward_backward_grad_context(train_config):
    """Grad context for a train step's forward/backward pass.

    Returns a tuple of (grad_context, forward_only).
    grad_context is ``torch.no_grad()`` when all layers are frozen (e.g. teacher logits
    dumps), no parameter needs gradients, so there is no reason to build the
    autograd graph. Otherwise returns a no-op context.
    forward_only is True when all layers are frozen, False otherwise.
    """
    grad_context = (
        torch.no_grad() if getattr(train_config, "freeze_all_layers", False) else nullcontext()
    )
    forward_only = getattr(train_config, "freeze_all_layers", False)
    return grad_context, forward_only


def get_model(model_provider_func, model_type=ModelType.encoder_or_decoder, wrap_with_ddp=True, config=None, pg_collection=None, ddp_config=None):
    """Build the model using a supplied or registered finalized wrapper configuration."""
    cfg = get_run_config()
    if ddp_config is None and isinstance(cfg, PretrainConfigContainer):
        ddp_config = cfg.ddp
    args = get_args()
    if config is None:
        config = cfg.model.transformer
    args.model_type = model_type
    if pg_collection is None:
        if wrap_with_ddp and cfg.dist.create_separate_param_all_gather_groups:
            raise RuntimeError("Attach the returned AG handles to pg_collection before get_model")
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()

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
                pg_collection=pg_collection,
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
    if getattr(getattr(cfg, "train", None), "freeze_all_layers", False):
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
        and (isinstance(ddp_config, TorchFullyShardedDataParallelConfig) or ddp_config.use_megatron_fsdp)
    ):
        model = [to_empty_if_meta_device(model_module, device=torch.device("cuda")) for model_module in model]

    # Before TE2.x: The model_module.bfloat16()/model_module.half() above will call the inplace
    #               copy of TE's Float8Tensor, which will write an unwanted value (amax calculated
    #               from the current fp8 param) to its amax_history. The below function will correct
    #               the amax_history back.
    # After TE2.x: Below function is an empty function and does nothing.
    correct_amax_history_if_needed(model)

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
        if config.cuda_graph_impl in ("full_iteration", "local"):
            # DDP initialization must use the CUDA graph capture stream so its retained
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
                use_layer_wise_param_layout=cfg.optimizer.use_layer_wise_param_layout,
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

    # A typed model config owns inputs without replacing an explicit application callback.
    use_model_builder = (
        model_provider_func is None and cfg_container is not None and isinstance(cfg.model, ModelConfig)
    )

    def _build_model_wrapper(wrap_with_ddp: bool, transformer_config=None):
        if use_model_builder:
            from megatron.training.utils import start_memory_history_recording

            start_memory_history_recording(cfg_container.profiling)

            model_config = cfg.model
            builder_cls = model_config.get_builder_cls()

            # Inject selective/all-layer freezing before wrapping so DDP/FSDP only allocates
            # gradient storage for parameters that remain trainable (matching get_model behavior).
            _add_model_freeze_pre_wrap_hook(
                model_config,
                freeze_all_layers=cfg.train.freeze_all_layers,
                freeze_base_model_for_mtp=cfg.model.transformer.freeze_base_model_for_mtp,
            )

            # ModelOpt hooks surround the config's own hooks (including the freezes above):
            # setup (state restore, QAD freeze, LSQ, TE-load) runs first, KD conversion last.
            # They go on a copy, so cfg.model keeps only its own hooks across repeated builds.
            # Only GPT/Hybrid configs have ModelOpt transformations.
            transformations = getattr(model_config, "transformations", None)
            if transformations is not None or cfg.distillation is not None:
                from megatron.post_training.model_hooks import (
                    distillation_hooks,
                    modelopt_setup_hooks,
                )

                model_config = dataclasses.replace(
                    model_config,
                    pre_wrap_hooks=[
                        *modelopt_setup_hooks(model_config, cfg.checkpoint),
                        *model_config.pre_wrap_hooks,
                        *distillation_hooks(model_config, cfg.distillation),
                    ],
                )

            builder = builder_cls(model_config)
            return builder.build_distributed_models(
                pg_collection=pg_collection,
                ddp_config=cfg.ddp,
                overlap_param_gather_with_optimizer_step=cfg.optimizer.overlap_param_gather_with_optimizer_step,
                use_megatron_fsdp=cfg.ddp.use_megatron_fsdp,
                use_torch_fsdp2=isinstance(cfg.ddp, TorchFullyShardedDataParallelConfig),
                wrap_with_ddp=wrap_with_ddp,
                data_parallel_random_init=cfg.rng.data_parallel_random_init,
                use_layer_wise_distributed_optimizer=cfg.optimizer.use_layer_wise_distributed_optimizer,
                use_layer_wise_param_layout=cfg.optimizer.use_layer_wise_param_layout,
            )
        else:
            assert model_provider_func is not None, "Must provide a model config via config_container or a model_provider_func."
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

    offline_kd_cfg = cfg.offline_distillation
    if (
        offline_kd_cfg is not None
        and offline_kd_cfg.teacher_save is not None
        and mpu.is_pipeline_last_stage()
    ):
        from megatron.training.distillation import LogitsSaverHooks

        teacher_save_cfg = offline_kd_cfg.teacher_save
        logits_saver = LogitsSaverHooks(
            save_dir=teacher_save_cfg.directory,
            k=teacher_save_cfg.top_k,
            p=teacher_save_cfg.top_p,
            min_k=teacher_save_cfg.min_k,
            save_dtype=teacher_save_cfg.dtype,
        )
        logits_saver.attach_hooks(unwrapped_model[-1])

    if (
        offline_kd_cfg is not None
        and offline_kd_cfg.student_load is not None
        and mpu.is_pipeline_last_stage()
    ):
        from megatron.training.distillation import StudentLogitsCapture

        student_logits_capture = StudentLogitsCapture()
        student_logits_capture.attach_hooks(unwrapped_model[-1])

    one_logger and one_logger.log_metrics({"app_build_optimzer_start_time": one_logger_utils.get_timestamp_in_ms()})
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

    one_logger and one_logger.log_metrics({"app_build_optimzer_finish_time": one_logger_utils.get_timestamp_in_ms()})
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
        _, train_state.num_floating_point_operations_so_far = upcycling_utils.load_and_upcycle_model(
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
        train_state.iteration = 1
        train_state.resume_iteration = 1
        train_state.resume_num_floating_point_operations = (
            train_state.num_floating_point_operations_so_far
        )
        update_num_microbatches(consumed_samples=train_state.consumed_train_samples, verbose=True)
        save_checkpoint(
            train_state.iteration, model, None, None, train_state.num_floating_point_operations_so_far
        )
        torch.distributed.barrier()
        del dense_model_for_upcycling
        # CPU offload keeps separate optimizer copies of FP32 parameters as well.
        if optimizer is not None and (
            cfg.model.transformer.fp16
            or cfg.model.transformer.bf16
            or cfg.optimizer.optimizer_cpu_offload
        ):
            optimizer.reload_model_params()
        print_rank_0(f'Upcycled checkpoint saved to {cfg.checkpoint.save}')

    if (
        cfg.checkpoint.load is not None or cfg.checkpoint.pretrained_checkpoint is not None
    ) and not args.moe_use_upcycling:
        one_logger and one_logger.log_metrics(
            {'load_checkpoint_start_time': one_logger_utils.get_timestamp_in_ms()}
        )
        timers('load-checkpoint', log_level=0).start(barrier=True)
        with _otel_managed_span('load_checkpoint', 'megatron.checkpoint.load', is_goodput_span=True):

            ckpt_pgc = getattr(unwrapped_model[0], "pg_collection", None)
            train_state.iteration, train_state.num_floating_point_operations_so_far = load_checkpoint(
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
            train_state.resume_iteration = train_state.iteration
            train_state.resume_num_floating_point_operations = (
                train_state.num_floating_point_operations_so_far
            )
            # Checkpoint loading restores progress; training owns the runtime calculator.
            update_num_microbatches(consumed_samples=train_state.consumed_train_samples, verbose=True)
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

    # [ModelOpt]: Load the teacher checkpoint for distillation if applicable.
    # Import locally to prevent circular import: megatron.post_training.checkpointing
    # imports `get_args` from megatron.training at module scope.
    if has_nvidia_modelopt:
        from megatron.post_training.checkpointing import load_kd_teacher_checkpoint

        load_kd_teacher_checkpoint(
            model,
            getattr(cfg_container, "distillation", None),
            student_checkpoint=getattr(cfg_container, "checkpoint", None),
        )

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

    return model, optimizer, opt_param_scheduler


def dummy_train_step(data_iterator):
    """Single dummy training step."""
    cfg = get_run_config()
    sequence_length = cfg.model.transformer.max_seq_length_per_sample
    tp_rank = mpu.get_tensor_model_parallel_rank()
    # Data predicates and model parallelism describe the batch transfer.
    has_cu_seqlens = cfg.data.has_cu_seqlens()
    dataset = cfg.data.dataset
    create_attention_mask = cfg.data.creates_attention_mask() if dataset is not None else None
    dynamic_cp = cfg.model.transformer.dynamic_context_parallel

    BATCH_KEYS = [
        "tokens", "labels", "loss_mask", "position_ids", "attention_mask",
        "cu_seqlens", "cu_seqlens_padded", "max_seqlen", "local_cp_size",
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
                    batch[key] = batch[key].cuda(non_blocking=True) if key in batch and batch[key] is not None else None
            if dataset is None:
                # Callback datasets have no mask config. Agree on the source batch's
                # mask presence before entering optional TP collectives. This metadata
                # exchange is only needed on the skipped-iteration path.
                mask_present = torch.tensor(
                    batch.get("attention_mask") is not None,
                    dtype=torch.bool,
                    device=torch.cuda.current_device(),
                )
                torch.distributed.broadcast(
                    mask_present,
                    src=mpu.get_tensor_model_parallel_src_rank(),
                    group=mpu.get_tensor_model_parallel_group(),
                )
                create_attention_mask = mask_present.item()
            batch = get_batch_on_this_tp_rank(
                batch,
                broadcast_src_rank=mpu.get_tensor_model_parallel_src_rank(),
                broadcast_group=mpu.get_tensor_model_parallel_group(),
                has_cu_seqlens=has_cu_seqlens,
                dynamic_cp=dynamic_cp,
                create_attention_mask_in_dataloader=create_attention_mask,
                cp_size=cfg.model.transformer.context_parallel_size,
                tp_rank=tp_rank,
                micro_batch_size=cfg.train.micro_batch_size,
                seq_length=sequence_length,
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
    samples_seen = [
        loss.pop("_samples_seen") for loss in losses_reduced if "_samples_seen" in loss
    ]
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
        samples_seen = (
            torch.as_tensor(local_samples_seen).detach().to(dtype=torch.int64).view(1)
        )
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


def _reduce_microbatch_losses(losses_reduced, *, is_sft, sft_loss_log_mode, group):
    """Average the per-microbatch losses of a step for reporting.

    ``is_sft`` is the data section's SFT family (``cfg.data.is_sft()``). For the
    two-element (numerator, token count) values: SFT runs average over the trainable tokens of
    the global batch (or, with ``--sft-loss-log-mode microbatch``, over the valid per-microbatch
    means), the others take the ratio of the global sums; one-element values keep the legacy
    per-microbatch mean. Reporting only; gradient normalization is elsewhere.
    """
    loss_reduced = {}
    for key in losses_reduced[0].keys():
        val = [x[key].view(-1) for x in losses_reduced]
        if val[0].numel() == 2:
            if is_sft and sft_loss_log_mode == 'microbatch':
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

                torch.distributed.all_reduce(local_sum, group=group)
                torch.distributed.all_reduce(local_count, group=group)
                loss_reduced[key] = torch.where(
                    local_count > 0,
                    local_sum / local_count.clamp(min=1),
                    torch.zeros_like(local_sum),
                )
            elif is_sft:
                # Average over the total number of tokens across the global batch.
                val = torch.vstack(val).sum(dim=0)
                torch.distributed.all_reduce(val, group=group)
                loss_reduced[key] = torch.where(
                    val[1] > 0,
                    val[0] / val[1].clamp(min=1),
                    torch.zeros_like(val[0]),
                )
            else:
                val = torch.vstack(val).sum(dim=0)
                torch.distributed.all_reduce(val, group=group)
                loss_reduced[key] = val[0] / val[1]
        elif val[0].numel() == 1:
            # legacy behavior, we average over the number of microbatches
            val = torch.cat(val).mean()
            loss_reduced[key] = val
        else:
            raise ValueError(f"Invalid value shape: {val[0].shape} for key {key}")
    return loss_reduced


_STEP_TAIL = {}
"""Per process: 'supported', the world's agreement (settled by the first train_step) that every
step runs its tail through _StepTail (one all-reduce of its scalars); 'exit', the
exit-duration decision the last of them reduced, for checkpoint_and_decide_exit."""


def _step_tail_supported(cfg, optimizer) -> bool:
    """Whether train_step reduces the step's scalars in one world all-reduce.

    Requires --coalesce-step-tail-reductions and, on every rank, an optimizer whose grad
    statistics are a world SUM and whose post-step reductions are redundant
    (``ChainedOptimizer.step_tail_unsupported_reason``). A rank that cannot apply it warns why.
    """
    supported = _STEP_TAIL.get('supported')
    if supported is None:
        reason = None
        if cfg.train.coalesce_step_tail_reductions:
            if cfg.train.vision_pretraining_type is not None:
                reason = "vision pretraining"
            elif not hasattr(optimizer, 'step_tail_unsupported_reason'):
                reason = "the optimizer is not a ChainedOptimizer"
            else:
                reason = optimizer.step_tail_unsupported_reason()
            if reason is not None:
                logger.warning(
                    "--coalesce-step-tail-reductions is set but not applied: %s. Every step "
                    "reduces its scalars separately.",
                    reason,
                )
        local = cfg.train.coalesce_step_tail_reductions and reason is None
        flag = torch.tensor([int(local)], dtype=torch.int, device='cuda')
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
        supported = _STEP_TAIL['supported'] = bool(flag.item())
    return supported


def _grad_norm_on_host(norm_total: float, num_tokens: Optional[int]) -> float:
    """The float ``.item()`` gives for the grad norm the device computes from the reduced fp64
    norm term ``norm_total`` and token count: the same fp32 operations, each correctly rounded on
    both sides (the fp64 -> fp32 cast, ``pow(0.5)`` (a sqrt), ``1.0 / clamp(n, 1)``
    (``Tensor.__rtruediv__``: ``reciprocal()`` times 1.0) and the product)."""
    grad_norm = np.sqrt(np.float32(norm_total))
    if num_tokens is not None:
        grad_norm = grad_norm * (np.float32(1.0) / np.float32(max(num_tokens, 1)))
    return float(grad_norm)


def _step_tail_host_terms(cfg, rerun_state_machine):
    """The step tail's host terms, as the separate reductions it replaces would reduce them.

    Returns:
        ``(terms, rerun, train_time)``: the initial run's rerun request and the exit-duration
        flag (those present), whether the first is present, and the training time the second
        compares.
    """
    terms = []
    rerun = rerun_state_machine.is_initial_run()
    if rerun:
        terms.append(float(rerun_state_machine.rerun_requested))
    train_time = None
    if cfg.train.exit_duration_in_mins:
        train_time = (time.time() - _TRAIN_START_TIME) / 60.0
        terms.append(float(train_time > cfg.train.exit_duration_in_mins))
    return terms, rerun, train_time


class _StepTailReadback:
    """The scalars one step tail left in its pinned output, parsed once they are read.

    ``resolve`` waits on the tail's completion event and parses the reduced scalars: the grad
    norm as the float ``.item()`` gives, the zero count, the token count, the initial run's rerun
    request (any rank), the exit-duration decision, and with the device predicate the world's
    count of non-finite flags (the clip norm's read of the reduced grads). A step whose update
    the predicate withheld fails here, on every rank alike.
    """

    def __init__(
        self, runner, count, has_zeros, has_tokens, has_rerun, exit_time, has_predicate, deferred
    ):
        self.runner = runner
        self.count = count
        self.has_zeros = has_zeros
        self.has_tokens = has_tokens
        self.has_rerun = has_rerun
        self.exit_time = exit_time  # (train_time,) with --exit-duration-in-mins, else None
        self.has_predicate = has_predicate
        self.deferred = deferred
        self.values = None

    def resolve(self):
        """Read the scalars once.

        Returns:
            ``(grad_norm_float, num_zeros, rerun_requested)``.
        """
        if self.values is not None:
            return self.values
        runner = self.runner
        runner.done.synchronize()
        reduced = runner.out[: self.count].tolist()
        if runner.pending is self:
            runner.pending = None
        position = 1
        num_zeros = None
        if self.has_zeros:
            num_zeros = int(reduced[position])
            position += 1
        total_tokens = None
        if self.has_tokens:
            total_tokens = int(reduced[position])
            position += 1
        nonfinite = 0
        if self.has_predicate:
            nonfinite = int(reduced[position])
            position += 1
        rerun = False
        if self.has_rerun:
            rerun = reduced[position] > 0
            position += 1
        if self.exit_time is not None:
            _STEP_TAIL['exit'] = (reduced[position] > 0, self.exit_time[0])
        self.values = (_grad_norm_on_host(reduced[0], total_tokens), num_zeros, rerun)
        if nonfinite or (self.deferred and rerun):
            runner.raise_withheld(nonfinite, rerun)
        return self.values

    def for_log(self, log_num_zeros: bool):
        """``(grad_norm, num_zeros_in_grad)`` as train_step returns them without the readback."""
        grad_norm, num_zeros, _ = self.resolve()
        if log_num_zeros and num_zeros is not None:
            num_zeros = float(np.float32(num_zeros))
        return grad_norm, num_zeros


def _resolve_step_tail_readback(cfg, grad_norm, num_zeros_in_grad):
    """train_step's ``(grad_norm, num_zeros_in_grad)``, read from its step tail where the host
    left that read for after the step (a ``_StepTailReadback``)."""
    if isinstance(grad_norm, _StepTailReadback):
        return grad_norm.for_log(cfg.optimizer.log_num_zeros_in_grad)
    return grad_norm, num_zeros_in_grad


class _StepTail:
    """The step's tail after the DP grad sync, and its scalars in one all-reduce and one read.

    On the current stream: the deferred rest of finalize_model_grads (``DeferredStepTail``), the
    optimizer's grad-norm and zero-count terms, one world SUM all-reduce that also carries, as
    the separate reductions it replaces would, the token count finalize_model_grads left, the
    initial run's rerun request (any) and the exit-duration flag (any), then the grad norm and
    the Adam grad scales from it. With --step-tail-cuda-graph, the first ``WARMUP_CALLS`` calls
    run it eagerly, the next captures it once in a CUDA graph, where its shapes, addresses and
    launches are fixed, and every later call replays that graph: no host work runs between its
    launches. The host terms enter through a pinned buffer written before the replay, and the
    reduced scalars leave through one written by it; the host reads them once, after the
    optimizer's grad bookkeeping (``prepare_grads``), which runs while the replay does.

    With --step-tail-device-predicate the captured tail also decides the update on the device:
    the clip norm's one read of the reduced grads flags any NaN / Inf among them and the
    all-reduce sums that flag over the world; a nonzero sum, or a rerun request, sets the
    persistent ``skip`` flag every fused Adam launch of the step reads, so the update is
    withheld on every rank without a host decision. A replayed step returns before its scalars
    are read: the train loop reads them where it logs them (``_StepTailReadback``) and fails
    there if the update was withheld, while the host issues the optimizer step and the next
    work behind the graph instead of waiting on it.
    """

    WARMUP_CALLS = 2
    """Eager calls before the capture (lazy initialization, the quantile routers' stacked
    histogram)."""

    MAX_SCALARS = 8

    def __init__(self):
        self.calls = 0
        self.graph = None
        self.key = None
        self.host_in = None
        self.out = None
        self.done = None
        self.tokens = None
        self.result = None
        self.host_state = ()
        self.cast_in_shares = False
        self.local_grad_stats = None
        self.predicate_active = False
        self.skip = None
        self.local_nonfinite = None
        self.pending = None

    def raise_withheld(self, nonfinite, rerun):
        """Fail a step whose update the device predicate withheld (every rank reads the same
        reduced counts), naming what this rank flagged."""
        local = bool(self.local_nonfinite is not None and self.local_nonfinite.item())
        raise RuntimeError(
            f"Rank {torch.distributed.get_rank()}: the step tail withheld this step's update: "
            f"{nonfinite} non-finite flag(s) over the world"
            + (", a result validation requested a rerun" if rerun else "")
            + f"; NaN/Inf in this rank's clip-norm read of the reduced grads: {local}"
        )

    def resolve_pending(self):
        """Read the last replayed step's scalars if the train loop has not."""
        if self.pending is not None:
            self.pending.resolve()

    def _device(
        self,
        optimizer,
        tail,
        num_tokens,
        local_grad_stats,
        num_host,
        prepare,
        predicate=False,
        rerun_slot=None,
    ):
        """The tail's device work.

        With ``predicate``, ``local_grad_stats`` also returns the clip read's non-finite flag
        (None: built here, after ``prepare_grads``), the reduced flags join the scalars after the
        token count, and ``skip`` is set from them and the rerun request at host term
        ``rerun_slot``.

        Returns:
            ``(grad_norm, number of scalars, has zero count, predicate)``.
        """
        if tail is not None:
            tail.run(num_tokens)
        if prepare:
            assert not optimizer.prepare_grads(), "no grad scaler: the grads are never non-finite"
            # The step consumes the update plan, so the capture reads this record of it.
            self.cast_in_shares = self._grads_cast_in_shares(optimizer)
        if local_grad_stats is None:
            local_grad_stats = optimizer.local_grad_stats_launcher(with_nonfinite=True)
            assert local_grad_stats is not None, "the device predicate needs the fused clip read"
        stats = local_grad_stats()
        norm_term, num_zeros = stats[0], stats[1]
        device_terms = [norm_term] + ([num_zeros] if num_zeros is not None else [])
        tokens_index = None
        if num_tokens is not None:
            tokens_index = len(device_terms)
            device_terms.append(num_tokens)
        if predicate:
            self.local_nonfinite = stats[2]
            device_terms.append(stats[2].to(torch.float64))
        count = len(device_terms) + num_host
        scalars = torch.empty(count, dtype=torch.float64, device='cuda')
        for i, term in enumerate(device_terms):
            scalars[i].copy_(term.reshape(()))
        if num_host:
            scalars[len(device_terms) :].copy_(self.host_in[:num_host], non_blocking=True)
        torch.distributed.all_reduce(scalars, op=torch.distributed.ReduceOp.SUM)
        self.out[:count].copy_(scalars, non_blocking=True)
        if predicate:
            withheld = scalars[len(device_terms) - 1 : len(device_terms)] > 0
            if rerun_slot is not None:
                host = len(device_terms) + rerun_slot
                withheld = withheld | (scalars[host : host + 1] > 0)
            self.skip.copy_(withheld)
        if num_tokens is not None:
            num_tokens.copy_(scalars[tokens_index])
            scale_grads_by_num_tokens(tail.model, num_tokens)
        grad_norm = optimizer.reduced_grad_norm(scalars[0:1].to(torch.float32))
        optimizer.prepare_adam_grad_scales(grad_norm)
        return grad_norm, count, num_zeros is not None, predicate

    @staticmethod
    def _grads_cast_in_shares(optimizer) -> bool:
        """Whether every chained optimizer with params casts its grads in its shares: then
        ``prepare_grads`` launches nothing and the grads the norm reads stay in place."""
        return all(
            getattr(opt, 'grads_cast_in_shares', False)
            for opt in optimizer.chained_optimizers
            if not getattr(opt, 'is_stub_optimizer', False) and opt.get_parameters()
        )

    def _try_capture(self, cfg, optimizer, tail, num_host, key, rerun_slot):
        """On the capture step: capture the tail and replay it, and return its device result;
        run it eagerly where the norm's fused read cannot be captured; None (nothing ran) where
        it does not qualify. Never tried again after this step; where it is not captured, it
        warns why."""
        predicate = cfg.train.step_tail_device_predicate

        def not_captured(reason):
            logger.warning(
                "--step-tail-cuda-graph%s is set but not applied: %s. The step tail runs "
                "eagerly.",
                " (and with it --step-tail-device-predicate)" if predicate else "",
                reason,
            )

        # Timers below log level 1 are no-ops; finish_grad_norm_fp32 stays on the device.
        reason = None
        if cfg.logger.timing_log_level > 0:
            reason = "--timing-log-level is above 0"
        elif multi_tensor_scale_tensor_impl is None:
            reason = "Transformer Engine has no multi_tensor_scale_tensor"
        elif not self.cast_in_shares:  # as the last prepare_grads left it
            reason = (
                "the grads are not left uncast for the deferred param updates "
                "(--overlap-param-update-with-forward did not apply)"
            )
        if reason is not None:
            not_captured(reason)
            return None
        # Host bookkeeping only (the grads are cast in the shares): it may precede the tail.
        assert not optimizer.prepare_grads(), "no grad scaler: the grads are never non-finite"
        num_tokens = None if tail is None else tail.num_tokens
        local_grad_stats = optimizer.local_grad_stats_launcher(with_nonfinite=predicate)
        if local_grad_stats is None:
            not_captured(
                "one fused launch cannot read the grad norm and the zero count (the CuTe DSL "
                "kernels did not load, or the zero count's regions are not the norm's grads)"
            )
            return self._device(
                optimizer, tail, num_tokens, optimizer.local_grad_stats, num_host, False
            )
        if num_tokens is not None:
            self.tokens = num_tokens.clone()
        if predicate:
            self.skip = torch.zeros(1, dtype=torch.int32, device='cuda')
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            graph, stream=get_shared_capture_stream(), capture_error_mode='thread_local'
        ):
            self.result = self._device(
                optimizer,
                tail,
                self.tokens,
                local_grad_stats,
                num_host,
                False,
                predicate,
                rerun_slot,
            )
        # The host state the capture left for the step, set again after every replay.
        self.host_state = [
            (opt, 'adam_grad_scale', opt.adam_grad_scale) for opt in optimizer.chained_optimizers
        ]
        if tail is not None:
            self.host_state += [
                (chunk, 'pending_grad_scaling', getattr(chunk, 'pending_grad_scaling', None))
                for chunk in tail.model
            ]
        # The graph reads the launcher's table and buffers: they live as long as it does.
        self.graph, self.key, self.local_grad_stats = graph, key, local_grad_stats
        if predicate:
            # From here the graph flags non-finite grads and the fused Adam reads its verdict.
            self.predicate_active = True
            for opt in optimizer.chained_optimizers:
                if hasattr(opt, 'update_skip_flag'):
                    opt.update_skip_flag = self.skip
        graph.replay()
        mark_quantile_bounds_validated()
        return self.result

    def __call__(self, cfg, optimizer, rerun_state_machine, deferred_tails):
        """Run the step tail.

        Returns:
            ``(grad_norm, grad_norm_float)``: the grad norm as the device tensor
            ``get_grad_norm`` returns and as the float its ``.item()`` gives (the same fp32
            operations on the host), or, for a replay that decides the update on the device,
            the ``_StepTailReadback`` that reads it after the step.
        """
        assert len(deferred_tails) <= 1, "one grad scaling per step"
        # The previous step's scalars are read before its buffers are written again.
        self.resolve_pending()
        tail = deferred_tails[0] if deferred_tails else None
        num_tokens = None if tail is None else tail.num_tokens
        host_terms, rerun, train_time = _step_tail_host_terms(cfg, rerun_state_machine)
        if self.out is None:
            self.host_in = torch.zeros(self.MAX_SCALARS, dtype=torch.float64, pin_memory=True)
            self.out = torch.zeros(self.MAX_SCALARS, dtype=torch.float64, pin_memory=True)
            self.done = torch.cuda.Event()
        assert len(host_terms) + 4 <= self.MAX_SCALARS
        # The previous step's copies of these buffers finished before its host read.
        self.host_in.numpy()[: len(host_terms)] = host_terms
        rerun_slot = 0 if rerun else None
        key = (
            id(optimizer),
            None if tail is None else tuple(map(id, tail.model)),
            num_tokens is not None,
            len(host_terms),
        )
        result = None
        replayed = False
        if self.graph is not None and key == self.key:
            if self.tokens is not None:
                self.tokens.copy_(num_tokens)
            self.graph.replay()
            assert not optimizer.prepare_grads(), "no grad scaler: the grads are never non-finite"
            assert self._grads_cast_in_shares(optimizer), "the update plan changed under the graph"
            for obj, name, value in self.host_state:
                setattr(obj, name, value)
            result = self.result
            replayed = True
        elif (
            cfg.train.step_tail_cuda_graph
            and self.graph is None
            and self.calls == self.WARMUP_CALLS
        ):
            result = self._try_capture(cfg, optimizer, tail, len(host_terms), key, rerun_slot)
        if result is None:
            # Eager; once the graph decides on the device, so does this step.
            result = self._device(
                optimizer,
                tail,
                num_tokens,
                None if self.predicate_active else optimizer.local_grad_stats,
                len(host_terms),
                True,
                self.predicate_active,
                rerun_slot,
            )
        grad_norm, count, has_zeros, predicate = result
        self.calls += 1
        self.done.record()
        deferred = replayed and predicate
        readback = _StepTailReadback(
            self,
            count,
            has_zeros,
            num_tokens is not None,
            rerun,
            (train_time,) if cfg.train.exit_duration_in_mins else None,
            predicate,
            deferred,
        )
        if deferred:
            # Every rank goes on without a rerun; a requested one fails the readback, and the
            # device predicate already withheld the update.
            if rerun:
                rerun_state_machine.set_reduced_rerun_request(False)
            # count_zeros hands it on; the count is read with the grad norm.
            optimizer.set_reduced_num_zeros(readback)
            self.pending = readback
            return grad_norm, readback
        grad_norm_float, num_zeros, any_rerun = readback.resolve()
        if rerun:
            rerun_state_machine.set_reduced_rerun_request(any_rerun)
        optimizer.set_reduced_num_zeros(num_zeros)
        return grad_norm, grad_norm_float


_STEP_TAIL_RUNNER = _StepTail()
"""Per process: the step tail train_step runs where ``_step_tail_supported``."""


def train_step(
    forward_step_func,
    data_iterator,
    model,
    optimizer,
    opt_param_scheduler,
    config,
    forward_backward_func,
    iteration=None,
    pg_collection: Optional[
        ProcessGroupCollection | MultiModuleProcessGroupCollection
    ] = None,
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
    args = get_args()
    cfg = get_run_config()
    sequence_length = cfg.model.transformer.max_seq_length_per_sample
    timers = get_timers()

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
    save_params_in_this_iteration = (checkpoint.save_params_interval is not None and
                                     (iteration + 1) % checkpoint.save_params_interval == 0)
    save_activations_in_this_iteration = (checkpoint.save_activations_interval is not None and
                                          (iteration + 1) % checkpoint.save_activations_interval == 0)
    save_tpe_in_this_iteration = (checkpoint.save_tokens_per_expert_interval is not None and
                                  (iteration + 1) % checkpoint.save_tokens_per_expert_interval == 0)
    save_wgrads_in_this_iteration = (checkpoint.save_wgrads_interval is not None and
                                     (iteration + 1) % checkpoint.save_wgrads_interval == 0)
    save_dgrads_in_this_iteration = (checkpoint.save_dgrads_interval is not None and
                                     (iteration + 1) % checkpoint.save_dgrads_interval == 0)
    # The step's tail and its scalars in one all-reduce (_StepTail); the host grad norm then.
    step_tail = _step_tail_supported(cfg, optimizer)
    grads_prepared = False
    grad_norm = grad_norm_float = None
    while rerun_state_machine.should_run_forward_backward(rerun_data_iterator):
        if grads_prepared:
            # The forward-backward reruns: the prepared step is not taken.
            optimizer.discard_prepared_grads()
            grads_prepared = False

        # Set grad to zero.
        for model_chunk in model:
            model_chunk.zero_grad_buffer()
            # If saving main_grads in this iteration, then all-reduce instead of reduce-scatter.
            model_chunk.force_all_reduce = save_wgrads_in_this_iteration
        optimizer.zero_grad()

        if has_nvidia_modelopt and is_distillation_model(model):
            # Pipeline-parallel distillation stacks student and teacher tensors.
            adjust_tensor_shapes_fn = get_tensor_shapes_adjust_fn_for_distillation(
                model,
                seq_length=sequence_length,
                micro_batch_size=cfg.train.micro_batch_size,
                decoder_seq_length=None,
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
                if full_cg_captured:
                    # A replayed graph runs no param-gather hook that could issue deferred
                    # param updates: complete them before staging.
                    for optim_instance in mxfp8_overlap_optimizers:
                        optim_instance.flush_deferred_param_updates()
                for optim_instance in mxfp8_overlap_optimizers:
                    optim_instance._copy_main_params_to_param_buffer()
                # The previous step's deferred param updates run on a side stream; each bucket
                # group's param all-gather waits on its update.
                issue_deferred_param_updates(mxfp8_overlap_optimizers)
            else:
                for optim_instance in mxfp8_overlap_optimizers:
                    optim_instance.flush_deferred_param_updates()

        if getattr(config, "sequence_packing_scheduler", None) is not None:
            if not has_wrapped_data_iterator:
                (
                    packed_data_iterator,
                    scheduled_num_microbatches,
                    total_real_tokens_in_batch,
                    seqlen_squared_sum_in_batch,
                ) = wrap_data_iterator(
                    data_iterator,
                    config,
                    get_num_microbatches(),
                    pg_collection=get_attr_wrapped_model(model[0], "pg_collection"),
                )
                set_seqlen_stats_in_iteration(
                    total_real_tokens_in_batch,
                    seqlen_squared_sum_in_batch,
                )
                has_wrapped_data_iterator = True
                rerun_data_iterator = packed_data_iterator
            forward_backward_data_iterator = packed_data_iterator
        else:
            scheduled_num_microbatches = get_num_microbatches()
            forward_backward_data_iterator = data_iterator

        # Forward pass.
        if save_activations_in_this_iteration:
            enable_activation_logging(model, checkpoint.save)
        if save_tpe_in_this_iteration:
            enable_tokens_per_expert_logging(model, checkpoint.save)
        if save_dgrads_in_this_iteration:
            enable_dgrad_logging(model, checkpoint.save)
        grad_context, forward_only = _forward_backward_grad_context(cfg.train)
        _fb_cm = (
            span_cm("megatron.train.iteration.forward_backward", tracer=_otel_step_tracer, num_microbatches=scheduled_num_microbatches)
            if _otel_sg_enabled('forward_backward') and _otel_step_tracer is not None else nullcontext()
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
        step_tail_cm = defer_step_tail() if step_tail else nullcontext([])
        with (
            grad_context,
            tensor_metric_context,
            _fb_cm,
            gradient_finalization_context,
            step_tail_cm as deferred_tails,
        ):
            losses_reduced = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=forward_backward_data_iterator,
                model=model,
                num_microbatches=scheduled_num_microbatches,
                seq_length=sequence_length,
                micro_batch_size=cfg.train.micro_batch_size,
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

        if step_tail:
            grad_norm, grad_norm_float = _STEP_TAIL_RUNNER(
                cfg, optimizer, rerun_state_machine, deferred_tails
            )
            grads_prepared = True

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
        if grads_prepared:
            optimizer.discard_prepared_grads()
        return {}, True, should_checkpoint, should_exit, exit_code, None, None, 0, None, scheduled_num_microbatches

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

    # The params norm of the previous iteration, whose deferred updates this forward applied.
    compute_params_norm = _deferred_params_norm.pop('compute', None)
    if compute_params_norm is not None:
        for optim_instance in getattr(optimizer, 'chained_optimizers', [optimizer]):
            if isinstance(optim_instance, DistributedOptimizer):
                optim_instance.flush_deferred_param_updates()
        squared_norm = compute_params_norm()
        _deferred_params_norm['squared'] = torch.empty(
            squared_norm.shape, dtype=squared_norm.dtype, pin_memory=True
        )
        _deferred_params_norm['squared'].copy_(squared_norm, non_blocking=True)
        _deferred_params_norm['copied'] = torch.cuda.Event()
        _deferred_params_norm['copied'].record()

    # Update parameters.

    timers('optimizer', log_level=1).start(barrier=config.barrier_with_L1_time)
    _opt_cm = (
        span_cm("megatron.train.iteration.optimizer", tracer=_otel_step_tracer)
        if _otel_sg_enabled('optimizer') and _otel_step_tracer is not None else nullcontext()
    )
    with _opt_cm as _opt_span:
        if grads_prepared:
            update_successful, grad_norm, num_zeros_in_grad = (
                optimizer.step_with_prepared_grads(False, grad_norm)
            )
        else:
            update_successful, grad_norm, num_zeros_in_grad = optimizer.step()
        if _opt_span is not None:
            _otel_set_attrs(_opt_span, {
                "megatron.update_successful": bool(update_successful),
            })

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
        assert getattr(pg_collection, _required, None) is not None, (
            f"model pg_collection used by train_step must define {_required}"
        )
    mp_group = pg_collection.mp
    # gtp_remat-inclusive: the reported global per-token loss must cover gtp_remat peers' distinct
    # tokens (replicate dp_cp would report a 1/gtp_remat subsample -> per-step noisy). Display-only.
    dp_cp_group = getattr(pg_collection, 'dp_cp_gtp_remat', None) or pg_collection.dp_cp
    is_last_stage = is_pp_last_stage(pg_collection.pp)
    if step_tail:
        # Every rank took these from the step's one all-reduce, and its update cannot fail
        # (_step_tail_supported): the model-parallel MIN and MAX below would return them as they
        # are, the stats as fp32.
        assert update_successful
        grad_norm = grad_norm_float
        if isinstance(grad_norm_float, _StepTailReadback):
            # Read with the grad norm after the step (_resolve_step_tail_readback).
            num_zeros_in_grad = None
        elif cfg.optimizer.log_num_zeros_in_grad:
            num_zeros_in_grad = float(np.float32(num_zeros_in_grad))
    else:
        # when freezing sub-models we may have a mixture of successful and unsucessful ranks,
        # so we must gather across mp ranks
        if cfg.train.check_optimizer_step_success:
            update_successful = logical_and_across_model_parallel_group(
                update_successful, group=mp_group
            )
        # grad_norm and num_zeros_in_grad will be None on ranks without trainable params,
        # so we must gather across mp ranks
        if not cfg.train.skip_sync_grad_norm_across_mp:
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
        increment = _get_optimizer_param_scheduler_increment(
            args, samples_seen_in_iteration
        )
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
        loss_reduced = _reduce_microbatch_losses(
            losses_reduced,
            is_sft=cfg.data.is_sft(),
            # Plain/legacy GPT dataset configs have no SFT reporting override.
            sft_loss_log_mode=getattr(cfg.data.dataset, "sft_loss_log_mode", "token-weighted"),
            group=dp_cp_group,
        )
        return (
            loss_reduced,
            skipped_iter,
            should_checkpoint,
            should_exit,
            exit_code,
            grad_norm,
            num_zeros_in_grad,
            log_max_attention_logit,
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
        main_indexers = sum(ratio == 4 for ratio in ratios[: transformer_cfg.num_layers])
        mtp_indexers_per_depth = sum(
            ratio == 4 for ratio in ratios[transformer_cfg.num_layers : tracker_layers]
        )
        mtp_indexer_repeats = 1 if transformer_cfg.mtp_use_repeated_layer else parsed_pattern.mtp_num_depths
        indexer_layers = main_indexers + (mtp_indexers_per_depth * mtp_indexer_repeats)
    else:
        indexer_layers = sum(ratio == 4 for ratio in ratios[:tracker_layers])

    return tracker_layers, 0 if transformer_cfg.csa_dense_mode else indexer_layers


def _zero_loss_sum() -> torch.Tensor:
    """A fresh loss sum for training_log, filled on the device (no host copy, no sync)."""
    return torch.zeros(1, dtype=torch.float, device='cuda')


class _DeferredLogLine:
    """training_log's stdout line, completed once its loss sums reach the host.

    ``defer`` stacks the line's loss sums into one device tensor and starts one non-blocking
    copy of it to pinned memory, instead of one ``.item()`` (a stream sync) per key; the
    previous deferred line is printed first. ``flush`` waits for that copy and hands the host
    values to the line's ``emit``. The values are those ``.item()`` would return; with
    ``--defer-loss-log-reads`` only the moment the line prints moves, to the next log point.
    """

    def __init__(self):
        self.pending = None

    def defer(self, loss_sums: list, emit: Callable[[list], None]) -> None:
        """Print the pending line, then start the read of ``loss_sums`` (one-element tensors)
        and hold ``emit`` for the next ``flush``."""
        self.flush()
        host = copied = None
        if loss_sums:
            assert all(t.numel() == 1 for t in loss_sums), "a logged loss sum is one scalar"
            # cat promotes exactly (bf16/fp32 -> fp32), and fp64 holds any of them exactly:
            # the host floats equal what ``.item()`` returns.
            stacked = torch.cat([t.detach().reshape(1) for t in loss_sums]).to(torch.float64)
            host = torch.empty(len(loss_sums), dtype=torch.float64, pin_memory=True)
            host.copy_(stacked, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record()
        self.pending = (host, copied, emit)

    def flush(self) -> None:
        """Print the pending line, if any."""
        if self.pending is None:
            return
        host, copied, emit = self.pending
        self.pending = None
        if copied is not None:
            copied.synchronize()
        emit([] if host is None else host.tolist())


_DEFERRED_LOG_LINE = _DeferredLogLine()
"""Per process: the training_log line whose loss sums are still being read."""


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
    model=None,
    callback_manager: CallbackManager | None = None,
    packed_sequence_stats: Optional[Dict[str, float]] = None,
    num_microbatches: int | None = None,
    embedding_min_norm_metrics: Dict[str, float] | None = None,
):
    """Log training information such as losses, timing, ...."""
    callback_manager = normalize_callbacks(callback_manager)
    train_state = get_train_state()
    cfg = get_run_config()
    sequence_length = cfg.model.transformer.max_seq_length_per_sample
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
            # A missing sum starts from a device fill, not a host tensor copied in (a sync).
            if key not in total_loss_dict:
                total_loss_dict[key] = _zero_loss_sum()
            total_loss_dict[key] = total_loss_dict[key] + loss_dict[key]
        else:
            value = loss_dict[key].float().sum().item()
            is_nan = value == float('inf') or value == -float('inf') or value != value
            got_nan = got_nan or is_nan
    total_loss_dict[nan_iters_key] = total_loss_dict.get(nan_iters_key, 0) + int(got_nan)

    # Logging.
    timers_to_log = []
    if cfg.logger.timing_log_level >= 1:
        timers_to_log.extend([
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
        ])
    if cfg.logger.timing_log_level >= 2:
        timers_to_log.extend([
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
        ])
    # Count independent sequences; weight-sharding ranks may share a sequence through CP.
    batch_size = (
        cfg.train.micro_batch_size
        * cfg.get_batch_parallel_size()
        * get_num_microbatches()
    )

    # Track app tag & app tag ID
    one_logger_utils.track_app_tag(batch_size, safe_get_world_size(), sequence_length)

    total_iterations = total_loss_dict[advanced_iters_key] + total_loss_dict[skipped_iters_key]
    if packed_sequence_stats and wandb_writer:
        wandb_writer.log(packed_sequence_stats, iteration)

    # learning rate will be None on ranks without trainable params, so we must gather across mp ranks
    _lr_mp_group = pg_collection.mp if pg_collection is not None else None
    learning_rate: float | None = reduce_max_stat_across_model_parallel_group(
        learning_rate, group=_lr_mp_group
    )
    if learning_rate is None and cfg.train.freeze_all_layers:
        learning_rate = 0.0
    # Tensorboard values.
    if writer and (iteration % cfg.logger.tensorboard_log_interval == 0):
        if wandb_writer:
            wandb_writer.log({'samples vs steps': train_state.consumed_train_samples}, iteration)
        if learning_rate is not None:
            writer.add_scalar('learning-rate', learning_rate, iteration)
            writer.add_scalar('learning-rate vs samples', learning_rate, train_state.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'learning-rate': learning_rate}, iteration)
        if train_state.skipped_train_samples > 0:
            writer.add_scalar('skipped-train-samples', train_state.skipped_train_samples, iteration)
            if wandb_writer:
                wandb_writer.log({'skipped-train-samples': train_state.skipped_train_samples}, iteration)
        writer.add_scalar('batch-size', batch_size, iteration)
        writer.add_scalar('batch-size vs samples', batch_size, train_state.consumed_train_samples)
        if wandb_writer:
            wandb_writer.log({'batch-size': batch_size}, iteration)
        for key in loss_dict:
            writer.add_scalar(key, loss_dict[key], iteration)
            writer.add_scalar(key + ' vs samples', loss_dict[key], train_state.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({key: loss_dict[key]}, iteration)
        if cfg.logger.log_loss_scale_to_tensorboard:
            writer.add_scalar('loss-scale', loss_scale, iteration)
            writer.add_scalar('loss-scale vs samples', loss_scale, train_state.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'loss-scale': loss_scale}, iteration)
        if cfg.logger.log_world_size_to_tensorboard:
            writer.add_scalar('world-size', safe_get_world_size(), iteration)
            writer.add_scalar('world-size vs samples', safe_get_world_size(), train_state.consumed_train_samples)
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
            writer.add_scalar('params-norm vs samples', params_norm, train_state.consumed_train_samples)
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
        model_config = get_model_config(model[0]) if model else getattr(cfg.model, 'transformer', None)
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
        # A single load-balancing type is stored as a plain string; a substring test would
        # then match "aux_loss" inside "seq_aux_loss" and "global_aux_loss".
        load_balancing_types = cfg.model.transformer.moe_router_load_balancing_type
        if isinstance(load_balancing_types, str):
            load_balancing_types = [load_balancing_types]
        if "aux_loss" in load_balancing_types:
            track_names.append("load_balancing_loss")
        if "seq_aux_loss" in load_balancing_types:
            track_names.append("seq_load_balancing_loss")
        if "global_aux_loss" in load_balancing_types:
            track_names.append("global_load_balancing_loss")
        if cfg.model.transformer.moe_z_loss_coeff is not None:
            track_names.append("z_loss")

        if is_hybrid_model(cfg.model):
            from megatron.core.models.hybrid.hybrid_layer_allocation import (
                Symbols,
                parse_hybrid_pattern,
            )

            parsed_pattern = parse_hybrid_pattern(cfg.model.hybrid_layer_pattern)
            main_pattern = parsed_pattern.main_pattern or ""
            mtp_pattern = parsed_pattern.mtp_pattern or ""
            main_moe_layers = main_pattern.count(Symbols.MOE)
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
        )

    # Log MTP metrics.
    if cfg.model.transformer.mtp_num_layers is not None:
        mtp_loss_scale = 1 / (num_microbatches or get_num_microbatches())
        MTPLossLoggingHelper.track_mtp_metrics(
            mtp_loss_scale, iteration, writer, wandb_writer, total_loss_dict
        )

    # Track sparse attention indexer loss.
    if cfg.model.transformer.dsa_indexer_loss_coeff is not None and cfg.model.transformer.dsa_indexer_loss_coeff > 0:
        indexer_loss_scale = 1 / (num_microbatches or get_num_microbatches())
        if isinstance(pg_collection, MultiModuleProcessGroupCollection):
            assert pg_collection.has_language_model(), (
                "DSA indexer logging requires a language-model ProcessGroupCollection"
            )
            pg_collection = pg_collection.get_language_model_collection()
        if pg_collection is None:
            # Compatibility path for legacy training entrypoints such as tasks/finetune_utils.py.
            # The core logger still receives explicit groups and does not read MPU globals.
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['pp', 'dp', 'dp_cp', 'gtp_remat']
            )
        assert isinstance(
            pg_collection, ProcessGroupCollection
        ), "DSA indexer logging requires a ProcessGroupCollection"
        indexer_tracker_layers, indexer_layer_count = _get_indexer_logging_layer_counts(cfg.model)
        DSAIndexerLossLoggingHelper.track_indexer_metrics(
            loss_scale=indexer_loss_scale,
            iteration=iteration,
            writer=writer,
            pg_collection=pg_collection,
            wandb_writer=wandb_writer,
            total_loss_dict=total_loss_dict,
            num_layers=indexer_tracker_layers,
            num_indexer_layers=indexer_layer_count,
            preserve_groups=cfg.model.transformer.cuda_graph_impl != "none",
        )

    # Dump memory snapshot and print metrics to stdout.
    if iteration % cfg.logger.log_interval == 0 or is_first_iteration:
        should_prof_rank = (cfg.profiling.profile_ranks == [] or safe_get_rank() in cfg.profiling.profile_ranks)  # [] is all ranks
        if cfg.profiling.record_memory_history and (should_prof_rank or torch.distributed.get_backend() == 'fake'):
            rank = safe_get_rank()
            base, ext = os.path.splitext(cfg.profiling.memory_snapshot_path)
            snapshot_filename = f"{base}_{rank}{ext}"
            torch.cuda.memory._dump_snapshot(snapshot_filename)

        elapsed_time = timers('interval-time').elapsed(barrier=True, reset=should_reset)
        elapsed_time_per_iteration = elapsed_time / total_iterations
        llm_world_size = cfg.get_model_world_size()

        throughput = num_floating_point_operations(
            cfg.model,
            batch_size,
            sequence_length=sequence_length,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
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

        # OTel: snapshot the accumulator state BEFORE it is torn down. The loss sums are
        # zeroed just below when should_reset, and the should_reset block further down zeroes
        # advanced/skipped/nan_iters -- so anything read after that point sees 0.0 loss and 0
        # skipped iterations on EVERY export. The losses reach the emission through the
        # deferred line (its averages); the skipped count is taken here.
        _otel_telemetry_log = get_telemetry()
        _otel_skipped_iters_snapshot = 0
        if _otel_telemetry_log is not None and _otel_telemetry_log.is_exporting:
            _otel_skipped_iters_snapshot = int(total_loss_dict.get(skipped_iters_key, 0))

        # The loss sums leave the device in one non-blocking copy (_DeferredLogLine); the
        # line that prints them is completed below, or at the next log point with
        # --defer-loss-log-reads.
        loss_keys = [
            key
            for key in total_loss_dict
            if key not in [advanced_iters_key, skipped_iters_key, nan_iters_key]
        ]
        loss_sums = [total_loss_dict[key] for key in loss_keys]
        loss_divisor = float(max(1, total_loss_dict[advanced_iters_key]))
        if should_reset:
            for key in loss_keys:
                total_loss_dict[key] = _zero_loss_sum()
        loss_string_at = len(log_string)
        if cfg.model.transformer.num_moe_experts is not None and moe_log_string:
            log_string += moe_log_string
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
        callback_manager.callback_context.throughput = throughput if cfg.logger.log_throughput else None
        callback_manager.trigger("on_log")
        log_string += "".join(log_fragments)
        head, tail = log_string[:loss_string_at], log_string[loss_string_at:]

        # OTel: emit training metrics at log interval (export rank only), with the line. The
        # skipped-iteration count comes from the snapshot taken above, before the accumulators
        # were reset; everything else is taken now.
        otel_metrics = None
        if _otel_telemetry_log is not None and _otel_telemetry_log.is_exporting:
            otel_metrics = dict(
                meter=_otel_telemetry_log.meter,
                step_duration_ms=elapsed_time_per_iteration * 1000.0,
                throughput_tflops=throughput if cfg.logger.log_throughput else None,
                grad_norm=grad_norm,
                learning_rate=learning_rate,
                skipped_iters=_otel_skipped_iters_snapshot,
                tokens_per_sec=(
                    batch_size * get_training_data_sequence_length(cfg) / elapsed_time_per_iteration
                    if elapsed_time_per_iteration > 0 else None
                ),
                memory_allocated_gb=(
                    torch.cuda.max_memory_allocated() / (1024 ** 3)
                    if torch.cuda.is_available() else None
                ),
            )

        def emit(sums):
            """Print the line with the loss averages; the OTel metrics go with it."""
            averages = [total / loss_divisor for total in sums]
            losses = ''.join(
                ' {}: {:.6E} |'.format(key, avg)
                for key, avg in zip(loss_keys, averages)
                if avg >= 0.0
            )
            print_rank_last(head + losses + tail)
            if otel_metrics is not None:
                from megatron.core.telemetry.training_metrics import record_training_metrics

                record_training_metrics(loss=averages[0] if averages else None, **otel_metrics)

        _DEFERRED_LOG_LINE.defer(loss_sums, emit)
        if not cfg.logger.defer_loss_log_reads:
            _DEFERRED_LOG_LINE.flush()

        reported_memory_in_this_iteration = False
        if report_memory_flag:
            # Report memory after optimizer state has been initialized.
            if torch.distributed.get_rank() == 0:
                num_microbatches = get_num_microbatches()
                report_theoretical_memory(
                    cfg, sequence_length=sequence_length, micro_batch_size=cfg.train.micro_batch_size,
                    data_parallel_size=cfg.get_data_parallel_size(), world_size=safe_get_world_size(),
                    num_microbatches=num_microbatches, verbose=True,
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
        if cfg.logger.log_memory_interval is not None and iteration % cfg.logger.log_memory_interval == 0 and \
            not reported_memory_in_this_iteration:
            report_memory(
                f'(after {iteration} iterations)',
                process_group=pg_collection.dp if pg_collection is not None else None,
            )
        # Write timers to wandb, don't reset the counts.
        if cfg.logger.log_timers_to_tensorboard:
            timers.write(timers_to_log, writer, iteration, normalizer=cfg.logger.log_interval, reset=False)
            timers.write(timers_to_log, wandb_writer, iteration, normalizer=cfg.logger.log_interval, reset=False)
        # Log timers to stdout
        timers.log(timers_to_log, normalizer=cfg.logger.log_interval, reset=should_reset)

    return report_memory_flag


# --log-params-norm with deferred param updates (DistributedOptimizer): 'compute' is set at the
# log point of an iteration whose updates are deferred and run by the next train_step after its
# forward; that step leaves the squared norm in pinned memory under 'squared' for the next log
# point, with the event that completes its device-to-host copy under 'copied'.
_deferred_params_norm = {}


def _optimizer_defers_param_updates(optimizer) -> bool:
    """Whether the last optimizer step left param updates for the next forward."""
    return any(
        getattr(optim_instance, '_pending_param_updates', None)
        for optim_instance in getattr(optimizer, 'chained_optimizers', [optimizer])
    )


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
    cfg = get_run_config()
    sequence_length = get_training_data_sequence_length(cfg)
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

    tokens_so_far = train_state.consumed_train_samples * sequence_length
    saved_ckpt_prefix = 'Saving async checkpoint' if checkpoint.async_save else 'Saved checkpoint'
    append_to_progress_log(
        checkpoint.save,
        f"{saved_ckpt_prefix}\tIteration: {iteration}\t"
        f"Job throughput: {job_throughput:.1f} TFLOP/s/GPU\t"
        f"Cumulative throughput: {cumulative_throughput:.1f} TFLOP/s/GPU\t"
        f"Floating-point operations: {num_floating_point_operations_so_far:.2e}\t"
        f"Tokens (in billions): {tokens_so_far / 10**9:.2f}"
    )


def _assert_param_gather_overlap_model(model_chunk):
    """Assert that a model chunk implements the parameter-gather overlap lifecycle."""
    # MimoModel is a composite wrapper rather than a DDP instance, but delegates this
    # interface to its active inner DDP modules.
    required_methods = (
        'enable_forward_pre_hook',
        'disable_forward_pre_hook',
        'start_param_sync',
    )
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
        with _otel_managed_span('checkpoint', 'megatron.checkpoint.reclaim_memory', is_goodput_span=True):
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
        dp_gtp_remat_group = getattr(ckpt_pgc, "dp_gtp_remat", None) if ckpt_pgc is not None else None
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
            report_memory(f"(before save_checkpoint for iteration {iteration})", process_group=dp_gtp_remat_group)

        # Save checkpoint.
        with _otel_managed_span('checkpoint', 'megatron.checkpoint.save', is_goodput_span=True, **{'megatron.iteration': iteration}):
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
            with _otel_managed_span('checkpoint', 'megatron.checkpoint.report_memory', is_goodput_span=True):
                report_memory(f"(after save_checkpoint for iteration {iteration})", process_group=dp_gtp_remat_group)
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
    with _otel_managed_span('job', span_name, is_goodput_span=True, **{'megatron.sniff_test.tag': tag}):
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=['ep', 'dp', 'tp'],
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
    nsys_nvtx_context = None,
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
        and (len(cfg.profiling.profile_ranks) == 0 or
             torch.distributed.get_rank() in cfg.profiling.profile_ranks)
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
        _STEP_TAIL_RUNNER.resolve_pending()
        reduced = _STEP_TAIL.pop('exit', None)
        if reduced is not None:
            # Decided on every rank's clock by the training step's one all-reduce.
            done, train_time = reduced
        else:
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
    if (
        cfg.train.exit_interval
        and iteration % cfg.train.exit_interval == 0
    ) or (
        args.phase_transition_iterations
        and iteration in args.phase_transition_iterations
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
    sequence_length = cfg.model.transformer.max_seq_length_per_sample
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

    # Iterations.
    iteration = train_state.iteration
    # Make sure rerun_state_machine has the right iteration loaded from checkpoint.
    rerun_state_machine = get_rerun_state_machine()
    if rerun_state_machine.current_iteration != iteration:
        print_rank_0(f"Overwriting rerun_state_machine.current_iteration from "
                     f"{rerun_state_machine.current_iteration} to {iteration}...")
        rerun_state_machine.current_iteration = iteration

    # Track E2E metrics at the start of training.
    one_logger_utils.on_train_start(
        iteration=iteration,
        consumed_train_samples=train_state.consumed_train_samples,
        train_samples=cfg.train.train_samples,
        seq_length=get_training_data_sequence_length(cfg),
        train_iters=cfg.train.train_iters,
        save=cfg.checkpoint.save,
        async_save=cfg.checkpoint.async_save,
        log_throughput=cfg.logger.log_throughput,
        num_floating_point_operations_so_far=train_state.num_floating_point_operations_so_far,
    )

    # Setup some training config params.
    config.grad_scale_func = optimizer.scale_loss if optimizer is not None else None
    config.timers = timers
    # MFSDP v2 always reduces gradients during backward -- that is how FSDP shards them --
    # and defers only the DP-outer axis to the last microbatch, so it needs no_sync_func to
    # know which backward that is. Without it every backward finalizes that axis, the
    # accumulation buffer is dropped, and only the last microbatch's gradient survives.
    # DDP and MFSDP v1 instead reduce during backward only when overlap_grad_reduce is on,
    # so without that flag there is nothing for no_sync to suppress.
    if isinstance(model[0], FullyShardedDataParallelV2) or (
        isinstance(model[0], (FullyShardedDataParallelV1, DDP)) and cfg.ddp.overlap_grad_reduce
    ):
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
    forward_backward_func = get_forward_backward_func(
        schedule_pg_collection=pg_collection
    )
    if cfg.model.transformer.cuda_graph_impl == "full_iteration":
        forward_backward_func = FullCudaGraphWrapper(
            forward_backward_func,
            cuda_graph_warmup_steps=cfg.model.transformer.cuda_graph_warmup_steps,
            use_single_mempool=config.cuda_graph_use_single_mempool,
        )
    # Wrap forward_backward_func for overflow handling with moe_expert_rank_capacity_factor
    if cfg.model.transformer.moe_expert_rank_capacity_factor is not None:
        copy_main_params = cfg.optimizer.reuse_grad_buf_for_mxfp8_param_ag and cfg.optimizer.overlap_param_gather
        forward_backward_func = PagedStashRunner(
            config,
            copy_main_params,
            model,
            optimizer,
            forward_backward_func,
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
            'seq_length': get_training_data_sequence_length(cfg),
        }

    # Cache into one-logger for callback.
    if one_logger:
        with one_logger.get_context_manager():
            one_logger.store_set('get_e2e_base_metrics', get_e2e_base_metrics)

    prof = None
    nsys_nvtx_context = None # reference to context for nsys profiling, so it can be cleaned up
    if (
        cfg.profiling.use_pytorch_profiler
        and (len(cfg.profiling.profile_ranks) == 0 or
             torch.distributed.get_rank() in cfg.profiling.profile_ranks)
    ):
        if cfg.profiling.pytorch_profiler_collect_chakra:
            et_dir = Path(f"{cfg.logger.tensorboard_dir}/../chakra")
            et_dir.mkdir(parents=True, exist_ok=True)
            et = torch.profiler.ExecutionTraceObserver().register_callback(f"{et_dir}/rank-{torch.distributed.get_rank()}.json.gz")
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

    # Initialize CUDA Graphs helper.
    if cfg.model.transformer.cuda_graph_impl == "transformer_engine":
        cuda_graph_helper = TECudaGraphHelper(
            model=model,
            config=config,
            seq_length=sequence_length,
            micro_batch_size=cfg.train.micro_batch_size,
            optimizers=[optimizer],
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
            cfg.train.train_samples and train_state.consumed_train_samples >= cfg.train.train_samples
        )

    callback_manager.trigger("on_train_start")

    # Run training iterations till done.
    while not _finished_training(iteration):
        # At each checkpoint-interval boundary, re-root into a new trace so this
        # pass's iteration + (this interval's) checkpoint/eval/sniff form one compact
        # trace instead of accreting into a run-long one. Must be the first thing in
        # the pass so everything below nests under the current interval root.
        _maybe_reroot_otel_interval()
        if ((cfg.profiling.use_nsys_profiler or cfg.profiling.use_pytorch_profiler)
            and (len(cfg.profiling.profile_ranks) == 0 or
                 torch.distributed.get_rank() in cfg.profiling.profile_ranks)):
            # Enable NVTX range when profiling starts and nvtx_ranges is set.
            if iteration == cfg.profiling.profile_step_start and cfg.profiling.nvtx_ranges:
                configure_nvtx_profiling(True)
            if cfg.profiling.use_pytorch_profiler:
                prof.step()
            elif iteration == cfg.profiling.profile_step_start:
                torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
                if cfg.profiling.record_shapes:
                    nsys_nvtx_context = torch.autograd.profiler.emit_nvtx(record_shapes=cfg.profiling.record_shapes)
                    nsys_nvtx_context.__enter__()

        # Fault-tolerance heartbeat at the top of the loop -- uninstrumented
        # main-thread work that sits in the post-checkpoint gap alongside the
        # exit-duration barrier.
        with _otel_managed_span('checkpoint', 'megatron.checkpoint.ft_heartbeat', is_goodput_span=True):
            ft_integration.on_checkpointing_start()
        # Non-blocking finalize of the *previous* async checkpoint, on the
        # training critical path -- this is the "exposed" cost the async save
        # imposes back on the loop (the flip side of the background write span
        # on the worker), and shows up as a per-iteration gap near checkpoint
        # boundaries. Cheap most iterations, blocks when finalizing.
        with _otel_managed_span('checkpoint', 'megatron.checkpoint.save.finalize', is_goodput_span=True):
            maybe_finalize_async_save(blocking=False)
        ft_integration.on_checkpointing_end(is_async_finalization=True)
        # Update the timeout for all process groups after initialization
        # We update the timeout after the first successful iteration,
        # which takes longer than others usually
        if cfg.dist.distributed_timeout_seconds_after_init is not None and iteration == start_iteration+1:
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
        update_num_microbatches(train_state.consumed_train_samples, consistency_check=False, verbose=True)
        # A batch-size transition saves a checkpoint and exits for a relaunch unless suppressed.
        if iteration != 0 and is_batch_size_transition(
            num_microbatches, global_batch_size, cfg.train.step_batch_size_schedule is not None
        ):
            if suppress_microbatch_rampup_handling:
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
                    print_rank_0("[StepBatchsizeNumMicroBatchesCalculator] Reached batch size "
                                 "transition, saving checkpoint before exiting.")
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
                    print_rank_0("[StepBatchsizeNumMicroBatchesCalculator] Checkpoint saved, "
                                 "exiting so the run can be relaunched at the new batch size.")
                    # Break here rather than leaving it to the `should_exit` check further
                    # down the loop body, which sits after train_step and would run one more
                    # iteration at the new microbatch count before stopping.
                    should_exit = True
                    break
                print_rank_0("[StepBatchsizeNumMicroBatchesCalculator] Reached batch size "
                             "transition but --save is unset, so there is no checkpoint to "
                             "relaunch from; continuing at the new batch size.")
        num_microbatches = get_num_microbatches()
        global_batch_size = get_current_global_batch_size()
        update_num_microbatches(train_state.consumed_train_samples, consistency_check=True, verbose=True)

        # Capture CUDA Graphs. One-off, at the warmup-step boundary -- the actual
        # graph capture (create_cudagraphs) is a notable one-time cost worth its
        # own span, distinct from the megatron.train.iteration spans around it.
        if (
            cfg.model.transformer.cuda_graph_impl == "transformer_engine"
            and not cuda_graph_helper.capture_finished()
            and iteration - start_iteration == cfg.model.transformer.cuda_graph_warmup_steps
        ):
            with _otel_managed_span(
                'job', 'megatron.train.cuda_graph_capture', is_goodput_span=True, **{'megatron.iteration': iteration}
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
            batch_size = (
                _dp_world_size() * cfg.train.micro_batch_size * get_num_microbatches()
            )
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
                    'first_iteration', 'megatron.train.first_iteration', is_goodput_span=True,
                    **{'megatron.iteration': iteration},
                )
                if is_first_iteration
                else nullcontext()
            )
            # OTel: optional per-step span wrapping the real train_step.
            with _first_iter_span_cm, _otel_managed_span('step', 'megatron.train.iteration', is_goodput_span=True, **{'megatron.iteration': iteration}) as _step_span:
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
                (
                    loss_dict,
                    skipped_iter,
                    should_checkpoint,
                    should_exit,
                    exit_code,
                    grad_norm,
                    num_zeros_in_grad,
                    max_attention_logit,
                    samples_seen_in_iteration,
                    scheduled_num_microbatches,
                ) = train_step(
                    forward_step_func, train_data_iterator, model, optimizer, opt_param_scheduler, config, forward_backward_func, iteration=iteration,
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
                if _maybe_raise_workload_exception is not None and should_setup_fault_injection_at_iteration(
                    fault_injector_config, iteration
                ):
                    setup_fault_injection(fault_injector_config)
                if _step_span is not None:
                    _otel_safe_set_attrs(
                        _step_span, {'megatron.skipped': bool(skipped_iter)}
                    )

            if callback_manager.has_callbacks("on_train_step_end"):
                # Callbacks see the step tail's scalars, read now if train_step left them.
                grad_norm, num_zeros_in_grad = _resolve_step_tail_readback(
                    cfg, grad_norm, num_zeros_in_grad
                )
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
                    with _otel_managed_span('first_iteration', 'megatron.train.forward_pre_hook', is_goodput_span=True):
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
            and iteration ==  start_iteration + 1
        ):
            for model_chunk in model:
                if isinstance(
                    model_chunk, (FullyShardedDataParallelV1, FullyShardedDataParallelV2)
                ) and getattr(
                    model_chunk.ddp_config, "fsdp_manual_registration", False
                ):
                    param_and_grad_buffer = getattr(model_chunk, "param_and_grad_buffer", None)
                    if param_and_grad_buffer is not None:
                        param_and_grad_buffer.manual_buffer_registration()

        if samples_seen_in_iteration is not None:
            iteration_sequences = samples_seen_in_iteration
        else:
            batch_size = (
                _dp_world_size() * cfg.train.micro_batch_size * get_num_microbatches()
            )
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
        if getattr(args, 'log_packed_sequence_stats', False):
            packed_sequence_stats = consume_packed_sequence_stats_in_iteration()
        num_floating_point_operations_in_batch = num_floating_point_operations(
            cfg.model,
            batch_size,
            sequence_length=sequence_length,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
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
                    if _optimizer_defers_param_updates(optimizer):
                        # This iteration's updates run in the next forward: its norm is taken
                        # there and printed at the next log point; print the previous one now.
                        squared_norm = _deferred_params_norm.pop('squared', None)
                        if squared_norm is not None:
                            _deferred_params_norm.pop('copied').synchronize()
                        params_norm = (
                            None if squared_norm is None else squared_norm.item() ** 0.5
                        )
                        _deferred_params_norm['compute'] = functools.partial(
                            calc_params_l2_norm,
                            model,
                            pg_collection=pg_collection,
                            return_squared_tensor=True,
                        )
                    else:
                        params_norm = calc_params_l2_norm(model, pg_collection=pg_collection)
            if optimizer is not None:
                learning_rate = get_canonical_lr_for_logging(optimizer.param_groups)
            else:
                learning_rate = None
            # The step tail's scalars, where train_step left their read for after the step.
            grad_norm, num_zeros_in_grad = _resolve_step_tail_readback(
                cfg, grad_norm, num_zeros_in_grad
            )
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
        if cfg.validation.eval_interval and iteration % cfg.validation.eval_interval == 0 and train_state.do_valid \
                and (cfg.validation.start_eval_at_iter is None or iteration >= cfg.validation.start_eval_at_iter):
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
            eval_iterations += sum(cfg.validation.eval_iters) if isinstance(cfg.validation.eval_iters, list) else cfg.validation.eval_iters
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
        if (
            cfg.offline_distillation is not None
            and cfg.offline_distillation.teacher_save is not None
        ):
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

    # The last log point's line, which no later log point prints.
    _DEFERRED_LOG_LINE.flush()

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
    with _otel_managed_span('checkpoint', 'megatron.checkpoint.exit_finalize', is_goodput_span=True):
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
        if cfg.model.transformer.gtp_remat_nccl_ub or cfg.model.transformer.gtp_expert_remat_nccl_ub:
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
    args = get_args()
    cfg = get_run_config()
    sequence_length = cfg.model.transformer.max_seq_length_per_sample
    timers = get_timers()
    train_state = get_train_state()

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
    if cfg.model.transformer.cuda_graph_impl == "full_iteration":
        forward_backward_func = FullCudaGraphWrapper(
            forward_backward_func,
            cuda_graph_warmup_steps=cfg.model.transformer.cuda_graph_warmup_steps,
            use_single_mempool=config.cuda_graph_use_single_mempool,
        )
    # Wrap forward_backward_func for overflow handling with moe_expert_rank_capacity_factor
    if cfg.model.transformer.moe_expert_rank_capacity_factor is not None:
        copy_main_params = cfg.optimizer.reuse_grad_buf_for_mxfp8_param_ag and cfg.optimizer.overlap_param_gather
        forward_backward_func = PagedStashRunner(
            config,
            copy_main_params,
            model,
            None,
            forward_backward_func,
        )

    if has_nvidia_modelopt and is_distillation_model(model):
        # [ModelOpt]: Pipeline-parallel Distillation stacks student and teacher tensors
        adjust_tensor_shapes_fn = get_tensor_shapes_adjust_fn_for_distillation(
            model,
            seq_length=sequence_length,
            micro_batch_size=eval_micro_batch_size,
            decoder_seq_length=None,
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
                    (packed_data_iterator, scheduled_eval_num_microbatches, _, _) = (
                        wrap_data_iterator(
                            data_iterator,
                            config,
                            eval_num_microbatches,
                            pg_collection=eval_pgc,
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

            with _otel_managed_span('evaluate', 'megatron.evaluate.step',
                                    **{'megatron.eval_iteration': iteration}):
                loss_dicts = forward_backward_func(
                    forward_step_func=forward_step_func,
                    data_iterator=packed_data_iterator,
                    model=model,
                    num_microbatches=scheduled_eval_num_microbatches,
                    seq_length=sequence_length,
                    micro_batch_size=eval_micro_batch_size,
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
                        total_loss_dict[key] = torch.tensor([0.0, 0.0], dtype=torch.float, device='cuda')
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
                seq_length=sequence_length,
                micro_batch_size=eval_micro_batch_size,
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
        cfg.validation.eval_iters = eval_iters[0] if not cfg.validation.multiple_validation_sets else eval_iters
    elif not cfg.validation.multiple_validation_sets:
        eval_iters = [cfg.validation.eval_iters]
    else:
        eval_iters = cfg.validation.eval_iters

    if cfg.validation.validation_set_names:
        assert cfg.validation.multiple_validation_sets, \
            "--validation-set-names requires --multiple-validation-sets"
        assert len(cfg.validation.validation_set_names) == len(data_iterators), \
            f"Number of --validation-set-names ({len(cfg.validation.validation_set_names)}) must match " \
            f"the number of validation datasets ({len(data_iterators)})"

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
            ppl = math.exp(min(20, total_loss_dict[key].item()))
            string += '{} PPL: {:.6E} | '.format(key, ppl)
            if writer:
                writer.add_scalar('{} validation{}'.format(key, suffix), total_loss_dict[key].item(), iteration)
                writer.add_scalar(
                    '{} validation{} vs samples'.format(key, suffix),
                    total_loss_dict[key].item(),
                    train_state.consumed_train_samples,
                )
                if cfg.logger.log_validation_ppl_to_tensorboard:
                    writer.add_scalar('{} validation{} ppl'.format(key, suffix), ppl, iteration)
                    writer.add_scalar(
                        '{} validation{} ppl vs samples'.format(key, suffix), ppl, train_state.consumed_train_samples
                    )
                if wandb_writer and is_last_rank():
                    wandb_writer.log(
                        {'{} validation{}'.format(key, suffix): total_loss_dict[key].item()}, iteration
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
        phase_transition_samples = [0] + [t * train.global_batch_size for t in phase_transition_iterations] + [train.train_samples]
        current_sample = iteration * train.global_batch_size
        last_transition_sample = max(s for s in phase_transition_samples if s <= current_sample)
        next_transition_sample = min(s for s in phase_transition_samples if s > current_sample)
        train_samples_in_current_phase = next_transition_sample - last_transition_sample
    else:
        train_samples_in_current_phase = train_samples

    return (train_samples_in_current_phase, eval_samples, test_samples)


def build_train_valid_test_datasets(build_train_valid_test_datasets_provider, train_valid_test_num_samples=None):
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

    (train_dataloader, valid_dataloaders, test_dataloader) = (None, None, None)

    print_rank_0('> building train, validation, and test datasets ...')

    backfill_consumed_samples_from_iteration()

    # Get consumed train samples in this phase.
    if args.phase_transition_iterations:
        last_transition = max(iteration for iteration in (0, *args.phase_transition_iterations) if iteration <= train_state.iteration)
        consumed_train_samples_in_current_phase = (train_state.iteration - last_transition) * cfg.train.global_batch_size
    else:
        consumed_train_samples_in_current_phase = train_state.consumed_train_samples

    # Rely on distributed-aware core datasets, temporary
    is_distributed = getattr(build_train_valid_test_datasets_provider, "is_distributed", False)

    # Construct the data pipeline
    if is_distributed or mpu.get_tensor_model_parallel_rank() == 0:

        # Build datasets.
        train_ds, valid_ds, test_ds = build_train_valid_test_datasets(build_train_valid_test_datasets_provider)
        valid_ds = [valid_ds] if not isinstance(valid_ds, list) else valid_ds
        if cfg.validation.skip_train or not build_train_dataloader:
            train_dataloader = None
        else:
            train_dataloader = build_pretraining_data_loader(train_ds, consumed_train_samples_in_current_phase)
        valid_dataloaders = []
        for valid_d in valid_ds:
            if cfg.validation.skip_train or cfg.validation.full_validation:
                valid_dataloaders.append(build_pretraining_data_loader(valid_d, 0))
            else:
                if cfg.validation.multiple_validation_sets:
                    # TODO(bnorick): for multiple validation sets without full validation, args.consumed_valid_samples is not
                    # correct and needs to be calculated/set per validation set
                    raise NotImplementedError("--multiple-validation-sets currently requires --full-validation")
                valid_dataloaders.append(build_pretraining_data_loader(valid_d, train_state.consumed_valid_samples))
        if not cfg.validation.multiple_validation_sets:
            assert len(valid_dataloaders) == 1
        test_dataloader = build_pretraining_data_loader(test_ds, 0)
        if build_train_dataloader:
            do_train = train_dataloader is not None and (
                cfg.validation.skip_train or cfg.train.train_iters > 0
            )
        else:
            do_train = (cfg.train.train_iters or 0) > 0
        do_valid = valid_dataloaders is not None and (cfg.validation.full_validation or cfg.validation.eval_iters > 0)
        do_test = test_dataloader is not None and (cfg.validation.full_validation or cfg.validation.eval_iters > 0)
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
            effective_start = cfg.validation.start_eval_at_iter if cfg.validation.start_eval_at_iter is not None else 0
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
    dl_type = cfg.data.dataloader.dataloader_type or 'single'  # unset selects single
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
                    eval_iters_tensor = torch.tensor(local_eval_iters, dtype=torch.long, device='cuda')
                    torch.distributed.all_reduce(
                        eval_iters_tensor,
                        op=torch.distributed.ReduceOp.MAX,
                        group=mpu.get_data_parallel_group(with_context_parallel=True),
                    )
                    cfg.validation.eval_iters = eval_iters_tensor.tolist()
            else:
                local_eval_iters = len(valid_dataloaders[0])
                eval_iters_tensor = torch.tensor([local_eval_iters], dtype=torch.long, device='cuda')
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
