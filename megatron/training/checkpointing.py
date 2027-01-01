# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Input/output checkpointing."""

import contextlib
import copy
import functools
import os
import random
import re
import shutil
import sys
import threading
import types
from argparse import Namespace
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum, auto
from logging import DEBUG, getLogger
from pathlib import Path
from time import time
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import torch
from torch.distributed.checkpoint import FileSystemReader, default_planner

try:
    from nemo.lens.helpers import managed_span as _otel_managed_span
except ImportError:
    from megatron.core.telemetry.fallbacks import managed_span as _otel_managed_span

from megatron.core import dist_checkpointing, mpu, tensor_parallel
from megatron.core._rank_utils import safe_get_rank as get_rank_safe
from megatron.core._rank_utils import safe_get_world_size
from megatron.core.dist_checkpointing.dict_utils import dict_list_map_inplace
from megatron.core.dist_checkpointing.layer_key_aliases import remap_sharded_state_dict_for_load
from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject, ShardedObject
from megatron.core.dist_checkpointing.strategies.fully_parallel import (
    FullyParallelLoadStrategyWrapper,
    FullyParallelSaveStrategyWrapper,
)
from megatron.core.dist_checkpointing.strategies.nvrx import has_nvrx_async_support
from megatron.core.dist_checkpointing.strategies.torch import (
    TorchDistLoadShardedStrategy,
    TorchDistSaveShardedStrategy,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.msc_utils import MultiStorageClientFeature, maybe_msc
from megatron.core.optimizer import DistributedOptimizer
from megatron.core.optimizer.distrib_optimizer import get_legacy_grad_dtypes
from megatron.core.post_training.modelopt.checkpointing import (
    forget_modelopt_checkpoint_layout,
    save_modelopt_state,
    save_sharded_modelopt_state,
)
from megatron.core.rerun_state_machine import RerunState, get_rerun_state_machine
from megatron.core.tokenizers import MegatronTokenizer
from megatron.core.transformer.wide_residual import has_combined_residual_keys
from megatron.core.utils import (
    get_model_config,
    get_pg_rank,
    get_pg_size,
    grant_shape_mismatch_for_gtp_padding,
    resolve_gtp_pad_for_alignment,
    unwrap_model,
)
from megatron.training.argument_utils import checkpoint_config_from_args, project_checkpoint_policy
from megatron.training.config import CheckpointConfig, PretrainConfigContainer, TokenizerConfig
from megatron.training.global_vars import get_run_config, get_tokenizer, get_train_state
from megatron.training.utils.checkpoint_utils import (
    file_exists,
    get_checkpoint_train_state_filename,
    is_checkpoint_iteration_directory,
    join_paths,
    read_train_state,
)

from ..core.dist_checkpointing.utils import _clean_metadata_for_serialization
from . import ft_integration
from .async_utils import get_save_and_finalize_callbacks, is_empty_async_queue, schedule_async_save
from .ckpt.glu_checkpointing import (
    prepare_glu_checkpoint_for_load,
    prepare_glu_checkpoint_for_save,
    validate_glu_checkpoint_backend,
    validate_glu_optimizer_layout,
)
from .global_vars import get_args
from .one_logger_utils import on_save_checkpoint_start, on_save_checkpoint_success
from .utils import append_to_progress_log, is_last_rank, print_rank_0, print_rank_last, warn_rank_0

try:
    from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import (
        preprocess_state_dict_for_uneven_dtensor,
    )
    from megatron.core.transformer.fsdp_dtensor_checkpoint import (
        get_model_ep_rank_and_size,
        handle_experts_in_state_dict,
        handle_fp8_extra_state_case,
        handle_mla_down_proj_in_state_dict,
        handle_mtp_in_state_dict,
        handle_pp_layers_in_state_dict,
        handle_swiglu_in_state_dict,
        localize_pp_layers_in_optimizer_state_dict,
        print_diff_in_state_dicts,
        validate_fsdp_dtensor_model_load,
    )

    HAVE_MEGATRON_FSDP = True
except ImportError:
    HAVE_MEGATRON_FSDP = False


# [ModelOpt]: Import
try:
    from megatron.post_training.utils import print_distributed_quant_summary

    has_nvidia_modelopt = True
except Exception:
    has_nvidia_modelopt = False


HAVE_NVRX = has_nvrx_async_support()

if HAVE_NVRX:
    from nvidia_resiliency_ext.checkpointing.async_ckpt.cached_metadata_filesystem_reader import (  # pylint: disable=line-too-long
        CachedMetadataFileSystemReader,
    )
    from nvidia_resiliency_ext.checkpointing.utils import _disable_gc
else:
    from contextlib import contextmanager

    @contextmanager
    def _disable_gc():
        """No-op fallback when nvidia-resiliency-ext is unavailable."""
        yield


_CHECKPOINT_VERSION = None
_LOADED_ITERATION = None

logger = getLogger(__name__)
_NON_PERSISTENT_CKPT_SUBDIR = 'non_persistent'
_TRACKER_PREFIX = "latest"

_WIDE_RESIDUAL_ARG_DEFAULTS = (
    ('wide_residual_num_streams', None),
    ('wide_residual_streamwise_sigmoid_init_scale', 0.01),
    ('wide_residual_learned_retention', False),
    ('wide_residual_retention_init', 0.999),
    ('wide_residual_retention_max_forget', 0.10),
)


def set_checkpoint_version(value):
    global _CHECKPOINT_VERSION
    if _CHECKPOINT_VERSION is not None:
        # This global feeds only fix_query_key_value_ordering, which branches on the major
        # version. A minor bump marks a change elsewhere in the checkpoint (e.g. 3.0 -> 3.1
        # changed optimizer key spelling), so a process that loads both a 3.0 teacher and a
        # 3.1 student still agrees on the weight layout and must be allowed.
        versions_match = value is not None and int(_CHECKPOINT_VERSION) == int(value)
        assert versions_match, (
            f'checkpoint versions do not match: {_CHECKPOINT_VERSION} vs {value}'
        )
    _CHECKPOINT_VERSION = value


def get_checkpoint_version():
    global _CHECKPOINT_VERSION
    return _CHECKPOINT_VERSION


def set_loaded_iteration(value):
    """Set the iteration that was loaded from checkpoint.

    This is stored separately from args to avoid polluting the checkpoint
    with runtime state (args is saved in checkpoints).
    """
    global _LOADED_ITERATION
    _LOADED_ITERATION = value


def get_loaded_iteration():
    """Get the iteration that was loaded from checkpoint, or None if no checkpoint was loaded."""
    global _LOADED_ITERATION
    return _LOADED_ITERATION


_MISSING_CONFIG_VALUE = object()


def _checkpoint_model_arg(model_config, arg_name):
    """Read saved model metadata for compatibility checks and checkpoint layout.

    Saved config describes the checkpoint when present; older checkpoints fall
    back to saved args. This lookup does not override the current run's config.
    CLI argument restoration remains in load_args_from_checkpoint.
    """
    if not model_config:
        return _MISSING_CONFIG_VALUE
    transformer = model_config.get("transformer") or {}
    if arg_name.startswith("wide_residual_"):
        wide_residual = transformer.get("wide_residual", _MISSING_CONFIG_VALUE)
        if wide_residual is _MISSING_CONFIG_VALUE:
            return wide_residual
        if wide_residual is None:
            return dict(_WIDE_RESIDUAL_ARG_DEFAULTS)[arg_name]
        return wide_residual.get(arg_name.removeprefix("wide_residual_"), _MISSING_CONFIG_VALUE)
    if arg_name in model_config:
        return model_config[arg_name]
    return transformer.get(arg_name, _MISSING_CONFIG_VALUE)


# ``load_checkpoint(load_dir=_UNSET)``: the run's load directory. ``None`` clears it (the
# pretrained-checkpoint fallback then applies), a string names another directory.
_UNSET = object()


def _checkpoint_dir(checkpoint_name: str, ckpt_type) -> str:
    """The iteration directory of a checkpoint; a legacy ``checkpoint_name`` points to an
    ``mp_rank_*/model_optim_rng.pt`` file inside it."""
    if ckpt_type == CheckpointType.LEGACY:
        return os.path.dirname(os.path.dirname(checkpoint_name))
    return checkpoint_name


def _legacy_external_parallel_sizes(state_dict, checkpoint_model, cfg):
    """Return saved and runtime ((TP, PP), world size, DP) for legacy external resume."""
    ckpt_args = state_dict.get("args")
    ckpt_tp_pp = tuple(
        getattr(ckpt_args, name, 1) if value is _MISSING_CONFIG_VALUE else value
        for name in ("tensor_model_parallel_size", "pipeline_model_parallel_size")
        for value in (_checkpoint_model_arg(checkpoint_model, name),)
    )
    run_tp_pp = (
        cfg.model.transformer.tensor_model_parallel_size,
        cfg.model.transformer.pipeline_model_parallel_size,
    )
    saved_ps = state_dict.get("parallel_state") or {}
    run_dp = (
        cfg.get_data_parallel_size()
        if isinstance(cfg, PretrainConfigContainer)
        else mpu.get_data_parallel_world_size(with_gtp_remat=False)
    )
    return (
        (
            ckpt_tp_pp,
            saved_ps.get("world_size", getattr(ckpt_args, "world_size", 0)),
            saved_ps.get("data_parallel_size", getattr(ckpt_args, "data_parallel_size", 0)),
        ),
        (run_tp_pp, safe_get_world_size(), run_dp),
    )


def _validate_external_optimizer_format(ckpt_format: str, ckpt_type, path: Optional[str]) -> None:
    """Reject checkpoint formats/storage unsupported by external optimizer hooks."""
    if ckpt_type == CheckpointType.LOCAL:
        raise RuntimeError("Local checkpointing does not support external optimizer state.")
    if ckpt_format not in ("torch", "torch_dist"):
        raise RuntimeError(f"{ckpt_format} does not support external optimizer state.")
    if path is not None and "://" in os.fspath(path):
        raise RuntimeError("External optimizer state requires a shared POSIX checkpoint directory.")


def _external_optimizer_state_dir(checkpoint_name: str, ckpt_type) -> str:
    """Return this rank's isolated external optimizer directory."""
    return os.path.join(
        _checkpoint_dir(checkpoint_name, ckpt_type), "external_optim", f"rank_{get_rank_safe()}"
    )


def _validate_external_optimizer_resume(checkpoint_name, ckpt_type, ckpt_sizes, run_sizes) -> str:
    """Verify matching topology and external directory presence before mutating state."""
    if ckpt_sizes != run_sizes:
        raise RuntimeError(
            "External optimizer parameter state requires matching parallel sizes. "
            f"Missing or changed parallel topology ((TP, PP), world size, DP) "
            f"{ckpt_sizes} vs {run_sizes}. "
            "Pass --no-load-optim or --finetune to start with a fresh optimizer."
        )
    ext_dir = _external_optimizer_state_dir(checkpoint_name, ckpt_type)
    if not os.path.isdir(ext_dir):
        raise RuntimeError(
            f"External optimizer parameter state was not found at {ext_dir!r}. "
            "Pass --no-load-optim or --finetune to start with a fresh optimizer."
        )
    return ext_dir


def _optimizer_has_external_parameter_state(optimizer) -> bool:
    """Return whether a non-stub optimizer manages parameter state externally."""
    return (
        optimizer is not None
        and not getattr(optimizer, "is_stub_optimizer", False)
        and bool(getattr(optimizer, "has_external_parameter_state", False))
    )


def _optimizer_has_internal_parameter_state(optimizer) -> bool:
    """Return whether a non-stub optimizer stores parameter state internally."""
    if optimizer is None or getattr(optimizer, "is_stub_optimizer", False):
        return False
    chained = getattr(optimizer, "chained_optimizers", None)
    if chained is not None:
        return any(_optimizer_has_internal_parameter_state(member) for member in chained)
    return not getattr(optimizer, "has_external_parameter_state", False)


def _read_checkpoint_run_config(state_dict, checkpoint_name, ckpt_type) -> Optional[dict]:
    """The run config saved with a checkpoint: the common payload of a local checkpoint, the YAML
    sidecar of every other kind. None for checkpoints written before it was saved."""
    if ckpt_type == CheckpointType.LOCAL:
        return state_dict.get('run_config')
    from megatron.training.utils.checkpoint_utils import (
        get_checkpoint_run_config_filename,
        read_run_config,
    )

    config_filename = get_checkpoint_run_config_filename(_checkpoint_dir(checkpoint_name, ckpt_type))
    if maybe_msc.os.path.exists(config_filename):
        return read_run_config(config_filename)
    return None


def _saved_checkpoint_policy(checkpoint_config: Optional[dict], ckpt_args) -> types.SimpleNamespace:
    """What the checkpoint holds, as its saved checkpoint section says; the saved arguments are the
    fallback for checkpoints written before the run config was saved with them (and for the
    ``args``-less checkpoints Megatron Bridge writes, the section is the only source)."""
    saved = (checkpoint_config or {}).get('checkpoint') or {}
    return types.SimpleNamespace(
        save_optim=saved.get('save_optim', not getattr(ckpt_args, 'no_save_optim', False)),
        save_rng=saved.get('save_rng', not getattr(ckpt_args, 'no_save_rng', False)),
        fully_parallel_save=saved.get(
            'fully_parallel_save', getattr(ckpt_args, 'ckpt_fully_parallel_save', False)
        ),
    )


def resolve_checkpoint_load_dir(
    checkpoint: CheckpointConfig, *, load_dir=_UNSET
) -> tuple[Optional[str], bool]:
    """Choose the persistent load root and report whether the pretrained fallback was selected.

    Explicit ``load_dir`` overrides the run's directory, including ``None``. Keep this decision
    shared by weight loading and early ModelOpt restoration; neither writes the run's policy.
    """
    if load_dir is _UNSET:
        load_dir = checkpoint.load
    pretrained_dir = checkpoint.pretrained_checkpoint
    if pretrained_dir is not None and not checkpoint_exists(
        load_dir, ckpt_step=checkpoint.ckpt_step
    ):
        if not checkpoint_exists(pretrained_dir):
            raise FileNotFoundError('No checkpoint found in load directory or pretrained directory')
        return pretrained_dir, True
    return load_dir, False


def _ckpt_step_for(load_dir: Optional[str], checkpoint: CheckpointConfig) -> Optional[int]:
    """``ckpt_step`` names an iteration of the run's load directory. A pretrained fallback
    selects its own iteration."""
    if (
        load_dir is not None
        and load_dir == checkpoint.pretrained_checkpoint
        and load_dir != checkpoint.load
    ):
        return None
    return checkpoint.ckpt_step


@dataclass(frozen=True)
class CheckpointSelection:
    """The checkpoint iteration a load path selects (see ``resolve_checkpoint_iteration``).

    ``root`` holds the ``iter_*`` directories; ``iteration`` is -1 when the root has no
    checkpoint. ``explicit`` is True when the path or ``ckpt_step`` named the iteration rather
    than a tracker. ``tracker_filename`` names the tracker, for the message of a missing one.
    """

    root: Optional[str]
    iteration: int
    release: bool
    explicit: bool
    tracker_filename: str

    @property
    def found(self) -> bool:
        return self.iteration >= 0

    @property
    def path(self) -> Optional[str]:
        """The selected iteration directory; None when nothing was found."""
        if not self.found:
            return None
        return get_checkpoint_name(self.root, self.iteration, self.release, return_base_dir=True)


def resolve_checkpoint_iteration(
    path: Optional[str], *, ckpt_step: Optional[int] = None, collective: bool = True
) -> CheckpointSelection:
    """Select the checkpoint iteration that ``path`` names.

    ``path`` is either a checkpoint root or one iteration directory (``iter_NNNNNNN`` or
    ``release``, recognized by the files every iteration holds). For a root, ``ckpt_step`` names
    the iteration when given, including 0; otherwise ``latest_train_state.pt`` does (the
    authoritative tracker, since the train state owns the resume facts), and the legacy
    ``latest_checkpointed_iteration.txt`` without it. An iteration directory selects itself, and
    ``ckpt_step`` must then agree with it.

    ``collective`` reads the trackers once and shares them across ranks, so every rank must call
    it; False reads them on the calling rank alone.
    """
    if is_checkpoint_iteration_directory(path):
        directory = os.fspath(path).rstrip('/')
        root, name = os.path.dirname(directory), os.path.basename(directory)
        release = name == 'release'
        match = re.fullmatch(r'iter_(\d+)', name)
        iteration = 0 if release else int(match.group(1)) if match else -1
        if iteration < 0 or get_checkpoint_name(
            root, iteration, release, return_base_dir=True
        ) != os.path.join(root, name):
            raise ValueError(
                f'{path} is a checkpoint iteration directory, but its name is neither '
                '"iter_NNNNNNN" nor "release", so its iteration is unknown'
            )
        if ckpt_step is not None and (release or ckpt_step != iteration):
            raise ValueError(
                f'ckpt_step={ckpt_step} conflicts with the checkpoint iteration directory {path}'
            )
        return CheckpointSelection(root, iteration, release, True, '')

    if path is None:
        return CheckpointSelection(None, -1, False, False, 'because load directory is not defined')
    if ckpt_step is not None:
        if ckpt_step < 0:
            raise ValueError(f'ckpt_step must be non-negative, got {ckpt_step}')
        return CheckpointSelection(path, ckpt_step, False, True, '')
    tracker_filename = get_checkpoint_train_state_filename(path, prefix=_TRACKER_PREFIX)
    if file_exists(tracker_filename):
        train_state = read_train_state(tracker_filename, broadcast=collective)
        return CheckpointSelection(
            path, train_state.iteration, train_state.release, False, tracker_filename
        )
    tracker_filename = get_checkpoint_tracker_filename(path)
    if maybe_msc.os.path.isfile(tracker_filename):
        iteration, release = read_metadata(tracker_filename, all_reduce=collective)
        return CheckpointSelection(path, iteration, release, False, tracker_filename)
    return CheckpointSelection(path, -1, False, False, tracker_filename)


def get_load_checkpoint_path(load_dir: str, checkpoint: CheckpointConfig) -> str:
    """The base directory a load reads: ``load_dir`` itself when it is an iteration directory,
    otherwise ``checkpoint.ckpt_step`` or the tracked iteration of that root (the directory the
    load resolved; a pretrained-checkpoint fallback uses its own tracker).
    Does not check whether that directory exists."""
    selection = resolve_checkpoint_iteration(
        load_dir, ckpt_step=_ckpt_step_for(load_dir, checkpoint)
    )
    return get_checkpoint_name(
        selection.root, selection.iteration, selection.release, return_base_dir=True
    )


def check_checkpoint_args(
    checkpoint_args,
    skip_args: set[str] | None = None,
    *,
    checkpoint_config: dict | None = None,
    check_training_state: bool = True,
    ckpt_format: Optional[str] = None,
):
    """Ensure fixed arguments for a model are the same for the input
    arguments and the one retrieved from checkpoint.

    ``ckpt_format`` is the format of this load (default: the run's checkpoint section's).
    """
    cfg = get_run_config()
    args = get_args()
    use_dist_ckpt = (cfg.checkpoint.ckpt_format if ckpt_format is None else ckpt_format) != 'torch'
    skip_args = skip_args or set()
    checkpoint_model = (checkpoint_config or {}).get('model') or {}

    def _compare(
        arg_name, old_arg_name=None, default=None, *, config_section=None, config_name=None
    ):
        """Prefer saved config values, falling back to args for older checkpoints."""
        if arg_name in skip_args:
            return
        if old_arg_name is not None:
            ckpt_arg_name = old_arg_name
        else:
            ckpt_arg_name = arg_name
        config_name = config_name or arg_name
        current_config = args
        saved_config = checkpoint_config or {}
        if config_section is not None:
            current_config = cfg
            for section in config_section.split("."):
                current_config = getattr(current_config, section)
                saved_config = (saved_config or {}).get(section) or {}
        else:
            saved_config = {}
        checkpoint_value = saved_config.get(config_name, _MISSING_CONFIG_VALUE)
        if checkpoint_value is _MISSING_CONFIG_VALUE and config_section == 'model.transformer':
            # Older Bridge checkpoints store transformer fields directly under model.
            checkpoint_value = _checkpoint_model_arg(checkpoint_model, config_name)
        if checkpoint_value is _MISSING_CONFIG_VALUE:
            if checkpoint_args is None and 'transformer' not in checkpoint_model:
                # Legacy args-less conversion checkpoints were loaded without these checks.
                # Compare available metadata, but do not invent values for missing fields.
                return
            if default is not None:
                checkpoint_value = getattr(checkpoint_args, ckpt_arg_name, default)
            elif checkpoint_args is None:
                raise ValueError(f'Checkpoint is missing {config_section}.{config_name}')
            else:
                checkpoint_value = getattr(checkpoint_args, ckpt_arg_name)
        current_value = getattr(current_config, config_name)
        error_message = (
            '{} value from checkpoint ({}) is not equal to the input value ({}).'.format(
                arg_name, checkpoint_value, current_value
            )
        )
        assert checkpoint_value == current_value, error_message

    _compare('num_layers', config_section='model.transformer')
    _compare('hidden_size', config_section='model.transformer')
    _compare('num_attention_heads', config_section='model.transformer')
    _compare('gdp_num_householder', default=3, config_section='model.transformer')
    # Preserve the existing load policy: changing RoPE to YaRN is supported.
    # Exact position_embedding_type equality would introduce a new restriction.
    # This deprecated CLI boolean is not equivalent to position_embedding_type:
    # --no-position-embedding is accepted with RoPE and does not turn RoPE off.
    # Preserve the old CLI-to-CLI comparison, without inventing it for native configs.
    if args is not None and checkpoint_args is not None:
        _compare('add_position_embedding', default=True)
    if cfg.model.transformer.wide_residual is not None or hasattr(
        checkpoint_args, 'wide_residual_num_streams'
    ):
        for arg_name, default in _WIDE_RESIDUAL_ARG_DEFAULTS:
            if arg_name in skip_args:
                continue
            checkpoint_value = _checkpoint_model_arg(
                (checkpoint_config or {}).get('model'), arg_name
            )
            if checkpoint_value is _MISSING_CONFIG_VALUE:
                checkpoint_value = getattr(checkpoint_args, arg_name, default)
            args_value = getattr(
                cfg.model.transformer.wide_residual, arg_name.removeprefix('wide_residual_'), default
            )
            assert checkpoint_value == args_value, (
                f'{arg_name} value from checkpoint ({checkpoint_value}) is not equal to '
                f'the input argument value ({args_value}).'
            )
    if cfg.tokenizer.vocab_file:
        # This is a parameter-shape constraint for learned position tables, not
        # a context-length restriction on RoPE/YaRN checkpoint reuse.
        if getattr(cfg.model, 'position_embedding_type', 'learned_absolute') == 'learned_absolute':
            _compare('max_position_embeddings', config_section='model', config_name='seq_length')
        _compare('make_vocab_size_divisible_by', config_section='model')
        if not use_dist_ckpt:
            _compare('padded_vocab_size', config_section='tokenizer')
        _compare('tokenizer_type', config_section='tokenizer')
    if cfg.rng.data_parallel_random_init:
        _compare('data_parallel_random_init', config_section='rng')
    if (
        check_training_state
        and isinstance(cfg, PretrainConfigContainer)
        and cfg.train.phase_transition_iterations
    ):
        _compare('global_batch_size', config_section='train')
    if get_checkpoint_version() < 3.0:
        _compare('tensor_model_parallel_size', old_arg_name='model_parallel_size', config_section='model.transformer')
    if get_checkpoint_version() >= 3.0 and not use_dist_ckpt:
        _compare('tensor_model_parallel_size', config_section='model.transformer')
        _compare('pipeline_model_parallel_size', config_section='model.transformer')


def ensure_directory_exists(filename, check_parent=True):
    """Build filename's path if it does not already exists."""
    dirname = os.path.dirname(filename) if check_parent else filename
    maybe_msc.os.makedirs(dirname, exist_ok=True)


def get_checkpoint_name(
    checkpoints_path,
    iteration,
    release=False,
    pipeline_parallel=None,
    tensor_rank=None,
    pipeline_rank=None,
    expert_parallel=None,
    expert_rank=None,
    return_base_dir=False,
    basename='model_optim_rng.pt',
):
    """Determine the directory name for this rank's checkpoint."""
    if release:
        directory = 'release'
    else:
        directory = 'iter_{:07d}'.format(iteration)
    if return_base_dir:
        common_path = os.path.join(checkpoints_path, directory)
        return common_path

    # Use both the tensor and pipeline MP rank.
    if pipeline_parallel is None:
        pipeline_parallel = mpu.get_pipeline_model_parallel_world_size() > 1
    if tensor_rank is None:
        tensor_rank = mpu.get_tensor_model_parallel_rank()
    if pipeline_rank is None:
        pipeline_rank = mpu.get_pipeline_model_parallel_rank()
    if expert_parallel is None:
        expert_parallel = mpu.get_expert_model_parallel_world_size() > 1
    if expert_rank is None:
        expert_rank = mpu.get_expert_model_parallel_rank()

    # Use both the tensor and pipeline MP rank. If using the distributed
    # optimizer, then the optimizer's path must additionally include the
    # data parallel rank.
    if not pipeline_parallel:
        common_path = os.path.join(checkpoints_path, directory, f'mp_rank_{tensor_rank:02d}')
    else:
        common_path = os.path.join(
            checkpoints_path, directory, f'mp_rank_{tensor_rank:02d}_{pipeline_rank:03d}'
        )

    if expert_parallel:
        common_path = common_path + f'_{expert_rank:03d}'

    return os.path.join(common_path, basename)


def get_distributed_optimizer_checkpoint_name(model_checkpoint_name):
    return os.path.join(os.path.dirname(model_checkpoint_name), 'distrib_optim.pt')


def find_checkpoint_rank_0(checkpoints_path, iteration, release=False):
    """Finds the checkpoint for rank 0 without knowing if we are using
    pipeline parallelism/expert parallelism or not.

    Since the checkpoint naming scheme changes if pipeline or expert
    parallelism is present, we need to look for both naming schemes if
    we don't know if the checkpoint has pipeline or expert parallelism.
    """

    # Look for checkpoint with no pipelining and no expert parallelism
    filename = get_checkpoint_name(
        checkpoints_path,
        iteration,
        release,
        pipeline_parallel=False,
        tensor_rank=0,
        pipeline_rank=0,
        expert_parallel=False,
        expert_rank=0,
    )
    if maybe_msc.os.path.isfile(filename):
        return filename

    # Look for checkpoint with no pipelining and expert parallelism
    filename = get_checkpoint_name(
        checkpoints_path,
        iteration,
        release,
        pipeline_parallel=False,
        tensor_rank=0,
        pipeline_rank=0,
        expert_parallel=True,
        expert_rank=0,
    )
    if maybe_msc.os.path.isfile(filename):
        return filename

    # Look for checkpoint with pipelining and no expert parallelism
    filename = get_checkpoint_name(
        checkpoints_path,
        iteration,
        release,
        pipeline_parallel=True,
        tensor_rank=0,
        pipeline_rank=0,
        expert_parallel=False,
        expert_rank=0,
    )
    if maybe_msc.os.path.isfile(filename):
        return filename

    # Look for checkpoint with pipelining and expert parallelism
    filename = get_checkpoint_name(
        checkpoints_path,
        iteration,
        release,
        pipeline_parallel=True,
        tensor_rank=0,
        pipeline_rank=0,
        expert_parallel=True,
        expert_rank=0,
    )
    if maybe_msc.os.path.isfile(filename):
        return filename

    # Look for a distributed checkpoint
    filename = get_checkpoint_name(
        checkpoints_path, iteration, release, pipeline_parallel=True, return_base_dir=True
    )
    if dist_checkpointing.check_is_distributed_checkpoint(filename):
        return filename

    return None


def get_checkpoint_tracker_filename(checkpoints_path):
    """Tracker file rescords the latest chckpoint during
    training to restart from."""
    return os.path.join(checkpoints_path, 'latest_checkpointed_iteration.txt')


def checkpoint_exists(checkpoints_path, *, ckpt_step=None):
    """Return whether a path is a checkpoint iteration directory, or a persistent root with a
    train-state or legacy text tracker or, when ``ckpt_step`` is given, that iteration."""
    if checkpoints_path is None:
        return False
    if is_checkpoint_iteration_directory(checkpoints_path):
        return True
    if ckpt_step is not None and is_checkpoint_iteration_directory(
        get_checkpoint_name(checkpoints_path, ckpt_step, return_base_dir=True)
    ):
        return True
    return file_exists(
        get_checkpoint_train_state_filename(checkpoints_path, prefix="latest")
    ) or maybe_msc.os.path.isfile(get_checkpoint_tracker_filename(checkpoints_path))


def read_metadata(tracker_filename, *, all_reduce=True):
    """Read the legacy text tracker: an iteration number, or ``release``.

    ``all_reduce`` takes the maximum iteration across ranks on CPU for Gloo and CUDA otherwise;
    False reads the file on the calling rank alone.
    """
    iteration = -1
    release = False

    with maybe_msc.open(tracker_filename, 'r') as f:
        metastring = f.read().strip()
        try:
            iteration = int(metastring)
        except ValueError:
            release = metastring == 'release'
            if not release:
                raise ValueError(
                    f'Invalid checkpoint tracker {tracker_filename}: {metastring!r} is neither '
                    'an iteration number nor "release"'
                )
            # Set iteration to 0 for release checkpoints
            iteration = 0
    if iteration < 0:
        raise ValueError(f'Invalid checkpoint iteration in {tracker_filename}: {metastring}')

    # Get the max iteration retrieved across the ranks.
    if all_reduce and torch.distributed.is_initialized():
        # Gloo, as in the checkpoint converter's single-process group, reduces CPU tensors.
        device = "cpu" if torch.distributed.get_backend() == "gloo" else "cuda"
        iters = torch.tensor([iteration], dtype=torch.long, device=device)
        torch.distributed.all_reduce(iters, op=torch.distributed.ReduceOp.MAX)
        max_iter = iters[0].item()

        # We should now have all the same iteration.
        # If not, print a warning and chose the maximum
        # iteration across all ranks.
        if iteration != max_iter:
            rank = torch.distributed.get_rank()
            print(
                'WARNING: on rank {} found iteration {} in the '
                'metadata while max iteration across the ranks '
                'is {}, replacing it with max iteration.'.format(rank, iteration, max_iter),
                flush=True,
            )
    else:
        # When loading a checkpoint outside of training (for example,
        # when editing it), we might not have torch distributed
        # initialized, in this case, just assume we have the latest
        max_iter = iteration
    return max_iter, release


def read_frozen_resume_iteration(save_dir):
    """Resume iteration for a ``--freeze-all-layers`` run.

    Returns the integer recorded in ``save_dir``'s progress tracker
    (``latest_checkpointed_iteration.txt``), or ``0`` when there is none -- i.e. a
    fresh run, equivalent to ``--finetune`` on the first launch. Unlike
    :func:`read_metadata` (which returns ``-1`` / errors on a missing or malformed
    file), a missing tracker here simply means "start from the beginning".
    """
    if save_dir is None:
        return 0
    tracker_filename = get_checkpoint_tracker_filename(save_dir)
    if not maybe_msc.os.path.isfile(tracker_filename):
        return 0
    iteration, _release = read_metadata(tracker_filename)
    return iteration


def get_rng_state(
    ckpt_format: str,
    tp_group: torch.distributed.ProcessGroup,
    pp_group: torch.distributed.ProcessGroup,
    dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_group: Optional[torch.distributed.ProcessGroup] = None,
    key_prefix: str = '',
) -> Union[List[Dict[str, Any]], ShardedObject]:
    """Collect rng state across data parallel ranks.

    dp_cp_group is the data-parallel (with context-parallel) group, gtp_remat-inclusive when GTP is
    active. It is used for the per-rank RNG gather, the rng shard key and (on load) the index into
    the gathered list, so all three stay in the same rank order.
    dp_group is accepted for backward compatibility and no longer used.
    key_prefix namespaces the rng ShardedObject key so disjoint grids avoid a key collision (default '').
    """
    cfg = get_run_config()
    rng_state = {
        'random_rng_state': random.getstate(),
        'np_rng_state': np.random.get_state(),
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state': torch.cuda.get_rng_state(),
        'rng_tracker_states': tensor_parallel.get_cuda_rng_tracker().get_states(),
    }

    dp_cp_group = (
        dp_cp_group
        if dp_cp_group is not None
        else mpu.get_data_parallel_group(with_context_parallel=True)
    )
    dp_cp_rank = get_pg_rank(dp_cp_group)
    dp_world_size = get_pg_size(dp_cp_group)
    rng_state_list = None
    # One RNG state per DP rank is stored when ranks are seeded differently
    # (data_parallel_random_init) or when the checkpoint layout asks for it explicitly.
    per_dp_rank_rng = (
        cfg.rng.data_parallel_random_init or cfg.checkpoint.save_rng_state_per_dp_rank
    )
    if per_dp_rank_rng and torch.distributed.is_initialized() and dp_world_size > 1:
        rng_state_list = [None for i in range(dp_world_size)]
        torch.distributed.all_gather_object(
            rng_state_list,
            rng_state,
            group=dp_cp_group,
        )
    else:
        rng_state_list = [rng_state]

    if ckpt_format == 'torch_dist':
        pp_rank = get_pg_rank(pp_group)
        pp_size = get_pg_size(pp_group)
        tp_rank = get_pg_rank(tp_group)
        tp_size = get_pg_size(tp_group)
        # Tracker streams are seeded per rank (tensor_parallel/random.py), so an axis left out
        # of the key becomes a replica and those ranks restore a peer's stream. ep/etp/gtp_remat
        # do not tile the grid; pp x tp x dp_cp does.
        dp_cp_size = get_pg_size(dp_cp_group)
        rng_state_list = ShardedObject(
            f'{key_prefix}rng_state',
            rng_state_list,
            (pp_size, tp_size, dp_cp_size),
            (pp_rank, tp_rank, dp_cp_rank),
        )
    elif ckpt_format == 'fsdp_dtensor':
        # TODO: this key omits dp_cp, so dp_cp peers become replicas and restore each other's
        # tracker streams. Fixing it also needs the matching lookup in load_checkpoint.
        pp_rank = get_pg_rank(pp_group)
        tp_rank = get_pg_rank(tp_group)
        rng_state_list = {f'({pp_rank}, {tp_rank})': rng_state_list}

    return rng_state_list


class CheckpointType(Enum):
    LEGACY = auto()
    LOCAL = auto()
    GLOBAL = auto()
    TORCH_DCP = auto()
    FSDP_DTENSOR = auto()


def _build_sharded_state_dict_metadata(
    dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
    *,
    ckpt_format: Optional[str] = None,
) -> dict:
    """Builds metadata used for sharded_state_dict versioning.

    The whole content metadata is passed to ``shared_state_dict`` model and optimizer methods
    and therefore affects only the logic behind sharded_state_dict creation.
    The content metadata should be minimalistic, ideally flat (or with a single nesting level)
    and with semantically meaningful flag names (e.g. `distrib_optim_sharding_type`).
    In particular, a simple integer (or SemVer) versioning flag (e.g. `metadata['version'] = 3.4`)
    is discouraged, because the metadata serves for all models and optimizers and it's practically
    impossible to enforce a linearly increasing versioning for this whole space.

    Args:
        dp_cp_group: Data parallel + context parallel group (default: None, falls back to mpu API)
        ckpt_format: The format of the operation (default: the run's checkpoint section's)
    """
    cfg = get_run_config()
    checkpoint = cfg.checkpoint
    if ckpt_format is None:
        ckpt_format = checkpoint.ckpt_format
    metadata = {}

    # ``use_layer_wise_distributed_optimizer`` shares the DistOpt sub-optimizer
    # for non-Muon params (embeddings, biases, layernorm, ...), so it needs the
    # same sharding-type metadata when selected through its own flag or a deprecated alias.
    # Inference containers have no optimizer section and only need the shared metadata below.
    optimizer_cfg = getattr(cfg, 'optimizer', None)
    has_distributed_optimizer = optimizer_cfg is not None and (
        optimizer_cfg.use_distributed_optimizer
        or getattr(optimizer_cfg, 'use_layer_wise_distributed_optimizer', False)
    )

    if has_distributed_optimizer and ckpt_format == 'fsdp_dtensor':
        metadata['distrib_optim_sharding_type'] = 'fsdp_dtensor'

    if has_distributed_optimizer and ckpt_format != 'fsdp_dtensor':
        if checkpoint.dist_ckpt_optim_fully_reshardable:
            metadata['distrib_optim_sharding_type'] = 'fully_reshardable'
            metadata['distrib_optim_fully_reshardable_mem_efficient'] = (
                checkpoint.distrib_optim_fully_reshardable_mem_efficient
            )
        else:
            metadata['distrib_optim_sharding_type'] = 'dp_reshardable'

    metadata['singleton_local_shards'] = False
    metadata['chained_optim_avoid_prefix'] = True
    # Add dp_cp_group to metadata. If not provided, fallback to global parallel state.
    if dp_cp_group is None:
        dp_cp_group = mpu.get_data_parallel_group(with_context_parallel=True)
    metadata['dp_cp_group'] = dp_cp_group
    return metadata


def save_grads(save_dir, state_dict, iteration, grad_label):
    """Persist state_dict of grads onto disk. In case of wgrads, this collection should
    be performed before the grads are cleared but after they are reduced.

    NOTE: wgrads for non-expert layers will be duplicated if using expert parallelism, but
    this can be handled in postprocessing."""

    print_rank_0(
        f'  [{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}] saving {grad_label} from iteration {iteration:7d}'
    )

    if mpu.get_expert_data_parallel_rank() == 0:
        # Create saving directory.
        ep_rank = mpu.get_expert_model_parallel_rank()
        pp_rank = mpu.get_pipeline_model_parallel_rank()
        tp_rank = mpu.get_tensor_model_parallel_rank()
        assert save_dir is not None
        assert iteration is not None
        save_dir = os.path.join(save_dir, grad_label, f'iter_{iteration:07d}')
        os.makedirs(save_dir, exist_ok=True)

        # Save state_dict.
        checkpoint_name = f'mp_rank_{tp_rank:02d}'
        if mpu.get_pipeline_model_parallel_world_size() > 1:
            checkpoint_name += f'_{pp_rank:03d}'
        if mpu.get_expert_model_parallel_world_size() > 1:
            checkpoint_name += f'_{ep_rank:03d}'
        full_save_path = os.path.join(save_dir, f'{checkpoint_name}.pth')
        # Convert back to dict (e.g., from collections.defaultdict) for easy loading later.
        torch.save(dict(state_dict), full_save_path)

    print_rank_0(
        f'  [{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}] saved {grad_label} from iteration {iteration:7d}'
    )


# Reports the save to the fault-tolerance monitor (no-op if FT is not enabled); reentrant.
@ft_integration.checkpoint_save_section()
def save_checkpoint(
    iteration,
    model,
    optimizer,
    opt_param_scheduler,
    num_floating_point_operations_so_far,
    checkpointing_context=None,
    pipeline_rank=None,
    expert_rank=None,
    tensor_rank=None,
    pipeline_parallel=None,
    expert_parallel=None,
    non_persistent_ckpt=False,
    train_data_iterator=None,
    preprocess_common_state_dict_fn=None,
    release=False,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    pp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_gtp_remat_group: Optional[torch.distributed.ProcessGroup] = None,
    expt_dp_group: Optional[torch.distributed.ProcessGroup] = None,
    rng_state_key_prefix: str = '',
    cp_group: Optional[torch.distributed.ProcessGroup] = None,
    on_saved: Optional[Callable[[], None]] = None,
    *,
    save: Optional[str] = None,
    ckpt_format: Optional[str] = None,
    verify_integrity: Optional[bool] = None,
    adapter_key_filter: Optional[Callable[[str], bool]] = None,
):
    """Save a model, optimizer and optionally dataloader checkpoint.

    Checkpointing context is used to persist some checkpointing state
    throughout a single job. Must be initialized externally (not used if None).

    If non_persistent_ckpt is True,
    the checkpoint will be saved with special functionality for removing old checkpoints.
    There are several types of non-persistent checkpoints:
    "global" - Saved as a standard checkpoint (e.g., on Lustre) with old checkpoints being removed.
    "local" - Each rank saves a portion of the checkpoint locally (e.g., on SSD/ramdisk).

    Dataloader checkpoint is only saved if the dataloader supports it. Currently this applies only
    to the Megatron Energon dataloader (multimodal) and not the built-in Megatron dataloader (text-only).

    Args:
        dp_cp_group: Data parallel + context parallel group (default: None, falls back to mpu API)
        dp_group: Data parallel replicate group, for RNG state and checkpoint replicas
            (default: None, falls back to mpu API)
        dp_gtp_remat_group: Full data-distribution group (dp x gtp_remat), for indexing the
            per-rank dataloader state (default: None, falls back to mpu API)
        expt_dp_group: Expert data parallel group (default: None, falls back to mpu API)
        cp_group: Context-parallel group for dataloader saving. Falls back to the MPU group
            when available. Callers using CP without global MPU initialization must pass it.
        on_saved: Called once the checkpoint is durable: after the barrier of a synchronous
            save, as a finalize function of an asynchronous one.
        save, ckpt_format, verify_integrity: The directory, format and integrity check of this
            save where they differ from the run's checkpoint section (checkpoint conversion saves
            in another format and directory). Everything else (the async worker and its knobs,
            the local checkpoint manager and its directories, replication) is run-wide and
            follows the section, which is not written.
    """
    start_ckpt = time()
    args = get_args()
    cfg = get_run_config()
    checkpoint = cfg.checkpoint
    # The values of this save; ``ckpt_format`` below is the format actually written. The run
    # config persisted with the checkpoint carries them in its checkpoint section, so the saved
    # metadata describes the file it sits next to (a converted checkpoint records the format it
    # was written in); the registered section is not written.
    save_root = checkpoint.save if save is None else save
    save_format = checkpoint.ckpt_format if ckpt_format is None else ckpt_format
    verify_integrity = checkpoint.verify_integrity if verify_integrity is None else verify_integrity
    save_policy = dict(save=save_root, ckpt_format=save_format, verify_integrity=verify_integrity)

    if checkpoint.async_save and not is_empty_async_queue():
        print_rank_0(
            'WARNING: Starting a checkpoint save before previous has finished. Consider increasing the checkpoint interval.'
        )

    # Prepare E2E metrics at start of save checkpoint
    productive_metrics = on_save_checkpoint_start(checkpoint.async_save)

    # Only rank zero of the data parallel writes to the disk.
    model = unwrap_model(model)

    # --freeze-all-layers: weights are frozen, so skip the weight write and its finalizers; dump
    # progress is recorded separately via the post-logits finalize (see the async block below).
    skip_weight_ckpt = getattr(getattr(cfg, "train", None), "freeze_all_layers", False)

    # Handle non_persistent_ckpt flag. Besides overwriting the save directory and the checkpoint
    # type, non-persistent global ckpt requires no additional logic
    ckpt_type = CheckpointType.GLOBAL if save_format != 'torch' else CheckpointType.LEGACY
    save_dir = save_root
    if non_persistent_ckpt:
        if checkpoint.non_persistent_ckpt_type == 'global':
            ckpt_type = CheckpointType.GLOBAL
            save_dir = (
                checkpoint.non_persistent_global_ckpt_dir
                if checkpoint.non_persistent_global_ckpt_dir
                else os.path.join(save_dir, _NON_PERSISTENT_CKPT_SUBDIR)
            )
            # TODO Can we ensure the previous checkpoint is saved? We don't want to allow two saves in parallel.
            cleanup_old_non_persistent_checkpoint(
                save_dir, leave_ckpt_num=1, do_async=checkpoint.async_save
            )
        elif checkpoint.non_persistent_ckpt_type == 'local':
            ckpt_type = CheckpointType.LOCAL
            save_dir = checkpointing_context['local_checkpoint_manager'].local_ckpt_dir
        else:
            raise NotImplementedError(
                f'Please use local or global non-persistent checkpoints (got: {checkpoint.non_persistent_ckpt_type})'
            )

    ckpt_format = save_format if ckpt_type == CheckpointType.GLOBAL else 'torch'
    save_external = (
        not skip_weight_ckpt
        and checkpoint.save_optim
        and _optimizer_has_external_parameter_state(optimizer)
    )
    if save_external:
        _validate_external_optimizer_format(save_format, ckpt_type, save_dir)
    print_rank_0(
        f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}] saving checkpoint '
        f'at iteration {iteration:7d} to {save_dir} in {ckpt_format} format'
    )

    # Collect rng state across data parallel ranks.
    if tp_group is None and pp_group is None:
        tp_group = mpu.get_tensor_model_parallel_group()
        pp_group = mpu.get_pipeline_model_parallel_group()

    rng_state = None
    if checkpoint.save_rng:
        rng_state = get_rng_state(
            save_format,
            tp_group,
            pp_group,
            dp_cp_group=dp_cp_group,
            dp_group=dp_group,
            key_prefix=rng_state_key_prefix,
        )

    # Collect rerun state across all ranks
    rerun_state_machine = get_rerun_state_machine()
    rerun_state = rerun_state_machine.state_dict(
        data_iterator=train_data_iterator, ckpt_format=save_format
    )

    # Checkpoint name.
    return_base_dir = ckpt_type != CheckpointType.LEGACY
    checkpoint_name = get_checkpoint_name(
        save_dir,
        iteration,
        release=release,
        pipeline_parallel=pipeline_parallel,
        tensor_rank=tensor_rank,
        pipeline_rank=pipeline_rank,
        expert_parallel=expert_parallel,
        expert_rank=expert_rank,
        return_base_dir=return_base_dir,
    )

    # Save distributed optimizer's custom parameter state.
    can_save_optim = optimizer is not None and hasattr(cfg, "optimizer")
    if (
        can_save_optim
        and not skip_weight_ckpt
        and cfg.optimizer.use_distributed_optimizer
        and checkpoint.save_optim
        and ckpt_type == CheckpointType.LEGACY
        and _optimizer_has_internal_parameter_state(optimizer)
    ):
        optim_checkpoint_name = get_distributed_optimizer_checkpoint_name(checkpoint_name)
        ensure_directory_exists(optim_checkpoint_name)
        if not optimizer.is_stub_optimizer:
            optimizer.save_parameter_state(optim_checkpoint_name)

    async_save_request = None
    if checkpoint.async_save:
        if ckpt_type == CheckpointType.LEGACY:
            raise NotImplementedError(
                'Async checkpoint save not implemented for legacy checkpoints'
            )
        elif ckpt_type == CheckpointType.GLOBAL and save_format not in [
            'torch_dist',
            'torch_dcp',
            'fsdp_dtensor',
        ]:
            raise NotImplementedError(
                f'Async checkpoint save not implemented for {save_format} distributed checkpoint format'
            )

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    dp_rank = 0
    expt_dp_rank = 0
    if torch.distributed.is_initialized():
        dp_rank = get_pg_rank(dp_group) if dp_group is not None else mpu.get_data_parallel_rank()
        expt_dp_rank = (
            get_pg_rank(expt_dp_group)
            if expt_dp_group is not None
            else mpu.get_expert_data_parallel_rank()
        )

    train_state = get_train_state()
    train_state_dict = None
    if train_state is not None:
        # Snapshot before dispatching any save; serialization types belong to TrainState.
        checkpoint_train_state = copy.deepcopy(train_state)
        checkpoint_train_state.iteration = iteration
        checkpoint_train_state.release = release
        checkpoint_train_state.num_floating_point_operations_so_far = num_floating_point_operations_so_far
        train_state_dict = checkpoint_train_state.state_dict()

    # Collect args, model, RNG.
    # For LEGACY checkpoints, every unique (tp_rank, ep_rank) shard must be written by
    # exactly one rank. Neither dp_rank==0 nor edp_rank==0 alone covers all shards when
    # the dense and expert parallelism layouts disagree (e.g. TP > EP*ETP); the union
    # does, with at most one rank per (tp_rank, ep_rank) inside any DP group.
    if not skip_weight_ckpt and (
        not torch.distributed.is_initialized()
        or ckpt_type != CheckpointType.LEGACY
        or dp_rank == 0
        or expt_dp_rank == 0
    ):
        if ckpt_type != CheckpointType.LEGACY:
            sharded_sd_metadata = _build_sharded_state_dict_metadata(
                dp_cp_group=dp_cp_group, ckpt_format=save_format
            )
            if hasattr(cfg, "optimizer") and cfg.optimizer.use_distributed_optimizer:
                print_rank_0(
                    f'Storing distributed optimizer sharded state of type'
                    f' {sharded_sd_metadata["distrib_optim_sharding_type"]}'
                )
        else:
            sharded_sd_metadata = None
        with _otel_managed_span('checkpoint', 'megatron.checkpoint.save.state_dict', is_goodput_span=True):
            state_dict = generate_state_dict(
                args,
                model,
                optimizer,
                opt_param_scheduler,
                rng_state,
                iteration=iteration,
                optim_sd_kwargs=dict(metadata=sharded_sd_metadata),
                model_sd_kwargs=dict(metadata=sharded_sd_metadata),
                rerun_state=rerun_state,
                ckpt_format=save_format,
                save=save_root,
                verify_integrity=verify_integrity,
            )
            if adapter_key_filter is not None:
                # Adapter-only checkpoint: keep only the adapter weights (plus router expert bias).
                state_dict = apply_peft_adapter_filter_to_state_dict(state_dict, adapter_key_filter)

        model_config = cfg.model.transformer if cfg.model is not None else args
        validate_glu_checkpoint_backend(model_config, ckpt_format=ckpt_format)
        state_dict = prepare_glu_checkpoint_for_save(state_dict, model_config)
        state_dict['num_floating_point_operations_so_far'] = num_floating_point_operations_so_far
        if ckpt_type == CheckpointType.GLOBAL and ckpt_format == 'torch_dist':
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                # TODO Handle non-empty directories (e.g., after a crash during saving).
                ensure_directory_exists(checkpoint_name, check_parent=False)
            if checkpointing_context is not None and 'save_strategy' in checkpointing_context:
                save_strategy = checkpointing_context['save_strategy']
                # Already saved once before - don't need to rerun sharding validation
                validate_sharding_integrity = not checkpoint.ckpt_assume_constant_structure
            else:
                validate_sharding_integrity = True
                save_strategy = TorchDistSaveShardedStrategy(
                    cpu_shm_mode=checkpoint.async_ckpt_use_cpu_shm
                )
                # Writers per rank. Independent of ckpt_assume_constant_structure.
                if checkpoint.async_save:
                    save_strategy.thread_count = checkpoint.dist_ckpt_workers
                elif checkpoint.dist_ckpt_workers != 1:
                    # We don't allow per-rank parallel save for sync save
                    logger.warning(
                        'Per-rank parallel save is not supported for sync save. '
                        'Setting checkpoint.dist_ckpt_workers to 1'
                    )
                    save_strategy.thread_count = 1
                if checkpoint.ckpt_assume_constant_structure and save_format == 'torch_dist':
                    save_strategy.use_cached_ckpt_structure = checkpoint.ckpt_assume_constant_structure
                    if (
                        checkpointing_context is not None
                        and 'load_strategy' in checkpointing_context
                    ):
                        load_strategy = checkpointing_context['load_strategy']
                        cached_global_metadata = getattr(
                            load_strategy, 'cached_global_metadata', None
                        )
                        if cached_global_metadata is not None:
                            # Only the async save reuses the loaded metadata. Move the reference
                            # out of the load strategy (the wrapped one, for a fully parallel
                            # load) so that the metadata is freed once the save has used it.
                            getattr(
                                load_strategy, 'base_strategy', load_strategy
                            ).cached_global_metadata = None
                            if checkpoint.async_save:
                                logger.debug(
                                    'Plugging in the read metadata from the load strategy...'
                                )
                                save_strategy.cached_global_metadata = cached_global_metadata
                        else:
                            logger.debug(
                                'Failed to plug in the read metadata from the load strategy...'
                            )

                if checkpoint.fully_parallel_save:
                    if checkpoint.ckpt_fully_parallel_save_process_group == 'dp':
                        process_group = (
                            dp_cp_group
                            if dp_cp_group is not None
                            else mpu.get_data_parallel_group(with_context_parallel=True)
                        )
                    elif checkpoint.ckpt_fully_parallel_save_process_group == 'ep_dp':
                        process_group = (
                            expt_dp_group
                            if expt_dp_group is not None
                            else mpu.get_expert_data_parallel_group()
                        )
                    save_strategy = FullyParallelSaveStrategyWrapper(
                        save_strategy,
                        process_group,
                        checkpoint.ckpt_assume_constant_structure,
                        validate_access_integrity=checkpoint.ckpt_load_validate_sharding_integrity,
                        pg_cache_path=checkpoint.ckpt_pg_tensors_cache_path,
                        pg_cache_create=checkpoint.ckpt_pg_tensors_cache_create,
                    )
            # Allow opting out of save-side sharding validation entirely (even on
            # the first save) via --no-ckpt-load-validate-sharding-integrity. This
            # skips the world-wide determine_global_metadata all_gather_object.
            if not checkpoint.ckpt_load_validate_sharding_integrity:
                validate_sharding_integrity = False
            # Store save strategy for future checkpoint saves
            if checkpointing_context is not None:
                checkpointing_context['save_strategy'] = save_strategy
            end_ckpt = time()
            logger.debug(
                f'rank: {rank}, takes {end_ckpt - start_ckpt} to prepare state dict for ckpt '
            )
            with _otel_managed_span('checkpoint', 'megatron.checkpoint.save.io_write', is_goodput_span=True):
                async_save_request = dist_checkpointing.save(
                    state_dict,
                    checkpoint_name,
                    save_strategy,
                    async_sharded_save=checkpoint.async_save,
                    validate_access_integrity=validate_sharding_integrity,
                    preprocess_common_before_consistancy_check=preprocess_common_state_dict_fn,
                    content_metadata=_clean_metadata_for_serialization(sharded_sd_metadata),
                    verify_integrity=verify_integrity,
                )
            # [ModelOpt]: save sharded modelopt_state
            if has_nvidia_modelopt:
                save_sharded_modelopt_state(model, checkpoint_name, (save_format, 1))
        elif ckpt_type == CheckpointType.GLOBAL and ckpt_format in ['torch_dcp', 'fsdp_dtensor']:
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                # TODO Handle non-empty directories (e.g., after a crash during saving).
                ensure_directory_exists(checkpoint_name, check_parent=False)

            if ckpt_format == 'fsdp_dtensor':
                state_dict = preprocess_fsdp_dtensor_state_dict(cfg.model.transformer, state_dict, model[0])

            if checkpoint.async_save:
                from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import (
                    FileSystemWriterAsync,
                )
                from nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver import (
                    save_state_dict_async_plan,
                )

                planner = torch.distributed.checkpoint.DefaultSavePlanner()
                coordinator_rank = 0
                fs_storage_writer = FileSystemWriterAsync(
                    checkpoint_name,
                    thread_count=checkpoint.dist_ckpt_workers,
                    use_msc=MultiStorageClientFeature.is_enabled(),
                    use_cpu_shm_for_gpu_tensors=checkpoint.async_ckpt_use_cpu_shm,
                )

                pending_save = save_state_dict_async_plan(
                    state_dict,
                    fs_storage_writer,
                    None,
                    coordinator_rank,
                    planner=planner,
                    enable_cache=checkpoint.ckpt_assume_constant_structure,
                )
                async_save_request = get_save_and_finalize_callbacks(
                    fs_storage_writer, pending_save
                )
            else:
                fs_storage_writer = torch.distributed.checkpoint.FileSystemWriter(checkpoint_name)
                torch.distributed.checkpoint.save(
                    state_dict=state_dict, storage_writer=fs_storage_writer
                )
        else:
            # [ModelOpt]: Inject modelopt_state into state_dict
            if has_nvidia_modelopt:
                if ckpt_type == CheckpointType.LOCAL:
                    print_rank_0('WARNING: Local checkpointing does not support nvidia_modelopt.')
                else:
                    save_modelopt_state(model, state_dict)

            end_ckpt = time()
            logger.debug(
                f'rank: {rank}, takes {end_ckpt - start_ckpt} to prepare state dict for ckpt '
            )
            if ckpt_type == CheckpointType.LOCAL:
                # Local checkpoints have no YAML sidecar; persist the full run config here.
                state_dict['run_config'] = get_run_config().to_dict(checkpoint=save_policy)
                try:
                    from megatron.core.dist_checkpointing.tensor_aware_state_dict import (
                        MCoreTensorAwareStateDict,
                    )
                except ModuleNotFoundError:
                    raise RuntimeError(
                        "The 'nvidia_resiliency_ext' module is required for local "
                        'checkpointing but was not found. Please ensure it is installed.'
                    )
                if (sharded_sd_metadata or {}).get('distrib_optim_sharding_type') in [
                    'fully_reshardable',
                    'dp_zero_gather_scatter',
                ]:
                    # Note: Currently full reshardabilty is not supported when local checkpoints are used.
                    raise RuntimeError(
                        f"Local checkpointing does not support optimizer sharding type '{sharded_sd_metadata['distrib_optim_sharding_type']}'. "
                        "Don't use '--dist-ckpt-optim-fully-reshardable' when saving local checkpoints."
                    )
                if train_state_dict is not None:
                    state_dict['train_state_metadata'] = train_state_dict
                algo = checkpoint.non_persistent_local_ckpt_algo
                cached_metadata = None
                if (
                    checkpoint.ckpt_assume_constant_structure
                    and 'local_checkpoint_cache' in checkpointing_context
                ):
                    cached_metadata = checkpointing_context['local_checkpoint_cache']
                state_dict_for_save, cacheable_metadata = MCoreTensorAwareStateDict.from_state_dict(
                    state_dict,
                    algo=algo,
                    cached_metadata=cached_metadata,
                    parallelization_group=(
                        dp_cp_group
                        if dp_cp_group is not None
                        else mpu.get_data_parallel_group(with_context_parallel=True)
                    ),
                )
                async_save_request = checkpointing_context['local_checkpoint_manager'].save(
                    state_dict_for_save, iteration, is_async=bool(checkpoint.async_save)
                )
                checkpointing_context['local_checkpoint_cache'] = cacheable_metadata
            else:
                assert ckpt_type == CheckpointType.LEGACY
                # Save.
                ensure_directory_exists(checkpoint_name)
                torch.save(state_dict, checkpoint_name)

    # Save dataloader state if the external dataloader supports it. This runs after the
    # checkpoint write: the dataloader state lands in the same iteration directory, and
    # dist_checkpointing.save treats a non-empty directory as a partial checkpoint left by a
    # crash. The dataloader shards on the full data-distribution axis, so gtp_remat peers hold
    # distinct micro-batches and need distinct state files: pass dp x gtp_remat here, not the
    # replicate dp_group.
    maybe_save_dataloader_state(
        train_data_iterator,
        iteration,
        getattr(getattr(getattr(cfg, 'data', None), 'dataloader', None), 'dataloader_save', None),
        tp_group=tp_group,
        pp_group=pp_group,
        dp_group=dp_gtp_remat_group,
        cp_group=cp_group,
    )

    if save_external:
        # Even with async_save, finish copying mutable files before the next step can
        # overwrite them. A failed hook must never advance the latest tracker.
        ext_dir = _external_optimizer_state_dir(checkpoint_name, ckpt_type)
        os.makedirs(ext_dir, exist_ok=True)
        optimizer.save_external_parameter_state(ext_dir)

    start_misc = time()
    if ckpt_type != CheckpointType.LOCAL:
        if not checkpoint.async_save:
            assert async_save_request is None
            # Wait so everyone is done (necessary)
            if torch.distributed.is_initialized():
                torch.distributed.barrier()

    # And update the latest iteration
    if not skip_weight_ckpt and (
        not torch.distributed.is_initialized()
        or torch.distributed.get_rank() == 0
    ):
        tracker_filename = get_checkpoint_tracker_filename(save_dir)

        if ckpt_type == CheckpointType.LOCAL:

            def iter_finalize_fn():
                cfg = get_run_config()
                print_rank_0(
                    f'  [{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}] successfully '
                    f'saved local checkpoint from iteration {iteration:7d}'
                )
                if cfg.logger.log_progress and checkpoint.async_save:
                    append_to_progress_log(
                        save_root,
                        f'Saved async local checkpoint\tIteration: {iteration}',
                        barrier=False,
                    )

        else:

            def _rank_and_size(explicit_rank, group, mpu_rank_fn, mpu_size_fn):
                rank = (
                    explicit_rank
                    if explicit_rank is not None
                    else get_pg_rank(group) if group is not None else mpu_rank_fn()
                )
                size = get_pg_size(group) if group is not None else mpu_size_fn()
                return rank + 1, size

            tensor_mp_rank, tp_size_to_print = _rank_and_size(
                tensor_rank,
                tp_group,
                mpu.get_tensor_model_parallel_rank,
                mpu.get_tensor_model_parallel_world_size,
            )
            pipeline_mp_rank, pp_size_to_print = _rank_and_size(
                pipeline_rank,
                pp_group,
                mpu.get_pipeline_model_parallel_rank,
                mpu.get_pipeline_model_parallel_world_size,
            )
            gtp_remat_rank = mpu.get_gtp_weight_remat_rank() + 1
            gtp_remat_size_to_print = mpu.get_gtp_weight_remat_world_size()

            def iter_finalize_fn():
                cfg = get_run_config()
                prev_iteration = 0
                save_retain_interval = checkpoint.save_retain_interval
                if save_retain_interval is not None:
                    if maybe_msc.os.path.exists(tracker_filename):
                        with maybe_msc.open(tracker_filename, 'r') as f:
                            prev_iteration = int(f.read().strip())
                # Save run_config.yaml
                checkpoint_name = get_checkpoint_name(
                    save_dir,
                    release=release,
                    iteration=iteration,
                    return_base_dir=True,
                )
                from megatron.training.utils.checkpoint_utils import (
                    get_checkpoint_run_config_filename,
                )

                run_config_filename = get_checkpoint_run_config_filename(checkpoint_name)

                # NOTE(@maanug-nv): this try-except is a temporary safeguard for
                # unit tests that do not create a config container.
                # in the future, run_config.to_yaml() should always run.
                try:
                    run_config = get_run_config()
                except AssertionError as e:
                    if str(e) != 'run config is not initialized.':
                        raise
                    warn_rank_0(f'WARNING: {e} Skipping save of run_config.yaml to checkpoint.')
                else:
                    run_config.to_yaml(run_config_filename, checkpoint=save_policy)

                train_state_local_filename = get_checkpoint_train_state_filename(checkpoint_name)
                train_state_global_filename = get_checkpoint_train_state_filename(save_dir, prefix=_TRACKER_PREFIX)

                if train_state_dict is not None:
                    if MultiStorageClientFeature.is_enabled():
                        msc = MultiStorageClientFeature.import_package()
                        msc.torch.save(train_state_dict, train_state_local_filename)
                    else:
                        torch.save(train_state_dict, train_state_local_filename)

                if (
                    checkpoint.save_tokenizer_assets
                    and save_format == 'torch_dist'
                    and iteration > 0
                ):
                    save_tokenizer_assets(get_tokenizer(), cfg.tokenizer, checkpoint_name)
                if cfg.logger.log_progress and checkpoint.async_save:
                    append_to_progress_log(
                        save_root, f'Saved async checkpoint\tIteration: {iteration}', barrier=False
                    )

                if train_state_dict is not None:
                    if MultiStorageClientFeature.is_enabled():
                        msc = MultiStorageClientFeature.import_package()
                        msc.torch.save(train_state_dict, train_state_global_filename)
                    else:
                        shutil.copy(train_state_local_filename, train_state_global_filename)

                with maybe_msc.open(tracker_filename, 'w') as f:
                    f.write('release' if release else str(iteration))

                print_rank_0(
                    f'  [{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}] successfully saved '
                    f'checkpoint from iteration {int(iteration):7d} to {save_root} '
                    f'[ t {tensor_mp_rank}/{tp_size_to_print}, '
                    f'gtp_remat {gtp_remat_rank}/{gtp_remat_size_to_print}, '
                    f'p {pipeline_mp_rank}/{pp_size_to_print} ]'
                )

                if save_retain_interval is not None:
                    if _should_delete_previous_checkpoint(
                        prev_iteration, iteration, save_retain_interval
                    ):
                        checkpoint_name = get_checkpoint_name(
                            save_root, iteration=prev_iteration, return_base_dir=True
                        )
                        # Don't delete if `checkpoint_name` is a symbolic link.
                        if os.path.islink(
                            checkpoint_name
                        ):  # TODO: Make this work with MSC remote paths?
                            print_rank_0(
                                f'  skipping deleting checkpoint from iteration {prev_iteration:7d} '
                                f'at {save_root} since it is a symbolic link'
                            )
                        else:
                            th = threading.Thread(
                                target=_async_delete_checkpoint_impl,
                                args=(save_root, prev_iteration, cfg.logger.log_progress),
                            )
                            th.start()

        if checkpoint.async_save:
            assert async_save_request is not None
            async_save_request.add_finalize_fn(iter_finalize_fn)
        else:
            iter_finalize_fn()

    # Additional callback for one_logger (last rank)
    if not skip_weight_ckpt and (
        not torch.distributed.is_initialized() or is_last_rank()
    ):

        def onelogger_finalize_fn():
            on_save_checkpoint_success(productive_metrics, checkpoint.async_save)

        if checkpoint.async_save:
            assert async_save_request is not None
            async_save_request.add_finalize_fn(onelogger_finalize_fn)
        else:
            onelogger_finalize_fn()

    if checkpoint.async_save:
        # Schedule logits flush AFTER the checkpoint request so the persistent
        # worker processes checkpoint preload first (unblocking the main
        # thread), then writes logits in the background.  Finalize_fns are
        # moved from the checkpoint request to the logits request so that
        # "success" callbacks only fire after both writes are confirmed.
        from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncRequest

        from megatron.training.distillation import get_logits_saver

        logits_saver = get_logits_saver()
        if logits_saver is not None:
            # In frozen-dump mode there is no checkpoint request (async_save_request is None); the
            # logits request then owns its own finalize_fns.
            if async_save_request is not None:
                logits_finalize_fns = async_save_request.finalize_fns.copy()
                async_save_request.finalize_fns.clear()
            else:
                logits_finalize_fns = []
            # Record run progress AFTER the logits tar is confirmed written, so a resumed job
            # never skips or replays a window. Written by the TP0/CP0/DP0 owner on the last
            # pipeline stage -- deliberately *not* is_last_rank(), which has no guaranteed
            # relationship to TP/CP ownership (tp_rank == tp_size - 1 there, by default, when
            # tp_size > 1) and would attach this to a rank whose take_pending_data() is always
            # empty, defeating the "AFTER the write" guarantee whenever tp_size > 1.
            if skip_weight_ckpt and (
                not torch.distributed.is_initialized()
                or (
                    logits_saver.tp_rank == 0
                    and logits_saver.cp_rank == 0
                    and logits_saver.dp_rank == 0
                )
            ):

                def progress_finalize_fn():
                    tracker_filename = get_checkpoint_tracker_filename(save_root)
                    with maybe_msc.open(tracker_filename, 'w') as f:
                        f.write(str(iteration))
                    print(f"  recorded logits-dump progress: iteration "
                          f"{iteration} to {tracker_filename}", flush=True)

                logits_finalize_fns.append(progress_finalize_fn)
            async_logits_request = AsyncRequest(
                async_fn=logits_saver._write_batched_tar,
                async_fn_args=logits_saver.take_pending_data(),
                finalize_fns=logits_finalize_fns,
            )

        if on_saved is not None and async_save_request is not None:
            async_save_request.add_finalize_fn(on_saved)
        if async_save_request is not None:
            schedule_async_save(async_save_request)
        if logits_saver is not None:
            schedule_async_save(async_logits_request)
        print_rank_0(
            f'  [{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}] scheduled '
            f'an async checkpoint save at iteration {iteration:7d} to {save_dir}'
        )

    end_misc = time()
    logger.debug(f'rank: {rank}, takes {end_misc - start_misc} to finalize ckpt save ')

    if not checkpoint.async_save:
        # Add a barrier so that all ranks wait for finalization to complete
        # before returning from this function.
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        if on_saved is not None:
            on_saved()


def save_tokenizer_assets(
    tokenizer: MegatronTokenizer,
    config: TokenizerConfig,
    checkpoint_path: str,
    *,
    raise_on_error: bool = False,
) -> None:
    """Save tokenizer files to the checkpoint directory.

    Always saves tokenizer files to ensure checkpoints are self-contained
    and portable. Handles both HuggingFace tokenizers and file-based tokenizers.
    Compatible with MultiStorageClient for cloud storage support.

    Args:
        tokenizer: The tokenizer instance to save.
        config: Tokenizers config.
        checkpoint_path: The checkpoint directory path.
        raise_on_error: Propagate tokenizer persistence errors to the caller.
    """
    if tokenizer is None:
        return

    # Only rank 0 saves tokenizer files
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if rank != 0:
        return

    def resolve_path(path_str: str) -> str:
        """Resolve relative paths to absolute paths."""
        if not path_str:
            return path_str
        path_obj = Path(path_str)
        if path_obj.is_absolute():
            return path_str
        # Resolve relative to current working directory
        return str(path_obj.resolve())

    try:
        # Check if MultiStorageClient is enabled
        if MultiStorageClientFeature .is_enabled():
            msc = MultiStorageClientFeature .import_package()
            checkpoint_path_obj = msc.Path(checkpoint_path)
            tokenizer_dir = checkpoint_path_obj / "tokenizer"
            tokenizer_dir.mkdir(parents=True, exist_ok=True)
            use_msc = True
        else:
            tokenizer_dir = os.path.join(checkpoint_path, "tokenizer")
            os.makedirs(tokenizer_dir, exist_ok=True)
            use_msc = False

        tokenizer_type = config.tokenizer_type

        # Handle HuggingFace and Multimodal tokenizers
        if tokenizer_type in ("HuggingFaceTokenizer", "MultimodalTokenizer"):
            if use_msc:
                import tempfile

                with tempfile.TemporaryDirectory() as tmp_dir:
                    if hasattr(tokenizer, "save_pretrained"):
                        tokenizer.save_pretrained(tmp_dir)
                    elif hasattr(tokenizer, "_tokenizer") and hasattr(tokenizer._tokenizer, "save_pretrained"):
                        tokenizer._tokenizer.save_pretrained(tmp_dir)
                    else:
                        logger.debug(f"{tokenizer_type} does not support save_pretrained(), skipping tokenizer save")
                        return

                    logger.debug(f"Saving {tokenizer_type} files to {tokenizer_dir}")
                    for filename in os.listdir(tmp_dir):
                        src_path = os.path.join(tmp_dir, filename)
                        if os.path.isfile(src_path):
                            dest_path = tokenizer_dir / filename
                            with open(src_path, "rb") as src_f:
                                with msc.open(str(dest_path), "wb") as dest_f:
                                    dest_f.write(src_f.read())
            else:
                logger.debug(f"Saving {tokenizer_type} files to {tokenizer_dir}")
                if hasattr(tokenizer, "save_pretrained"):
                    tokenizer.save_pretrained(tokenizer_dir)
                elif hasattr(tokenizer, "_tokenizer") and hasattr(tokenizer._tokenizer, "save_pretrained"):
                    tokenizer._tokenizer.save_pretrained(tokenizer_dir)
            return

        # Handle file-based tokenizers - resolve all paths
        files_to_copy = []

        if tokenizer_type in ("BertWordPieceLowerCase", "BertWordPieceCase"):
            if config.vocab_file:
                resolved_path = resolve_path(config.vocab_file)
                files_to_copy.append(("vocab_file", resolved_path, "vocab.txt"))

        elif tokenizer_type == "GPT2BPETokenizer":
            if config.vocab_file:
                resolved_path = resolve_path(config.vocab_file)
                files_to_copy.append(("vocab_file", resolved_path, "vocab.json"))
            if config.merge_file:
                resolved_path = resolve_path(config.merge_file)
                files_to_copy.append(("merge_file", resolved_path, "merges.txt"))

        elif tokenizer_type in ("SentencePieceTokenizer", "GPTSentencePieceTokenizer", "Llama2Tokenizer"):
            if config.tokenizer_model:
                resolved_path = resolve_path(config.tokenizer_model)
                files_to_copy.append(("tokenizer_model", resolved_path, "tokenizer.model"))

        elif tokenizer_type == "TikTokenizer":
            if config.tokenizer_model:
                resolved_path = resolve_path(config.tokenizer_model)
                files_to_copy.append(("tokenizer_model", resolved_path, "tokenizer.json"))

        elif tokenizer_type == "NullTokenizer":
            logger.debug(f"{tokenizer_type} requires no file artifacts")
            return

        # Copy the files
        if files_to_copy:
            logger.debug(f"Saving {tokenizer_type} files to {tokenizer_dir}")
            for config_attr, source_path, dest_filename in files_to_copy:
                if source_path and os.path.exists(source_path):
                    if use_msc:
                        dest_path = tokenizer_dir / dest_filename
                        with open(source_path, "rb") as src_f:
                            with msc.open(str(dest_path), "wb") as dest_f:
                                dest_f.write(src_f.read())
                        logger.debug(f"Copied {config_attr}: {source_path} -> {dest_path}")
                    else:
                        dest_path = os.path.join(tokenizer_dir, dest_filename)
                        shutil.copy2(source_path, dest_path)
                        logger.debug(f"Copied {config_attr}: {source_path} -> {dest_path}")
                else:
                    logger.debug(f"{config_attr} not found at resolved path: {source_path}")

    except Exception as e:
        if get_rank_safe() == 0:
            logger.error(f"Failed to save tokenizer files: {e}")
            import traceback

            logger.error(traceback.format_exc())
        if raise_on_error:
            raise


def _should_delete_previous_checkpoint(
    prev_iteration: int, iteration: int, save_retain_interval: int
) -> bool:
    """Return whether checkpoint `prev_iteration` should be deleted after saving checkpoint `iteration`.

    The previous checkpoint is deleted only if it is older than `iteration` and is not
    kept by `save_retain_interval`. A run restarted from an earlier iteration, or from
    scratch, can find a newer iteration in the tracker file; such newer checkpoints should
    not be deleted.
    """
    return 0 < prev_iteration < iteration and prev_iteration % save_retain_interval != 0


@_disable_gc()
def _async_delete_checkpoint_impl(
    save_path,
    iteration_to_delete,
    log_progress=False,
):
    """Module-level function for async checkpoint deletion.

    Args:
        save_path (str): Path to the checkpoints directory
        iteration_to_delete (int): Iteration number of checkpoint to delete
        log_progress (bool): Whether to log progress
    """
    checkpoint_name = get_checkpoint_name(
        save_path, iteration=iteration_to_delete, return_base_dir=True
    )
    try:
        shutil.rmtree(checkpoint_name)  # TODO: Make this work with MSC remote paths?
        print(
            f'  successfully deleted checkpoint from iteration {iteration_to_delete:7d} at {save_path}',
            flush=True,
        )
        if log_progress:
            append_to_progress_log(
                save_path, f'Deleted checkpoint\tIteration: {iteration_to_delete}', barrier=False
            )
    except Exception as e:
        print(
            f'  encountered exception "{e}" when trying to delete checkpoint from '
            f'iteration {iteration_to_delete:7d} at {save_path}',
            flush=True,
        )
        # Any exception encountered in checkpoint deletion can be ignored and is not fatal.
        pass


def cleanup_old_non_persistent_checkpoint(save_dir, leave_ckpt_num=1, do_async=False):
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return
    save_dir = Path(save_dir)

    iter_prefix = 'iter_'
    iter_ckpts = save_dir.rglob(f'{iter_prefix}*')
    sorted_iter_ckpts = sorted(
        iter_ckpts, key=lambda ckpt_name: int(ckpt_name.name[len(iter_prefix) :])
    )
    if not sorted_iter_ckpts:
        return
    rm_iter_ckpts = sorted_iter_ckpts[:-leave_ckpt_num]
    print_rank_0(f'Non-persistent checkpoints scheduled for removal: {rm_iter_ckpts}')
    print_rank_0(f'Non-persistent checkpoints to be kept: {sorted_iter_ckpts[-leave_ckpt_num:]}')

    def remove_iter_ckpts(_iter_ckpts):
        for ckpt in _iter_ckpts:
            shutil.rmtree(ckpt)

    if do_async:
        threading.Thread(target=remove_iter_ckpts, args=(rm_iter_ckpts,)).start()
    else:
        remove_iter_ckpts(rm_iter_ckpts)


def maybe_save_dataloader_state(
    train_iterator,
    iteration,
    dataloader_save_path,
    *,
    tp_group=None,
    pp_group=None,
    dp_group=None,
    cp_group=None,
):
    """Saves dataloader state if the dataloader supports it.

    External dataloaders use this to store state at a specific iteration. The Megatron built-in
    dataloader creates index files upfront to track its state.

    If the provided dataloader has `save_state` method, then it is called to save the state.
    Otherwise, no state is saved.

    State is written once per data-parallel rank, as `train_dataloader_dprank{rank}.pt`. A
    dataloader whose `save_state` returns the same state on every data-parallel rank can set
    `is_save_state_rank_independent = True` on the iterable; then only data rank 0 writes,
    to `train_dataloader_dprank000.pt`, and every rank restores from that file. `save_state`
    is then called on data rank 0 only, so it must not be collective.

    Args:
        train_iterator (iterable): Train dataloader.
        iteration (int): Current iteration.
        dataloader_save_path (str): Path where the dataloader state is saved.
        tp_group (ProcessGroup): Tensor-parallel group, or MPU fallback when unset.
        pp_group (ProcessGroup): Pipeline-parallel group, or MPU fallback when unset.
        dp_group (ProcessGroup): Full data-distribution group (dp x gtp_remat), matching the
            axis the dataloader shards on, or MPU fallback when unset. Passing the replicate
            data-parallel group instead makes gtp_remat peers write the same file.
        cp_group (ProcessGroup): Context-parallel group, or the MPU group when available.
            No group preserves the TP0/PP0 writer behavior without requiring MPU initialization.
    """
    # If no dataloader or saving path is provided, exit early, otherwise, raise an error.
    if train_iterator is None or dataloader_save_path is None or dataloader_save_path == '':
        return

    # If dataloader doesn't support saving state, raise an error.
    if not hasattr(train_iterator.iterable, 'save_state'):
        raise RuntimeError(
            f'Could not find a save_state for the train_iterator of type {type(train_iterator)}'
        )

    # Compatibility fallback for callers that still use the global MPU groups.
    # Explicit-group callers need not initialize MPU, including when CP is unused.
    if cp_group is None:
        cp_group = mpu.get_context_parallel_group(check_initialized=False)
    is_first_cp_rank = cp_group is None or get_pg_rank(cp_group) == 0

    # Save dataloader state for each data parallel rank only once.
    first_rank = (
        get_pg_rank(pp_group) == 0
        if pp_group is not None
        else mpu.is_pipeline_first_stage(ignore_virtual=True)
    ) and (
        get_pg_rank(tp_group) == 0
        if tp_group is not None
        else mpu.get_tensor_model_parallel_rank() == 0
    ) and is_first_cp_rank
    if not first_rank:
        return

    dp_rank = get_pg_rank(dp_group) if dp_group is not None else mpu.get_data_parallel_rank()
    # A loader that advances a global cursor and slices it by rank returns the same state on
    # every data-parallel rank. It can say so to collapse the per-rank files into a single
    # dprank000 file that every rank restores from.
    is_save_state_rank_independent = getattr(
        train_iterator.iterable, 'is_save_state_rank_independent', False
    )
    # Ranks that will not write anything skip building the state at all.
    writes_state_file = dp_rank == 0 or not is_save_state_rank_independent
    train_dataloader_state_dict = (
        train_iterator.iterable.save_state() if writes_state_file else None
    )
    state_file_rank = 0 if is_save_state_rank_independent else dp_rank
    if dp_rank == 0:
        print(f'saving dataloader checkpoint at iteration {iteration} to {dataloader_save_path}')
    data_state_save_path = _dataloader_state_file_name(
        dataloader_save_path, iteration, pp_group, state_file_rank
    )

    data_parallel_group = dp_group if dp_group is not None else mpu.get_data_parallel_group()
    torch.distributed.barrier(group=data_parallel_group)

    if dp_rank == 0:
        ensure_directory_exists(data_state_save_path)

    torch.distributed.barrier(group=data_parallel_group)

    if train_dataloader_state_dict is None:
        return

    dataloader_save_dict = {}
    dataloader_save_dict['dataloader_state_dict'] = train_dataloader_state_dict
    torch.save(dataloader_save_dict, data_state_save_path)


def _dataloader_state_file_name(dataloader_path, iteration, pp_group, state_file_rank):
    """Path of one data-parallel rank's dataloader state file, in the canonical TP0/PP0 directory."""
    return get_checkpoint_name(
        dataloader_path,
        iteration,
        pipeline_parallel=(
            get_pg_size(pp_group) > 1
            if pp_group is not None
            else mpu.get_pipeline_model_parallel_world_size() > 1
        ),
        # Dataloader state is sharded only by DP rank. Keep it in the canonical TP0/PP0 directory.
        tensor_rank=0,
        pipeline_rank=0,
        expert_parallel=False,
        expert_rank=0,
        basename=f'train_dataloader_dprank{state_file_rank:03d}.pt',
    )


def maybe_load_dataloader_state(
    train_iterator,
    iteration,
    dataloader_load_path,
    *,
    pp_group=None,
    dp_group=None,
    strict=False,
):
    """Restores dataloader state written by `maybe_save_dataloader_state`, if there is any.

    Mirrors the save side: reads `train_dataloader_dprank{rank}.pt` from the canonical TP0/PP0
    directory of `iteration`, or `train_dataloader_dprank000.pt` if the dataloader declares
    `is_save_state_rank_independent`. Must be called before the iterator is consumed.

    Does nothing if there is no iterator, no path, or the iterable has no `restore_state`.
    Missing or unreadable state is reported and training continues from the start of the
    dataloader, unless `strict` is set, in which case it raises.

    Args:
        train_iterator (iterable): Train dataloader iterator.
        iteration (int): Iteration the model checkpoint was loaded at.
        dataloader_load_path (str): Root directory holding the dataloader state.
        pp_group (ProcessGroup): Pipeline-parallel group, or MPU fallback when unset.
        dp_group (ProcessGroup): Full data-distribution group (dp x gtp_remat), matching the
            one used on save, or MPU fallback when unset.
        strict (bool): Raise instead of continuing when state is missing or cannot be restored.
    """
    if train_iterator is None or not dataloader_load_path:
        return
    iterable = getattr(train_iterator, 'iterable', train_iterator)
    if not hasattr(iterable, 'restore_state'):
        if strict:
            raise RuntimeError(
                f'Could not find a restore_state for the train_iterator of type '
                f'{type(train_iterator)}'
            )
        return

    dp_rank = get_pg_rank(dp_group) if dp_group is not None else mpu.get_data_parallel_rank()
    state_file_rank = (
        0 if getattr(iterable, 'is_save_state_rank_independent', False) else dp_rank
    )
    state_path = _dataloader_state_file_name(
        dataloader_load_path, iteration, pp_group, state_file_rank
    )

    if not os.path.exists(state_path):
        message = f'Dataloader state {state_path} does not exist'
        if strict:
            raise FileNotFoundError(f'{message}; refusing to resume without dataloader state.')
        if dp_rank == 0:
            print_rank_0(f'{message}; continuing without restoring dataloader state.')
        return

    try:
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        iterable.restore_state(state['dataloader_state_dict'])
    except Exception as e:
        if strict:
            raise RuntimeError(f'Failed to restore dataloader state from {state_path}') from e
        if dp_rank == 0:
            print_rank_0(
                f'Failed to restore dataloader state from {state_path}: {e}. '
                'Continuing without restoring dataloader state.'
            )
        return
    print_rank_0(f'restored dataloader state from {state_path}')


def generate_state_dict(
    args,
    model,
    optimizer,
    opt_param_scheduler,
    rng_state,
    iteration=None,
    optim_sd_kwargs=None,
    model_sd_kwargs=None,
    rerun_state=None,
    *,
    ckpt_format: Optional[str] = None,
    save: Optional[str] = None,
    verify_integrity: Optional[bool] = None,
):
    """Generate a state dict from given model, optimizer, scheduler, rng state and others.

    ``ckpt_format``, ``save`` and ``verify_integrity`` are the values of the operation this state
    dict serves (a save, or the load template of a load) where they differ from the run's
    checkpoint section: the format shapes the template, and all three are recorded in the
    persisted arguments.
    """
    checkpoint = get_run_config().checkpoint
    if ckpt_format is None:
        ckpt_format = checkpoint.ckpt_format
    saved_policy = dict(ckpt_format=ckpt_format, save=save, verify_integrity=verify_integrity)

    # Arguments, iteration, and model. The saved arguments describe the policy that produced the
    # checkpoint: their checkpoint-owned names are projected from the section and the values of
    # this save, so the readers of saved args (this loader's fallbacks, older trees, Megatron
    # Bridge) stay right when the live namespace and the run config disagree. The live namespace
    # is not written.
    state_dict = {}
    if args is not None:
        state_dict['args'] = project_checkpoint_policy(
            args, checkpoint,
            **{name: value for name, value in saved_policy.items() if value is not None},
        )
        # CLI compatibility metadata is optional. Native runs save run_config instead.
        state_dict['args'].padded_vocab_size = get_run_config().tokenizer.padded_vocab_size
        if (
            model
            and isinstance(model[0], HybridModel)
            and model[0].hybrid_layer_config_list is not None
        ):
            # Args-only readers need the architecture kind and the MTP depth inferred by Core.
            state_dict['args'].uses_hybrid_layer_config_list = True
            state_dict['args'].mtp_num_layers = model[0].config.mtp_num_layers
    state_dict['checkpoint_version'] = 3.1
    if ckpt_format == "torch_dist" or (
        ckpt_format == "torch"
        and checkpoint.save_optim
        and _optimizer_has_external_parameter_state(optimizer)
    ):
        cfg = get_run_config()
        # Native runs can omit CLI args. Legacy external shards also need the saved
        # replica counts to detect a changed layout before reading rank-local files.
        state_dict['parallel_state'] = {
            'world_size': safe_get_world_size(),
            'data_parallel_size': (
                cfg.get_data_parallel_size()
                if isinstance(cfg, PretrainConfigContainer)
                else mpu.get_data_parallel_world_size(with_gtp_remat=False)
            ),
        }
    if iteration is not None:
        state_dict['iteration'] = iteration

    for i in range(len(model)):
        key = 'model'
        if len(model) > 1:
            key = f'model{i}'

        if ckpt_format == 'torch_dist':
            model_sd = model[i].sharded_state_dict(
                **(
                    model_sd_kwargs
                    or {
                        'metadata': {
                            'dp_cp_group': mpu.get_data_parallel_group(with_context_parallel=True)
                        }
                    }
                )
            )
        else:  # torch, torch_dcp, fsdp_dtensor
            model_sd = model[i].state_dict_for_save_checkpoint()

        state_dict[key] = model_sd

    # The load path already selected the optimizer based on the saved policy. A
    # --no-save-optim run may still resume a checkpoint containing optimizer state.
    if checkpoint.save_optim or (
        (optim_sd_kwargs or {}).get("is_loading", False)
        and _optimizer_has_external_parameter_state(optimizer)
    ):
        if optimizer is not None and not optimizer.is_stub_optimizer:
            if ckpt_format == 'torch_dist':
                optimizer_sd = optimizer.sharded_state_dict(
                    state_dict,
                    **(
                        optim_sd_kwargs
                        or {
                            'metadata': {
                                'dp_cp_group': mpu.get_data_parallel_group(
                                    with_context_parallel=True
                                )
                            }
                        }
                    ),
                )
            elif ckpt_format == 'fsdp_dtensor':
                if optim_sd_kwargs is None:
                    optim_sd_kwargs = {}
                if 'metadata' not in optim_sd_kwargs:
                    optim_sd_kwargs['metadata'] = {}
                optim_sd_kwargs['metadata'].update(
                    _build_sharded_state_dict_metadata(ckpt_format=ckpt_format)
                )
                optimizer_sd = optimizer.sharded_state_dict(state_dict, **optim_sd_kwargs)
            else:
                optimizer_sd = optimizer.state_dict()

            state_dict['optimizer'] = optimizer_sd

        if opt_param_scheduler is not None:
            state_dict['opt_param_scheduler'] = opt_param_scheduler.state_dict()

    # Rerun state
    if rerun_state:
        state_dict['rerun_state_machine'] = rerun_state

    # RNG states.
    if checkpoint.save_rng and rng_state:
        state_dict['rng_state'] = rng_state

    # Optionally avoid persisting TE `_extra_state` artifacts that carry no
    # irreplaceable state (see `_localize_redundant_extra_states`). Opt-in via
    # --ckpt-drop-redundant-extra-state (off by default, preserving prior behavior).
    # Applied here so the SAME decision is used for both the save state dict and
    # the load *request* (`generate_state_dict` is the shared chokepoint), which
    # keeps the two symmetric and backward compatible.
    if ckpt_format == "torch_dist" and checkpoint.ckpt_drop_redundant_extra_state:
        _localize_redundant_extra_states(state_dict)

    return state_dict


# Byte markers of the dict keys that TE `get_extra_state` writes ONLY under
# `if recipe.delayed():` (see TransformerEngine `module/base.py`). Their presence
# in the serialized payload is a robust, unpickle-free signal that the
# `_extra_state` carries persistent delayed-scaling state (amax history + scale).
_FP8_PERSISTENT_EXTRA_STATE_MARKERS = (b"amax_history_fwd", b"scale_fwd", b"scale_bwd")


def _fp8_extra_state_is_persistent(data) -> bool:
    """Whether a TE `_extra_state` payload must be checkpointed.

    A `_extra_state` is worth persisting only when it carries state that cannot
    be reconstructed from the run config at model-build time, i.e. the
    delayed-scaling FP8 amax history + scale. Concretely:

    * ``None`` / empty ``uint8`` tensor  -> FP8 disabled        -> NOT persistent
    * non-empty, no delayed-scaling key  -> block/current scaling (NVFP4, MXFP8,
      Float8CurrentScaling): recipe + scalars only, all config-derived
                                                                  -> NOT persistent
    * non-empty, has ``scale_fwd`` / ``amax_history_fwd`` / ``scale_bwd``
                                          -> delayed scaling      -> persistent

    The check operates on the raw serialized bytes (the uint8 tensor that
    ``get_extra_state`` returns) so it needs no unpickling and no TE import.
    Anything unrecognized defaults to persistent, so real state is never
    silently dropped.
    """
    if data is None:
        return False
    if isinstance(data, torch.Tensor):
        if data.numel() == 0:
            return False
        try:
            raw = data.detach().cpu().contiguous().numpy().tobytes()
        except Exception:
            return True
        return any(marker in raw for marker in _FP8_PERSISTENT_EXTRA_STATE_MARKERS)
    # Unknown payload type: keep it persistent to be safe.
    return True


def _localize_redundant_extra_states(state_dict):
    """Rewrite non-persistent TE `_extra_state` ShardedObjects as local objects.

    For checkpoints with no FP8, or with block/current FP8 scaling (NVFP4,
    MXFP8, Float8CurrentScaling), every `_extra_state` is either empty or a
    recipe-only blob that the freshly-built model reproduces from config — see
    `_fp8_extra_state_is_persistent`. Such artifacts are pure overhead: in a
    large MoE model they account for the overwhelming majority of the
    checkpoint's ShardedObjects (e.g. ~50k on the 55B hybrid-MoE run).

    Wrapping them in ``LocalNonpersistentObject`` (instead of ``ShardedObject``)
    means, via the dist-checkpointing pipeline:

    * SAVE: ``save_preprocess`` drops them, so they are never written to disk.
    * LOAD: ``load_preprocess`` unwraps them back into the loaded state dict with
      the local (freshly-built) value, so the module's ``_extra_state`` key is
      still present (strict ``load_state_dict`` stays happy) and
      ``set_extra_state`` no-ops on the empty/recipe payload.

    Because this runs in ``generate_state_dict`` (shared by save and the load
    request), the decision is symmetric: dropped keys are never *requested*, so
    loading an older checkpoint that still stores them simply does not read them
    (they are neither "missing" nor "unexpected" in the request) — backward
    compatible. Delayed-scaling `_extra_state` stays a ``ShardedObject`` and is
    saved/loaded exactly as before.
    """

    def _maybe_localize(value):
        if (
            isinstance(value, ShardedObject)
            and value.key.endswith("_extra_state")
            and not _fp8_extra_state_is_persistent(value.data)
        ):
            return LocalNonpersistentObject(value.data)
        return value

    dict_list_map_inplace(_maybe_localize, state_dict)


def preprocess_fsdp_dtensor_state_dict(config, raw_state_dict, model):
    state_dict = raw_state_dict.copy()
    handle_fp8_extra_state_case(state_dict['model'])

    def apply(handler):
        """Run a state dict handler over the model and, when present, the optimizer state."""
        model_state_dict, optimizer_state_dict = handler(
            model, state_dict['model'], state_dict.get('optimizer')
        )
        state_dict['model'] = model_state_dict
        if 'optimizer' in state_dict:
            state_dict['optimizer'] = optimizer_state_dict

    # The handlers below resolve keys against live module paths, which number each pipeline
    # stage's layers from 0. Optimizer FQNs use global layer indices, so localize them first.
    apply(localize_pp_layers_in_optimizer_state_dict)
    if (
        config.gated_linear_unit
        and config.activation_func is torch.nn.functional.silu
    ):
        apply(handle_swiglu_in_state_dict)
    # Split a fused MLA q/kv down-projection (mla_down_proj_fusion) back into the unfused
    # layout used on disk. No-op for unfused models.
    apply(handle_mla_down_proj_in_state_dict)
    if config.num_moe_experts:
        ep_rank, ep_size = get_model_ep_rank_and_size(model)
        state_dict['model'] = handle_experts_in_state_dict(
            state_dict['model'], config.num_moe_experts, ep_rank=ep_rank, ep_size=ep_size
        )
    # Rename the MTP inner layer to the name used on disk. Runs after the handlers above
    # because they resolve keys against live module paths, which still use the new name.
    apply(handle_mtp_in_state_dict)
    # Rename stage-local layer indices to the global ones used on disk, so pipeline stages
    # do not overwrite each other's layers. Runs last for the same reason as the MTP rename.
    apply(handle_pp_layers_in_state_dict)
    preprocess_state_dict_for_uneven_dtensor(state_dict)

    return state_dict


def _transpose_first_dim(t, num_splits, num_splits_first, model):
    input_shape = t.size()
    # We use a self_attention module but the values extracted aren't
    # specific to self attention so should work for cross attention as well
    while hasattr(model, 'module'):
        model = model.module
    attention_module = model.language_model.encoder.layers[0].self_attention
    hidden_size_per_attention_head = attention_module.hidden_size_per_attention_head
    num_attention_heads_per_partition = attention_module.num_attention_heads_per_partition
    if num_splits_first:
        """[num_splits * np * hn, h]
        -->(view) [num_splits, np, hn, h]
        -->(tranpose) [np, num_splits, hn, h]
        -->(view) [np * num_splits * hn, h]"""

        intermediate_shape = (
            num_splits,
            num_attention_heads_per_partition,
            hidden_size_per_attention_head,
        ) + input_shape[1:]

        t = t.view(*intermediate_shape)
        t = t.transpose(0, 1).contiguous()
    else:
        """[np * hn * num_splits, h]
        -->(view) [np, hn, num_splits, h]
        -->(tranpose) [np, num_splits, hn, h]
        -->(view) [np * num_splits * hn, h]"""

        intermediate_shape = (
            num_attention_heads_per_partition,
            hidden_size_per_attention_head,
            num_splits,
        ) + input_shape[1:]

        t = t.view(*intermediate_shape)
        t = t.transpose(1, 2).contiguous()
    t = t.view(*input_shape)

    return t


def fix_query_key_value_ordering(model, checkpoint_version):
    """Fix up query/key/value matrix ordering if checkpoint
    version is smaller than 2.0
    """
    if checkpoint_version < 2.0:
        if isinstance(model, list):
            assert len(model) == 1
            model = model[0]
        for name, param in model.named_parameters():
            if name.endswith(('.query_key_value.weight', '.query_key_value.bias')):
                if checkpoint_version == 0:
                    fixed_param = _transpose_first_dim(param.data, 3, True, model)
                elif checkpoint_version == 1.0:
                    fixed_param = _transpose_first_dim(param.data, 3, False, model)
                else:
                    print_rank_0(f'Invalid checkpoint version {checkpoint_version}.')
                    sys.exit()
                param.data.copy_(fixed_param)
            if name.endswith(('.key_value.weight', '.key_value.bias')):
                if checkpoint_version == 0:
                    fixed_param = _transpose_first_dim(param.data, 2, True, model)
                elif checkpoint_version == 1.0:
                    fixed_param = _transpose_first_dim(param.data, 2, False, model)
                else:
                    print_rank_0(f'Invalid checkpoint version {checkpoint_version}.')
                    sys.exit()
                param.data.copy_(fixed_param)
        print_rank_0(
            ' successfully fixed query-key-values ordering for checkpoint version {}'.format(
                checkpoint_version
            )
        )


def _get_non_persistent_iteration(
    non_persistent_global_dir, checkpoint: CheckpointConfig, checkpointing_context=None
):
    if checkpoint.non_persistent_ckpt_type is None:
        return -1
    elif checkpoint.non_persistent_ckpt_type == 'global':
        tracker_filename = get_checkpoint_tracker_filename(non_persistent_global_dir)
        if maybe_msc.os.path.isfile(tracker_filename):
            iteration, release = read_metadata(tracker_filename)
            if release:
                raise RuntimeError("Non-persistent checkpoint can't be a release checkpoint")
        else:
            iteration = -1
            print_rank_0('WARNING: could not find the metadata file {}'.format(tracker_filename))
            print_rank_0('    will not load any non-persistent checkpoint')
        return iteration
    elif checkpoint.non_persistent_ckpt_type == 'local':
        return checkpointing_context['local_checkpoint_manager'].find_latest()
    else:
        assert (
            False
        ), f'Please use local or global non-persistent checkpoints(got: {checkpoint.non_persistent_ckpt_type})'


def _load_non_persistent_base_checkpoint(
    non_persistent_global_dir,
    args,
    rank0,
    sharded_state_dict,
    non_persistent_iteration,
    checkpointing_context=None,
    dp_cp_group=None,
    expt_dp_group=None,
    checkpoint_group=None,
    gtp_pad_for_alignment=None,
    layer_key_alias_models=None,
    *,
    checkpoint: CheckpointConfig,
):
    """Load the base state_dict from a non-persistent distributed checkpoint.
    Depending on the non_persistent_ckpt_type, different logic may be required.
    """
    assert checkpoint.non_persistent_ckpt_type is not None
    if checkpoint.non_persistent_ckpt_type == 'global':
        if not rank0:
            print_rank_0(
                f'Loading from a non-persistent checkpoint (non-persistent iter {non_persistent_iteration})'
            )
        return _load_global_dist_base_checkpoint(
            non_persistent_global_dir,
            args,
            rank0,
            sharded_state_dict,
            non_persistent_iteration,
            False,
            checkpointing_context=checkpointing_context,
            dp_cp_group=dp_cp_group,
            expt_dp_group=expt_dp_group,
            checkpoint_group=checkpoint_group,
            gtp_pad_for_alignment=gtp_pad_for_alignment,
            layer_key_alias_models=layer_key_alias_models,
            checkpoint=checkpoint,
        )
    elif checkpoint.non_persistent_ckpt_type == 'local':
        intermediate_state_dict, checkpoint_name = checkpointing_context[
            'local_checkpoint_manager'
        ].load()
        state_dict = intermediate_state_dict.to_state_dict(
            sharded_state_dict,
            algo=checkpoint.non_persistent_local_ckpt_algo,
            parallelization_group=(
                dp_cp_group
                if dp_cp_group is not None
                else mpu.get_data_parallel_group(with_context_parallel=True)
            ),
        )
        return state_dict, checkpoint_name, False, CheckpointType.LOCAL
    else:
        raise NotImplementedError(
            f'Please use local or global non-persistent checkpoints (got: {checkpoint.non_persistent_ckpt_type})'
        )


def _gtp_pad_for_alignment_from_args(args):
    """GTP dim-0 alignment implied by the precision recipe recorded in args."""
    return resolve_gtp_pad_for_alignment(
        fp4=getattr(args, 'fp4', None) is not None,
        fp8_recipe=getattr(args, 'fp8_recipe', None),
        fp8=getattr(args, 'fp8', None) is not None,
    )


def _load_global_dist_base_checkpoint(
    load_dir,
    args,
    rank0,
    sharded_state_dict,
    iteration,
    release,
    checkpointing_context=None,
    dp_cp_group=None,
    expt_dp_group=None,
    checkpoint_group=None,
    gtp_pad_for_alignment=None,
    layer_key_alias_models=None,
    *,
    checkpoint: CheckpointConfig,
):
    """Load the base state_dict from the given directory containing the global distributed checkpoint.

    ``checkpoint`` is the load policy; ``args`` is still read for the precision recipe (GTP padding).
    ``layer_key_alias_models`` are the models whose layer-spec key aliases the load request
    may resolve (see ``remap_sharded_state_dict_for_load``).
    """
    if rank0:
        checkpoint_name = find_checkpoint_rank_0(load_dir, iteration, release)
        state_dict = dist_checkpointing.load_common_state_dict(
            checkpoint_name, cache_metadata=checkpoint.ckpt_assume_constant_structure
        )
        return state_dict, checkpoint_name, release, CheckpointType.GLOBAL

    if sharded_state_dict is None:
        assert not checkpoint.auto_detect_ckpt_format and not checkpoint.use_dist_ckpt, (
            checkpoint.auto_detect_ckpt_format,
            checkpoint.use_dist_ckpt,
        )
        raise RuntimeError(
            'Detected load from a distributed checkpoint, but neither --use-dist-ckpt nor --auto-detect-ckpt-format is set.'
        )

    checkpoint_name = get_checkpoint_name(load_dir, iteration, release, return_base_dir=True)
    load_strategy = TorchDistLoadShardedStrategy(
        cache_metadata=checkpoint.ckpt_assume_constant_structure,
        stream_ckpt_dequant=checkpoint.stream_ckpt_dequant,
    )
    # NOTE: `checkpoint.fully_parallel_load` applies to both persistent and non-persistent checkpoints.
    if checkpoint.fully_parallel_load:
        if checkpoint.ckpt_fully_parallel_load_process_group == 'dp':
            process_group = (
                dp_cp_group
                if dp_cp_group is not None
                else mpu.get_data_parallel_group(with_context_parallel=True)
            )
        elif checkpoint.ckpt_fully_parallel_load_process_group == 'ep_dp':
            process_group = (
                expt_dp_group if expt_dp_group is not None else mpu.get_expert_data_parallel_group()
            )
        else:
            raise ValueError(
                f'Invalid load process group: {checkpoint.ckpt_fully_parallel_load_process_group}'
            )

        load_strategy = FullyParallelLoadStrategyWrapper(
            load_strategy,
            process_group,
            exchange_algo=checkpoint.ckpt_fully_parallel_load_exchange_algo,
            per_rank_object_load=checkpoint.ckpt_fully_parallel_load_per_rank_objects,
            pg_cache_path=checkpoint.ckpt_pg_tensors_cache_path,
            pg_cache_create=checkpoint.ckpt_pg_tensors_cache_create,
        )
    if checkpointing_context is not None:
        checkpointing_context['load_strategy'] = load_strategy

    if layer_key_alias_models is not None:
        # Uses the load strategy, so this metadata read shares the load's metadata cache.
        remap_sharded_state_dict_for_load(
            layer_key_alias_models,
            sharded_state_dict,
            checkpoint_name,
            sharded_strategy=load_strategy,
        )

    # Computed fresh, not from GTP_CONFIG (only set when GTP is active): a non-GTP run may still
    # load a checkpoint saved with GTP padding and needs this to recognize it as padding.
    if gtp_pad_for_alignment is None:
        gtp_pad_for_alignment = _gtp_pad_for_alignment_from_args(args)
    grant_shape_mismatch_for_gtp_padding(
        sharded_state_dict, checkpoint_name, gtp_pad_for_alignment, sharded_strategy=load_strategy
    )
    state_dict = dist_checkpointing.load(
        sharded_state_dict,
        checkpoint_name,
        load_strategy,
        validate_access_integrity=checkpoint.ckpt_load_validate_sharding_integrity,
        strict=checkpoint.dist_ckpt_strictness,
        verify_integrity=checkpoint.verify_integrity,
        process_group=checkpoint_group,
    )
    return state_dict, checkpoint_name, release, CheckpointType.GLOBAL


def _get_checkpoint_format(checkpoint_name, *, use_megatron_fsdp=False):
    """Get the format of an existing checkpoint."""
    checkpoint_dir = maybe_msc.Path(checkpoint_name)
    is_torch_ckpt = any([f.name.startswith('mp_rank_0') for f in checkpoint_dir.iterdir()])
    is_torch_dcp = checkpoint_dir.joinpath('.metadata').exists()

    ckpt_format = None
    if dist_checkpointing.check_is_distributed_checkpoint(checkpoint_name):
        ckpt_format = 'torch_dist'
    elif is_torch_ckpt:
        ckpt_format = 'torch'
    elif is_torch_dcp:
        ckpt_format = 'torch_dcp'
        if use_megatron_fsdp:
            ckpt_format = 'fsdp_dtensor'
    else:
        raise NotImplementedError(f'unknown checkpoint format in {checkpoint_name}')

    return ckpt_format


def _load_base_checkpoint(
    load_dir,
    args=None,
    rank0=False,
    sharded_state_dict=None,
    checkpointing_context=None,
    dp_cp_group=None,
    expt_dp_group=None,
    checkpoint_group=None,
    gpt_compat_layer_maps=None,
    gtp_pad_for_alignment=None,
    use_megatron_fsdp=False,
    layer_key_alias_models=None,
    *,
    checkpoint: Optional[CheckpointConfig] = None,
    finetune: Optional[bool] = None,
):
    """Load the base state_dict from the given directory

    If rank0 is true, just loads rank 0 checkpoint, ignoring arguments.
    ``checkpoint`` is the run's checkpoint section (default: the registered run config's; the
    parse-time load of ``--use-checkpoint-args`` passes a section built from the arguments) and
    ``finetune`` whether this load is weights-only (default: the section's).
    ``args`` is still read for the settings other sections own.
    """
    if args is None:
        args = get_args()
    checkpoint = get_run_config().checkpoint if checkpoint is None else checkpoint
    if finetune is None:
        finetune = checkpoint.finetune
    selection = resolve_checkpoint_iteration(
        load_dir, ckpt_step=_ckpt_step_for(load_dir, checkpoint)
    )
    iteration, release, tracker_filename = (
        selection.iteration,
        selection.release,
        selection.tracker_filename,
    )
    # An iteration directory names the root it belongs to, from which the readers below build
    # every path.
    load_dir = selection.root
    # Try to load non-persistent checkpoint first, unless the iteration was named explicitly.
    non_persistent_global_dir = (
        checkpoint.non_persistent_global_ckpt_dir
        if checkpoint.non_persistent_global_ckpt_dir or load_dir is None
        else os.path.join(load_dir, _NON_PERSISTENT_CKPT_SUBDIR)
    )
    non_persistent_iteration = (
        -1
        if selection.explicit
        else _get_non_persistent_iteration(
            non_persistent_global_dir, checkpoint, checkpointing_context
        )
    )

    # Record the iteration loaded (stored separately from args to avoid
    # polluting checkpoints, since args is saved in checkpoints).
    set_loaded_iteration(iteration)

    if non_persistent_iteration != -1:  # there is a non-persistent checkpoint
        if non_persistent_iteration >= iteration:
            return _load_non_persistent_base_checkpoint(
                non_persistent_global_dir,
                args,
                rank0,
                sharded_state_dict,
                non_persistent_iteration,
                checkpointing_context,
                dp_cp_group=dp_cp_group,
                expt_dp_group=expt_dp_group,
                checkpoint_group=checkpoint_group,
                gtp_pad_for_alignment=gtp_pad_for_alignment,
                layer_key_alias_models=layer_key_alias_models,
                checkpoint=checkpoint,
            )
        else:
            print_rank_0('WARNING: non-persistent checkpoints are older than persistent checkpoint')

    # Otherwise we are dealing with global checkpoints
    # If no tracker file, return nothing
    if iteration == -1:
        if not rank0:
            print_rank_0('WARNING: could not find the metadata file {}'.format(tracker_filename))
            print_rank_0('    will not load any checkpoints and will start from random')
        # Conditionally exit if checkpoint not found.
        if checkpoint.exit_on_missing_checkpoint:
            print_rank_0(
                ">> '--exit-on-missing-checkpoint' is set but no checkpoint was found under "
                f"load directory '{load_dir}' (missing metadata/tracker file "
                f"'{tracker_filename}'). Exiting with a non-zero status. <<"
            )
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            # Exit non-zero so that callers (e.g. CI harnesses) detect the missing
            # checkpoint as a failure instead of silently treating exit code 0 as success.
            sys.exit(1)

        return None, '', False, None

    # Determine the type of the checkpoint on disk.
    checkpoint_name = get_checkpoint_name(load_dir, iteration, release, return_base_dir=True)
    ckpt_format = _get_checkpoint_format(
        checkpoint_name, use_megatron_fsdp=use_megatron_fsdp
    )

    if not rank0:
        dist_infix = 'distributed ' if ckpt_format == 'torch_dist' else ''
        if release:
            print_rank_0(f' loading release {dist_infix}checkpoint from {load_dir}')
        else:
            print_rank_0(
                f' loading {dist_infix}checkpoint from {load_dir} at iteration {iteration}'
            )

    ckpt_type = None

    # Handle global distributed checkpoint
    if ckpt_format == 'torch_dist':
        return _load_global_dist_base_checkpoint(
            load_dir,
            args,
            rank0,
            sharded_state_dict,
            iteration,
            release,
            checkpointing_context=checkpointing_context,
            dp_cp_group=dp_cp_group,
            expt_dp_group=expt_dp_group,
            checkpoint_group=checkpoint_group,
            gtp_pad_for_alignment=gtp_pad_for_alignment,
            layer_key_alias_models=layer_key_alias_models,
            checkpoint=checkpoint,
        )
    elif ckpt_format == 'torch':
        ckpt_type = CheckpointType.LEGACY
        # Handle global legacy checkpoint
        if rank0:
            checkpoint_name = find_checkpoint_rank_0(load_dir, iteration, release)
        else:
            checkpoint_name = get_checkpoint_name(
                load_dir, iteration, release, return_base_dir=False
            )
        try:
            state_dict = torch.load(checkpoint_name, map_location='cpu')
        except Exception as e:
            print('could not load the checkpoint')
            print(e)
            sys.exit()
    elif ckpt_format == 'torch_dcp':
        ckpt_type = CheckpointType.TORCH_DCP

        if rank0:
            # _load_base_checkpoint is called from load_args_from_checkpoint. torch.distributed is not initialized.
            # Load only metadata.
            state_dict = {'args': None, 'iteration': None}
            torch.distributed.checkpoint.load(state_dict=state_dict, checkpoint_id=checkpoint_name)
        else:
            # _load_base_checkpoint is called from load_checkpoint with a proper state dict.
            state_dict = sharded_state_dict

            fs_storage_reader = torch.distributed.checkpoint.FileSystemReader(checkpoint_name)

            torch.distributed.checkpoint.load_state_dict(
                state_dict=state_dict, storage_reader=fs_storage_reader
            )
    elif ckpt_format == 'fsdp_dtensor':
        assert HAVE_MEGATRON_FSDP, 'Should not be called if Megatron-FSDP is not available.'
        if rank0:
            state_dict = {'args': None, 'iteration': None, 'checkpoint_version': None}
            torch.distributed.checkpoint.load(state_dict=state_dict, checkpoint_id=checkpoint_name)
            return state_dict, checkpoint_name, release, CheckpointType.FSDP_DTENSOR

        state_dict = sharded_state_dict
        raw_optimizer_state_dict = (
            state_dict['optimizer'].copy() if 'optimizer' in state_dict else None
        )
        raw_model_state_dict = state_dict['model'].copy() if 'model' in state_dict else None
        model = state_dict.pop('_model')
        cfg = get_run_config()
        state_dict = preprocess_fsdp_dtensor_state_dict(cfg.model.transformer, state_dict, model[0])
        fs_storage_reader = torch.distributed.checkpoint.FileSystemReader(checkpoint_name)
        state_dict_metadata = fs_storage_reader.read_metadata().state_dict_metadata
        if gpt_compat_layer_maps is not None:
            from megatron.core.dist_checkpointing.gpt_checkpoint_interop import (
                retarget_fsdp_state_dict_to_gpt_checkpoint,
            )

            state_dict['model'] = retarget_fsdp_state_dict_to_gpt_checkpoint(
                state_dict['model'],
                gpt_compat_layer_maps,
                tuple(key for key in state_dict_metadata if key.startswith('model.')),
                checkpoint_prefix='model',
            )
            if 'optimizer' in state_dict:
                state_dict['optimizer'] = retarget_fsdp_state_dict_to_gpt_checkpoint(
                    state_dict['optimizer'],
                    gpt_compat_layer_maps,
                    tuple(key for key in state_dict_metadata if key.startswith('optimizer.')),
                    checkpoint_prefix='optimizer',
                )

        ckpt_type = CheckpointType.FSDP_DTENSOR
        allow_partial_load = not checkpoint.strict_fsdp_dtensor_load
        if allow_partial_load:
            rank = torch.distributed.get_rank()
            import time as _time

            _time.sleep(rank * 0.001)  # Make that logs of different ranks do not overlap
            print_diff_in_state_dicts(state_dict_metadata, state_dict)
            # A partial load silently skips model weights the checkpoint does not have,
            # leaving them at their initialized values. Report that, unless this is a
            # fine-tune where loading only part of the model is the intent.
            if not finetune:
                validate_fsdp_dtensor_model_load(
                    state_dict_metadata,
                    state_dict,
                    checkpoint_name,
                    strict=checkpoint.dist_ckpt_strictness,
                )

        planner = default_planner.DefaultLoadPlanner(allow_partial_load=allow_partial_load)
        torch.distributed.checkpoint.load_state_dict(
            state_dict=state_dict, storage_reader=fs_storage_reader, planner=planner
        )

        if raw_optimizer_state_dict is not None:
            state_dict['optimizer'] = raw_optimizer_state_dict

        if raw_model_state_dict is not None:
            state_dict['model'] = raw_model_state_dict
    else:
        raise NotImplementedError(f'checkpoint format {ckpt_format} not supported')

    return state_dict, checkpoint_name, release, ckpt_type


def load_args_from_checkpoint(args, load_arg='load', checkpointing_context=None):
    """Set required arguments from the checkpoint specified in the
    arguments.

    Will overwrite arguments that have a non-None default value, but
    will leave any arguments that default to None as set.

    Returns the same args NameSpace with the new values added/updated.

    If no checkpoint is specified in args, or if the checkpoint is
    there but invalid, the arguments will not be modified

    """
    load_dir = getattr(args, load_arg)

    if load_dir is None:
        print_rank_0('No load directory specified, using provided arguments.')
        return args

    # Parse time: no run config is registered yet, the load policy comes from the arguments.
    checkpoint = checkpoint_config_from_args(args)
    state_dict, checkpoint_name, release, ckpt_type = _load_base_checkpoint(
        load_dir, args, rank0=True, checkpointing_context=checkpointing_context,
        checkpoint=checkpoint,
        use_megatron_fsdp=getattr(args, "use_megatron_fsdp", False),
    )

    # Args.
    if not state_dict:
        print_rank_0('Checkpoint not found to provide arguments, using provided arguments.')
        return args

    if 'args' not in state_dict:
        print_rank_0('Checkpoint provided does not have arguments saved, using provided arguments.')
        return args

    checkpoint_args = state_dict['args']
    checkpoint_version = state_dict.get('checkpoint_version', 0)

    # One-off conversion for foundation models
    if hasattr(checkpoint_args, 'disable_bias_linear'):
        setattr(
            checkpoint_args, 'add_bias_linear', not getattr(checkpoint_args, 'disable_bias_linear')
        )

    # Backward compat: old checkpoints have hybrid_override_pattern but not hybrid_layer_pattern
    if (
        getattr(checkpoint_args, 'hybrid_override_pattern', None) is not None
        and getattr(checkpoint_args, 'hybrid_layer_pattern', None) is None
    ):
        setattr(
            checkpoint_args,
            'hybrid_layer_pattern',
            getattr(checkpoint_args, 'hybrid_override_pattern'),
        )
        # num_layers is now derived from hybrid_layer_pattern in validate_args, and should not be
        # set at the same time as hybrid_layer_pattern.
        if hasattr(checkpoint_args, 'num_layers'):
            setattr(checkpoint_args, 'num_layers', None)

    def _set_arg(arg_name, old_arg_name=None, force=False):
        if not force and getattr(args, arg_name, None) is not None:
            return

        if old_arg_name is not None:
            checkpoint_value = getattr(checkpoint_args, old_arg_name, None)
        else:
            checkpoint_value = getattr(checkpoint_args, arg_name, None)

        if checkpoint_value is not None:
            print_rank_0(f'Setting {arg_name} to {checkpoint_value} from checkpoint')
            setattr(args, arg_name, checkpoint_value)
        else:
            print_rank_0(f'Checkpoint did not provide arguments {arg_name}')

    # Model args.
    _set_arg('num_layers')
    _set_arg('hidden_size')
    _set_arg('ffn_hidden_size')
    _set_arg('seq_length')
    _set_arg('num_attention_heads')
    _set_arg('num_query_groups', force=True)
    _set_arg('group_query_attention', force=True)
    _set_arg('kv_channels')
    _set_arg('max_position_embeddings')
    _set_arg('position_embedding_type', force=True)
    _set_arg('add_position_embedding', force=True)
    _set_arg('use_rotary_position_embeddings', force=True)
    _set_arg('rotary_base', force=True)
    _set_arg('rotary_percent', force=True)
    _set_arg('rotary_interleaved', force=True)
    _set_arg('add_bias_linear', force=True)
    _set_arg('add_qkv_bias', force=True)
    _set_arg('squared_relu', force=True)
    _set_arg('swiglu', force=True)
    _set_arg('activation_func_tanh_clamp_scale', force=True)
    _set_arg('untie_embeddings_and_output_weights', force=True)
    _set_arg('apply_layernorm_1p', force=True)
    _set_arg('normalization', force=True)
    _set_arg('apply_query_key_layer_scaling', force=True)
    _set_arg('attention_dropout', force=True)
    _set_arg('hidden_dropout', force=True)

    # Restore wide-residual architecture settings. The enabling argument has a None
    # default and remains command-line overridable; concrete-default controls follow
    # the checkpoint in the same way as other fixed model settings above.
    for arg_name, default in _WIDE_RESIDUAL_ARG_DEFAULTS:
        _set_arg(arg_name, force=default is not None)

    # Legacy MTP pattern for old checkpoints
    _set_arg('mtp_hybrid_override_pattern', force=True)
    _set_arg('mtp_num_layers', force=True)
    _set_arg('mtp_use_repeated_layer', force=True)

    _set_arg('spec', force=True)

    _set_arg('num_experts', force=True)
    _set_arg('mtp_num_layers', force=True)
    _set_arg('moe_layer_freq', force=True)
    if getattr(checkpoint_args, 'num_experts', None) is not None:
        _set_arg('moe_ffn_hidden_size', force=True)
    else:
        setattr(args, 'moe_ffn_hidden_size', None)
    _set_arg('moe_router_topk', force=True)
    _set_arg('moe_router_load_balancing_type', force=True)
    _set_arg('moe_aux_loss_coeff', force=True)
    _set_arg('moe_router_quantile_balancing_estimation_scope', force=True)
    _set_arg('moe_router_qb_num_bins', force=True)
    # Checkpoints predating logit-space QB used score-space global-batch bias.
    if not hasattr(checkpoint_args, "moe_router_qb_bias_space"):
        checkpoint_args.moe_router_qb_bias_space = "score"
    _set_arg("moe_router_qb_bias_space", force=True)
    _set_arg("moe_router_qb_logit_initial_bound", force=True)
    _set_arg('moe_token_dispatcher_type', force=False)
    _set_arg('moe_router_pre_softmax', force=True)
    _set_arg('moe_grouped_gemm', force=True)
    _set_arg('moe_single_grouped_weight', force=True)
    _set_arg('moe_single_grouped_bias', force=True)
    _set_arg('moe_shared_expert_intermediate_size', force=True)
    _set_arg('moe_router_score_function', force=True)
    _set_arg('moe_router_enable_expert_bias', force=True)
    _set_arg('moe_router_topk_scaling_factor', force=True)
    _set_arg('moe_hybridep_routing_map_mode', force=False)

    # ScMoE shortcut-connection args. Both of these change the parameter set: every shortcut pair
    # owns an extra pre-MLP norm, and moe_shortcut_post_norm adds a second norm per pair, so they
    # must follow the checkpoint. moe_shortcut_parallel is deliberately not restored; it only
    # selects the all-to-all overlap schedule and should stay under launch-time control.
    _set_arg('moe_shortcut_connection', force=True)
    _set_arg('moe_shortcut_post_norm', force=True)

    # Mamba args.
    _set_arg('mamba_state_dim', force=True)
    _set_arg('mamba_head_dim', force=True)
    _set_arg('mamba_num_groups', force=True)
    _set_arg('mamba_num_heads', force=True)
    # GDP checkpoints created before this argument existed always used three reflections.
    if not hasattr(checkpoint_args, 'gdp_num_householder'):
        setattr(checkpoint_args, 'gdp_num_householder', 3)
    _set_arg('gdp_num_householder', force=True)
    # Batch-invariant GDP rounds its state at block boundaries, so serving must use the
    # trained block size. Checkpoints without the argument keep the launch value.
    _set_arg("gdp_batch_invariant_block_size", force=True)
    # Restore the saved numerical policy when using checkpoint args, but allow an
    # explicit CLI value to enable or adjust it when resuming an older checkpoint.
    _set_arg('gdp_g_clamp_value')
    # We need to be able to override hybrid_layer_pattern from the command-line so that different
    # pipelining can be specified when re-loading a model (e.g. for inference or post-training).
    _set_arg('hybrid_layer_pattern')

    # Heterogeneous args.
    _set_arg('heterogeneous_layers_config_path', force=True)
    _set_arg('heterogeneous_layers_config_encoded_json', force=True)

    # MoE latent projection.
    _set_arg('moe_latent_size', force=True)
    _set_arg('moe_use_norm_before_up_proj', force=True)

    # Tokenizer args.
    if checkpoint.use_tokenizer_model_from_checkpoint_args:
        # Using checkpoint version might not always be safe (e.g., if running on different cluster).
        _set_arg('tokenizer_model', force=True)
        _set_arg('tokenizer_type', force=True)
    _set_arg('tiktoken_pattern', force=True)
    _set_arg('padded_vocab_size')

    # Checkpoint args.
    _set_arg('ckpt_format')

    # Model parallelism args.
    if checkpoint.use_mp_args_from_checkpoint_args:
        if checkpoint_version < 3.0:
            _set_arg('tensor_model_parallel_size', 'model_parallel_size')
        else:
            _set_arg('tensor_model_parallel_size', force=True)
            _set_arg('pipeline_model_parallel_size', force=True)
            _set_arg('virtual_pipeline_model_parallel_size', force=True)
            _set_arg('num_layers_per_virtual_pipeline_stage')
            # The layer split across those stages: the saved model must be rebuilt stage by stage
            # with the layers each stage held. A hybrid layer pattern carries its own split, and
            # validation rejects these arguments next to it.
            if getattr(args, 'hybrid_layer_pattern', None) is None:
                _set_arg('num_virtual_stages_per_pipeline_rank')
                _set_arg('pipeline_model_parallel_layout', force=True)
                _set_arg('decoder_first_pipeline_num_layers', force=True)
                _set_arg('decoder_last_pipeline_num_layers', force=True)
                _set_arg('account_for_embedding_in_pipeline_split', force=True)
                _set_arg('account_for_loss_in_pipeline_split', force=True)
            _set_arg('expert_model_parallel_size', force=True)

    return args, checkpoint_args


def _maybe_setup_gpt_to_hybrid_load(
    model_config,
    ckpt_args,
    model,
    *,
    load_optim: bool,
    saved_save_optim: bool,
    checkpoint_model=None,
):
    """Detect a GPT (pure transformer) checkpoint being loaded into a HybridModel run.

    ``load_optim`` is this load's policy, ``saved_save_optim`` whether the checkpoint holds
    optimizer state.

    Returns ``(layer_maps, load_optim)`` where ``layer_maps`` is used to retarget
    the run's sharded state dict at the GPT checkpoint's keys (see
    ``megatron.core.dist_checkpointing.gpt_checkpoint_interop``) and ``load_optim`` is
    True when the GPT optimizer state should be translated and loaded as well.
    Returns ``(None, False)`` when checkpoint and runtime already agree. Raises
    RuntimeError for combinations that cannot be loaded.
    """
    from megatron.core.dist_checkpointing.gpt_checkpoint_interop import gpt_compatible_layer_maps
    from megatron.training.models.hybrid import get_hybrid_decoder, is_hybrid_encoder_stage

    if (ckpt_args is None or not vars(ckpt_args)) and not checkpoint_model:
        # Checkpoints imported by Megatron Bridge may omit training args entirely.
        # Without explicit source-model metadata, keep the regular loading path.
        return None, False
    decoders = map(get_hybrid_decoder, model)
    decoder = next((chunk for chunk in decoders if chunk is not None), None)
    # On a dedicated encoder stage the language model lives on another pipeline rank.
    runtime_is_hybrid = decoder is not None or any(
        is_hybrid_encoder_stage(chunk, model_config) for chunk in model
    )
    ckpt_pattern = _checkpoint_model_arg(checkpoint_model, 'hybrid_layer_pattern')
    if ckpt_pattern is _MISSING_CONFIG_VALUE or ckpt_pattern is None:
        ckpt_pattern = _checkpoint_model_arg(checkpoint_model, 'hybrid_override_pattern')
    if ckpt_pattern is _MISSING_CONFIG_VALUE:
        ckpt_pattern = getattr(ckpt_args, 'hybrid_layer_pattern', None) or getattr(
            ckpt_args, 'hybrid_override_pattern', None
        )
    ckpt_uses_config_list = (
        (checkpoint_model or {}).get('hybrid_layer_config_list') is not None
        or getattr(ckpt_args, 'uses_hybrid_layer_config_list', False)
    )
    if runtime_is_hybrid == bool(ckpt_pattern or ckpt_uses_config_list):
        return None, False
    if not runtime_is_hybrid:
        architecture = f'hybrid layer pattern {ckpt_pattern!r}' if ckpt_pattern else 'layer list'
        raise RuntimeError(
            f'The checkpoint was saved by a hybrid model run ({architecture}) but the current '
            f'run builds a non-hybrid model. Load it with the hybrid training entrypoint instead.'
        )

    # GPT checkpoint feeding a HybridModel run: translate the sharded state
    # dict at load time instead of converting the checkpoint on disk.
    runtime_pattern = (
        decoder.hybrid_layer_pattern
        if decoder is not None
        else getattr(model_config, 'hybrid_layer_pattern', None)
    )
    if not runtime_pattern:
        raise RuntimeError(
            'Loading a GPT checkpoint into a hybrid model requires '
            '--hybrid-layer-pattern so checkpoint layers can be paired with '
            'hybrid layer positions.'
        )
    try:
        layer_maps = gpt_compatible_layer_maps(runtime_pattern)
    except ValueError as exc:
        raise RuntimeError(f'Cannot load a GPT checkpoint into this hybrid model: {exc}') from exc

    ckpt_num_layers = _checkpoint_model_arg(checkpoint_model, 'num_layers')
    if ckpt_num_layers is _MISSING_CONFIG_VALUE:
        ckpt_num_layers = getattr(ckpt_args, 'num_layers', None)
    if ckpt_num_layers is not None and ckpt_num_layers != layer_maps.num_gpt_layers:
        raise RuntimeError(
            f'Hybrid layer pattern {runtime_pattern!r} pairs with a GPT '
            f'checkpoint of {layer_maps.num_gpt_layers} layers, but the checkpoint '
            f'has num_layers={ckpt_num_layers}.'
        )

    # The optimizer state is loaded unless the user opts out or the GPT run saved
    # no optimizer state. Fresh layers (e.g. Mamba) have no counterpart in the GPT
    # checkpoint, so their optimizer state stays freshly initialized; warn about it.
    load_optim = load_optim and saved_save_optim
    if load_optim and layer_maps.fresh_init:
        print_rank_0(
            f'> WARNING: {len(layer_maps.fresh_init)} hybrid layer(s) have no GPT '
            f'counterpart (e.g. Mamba positions); their weights and optimizer state '
            f'start from a fresh initialization while the GPT-sourced attention and '
            f'MLP layers load their optimizer state. Pass --no-load-optim to start '
            f"every layer's optimizer state fresh."
        )

    print_rank_0(
        f'> loading a GPT checkpoint into the hybrid model: {layer_maps.num_gpt_layers} '
        f'GPT layers feed {len(layer_maps.attention_to_gpt)} attention and '
        f'{len(layer_maps.mlp_to_gpt)} MLP positions; {len(layer_maps.fresh_init)} '
        f'hybrid layers keep their fresh initialization'
        + ('; optimizer state will be loaded.' if load_optim else '; optimizer state starts fresh.')
    )
    return layer_maps, load_optim


def _forget_modelopt_checkpoint_layout_after(load):
    """Have the model save in its own layout again once ``load`` loaded its weights or failed.

    ModelOpt's restore (load_modelopt_state) reads how the checkpoint laid out the model's
    quantizer state, for the weight load to request it alike.
    """

    @functools.wraps(load)
    def load_then_forget(*args, **kwargs):
        try:
            return load(*args, **kwargs)
        finally:
            if has_nvidia_modelopt:
                forget_modelopt_checkpoint_layout(args[0] if args else kwargs["ddp_model"])

    return load_then_forget


@_forget_modelopt_checkpoint_layout_after
def load_checkpoint(
    ddp_model,
    optimizer,
    opt_param_scheduler,
    strict=True,
    checkpointing_context=None,
    skip_load_to_model_and_opt=False,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    pp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_group: Optional[torch.distributed.ProcessGroup] = None,
    expt_dp_group: Optional[torch.distributed.ProcessGroup] = None,
    checkpoint_group: Optional[torch.distributed.ProcessGroup] = None,
    rng_state_key_prefix: str = '',
    model_sharded_state_dict_modifier: Optional[Callable[[Dict], None]] = None,
    *,
    restore_training_state: bool = False,
    record_finetune: bool = False,
    load_dir=_UNSET,
    finetune: Optional[bool] = None,
    load_optim: Optional[bool] = None,
    load_rng: Optional[bool] = None,
    ckpt_format: Optional[str] = None,
    adapter_key_filter: Optional[Callable[[str], bool]] = None,
    ckpt_step=_UNSET,
    pretrained_checkpoint=_UNSET,
    non_persistent_ckpt_type=_UNSET,
):
    """Load a model checkpoint and return the iteration.
    strict (bool): whether to strictly enforce that the keys in
        :attr:`state_dict` of the checkpoint match the names of
        parameters and buffers in model.
    model_sharded_state_dict_modifier: optional callback applied in place to each model
        sharded state dict before loading (torch_dist only), e.g. to remap keys to a
        checkpoint's naming.
    adapter_key_filter: optional predicate on model state-dict keys that selects adapter
        parameters (e.g. PEFT/LoRA). When set and this load resumes an adapter-only checkpoint
        (loading ``load`` rather than the pretrained checkpoint, and not finetuning), only the
        selected keys (plus router expert bias) are requested and the model is loaded
        non-strictly. Pass the same filter that was used on save.
    restore_training_state (bool): restore optimizer, scheduler, rerun and data
        progress. Defaults to False; training resume must explicitly opt in.
        RNG loading remains independently controlled.
    record_finetune (bool): write ``TrainState.effective_finetune`` from this load: whether it
        applied finetune semantics (--finetune, the pretrained-checkpoint fallback,
        --freeze-all-layers). The primary training-state load passes True; auxiliary loads
        (RL's reference weights and reload, the distillation teacher) leave the field alone.
    skip_load_to_model_and_opt (bool): whether to call `load_state_dict`
        for :attr:`model` and :attr:`optimizer`. In case of running FSDP2 with mcore distributed
        checkpointing, the tensors are already loaded in-place by `_load_base_checkpoint`.
    dp_cp_group: Data parallel + context parallel group (default: None, falls back to mpu API)
    dp_group: Data parallel group (default: None, falls back to mpu API)
    expt_dp_group: Expert data parallel group (default: None, falls back to mpu API)
    checkpoint_group: Ranks that collectively form one complete checkpoint
        view (default: None, uses the global process group)
    load_dir: The directory this load reads. Omitted: the run's ``load``. ``None`` clears it, so
        the pretrained-checkpoint fallback applies (the reference weights of RL). A string names
        another directory (the distillation teacher's).
    finetune, load_optim, load_rng, ckpt_format: The policy of this load where it differs from
        the run's checkpoint section (a weights-only load of the teacher or of RL's reference
        weights; the pretrained load of the finetune tasks without its RNG state). Everything
        else follows the section, which is not written.
    ckpt_step, pretrained_checkpoint, non_persistent_ckpt_type: Optional per-load selectors.
        Omitted values follow the run's section; ``None`` disables the selector (the teacher
        must not inherit the student's selected iteration, fallback or nonpersistent source).
    """
    cfg = get_run_config()
    args = get_args()
    checkpoint = cfg.checkpoint
    selector_overrides = {
        key: value
        for key, value in (
            ("ckpt_step", ckpt_step),
            ("pretrained_checkpoint", pretrained_checkpoint),
            ("non_persistent_ckpt_type", non_persistent_ckpt_type),
        )
        if value is not _UNSET
    }
    if selector_overrides:
        checkpoint = replace(checkpoint, **selector_overrides)
    # The policy of this load: the keyword arguments where given, the run's section otherwise.
    # Two derivations below may turn the load into a weights-only one; they stay local to this
    # call, and the primary load records the outcome on the train state (``record_finetune``).
    finetune = checkpoint.finetune if finetune is None else finetune
    load_optim = checkpoint.load_optim if load_optim is None else load_optim
    load_rng = checkpoint.load_rng if load_rng is None else load_rng
    load_format = checkpoint.ckpt_format if ckpt_format is None else ckpt_format
    override_ckpt_iteration = checkpoint.override_ckpt_iteration

    if checkpoint.stream_ckpt_dequant and optimizer is not None:
        raise ValueError(
            '--stream-ckpt-dequant is an inference-only (weights-only) load path: it cannot be '
            'used to load a checkpoint together with an optimizer.'
        )

    # --freeze-all-layers: nothing trains, so load the model in --load weights-only (finetune-style)
    # and auto-resume the data position by feeding this run's own progress tracker -- written to
    # --save on the previous launch -- into the standard --override-ckpt-iteration path. Reading
    # progress from --save (this job's output) rather than --load lets --load stay pinned to a
    # fixed checkpoint across resubmits. An explicit --override-ckpt-iteration wins. (The main use
    # today is offline-KD teacher-logit dumps.)
    if restore_training_state and getattr(getattr(cfg, "train", None), "freeze_all_layers", False):
        # Weights only: don't adopt the loaded checkpoint's optimizer / LR-scheduler / rng, or run
        # check_checkpoint_args against a checkpoint from a different run (finetune gates all of
        # those; --freeze-all-layers alone would still load the scheduler and assert on arg drift).
        finetune = True
        if override_ckpt_iteration is None:
            progress_iteration = read_frozen_resume_iteration(checkpoint.save)
            if progress_iteration > 0:
                override_ckpt_iteration = progress_iteration

    # Finetuning directories
    requested_load_dir = checkpoint.load if load_dir is _UNSET else load_dir
    load_dir, loading_pretrained_checkpoint = resolve_checkpoint_load_dir(
        checkpoint, load_dir=requested_load_dir
    )
    if loading_pretrained_checkpoint:
        print_rank_0(
            f'Checkpoint file not found in load directory {requested_load_dir} attempting to finetune with checkpoint in {load_dir}'
        )
        finetune = True

    if record_finetune:
        # The classification of this run's primary load, for the readers that decide on it after
        # the load (the multimodal dataloader resume); not checkpointed.
        train_state = get_train_state()
        if train_state is not None:
            train_state.effective_finetune = finetune

    model = unwrap_model(ddp_model)
    # Inference has no training wrapper, but can still load an MFSDP checkpoint.
    use_megatron_fsdp = (
        cfg.ddp.use_megatron_fsdp
        if hasattr(cfg, "ddp")
        else load_format == "fsdp_dtensor"
    )
    quantized_params = (
        cfg.ddp.fp8_param_gather or cfg.ddp.fp4_param_gather
        if hasattr(cfg, "ddp")
        else any(
            get_model_config(chunk).fp8_param or get_model_config(chunk).fp4_param
            for chunk in model
        )
    )

    ckpt_format = load_format
    ckpt_type = None
    state_dict = None
    release = False
    if checkpoint.auto_detect_ckpt_format or ckpt_format in ('torch_dist', 'fsdp_dtensor'):
        with _otel_managed_span('load_checkpoint', 'megatron.checkpoint.load.io_read', is_goodput_span=True):
            state_dict, checkpoint_name, release, ckpt_type = _load_base_checkpoint(
                load_dir,
                args,
                rank0=True,
                checkpointing_context=checkpointing_context,
                checkpoint=checkpoint,
                finetune=finetune,
                use_megatron_fsdp=use_megatron_fsdp,
            )

        ckpt_format = None
        if ckpt_type == CheckpointType.TORCH_DCP:
            ckpt_format = 'torch_dcp'
        elif ckpt_type == CheckpointType.FSDP_DTENSOR:
            ckpt_format = 'fsdp_dtensor'
        elif ckpt_type == CheckpointType.LEGACY:
            ckpt_format = 'torch'
        elif ckpt_type in [CheckpointType.LOCAL, CheckpointType.GLOBAL]:
            ckpt_format = 'torch_dist'
        elif ckpt_type == None:
            pass  # Not loaded.
        else:
            raise NotImplementedError(f'checkpoint format {ckpt_format} not supported')

    if ckpt_format == 'torch' and getattr(args, 'inference_shards', None):
        raise ValueError(
            '--inference-shards is incompatible with legacy torch checkpoints; '
            'convert the checkpoint to torch_dist first'
        )

    if model_sharded_state_dict_modifier is not None and ckpt_format != 'torch_dist':
        raise NotImplementedError(
            f'model_sharded_state_dict_modifier requires a torch_dist checkpoint, got {ckpt_format}'
        )

    load_kwargs = {}
    checkpoint_config_read = state_dict is not None
    checkpoint_config = (
        _read_checkpoint_run_config(state_dict, checkpoint_name, ckpt_type)
        if checkpoint_config_read else None
    )
    checkpoint_model = (checkpoint_config or {}).get('model')
    ignore_rng_state = False
    ignore_rerun_state = True
    ckpt_args = types.SimpleNamespace()
    if (
        ckpt_format in ('torch_dist', 'fsdp_dtensor')
        and state_dict is not None
        and 'args' in state_dict
    ):
        ckpt_args = state_dict.get('args') or types.SimpleNamespace()

    # What the checkpoint holds, read before the load template is built: the saved checkpoint
    # section when the checkpoint has one, the saved arguments otherwise.
    saved = _saved_checkpoint_policy(checkpoint_config, ckpt_args)

    # GTP padding was sized by the precision recipe of the run that saved the checkpoint, which
    # can differ from this run's (e.g. an MXFP8-trained checkpoint loaded for BF16 inference).
    gtp_pad_for_alignment = (
        _gtp_pad_for_alignment_from_args(ckpt_args)
        if any(hasattr(ckpt_args, name) for name in ('fp4', 'fp8', 'fp8_recipe'))
        else None
    )
    if checkpoint_model and 'transformer' in checkpoint_model:
        saved_transformer = checkpoint_model['transformer']
        gtp_pad_for_alignment = resolve_gtp_pad_for_alignment(
            fp4=saved_transformer.get('fp4') is not None,
            fp8_recipe=saved_transformer.get('fp8_recipe'),
            fp8=saved_transformer.get('fp8') is not None,
        )

    # Both model-space torch_dist and fsdp_dtensor checkpoints carry model-keyed
    # optimizer state that can be retargeted from GPTModel to HybridModel.
    gpt_compat_layer_maps, gpt_compat_load_optim = (
        _maybe_setup_gpt_to_hybrid_load(
            cfg.model,
            ckpt_args,
            model,
            load_optim=load_optim,
            saved_save_optim=saved.save_optim,
            checkpoint_model=checkpoint_model,
        )
        if ckpt_format in ('torch_dist', 'fsdp_dtensor') and state_dict is not None
        else (None, False)
    )
    gpt_compat_load_optim = gpt_compat_load_optim and not release and restore_training_state

    external_dir = None
    external_optimizer = _optimizer_has_external_parameter_state(optimizer)
    resume_external = (
        external_optimizer
        and restore_training_state
        and not release
        and load_optim
        and (not finetune or gpt_compat_load_optim)
        and not skip_load_to_model_and_opt
    )
    if resume_external and saved.save_optim and ckpt_format is not None:
        _validate_external_optimizer_format(ckpt_format, ckpt_type, load_dir)
        if gpt_compat_load_optim:
            raise RuntimeError(
                "Loading optimizer state from a GPT checkpoint into a hybrid model is "
                "unsupported for external optimizers. Pass --no-load-optim to start fresh."
            )

    def validate_glu_layout(checkpoint_state, is_release):
        model_config = cfg.model.transformer if cfg.model is not None else args
        validate_glu_checkpoint_backend(
            model_config, ckpt_format=ckpt_format,
            skip_load_to_model_and_opt=skip_load_to_model_and_opt
        )
        # Whether the checkpoint holds optimizer state follows its saved checkpoint section (the
        # saved arguments only without one), as the optimizer load template below does.
        holds_optimizer = _saved_checkpoint_policy(
            checkpoint_config,
            checkpoint_state.get('args') or types.SimpleNamespace(),
        ).save_optim
        loading_optimizer = (
            optimizer is not None
            and not getattr(optimizer, 'is_stub_optimizer', False)
            and not is_release
            and (not finetune or gpt_compat_load_optim)
            and load_optim
            and holds_optimizer
        )
        validate_glu_optimizer_layout(
            checkpoint_state, model_config, loading_optimizer=loading_optimizer,
            checkpoint_config=checkpoint_config,
        )

    if state_dict is not None:
        # Check common metadata before DCP can write into model/optimizer storage.
        validate_glu_layout(state_dict, release)

    if ckpt_format == 'torch_dist':
        if not hasattr(ckpt_args, 'tensor_model_parallel_size'):
            print_rank_0('WARNING: TP size not found in checkpoint args, using 1 as default.')
        if not hasattr(ckpt_args, 'pipeline_model_parallel_size'):
            print_rank_0('WARNING: PP size not found in checkpoint args, using 1 as default.')

        ckpt_tp_pp = []
        for name in ('tensor_model_parallel_size', 'pipeline_model_parallel_size'):
            value = _checkpoint_model_arg(checkpoint_model, name)
            ckpt_tp_pp.append(
                getattr(ckpt_args, name, 1) if value is _MISSING_CONFIG_VALUE else value
            )
        ckpt_tp_pp = tuple(ckpt_tp_pp)
        run_tp_pp = (
            cfg.model.transformer.tensor_model_parallel_size,
            cfg.model.transformer.pipeline_model_parallel_size,
        )

        saved_parallel_state = state_dict.get('parallel_state') or {}
        ckpt_world_size = saved_parallel_state.get(
            'world_size', getattr(ckpt_args, 'world_size', 0)
        )
        run_world_size = safe_get_world_size()
        ckpt_dp = saved_parallel_state.get(
            'data_parallel_size', getattr(ckpt_args, 'data_parallel_size', 0)
        )
        run_dp = (
            cfg.get_data_parallel_size()
            if isinstance(cfg, PretrainConfigContainer)
            else mpu.get_data_parallel_world_size(with_gtp_remat=False)
        )
        mismatch_msg = '(TP, PP) mismatch after resume ({} vs {} from checkpoint)'.format(
            run_tp_pp, ckpt_tp_pp
        )

        load_dp_rng_states = _checkpoint_has_per_dp_rng_states(
            checkpoint_config,
            default=True,
        )

        # Determine if RNG state will be loaded
        # world_size must match too: the rng shard key includes dp_cp, so a DP rescale leaves this
        # rank with no shard to load.
        if (
            ckpt_tp_pp == run_tp_pp
            and ckpt_world_size == run_world_size
            and not release
            and not finetune
            and load_rng
            and saved.save_rng
        ):
            if tp_group is None and pp_group is None:
                tp_group = mpu.get_tensor_model_parallel_group()
                pp_group = mpu.get_pipeline_model_parallel_group()
            gen_sd_rng_state = get_rng_state(
                load_format,
                tp_group,
                pp_group,
                dp_cp_group=dp_cp_group,
                dp_group=dp_group,
                key_prefix=rng_state_key_prefix,
            )  # we can load the rng state
        else:
            ignore_rng_state = True
            gen_sd_rng_state = None
            if ckpt_tp_pp != run_tp_pp:
                print_rank_0('{}: RNG state will be ignored'.format(mismatch_msg))
            elif ckpt_world_size != run_world_size:
                print_rank_0('Job sharding has changed: RNG state will be ignored')

        if ckpt_type == CheckpointType.LOCAL:
            sharded_sd_metadata = _build_sharded_state_dict_metadata(
                dp_cp_group=dp_cp_group, ckpt_format=load_format
            )
        else:
            sharded_sd_metadata = dist_checkpointing.load_content_metadata(
                preloaded_state_dict=state_dict
            )
            # Global torch-dist checkpoints: adapt the RNG ShardedObject to the stored layout
            # (legacy 2-D keys, DP/CP rescale). Local checkpoints have no global .metadata file.
            if gen_sd_rng_state is not None:
                gen_sd_rng_state = _align_rng_state_sharded_metadata(
                    gen_sd_rng_state, checkpoint_name
                )
                if gen_sd_rng_state is None:
                    ignore_rng_state = True
                    print_rank_0(
                        'RNG state cannot be restored for this DP/CP layout; '
                        'using freshly initialized RNG state'
                    )
        print_rank_0(
            f'sharded_state_dict metadata loaded from the checkpoint: {sharded_sd_metadata}'
        )

        # Determine if optimizer state will be loaded. For a GPT->hybrid load the
        # optimizer state is retargeted at the GPT checkpoint even under --finetune,
        # which independently controls iteration and LR-schedule reset semantics.
        if (
            restore_training_state
            and not release
            and (not finetune or gpt_compat_load_optim)
            and load_optim
            and saved.save_optim
        ):
            gen_sd_optim = optimizer
            gen_sd_opt_param_scheduler = opt_param_scheduler

            if resume_external:
                external_dir = _validate_external_optimizer_resume(
                    checkpoint_name,
                    ckpt_type,
                    (ckpt_tp_pp, ckpt_world_size, ckpt_dp),
                    (run_tp_pp, run_world_size, run_dp),
                )

            if cfg.optimizer.use_distributed_optimizer:
                if sharded_sd_metadata is None:
                    # Backward-compatibility with old checkpoints which don't have content versioning
                    # Can be removed after ending support for MLM optimizer checkpoints with MCore < v0.13
                    # (for MCore v0.13+ checkpoints `sharded_sd_metadata is not None`)
                    sharded_sd_metadata = {
                        'distrib_optim_sharding_type': (
                            'fully_sharded_model_space'
                            if saved.fully_parallel_save
                            else 'dp_zero_gather_scatter'
                        )
                    }
                # Retargeting optimizer state onto a GPT checkpoint only works for the
                # model-space formats, where each optimizer ShardedTensor carries the
                # model param's key and sharding. Bucket-space formats key state by a
                # flat buffer layout that the extra hybrid layers reshuffle.
                if gpt_compat_load_optim and sharded_sd_metadata[
                    'distrib_optim_sharding_type'
                ] not in ('fully_reshardable', 'fully_sharded_model_space'):
                    raise RuntimeError(
                        'Loading optimizer state from a GPT checkpoint into a hybrid model '
                        'is only supported for model-space distributed-optimizer checkpoints '
                        "(sharding type 'fully_reshardable' or 'fully_sharded_model_space'), "
                        f'but the checkpoint uses '
                        f'{sharded_sd_metadata["distrib_optim_sharding_type"]!r}. Re-save the '
                        'GPT checkpoint with --dist-ckpt-optim-fully-reshardable, or pass '
                        '--no-load-optim '
                        'to start from a fresh optimizer.'
                    )
                if (
                    ckpt_tp_pp != run_tp_pp
                    and sharded_sd_metadata['distrib_optim_sharding_type']
                    not in DistributedOptimizer.checkpoint_fully_reshardable_formats
                ):
                    raise RuntimeError(
                        f'{mismatch_msg}: not supported for DistributedOptimizer with sharding type'
                        f' {sharded_sd_metadata["distrib_optim_sharding_type"]}.'
                        f' Please use `--ckpt-fully-parallel-save` flag during checkpoint saving.'
                    )

                # Check if fully parallel load is compatible with sharding type
                if (
                    checkpoint.fully_parallel_load
                    and sharded_sd_metadata['distrib_optim_sharding_type']
                    == 'dp_zero_gather_scatter'
                ):
                    raise RuntimeError(
                        'Fully parallel load is not supported for dp_zero_gather_scatter checkpoints. '
                        'Please remove --ckpt-fully-parallel-load flag'
                    )
        else:
            gen_sd_optim = None
            gen_sd_opt_param_scheduler = None

        if dp_cp_group is None:
            dp_cp_group = mpu.get_data_parallel_group(with_context_parallel=True)

        # dist_checkpointing.load_content_metadata(...) may return None.
        # Ensure we have a dict before updating to avoid NoneType AttributeError.
        if sharded_sd_metadata is None:
            sharded_sd_metadata = {}
        sharded_sd_metadata['dp_cp_group'] = dp_cp_group
        # Optimizer load templates use the content version to select checkpoint-era FQNs.
        sharded_sd_metadata['checkpoint_version'] = state_dict.get('checkpoint_version', 0)
        if gen_sd_optim is not None and (sharded_sd_metadata['checkpoint_version'] or 0) < 3.1:
            # Pre-3.1 distributed-optimizer FQNs spell the (param dtype, grad dtype) tuple of the
            # run that saved the checkpoint. Recover those grad dtypes from the checkpoint's keys
            # so that a run with a different main-grad dtype still addresses the same tensors.
            sharded_sd_metadata['legacy_grad_dtypes'] = get_legacy_grad_dtypes(
                dist_checkpointing.load_tensors_metadata(checkpoint_name).keys()
            )
        if ckpt_type == CheckpointType.GLOBAL and (
            cfg.model.transformer.wide_residual is not None
            or getattr(args, "wide_residual_num_streams", None)
        ):
            # Some checkpoints store each residual branch as one residual_connection{suffix}
            # module; the wide-residual layers then address its tensors by those keys.
            sharded_sd_metadata["combined_residual_keys"] = has_combined_residual_keys(
                dist_checkpointing.load_tensors_metadata(checkpoint_name).keys()
            )
        if loading_pretrained_checkpoint and getattr(args, 'allow_llm_only_checkpoint', False):
            sharded_sd_metadata['load_from_llm_only_checkpoint'] = True

        optim_sd_kwargs = dict(metadata=sharded_sd_metadata, is_loading=True)
        model_sd_kwargs = dict(metadata=sharded_sd_metadata)

        # Determine if rerun state will be loaded
        gen_sd_rerun_state = None
        if (
            restore_training_state
            and ckpt_world_size == run_world_size
            and ckpt_tp_pp == run_tp_pp
            and ckpt_dp == run_dp
            and not release
            and not finetune
            and 'rerun_state_machine' in state_dict
        ):
            rerun_state_machine = get_rerun_state_machine()
            saved_rerun_state = state_dict["rerun_state_machine"]
            restore_rerun_state = rerun_state_machine.validate_state_dict(saved_rerun_state)
            idle_rerun_state = (
                isinstance(saved_rerun_state, dict)
                and saved_rerun_state.get("state") == RerunState.NOT_RUNNING_YET
            )
            # Idle checkpoints still contain a rerun shard for cached save plans.
            # Include it in strict load requests without resuming a rerun.
            if restore_rerun_state or idle_rerun_state:
                gen_sd_rerun_state = rerun_state_machine.state_dict(
                    data_iterator=None, ckpt_format=ckpt_format, force=True
                )
                ignore_rerun_state = not restore_rerun_state
        if ckpt_world_size != run_world_size or ckpt_tp_pp != run_tp_pp or ckpt_dp != run_dp:
            print_rank_0('Job sharding has changed: Rerun state will be ignored')

        # [ModelOpt]: Initial loading from non-resume sharded checkpoint to a Distillation Model
        # will result in key mismatch with loss modules potentially containing parameters, since
        # it requires generating a state_dict before loading. Here we hide those modules if present.
        with (
            contextlib.ExitStack() as stack
        ):  # Allows multiple context managers for each model shard
            if finetune and hasattr(model[0], 'hide_loss_modules'):
                for m in model:
                    stack.enter_context(m.hide_loss_modules())
            load_kwargs['sharded_state_dict'] = generate_state_dict(
                args,
                model,
                gen_sd_optim,
                gen_sd_opt_param_scheduler,
                gen_sd_rng_state,
                optim_sd_kwargs=optim_sd_kwargs,
                model_sd_kwargs=model_sd_kwargs,
                rerun_state=gen_sd_rerun_state,
                ckpt_format=load_format,
            )

        if gpt_compat_layer_maps is not None:
            from megatron.core.dist_checkpointing.gpt_checkpoint_interop import (
                retarget_sharded_state_dict_to_gpt_checkpoint,
            )

            # The optimizer sharded state dict is built from the (hybrid) model sharded
            # state dict, so its entries carry the same ``decoder.layers.<i>.`` keys and
            # sharding; the same retargeting points them at the GPT checkpoint too.
            for sd_key, sub_sd in load_kwargs['sharded_state_dict'].items():
                is_model = sd_key == 'model' or re.fullmatch(r'model\d+', sd_key)
                is_optim = gpt_compat_load_optim and (
                    sd_key == 'optimizer' or re.fullmatch(r'optimizer\d+', sd_key)
                )
                if is_model or is_optim:
                    retarget_sharded_state_dict_to_gpt_checkpoint(sub_sd, gpt_compat_layer_maps)

        if model_sharded_state_dict_modifier is not None:
            for model_key in ('model', *(f'model{i}' for i in range(len(model)))):
                if model_key in load_kwargs['sharded_state_dict']:
                    model_sharded_state_dict_modifier(load_kwargs['sharded_state_dict'][model_key])

        # Resolve legacy layer-spec names when the load strategy exists, against the checkpoint
        # it selects. Include optimizer tensors, whose storage keys can contain model keys.
        if ckpt_type == CheckpointType.GLOBAL:
            load_kwargs['layer_key_alias_models'] = model
    elif load_format == 'torch_dcp':
        model_sd = model[0].state_dict()
        if tp_group is None and pp_group is None:
            tp_group = mpu.get_tensor_model_parallel_group()
            pp_group = mpu.get_pipeline_model_parallel_group()
        try:
            dcp_state_dict_metadata = FileSystemReader(
                get_load_checkpoint_path(load_dir, checkpoint)
            ).read_metadata().state_dict_metadata
        except FileNotFoundError:
            dcp_state_dict_metadata = {}
        sharded_state_dict = {
            'model': model_sd,
            'args': None,
            'iteration': 1,
            'checkpoint_version': None,
            'num_floating_point_operations_so_far': 0,
        }
        if load_rng:
            sharded_state_dict['rng_state'] = _dcp_rng_state_load_template(
                get_rng_state(
                    load_format, tp_group, pp_group, dp_cp_group=dp_cp_group, dp_group=dp_group
                ),
                dcp_state_dict_metadata,
            )
        if restore_training_state:
            sharded_state_dict['optimizer'] = optimizer.state_dict(is_loading=True)
            sharded_state_dict['opt_param_scheduler'] = opt_param_scheduler.state_dict()
        load_kwargs['sharded_state_dict'] = sharded_state_dict
    elif load_format == 'fsdp_dtensor':
        reader = FileSystemReader(get_load_checkpoint_path(load_dir, checkpoint))
        # Layout comes from the checkpoint's saved run config; checkpoints without one are read
        # by stored list length (see _select_rng_state), never by the active save policy.
        load_dp_rng_states = _checkpoint_has_per_dp_rng_states(
            checkpoint_config,
            default=True,
        )
        try:
            state_dict_metadata = reader.read_metadata().state_dict_metadata
        except FileNotFoundError:
            state_dict_metadata = {}

        gen_sd_rerun_state = {}
        gen_sd_opt_param_scheduler = None
        gen_sd_rng_state = None
        gen_sd_optim = None
        if not finetune:
            if restore_training_state and 'rerun_state_machine' in state_dict_metadata:
                gen_sd_rerun_state = get_rerun_state_machine().state_dict(
                    data_iterator=None, ckpt_format=ckpt_format, force=True
                )
            if load_rng:
                gen_sd_rng_state = _fsdp_rng_state_load_template(
                    get_rng_state(
                        load_format, tp_group, pp_group, dp_cp_group=dp_cp_group, dp_group=dp_group
                    ),
                    state_dict_metadata,
                )
        if (
            restore_training_state
            and (not finetune or gpt_compat_load_optim)
            and load_optim
        ):
            gen_sd_optim = optimizer
            if not finetune:
                gen_sd_opt_param_scheduler = opt_param_scheduler

        optim_sd_kwargs = dict(
            metadata=_build_sharded_state_dict_metadata(
                dp_cp_group=dp_cp_group, ckpt_format=load_format
            ),
            is_loading=True,
        )
        # Same as the torch_dist branch: optimizer load templates select checkpoint-era keys by
        # version. fsdp_dtensor state has no dtype-keyed FQNs today; keep both paths identical.
        optim_sd_kwargs['metadata']['checkpoint_version'] = (state_dict or {}).get(
            'checkpoint_version'
        ) or 0

        # Megatron-FSDP materializes optimizer slots with a dummy zero-gradient
        # step while building a loading state dict. A normal full resume
        # overwrites every model parameter afterward, but GPT->Hybrid leaves
        # fresh-only layers untouched. Temporarily zero the optimizer LR so the
        # shape-materialization step cannot weight-decay or momentum-update
        # those fresh model parameters.
        optimizer_lrs = []
        if gpt_compat_layer_maps is not None and gen_sd_optim is not None:
            pending_optimizers = [gen_sd_optim]
            while pending_optimizers:
                pending_optimizer = pending_optimizers.pop()
                if hasattr(pending_optimizer, 'chained_optimizers'):
                    pending_optimizers.extend(pending_optimizer.chained_optimizers)
                    continue
                inner_optimizer = getattr(pending_optimizer, 'optimizer', None)
                if inner_optimizer is None:
                    continue
                for param_group in inner_optimizer.param_groups:
                    optimizer_lrs.append((param_group, param_group.get('lr')))
                    param_group['lr'] = 0.0

        try:
            state_dict = generate_state_dict(
                args,
                model=model,
                optimizer=gen_sd_optim,
                opt_param_scheduler=gen_sd_opt_param_scheduler,
                rng_state=gen_sd_rng_state,
                optim_sd_kwargs=optim_sd_kwargs,
                rerun_state=gen_sd_rerun_state,
                iteration=1,
                ckpt_format=load_format,
            )
        finally:
            for param_group, lr in optimizer_lrs:
                param_group['lr'] = lr
        state_dict['_model'] = model
        load_kwargs['sharded_state_dict'] = state_dict

    adapter_load = _is_adapter_load(adapter_key_filter, loading_pretrained_checkpoint)
    if adapter_load and load_kwargs.get('sharded_state_dict') is not None:
        load_kwargs['sharded_state_dict'] = apply_peft_adapter_filter_to_state_dict(
            load_kwargs['sharded_state_dict'], adapter_key_filter
        )
    if adapter_load:
        # The checkpoint holds only adapters, so base-model keys are legitimately absent.
        strict = False

    state_dict, checkpoint_name, release, ckpt_type = _load_base_checkpoint(
        load_dir,
        args,
        rank0=False,
        checkpointing_context=checkpointing_context,
        dp_cp_group=dp_cp_group,
        expt_dp_group=expt_dp_group,
        checkpoint_group=checkpoint_group,
        gpt_compat_layer_maps=gpt_compat_layer_maps,
        gtp_pad_for_alignment=gtp_pad_for_alignment,
        checkpoint=checkpoint,
        finetune=finetune,
        use_megatron_fsdp=use_megatron_fsdp,
        **load_kwargs,
    )

    if checkpoint.ckpt_assume_constant_structure and HAVE_NVRX:
        # All metadata reads of this load shared one cached copy of the checkpoint's
        # `.metadata`, and nothing reads it through the cache from here on. Release it so that
        # the loaded metadata can be freed once the save strategy has handed it to NVRx.
        CachedMetadataFileSystemReader.clear_metadata_cache()

    # Checkpoint not loaded.
    if state_dict is None:
        # Iteration and num_floating_point_operations_so_far default to 0.
        return 0, 0

    # Legacy checkpoints are first read here. Convert the state dict itself so
    # --load-main-params-from-ckpt observes the same rows as model.load_state_dict.
    if not checkpoint_config_read:
        checkpoint_config = _read_checkpoint_run_config(state_dict, checkpoint_name, ckpt_type)
    # Legacy ('torch') loads skip the torch_dist/fsdp_dtensor branches that set this earlier.
    load_dp_rng_states = _checkpoint_has_per_dp_rng_states(
        checkpoint_config,
        default=True,
    )
    if external_optimizer:
        # Legacy checkpoints may first become available here. Honor the policy of
        # the actual checkpoint, even if this run will save with different flags.
        saved = _saved_checkpoint_policy(checkpoint_config, state_dict.get("args"))
        if not saved.save_optim:
            if resume_external and not release:
                print_rank_0(
                    "Checkpoint saved without optimizer state. Rebuilding external main weights."
                )
            load_optim = False
        elif resume_external and not release and ckpt_type == CheckpointType.LEGACY:
            external_dir = _validate_external_optimizer_resume(
                checkpoint_name,
                ckpt_type,
                *_legacy_external_parallel_sizes(
                    state_dict, (checkpoint_config or {}).get("model"), cfg
                ),
            )
    validate_glu_layout(state_dict, release)
    state_dict = prepare_glu_checkpoint_for_load(
        state_dict, cfg.model.transformer if cfg.model is not None else args
    )

    # Set checkpoint version.
    set_checkpoint_version(state_dict.get('checkpoint_version', 0))

    # Convert to regular torch tensor to DTensor.
    if ckpt_type == CheckpointType.LEGACY and load_format == 'torch_dcp':
        dtensor_state_dict = _to_dtensor(ddp_model, state_dict['model'])
        state_dict['model'] = dtensor_state_dict

    ckpt_train_state = None
    if ckpt_type == CheckpointType.LOCAL:
        from megatron.training.state import TrainState

        # Local checkpoints carry TrainState in their common payload, not a sidecar.
        # Older local checkpoints fall back to the legacy state_dict/args path below.
        if 'train_state_metadata' in state_dict:
            ckpt_train_state = TrainState()
            ckpt_train_state.load_state_dict(state_dict['train_state_metadata'])
    else:
        train_state_filename = get_checkpoint_train_state_filename(
            _checkpoint_dir(checkpoint_name, ckpt_type)
        )
        if file_exists(train_state_filename):
            ckpt_train_state = read_train_state(train_state_filename)

    # Set iteration.
    if finetune or release:
        iteration = 0
    elif ckpt_train_state is not None:
        iteration = ckpt_train_state.iteration
    else:  # fallback to reading from ckpt state_dict
        try:
            iteration = state_dict['iteration']
        except KeyError:
            try:  # Backward compatible with older checkpoints
                iteration = state_dict['total_iters']
            except KeyError:
                print_rank_0(
                    'A metadata file exists but unable to load iteration from checkpoint {}, exiting'.format(
                        checkpoint_name
                    )
                )
                sys.exit()

    if ckpt_train_state is not None:
        num_floating_point_operations_so_far = ckpt_train_state.num_floating_point_operations_so_far
    else:
        num_floating_point_operations_so_far = state_dict.get('num_floating_point_operations_so_far', 0)

    # Check arguments.
    if ('args' in state_dict or checkpoint_config) and not finetune:
        checkpoint_args = state_dict.get('args')
        # A GPT block is split into separate attention and MLP positions in
        # HybridModel, so num_layers intentionally differs even for an
        # architecture-preserving load. Keep every other resume-time argument
        # compatibility check.
        skip_args = {'num_layers'} if gpt_compat_layer_maps is not None else None
        check_checkpoint_args(
            checkpoint_args,
            skip_args=skip_args,
            checkpoint_config=checkpoint_config,
            check_training_state=restore_training_state,
            ckpt_format=load_format,
        )

    current_train_state = get_train_state()
    if restore_training_state and current_train_state is not None:
        # Iteration can be reset for release/finetune loads independently of saved counters.
        current_train_state.iteration = iteration
        current_train_state.num_floating_point_operations_so_far = num_floating_point_operations_so_far

        # Load samples trackers from checkpoint
        if not finetune:
            if ckpt_train_state is not None:
                current_train_state.consumed_train_samples = ckpt_train_state.consumed_train_samples
                current_train_state.skipped_train_samples = ckpt_train_state.skipped_train_samples
                current_train_state.consumed_valid_samples = ckpt_train_state.consumed_valid_samples
            elif 'args' in state_dict:
                # Legacy format with mutable train state tracked through args.
                current_train_state.consumed_train_samples = getattr(checkpoint_args, 'consumed_train_samples', 0)
                current_train_state.skipped_train_samples = getattr(checkpoint_args, 'skipped_train_samples', 0)
                current_train_state.consumed_valid_samples = getattr(checkpoint_args, 'consumed_valid_samples', 0)
            else:
                print_rank_0('could not find runtime training state in the checkpoint ...')

    # --override-ckpt-iteration: rewind the data loader to this iteration, operating on `args`
    # (not state_dict) so it also works on checkpoints with no saved `args` (release / HF). The
    # GBS-match check applies only when adopting this checkpoint's own args (not a finetune load).
    if restore_training_state and override_ckpt_iteration is not None:
        if 'args' in state_dict and not finetune:
            saved_train = checkpoint_config.get('train', {}) if checkpoint_config is not None else {}
            ckpt_global_batch_size = saved_train.get(
                'global_batch_size', getattr(state_dict['args'], 'global_batch_size', None)
            )
            if (
                ckpt_global_batch_size is not None
                and ckpt_global_batch_size != cfg.train.global_batch_size
            ):
                warn_rank_0(
                    '--override-ckpt-iteration recomputes consumed_train_samples = target_iter * '
                    f'current global_batch_size ({cfg.train.global_batch_size}), but this checkpoint '
                    f'was saved at global_batch_size {ckpt_global_batch_size}. If the target '
                    "iteration is in the checkpoint run's units, the data loader resumes from a "
                    'shifted sample offset.'
                )
        iteration = override_ckpt_iteration
        if current_train_state is not None:
            current_train_state.iteration = iteration
            current_train_state.consumed_train_samples = iteration * cfg.train.global_batch_size
            current_train_state.skipped_train_samples = 0
        print_rank_0(f'--override-ckpt-iteration: start at iteration {iteration} ')

    def load_model_state_dict(module, state_dict, strict: bool):
        """Helper function to load state dict with fallback for missing extra states."""
        # GTP native-FP8 weights: load_state_dict's copy_ re-quantizes into the FP8 param, which
        # TE's IsMXFP8Tensor check rejects for our subclass. Present the base FP8 class for it.
        from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

        if HAVE_GTP:
            from megatron.core.tensor_parallel.gtp_api import gtp_native_fp8_load_context

            load_ctx = lambda: gtp_native_fp8_load_context(module)
        else:
            from contextlib import nullcontext

            load_ctx = nullcontext
        try:
            with load_ctx():
                module.load_state_dict(state_dict, strict=strict)
        except Exception as e:
            if not strict:
                raise
            if strict:
                # Fallback support for backward compatibility breaking changes in TransformerEngine
                with load_ctx():
                    load_return = module.load_state_dict(state_dict, strict=False)
                print(f'load_return: {load_return}')

    # Megatron-FSDP DTensors are loaded into the model buffers in-place above.
    # Replaying the translated raw state dict through ``load_state_dict`` would
    # reapply HybridModel-local entries that were intentionally omitted (for
    # example fresh Mamba layers).
    gpt_fsdp_model_loaded_in_place = (
        ckpt_format == 'fsdp_dtensor' and gpt_compat_layer_maps is not None
    )

    # Model.
    if not skip_load_to_model_and_opt and not gpt_fsdp_model_loaded_in_place:
        if len(ddp_model) == 1:
            load_model_state_dict(ddp_model[0], state_dict['model'], strict)
        else:
            for i in range(len(ddp_model)):
                # If there is no corresponding model in the state_dict, it will be ignored.
                # It means that this is an empty stage.
                if 'model%d' % i not in state_dict:
                    continue
                load_model_state_dict(ddp_model[i], state_dict['model%d' % i], strict)
    # Fix up query/key/value matrix ordering if needed.
    checkpoint_version = get_checkpoint_version()
    print_rank_0(f' checkpoint version {checkpoint_version}')
    fix_query_key_value_ordering(model, checkpoint_version)

    # Optimizer.
    if (
        restore_training_state
        and not release
        and (not finetune or gpt_compat_load_optim)
        and load_optim
    ):
        try:
            # Load state dict.
            if (
                not skip_load_to_model_and_opt
                and optimizer is not None
                and not optimizer.is_stub_optimizer
            ):
                optimizer.load_state_dict(state_dict['optimizer'])

            # Load distributed optimizer's custom parameter state.
            # For distributed checkpoint it's already loaded in load_state_dict above
            is_torch_dist = ckpt_format == 'torch_dist'
            if (
                cfg.optimizer.use_distributed_optimizer
                and not is_torch_dist
                and ckpt_format not in ['torch_dcp', 'fsdp_dtensor']
                and _optimizer_has_internal_parameter_state(optimizer)
                and not skip_load_to_model_and_opt
            ):
                # NOTE: this re-resolves the iteration the base load selected.
                # This code should not be reached when reading from a non_persistent checkpoint
                assert not is_torch_dist
                selection = resolve_checkpoint_iteration(
                    load_dir, ckpt_step=_ckpt_step_for(load_dir, checkpoint)
                )
                iteration, release = selection.iteration, selection.release
                model_checkpoint_name = get_checkpoint_name(selection.root, iteration, release)
                optim_checkpoint_name = get_distributed_optimizer_checkpoint_name(
                    model_checkpoint_name
                )
                optimizer.load_parameter_state(
                    optim_checkpoint_name,
                    update_legacy_format=checkpoint.ckpt_convert_update_legacy_dist_opt_format,
                )

            if external_dir is not None and not optimizer.load_external_parameter_state(
                external_dir
            ):
                raise RuntimeError(
                    f"Failed to restore external optimizer parameter state at {external_dir!r}. "
                    "Pass --no-load-optim or --finetune to start with a fresh optimizer."
                )

            # Load scheduler unless --finetune requests a fresh iteration and LR schedule.
            if opt_param_scheduler is not None and not finetune:
                if 'lr_scheduler' in state_dict:  # backward compatbility
                    opt_param_scheduler.load_state_dict(state_dict['lr_scheduler'])
                else:
                    opt_param_scheduler.load_state_dict(state_dict['opt_param_scheduler'])

            # Optimizer state dict can overwrite per-group max_lr/min_lr values.
            # If scheduler override is requested, re-apply runtime lr bounds from
            # args so scheduler math does not stay pinned to checkpoint lr settings.
            if getattr(cfg.scheduler, "override_opt_param_scheduler", False):
                if (
                    optimizer is None
                    or getattr(optimizer, "is_stub_optimizer", False)
                    or opt_param_scheduler is None
                ):
                    print_rank_0(
                        " > WARNING: --override-opt-param-scheduler is set, but optimizer or "
                        "opt_param_scheduler is not available; skipping override of scheduler "
                        "and optimizer param_group max_lr/min_lr."
                    )
                else:
                    for param_group in optimizer.param_groups:
                        if param_group.get("is_decoupled_lr", False):
                            max_lr = getattr(cfg.optimizer, "decoupled_lr", None)
                            min_lr = getattr(cfg.optimizer, "decoupled_min_lr", None)
                        else:
                            max_lr = cfg.optimizer.lr
                            min_lr = cfg.optimizer.min_lr
                        if max_lr is not None:
                            param_group["max_lr"] = max_lr
                        if min_lr is not None:
                            param_group["min_lr"] = min_lr
                    # Synchronize scheduler num_steps with consumed_train_samples
                    # to ensure lr calculation is based on current training progress
                    if opt_param_scheduler.num_steps != current_train_state.consumed_train_samples:
                        print_rank_0(
                            f" > WARNING: scheduler num_steps ({opt_param_scheduler.num_steps}) "
                            f"differs from consumed_train_samples ({current_train_state.consumed_train_samples}). "
                            f"Resetting scheduler num_steps to match consumed_train_samples."
                        )
                        opt_param_scheduler.num_steps = current_train_state.consumed_train_samples
                    opt_param_scheduler.step(increment=0)
                    print_rank_0(
                        " > restored optimizer param_group max_lr/min_lr from runtime config "
                        "because --override-opt-param-scheduler is set"
                    )
        except KeyError as e:
            print_rank_0(
                'Unable to load optimizer from checkpoint {}. '
                'Specify --no-load-optim or --finetune to prevent '
                'attempting to load the optimizer state, '
                'exiting ...'.format(checkpoint_name)
            )
            raise e

        # Quantized weights are stored dequantized to BF16 with no block scales, so loading
        # them re-quantizes a value that has already been through one quantization round
        # trip, while a training step quantizes the main weights. Same quantizer, different
        # input, so for MXFP8 the block scales do not come back the same. Recover the compute
        # weights from the main weights in the optimizer state instead. Reaching here already
        # implies they were loaded: the enclosing block excludes --no-load-optim, --finetune
        # and release checkpoints, and the load above re-raises on failure.
        if (
            not skip_load_to_model_and_opt
            and optimizer is not None
            and not getattr(optimizer, 'is_stub_optimizer', False)
            and quantized_params
        ):
            optimizer.quantize_and_sync_model_params_from_main_params()
    else:
        if quantized_params:
            print_rank_0(
                'WARNING: quantized params were loaded without the optimizer main params, so '
                'they were re-quantized from the dequantized values in the checkpoint rather '
                'than re-derived from the main params. The block scales need not match the '
                'ones the saving job chose, so the weights are not guaranteed to be bit-wise '
                'identical to those saved. Load the optimizer state to avoid this.'
            )
        # CPU offload keeps separate optimizer copies of FP32 parameters as well,
        # so they must be refreshed from the loaded model even without fp16/bf16.
        # Inference config containers have no optimizer section.
        if (
            optimizer is not None
            and (
                cfg.model.transformer.fp16
                or cfg.model.transformer.bf16
                or getattr(getattr(cfg, 'optimizer', None), 'optimizer_cpu_offload', False)
                or external_optimizer
            )
            and not (external_optimizer and skip_load_to_model_and_opt)
        ):
            if checkpoint.load_main_params_from_ckpt:
                optimizer.reload_model_params(state_dict=state_dict)
            else:
                optimizer.reload_model_params()

    # rerun state
    if not ignore_rerun_state:
        try:
            if 'rerun_state_machine' in state_dict:
                get_rerun_state_machine().load_state_dict(state_dict['rerun_state_machine'])
        except Exception as e:
            print_rank_0(f'Unable to restore RerunMachine from checkpoint: {e}. Skipping.')

    # rng states.
    if not release and not finetune and load_rng and not ignore_rng_state:
        try:
            cuda_rng_tracker = tensor_parallel.get_cuda_rng_tracker()
            graph_safe_rng = tensor_parallel.is_graph_safe_cuda_rng_tracker(cuda_rng_tracker)
            if 'rng_state' in state_dict:
                if load_format == 'fsdp_dtensor':
                    # FSDP DTensor checkpoints store rng_state in a different format.
                    tp_rank = (
                        get_pg_rank(tp_group)
                        if tp_group is not None
                        else mpu.get_tensor_model_parallel_rank()
                    )
                    pp_rank = (
                        get_pg_rank(pp_group)
                        if pp_group is not None
                        else mpu.get_pipeline_model_parallel_rank()
                    )
                    if f'({pp_rank}, {tp_rank})' in state_dict['rng_state']:
                        rng_state_list = state_dict['rng_state'][f'({pp_rank}, {tp_rank})']
                    else:
                        print_rank_0('WARNING: RNG state not found for current TP/PP rank')
                        rng_state_list = next(iter(state_dict['rng_state'].values()))
                    rng_state = _select_rng_state(
                        rng_state_list, load_dp_rng_states, dp_cp_group, dp_group
                    )
                else:
                    rng_state_list = state_dict['rng_state']
                    rng_state = _select_rng_state(
                        rng_state_list, load_dp_rng_states, dp_cp_group, dp_group
                    )
                random.setstate(rng_state['random_rng_state'])
                np.random.set_state(rng_state['np_rng_state'])
                torch.set_rng_state(rng_state['torch_rng_state'])
                torch.cuda.set_rng_state(rng_state['cuda_rng_state'])
                # Check for empty states array
                if not rng_state['rng_tracker_states']:
                    raise KeyError
                rng_tracker_states = {
                    k: tensor_parallel.convert_cuda_rng_state(v, to_graphable=graph_safe_rng)
                    for k, v in rng_state['rng_tracker_states'].items()
                }
            else:  # backward compatability
                random.setstate(state_dict['random_rng_state'])
                np.random.set_state(state_dict['np_rng_state'])
                torch.set_rng_state(state_dict['torch_rng_state'])
                torch.cuda.set_rng_state(state_dict['cuda_rng_state'])
                # Check for empty states array
                if not state_dict['rng_tracker_states']:
                    raise KeyError
                rng_tracker_states = {
                    k: tensor_parallel.convert_cuda_rng_state(v, to_graphable=graph_safe_rng)
                    for k, v in state_dict['rng_tracker_states'].items()
                }
            cuda_rng_tracker.set_states(rng_tracker_states)
        except KeyError:
            print_rank_0(
                'Unable to load rng state from checkpoint {}. '
                'Specify --no-load-rng or --finetune to prevent '
                'attempting to load the rng state, '
                'exiting ...'.format(checkpoint_name)
            )
            sys.exit()

    # Some utilities want to load a checkpoint without distributed being initialized
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    _tp_r = get_pg_rank(tp_group) if tp_group is not None else mpu.get_tensor_model_parallel_rank()
    _tp_w = (
        get_pg_size(tp_group)
        if tp_group is not None
        else mpu.get_tensor_model_parallel_world_size()
    )
    _pp_r = (
        get_pg_rank(pp_group) if pp_group is not None else mpu.get_pipeline_model_parallel_rank()
    )
    _pp_w = (
        get_pg_size(pp_group)
        if pp_group is not None
        else mpu.get_pipeline_model_parallel_world_size()
    )
    _gtp_remat_r = mpu.get_gtp_weight_remat_rank()
    _gtp_remat_w = mpu.get_gtp_weight_remat_world_size()
    print_rank_0(
        f'  successfully loaded checkpoint from {load_dir} '
        f'[ t {_tp_r + 1}/{_tp_w}, '
        f'gtp_remat {_gtp_remat_r + 1}/{_gtp_remat_w}, '
        f'p {_pp_r + 1}/{_pp_w} ] '
        f'at iteration {iteration}'
    )

    torch.cuda.empty_cache()

    if iteration > 0:
        # Notify FT that a checkpoint was loaded.
        is_local_chkpt = ckpt_type == CheckpointType.LOCAL
        ft_integration.on_checkpoint_loaded(is_local_chkpt=is_local_chkpt)

    # Patch checkpoint as needed if required field is not found.
    if optimizer is not None:
        log_printed = False
        for param_group in optimizer.param_groups:
            if 'default_config' not in param_group:
                param_group['default_config'] = True
                if not log_printed:
                    print_rank_0(
                        ">>> Inserting 'default_config' field into optimizer.param_groups..."
                    )
                log_printed = True

    if has_nvidia_modelopt:
        print_distributed_quant_summary(model, msg='After loading checkpoint')

    return iteration, num_floating_point_operations_so_far


def _to_dtensor(wrapped_model, model_state_dict):
    device_mesh = wrapped_model[0].device_mesh

    new_model_sd = dict()
    for k, v in model_state_dict.items():
        # FP8 extra state cannot be converted to dtensor yet.
        if '_extra_state' in k:
            new_model_sd[k] = v
        else:
            new_model_sd[k] = torch.distributed.tensor.distribute_tensor(v, device_mesh)

    return new_model_sd


def _select_rng_state(
    rng_state_list: list[dict[str, Any]],
    per_dp_rank: bool,
    dp_cp_group: Optional[torch.distributed.ProcessGroup],
    dp_group: Optional[torch.distributed.ProcessGroup] = None,
) -> dict[str, Any]:
    """Select the RNG state matching the saved checkpoint layout.

    ``dp_cp_group`` must be the group ``get_rng_state`` gathers over (the DP x CP group,
    gtp_remat-inclusive when GTP is active), so the index follows the gather order.

    Checkpoints saved before the gather moved to DP x CP hold a list gathered over DP only. The
    two lengths differ exactly when CP (or GTP) widens the group, so a list whose length is not
    the DP x CP size is the old layout and is indexed by the plain DP rank.
    """
    if not per_dp_rank or len(rng_state_list) == 1:
        return rng_state_list[0]
    if dp_cp_group is None:
        dp_cp_group = mpu.get_data_parallel_group(with_context_parallel=True)
    if len(rng_state_list) == get_pg_size(dp_cp_group):
        return rng_state_list[get_pg_rank(dp_cp_group)]
    if dp_group is None:
        dp_group = mpu.get_data_parallel_group()
    return rng_state_list[get_pg_rank(dp_group)]


def _fsdp_rng_state_load_template(
    rng_state: dict[str, list[dict[str, Any]]], state_dict_metadata: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    """Resize the FSDP-DTensor RNG load template to the list length stored in the checkpoint.

    DCP flattens the list of RNG dicts into indexed keys (``rng_state.(pp, tp).<i>.<name>``), so
    the template must request exactly the saved entries, whatever the active save policy is.
    The entry count comes from the DCP metadata; which entry a rank uses is decided afterwards by
    ``_select_rng_state`` (DP x CP order, or DP order for old DP-only lists). Without stored RNG
    keys the template is returned unchanged.
    """
    ((key, local_list),) = rng_state.items()
    prefix = 'rng_state.'
    counts: dict[str, int] = {}
    for name in state_dict_metadata:
        if not name.startswith(prefix):
            continue
        stored_key, _, rest = name[len(prefix) :].partition('.')
        index = rest.partition('.')[0]
        if index.isdigit():
            counts[stored_key] = max(counts.get(stored_key, 0), int(index) + 1)
    if not counts:
        return rng_state
    if key not in counts:
        key = next(iter(counts))
    # Entries only supply tensor shapes/dtypes, but DCP loads in place: each slot needs its own
    # dict and tensor storage or later entries overwrite earlier ones.
    return {key: [copy.deepcopy(local_list[0]) for _ in range(counts[key])]}


def _dcp_rng_state_load_template(
    rng_state: list[dict[str, Any]], state_dict_metadata: dict[str, Any]
) -> list[dict[str, Any]]:
    """Resize the torch_dcp RNG load template to the list length stored in the checkpoint.

    DCP flattens the list into ``rng_state.<i>.<name>`` keys, so requesting more entries than
    were saved fails. Without stored RNG keys the template is returned unchanged.
    """
    prefix = 'rng_state.'
    count = 0
    for name in state_dict_metadata:
        if name.startswith(prefix):
            index = name[len(prefix) :].partition('.')[0]
            if index.isdigit():
                count = max(count, int(index) + 1)
    if count == 0:
        return rng_state
    # DCP loads in place: each slot needs independent storage.
    return [copy.deepcopy(rng_state[0]) for _ in range(count)]


def _checkpoint_has_per_dp_rng_states(run_config: Optional[dict[str, Any]], default: bool = False) -> bool:
    """Return whether a checkpoint stores one RNG state per DP/CP rank.

    ``run_config`` is the run config saved with the checkpoint (None for checkpoints written
    before it was saved, in which case ``default`` is returned). Callers pass ``default=True``
    there: the active run's save flags say nothing about an older checkpoint, and
    ``_select_rng_state`` reads a singleton list as a single shared state either way.
    """
    if run_config is None:
        return bool(default)
    return bool(
        (run_config.get("checkpoint") or {}).get("save_rng_state_per_dp_rank", False)
        or (run_config.get("rng") or {}).get("data_parallel_random_init", False)
    )


def _align_rng_state_sharded_metadata(rng_state: ShardedObject, checkpoint_name: str) -> ShardedObject | None:
    """Align RNG load metadata with the layout stored in a torch-dist checkpoint.

    Newer MCore checkpoints shard RNG state across PP, TP, and DP/CP, while
    older checkpoints encode DP as a replica ID. Keep the generated metadata
    when its exact key exists; otherwise adopt a unique stored layout whose
    PP/TP prefix matches this rank. Return ``None`` for new DP/CP ranks or when
    shrinking the DP/CP world. A smaller world cannot request every saved RNG
    shard required by checkpoint access validation; keep fresh RNG in that case.
    """
    checkpoint_path: str | Path
    if MultiStorageClientFeature.is_enabled():
        checkpoint_path = checkpoint_name
        has_metadata = file_exists(join_paths(checkpoint_name, ".metadata"))
    else:
        checkpoint_path = Path(checkpoint_name)
        has_metadata = (checkpoint_path / ".metadata").is_file()
    if not has_metadata:
        return rng_state

    sharded_metadata = TorchDistLoadShardedStrategy().load_sharded_metadata(checkpoint_path)
    return _match_rng_state_metadata(rng_state, sharded_metadata)


def _match_rng_state_metadata(
    rng_state: ShardedObject, sharded_metadata: dict[str, ShardedObject]
) -> ShardedObject | None:
    """Match current or legacy RNG coordinates without substituting another data rank."""
    if rng_state.unique_key in sharded_metadata:
        return rng_state
    dp_rank = rng_state.global_offset[2] if len(rng_state.global_offset) == 3 else rng_state.replica_id
    candidates = [
        metadata
        for metadata in sharded_metadata.values()
        if isinstance(metadata, ShardedObject)
        and metadata.key == rng_state.key
        and metadata.global_offset[:2] == rng_state.global_offset[:2]
        and metadata.replica_id == 0
        and len(metadata.global_offset) in (2, 3)
    ]
    if len(rng_state.global_shape) == 3 and any(
        len(metadata.global_shape) == 3 and metadata.global_shape[2] > rng_state.global_shape[2]
        for metadata in candidates
    ):
        return None
    matches = [
        metadata for metadata in candidates if len(metadata.global_offset) == 2 or metadata.global_offset[2] == dp_rank
    ]
    if len(matches) != 1:
        if candidates and all(
            len(metadata.global_shape) == 3 and dp_rank >= metadata.global_shape[2] for metadata in candidates
        ):
            return None
        return rng_state
    stored = matches[0]
    return replace(
        rng_state,
        global_shape=stored.global_shape,
        global_offset=stored.global_offset,
        replica_id=dp_rank if len(stored.global_offset) == 2 else 0,
    )


def _is_adapter_load(
    adapter_key_filter: Optional[Callable[[str], bool]],
    loading_pretrained_checkpoint: bool,
) -> bool:
    """Whether this load reads an adapter-only checkpoint after loading the base.

    Weights-only loads (including fully frozen runs) still need adapter filtering;
    finetune controls training-state restoration, not which model weights were saved.
    """
    return adapter_key_filter is not None and not loading_pretrained_checkpoint


def apply_peft_adapter_filter_to_state_dict(
    state_dict: dict[str, Any], key_filter: Callable[[str], bool]
) -> dict[str, Any]:
    """Keep adapter parameters and persistent training buffers in model sections.

    Takes a complete state dict (from ``generate_state_dict``) and filters its model sections
    to the keys selected by ``key_filter`` for adapter-only checkpoint saving and loading.
    Persistent MoE router balancing buffers are always kept: MCore updates these during
    training even when every router parameter is frozen. The caller also selects
    any FP8 extra state needed for resume; it must distinguish real quantizer history
    from dummy Core-linear entries whose expert replicas can collide.

    Args:
        state_dict: Complete state dict from generate_state_dict().
        key_filter: Predicate over a model state-dict key; True selects the key as an adapter
            parameter.

    Returns:
        State dict whose model sections hold adapter parameters and router balancing buffers;
        all non-model sections (optimizer, iteration, checkpoint_version, ...) are unchanged.
    """
    router_buffer_keys = tuple(
        f"router.{name}"
        for name in (
            "expert_bias",
            "qb_beta",
            "qb_bin_bounds",
            "logit_expert_bias",
            "logit_qb_bin_bounds",
        )
    )
    router_buffer_suffixes = tuple(f".{key}" for key in router_buffer_keys)
    return {
        checkpoint_section_key: (
            {
                parameter_name: parameter_value
                for parameter_name, parameter_value in checkpoint_section_value.items()
                if (
                    key_filter(parameter_name)
                    or parameter_name in router_buffer_keys
                    or parameter_name.endswith(router_buffer_suffixes)
                )
            }
            if _is_model_section(checkpoint_section_key)
            else checkpoint_section_value
        )
        for checkpoint_section_key, checkpoint_section_value in state_dict.items()
    }


def _is_model_section(section_key: str) -> bool:
    """Check if a checkpoint section contains model parameters.

    Model sections are named:
    - "model" (single model)
    - "model0", "model1", etc. (pipeline parallel models)

    Non-model sections include: "optimizer", "iteration", "checkpoint_version", etc.
    """
    is_single_model = section_key == "model"
    is_pipeline_model = (
        section_key.startswith("model")
        and section_key != "model"
        and section_key[5:].isdigit()  # to match virtual pipeline state dict handling
    )
    return is_single_model or is_pipeline_model
