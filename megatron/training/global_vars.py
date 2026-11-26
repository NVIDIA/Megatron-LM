# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Megatron global variables."""

import copy
import os
import re
import signal
import sys
from argparse import Namespace
from datetime import timedelta

import torch

from megatron.core import Timers
from megatron.core._rank_utils import safe_get_rank, safe_get_world_size
from megatron.core.config import set_experimental_flag
from megatron.core.energy_monitor import EnergyMonitor
from megatron.core.jit import disable_jit_fuser
from megatron.core.num_microbatches_calculator import (
    init_num_microbatches_calculator,
    unset_num_microbatches_calculator,
)
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.dist_signal_handler import DistributedSignalHandler
from megatron.training.state import TrainState

_GLOBAL_ARGS = None
_GLOBAL_ROOT_CONFIG_CONTAINER = None
_GLOBAL_TRAIN_STATE = None
_GLOBAL_TOKENIZER = None
_GLOBAL_CONTAINER_TOKENIZERS = []
_GLOBAL_TENSORBOARD_WRITER = None
_GLOBAL_WANDB_WRITER = None
_GLOBAL_ONE_LOGGER = None
_GLOBAL_ADLR_AUTORESUME = None
_GLOBAL_TIMERS = None
_GLOBAL_ENERGY_MONITOR = None
_GLOBAL_SIGNAL_HANDLER = None
_GLOBAL_TELEMETRY_HANDLE = None

def get_args() -> Namespace | None:
    """Return CLI arguments, or None for config-only runs without registered arguments."""
    return _GLOBAL_ARGS


def get_run_config():
    """Return the run config: the root container's training member, else its inference member."""
    return get_root_config_container().run_config


def get_root_config_container():
    """Return the run's root container; every entry point registers one."""
    _ensure_var_is_initialized(_GLOBAL_ROOT_CONFIG_CONTAINER, 'run config')
    return _GLOBAL_ROOT_CONFIG_CONTAINER


def get_distillation_config():
    """Return the run's ModelOpt distillation section, or None for a run without it."""
    algorithm = get_root_config_container().algorithm
    return None if algorithm is None else algorithm.distillation


def get_offline_distillation_config():
    """Return the run's offline distillation section, or None for a run without it."""
    algorithm = get_root_config_container().algorithm
    return None if algorithm is None else algorithm.offline_distillation


def is_run_config_initialized() -> bool:
    """Whether argument adapters have a run-owned config available yet."""
    return _GLOBAL_ROOT_CONFIG_CONTAINER is not None


def get_train_state():
    """Return the mutable state for the current training run.

    Returns ``None`` if ``set_global_variables`` was never called (e.g. tests that
    build args via ``parse_args`` and invoke ``save_checkpoint`` directly without
    going through full Megatron initialization). Checkpointing skips saving the
    train state in that case; training code always has one.
    """
    return _GLOBAL_TRAIN_STATE


def get_tokenizer():
    """Return tokenizer."""
    _ensure_var_is_initialized(_GLOBAL_TOKENIZER, 'tokenizer')
    return _GLOBAL_TOKENIZER


def get_container_tokenizer(cfg):
    """Return the tokenizer a container's section describes: the run's when the sections match,
    else one built from the container's own section."""
    if cfg.tokenizer.same_tokenizer(get_run_config().tokenizer):
        return get_tokenizer()
    for section, tokenizer in _GLOBAL_CONTAINER_TOKENIZERS:
        if cfg.tokenizer.same_tokenizer(section):
            return tokenizer
    from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer

    tokenizer = build_tokenizer(cfg.tokenizer)
    _GLOBAL_CONTAINER_TOKENIZERS.append((copy.copy(cfg.tokenizer), tokenizer))
    return tokenizer


def get_tensorboard_writer():
    """Return tensorboard writer. It can be None so no need
    to check if it is initialized."""
    return _GLOBAL_TENSORBOARD_WRITER


def get_wandb_writer():
    """Return tensorboard writer. It can be None so no need
    to check if it is initialized."""
    return _GLOBAL_WANDB_WRITER


def get_one_logger():
    """Return one logger. It can be None so no need
    to check if it is initialized."""
    return _GLOBAL_ONE_LOGGER

def get_adlr_autoresume():
    """ADLR autoresume object. It can be None so no need
    to check if it is initialized."""
    return _GLOBAL_ADLR_AUTORESUME


def get_timers():
    """Return timers."""
    _ensure_var_is_initialized(_GLOBAL_TIMERS, 'timers')
    return _GLOBAL_TIMERS

def get_energy_monitor():
    """Return energy monitor."""
    _ensure_var_is_initialized(_GLOBAL_ENERGY_MONITOR, 'energy monitor')
    return _GLOBAL_ENERGY_MONITOR

def get_signal_handler():
    _ensure_var_is_initialized(_GLOBAL_SIGNAL_HANDLER, 'signal handler')
    return _GLOBAL_SIGNAL_HANDLER


def get_telemetry():
    """Return the telemetry handle. It can be None so no need to check if initialized."""
    return _GLOBAL_TELEMETRY_HANDLE


def _set_signal_handler(exit_signal):

    global _GLOBAL_SIGNAL_HANDLER
    _ensure_var_is_not_initialized(_GLOBAL_SIGNAL_HANDLER, 'signal handler')
    _GLOBAL_SIGNAL_HANDLER = DistributedSignalHandler(exit_signal).__enter__()


def _graceful_shutdown(signum, frame):
    """
    Signal handler for user-initiated termination (SIGINT / SIGTERM).

    This handler attempts a best-effort graceful shutdown:
      - Logs a single termination message from rank 0
      - Synchronizes all ranks (barrier)
      - Flushes and shuts down telemetry
      - Destroys the distributed process group
      - Exits the process cleanly
    """
    from megatron.training.utils import print_rank_0
    print_rank_0("\nTermination requested. Performing orderly shutdown.")

    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            # synchronize all ranks before exiting
            try:
                # avoid deadlock if ranks don't all reach here
                torch.distributed.barrier()
            except Exception:
                pass

            torch.distributed.destroy_process_group()
    except Exception:
        pass

    # Without this, any spans/metrics still sitting in the BatchSpanProcessor's
    # queue (which only flushes on a timer or on shutdown(), never automatically
    # on process exit) are silently dropped -- including the just-closed
    # top-level job span on this exit path. sys.exit() below unwinds the call
    # stack via SystemExit, so any span opened with `with managed_span(...)`/
    # `@trace_fn` still gets its __exit__ run and end_time set correctly; this
    # call is what makes sure that data actually reaches the exporter.
    try:
        _otel_handle = get_telemetry()
        if _otel_handle is not None:
            _otel_handle.shutdown()
    except Exception:
        pass

    sys.exit(0)


def set_global_variables(args, cfg_container, build_tokenizer=True):
    """Register caller-provided args/config and construct their runtime services.

    `cfg_container` is the run config, or the run's root container.
    """

    from megatron.training.config import PretrainConfigContainer, RootConfigContainer

    assert args is not None
    assert cfg_container is not None

    _ensure_var_is_not_initialized(_GLOBAL_ARGS, 'args')
    root = RootConfigContainer.wrap(cfg_container)
    training = isinstance(root.run_config, PretrainConfigContainer)
    root.validate()
    set_root_config_container(root)
    set_args(args)
    # Every container is finalized here: the checkpoint derivations apply to inference containers
    # too, and the checkpoint converters bootstrap through this function without reaching
    # initialize_megatron. Finalizing constructs no runtime service.
    root.finalize()
    initialize_runtime_services(
        args,
        build_tokenizer=build_tokenizer,
        training=training,
    )
    if not training:
        # Legacy checkpoint converters preserve progress without training services.
        _set_train_state()


def initialize_runtime_services(
    args: Namespace | None = None, *, build_tokenizer: bool = True, training: bool = False
) -> None:
    """Build services from finalized config; normally called by initialize_megatron."""
    from megatron.training.argument_utils import resolve_tokenizer_vocab_size

    cfg = get_run_config()
    if build_tokenizer:
        _build_tokenizer(cfg, args)
    # Tokenizer-free bootstrap may discover the model family and rebuild the
    # tokenizer later. Bind known sizes now; otherwise defer until that rebuild.
    if build_tokenizer or cfg.tokenizer.padded_vocab_size is not None:
        # Every container of the run that carries a model.
        root = get_root_config_container()
        if root.training is not None:
            resolve_tokenizer_vocab_size(root.training)
        if root.inference is cfg:
            resolve_tokenizer_vocab_size(root.inference)
        elif root.inference is not None:
            _resolve_deployment_vocab_size(root.training, root.inference, build_tokenizer)
    _bind_dataset_tokenizer(cfg)
    _set_wandb_writer(args)
    _set_telemetry(args, include_training=training)

    if getattr(args, 'enable_experimental', False):
        set_experimental_flag(True)

    if cfg.dist.disable_jit_fuser:
        disable_jit_fuser()

    if training:
        initialize_training_runtime_services(args)


def _resolve_deployment_vocab_size(training, deployment, build_tokenizer: bool) -> None:
    """Bind the vocabulary of an inference deployment that sits beside training."""
    from megatron.training.argument_utils import resolve_tokenizer_vocab_size
    from megatron.training.vocab_utils import model_vocab_size, resolve_padded_vocab_size

    model = deployment.model
    if deployment.checkpoint.load is None:
        # It serves the training weights, so it takes the training model's vocabulary, whatever
        # its own layout would pad to.
        deployment.tokenizer.padded_vocab_size = training.tokenizer.padded_vocab_size
        if model is not None and model is not training.model and hasattr(model, "vocab_size"):
            model.vocab_size = model_vocab_size(
                training.model.vocab_size,
                should_pad_vocab=training.model.should_pad_vocab,
                make_vocab_size_divisible_by=training.model.make_vocab_size_divisible_by,
                tensor_model_parallel_size=training.model.transformer.tensor_model_parallel_size,
            )
            model.should_pad_vocab = False
        return
    # Its own weights: its own tokenizer section, padded for its own model.
    if build_tokenizer and model is not None:
        resolve_padded_vocab_size(
            deployment.tokenizer,
            get_container_tokenizer(deployment),
            model.make_vocab_size_divisible_by,
            model.transformer.tensor_model_parallel_size,
        )
    resolve_tokenizer_vocab_size(deployment)


def initialize_training_runtime_services(args: Namespace | None = None) -> None:
    """Initialize training-only services after the shared runtime services."""
    cfg = get_run_config()
    if cfg.train.step_batch_size_schedule is not None:
        # Imported here, as elsewhere in this module: megatron.training.utils imports back
        # into megatron.training, which imports this module.
        from megatron.training.utils import print_rank_0
        print_rank_0(f'> using step batch size schedule: {cfg.train.step_batch_size_schedule}')

    init_num_microbatches_calculator(
        rank=safe_get_rank(),
        rampup_batch_size=cfg.train.rampup_batch_size,
        global_batch_size=cfg.train.global_batch_size,
        micro_batch_size=cfg.train.micro_batch_size,
        # Independent sequences, including when CP and weight sharding share ranks.
        data_parallel_size=cfg.get_batch_parallel_size(),
        decrease_batch_size_if_needed=cfg.train.decrease_batch_size_if_needed,
        step_batch_size_schedule=cfg.train.step_batch_size_schedule,
        seq_length=get_training_data_sequence_length(cfg),
    )
    _set_tensorboard_writer(args)
    _set_one_logger(args)
    _set_adlr_autoresume()
    _set_timers(args)
    _set_energy_monitor(args)
    _set_train_state()

    if cfg.train.exit_signal_handler:
        _set_signal_handler(cfg.train.exit_signal)

    if cfg.train.exit_signal_handler_for_training:
        signal.signal(signal.SIGINT, _graceful_shutdown)
        signal.signal(signal.SIGTERM, _graceful_shutdown)


def _reset_checkpoint_manager():
    """Drop the cached checkpoint manager.

    The manager is cached per run; a second run reusing the same CheckpointConfig object (for
    example an in-process restart) must not get back a manager, and its backend, that the first run
    already shut down. Shared by every teardown path.
    """
    from megatron.training.checkpoint_manager import set_checkpoint_manager

    set_checkpoint_manager(None)


def unset_global_variables():
    """Unset global vars.

    Useful for multiple runs. See `tests/unit_tests/ckpt_converter/test_ckpt_converter.py` for an example.
    """

    global _GLOBAL_ARGS
    global _GLOBAL_ROOT_CONFIG_CONTAINER
    global _GLOBAL_TRAIN_STATE
    global _GLOBAL_NUM_MICROBATCHES_CALCULATOR
    global _GLOBAL_TOKENIZER
    global _GLOBAL_TENSORBOARD_WRITER
    global _GLOBAL_WANDB_WRITER
    global _GLOBAL_ONE_LOGGER
    global _GLOBAL_ADLR_AUTORESUME
    global _GLOBAL_TIMERS
    global _GLOBAL_ENERGY_MONITOR
    global _GLOBAL_SIGNAL_HANDLER
    global _GLOBAL_TELEMETRY_HANDLE

    _GLOBAL_ARGS = None
    _GLOBAL_ROOT_CONFIG_CONTAINER = None
    _GLOBAL_TRAIN_STATE = None
    _GLOBAL_NUM_MICROBATCHES_CALCULATOR = None
    _GLOBAL_TOKENIZER = None
    _GLOBAL_CONTAINER_TOKENIZERS.clear()
    _GLOBAL_TENSORBOARD_WRITER = None
    _GLOBAL_WANDB_WRITER = None
    _GLOBAL_ONE_LOGGER = None
    _GLOBAL_ADLR_AUTORESUME = None
    _GLOBAL_TIMERS = None
    _GLOBAL_ENERGY_MONITOR = None
    _GLOBAL_SIGNAL_HANDLER = None
    _GLOBAL_TELEMETRY_HANDLE = None

    unset_num_microbatches_calculator()

    _reset_checkpoint_manager()


def set_args(args):
    global _GLOBAL_ARGS
    _GLOBAL_ARGS = args


def set_run_config(cfg_container):
    """Register a run by its root container, or by its run config wrapped in one."""
    from megatron.training.config import RootConfigContainer

    set_root_config_container(RootConfigContainer.wrap(cfg_container))


def set_root_config_container(root):
    """Register the run's root container."""
    global _GLOBAL_ROOT_CONFIG_CONTAINER
    _ensure_var_is_not_initialized(_GLOBAL_ROOT_CONFIG_CONTAINER, 'run config')
    _GLOBAL_ROOT_CONFIG_CONTAINER = root


def unset_root_config_container():
    """Forget the run's root container."""
    global _GLOBAL_ROOT_CONFIG_CONTAINER
    _GLOBAL_ROOT_CONFIG_CONTAINER = None


def _set_train_state():
    """Create the train state for the current training run."""
    global _GLOBAL_TRAIN_STATE
    _ensure_var_is_not_initialized(_GLOBAL_TRAIN_STATE, 'train state')
    _GLOBAL_TRAIN_STATE = TrainState()


def _build_tokenizer(cfg, args):
    """Initialize tokenizer."""
    from megatron.training.vocab_utils import build_tokenizer_and_pad_vocab_size

    global _GLOBAL_TOKENIZER
    _ensure_var_is_not_initialized(_GLOBAL_TOKENIZER, 'tokenizer')

    if cfg.model is not None:
        make_vocab_size_divisible_by = cfg.model.make_vocab_size_divisible_by
        tp_size = cfg.model.transformer.tensor_model_parallel_size
    else:
        make_vocab_size_divisible_by = args.make_vocab_size_divisible_by
        tp_size = args.tensor_model_parallel_size

    _GLOBAL_TOKENIZER = build_tokenizer_and_pad_vocab_size(cfg.tokenizer, make_vocab_size_divisible_by, tp_size)
    # Resolve the declared model field once, before any args-to-config conversion.
    # The tokenizer includes added tokens; padded_vocab_size also includes TP padding.
    if (
        getattr(args, 'moe_num_hash_layers', 0) > 0
        and getattr(args, 'hash_moe_vocab_size', None) is None
    ):
        args.hash_moe_vocab_size = _GLOBAL_TOKENIZER.vocab_size
        if getattr(args, 'yaml_cfg', None) is not None:
            args.language_model.hash_moe_vocab_size = args.hash_moe_vocab_size
    return _GLOBAL_TOKENIZER


def rebuild_tokenizer(cfg, args):
    global _GLOBAL_TOKENIZER
    _GLOBAL_TOKENIZER = None
    return _build_tokenizer(cfg, args)


def _bind_dataset_tokenizer(cfg) -> None:
    """Bind the run's tokenizer to ``cfg.data.dataset`` (Megatron Core's ``validate()`` runs then).

    Only GPT entry points carry a dataset there, and nothing happens without a tokenizer
    (``build_tokenizer=False``: the provider then reports the unbound config). The container must
    be finalized first, as ``initialize_megatron`` and ``set_global_variables`` do (the fields other
    sections own are written then). ``DataConfig.bind_tokenizer`` decides the rest: a config bound
    earlier to this tokenizer is left as is, one bound to another tokenizer is an error.
    """
    data = getattr(cfg, "data", None)
    if getattr(data, "dataset", None) is None or _GLOBAL_TOKENIZER is None:
        return
    if not getattr(cfg, "_finalized", False):
        raise RuntimeError(
            "cfg.data.dataset cannot bind the tokenizer before the container is finalized: call "
            "cfg.finalize() before initialize_runtime_services(), as initialize_megatron() and "
            "set_global_variables() do."
        )
    data.bind_tokenizer(_GLOBAL_TOKENIZER)


def _set_tensorboard_writer(args):
    """Set tensorboard writer."""
    cfg = get_run_config()
    global _GLOBAL_TENSORBOARD_WRITER
    _ensure_var_is_not_initialized(_GLOBAL_TENSORBOARD_WRITER,
                                   'tensorboard writer')

    if cfg.logger.tensorboard_dir and safe_get_rank() == (safe_get_world_size() - 1):
        try:
            from torch.utils.tensorboard import SummaryWriter
            print('> setting tensorboard ...')
            _GLOBAL_TENSORBOARD_WRITER = SummaryWriter(
                log_dir=cfg.logger.tensorboard_dir,
                max_queue=cfg.logger.tensorboard_queue_size)
        except ModuleNotFoundError:
            print('WARNING: TensorBoard writing requested but is not '
                  'available (are you using PyTorch 1.1.0 or later?), '
                  'no TensorBoard logs will be written.', flush=True)


def _wandb_run_id(exp_name: str) -> str:
    """A wandb run id derived from the experiment name.

    The id is part of the run URL, so wandb rejects the characters that would be
    ambiguous there. Experiment names are often paths, so substitute rather than fail;
    the unmodified name is still what gets displayed.
    """
    return re.sub(r"[/\\#?%:]", "-", exp_name)


def _set_wandb_writer(args):
    cfg = get_run_config()
    global _GLOBAL_WANDB_WRITER
    _ensure_var_is_not_initialized(_GLOBAL_WANDB_WRITER,
                                   'wandb writer')
    if cfg.logger.wandb_project and safe_get_rank() == (safe_get_world_size() - 1):
        if cfg.logger.wandb_exp_name == '':
            raise ValueError("Please specify the wandb experiment name!")

        import wandb
        if cfg.logger.wandb_save_dir:
            save_dir = cfg.logger.wandb_save_dir
        else:
            # Defaults to the save dir.
            save_dir = os.path.join(cfg.checkpoint.save, 'wandb')
        # Private attributes are runtime state rather than configuration and can be large; keep
        # them out of the wandb config. Copy so the kitchen contents added below stay off args.
        wandb_config = (
            {k: v for k, v in vars(args).items() if not k.startswith('_')}
            if args is not None else cfg.to_dict()
        )
        if 'kitchen_config_file' in wandb_config and wandb_config['kitchen_config_file'] is not None:
            # Log the contents of the config for discovery of what the quantization
            # settings were.
            with open(wandb_config['kitchen_config_file'], "r") as f:
                wandb_config['kitchen_config_file_contents'] = f.read()
        # wandb.init() creates a new run unless it is given an id to resume, and this
        # runs on every process start. A long job restarts many times -- a requeue, a
        # node failure, an in-job restarter -- and each restart would otherwise open a
        # fresh run, scattering one training run across many and leaving every chart
        # covering only the stretch between two failures. Deriving a stable id from the
        # experiment name and resuming it keeps them a single timeline. An unnamed run has
        # nothing stable to derive an id from, so wandb assigns one as before.
        run_id = cfg.logger.wandb_run_id or (
            _wandb_run_id(cfg.logger.wandb_exp_name) if cfg.logger.wandb_exp_name else None
        )
        wandb_kwargs = {
            'dir': save_dir,
            "id": run_id,
            'name': cfg.logger.wandb_exp_name,
            'project': cfg.logger.wandb_project,
            'config': wandb_config,
            "resume": "allow"}
        if cfg.logger.wandb_entity:
            wandb_kwargs['entity'] = cfg.logger.wandb_entity
        os.makedirs(wandb_kwargs['dir'], exist_ok=True)
        wandb.init(**wandb_kwargs)
        _GLOBAL_WANDB_WRITER = wandb


def _set_one_logger(args):
    cfg = get_run_config()
    global _GLOBAL_ONE_LOGGER
    _ensure_var_is_not_initialized(_GLOBAL_ONE_LOGGER, 'one logger')

    if cfg.logger.enable_one_logger and safe_get_rank() == (safe_get_world_size() - 1):
        if cfg.logger.one_logger_async or cfg.logger.wandb_project:
            one_logger_async = True
        else:
            one_logger_async = False
        try:
            from one_logger import OneLogger
            config = {
               'project': cfg.logger.one_logger_project,
               'name': cfg.logger.one_logger_run_name,
               'async': one_logger_async,
            }
            one_logger = OneLogger(config=config)
            _GLOBAL_ONE_LOGGER = one_logger
        except Exception:
            print('WARNING: one_logger package is required to enable e2e metrics '
                  'tracking. please go to '
                  'https://confluence.nvidia.com/display/MLWFO/Package+Repositories'
                  ' for details to install it')

def _set_adlr_autoresume():
    """Initialize ADLR autoresume."""
    global _GLOBAL_ADLR_AUTORESUME
    _ensure_var_is_not_initialized(_GLOBAL_ADLR_AUTORESUME, 'adlr autoresume')

    cfg = get_run_config()
    if cfg.fault_tolerance.adlr_autoresume:
        from megatron.training.utils import print_rank_0
        print_rank_0('enabling autoresume ...')
        sys.path.append(os.environ.get('SUBMIT_SCRIPTS', '.'))
        try:
            from userlib.auto_resume import AutoResume
        except ImportError:
            print_rank_0('ADLR autoresume is not available, exiting ...')
            sys.exit()

        _GLOBAL_ADLR_AUTORESUME = AutoResume


def _set_timers(args):
    """Initialize timers."""
    cfg = get_run_config()
    global _GLOBAL_TIMERS
    _ensure_var_is_not_initialized(_GLOBAL_TIMERS, 'timers')
    _GLOBAL_TIMERS = Timers(cfg.logger.timing_log_level, cfg.logger.timing_log_option)

def _set_energy_monitor(args):
    """Initialize energy monitor."""
    global _GLOBAL_ENERGY_MONITOR
    _ensure_var_is_not_initialized(_GLOBAL_ENERGY_MONITOR, 'energy monitor')
    _GLOBAL_ENERGY_MONITOR = EnergyMonitor()


def _ensure_var_is_initialized(var, name):
    """Make sure the input variable is not None."""
    assert var is not None, '{} is not initialized.'.format(name)


def _ensure_var_is_not_initialized(var, name):
    """Make sure the input variable is not None."""
    assert var is None, '{} is already initialized.'.format(name)

def _detect_gpu_identity(local_rank):
    """Best-effort physical GPU identity for this rank: index/name/UUID/serial/PCI.

    The caller passes the selected CUDA index in ``local_rank``: normally the
    local rank, or zero under external GPU mapping. This runs before device
    selection in ``_initialize_distributed``, so ``torch.cuda.current_device()``
    would still read the default device. The supplied index is resolved against
    ``CUDA_VISIBLE_DEVICES`` the same way ``set_device`` will later resolve it,
    so the reported index matches reality. Returns {} on any failure (no NVML,
    no visible GPU, MIG/UUID-style CUDA_VISIBLE_DEVICES entries we can't map
    positionally, etc.) -- this is best-effort metadata, never load-bearing.
    """
    cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if cuda_visible:
        visible_list = cuda_visible.split(',')
        if local_rank >= len(visible_list):
            return {}
        try:
            physical_index = int(visible_list[local_rank])
        except ValueError:
            return {}
    else:
        physical_index = local_rank

    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(physical_index)
            attrs = {
                'dl.gpu.index': physical_index,
                'dl.gpu.name': pynvml.nvmlDeviceGetName(handle),
                'dl.gpu.uuid': pynvml.nvmlDeviceGetUUID(handle),
            }
            try:
                attrs['dl.gpu.serial'] = pynvml.nvmlDeviceGetSerial(handle)
            except Exception:
                pass  # not supported on most modern datacenter GPUs.
            try:
                attrs['dl.gpu.pci_bus_id'] = pynvml.nvmlDeviceGetPciInfo(handle).busId
            except Exception:
                pass
            return {
                k: (v.decode() if isinstance(v, bytes) else v) for k, v in attrs.items()
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return {}


def build_telemetry_resource_attrs(args, *, include_training: bool = True):
    """Build the OTel resource-attribute dict from training config."""
    # Attach training config as resource attributes so they appear as
    # Process tags in Jaeger, making it easy to identify and compare runs.
    cfg = get_run_config()
    resource_attrs = {'dl.local_rank': cfg.dist.local_rank}
    resource_attrs['megatron.ckpt_format'] = cfg.checkpoint.ckpt_format
    fields = []
    if include_training:
        resource_attrs['dl.data_parallel.size'] = cfg.get_data_parallel_size()
        for attr, name in (
            ('dl.batch_size', 'global_batch_size'),
            ('megatron.train_iters', 'train_iters'),
            ('megatron.micro_batch_size', 'micro_batch_size'),
        ):
            value = getattr(cfg.train, name)
            if value is not None:
                resource_attrs[attr] = value
    else:
        fields.append(('dl.data_parallel.size', 'data_parallel_size'))
    for attr, arg_name in fields:
        val = getattr(args, arg_name, None)
        if val is not None:
            resource_attrs[attr] = val
    # Loader telemetry describes dataset rows, not VLM's expanded model input.
    if include_training:
        sequence_length = get_training_data_sequence_length(cfg)
    else:
        sequence_length = getattr(args, 'seq_length', None)
    if sequence_length is not None:
        resource_attrs['dl.sequence_length'] = sequence_length

    # Preserve inference's CLI boundary; training's existing model tags use its config owner.
    if include_training:
        model_config = cfg.model.transformer
    else:
        model_config = args
    for attr, name in (
        ('dl.tensor_parallel.size', 'tensor_model_parallel_size'),
        ('dl.pipeline_parallel.size', 'pipeline_model_parallel_size'),
        ('megatron.num_layers', 'num_layers'),
        ('megatron.hidden_size', 'hidden_size'),
        ('megatron.num_attention_heads', 'num_attention_heads'),
    ):
        val = getattr(model_config, name, None)
        if val is not None:
            resource_attrs[attr] = val

    # Derive precision from flags
    if getattr(model_config, 'fp16', False):
        resource_attrs['megatron.precision'] = 'fp16'
    elif getattr(model_config, 'bf16', False):
        resource_attrs['megatron.precision'] = 'bf16'
    else:
        resource_attrs['megatron.precision'] = 'fp32'

    device_index = 0 if cfg.dist.external_gpu_device_mapping else cfg.dist.local_rank
    resource_attrs.update(_detect_gpu_identity(device_index))

    # SLURM identity, so EVERY span can be correlated with the out-of-band reckoner (which keys
    # on SLUID). SLUID is not in the job env, so the launch script fetches it from sacct (it's
    # assigned at submit) and exports it as LENS_SLURM_SLUID; the rest are standard env vars.
    # SLUID is unique per (array element x requeue attempt) -- the finest execution-episode key.
    # array.job_id/task_id (empty on non-array jobs -> self-skip) reconstruct the array structure.
    for attr, env in (('slurm.job.id', 'SLURM_JOB_ID'), ('slurm.sluid', 'LENS_SLURM_SLUID'),
                      ('slurm.cluster', 'SLURM_CLUSTER_NAME'),
                      ('slurm.array.job_id', 'SLURM_ARRAY_JOB_ID'),
                      ('slurm.array.task_id', 'SLURM_ARRAY_TASK_ID'),
                      ('slurm.array.sluid', 'LENS_SLURM_ARRAY_SLUID'),
                      ('slurm.restart_count', 'SLURM_RESTART_COUNT'),
                      # NVRx cycle identity (per-cohort from the ft_launcher agent) -> trainer AND
                      # async-ckpt spans self-locate to a restart cycle + physical node.
                      ('nvrx.cycle', 'NVRX_CYCLE'),
                      ('nvrx.infra_rank', 'NVRX_INFRA_RANK'),
                      ('nvrx.membership', 'NVRX_MEMBERSHIP')):
        val = os.environ.get(env)
        if val:
            resource_attrs[attr] = val

    # ---- Run identity: deterministic UUIDs shared by every rank AND the ckpt worker with ZERO
    # communication (both compute from the same inherited env). No sacct -> scales to 12k ranks.
    #   job_uuid = the logical training job, stable across every restart/requeue.
    #   run_uuid = one incarnation, bumps per restart. Built topology-adaptively: each restart
    #   counter is folded in ONLY where it is rank-invariant --
    #     * SLURM_RESTART_COUNT is global only for NON-array jobs (arrays requeue per-element ->
    #       the count desyncs across elements, so it is EXCLUDED for arrays);
    #     * TORCHELASTIC_RESTART_COUNT is global & monotonic via nvrx's persistent rendezvous
    #       TCPStore (its presence also signals nvrx is in use).
    #   Cases: A plain / B plain+requeue / C nvrx+plain+requeue / D nvrx+array. For arrays the
    #   anchor is the BASE array job id (SLURM_ARRAY_JOB_ID), never the per-element SLURM_JOB_ID.
    import uuid
    cluster = os.environ.get('SLURM_CLUSTER_NAME', 'nocluster')
    is_array = 'SLURM_ARRAY_TASK_ID' in os.environ
    job_key = (os.environ.get('SLURM_ARRAY_JOB_ID') if is_array
               else os.environ.get('SLURM_JOB_ID')) or 'nojob'
    run_parts = [cluster, job_key]
    if not is_array:  # SLURM requeue is global (rank-invariant) only for non-array jobs
        run_parts.append('sr' + os.environ.get('SLURM_RESTART_COUNT', '0'))
    te = os.environ.get('TORCHELASTIC_RESTART_COUNT')  # nvrx store-backed global monotonic count
    if te is not None:
        run_parts.append('te' + te)
        resource_attrs['slurm.torchelastic.restart_count'] = te
    resource_attrs['nemo.lens.job_uuid'] = str(
        uuid.uuid5(uuid.NAMESPACE_URL, 'nemo.lens.job/' + f'{cluster}/{job_key}'))
    resource_attrs['nemo.lens.run_uuid'] = str(
        uuid.uuid5(uuid.NAMESPACE_URL, 'nemo.lens.run/' + '/'.join(run_parts)))
    return resource_attrs


def _set_telemetry(args, *, include_training: bool = True):
    """Initialise OTel telemetry handle following the wandb/tensorboard pattern."""
    cfg = get_run_config()
    global _GLOBAL_TELEMETRY_HANDLE
    try:
        from nemo.lens import NemoLensConfig, setup_telemetry
    except ImportError:
        # nemo-lens absent -> telemetry is a no-op (get_telemetry() handles None); do NOT
        # crash set_global_variables/startup. Every other telemetry site already degrades this way.
        _GLOBAL_TELEMETRY_HANDLE = None
        return
    from megatron.core.telemetry.span_groups import MegatronSpanGroup

    config = NemoLensConfig.from_env(
        prefix='MEGATRON_OTEL', fallback_prefix='NEMO_LENS',
        span_group_cls=MegatronSpanGroup,
    )
    if not os.environ.get('OTEL_SERVICE_NAME', '').strip():
        config.service_name = 'megatron-lm'
    if cfg.logger.otel_enabled:
        config.enabled = True
    if cfg.logger.otel_service_name:
        config.service_name = cfg.logger.otel_service_name
    if cfg.logger.otel_span_groups:
        config.span_groups = cfg.logger.otel_span_groups

    # Only pay for the resource-attribute build on the enabled path. It is not free:
    # _detect_gpu_identity() does an nvmlInit()/nvmlShutdown() round trip, and a run with
    # telemetry off must not touch NVML (or anything else) just because nemo-lens is importable.
    # setup_telemetry() ignores resource_attributes for a disabled config, so {} is equivalent.
    resource_attrs = (
        build_telemetry_resource_attrs(args, include_training=include_training)
        if config.enabled else {}
    )

    _GLOBAL_TELEMETRY_HANDLE = setup_telemetry(
        config, rank=safe_get_rank(), world_size=safe_get_world_size(),
        resource_attributes=resource_attrs,
    )

    # Bridge Python logging to OTel so logs get exported with trace correlation.
    if config.enabled and config.logs_enabled and _GLOBAL_TELEMETRY_HANDLE.is_exporting:
        from nemo.lens.logging_bridge import setup_logging_bridge
        setup_logging_bridge()


def destroy_global_vars():
    global _GLOBAL_ARGS
    _GLOBAL_ARGS = None

    global _GLOBAL_ROOT_CONFIG_CONTAINER
    _GLOBAL_ROOT_CONFIG_CONTAINER = None

    global _GLOBAL_TRAIN_STATE
    _GLOBAL_TRAIN_STATE = None

    global _GLOBAL_TOKENIZER
    _GLOBAL_TOKENIZER = None
    _GLOBAL_CONTAINER_TOKENIZERS.clear()

    global _GLOBAL_TENSORBOARD_WRITER
    _GLOBAL_TENSORBOARD_WRITER = None

    global _GLOBAL_WANDB_WRITER
    _GLOBAL_WANDB_WRITER = None

    global _GLOBAL_ONE_LOGGER
    _GLOBAL_ONE_LOGGER = None

    global _GLOBAL_ADLR_AUTORESUME
    _GLOBAL_ADLR_AUTORESUME = None

    global _GLOBAL_TIMERS
    _GLOBAL_TIMERS = None

    global _GLOBAL_ENERGY_MONITOR
    _GLOBAL_ENERGY_MONITOR = None

    global _GLOBAL_SIGNAL_HANDLER
    _GLOBAL_SIGNAL_HANDLER = None

    global _GLOBAL_TELEMETRY_HANDLE
    _GLOBAL_TELEMETRY_HANDLE = None

    _reset_checkpoint_manager()
