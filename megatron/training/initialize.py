# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Megatron initialization."""
import logging
import os
import random
import time
import warnings
from dataclasses import fields
from datetime import timedelta
from typing import Optional

import numpy as np
import torch

from megatron.core import mpu, tensor_parallel, tuning
from megatron.core._rank_utils import safe_get_rank, safe_get_world_size
from megatron.core.fusions.fused_bias_dropout import bias_dropout_add_fused_train
from megatron.core.fusions.fused_bias_geglu import bias_geglu
from megatron.core.fusions.fused_bias_gelu import bias_gelu
from megatron.core.fusions.fused_bias_swiglu import bias_swiglu
from megatron.core.parallel_state import ParallelStateDeprecationWarning, create_group
from megatron.core.process_groups_config import (
    ProcessGroupCollection,
    enable_strict_process_group_fallbacks,
    global_process_group_fallback,
)
from megatron.core.rerun_state_machine import (
    RerunDiagnostic,
    RerunErrorInjector,
    RerunMode,
    initialize_rerun_state_machine,
)
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    enable_batch_invariant_mode,
)
from megatron.core.transformer.multi_token_prediction import get_mtp_ranks
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import (
    get_pg_rank,
    get_pg_size,
    get_te_version,
    is_te_min_version,
    is_torch_min_version,
    set_default_log_ranks,
)
from megatron.training import (
    get_adlr_autoresume,
    get_args,
    get_tensorboard_writer,
    inprocess_restart,
)
from megatron.training.argument_utils import (
    _triton_autotune_config_from_args,
    core_transformer_config_from_args,
)
from megatron.training.async_utils import init_persistent_async_worker
from megatron.training.config import PretrainConfigContainer
from megatron.training.global_vars import (
    get_run_config,
    get_train_state,
    initialize_runtime_services,
)
from megatron.training.models.gpt import GPTModelConfig
from megatron.training.models.hybrid import HybridModelConfig
from megatron.training.utils import is_rank0, print_rank_0, warn_rank_0

logger = logging.getLogger(__name__)

# --lazy-mpu-init sets rank and size overrides of the global grid, which Megatron Core 0.21
# deprecates with the accessors that read them, under the N+2 policy in
# docs/api-backwards-compatibility-check.md.
_LAZY_MPU_INIT_DEPRECATION = (
    "megatron.core.parallel_state.set_tensor_model_parallel_world_size() and "
    "set_tensor_model_parallel_rank() are deprecated since Megatron Core 0.21 and will be removed "
    "in 0.23. --lazy-mpu-init calls them so that the parallel_state accessors return the "
    "tensor-model-parallel size and rank before the function that initialize_megatron() returns "
    "builds the parallel grid. Build the model after calling that function instead, on the "
    "process groups that it registers: "
    "megatron.core.parallel_state.get_registered_process_groups()."
)

# The data-parallel groups that a collection of the parallel grid must set: the parallel_state
# accessors that ProcessGroupCollection.use_mpu_process_groups() reads them with assert it.
_REQUIRED_GRID_GROUPS = ("dp", "dp_gtp_remat", "dp_cp", "dp_cp_gtp_remat", "intra_dp_cp")


def _get_embedding_ranks(pp_ranks: list[int]) -> list[int]:
    """Include input embeddings, tied output weights, and every MTP pipeline stage."""
    embedding_ranks = [pp_ranks[0]]
    if len(pp_ranks) > 1:
        model_config = get_run_config().model
        if model_config.share_embeddings_and_output_weights:
            embedding_ranks.append(pp_ranks[-1])
        embedding_ranks.extend(get_mtp_ranks(pp_ranks, model_config.transformer))
    return sorted(set(embedding_ranks))


def initialize_megatron(
    allow_no_cuda=False,
    skip_mpu_initialization=False,
    get_embedding_ranks=None,
    get_position_embedding_ranks=None,
    store=None,
    skip_model_parallel_init=False,
    seed_pp_group=None,
    seed_dp_group=None,
    seed_tp_group=None,
    seed_ep_group=None,
    seed_etp_group=None,
    skip_random_seed=False,
    skip_dependency_compilation=False,
    *,
    training: bool = False,
    build_tokenizer: bool = True,
    seed_pg_collection: Optional[ProcessGroupCollection] = None,
):
    """Set global variables, initialize distributed, and
    set autoresume and random seeds.
    `allow_no_cuda` should not be set unless using megatron for cpu only
    data processing. In general this arg should not be set unless you know
    what you are doing.
    `skip_dependency_compilation` should only be set by workloads that do not
    use the C++ dataset helpers.
    `training` enables training rerun, checkpoint workers, autoresume and dataset
    compilation in addition to the shared distributed execution and RNG setup.
    `build_tokenizer` is False for workloads that provide their own tokenization.
    `seed_pg_collection` seeds the random number generators from the process
    groups of the model being trained. Without it, they are seeded from the
    collection of the parallel grid that this function builds or that was
    initialized before this call, or from the mpu globals when there is no
    grid (for example with `skip_model_parallel_init`).
    Returns the initialized ProcessGroupCollection, or a callback returning it for lazy
    initialization. Returns None when model-parallel setup is skipped or unavailable, and
    for a parallel grid initialized before this call when `skip_random_seed` is set or
    `seed_pg_collection` is given (the callback returns None in the same cases); read that
    grid's groups with megatron.core.parallel_state.get_registered_process_groups().
    """
    if not allow_no_cuda:
        # Make sure cuda is available.
        assert torch.cuda.is_available(), "Megatron requires CUDA."

    args = get_args()

    cfg = get_run_config()
    # Resolve runtime config before distributed initialization and RNG setup.
    cfg.finalize()
    # Inference's args-only entrypoints keep their existing input boundary. Training
    # supplies a typed model config, including callback-based applications.
    model_config = cfg.model.transformer if training else args
    if training and get_embedding_ranks is None and isinstance(
        cfg.model, (GPTModelConfig, HybridModelConfig)
    ):
        get_embedding_ranks = _get_embedding_ranks
    if args is None and training and model_config.deterministic_mode:
        from megatron.training.determinism import apply_determinism_to_args

        apply_determinism_to_args(model_config)
    transformer_config = getattr(cfg.model, "transformer", None)
    tp_comm_overlap = (
        transformer_config.tp_comm_overlap
        if transformer_config is not None
        else args.tp_comm_overlap
    )
    if not training and tp_comm_overlap:
        raise ValueError(
            "--tp-comm-overlap uses fixed training user buffers and is not supported by "
            "inference initialization. Disable it until inference has a validated buffer-sizing "
            "contract. Inference-specific communication optimizations are unaffected."
        )

    # Runtime services consume the validated config, before distributed/RNG setup.
    initialize_runtime_services(args, build_tokenizer=build_tokenizer, training=training)

    # set logging level
    setup_logging()

    if getattr(args, "strict_process_group_fallbacks", False):
        # Ahead of distributed initialization, seeding and model construction, so that any
        # fallback to the global process groups from here on raises on the rank that reaches it.
        enable_strict_process_group_fallbacks()

    if training and cfg.checkpoint.async_save and cfg.checkpoint.use_persistent_ckpt_worker:
        init_persistent_async_worker(safe_get_rank(), 'forkserver')

    # init rerun state
    def state_save_func():
        return {'rng_tracker_states': tensor_parallel.get_cuda_rng_tracker().get_states()}

    def state_restore_func(state_dict):
        if state_dict['rng_tracker_states']:
            tensor_parallel.get_cuda_rng_tracker().set_states(state_dict['rng_tracker_states'])

    if training:
        initialize_rerun_state_machine(
            state_save_func=state_save_func,
            state_restore_func=state_restore_func,
            mode=RerunMode(cfg.rerun_state_machine.rerun_mode),
            error_injector=RerunErrorInjector(
                error_injection_rate=cfg.rerun_state_machine.error_injection_rate,
                error_injection_type=RerunDiagnostic(cfg.rerun_state_machine.error_injection_type),
            ),
            result_rejected_tracker_filename=cfg.rerun_state_machine.result_rejected_tracker_filename,
        )

    if model_config.batch_invariant_mode:
        backend = model_config.batch_invariant_backend
        collective = model_config.batch_invariant_collective
        print_rank_0(
            f"Enabling batch invariant mode globally (backend={backend}, collective={collective})"
        )
        enable_batch_invariant_mode(backend, collective)

    # Before any Triton kernel runs, including the kernel warm-up before model construction.
    tuning.install(
        _triton_autotune_config_from_args(args) if args is not None else tuning.AutotunePolicy(),
        deterministic=model_config.deterministic_mode,
    )

    # torch.distributed initialization
    def finish_mpu_init():
        cfg = get_run_config()
        # Pytorch distributed.
        pg_collection = _initialize_distributed(
            get_embedding_ranks,
            get_position_embedding_ranks,
            store,
            skip_model_parallel_init=skip_model_parallel_init,
            # Only seeding from the grid reads the groups of a grid set up before this call.
            read_initialized_grid=not skip_random_seed and seed_pg_collection is None,
            model_config=model_config,
            num_distributed_optimizer_instances=(
                cfg.ddp.num_distributed_optimizer_instances
                if isinstance(cfg, PretrainConfigContainer)
                else 1
            ),
            expert_num_distributed_optimizer_instances=(
                cfg.ddp.expert_num_distributed_optimizer_instances
                if isinstance(cfg, PretrainConfigContainer)
                else None
            ),
        )

        # Single-rank log helpers write on rank 0 by default. Non-colocated MIMO puts the
        # vision encoder on rank 0 and the language model at --mimo-llm-offset, so that
        # alone would describe only the encoder; add the first LLM rank.
        log_ranks = {0}
        mimo_llm_offset = getattr(args, "mimo_llm_offset", None)
        if mimo_llm_offset:
            log_ranks.add(mimo_llm_offset)
        set_default_log_ranks(log_ranks)

        # Random seeds for reproducibility; multimodal MiMo seeds per module in its builder.
        if not skip_random_seed:
            print_rank_0("> setting random seeds to {} ...".format(cfg.rng.seed))
            _set_random_seed(
                cfg.rng.seed,
                cfg.rng.data_parallel_random_init,
                cfg.rng.te_rng_tracker,
                cfg.rng.inference_rng_tracker,
                use_cudagraphable_rng=model_config.cuda_graph_impl != "none",
                pp_group=seed_pp_group,
                dp_group=seed_dp_group,
                tp_group=seed_tp_group,
                ep_group=seed_ep_group,
                etp_group=seed_etp_group,
                pg_collection=(
                    seed_pg_collection if seed_pg_collection is not None else pg_collection
                ),
            )

        # Setup MoE aux loss scale value.
        num_experts = (
            cfg.model.transformer.num_moe_experts
            if training else args.num_experts
        )
        if num_experts is not None:
            from megatron.core.transformer.moe.router import MoEAuxLossAutoScaler

            MoEAuxLossAutoScaler.set_loss_scale(torch.ones(1, device=torch.cuda.current_device()))
        return pg_collection

    if skip_mpu_initialization:
        return None

    if cfg.dist.lazy_mpu_init:
        # TODO is this still a necessary option?
        model_config.use_cpu_initialization = True
        # delayed initialization of DDP-related stuff
        # We only set basic DDP globals. Until the external DDP manager builds the grid, these
        # overrides are the only source of the tensor-parallel size and rank that the deprecated
        # parallel_state accessors return. They are deprecated with those accessors: one warning
        # reports both setters, which therefore do not warn themselves.
        warnings.warn(_LAZY_MPU_INIT_DEPRECATION, ParallelStateDeprecationWarning, stacklevel=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ParallelStateDeprecationWarning)
            mpu.set_tensor_model_parallel_world_size(model_config.tensor_model_parallel_size)
            mpu.set_tensor_model_parallel_rank(safe_get_rank())
        # and return function for external DDP manager
        # to call when it has DDP initialized
        return finish_mpu_init
    else:
        # Megatron's MPU is the master. Complete initialization right away.
        pg_collection = finish_mpu_init()

        # Autoresume.
        if training:
            _init_autoresume()

        # Compile dependencies.
        if training and not skip_dependency_compilation:
            _compile_dependencies()

        if tp_comm_overlap:
            if transformer_config is None:
                # Translate legacy model-provider inputs at this boundary only.
                transformer_config = core_transformer_config_from_args(args)
                tp_comm_overlap_cfg = args.tp_comm_overlap_cfg
            else:
                tp_comm_overlap_cfg = cfg.model.tp_comm_overlap_cfg
            _initialize_tp_communicators(
                transformer_config,
                sequence_length=cfg.model.transformer.max_seq_length_per_sample,
                micro_batch_size=cfg.train.micro_batch_size,
                tp_comm_overlap_cfg=tp_comm_overlap_cfg,
            )

        return pg_collection


def _compile_dependencies():

    # =========================
    # Compile dataset C++ code.
    # =========================
    # TODO: move this to ninja
    if torch.distributed.get_rank() == 0:
        start_time = time.time()
        print("> compiling dataset index builder ...")
        from megatron.core.datasets.utils import compile_helpers

        compile_helpers()
        print(
            ">>> done with dataset index builder. Compilation time: {:.3f} "
            "seconds".format(time.time() - start_time),
            flush=True,
        )

    torch.distributed.barrier()

def _initialize_tp_communicators(
    config: TransformerConfig,
    *,
    sequence_length: int,
    micro_batch_size: int,
    tp_comm_overlap_cfg: str | dict | None = None,
) -> None:
    """Initialize TP user buffers from model settings and the resolved batch shape."""

    try:
        import transformer_engine
        import yaml
        from transformer_engine.pytorch import module as te_module

    except ImportError:
        raise RuntimeError(
            "Tensor Parallel Communication/GEMM Overlap optimization needs 'yaml' and "
            "'transformer_engine' packages"
        )

    if isinstance(tp_comm_overlap_cfg, dict):
        ub_cfgs = tp_comm_overlap_cfg
    elif tp_comm_overlap_cfg is not None:
        with open(tp_comm_overlap_cfg, "r") as stream:
            ub_cfgs = yaml.safe_load(stream)
    else:
        ub_cfgs = {}

    input_shape = [
        (sequence_length * micro_batch_size) // config.context_parallel_size,
        config.hidden_size,
    ]

    if is_te_min_version("2.7.0"):
        UserBufferQuantizationMode = te_module.base.UserBufferQuantizationMode
        quantization_modes = [
            UserBufferQuantizationMode.FP8 if config.fp8 else UserBufferQuantizationMode.NONE
        ]
        if (
            config.fp8 is not None
            and config.first_last_layers_bf16
            and (config.num_layers_at_start_in_bf16 > 0 or config.num_layers_at_end_in_bf16 > 0)
        ):
            quantization_modes.append(UserBufferQuantizationMode.NONE)
        # The process group with the target bootstrap backend is created in Transformer Engine.
        te_module.base.initialize_ub(
            shape=input_shape,
            tp_size=config.tensor_model_parallel_size,
            quantization_modes=quantization_modes,
            ub_cfgs=ub_cfgs,
            bootstrap_backend=config.tp_comm_bootstrap_backend,
        )
    elif is_te_min_version("1.9.0"):
        # The process group with the target bootstrap backend is created in Transformer Engine.
        te_module.base.initialize_ub(
            shape=input_shape,
            tp_size=config.tensor_model_parallel_size,
            use_fp8=(config.fp8 is not None),
            ub_cfgs=ub_cfgs,
            bootstrap_backend=config.tp_comm_bootstrap_backend,
        )
    else:
        if config.tp_comm_bootstrap_backend != 'mpi':
            warnings.warn(
                f"Transformer Engine v{get_te_version()} supports only MPI bootstrap backend."
            )
        # Create a MPI process group to help with TP communication overlap bootstrap.
        create_group(backend='mpi', group_desc='TP_BOOTSTRAP_GROUP_MPI')

        te_module.base.initialize_ub(
            shape=input_shape,
            tp_size=config.tensor_model_parallel_size,
            use_fp8=(config.fp8 is not None),
            ub_cfgs=ub_cfgs,
        )


def _bind_to_device_numa_node(device_index: int, rank: int) -> None:
    """Keep this rank on the CPUs of the NUMA node of its GPU.

    Host memory lands on the NUMA node of the thread that first touches it.
    Unbound, every rank of a machine can run on one node and fill it while the others stay free.
    Only CPUs are bound, and a thread keeps only CPUs it already had, so a launcher's binding is
    never widened. A rank with too few of its CPUs on the node is left as it is.
    """
    prefix = f"rank {rank}, cuda:{device_index}:"
    try:
        device = torch.cuda.get_device_properties(device_index)
        address = f"{device.pci_domain_id:04x}:{device.pci_bus_id:02x}:{device.pci_device_id:02x}.0"
        with open(f"/sys/bus/pci/devices/{address}/numa_node") as f:
            node = int(f.read())
        if node < 0:
            logger.info(f"{prefix} CPU affinity unchanged (the GPU reports no NUMA node)")
            return
        with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
            cpulist = f.read().strip()
        node_cpus = set()
        for part in cpulist.split(","):
            first, _, last = part.partition("-")
            node_cpus.update(range(int(first), int(last or first) + 1))
        had = os.sched_getaffinity(0)
        kept = had & node_cpus
        # What an even spread of the rank's CPUs over the machine would put on the node.
        even = len(had) * len(node_cpus) / os.sysconf("SC_NPROCESSORS_ONLN")
        if len(kept) < even / 2:  # binding would squeeze the rank onto them, or there are none
            logger.warning(
                f"{prefix} CPU affinity unchanged (only {len(kept)} of {len(had)} CPUs are on "
                f"the GPU's NUMA node {node}, CPUs {cpulist})"
            )
            return
        bound = 0
        for thread in os.listdir("/proc/self/task"):
            try:
                cpus = os.sched_getaffinity(int(thread)) & node_cpus
                if cpus:
                    os.sched_setaffinity(int(thread), cpus)
                    bound += 1
            except OSError:  # the thread has exited
                pass
        logger.info(
            f"{prefix} bound {bound} threads to CPUs {cpulist} of NUMA node {node}, "
            f"kept {len(kept)} of {len(had)} CPUs"
        )
    except Exception as error:
        logger.info(f"{prefix} CPU affinity unchanged ({type(error).__name__}: {error})")


def _registered_pg_collection(owner, argument="pg_collection"):
    """Return a new collection of the process groups registered for this run.

    The groups are those of ``parallel_state.get_registered_process_groups()``: the collection
    that initialize_model_parallel() builds and registers, or that a framework registers with
    register_process_groups(). The registered collection is not returned itself, so the caller
    can add groups, such as ``dp_cp_ag``, to the one it gets. Every field is set, as
    ProcessGroupCollection.use_mpu_process_groups() sets them from the registered groups: a
    field that the registered collection leaves unset is None, ``dynamic_cp`` and
    ``dynamic_tp_cp`` are new dictionaries, ``dynamic_tp_cp`` holds the ``dynamic_cp`` groups
    when the tensor-parallel size is 1, and ``dp_cp_ag`` and ``expt_dp_ag`` are None.

    A grid that was set up without registering a collection is read from the global parallel
    state, with a ProcessGroupFallbackWarning that names ``owner`` and ``argument``. This
    fallback is deprecated in Megatron Core 0.21 and removed in 0.23.

    Args:
        owner: The function whose caller omitted ``argument``, named by the fallback warning.
        argument: The argument that would have supplied the process groups.

    Raises:
        ValueError: The registered collection does not set a data-parallel group (``dp``,
            ``dp_gtp_remat``, ``dp_cp``, ``dp_cp_gtp_remat`` or ``intra_dp_cp``), or, with
            dynamic context parallelism, the tensor-parallel group.
    """
    registered = mpu.get_registered_process_groups()
    if registered is None:
        with global_process_group_fallback(
            owner, argument, deprecated_in="0.21", removed_in="0.23"
        ):
            return ProcessGroupCollection.use_mpu_process_groups()
    dynamic_cp = dict(registered.dynamic_cp or {})
    required = _REQUIRED_GRID_GROUPS + (("tp",) if dynamic_cp else ())
    missing = [name for name in required if getattr(registered, name) is None]
    if missing:
        raise ValueError(f"The registered process groups must set {missing}")
    groups = {
        field.name: getattr(registered, field.name) for field in fields(ProcessGroupCollection)
    }
    groups.update(dp_cp_ag=None, expt_dp_ag=None, dynamic_cp=dynamic_cp)
    if not dynamic_cp:
        groups["dynamic_tp_cp"] = {}
    elif registered.tp.size() == 1:
        # The runtime context-parallel groups are already the TP x runtime-CP groups.
        groups["dynamic_tp_cp"] = dict(dynamic_cp)
    else:
        groups["dynamic_tp_cp"] = dict(registered.dynamic_tp_cp or {})
    return ProcessGroupCollection(**groups)


def _initialize_distributed(get_embedding_ranks, get_position_embedding_ranks, store,
                            skip_model_parallel_init=False, read_initialized_grid=True,
                            *, model_config=None, num_distributed_optimizer_instances=1,
                            expert_num_distributed_optimizer_instances=None):
    """Initialize torch.distributed and core model parallel.

    Returns the ProcessGroupCollection of the parallel grid that this call
    builds, or of the grid that the caller already initialized. Returns None
    when model-parallel setup is skipped or no CUDA device is present, and,
    when `read_initialized_grid` is False, for a grid that the caller already
    initialized.
    """
    cfg = get_run_config()
    args = get_args()
    if model_config is None:
        # Direct inference/bootstrap callers have not constructed a training model config.
        model_config = cfg.model.transformer if isinstance(cfg, PretrainConfigContainer) else args

    device_count = torch.cuda.device_count()
    if torch.distributed.is_initialized():

        print_rank_0("torch distributed is already initialized, skipping initialization ...")
        if args is not None:
            args.rank = torch.distributed.get_rank()
            args.world_size = torch.distributed.get_world_size()
        if device_count > 0 and cfg.dist.bind_to_gpu_numa_node:
            _bind_to_device_numa_node(torch.cuda.current_device(), safe_get_rank())

    else:

        print_rank_0("> initializing torch distributed ...")
        # Manually set the device ids.
        if device_count > 0:
            device_index = 0 if cfg.dist.external_gpu_device_mapping else cfg.dist.local_rank
            if cfg.dist.bind_to_gpu_numa_node:  # before anything is allocated for the device
                _bind_to_device_numa_node(device_index, safe_get_rank())
            torch.cuda.set_device(device_index)
            device_id = torch.device(f'cuda:{device_index}')
        else:
            device_id = None

        # Set to non-default stream for cudagraph capturing.
        if model_config.cuda_graph_impl == "transformer_engine":
            torch.cuda.set_stream(torch.cuda.Stream())

        # Set flight recorder env vars if specified.
        # Priority: pre-existing environment variable > MLM argument.
        # All vars follow the same setdefault semantics: if already set in the
        # environment we warn and keep the user's value; otherwise we apply the
        # value derived from the MLM argument / flag.
        # The block is also triggered when either path env var is already set
        # so that the remaining defaults are applied consistently.
        _fr_path = (
            cfg.dist.flight_recorder_dump_path
            or os.environ.get('TORCH_FR_DUMP_TEMP_FILE')
            or os.environ.get('TORCH_NCCL_DEBUG_INFO_TEMP_FILE')
        )
        if _fr_path is not None:
            _fr_dump_prefix = _fr_path
            if os.path.isdir(_fr_path):
                _fr_dump_prefix = os.path.join(_fr_path, '_dump_')
                warn_rank_0(
                    "Flight recorder: using directory "
                    f"'{_fr_path}' for dump path, appending per-rank prefix "
                    f"'{_fr_dump_prefix}'."
                )
            _fr_env_defaults = {
                'TORCH_FR_DUMP_TEMP_FILE': _fr_dump_prefix,
                'TORCH_NCCL_DEBUG_INFO_TEMP_FILE': _fr_dump_prefix,
                'TORCH_NCCL_TRACE_BUFFER_SIZE': str(cfg.dist.flight_recorder_trace_buffer_size),
                'TORCH_NCCL_DUMP_ON_TIMEOUT': str(int(cfg.dist.flight_recorder_dump_on_timeout)),
                'TORCH_INCLUDE_STACK_TRACE': str(int(cfg.dist.flight_recorder_include_stack_trace)),
                'TORCH_INCLUDE_ONLY_ACTIVE': str(int(cfg.dist.flight_recorder_include_only_active)),
                'TORCH_NCCL_EXTRA_DUMP_ON_EXEC': str(int(cfg.dist.flight_recorder_extra_dump_on_exec)),
            }
            for _var, _default in _fr_env_defaults.items():
                if _var in os.environ:
                    warn_rank_0(
                        f"Flight recorder: environment variable {_var} is already set to "
                        f"'{os.environ[_var]}'; ignoring config value '{_default}'."
                    )
                else:
                    os.environ[_var] = _default
            print_rank_0(
                "Flight recorder env vars:\n"
                + "\n".join(f"  {k}={os.environ[k]}" for k in _fr_env_defaults)
            )

        # Call the init process
        init_process_group_kwargs = {
            'backend': cfg.dist.distributed_backend,
            'store': store,
            'world_size': safe_get_world_size(),
            'rank': safe_get_rank(),
            'timeout': timedelta(minutes=cfg.dist.distributed_timeout_minutes),
        }
        if cfg.dist.fake_process_group:
            assert is_torch_min_version(
                "2.3.0"
            ), "Fake process group is only supported with PyTorch 2.3.0 and above."
            from torch.testing._internal.distributed.fake_pg import FakeStore

            store = FakeStore()
            init_process_group_kwargs['backend'] = 'fake'
            init_process_group_kwargs['store'] = store

        torch.distributed.init_process_group(**init_process_group_kwargs)
        inprocess_restart.maybe_force_nccl_backend_init(device_id)
        if model_config.deterministic_mode:
            from megatron.training.determinism import assert_nccl_algo_still_empty

            assert_nccl_algo_still_empty()

    # Set the tensor model-parallel, pipeline model-parallel, and
    # data-parallel communicators.
    # (skipped when caller owns model-parallel setup)
    pg_collection = None
    if device_count > 0 and not skip_model_parallel_init:
        if mpu.model_parallel_is_initialized():
            if cfg.dist.create_separate_param_all_gather_groups:
                raise RuntimeError(
                    "Retain the collection from the first initialization and skip model-parallel init when reusing AG groups."
                )
            print("model parallel is already initialized")
            # The groups that the caller registered. Seeding requires each group it reads to be
            # set, to None when its axis is off, which a framework's collection may leave unset.
            if read_initialized_grid:
                pg_collection = _registered_pg_collection(
                    "initialize_megatron", "seed_pg_collection"
                )
        else:
            if model_config.gtp_weight_remat_size > 1 or model_config.expert_gtp_weight_remat_size > 1:
                from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

                assert HAVE_GTP, (
                    "GTP requires TransformerEngine >= 2.19. "
                    "Set both --gtp_remat-weight-remat-size and "
                    "--expert-generalized-tensor-parallel-remat-size to 1 to disable GTP."
                )
            # Dense grid: world_size must be divisible by
            # TP * PP * (runtime_CP / gtp_remat_num_sequence_shards) * GTP_remat.
            # Expert grid: world_size must be divisible by ETP * EP * PP * EGTP_remat.
            pg_collection = mpu.initialize_model_parallel(
                model_config.tensor_model_parallel_size,
                model_config.pipeline_model_parallel_size,
                model_config.virtual_pipeline_model_parallel_size,
                pipeline_model_parallel_comm_backend=model_config.pipeline_model_parallel_comm_backend,
                use_sharp=cfg.dist.use_sharp,
                create_separate_param_all_gather_groups=cfg.dist.create_separate_param_all_gather_groups,
                gtp_remat_size=model_config.gtp_weight_remat_size,
                expert_gtp_remat_size=model_config.expert_gtp_weight_remat_size,
                gtp_remat_num_sequence_shards=model_config.gtp_remat_num_sequence_shards,
                context_parallel_size=model_config.context_parallel_size,
                hierarchical_context_parallel_sizes=model_config.hierarchical_context_parallel_sizes,
                dynamic_context_parallel=model_config.dynamic_context_parallel,
                min_dynamic_context_parallel_size=model_config.min_dynamic_context_parallel_size,
                expert_model_parallel_size=model_config.expert_model_parallel_size,
                num_distributed_optimizer_instances=num_distributed_optimizer_instances,
                expert_num_distributed_optimizer_instances=expert_num_distributed_optimizer_instances,
                expert_tensor_parallel_size=model_config.expert_tensor_parallel_size,
                distributed_timeout_minutes=cfg.dist.distributed_timeout_minutes,
                nccl_communicator_config_path=cfg.dist.nccl_communicator_config_path,
                order='tp-cp-ep-dp-pp' if not cfg.dist.use_tp_pp_dp_mapping else 'tp-cp-ep-pp-dp',
                get_embedding_ranks=get_embedding_ranks,
                get_position_embedding_ranks=get_position_embedding_ranks,
                create_gloo_process_groups=cfg.dist.use_gloo_process_groups,
                high_priority_stream_groups=cfg.dist.high_priority_stream_groups,
                sharp_enabled_group=cfg.dist.sharp_enabled_group,
            )
            print_rank_0(
                f"> initialized tensor model parallel with size {get_pg_size(pg_collection.tp)}"
            )
            print_rank_0(
                f"> initialized gtp weight remat with size "
                f"{get_pg_size(pg_collection.gtp_remat)}"
            )
            print_rank_0(
                f"> initialized pipeline model parallel with size "
                f"{get_pg_size(pg_collection.pp)}"
            )
    return pg_collection


def _init_autoresume():
    """Set autoresume start time."""
    autoresume = get_adlr_autoresume()
    if autoresume:
        torch.distributed.barrier()
        autoresume.init()
        torch.distributed.barrier()


def _set_random_seed(
    seed_: int,
    data_parallel_random_init: bool = False,
    te_rng_tracker: bool = False,
    inference_rng_tracker: bool = False,
    use_cudagraphable_rng: bool = False,
    pp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_group: Optional[torch.distributed.ProcessGroup] = None,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    ep_group: Optional[torch.distributed.ProcessGroup] = None,
    etp_group: Optional[torch.distributed.ProcessGroup] = None,
    gtp_remat_group: Optional[torch.distributed.ProcessGroup] = None,
    egtp_remat_group: Optional[torch.distributed.ProcessGroup] = None,
    *,
    pg_collection: Optional[ProcessGroupCollection] = None,
):
    """Set random seed for reproducability.

    The optional parallel groups let a caller without an initialized mpu
    (e.g. a disjoint-grid run) supply the parallel ranks explicitly; each falls
    back to the mpu group when None.

    `pg_collection`, the process groups of the model being seeded, supplies
    every group that is not passed explicitly. Its data-parallel group is
    `dp_gtp_remat`, the data-distribution group that
    `mpu.get_data_parallel_rank()` uses by default, or `dp` when it does not
    set `dp_gtp_remat`. The mpu globals are then read only for a group among
    `tp`, `ep`, `expt_tp`, `gtp_remat` and `expt_gtp_remat` that the
    collection leaves unset; this is deprecated and warns (see
    `model_parallel_cuda_manual_seed`). Reading a rank from the mpu globals,
    without the group or the collection, is deprecated and warns with a
    ProcessGroupFallbackWarning.
    """
    if seed_ is not None and seed_ > 0:
        if pg_collection is not None:
            if pp_group is None:
                pp_group = pg_collection.pp
            if dp_group is None:
                dp_group = pg_collection.dp_gtp_remat
            if dp_group is None:
                # A collection built without the GTP_remat groups: its replicate group holds
                # every data-parallel rank.
                dp_group = pg_collection.dp
            if pp_group is None or (data_parallel_random_init and dp_group is None):
                raise ValueError(
                    "pg_collection must set pp, and dp_gtp_remat or dp when "
                    "data_parallel_random_init is set, to seed the random number generators"
                )
        # Ensure that different pipeline MP stages get different seeds, and with
        # data_parallel_random_init different data parallel ranks too.
        pp_rank = get_pg_rank(pp_group) if pp_group is not None else None
        dp_rank = None
        if data_parallel_random_init and dp_group is not None:
            dp_rank = get_pg_rank(dp_group)
        if pp_rank is None or (data_parallel_random_init and dp_rank is None):
            # The ranks that no group gives come from the global parallel grid.
            with global_process_group_fallback(
                "_set_random_seed", deprecated_in="0.21", removed_in="0.23"
            ):
                if pp_rank is None:
                    pp_rank = mpu.get_pipeline_model_parallel_rank()
                if data_parallel_random_init and dp_rank is None:
                    dp_rank = mpu.get_data_parallel_rank()
        seed = seed_ + (100 * pp_rank)
        if data_parallel_random_init:
            seed = seed + (10 * dp_rank)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.device_count() > 0:
            tp_rank = get_pg_rank(tp_group) if tp_group is not None else None
            ep_rank = get_pg_rank(ep_group) if ep_group is not None else None
            etp_rank = get_pg_rank(etp_group) if etp_group is not None else None
            gtp_remat_rank = get_pg_rank(gtp_remat_group) if gtp_remat_group is not None else None
            egtp_remat_rank = (
                get_pg_rank(egtp_remat_group) if egtp_remat_group is not None else None
            )
            gtp_remat_world_size = (
                get_pg_size(gtp_remat_group) if gtp_remat_group is not None else None
            )
            egtp_remat_world_size = (
                get_pg_size(egtp_remat_group) if egtp_remat_group is not None else None
            )
            tensor_parallel.model_parallel_cuda_manual_seed(
                seed,
                te_rng_tracker,
                inference_rng_tracker,
                use_cudagraphable_rng,
                tp_rank=tp_rank,
                ep_rank=ep_rank,
                etp_rank=etp_rank,
                gtp_remat_rank=gtp_remat_rank,
                egtp_remat_rank=egtp_remat_rank,
                gtp_remat_world_size=gtp_remat_world_size,
                egtp_remat_world_size=egtp_remat_world_size,
                pg_collection=pg_collection,
            )
    else:
        raise ValueError("Seed ({}) should be a positive integer.".format(seed_))


def write_args_to_tensorboard():
    """Write arguments to tensorboard."""
    args = get_args()
    writer = get_tensorboard_writer()
    if writer and args is not None:
        for arg in vars(args):
            writer.add_text(arg, str(getattr(args, arg)), global_step=get_train_state().iteration)


def set_jit_fusion_options(
    config: TransformerConfig, *, sequence_length: int, micro_batch_size: int, tp_size=None
):
    """Set PyTorch JIT layer fusion options.

    tp_size: tensor-parallel size of the model, which sizes the sequence-parallel warmup
        shapes. None uses config.tensor_model_parallel_size.
    """
    # flags required to enable jit fusion kernels
    if is_torch_min_version("2.2.0a0"):
        pass  # we're using torch.compile for jit fusion
    elif is_torch_min_version("1.10.0a0"):
        # nvfuser
        torch._C._jit_set_profiling_executor(True)
        torch._C._jit_set_profiling_mode(True)
        torch._C._jit_override_can_fuse_on_cpu(False)
        torch._C._jit_override_can_fuse_on_gpu(False)
        torch._C._jit_set_texpr_fuser_enabled(False)
        torch._C._jit_set_nvfuser_enabled(True)
        torch._C._debug_set_autodiff_subgraph_inlining(False)
    else:
        # legacy pytorch fuser
        torch._C._jit_set_profiling_mode(False)
        torch._C._jit_set_profiling_executor(False)
        torch._C._jit_override_can_fuse_on_cpu(True)
        torch._C._jit_override_can_fuse_on_gpu(True)

    _warmup_jit_function(
        config, sequence_length=sequence_length, micro_batch_size=micro_batch_size, tp_size=tp_size
    )


def _warmup_jit_function(
    config: TransformerConfig, *, sequence_length: int, micro_batch_size: int, tp_size=None
):
    """Compilie JIT functions before the main training steps"""
    if config.bf16:
        dtype = torch.bfloat16
    elif config.fp16:
        dtype = torch.float16
    else:
        dtype = torch.float32

    # Check if TE activation function is used (in which case, no need to warmup custom fusions)
    use_te_activation_func = config.use_te_activation_func
    gated_linear_unit = config.gated_linear_unit
    swiglu = gated_linear_unit and config.activation_func is torch.nn.functional.silu

    # Warmup bias_swiglu: swiglu activation (F.silu + GLU)
    warmup_bias_swiglu = (
        not use_te_activation_func
        and swiglu
        and config.bias_activation_fusion
    )

    warmup_bias_gelu = (
        not use_te_activation_func
        and config.activation_func is torch.nn.functional.gelu
        and not gated_linear_unit
        and config.bias_activation_fusion
    )

    warmup_bias_geglu = (
        not use_te_activation_func
        and config.activation_func is torch.nn.functional.gelu
        and gated_linear_unit
        and config.bias_activation_fusion
    )

    # NOTE: the torch.rand draws and the fused bias+dropout+add warmup below
    # consume the default CUDA RNG stream before training starts. Downstream
    # training numerics (and the golden values of the functional tests) encode
    # exactly those consumptions, so they must stay UNCONDITIONAL with their
    # historical shapes and order, independent of any argument; otherwise the
    # RNG stream shifts for configs that differ from the golden baselines.
    # Only the bias_swiglu/bias_gelu/bias_geglu calls are gated on arguments:
    # they consume no RNG, so skipping them cannot perturb determinism.
    bias = torch.rand(
        config.ffn_hidden_size // config.tensor_model_parallel_size, dtype=dtype, device="cuda"
    )
    input = torch.rand(
        (
            sequence_length // config.context_parallel_size,
            micro_batch_size,
            config.ffn_hidden_size // config.tensor_model_parallel_size,
        ),
        dtype=dtype,
        device="cuda",
    )

    # Warmup JIT fusions with the input grad_enable state of both forward
    # prop and recomputation. The three branches are mutually exclusive.
    if warmup_bias_swiglu:
        for bias_grad, input_grad in zip([True, True], [False, True]):
            bias.requires_grad, input.requires_grad = bias_grad, input_grad
            for _ in range(5):
                output = bias_swiglu(input, bias)
        del output
    elif warmup_bias_gelu:
        for bias_grad, input_grad in zip([True, True], [False, True]):
            bias.requires_grad, input.requires_grad = bias_grad, input_grad
            for _ in range(5):
                output = bias_gelu(bias, input)
        del output
    elif warmup_bias_geglu:
        # bias_geglu splits the last dim into two GLU halves, so its tensors
        # are 2x ffn-sized. torch.cat consumes no RNG, so doubling the drawn
        # tensors here keeps the RNG stream identical to the historical code.
        geglu_bias = torch.cat([bias, bias], dim=-1)
        geglu_input = torch.cat([input, input], dim=-1)
        for bias_grad, input_grad in zip([True, True], [False, True]):
            geglu_bias.requires_grad, geglu_input.requires_grad = bias_grad, input_grad
            for _ in range(5):
                output = bias_geglu(geglu_bias, geglu_input)
        del output, geglu_bias, geglu_input
    del bias, input

    # Warmup fused bias+dropout+add. Intentionally NOT gated on
    # config.bias_dropout_fusion: the fused train calls consume RNG for the
    # dropout mask, and conditioning them would shift downstream determinism
    # relative to the historical behavior encoded in the golden values.
    if config.sequence_parallel:
        # tp_size threaded by the caller (hetero MIMO language PGC); None -> the config's size.
        seq_length = sequence_length // (tp_size or config.tensor_model_parallel_size)
    else:
        seq_length = sequence_length
    input = torch.rand(
        (seq_length // config.context_parallel_size, micro_batch_size, config.hidden_size),
        dtype=dtype,
        device="cuda",
    )
    residual = torch.rand(
        (seq_length // config.context_parallel_size, micro_batch_size, config.hidden_size),
        dtype=dtype,
        device="cuda",
    )
    bias = torch.rand((config.hidden_size), dtype=dtype, device="cuda").expand_as(residual)
    dropout_rate = 0.1
    # Warmup JIT fusions with the input grad_enable state of both forward
    # prop and recomputation
    for input_grad, bias_grad, residual_grad in zip([False, True], [True, True], [True, True]):
        input.requires_grad = input_grad
        bias.requires_grad = bias_grad
        residual.requires_grad = residual_grad
        for _ in range(5):
            output = bias_dropout_add_fused_train([input, bias], residual, dropout_rate)
    del bias, input, residual, output

    torch.cuda.empty_cache()


def setup_logging() -> None:
    """Sets the default logging level based on cmdline args and env vars.

    Precedence:
    1. Command line argument `--logging-level`
    2. Env var `MEGATRON_LOGGING_LEVEL`
    3. Default logging level (INFO)

    Returns: None
    """
    cfg = get_run_config()
    logging_level = None
    env_logging_level = os.getenv('MEGATRON_LOGGING_LEVEL', None)
    if env_logging_level is not None:
        logging_level = int(env_logging_level)
    if cfg.logger.logging_level is not None:
        logging_level = cfg.logger.logging_level

    if logging_level is not None:
        if is_rank0():
            logger.info(f'Setting logging level to {logging_level}')
        logging.getLogger().setLevel(logging_level)

    if not is_rank0():
        for noisy_logger_name in [
            'GroupedGemmQuantSm100',
            'GroupedGemmDsreluSm100',
            'GroupedGemmSreluSm100',
            'GroupedGemmWgradSm100',
            'GroupedGemmWgradBlockScaledAPI',
            'absl',
        ]:
            logging.getLogger(noisy_logger_name).setLevel(logging.ERROR)
