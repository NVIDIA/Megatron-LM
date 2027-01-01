# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import logging
from contextlib import nullcontext
from typing import Any, Callable

import torch

from megatron.core import tensor_parallel
from megatron.core.distributed import (
    DistributedDataParallel,
    DistributedDataParallelConfig,
    FullyShardedDataParallel,
)
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallelV2
from megatron.core.full_cuda_graph import get_shared_capture_stream
from megatron.core.optimizer.layer_wise_optimizer import configure_ddp_for_layer_wise_optimizer
from megatron.training.models.base import ModelInitializer

try:
    from megatron.core.distributed import TorchFullyShardedDataParallel

    HAVE_FSDP2 = True
except ImportError:
    HAVE_FSDP2 = False

from megatron.core.enums import ModelType
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import MegatronModule, TransformerConfig
from megatron.core.transformer.module import Float16Module
from megatron.core.utils import get_model_config, get_pg_rank

try:
    from megatron.core.fp8_utils import correct_amax_history_if_needed
except ImportError:
    correct_amax_history_if_needed = None

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
    RuntimePolicy,
    fully_shard_context,
)

logger = logging.getLogger(__name__)


def unimodal_build_distributed_models(
    build_model_func: Callable,
    transformer_config: TransformerConfig,
    pg_collection: ProcessGroupCollection,
    ddp_config: DistributedDataParallelConfig | None = None,
    overlap_param_gather_with_optimizer_step: bool = False,
    use_megatron_fsdp: bool = False,
    use_torch_fsdp2: bool = False,
    wrap_with_ddp: bool = True,
    data_parallel_random_init: bool = False,
    mixed_precision_wrapper: Callable[[Any, MegatronModule], MegatronModule] | None = Float16Module,
    pre_wrap_hook: Callable[[list[MegatronModule]], list[MegatronModule]] | None = None,
    model_type: ModelType = ModelType.encoder_or_decoder,
    use_layer_wise_distributed_optimizer: bool = False,
    layer_wise_param_layout: str = "padded",
    device: torch.device | str | None = None,
    model_initializer: ModelInitializer | None = None,
) -> list[MegatronModule]:
    """Build model stages and wrap for distributed training.

    Shared helper for unimodal models (GPT, Hybrid, etc.) that share the same procedure
    for distributed model initialization. Performs the following steps in order:

    1. Build virtual pipeline stages (one per VP rank, or a single stage if no VP)
    2. Apply ``pre_wrap_hook``
    3. Set tensor model parallel attributes on all parameters
    4. Move model to GPU (unless using FSDP2 or CPU/meta-device initialization)
    5. Apply mixed precision wrapper (e.g. ``Float16Module``)
    6. Materialize meta-device tensors if ``init_model_with_meta_device`` is set
    7. Optionally wrap with DDP/FSDP

    Args:
        build_model_func: Callable that builds a single model stage (e.g. ``ModelBuilder.build_model``).
        transformer_config: TransformerConfig; used for VP size, precision, and device placement.
        pg_collection: Model communication process groups.
        ddp_config: DistributedDataParallel configuration. Required when ``wrap_with_ddp=True``.
        overlap_param_gather_with_optimizer_step: Whether to overlap parameter gather with optimizer step.
        use_megatron_fsdp: Whether to use Megatron FSDP.
        use_torch_fsdp2: Whether to use Torch FSDP 2.0.
        wrap_with_ddp: Set to False to skip the DDP/FSDP wrapper.
        data_parallel_random_init: Whether to broadcast parameters from data-parallel rank 0.
        device: Explicit final device. None preserves the default placement policy.
        mixed_precision_wrapper: Mixed precision wrapper applied per model stage, e.g. ``Float16Module``.
            Pass ``None`` to skip.
        pre_wrap_hook: Hook applied to the model stage list before any wrapping.
        model_type: Deprecated flag, only used for backwards compatibility.
        use_layer_wise_distributed_optimizer: Whether the layerwise wiring runs.
        layer_wise_param_layout: See
            ``OptimizerConfig.layer_wise_param_layout``.
        model_initializer: Initialize materialized chunks before distributed wrapping.

    Returns:
        List of model stages, wrapped and ready for distributed training.
    """
    if wrap_with_ddp and not ddp_config:
        raise ValueError("ddp_config is required when wrap_with_ddp is True")

    vp_size = transformer_config.virtual_pipeline_model_parallel_size
    init_model_with_meta_device = transformer_config.init_model_with_meta_device
    if init_model_with_meta_device:
        with torch.device("meta"):
            model_list = build_virtual_pipeline_stages(build_model_func, pg_collection, vp_size, model_type)
    else:
        model_list = build_virtual_pipeline_stages(build_model_func, pg_collection, vp_size, model_type)

    # Apply pre wrap hooks
    if pre_wrap_hook is not None:
        if not callable(pre_wrap_hook):
            raise TypeError("pre_wrap_hook must be a callable")
        _model = pre_wrap_hook(model_list)
        if _model is not None:
            model_list = _model
        else:
            logger.warning("Final pre wrap hook returned None, skipping pre wrap hooks.")

    # Model construction can replace the caller's config, e.g. when HybridModel
    # clones a root reused as a layer entry before inferring its MTP depth.
    transformer_config = get_model_config(model_list[0])
    return prepare_existing_model_chunks_for_distributed_training(
        model_list,
        transformer_config,
        pg_collection,
        ddp_config=ddp_config,
        overlap_param_gather_with_optimizer_step=overlap_param_gather_with_optimizer_step,
        use_megatron_fsdp=use_megatron_fsdp,
        use_torch_fsdp2=use_torch_fsdp2,
        wrap_with_ddp=wrap_with_ddp,
        data_parallel_random_init=data_parallel_random_init,
        mixed_precision_wrapper=mixed_precision_wrapper,
        use_layer_wise_distributed_optimizer=use_layer_wise_distributed_optimizer,
        layer_wise_param_layout=layer_wise_param_layout,
        device=device,
        model_initializer=model_initializer,
    )


def prepare_existing_model_chunks_for_distributed_training(
    model_list: list[MegatronModule],
    transformer_config: TransformerConfig,
    pg_collection: ProcessGroupCollection,
    ddp_config: DistributedDataParallelConfig | None = None,
    overlap_param_gather_with_optimizer_step: bool = False,
    use_megatron_fsdp: bool = False,
    use_torch_fsdp2: bool = False,
    wrap_with_ddp: bool = True,
    data_parallel_random_init: bool = False,
    mixed_precision_wrapper: Callable[[Any, MegatronModule], MegatronModule] | None = Float16Module,
    use_layer_wise_distributed_optimizer: bool = False,
    layer_wise_param_layout: str = "padded",
    device: torch.device | str | None = None,
    model_initializer: ModelInitializer | None = None,
) -> list[MegatronModule]:
    """Apply the shared post-build distributed lifecycle to already-built model chunks.

    Applies default TP attrs, print-num-params, cuda placement, mixed-precision wrap,
    meta-device materialize, and DDP/FSDP wrap. Does not build pipeline stages.

    Args:
        model_list: Already-built model chunks.
        transformer_config: TransformerConfig; used for precision and device placement.
        pg_collection: Model communication process groups.
        ddp_config: DistributedDataParallel configuration. Required when ``wrap_with_ddp=True``.
        overlap_param_gather_with_optimizer_step: Whether to overlap parameter gather with optimizer step.
        use_megatron_fsdp: Whether to use Megatron FSDP.
        use_torch_fsdp2: Whether to use Torch FSDP 2.0.
        wrap_with_ddp: Set to False to skip the DDP/FSDP wrapper.
        data_parallel_random_init: Whether to broadcast parameters from data-parallel rank 0.
        device: Explicit final device. None preserves the default placement policy.
        mixed_precision_wrapper: Mixed precision wrapper applied per model stage, e.g. ``Float16Module``.
            Pass ``None`` to skip.
        use_layer_wise_distributed_optimizer: Whether the layerwise wiring runs.
        layer_wise_param_layout: See
            ``OptimizerConfig.layer_wise_param_layout``.
        model_initializer: Initialize chunks in place after placement and before mixed
            precision wrapping, or just after materialization for meta-device builds.
            Skipped when ``perform_initialization`` is false.

    Returns:
        List of model chunks, wrapped and ready for distributed training.
    """
    if wrap_with_ddp and not ddp_config:
        raise ValueError("ddp_config is required when wrap_with_ddp is True")

    init_model_with_meta_device = transformer_config.init_model_with_meta_device
    if model_initializer is not None and not transformer_config.perform_initialization:
        model_initializer = None
    if model_initializer is not None and init_model_with_meta_device and (
        use_torch_fsdp2 or use_megatron_fsdp
    ):
        raise ValueError(
            "The model initializer requires materialized parameters before FSDP "
            "wrapping; disable init_model_with_meta_device or perform_initialization"
        )

    # Set tensor model parallel attributes if not set.
    # Only parameters that are already tensor model parallel have these
    # attributes set for them. We should make sure the default attributes
    # are set for all params so the optimizer can use them.
    for model_module in model_list:
        for param in model_module.parameters():
            tensor_parallel.set_defaults_if_not_set_tensor_model_parallel_attributes(param)

    _print_num_params(model_list, pg_collection=pg_collection)

    # GPU allocation.
    # For FSDP2, we don't allocate GPU memory here. We allocate GPU memory
    # in the fully_shard function of FSDP2 instead.
    use_cpu_initialization = transformer_config.use_cpu_initialization
    if device is not None and (use_torch_fsdp2 or use_megatron_fsdp):
        raise ValueError("Explicit device placement is not supported with FSDP-managed placement.")
    target_device = torch.device(device) if device is not None else torch.device("cuda")
    if not use_torch_fsdp2 and not init_model_with_meta_device:
        if device is not None or not use_cpu_initialization:
            for model_module in model_list:
                if device is None:
                    model_module.cuda(torch.cuda.current_device())
                else:
                    model_module.to(target_device)

    if not init_model_with_meta_device and model_initializer is not None:
        model_initializer(model_list, pg_collection)

    model_list = _wrap_with_mp_wrapper(model_list, transformer_config, mixed_precision_wrapper)

    # Materialize tensors on meta device (GPU allocation) if not using FSDP2 and not using Megatron FSDP.
    if init_model_with_meta_device and not use_torch_fsdp2 and not use_megatron_fsdp:
        model_list = [
            to_empty_if_meta_device(model_module, device=target_device)
            for model_module in model_list
        ]
        if model_initializer is not None:
            model_initializer(model_list, pg_collection)

    if correct_amax_history_if_needed is not None:
        correct_amax_history_if_needed(model_list)

    if wrap_with_ddp:
        model_list = _ddp_wrap(
            model_list,
            data_parallel_random_init,
            ddp_config,
            overlap_param_gather_with_optimizer_step,
            use_megatron_fsdp=use_megatron_fsdp,
            use_torch_fsdp2=use_torch_fsdp2,
            pg_collection=pg_collection,
            use_layer_wise_distributed_optimizer=use_layer_wise_distributed_optimizer,
            layer_wise_param_layout=layer_wise_param_layout,
        )

    return model_list


def _print_num_params(model: list[MegatronModule], pg_collection: ProcessGroupCollection) -> None:
    """Print the number of parameters in the model on rank 0.

    Only prints on data parallel rank 0 to avoid duplicate output.
    Shows parameter count per (tensor parallel, gtp_remat, pipeline parallel) rank.

    Args:
        model: List of model modules to count parameters from
        pg_collection: Model communication process groups.
    """
    # GTP-remat peers hold replicas, so their counts are identical; without this the
    # line repeats once per weight shard. TP ranks can hold different shards, so they
    # stay un-deduplicated.
    if (
        (pg_collection.dp.rank() == 0)
        and (pg_collection.cp.rank() == 0)
        and (get_pg_rank(pg_collection.gtp_remat) == 0)
    ):
        print(
            " > number of parameters on (tensor, gtp_remat, pipeline) model parallel rank ({}, {}, {}): {}".format(
                pg_collection.tp.rank(),
                get_pg_rank(pg_collection.gtp_remat),
                pg_collection.pp.rank(),
                sum([sum([p.nelement() for p in model_module.parameters()]) for model_module in model]),
            ),
            flush=True,
        )


def _wrap_with_mp_wrapper(
    model_list: list[MegatronModule],
    transformer_config: TransformerConfig,
    mixed_precision_wrapper: Callable[[Any, MegatronModule], MegatronModule] | None = Float16Module,
) -> list[MegatronModule]:
    fp16 = transformer_config.fp16
    bf16 = transformer_config.bf16
    if (fp16 or bf16) and mixed_precision_wrapper is not None:
        # PEFT can load router biases before wrapping. Preserve their values, not
        # just their dtype: casting back to FP32 cannot undo FP16/BF16 rounding.
        expert_biases = []
        for model_module in model_list:
            for submodule in model_module.modules():
                if hasattr(submodule, "_maintain_float32_expert_bias"):
                    expert_bias = getattr(submodule, "expert_bias", None)
                    if expert_bias is not None:
                        expert_biases.append((submodule, expert_bias.detach().clone()))

        model_list = [mixed_precision_wrapper(transformer_config, model_module) for model_module in model_list]

        for submodule, expert_bias in expert_biases:
            submodule.expert_bias.data = expert_bias

        # Maintain expert bias in float32 wrapped in Float16Module
        for model_module in model_list:
            for submodule in model_module.modules():
                if hasattr(submodule, "_maintain_float32_expert_bias"):
                    submodule._maintain_float32_expert_bias()

    return model_list


def _ddp_wrap(
    model: list[MegatronModule],
    data_parallel_random_init: bool,
    ddp_config: DistributedDataParallelConfig,
    overlap_param_gather_with_optimizer_step: bool,
    use_megatron_fsdp: bool = False,
    use_torch_fsdp2: bool = False,
    *,
    pg_collection: ProcessGroupCollection,
    use_layer_wise_distributed_optimizer: bool = False,
    layer_wise_param_layout: str = "padded",
) -> list[MegatronModule]:
    """Wrap model with Distributed Data Parallel (DDP) or Fully Sharded Data Parallel (FSDP).

    Args:
        model: List of model modules to wrap
        data_parallel_random_init: Whether to broadcast parameters from rank 0
        ddp_config: Configuration for distributed data parallel
        overlap_param_gather_with_optimizer_step: Whether to disable bucketing
            for overlapping parameter gathering with optimizer step
        use_megatron_fsdp: Whether to use Megatron FSDP.
        use_torch_fsdp2: Whether to use PyTorch FSDP v2 instead of DDP
        pg_collection: Model communication process groups.
        use_layer_wise_distributed_optimizer: Whether the layerwise wiring runs.
        layer_wise_param_layout: See
            ``OptimizerConfig.layer_wise_param_layout``.

    Returns:
        list[MegatronModule]: List of DDP/FSDP wrapped model modules
    """
    if use_megatron_fsdp:
        DP = FullyShardedDataParallel
        if use_torch_fsdp2:
            raise ValueError("Using use_megatron_fsdp and use_torch_fsdp2 at the same time is not supported.")
    elif use_torch_fsdp2:
        assert HAVE_FSDP2, "Torch FSDP2 requires torch>=2.4.0"
        DP = TorchFullyShardedDataParallel
    else:
        DP = DistributedDataParallel


    if not use_torch_fsdp2:
        num_parameters = sum(p.nelement() for chunk in model for p in chunk.parameters())
        ddp_config.resolve_bucket_size(
            num_parameters=num_parameters, data_parallel_size=pg_collection.dp_cp.size()
        )

    compute_full_param_layout = None
    if DP is DistributedDataParallel:
        # Same layout decision as wrap_model_chunks_with_ddp() in megatron/training/training.py,
        # which handles the non-ModelBuilder path.
        compute_full_param_layout = configure_ddp_for_layer_wise_optimizer(
            model,
            ddp_config,
            use_layer_wise_distributed_optimizer=use_layer_wise_distributed_optimizer,
            layer_wise_param_layout=layer_wise_param_layout,
        )

    cuda_graph_impl = get_model_config(model[0]).cuda_graph_impl
    current_stream = torch.cuda.current_stream()
    if cuda_graph_impl in ("full_iteration", "local"):
        # DDP initialization must use the CUDA graph capture stream so its retained
        # AccumulateGrad nodes do not reference a different, non-capturing stream.
        ddp_stream = get_shared_capture_stream()
    elif cuda_graph_impl == "none":
        # Eager initialization is serialized with the current stream. A one-shot side stream
        # can leave cached blocks unavailable to later allocations on the current stream.
        ddp_stream = current_stream
    else:
        # Preserve a dedicated initialization stream for all other implementations.
        ddp_stream = torch.cuda.Stream()
    if ddp_stream is not current_stream:
        ddp_stream.wait_stream(current_stream)

    with torch.cuda.stream(ddp_stream):
        if use_torch_fsdp2:
            # TorchFSDP takes the one group it shards over: DP x CP, including the GTP-remat
            # axis when the collection has one.
            dp_init_kwargs = {"process_group": pg_collection.dp_cp_gtp_remat or pg_collection.dp_cp}
        else:
            dp_init_kwargs = {"pg_collection": pg_collection}

        # MFSDP v2 rejects ``disable_bucketing=True`` (see
        # FullyShardedDataParallelV2._validate_config) and does not use the classic
        # per-chunk disabling that the DDP/distributed-optimizer path relies on to size
        # only the first chunk's parameter layout. Each VPP chunk is sharded
        # independently over its own FsdpModule, so bucketing must stay enabled for every
        # chunk. Otherwise a multi-chunk (VPP) wrap sets ``disable_bucketing=True`` on
        # non-first chunks and fails validation.
        #
        # For MFSDP v2 the adapter joins whatever FsdpContext is already active and only
        # opens one when none is (see ``current_fully_shard_context``), so opening one
        # ambient context around the loop below puts every chunk of this call on the same
        # context, sharing communication streams and prefetch orders. Mirrors
        # wrap_model_chunks_with_ddp() in megatron/training/training.py.
        is_mfsdp_v2 = (
            DP is FullyShardedDataParallel or DP is FullyShardedDataParallelV2
        ) and ddp_config.megatron_fsdp_version == 2
        construction_context = (
            fully_shard_context(
                FsdpContext(
                    gradient_finalization_mode=GradientFinalizationMode.REDUCE_OUTER,
                    runtime_policy=RuntimePolicy(
                        autograd_completes_execution=False,
                        use_symmetric_memory=ddp_config.nccl_ub,
                        overlap_outer_communication=ddp_config.overlap_outer_communication,
                    )
                )
            )
            if is_mfsdp_v2
            else nullcontext()
        )
        wrapped_model = []
        with construction_context:
            for model_chunk_idx, model_chunk in enumerate(model):
                chunk_kwargs = dict(dp_init_kwargs)
                disable_bucketing = (
                    (model_chunk_idx > 0)
                    or overlap_param_gather_with_optimizer_step
                ) if not is_mfsdp_v2 else False

                # Pre-compute parameter layouts for the distributed optimizer.
                # Only pass to DDP; FSDP variants don't accept full_param_layout.
                if compute_full_param_layout is not None:
                    all_params = [
                        p for p in model_chunk.parameters() if p.requires_grad
                    ]
                    pp_rank = pg_collection.pp.rank()
                    effective_bucket_size = (
                        None
                        if disable_bucketing or pp_rank > 0
                        else ddp_config.bucket_size
                    )
                    # Size the layout by the group the optimizer actually shards over, which is
                    # the intra-instance group when there are several optimizer instances. Using
                    # the full dp_cp would report more shards than the reduce-scatter uses and
                    # leave the trailing shard of every bucket owned by no rank.
                    intra_dp_cp_group = getattr(pg_collection, "intra_dp_cp", None)
                    intra_expt_dp_group = getattr(pg_collection, "intra_expt_dp", None)
                    chunk_kwargs["full_param_layout"] = compute_full_param_layout(
                        all_params,
                        effective_bucket_size,
                        (
                            intra_dp_cp_group
                            if intra_dp_cp_group is not None
                            else pg_collection.dp_cp
                        ).size(),
                        ddp_config,
                        expert_data_parallel_world_size=(
                            intra_expt_dp_group
                            if intra_expt_dp_group is not None
                            else pg_collection.expt_dp
                        ).size(),
                    )

                wrapped_chunk = DP(
                    config=get_model_config(model_chunk),
                    ddp_config=ddp_config,
                    module=model_chunk,
                    disable_bucketing=disable_bucketing,
                    **chunk_kwargs,
                )
                wrapped_model.append(wrapped_chunk)
        model = wrapped_model

    # Ensure side-stream initialization completes before touching params on the current stream.
    if ddp_stream is not current_stream:
        current_stream.wait_stream(ddp_stream)

    # Broadcast params from data parallel src rank to other data parallel ranks.
    if data_parallel_random_init:
        for model_module in model:
            model_module.broadcast_params()

    return model


def build_virtual_pipeline_stages(
    build_model_func: Callable,
    pg_collection: ProcessGroupCollection,
    vp_size: int | None,
    model_type: ModelType = ModelType.encoder_or_decoder,
) -> list[MegatronModule]:
    """Build virtual pipeline stages if using virtual pipeline parallelism.

    Args:
        build_model_func: Function from ``ModelBuilder`` that builds a single stage of the model.
        pg_collection: Model communication process groups.
        vp_size: Virtual pipeline parallel size. If ``None`` or PP size is 1, a single stage is built.
        model_type: Deprecated flag, only used for backwards compatibility.

    Returns:
        List of model stages. Contains one entry per VP rank, or a single entry if VP is not enabled.
    """
    from megatron.core.pipeline_parallel.utils import (
        is_pp_first_stage,
        is_pp_last_stage,
        is_vp_first_stage,
        is_vp_last_stage,
    )

    pp_group = pg_collection.pp
    if pp_group.size() > 1 and vp_size is not None:
        # Create multiple model stages for virtual pipeline
        model_list = []
        for i in range(vp_size):
            pre_process = is_vp_first_stage(vp_stage=i, vp_size=vp_size) and is_pp_first_stage(pp_group)
            post_process = is_vp_last_stage(vp_stage=i, vp_size=vp_size) and is_pp_last_stage(pp_group)
            model = build_model_func(
                pg_collection,
                pre_process=pre_process,
                post_process=post_process,
                vp_stage=i,
            )
            model.model_type = model_type
            model_list.append(model)
    else:
        # Single stage, no VP
        pre_process = is_pp_first_stage(pp_group)
        post_process = is_pp_last_stage(pp_group)
        model = build_model_func(pg_collection, pre_process=pre_process, post_process=post_process)
        model.model_type = model_type
        model_list = [model]

    return model_list


def to_empty_if_meta_device(module: torch.nn.Module, *, device: torch.device, recurse=True):
    """Move tensors to device if not meta device; otherwise materialize with empty_like().

    Officially, torch suggests to_empty() for meta device materialization. Under the hood,
    torch.empty_like() is applied to all parameters or buffers (see _apply). This may
    accidently overwrite buffers with precomputed values during construction. Given the
    goal is to only materialize those tensors on meta device, this function checks the
    device first and only move the tensor to the destination if it is not on meta device.

    Args:
        module: The target module to apply this transformation.
        device: The desired device of the parameters
            and buffers in this module.
        recurse: Whether parameters and buffers of submodules should
            be recursively moved to the specified device.
    """

    def _empty_like_if_meta(tensor: torch.Tensor, *, device: torch.device):
        if tensor.device == torch.device("meta"):
            return torch.empty_like(tensor, device=device)
        else:
            return tensor.to(device)

    return module._apply(lambda t: _empty_like_if_meta(t, device=device), recurse=recurse)
