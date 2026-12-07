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
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.layer_wise_optimizer import (
    LayerWiseDistributedOptimizer,
    tag_params_for_buffer_routing,
)

try:
    from megatron.core.distributed import TorchFullyShardedDataParallel

    HAVE_FSDP2 = True
except ImportError:
    HAVE_FSDP2 = False

from megatron.core.enums import ModelType
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import MegatronModule, TransformerConfig
from megatron.core.transformer.module import Float16Module
from megatron.core.utils import (
    get_logical_num_parameters,
    get_model_config,
    get_pg_rank,
    get_pg_size,
)

try:
    from megatron.core.fp8_utils import correct_amax_history_if_needed
except ImportError:
    correct_amax_history_if_needed = None

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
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
    use_layer_wise_param_layout: bool | None = None,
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
        mixed_precision_wrapper: Mixed precision wrapper applied per model stage, e.g. ``Float16Module``.
            Pass ``None`` to skip.
        pre_wrap_hook: Hook applied to the model stage list before any wrapping.
        model_type: Deprecated flag, only used for backwards compatibility.
        use_layer_wise_distributed_optimizer: Whether DDP should route and lay out
            parameters for the layer-wise distributed optimizer.
        use_layer_wise_param_layout: Optional LayerWise layout request kept for API
            parity with main's ModelBuilder path. ``ddp_config.use_layer_wise_param_layout``
            is the single layout source (True: padded, False: compact). ``None`` defers to
            it; with DDP and the layer-wise distributed optimizer, an explicit value that
            disagrees with it raises ``ValueError``.

    Returns:
        List of model stages, wrapped and ready for distributed training.
    """
    if wrap_with_ddp and not ddp_config:
        raise ValueError("ddp_config is required when wrap_with_ddp is True")

    vp_size = transformer_config.virtual_pipeline_model_parallel_size
    init_model_with_meta_device = transformer_config.init_model_with_meta_device
    if init_model_with_meta_device:
        with torch.device("meta"):
            model_list = build_virtual_pipeline_stages(
                build_model_func, pg_collection, vp_size, model_type
            )
    else:
        model_list = build_virtual_pipeline_stages(
            build_model_func, pg_collection, vp_size, model_type
        )

    # Apply pre wrap hooks
    if pre_wrap_hook is not None:
        if not callable(pre_wrap_hook):
            raise TypeError("pre_wrap_hook must be a callable")
        _model = pre_wrap_hook(model_list)
        if _model is not None:
            model_list = _model
        else:
            logger.warning("Final pre wrap hook returned None, skipping pre wrap hooks.")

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
        use_layer_wise_param_layout=use_layer_wise_param_layout,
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
    use_layer_wise_param_layout: bool | None = None,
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
        mixed_precision_wrapper: Mixed precision wrapper applied per model stage, e.g. ``Float16Module``.
            Pass ``None`` to skip.
        use_layer_wise_distributed_optimizer: Whether DDP should route and lay out
            parameters for the layer-wise distributed optimizer.
        use_layer_wise_param_layout: Optional LayerWise layout request kept for API
            parity with main's ModelBuilder path. ``ddp_config.use_layer_wise_param_layout``
            is the single layout source (True: padded, False: compact). ``None`` defers to
            it; with DDP and the layer-wise distributed optimizer, an explicit value that
            disagrees with it raises ``ValueError``.

    Returns:
        List of model chunks, wrapped and ready for distributed training.
    """
    if wrap_with_ddp and not ddp_config:
        raise ValueError("ddp_config is required when wrap_with_ddp is True")

    init_model_with_meta_device = transformer_config.init_model_with_meta_device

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
    if not use_torch_fsdp2 and not use_cpu_initialization and not init_model_with_meta_device:
        for model_module in model_list:
            model_module.cuda(torch.cuda.current_device())

    model_list = _wrap_with_mp_wrapper(model_list, transformer_config, mixed_precision_wrapper)

    # Materialize tensors on meta device (GPU allocation) if not using FSDP2 and not using Megatron FSDP.
    if init_model_with_meta_device and not use_torch_fsdp2 and not use_megatron_fsdp:
        model_list = [
            to_empty_if_meta_device(model_module, device=torch.device("cuda"))
            for model_module in model_list
        ]

    if correct_amax_history_if_needed is not None:
        correct_amax_history_if_needed(model_list)

    if getattr(transformer_config, "loop_schedule", None) == "contiguous":
        from megatron.core.transformer.loop.core_replica import CorePipelineReplica
        from megatron.core.utils import get_attr_wrapped_model

        if ddp_config is not None and (
            ddp_config.overlap_grad_reduce
            or ddp_config.overlap_param_gather
            or ddp_config.param_name_patterns_for_fp32_local_accumulation
        ):
            raise ValueError(
                "Contiguous tied PP requires synchronous DP gradient/parameter sync "
                "and a uniform local gradient dtype."
            )
        for chunk in model_list:
            decoder = get_attr_wrapped_model(chunk, "decoder")
            layers = decoder.loop_shared_core_layers
            decoder.loop_core_replica = (
                CorePipelineReplica(
                    layers,
                    pg_collection.pp,
                    grad_reduce_in_fp32=bool(ddp_config and ddp_config.grad_reduce_in_fp32),
                )
                if layers
                else None
            )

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
            use_layer_wise_param_layout=use_layer_wise_param_layout,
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
                sum(
                    [
                        sum([p.nelement() for p in model_module.parameters()])
                        for model_module in model
                    ]
                ),
            ),
            flush=True,
        )
        message = logical_num_params_message(model, pg_collection)
        if message is not None:
            print(message, flush=True)


def logical_num_params_message(
    model: list[MegatronModule], pg_collection: ProcessGroupCollection
) -> str | None:
    """The rank-0 line with the whole model's parameter count, or None where it is undefined.

    The count is ``get_logical_num_parameters`` of the chunks as built: dense parameters once,
    routed experts times the EP size. Only expert parallelism may split the parameters (TP, PP
    and expert TP of size 1, no GTP-sharded parameter); the line then equals the EP-1 per-rank
    count at any EP size.

    Args:
        model: The model chunks as built (before any DDP / FSDP wrapper).
        pg_collection: The process groups the chunks were built with.
    """
    ep_group = getattr(pg_collection, "ep", None)
    ep_size = None if ep_group is None else get_pg_size(ep_group)
    logical = get_logical_num_parameters(
        model,
        expert_model_parallel_size=ep_size,
        tensor_model_parallel_size=get_pg_size(getattr(pg_collection, "tp", None)),
        pipeline_model_parallel_size=get_pg_size(getattr(pg_collection, "pp", None)),
        expert_tensor_parallel_size=get_pg_size(getattr(pg_collection, "expt_tp", None)),
    )
    if logical is None:
        return None
    return (
        f" > logical number of parameters (dense once, routed experts x EP {ep_size or 1}): "
        f"{logical}"
    )


def _wrap_with_mp_wrapper(
    model_list: list[MegatronModule],
    transformer_config: TransformerConfig,
    mixed_precision_wrapper: Callable[[Any, MegatronModule], MegatronModule] | None = Float16Module,
) -> list[MegatronModule]:
    fp16 = transformer_config.fp16
    bf16 = transformer_config.bf16
    if (fp16 or bf16) and mixed_precision_wrapper is not None:
        model_list = [
            mixed_precision_wrapper(transformer_config, model_module) for model_module in model_list
        ]

        # Maintain expert bias in float32 wrapped in Float16Module
        for model_module in model_list:
            for submodule in model_module.modules():
                if hasattr(submodule, "_maintain_float32_expert_bias"):
                    submodule._maintain_float32_expert_bias()

    return model_list


def _check_layer_wise_param_layout_arg(
    use_layer_wise_param_layout: bool | None, ddp_config: DistributedDataParallelConfig
) -> None:
    """Reject an explicit LayerWise layout request that disagrees with ``ddp_config``.

    ``ddp_config.use_layer_wise_param_layout`` selects the padded (True) or compact (False)
    LayerWise layout inside ``compute_full_param_layout``. Main's ModelBuilder path selects it
    with the ``use_layer_wise_param_layout`` argument instead, so a caller ported from main
    must not silently receive the other layout.
    """
    if use_layer_wise_param_layout is None:
        return
    configured = ddp_config.use_layer_wise_param_layout
    if bool(use_layer_wise_param_layout) != bool(configured):
        raise ValueError(
            f"use_layer_wise_param_layout={use_layer_wise_param_layout} disagrees with "
            f"ddp_config.use_layer_wise_param_layout={configured}. The LayerWise parameter "
            "layout is selected only by ddp_config.use_layer_wise_param_layout "
            "(--use-layer-wise-param-layout); set it there or leave this argument as None."
        )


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
    use_layer_wise_param_layout: bool | None = None,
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
        use_layer_wise_distributed_optimizer: Whether to use the layer-wise
            distributed optimizer parameter routing and layout.
        use_layer_wise_param_layout: Optional LayerWise layout request kept for API
            parity with main's ModelBuilder path. ``ddp_config.use_layer_wise_param_layout``
            is the single layout source (True: padded, False: compact). ``None`` defers to
            it; with DDP and the layer-wise distributed optimizer, an explicit value that
            disagrees with it raises ``ValueError``.

    Returns:
        list[MegatronModule]: List of DDP/FSDP wrapped model modules
    """
    if use_megatron_fsdp:
        DP = FullyShardedDataParallel
        if use_torch_fsdp2:
            raise ValueError(
                "Using use_megatron_fsdp and use_torch_fsdp2 at the same time is not supported."
            )
    elif use_torch_fsdp2:
        assert HAVE_FSDP2, "Torch FSDP2 requires torch>=2.4.0"
        DP = TorchFullyShardedDataParallel
    else:
        DP = DistributedDataParallel

    compute_layout = None
    if DP is DistributedDataParallel:
        if use_layer_wise_distributed_optimizer:
            _check_layer_wise_param_layout_arg(use_layer_wise_param_layout, ddp_config)
            # LayerWise (Muon) manages matrix parameters as whole tensors while
            # sibling Adam parameters use byte-sharded DistOpt buffers. Tag before
            # DDP groups parameters into buffers and force reduce-scatter for the
            # sibling DistOpt buffers.
            ddp_config.use_distributed_optimizer = True
            tag_params_for_buffer_routing(model)
            compute_layout = LayerWiseDistributedOptimizer.compute_full_param_layout
        elif ddp_config.use_distributed_optimizer:
            compute_layout = DistributedOptimizer.compute_full_param_layout

    if not use_torch_fsdp2:
        num_parameters = sum(p.nelement() for chunk in model for p in chunk.parameters())
        ddp_config.resolve_bucket_size(
            num_parameters=num_parameters, data_parallel_size=pg_collection.dp_cp.size()
        )

    cuda_graph_impl = get_model_config(model[0]).cuda_graph_impl
    current_stream = torch.cuda.current_stream()
    if cuda_graph_impl == "full_iteration":
        # DDP initialization must use the full-iteration capture stream so its retained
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
        dp_init_kwargs = {}
        if not use_torch_fsdp2:
            dp_init_kwargs["pg_collection"] = pg_collection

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
                    runtime_policy=RuntimePolicy(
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
                    ((model_chunk_idx > 0) or overlap_param_gather_with_optimizer_step)
                    if not is_mfsdp_v2
                    else False
                )

                # Pre-compute parameter layouts for the distributed optimizer.
                # Only pass to DDP; FSDP variants don't accept full_param_layout.
                if compute_layout is not None:
                    all_params = [p for p in model_chunk.parameters() if p.requires_grad and not getattr(p, "loop_core_replica", False)]
                    pp_rank = pg_collection.pp.rank()
                    effective_bucket_size = (
                        None if disable_bucketing or pp_rank > 0 else ddp_config.bucket_size
                    )
                    # Size the layout by the group the optimizer actually shards over, which is
                    # the intra-instance group when there are several optimizer instances. Using
                    # the full dp_cp would report more shards than the reduce-scatter uses and
                    # leave the trailing shard of every bucket owned by no rank.
                    intra_dp_cp_group = getattr(pg_collection, "intra_dp_cp", None)
                    intra_expt_dp_group = getattr(pg_collection, "intra_expt_dp", None)
                    chunk_kwargs["full_param_layout"] = compute_layout(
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
            pre_process = is_vp_first_stage(vp_stage=i, vp_size=vp_size) and is_pp_first_stage(
                pp_group
            )
            post_process = is_vp_last_stage(vp_stage=i, vp_size=vp_size) and is_pp_last_stage(
                pp_group
            )
            model = build_model_func(
                pg_collection, pre_process=pre_process, post_process=post_process, vp_stage=i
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
