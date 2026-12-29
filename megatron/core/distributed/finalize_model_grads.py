# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
from functools import partial
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import (
    uneven_dtensor_to_full_tensor,
)

try:
    from torch.distributed._tensor import DTensor, distribute_tensor

    HAVE_DTENSOR = True
except ImportError:
    HAVE_DTENSOR = False

from megatron.core.extensions.transformer_engine import mark_qb_bin_bounds_validated
from megatron.core.pipeline_parallel.utils import (
    get_pp_last_rank,
    is_pp_first_stage,
    is_pp_last_stage,
)
from megatron.core.process_groups_config import ProcessGroupCollection

from .. import parallel_state
from ..transformer.moe.moe_utils import (
    get_updated_expert_bias,
    get_updated_expert_bias_with_quantile,
)
from ..transformer.transformer_config import TransformerConfig
from ..utils import (
    get_attr_wrapped_model,
    get_model_config,
    get_pg_size,
    get_tensor_model_parallel_group_if_none,
)

logger = logging.getLogger(__name__)


def _get_main_grad_attr(param: torch.nn.Parameter):
    if hasattr(param, "main_grad"):
        return "main_grad"
    return "grad"


def _unshard_if_dtensor(tensor: Union[torch.Tensor, "DTensor"]) -> torch.Tensor:
    """
    Unshards the input tensor if it is a DTensor and otherwise returns the
    tensor unmodified.

    Args:
        tensor (Union[torch.Tensor, DTensor]): The tensor to potentially unshard.

    Returns:
        An unsharded version of the input tensor if it is a DTensor, or the
        input tensor unmodified if it is not a DTensor.
    """
    if HAVE_DTENSOR and isinstance(tensor, DTensor):
        unsharded_tensor = tensor.full_tensor()
        for k, v in vars(tensor).items():
            setattr(unsharded_tensor, k, v)
        return unsharded_tensor
    return tensor


def _reshard_if_dtensor(
    tensor_to_shard: torch.Tensor, reference_tensor: Union[torch.Tensor, "DTensor"]
) -> Union[torch.Tensor, "DTensor"]:
    """
    Reshards the input tensor to match the sharding configuration of the
    reference tensor if the reference tensor is a DTensor. Otherwise, returns
    the reference tensor unmodified.

    Args:
        tensor_to_shard (torch.Tensor): The tensor to be potentially sharded.
        reference_tensor (Union[torch.Tensor, DTensor]): The reference tensor
            for the sharding configuration.

    Returns:
        Union[torch.Tensor, DTensor]: The sharded tensor matching the reference tensor's
        configuration, or the reference tensor itself if it is not a DTensor.
    """
    if HAVE_DTENSOR and isinstance(reference_tensor, DTensor):
        sharded_tensor = distribute_tensor(
            tensor_to_shard,
            device_mesh=reference_tensor.device_mesh,
            placements=reference_tensor.placements,
        )
        for k, v in vars(reference_tensor).items():
            setattr(sharded_tensor, k, v)
        return sharded_tensor
    return reference_tensor


def _allreduce_conditional_embedding_grads(
    model: List[torch.nn.Module],
    config: TransformerConfig,
    pp_group: Optional[torch.distributed.ProcessGroup] = None,
):
    """
    All-reduce conditional embedding grads.

    Reduce grads across all the pp stages to ensure that parameters of the conditional embedders
    (e.g., timestep embedder, FPS embedder, label embedder) stay in sync.
    This is for the models with replicated embedders on each PP / VPP rank, like diffusion models.
    """
    if pp_group is None:
        pp_group = parallel_state.get_pipeline_model_parallel_group()

    if pp_group.size() > 1 and getattr(config, "has_cond_embedder", False):
        grads_dict = {}
        for model_chunk in model:
            for name, param in get_attr_wrapped_model(model_chunk, 'named_parameters')():
                if param.requires_grad and getattr(param, 'pipeline_parallel', False):
                    grad = param.main_grad
                    if name in grads_dict:
                        # Add all the virtual PP rank's gradients to
                        # the first local virtual PP rank.
                        grads_dict[name][0].add_(grad)
                        # Append to the end for later update after cross-rank reduce.
                        grads_dict[name].append(grad)
                    else:
                        grads_dict[name] = [grad]
        if grads_dict:
            # All-reduce the gradient on the first VPP rank.
            grads = [param_grad[0] for _, param_grad in grads_dict.items()]
            coalesced = _flatten_dense_tensors(grads)
            torch.distributed.all_reduce(coalesced, group=pp_group)
            for buf, synced in zip(grads, _unflatten_dense_tensors(coalesced, grads)):
                buf.copy_(synced)

            # Update the gradients on other VPP ranks.
            for grads in grads_dict.values():
                for grad in grads[1:]:
                    grad.copy_(grads[0])


def _get_shared_word_embedding_weight(
    model_module: torch.nn.Module, config: TransformerConfig
) -> Optional[torch.nn.Parameter]:
    """Return the shared word-embedding weight if it is duplicated across stages.

    Args:
        model_module: The model module from which to extract the
            word-embedding weight.
        config: Transformer config.

    Returns:
        The shared embedding or output weight if available; otherwise ``None``.
    """
    # Only reduce if weights are duplicated across stages.
    if model_module.share_embeddings_and_output_weights or getattr(config, 'mtp_num_layers', 0):
        return model_module.shared_embedding_or_output_weight()
    return None


def _get_position_embedding_weight(model_module: torch.nn.Module) -> torch.nn.Parameter:
    """Return the position-embedding weight tensor from the given model module.

    Args:
        model_module: The model module that owns the
            position-embedding parameter.

    Returns:
        The position-embedding weight tensor.
    """
    return getattr(model_module, 'position_embeddings').weight  # type: ignore[attr-defined]


def _allreduce_word_embedding_grads(
    model: List[torch.nn.Module],
    config: TransformerConfig,
    embd_group: Optional[torch.distributed.ProcessGroup] = None,
    pp_group: Optional[torch.distributed.ProcessGroup] = None,
    force_all_reduce: Optional[bool] = False,
):
    """All-reduce word-embedding gradients across the first and last PP stages.

    This ensures that the ``word_embeddings`` parameters stay in sync when they
    are shared between the input and output layers.

    When the embedding's grad bucket is reduce-scattered by the distributed optimizer and
    ``force_all_reduce`` is False, only this rank's distributed-optimizer shard of
    ``main_grad`` (the only part the optimizer reads) is all-reduced across stages; the rest
    keeps what the data-parallel reduce-scatter left there. Callers that need the whole
    gradient synced, after a data-parallel all-reduce, must pass ``force_all_reduce=True``.

    Args:
        model: A list containing the pipeline chunks
            that constitute the model on the current rank (including any
            virtual pipeline chunks).
        config: Transformer configuration. Used for edge
            cases like MTP where embeddings might be shared differently.
        embd_group: The process
            group over which to all-reduce the word-embedding gradients. If
            ``None``, it will be looked up based on the current pipeline model
            parallel group.
        pp_group: The pipeline
            parallel process group used to identify first/last stages. If
            ``None``, it will be looked up.
        force_all_reduce: Whether the data-parallel grad sync was forced to all-reduce
            (e.g. to save full wgrads). The whole gradient is then all-reduced across
            stages instead of only this rank's distributed-optimizer shard.
    """
    if embd_group is None:
        embd_group = parallel_state.get_embedding_group(check_initialized=False)
        if get_pg_size(embd_group) > 1:
            assert pp_group is None
            pp_group = parallel_state.get_pipeline_model_parallel_group()

    _allreduce_embedding_grad(
        model,
        embd_group,
        pp_group,
        partial(_get_shared_word_embedding_weight, config=config),
        config=config,
        shard_for_distributed_optimizer=not force_all_reduce,
    )


def _full_embedding_grad(orig_grad):
    """Expand an MFSDP v2 uneven (flat-buffer) sharded embedding grad to the full logical gradient.

    MFSDP v2 shards the shared word embedding with uneven (flat-buffer) offsets, and different
    PP stages can hold the same logical slice at different flat-buffer offsets with different local
    shard shapes. ``uneven_dtensor_to_full_tensor`` gathers each rank's chunk metadata and local
    buffer and reconstructs the full logical gradient in a canonical (uniform-row) layout so that
    position ``i`` denotes the same logical element on every rank; only then can a cross-stage
    all-reduce combine matching elements.
    """
    return uneven_dtensor_to_full_tensor(orig_grad) if orig_grad is not None else None


def _copy_embedding_grad_back(orig_grad, full_grad):
    """Copy this rank's logical slice from the full gradient back into its shard's local tensor.

    After the all-reduce, ``full_grad`` holds the accumulated logical gradient in canonical layout.
    Each rank owns a contiguous slice (the chunk ``orig_grad.__create_chunk_list__()[0]``) in its
    own flattened shard, located by ``offsets``/``sizes``; copying that slice back into
    ``orig_grad._local_tensor`` restores the stage's local shard without changing the (identical)
    contents on other ranks.
    """
    chunk = orig_grad.__create_chunk_list__()[0]
    local_slice = tuple(
        slice(offset, offset + size) for offset, size in zip(chunk.offsets, chunk.sizes)
    )
    orig_grad._local_tensor.copy_(full_grad[local_slice])


# Fields of the per-rank layout of the shared embedding gradient that the embedding group
# compares before all-reducing only part of it. ``eligible`` is 1 for a reduce-scattered
# distributed-optimizer bucket, 0 for any other gradient and -1 for an invalid bucket layout.
# ``reduced_start``/``reduced_end`` is the part of the gradient this rank holds reduced across
# data-parallel ranks, which is the whole gradient when ``eligible`` is 0.
_EMBEDDING_GRAD_SHARD_LAYOUT_FIELDS = (
    'eligible',
    'bucket_numel',
    'param_start',
    'param_end',
    'dist_opt_rank',
    'dist_opt_size',
    'reduced_start',
    'reduced_end',
)


def _get_distributed_optimizer_shard_range(
    param_start: int, param_end: int, bucket_numel: int, shard_rank: int, num_shards: int
) -> Tuple[int, int]:
    """Return the part of a param that lies in this rank's distributed-optimizer shard.

    The distributed optimizer splits each (padded) grad bucket into ``num_shards`` equal
    contiguous shards and reduce-scatters the bucket, so after the data-parallel grad sync
    only shard ``shard_rank`` holds reduced gradients, and it is the only part the optimizer
    reads (see ``DistributedOptimizer._build_model_gbuf_range``).

    Args:
        param_start (int): Start of the param's element range inside its bucket.
        param_end (int): End (exclusive) of the param's element range inside its bucket.
        bucket_numel (int): Number of elements in the padded bucket.
        shard_rank (int): This rank's index in the group the bucket is reduce-scattered over.
        num_shards (int): Size of that group.

    Returns:
        ``(start, end)`` in the param's flattened element coordinates. ``start == end``
        when the param does not intersect this rank's shard.
    """
    if num_shards <= 0 or bucket_numel % num_shards != 0:
        raise ValueError(
            f"Bucket of {bucket_numel} elements cannot be split into {num_shards} equal shards"
        )
    if not 0 <= shard_rank < num_shards:
        raise ValueError(f"Shard rank {shard_rank} is out of range for {num_shards} shards")
    if not 0 <= param_start <= param_end <= bucket_numel:
        raise ValueError(
            f"Param range [{param_start}, {param_end}) is outside the bucket of "
            f"{bucket_numel} elements"
        )
    shard_numel = bucket_numel // num_shards
    shard_start = shard_rank * shard_numel
    start = max(param_start, shard_start)
    end = min(param_end, shard_start + shard_numel)
    if end <= start:
        return 0, 0
    return start - param_start, end - param_start


def _get_local_embedding_grad_shard_layout(
    model_chunk: torch.nn.Module, weight: torch.nn.Parameter, grad: torch.Tensor
) -> Tuple[Tuple[int, ...], Optional[str]]:
    """Describe this rank's distributed-optimizer shard of the shared embedding gradient.

    Returns:
        A tuple ordered like ``_EMBEDDING_GRAD_SHARD_LAYOUT_FIELDS`` and, when ``eligible`` is
        -1, why the bucket layout is invalid (else ``None``). The layout is never rejected by
        raising here, so that every rank of the embedding group still reaches the all-gather
        of the layouts and they all raise together.
    """
    not_eligible = (0, 0, 0, 0, 0, 0, 0, grad.numel()), None
    if HAVE_DTENSOR and isinstance(grad, DTensor):
        return not_eligible
    param_to_bucket_group = getattr(model_chunk, 'param_to_bucket_group', None)
    if param_to_bucket_group is None or weight not in param_to_bucket_group:
        return not_eligible
    bucket_group = param_to_bucket_group[weight]
    # Read the flag from the weight's own bucket group, not the model chunk: the LayerWise
    # (Muon) optimizer forces the chunk-level flag on while its own buffers are all-reduced.
    if not bucket_group.ddp_config.use_distributed_optimizer:
        return not_eligible
    # Spare ranks under non-uniform TP skip the data-parallel reduce-scatter.
    ntp_config = getattr(bucket_group, 'ntp_config', None)
    if ntp_config is not None and ntp_config.tp_spares > 0:
        return not_eligible
    bucket = bucket_group.param_to_bucket[weight]
    param_start, param_end = bucket.param_to_index[weight]
    if grad.numel() != param_end - param_start or not grad.is_contiguous():
        return not_eligible
    bucket_numel = bucket.grad_data.numel()
    dist_opt_rank = bucket_group.intra_distributed_optimizer_instance_rank
    dist_opt_size = bucket_group.intra_distributed_optimizer_instance_size
    layout = (bucket_numel, param_start, param_end, dist_opt_rank, dist_opt_size)
    try:
        reduced_start, reduced_end = _get_distributed_optimizer_shard_range(
            param_start, param_end, bucket_numel, dist_opt_rank, dist_opt_size
        )
    except ValueError as error:
        return (-1, *layout, 0, 0), str(error)
    return (1, *layout, reduced_start, reduced_end), None


def _select_embedding_grad_shard_range(
    layouts: List[Tuple[int, ...]],
    grad_numel: int,
    group_ranks: List[int],
    local_error: Optional[str] = None,
) -> Optional[Tuple[int, int]]:
    """Pick the slice of the shared embedding gradient that the embedding group all-reduces.

    Each rank's optimizer reads exactly the part of the gradient that the rank holds reduced
    across data-parallel ranks. If that part is the same on every rank of the group, the
    ranks all-reduce it alone. If it differs, some rank reads elements that a partner never
    reduced, which the full all-reduce got wrong too, so this raises. The result depends only
    on ``layouts``, which every rank of the group has, so all of them pick the same slice or
    all of them raise.

    Args:
        layouts (List[Tuple[int, ...]]): Every group rank's layout, ordered like
            ``_EMBEDDING_GRAD_SHARD_LAYOUT_FIELDS``.
        grad_numel (int): Number of elements of the gradient.
        group_ranks (List[int]): Global ranks of the group, for the error message.
        local_error (str, optional): Why this rank's bucket layout is invalid, if it is.

    Returns:
        ``None`` to all-reduce the whole gradient, else ``(start, end)`` into its flattened
        view, which is empty when no rank holds any of the gradient reduced.
    """
    reduced_ranges = {tuple(layout[-2:]) for layout in layouts}
    if len(reduced_ranges) == 1 and all(layout[0] >= 0 for layout in layouts):
        reduced_range = reduced_ranges.pop()
        return None if reduced_range == (0, grad_numel) else reduced_range

    details = '; '.join(
        f"rank {rank}: "
        + ', '.join(
            f"{name}={value}" for name, value in zip(_EMBEDDING_GRAD_SHARD_LAYOUT_FIELDS, layout)
        )
        for rank, layout in zip(group_ranks, layouts)
    )
    message = (
        "The shared embedding gradient has different distributed-optimizer layouts across "
        f"the embedding group ({details}), so its ranks hold different parts of it reduced "
        "across data-parallel ranks. Every stage holding the shared embedding must keep it "
        "in a distributed-optimizer bucket of its own (the `shared_embedding` param "
        "attribute) with the same numel and data-parallel size."
    )
    if local_error is not None:
        message += f" This rank's bucket layout is invalid: {local_error}"
    raise RuntimeError(message)


def _get_embedding_grad_shard_range(
    model_chunk: torch.nn.Module,
    weight: torch.nn.Parameter,
    grad: torch.Tensor,
    embd_group: torch.distributed.ProcessGroup,
) -> Optional[Tuple[int, int]]:
    """Return the slice of the shared embedding gradient to all-reduce across stages.

    After the data-parallel reduce-scatter only this rank's distributed-optimizer shard of
    the gradient is reduced and read by the optimizer, so the cross-stage all-reduce only
    needs that shard. Every rank of ``embd_group`` must all-reduce the same slice, so the
    layouts are compared across the group once (it needs a host sync, so never inside CUDA
    graph capture; see ``_select_embedding_grad_shard_range``) and the result is cached on
    ``model_chunk``.

    Returns:
        ``None`` to all-reduce the whole gradient, else ``(start, end)`` into its flattened
        view (possibly empty).
    """
    cache = getattr(model_chunk, '_embedding_grad_shard_ranges', None)
    if cache is None:
        cache = {}
        model_chunk._embedding_grad_shard_ranges = cache
    if weight in cache:
        return cache[weight]

    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        # Every embedding-group rank captures the same step without a cached layout, so all
        # of them fall back to the full all-reduce here.
        logger.warning(
            "Shared embedding grad layout was not checked before CUDA graph capture; "
            "all-reducing the whole embedding gradient across pipeline stages."
        )
        return None

    local_layout, local_error = _get_local_embedding_grad_shard_layout(model_chunk, weight, grad)
    local_tensor = torch.tensor(local_layout, dtype=torch.int64, device=grad.device)
    gathered = [torch.empty_like(local_tensor) for _ in range(get_pg_size(embd_group))]
    torch.distributed.all_gather(gathered, local_tensor, group=embd_group)
    shard_range = _select_embedding_grad_shard_range(
        [tuple(tensor.tolist()) for tensor in gathered],
        grad.numel(),
        torch.distributed.get_process_group_ranks(embd_group),
        local_error,
    )
    cache[weight] = shard_range
    return shard_range


def _allreduce_embedding_grad(
    model: List[torch.nn.Module],
    embd_group: torch.distributed.ProcessGroup,
    pp_group: torch.distributed.ProcessGroup,
    weight_getter: Callable[[torch.nn.Module], Optional[torch.nn.Parameter]],
    skip_if_none: bool = True,
    config: TransformerConfig = None,
    shard_for_distributed_optimizer: bool = False,
):
    """Unified helper to all-reduce embedding parameters across pipeline stages.

    Args:
        model (List[torch.nn.Module]): A list of model chunks (PP/VPP).
        embd_group (torch.distributed.ProcessGroup): The process group over which to reduce.
        pp_group (torch.distributed.ProcessGroup): The pipeline parallel process group for
            first/last stage detection.
        weight_getter (Callable[[torch.nn.Module], Optional[torch.nn.Parameter]]): A function
            that takes the *pre-process* model chunk and returns the parameter to be reduced
            (or ``None`` if not applicable).
        skip_if_none (bool, optional): If True, quietly returns when the parameter or its
            gradient is ``None``. Defaults to True.
        shard_for_distributed_optimizer (bool, optional): If True and the parameter's grad
            bucket was reduce-scattered by the distributed optimizer, all-reduce only this
            rank's shard of the gradient; the rest keeps what the reduce-scatter left there.
            Defaults to False.
    """

    if (
        # embd_group can be None in cases there is no embd_group
        # get_pg_size(embd_group) will return 1 and the all-reduce will be skipped.
        get_pg_size(embd_group) > 1
        and torch.distributed.get_rank() in torch.distributed.get_process_group_ranks(embd_group)
    ):

        if is_pp_first_stage(pp_group):
            model_module = model[0]
        elif is_pp_last_stage(pp_group):
            model_module = model[-1]
        elif getattr(config, 'mtp_num_layers', None) is not None and config.mtp_num_layers > 0:
            # Embedding for MTP layers is in the last virtual pipeline model parallel stage.
            model_module = model[-1]
        else:  # We do not support an interleaved schedule for models with encoders yet.
            model_module = model[0]

        model_chunk = model_module
        ddp_config = model_module.ddp_config
        model_module = get_attr_wrapped_model(model_module, 'pre_process', return_model_obj=True)

        weight = weight_getter(model_module)
        if weight is None and skip_if_none:
            return

        grad_attr = _get_main_grad_attr(weight)
        orig_grad = getattr(weight, grad_attr)
        if ddp_config.use_megatron_fsdp:
            # Expand the uneven (flat-buffer) sharded embedding grad to the full logical gradient
            # so the cross-stage all-reduce below combines matching rows (see _full_embedding_grad).
            grad = _full_embedding_grad(orig_grad)
        else:
            grad = _unshard_if_dtensor(orig_grad)
        # When the embedding is frozen, the grad is None.
        if grad is None and skip_if_none:
            return

        shard_range = None
        if (
            shard_for_distributed_optimizer
            and getattr(ddp_config, 'use_distributed_optimizer', False)
            and not ddp_config.use_megatron_fsdp
            and not getattr(model_chunk, 'force_all_reduce', False)
        ):
            shard_range = _get_embedding_grad_shard_range(
                model_chunk, weight, orig_grad, embd_group
            )
        if shard_range is None:
            torch.distributed.all_reduce(grad, group=embd_group)
        elif shard_range[1] > shard_range[0]:
            torch.distributed.all_reduce(
                grad.view(-1)[shard_range[0] : shard_range[1]], group=embd_group
            )
        if ddp_config.use_megatron_fsdp:
            _copy_embedding_grad_back(orig_grad, grad)
        else:
            setattr(weight, grad_attr, _reshard_if_dtensor(grad, orig_grad))


def _allreduce_position_embedding_grads(
    model: List[torch.nn.Module],
    config: TransformerConfig,
    pos_emb_group: torch.distributed.ProcessGroup,
    pp_group: torch.distributed.ProcessGroup,
):
    """
    All-reduce position_embeddings grad across encoder and decoder stages to ensure that position
    embeddings parameters stay in sync.
    """

    _allreduce_embedding_grad(
        model, pos_emb_group, pp_group, _get_position_embedding_weight, skip_if_none=False
    )


def _allreduce_router_grads(model: List[torch.nn.Module], config: TransformerConfig):
    """
    All-reduce router grads.

    Reduce grads across all the pp stages to ensure that parameters of the router stay in sync.
    """

    if parallel_state.get_pipeline_model_parallel_world_size() > 1:
        grads_dict: Dict[str, List[torch.Tensor]] = {}
        for model_chunk in model:
            for name, param in get_attr_wrapped_model(model_chunk, 'named_parameters')():
                if param.requires_grad and getattr(param, 'flextron_router_pp_sync', False):
                    grad = param.main_grad
                    if name in grads_dict:
                        # Add all the virtual PP rank's gradients to
                        # the first local virtual PP rank.
                        grads_dict[name][0].add_(grad)
                        # Append to the end for later update after cross-rank reduce.
                        grads_dict[name].append(grad)
                    else:
                        grads_dict[name] = [grad]

        if grads_dict:
            # All-reduce the gradient on the first VPP rank.
            grads = [param_grad[0] for _, param_grad in grads_dict.items()]
            coalesced = _flatten_dense_tensors(grads)
            torch.distributed.all_reduce(
                coalesced, group=parallel_state.get_pipeline_model_parallel_group()
            )
            for buf, synced in zip(grads, _unflatten_dense_tensors(coalesced, grads)):
                buf.copy_(synced)

            # Update the gradients on other VPP ranks.
            for grads in grads_dict.values():
                for grad in grads[1:]:
                    grad.copy_(grads[0])


def reset_model_temporary_tensors(config: TransformerConfig, model: List[torch.nn.Module]):
    """
    Reset the temporary tensors of the model.
    """
    for model_chunk in model:
        for module in get_attr_wrapped_model(model_chunk, 'modules')():
            if (
                config.moe_router_enable_expert_bias
                and hasattr(module, 'expert_bias')
                and module.expert_bias is not None
            ):
                module.local_tokens_per_expert.zero_()
            if getattr(module, 'qb_histogram', None) is not None:
                module.qb_histogram.zero_()
            if getattr(module, 'qb_beta_accum', None) is not None:
                module.qb_beta_accum.zero_()
                module.qb_beta_count.zero_()
            if (
                config.moe_router_load_balancing_type == "global_aux_loss"
                or "global_aux_loss" in config.moe_router_load_balancing_type
            ) and hasattr(module, 'reset_global_aux_loss_tracker'):
                module.reset_global_aux_loss_tracker()


def _update_router_expert_bias(
    model: List[torch.nn.Module],
    config: TransformerConfig,
    tp_dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
):
    """
    Update the expert bias of the router for a global batch.
    This requires all-reduce of local_tokens_per_expert across TPxCPxDP ranks
    """
    tokens_per_expert_list = []
    expert_bias_list = []
    for model_chunk in model:
        for module in get_attr_wrapped_model(model_chunk, 'modules')():
            # Only update expert_bias if this module is in the training mode. There are special
            # cases where only the student is in training mode but the teacher is in eval mode
            # when using online knoweldge-distillation with Model-Optimizer. In this case, we want
            # to avoid updating teacher's expert_bias.
            if (
                hasattr(module, 'expert_bias')
                and module.training
                and module.expert_bias is not None
                and not getattr(module, 'frozen_expert_bias', False)
                and not getattr(module, 'loop_core_replica_router', False)
            ):
                tokens_per_expert_list.append(module.local_tokens_per_expert)
                expert_bias_list.append(module.expert_bias)
    # For hybrid models with both MoE and Dense layers, this list can be empty.
    if len(expert_bias_list) == 0:
        return
    stacked_tokens_per_expert = torch.stack(tokens_per_expert_list, dim=0)
    stacked_expert_bias = torch.stack(expert_bias_list, dim=0)
    stacked_updated_expert_bias = get_updated_expert_bias(
        stacked_tokens_per_expert,
        stacked_expert_bias,
        config.moe_router_bias_update_rate,
        tp_dp_cp_group=tp_dp_cp_group,
    )

    for expert_bias, updated_expert_bias in zip(expert_bias_list, stacked_updated_expert_bias):
        expert_bias.copy_(updated_expert_bias)


def _update_router_qb_beta(
    model: List[torch.nn.Module],
    config: TransformerConfig,
    dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
):
    """Update the quantile-balancing per-expert bias once per global batch.

    Averages each router's accumulated quantile (qb_beta_accum/qb_beta_count) across
    DP, EMA-blends it with the current qb_beta, re-centers, and writes it back.
    """
    qb_beta_list = []
    qb_beta_accum_list = []
    qb_beta_count_list = []
    for model_chunk in model:
        for module in get_attr_wrapped_model(model_chunk, 'modules')():
            if (
                getattr(module, 'qb_beta_accum', None) is not None
                and module.training
                and not getattr(module, 'frozen_expert_bias', False)
            ):
                qb_beta_list.append(module.qb_beta)
                qb_beta_accum_list.append(module.qb_beta_accum)
                qb_beta_count_list.append(module.qb_beta_count)

    if len(qb_beta_list) == 0:
        return

    stacked_beta = torch.stack(qb_beta_list, dim=0)
    local_avg_list = [
        accum / count.clamp(min=1).to(accum.dtype)
        for accum, count in zip(qb_beta_accum_list, qb_beta_count_list)
    ]
    stacked_local_avg = torch.stack(local_avg_list, dim=0)

    torch.distributed.all_reduce(
        stacked_local_avg, op=torch.distributed.ReduceOp.AVG, group=dp_cp_group
    )

    ema = config.moe_router_quantile_balancing_ema
    stacked_new_beta = ema * stacked_beta + (1.0 - ema) * stacked_local_avg
    stacked_new_beta = stacked_new_beta - stacked_new_beta.mean(dim=-1, keepdim=True)

    for qb_beta, new_beta in zip(qb_beta_list, stacked_new_beta):
        qb_beta.copy_(new_beta)


def _update_router_expert_bias_with_quantile(
    model: List[torch.nn.Module],
    config: TransformerConfig,
    reduction_groups: tuple[Optional[torch.distributed.ProcessGroup], ...] = (),
):
    """Pool K3 histograms and update every local router once per global batch."""
    expert_bias_list = []
    qb_histogram_list = []
    qb_bin_bounds_list = []
    for model_chunk in model:
        for module in get_attr_wrapped_model(model_chunk, 'modules')():
            if (
                getattr(module, 'qb_histogram', None) is not None
                and module.training
                and not getattr(module, 'frozen_expert_bias', False)
            ):
                expert_bias_list.append(module.expert_bias)
                qb_histogram_list.append(module.qb_histogram)
                qb_bin_bounds_list.append(module.qb_bin_bounds)

    if not expert_bias_list:
        return

    stacked_bias = torch.stack(expert_bias_list, dim=0)
    stacked_histogram = torch.stack(qb_histogram_list, dim=0)
    stacked_bin_bounds = torch.stack(qb_bin_bounds_list, dim=0)
    for group in reduction_groups:
        if get_pg_size(group) > 1:
            torch.distributed.all_reduce(stacked_histogram, group=group)
    updated_bias, updated_bin_bounds = get_updated_expert_bias_with_quantile(
        stacked_histogram, stacked_bin_bounds, stacked_bias, config.moe_router_topk
    )
    for bias, bounds, next_bias, next_bounds in zip(
        expert_bias_list, qb_bin_bounds_list, updated_bias, updated_bin_bounds
    ):
        bias.copy_(next_bias)
        bounds.copy_(next_bounds)
        if mark_qb_bin_bounds_validated is not None and bounds.is_cuda:
            mark_qb_bin_bounds_validated(bounds)


def _allreduce_non_tensor_model_parallel_grads(
    model: List[torch.nn.Module],
    config: TransformerConfig,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
):
    """
    All-reduce layernorm grads (for sequence parallelism), gradients from modules with
    average_gradients_across_tp_domain=True, and gradients of parameters with
    sum_gradients_across_tp_domain=True (e.g. GatedDeltaNet's out_norm) across
    tensor-model-parallel ranks.
    """
    tp_group = get_tensor_model_parallel_group_if_none(tp_group)
    if tp_group.size() <= 1:
        return

    params_sum = []
    grads_sum = []
    params_avg = []
    grads_avg = []

    for model_chunk in model:
        ddp_config = model_chunk.ddp_config
        for name, param in get_attr_wrapped_model(model_chunk, 'named_parameters')():
            if param.requires_grad:
                # Check if this param needs average reduction (average_gradients_across_tp_domain)
                if getattr(param, "average_gradients_across_tp_domain", False):
                    grad_attr = _get_main_grad_attr(param)
                    grad = getattr(param, grad_attr)
                    if grad is None:
                        continue
                    params_avg.append(param)
                    if ddp_config.use_megatron_fsdp:
                        grads_avg.append(grad._local_tensor.data)
                    else:
                        grad = _unshard_if_dtensor(grad)
                        grads_avg.append(grad.data)
                # Check if this param needs sum reduction (sequence parallel, qk_layernorm,
                # or sum_gradients_across_tp_domain)
                elif (
                    (config.sequence_parallel and getattr(param, "sequence_parallel", False))
                    or (config.qk_layernorm and ("q_layernorm" in name or "k_layernorm" in name))
                    or getattr(param, "sum_gradients_across_tp_domain", False)
                ):
                    grad_attr = _get_main_grad_attr(param)
                    grad = getattr(param, grad_attr)
                    if grad is None:
                        continue
                    params_sum.append(param)
                    if ddp_config.use_megatron_fsdp:
                        grads_sum.append(grad._local_tensor.data)
                    else:
                        grad = _unshard_if_dtensor(grad)
                        grads_sum.append(grad.data)

    # Loop grads and perform correct all-reduce
    for params, grads, all_reduce_op in zip(
        [params_sum, params_avg],
        [grads_sum, grads_avg],
        [torch.distributed.ReduceOp.SUM, torch.distributed.ReduceOp.AVG],
    ):
        if grads:
            coalesced = _flatten_dense_tensors(grads)
            torch.distributed.all_reduce(coalesced, op=all_reduce_op, group=tp_group)
            for param, buf, synced in zip(
                params, grads, _unflatten_dense_tensors(coalesced, grads)
            ):
                buf.copy_(synced)
                grad_attr = _get_main_grad_attr(param)
                orig_grad = getattr(param, grad_attr)
                if ddp_config.use_megatron_fsdp:
                    setattr(param, grad_attr, orig_grad)
                else:
                    setattr(param, grad_attr, _reshard_if_dtensor(buf, orig_grad))


"""
This is an alias to _allreduce_non_tensor_model_parallel_grads that we must
maintain for legacy tests. We can remove this proxy in mcore 0.14.
"""
_allreduce_layernorm_grads = _allreduce_non_tensor_model_parallel_grads


def _allreduce_replicated_grads_over_gtp_remat_group(
    model: List[torch.nn.Module],
    gtp_remat_group: Optional[torch.distributed.ProcessGroup],
    egtp_remat_group: Optional[torch.distributed.ProcessGroup],
    calculate_per_token_loss: bool = False,
):
    """Complete the gtp_remat / egtp_remat axis reduction for replicated parameters.

    Replicated (non-gtp-sharded) params have a grad per gtp_remat peer (each from distinct data);
    the data-parallel collective only reduced the replicate axis, so the
    gtp_remat axis is still missing. How to complete it depends on the loss normalization:

    - ``calculate_per_token_loss=False`` (default): the DP collective produced the 1/replicate mean,
      so a MEAN (AVG) over the gtp_remat axis yields the exact full (replicate x gtp) mean, keeping
      gradient scaling decoupled from the DP degree. (gtp_remat-sharded params self-average via
      their reduce-scatter mean and are skipped here.)
    - ``calculate_per_token_loss=True``: DDP applies NO 1/dp scaling; finalize divides every grad by
      1/total_global_tokens (which counts the gtp_remat peers' distinct tokens). The gtp_remat axis
      must therefore be SUM-reduced (like the DP axis) — an AVG would shrink each grad by 1/gtp.

    No-op when GTP_remat is inactive (group size <= 1).
    """
    dense_active = gtp_remat_group is not None and gtp_remat_group.size() > 1
    expert_active = egtp_remat_group is not None and egtp_remat_group.size() > 1
    if not dense_active and not expert_active:
        return

    dense_params, dense_grads = [], []
    expert_params, expert_grads = [], []
    for model_chunk in model:
        for name, param in get_attr_wrapped_model(model_chunk, 'named_parameters')():
            if not param.requires_grad or getattr(param, 'is_gtp_weight_remat', False):
                continue  # GTP-sharded params: their gtp_remat axis is handled by the RS-mean.
            if getattr(param, 'gtp_replicated_optimizer_sharded', False):
                # Its DDP bucket already reduced over DP x CP x GTP in one collective.
                # Adam may own only a slice of this gradient after reduce-scatter.
                continue
            grad_attr = _get_main_grad_attr(param)
            grad = getattr(param, grad_attr, None)
            if grad is None:
                continue
            grad = _unshard_if_dtensor(grad)
            if getattr(param, 'allreduce', True):
                dense_params.append(param)
                dense_grads.append(grad.data)
            else:
                expert_params.append(param)
                expert_grads.append(grad.data)

    for params, grads, group in (
        (dense_params, dense_grads, gtp_remat_group),
        (expert_params, expert_grads, egtp_remat_group),
    ):
        if not grads or group is None or group.size() <= 1:
            continue
        coalesced = _flatten_dense_tensors(grads)
        # SUM vs AVG per the loss-normalization regime documented above.
        op = (
            torch.distributed.ReduceOp.SUM
            if calculate_per_token_loss
            else torch.distributed.ReduceOp.AVG
        )
        torch.distributed.all_reduce(coalesced, op=op, group=group)
        for param, buf, synced in zip(params, grads, _unflatten_dense_tensors(coalesced, grads)):
            buf.copy_(synced)
            grad_attr = _get_main_grad_attr(param)
            orig_grad = getattr(param, grad_attr)
            setattr(param, grad_attr, _reshard_if_dtensor(buf, orig_grad))


def finalize_model_grads(
    model: List[torch.nn.Module],
    num_tokens: Optional[torch.Tensor] = None,
    pg_collection: Optional[ProcessGroupCollection] = None,
    force_all_reduce: Optional[bool] = False,
):
    """
    All-reduce all model grads across DP replicas, layernorm grads for sequence parallelism,
    embedding grads across first and last pipeline stages (if not tied),
    scale gradients by `num_tokens`.
    """

    config = get_model_config(model[0])
    tp_dp_cp_group = None
    if pg_collection is not None:
        assert hasattr(pg_collection, 'tp')
        assert hasattr(pg_collection, 'pp')
        assert hasattr(pg_collection, 'embd'), (
            "pg_collection must have a embd. In previous version, it is used default "
            "`parallel_state.default_embedding_ranks` to create the process group."
            " If you are using the default process group, please use"
            " `parallel_state.get_embedding_group()` "
            "If you don't need embd_group, you need to explicitly set it to None."
        )
        assert hasattr(pg_collection, 'pos_embd'), (
            "pg_collection must have a pos_embd. In previous version, it is used default "
            "`parallel_state.default_position_embedding_ranks` to create the process group."
            " If you are using the default process group, please use "
            " `parallel_state.get_position_embedding_group()` "
            "If you don't need pos_embd_group, you need to explicitly set it to None."
        )
        assert hasattr(pg_collection, 'dp_cp')
        if config.moe_router_enable_expert_bias or (
            config.moe_router_load_balancing_type == "quantile_balancing"
            and config.moe_router_quantile_balancing_estimation_scope == "global_batch"
            and config.gtp_weight_remat_size <= 1
        ):
            assert (
                hasattr(pg_collection, 'tp_dp_cp') and pg_collection.tp_dp_cp is not None
            ), "pg_collection must have tp_dp_cp when global router bias updates are enabled."
            tp_dp_cp_group = pg_collection.tp_dp_cp
        tp_group = pg_collection.tp
        pp_group = pg_collection.pp
        embd_group = pg_collection.embd
        pos_emb_group = pg_collection.pos_embd
        # Full DP x CP x gtp_remat group: num_tokens (the per-token-loss divisor below) counts the
        # gtp_remat peers' distinct tokens. Falls back to replicate dp_cp when gtp is inactive.
        dp_cp_group = getattr(pg_collection, 'dp_cp_gtp_remat', None) or pg_collection.dp_cp
        gtp_remat_group = getattr(pg_collection, 'gtp_remat', None)
        egtp_remat_group = getattr(pg_collection, 'expt_gtp_remat', None)
    else:
        tp_group = parallel_state.get_tensor_model_parallel_group()
        pp_group = parallel_state.get_pipeline_model_parallel_group()
        embd_group = parallel_state.get_embedding_group(check_initialized=False)
        pos_emb_group = parallel_state.get_position_embedding_group(check_initialized=False)
        dp_cp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
        gtp_remat_group = parallel_state.get_gtp_weight_remat_group(check_initialized=False)
        egtp_remat_group = parallel_state.get_expert_gtp_weight_remat_group(check_initialized=False)

    # A missing group would silently skip the gtp_remat-axis reduction below and train on
    # wrong gradients, so fail loudly whenever the config says the axis is active.
    for axis, group, axis_size in (
        ('gtp_remat', gtp_remat_group, config.gtp_weight_remat_size),
        ('expt_gtp_remat', egtp_remat_group, config.expert_gtp_weight_remat_size),
    ):
        if axis_size > 1:
            found = 'None' if group is None else f'a size-{group.size()} group'
            assert group is not None and group.size() == axis_size, (
                f"{axis} is enabled (size={axis_size}) but pg_collection provides {found}. "
                f"Pass a pg_collection carrying `{axis}` to finalize_model_grads."
            )

    # Fence the current stream against all GTP backward grad work before the DP gradient sync.
    if config.gtp_weight_remat_size > 1 or config.expert_gtp_weight_remat_size > 1:
        from megatron.core.tensor_parallel.gtp_api import (
            wait_for_gtp_grad_reduction_on_current_stream,
        )

        wait_for_gtp_grad_reduction_on_current_stream()

    if getattr(config, "loop_schedule", None) == "contiguous":
        for chunk in model:
            replica = get_attr_wrapped_model(chunk, "decoder").loop_core_replica
            if replica is not None:
                replica.finish_gradients()

    # All-reduce / reduce-scatter across DP replicas.
    if config.timers is not None:
        config.timers('all-grads-sync', log_level=1).start(barrier=config.barrier_with_L1_time)
    for model_chunk in model:
        model_chunk.finish_grad_sync(force_all_reduce=force_all_reduce)
    if config.timers is not None:
        config.timers('all-grads-sync').stop()

    if getattr(config, "loop_ring_mtp_split_depth", 0):
        # Reduce across stages last, after each DP group has formed its contribution.
        # Reversing these two sums permits independent BF16 DP collectives on the
        # stages to round differently before their Muon optimizers see the gradients.
        for model_chunk in model:
            module = get_attr_wrapped_model(model_chunk, "decoder", return_model_obj=True)
            if module.mtp_process:
                module.mtp_pipeline_replica.sum_gradients(module.mtp)

    # All-reduce t_embedder grads (for pp & vpp of DiT).
    if config.timers is not None:
        config.timers('conditional-embedder-grads-all-reduce', log_level=1).start(
            barrier=config.barrier_with_L1_time
        )
    _allreduce_conditional_embedding_grads(model, config, pp_group)
    if config.timers is not None:
        config.timers('conditional-embedder-grads-all-reduce').stop()

    if getattr(config, 'flextron', False):
        _allreduce_router_grads(model, config)

    # All-reduce layer-norm grads (for sequence parallelism) and non-tensor parallel modules.
    if config.timers is not None:
        config.timers('non-tensor-parallel-grads-all-reduce', log_level=1).start(
            barrier=config.barrier_with_L1_time
        )
    _allreduce_non_tensor_model_parallel_grads(model, config, tp_group)
    _allreduce_replicated_grads_over_gtp_remat_group(
        model,
        gtp_remat_group,
        egtp_remat_group,
        calculate_per_token_loss=config.calculate_per_token_loss,
    )
    if config.timers is not None:
        config.timers('non-tensor-parallel-grads-all-reduce').stop()

    # All-reduce embedding grads (for pipeline parallelism).
    if config.timers is not None:
        config.timers('embedding-grads-all-reduce', log_level=1).start(
            barrier=config.barrier_with_L1_time
        )
    _allreduce_word_embedding_grads(
        model, config, embd_group, pp_group, force_all_reduce=force_all_reduce
    )
    _allreduce_position_embedding_grads(model, config, pos_emb_group, pp_group)

    if config.timers is not None:
        config.timers('embedding-grads-all-reduce').stop()

    if config.moe_router_enable_expert_bias:
        if pg_collection is None:
            tp_dp_cp_group = parallel_state.get_tensor_and_data_parallel_group(
                with_context_parallel=True
            )
        _update_router_expert_bias(model, config, tp_dp_cp_group=tp_dp_cp_group)

    if config.moe_router_load_balancing_type == "quantile_balancing":
        if config.moe_router_quantile_balancing_estimation_scope == "micro_batch":
            _update_router_qb_beta(model, config, dp_cp_group=dp_cp_group)
        else:
            if config.gtp_weight_remat_size > 1:
                qb_reduction_groups = (tp_group, dp_cp_group)
            else:
                if pg_collection is None:
                    # Legacy compatibility; modern callers provide pg_collection.tp_dp_cp above.
                    tp_dp_cp_group = parallel_state.get_tensor_and_data_parallel_group(
                        with_context_parallel=True
                    )
                qb_reduction_groups = (tp_dp_cp_group,)
            _update_router_expert_bias_with_quantile(
                model, config, reduction_groups=qb_reduction_groups
            )

    reset_model_temporary_tensors(config, model)

    # normalize gradients for per-token loss normalization.
    # if we are using by the number of tokens, then we use that as a divisor. this number
    # will be the total number of non-padded tokens in the global batch.
    if num_tokens is not None:

        # the number of tokens is only present on the last stage, so broadcast it
        # to the other ranks in the pipeline parallel group.
        assert not isinstance(pp_group, list)
        last_rank = get_pp_last_rank(pp_group)
        torch.distributed.broadcast(num_tokens, src=last_rank, group=pp_group)

        # all-reduce across DP ranks.
        torch.distributed.all_reduce(num_tokens, group=dp_cp_group)

        # Clamp to avoid div-by-zero without a host-side branch on a device tensor,
        # which would otherwise cause a sync that is illegal during CUDA graph capture.
        safe_num_tokens = torch.clamp(num_tokens, min=1)
        scaling = 1.0 / safe_num_tokens
        for model_chunk in model:
            model_chunk.scale_gradients(scaling)
