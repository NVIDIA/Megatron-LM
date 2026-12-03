# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Callable, Dict, Iterator, List, Optional, Union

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

from .. import cute_dsl_multi_tensor_cast, parallel_state
from ..transformer.moe.moe_utils import (
    get_updated_expert_bias,
    get_updated_expert_bias_with_quantile,
    prepare_quantile_update,
)
from ..transformer.transformer_config import TransformerConfig
from ..utils import (
    get_attr_wrapped_model,
    get_model_config,
    get_pg_size,
    get_tensor_model_parallel_group_if_none,
)

logger = logging.getLogger(__name__)


@dataclass
class DeferredStepTail:
    """The part of finalize_model_grads after the DP grad sync, left to the caller.

    ``run(num_tokens)`` launches it (``_finalize_model_grads_tail``) on the current stream:
    static shapes and no host readback, so the caller may capture it in a CUDA graph, reading
    ``num_tokens`` (this rank's count, or None) from a buffer of its own. The caller then
    all-reduces the count in place, as finalize_model_grads would, and calls
    ``scale_grads_by_num_tokens(model, num_tokens)``.
    """

    model: List[torch.nn.Module]
    num_tokens: Optional[torch.Tensor]
    run: Callable[[Optional[torch.Tensor]], None]


_DEFERRED_STEP_TAIL: Optional[List[DeferredStepTail]] = None
"""Set by ``defer_step_tail``: where finalize_model_grads leaves its tail."""

_STEP_TAIL_INLINE_WARNED = False
"""Whether finalize_model_grads warned that it kept its tail inline under ``defer_step_tail``."""


@contextmanager
def defer_step_tail() -> Iterator[List[DeferredStepTail]]:
    """Let the caller run finalize_model_grads after its DP grad sync.

    Within it, finalize_model_grads stops after the DP grad sync and appends the rest as a
    ``DeferredStepTail`` to the yielded list, when its token count (if any) is reduced over the
    world group and every model chunk folds the token factor into its optimizer
    (``fold_grad_scaling``).

    Yields:
        The list of ``DeferredStepTail`` left to the caller.
    """
    global _DEFERRED_STEP_TAIL
    assert _DEFERRED_STEP_TAIL is None, "the step tail is already deferred"
    _DEFERRED_STEP_TAIL = []
    try:
        yield _DEFERRED_STEP_TAIL
    finally:
        _DEFERRED_STEP_TAIL = None


def _step_tail_inline_reason(
    model: List[torch.nn.Module],
    num_tokens: Optional[torch.Tensor],
    dp_cp_group: Optional[torch.distributed.ProcessGroup],
) -> Optional[str]:
    """Why finalize_model_grads keeps its tail inline under ``defer_step_tail``: the caller
    reduces the token count over the world and leaves its factor to the optimizer.

    Returns:
        None where the tail is left to the caller, else the unmet condition.
    """
    if num_tokens is None:
        return None
    if get_pg_size(dp_cp_group) != torch.distributed.get_world_size():
        return "the token count's data-parallel group is not the world"
    if not all(getattr(model_chunk, 'fold_grad_scaling', False) for model_chunk in model):
        return "a model chunk does not fold the per-token grad scale"
    return None


def scale_grads_by_num_tokens(model: List[torch.nn.Module], num_tokens: torch.Tensor) -> None:
    """Scale the grads of ``model`` by 1 / ``num_tokens`` (the global count): for a model chunk
    that folds the factor into its optimizer's grad norm and clip scalar
    (``fold_grad_scaling``) as its ``pending_grad_scaling``, else in place."""
    # Clamp to avoid div-by-zero without a host-side branch on a device tensor,
    # which would otherwise cause a sync that is illegal during CUDA graph capture.
    safe_num_tokens = torch.clamp(num_tokens, min=1)
    scaling = 1.0 / safe_num_tokens
    for model_chunk in model:
        if getattr(model_chunk, 'fold_grad_scaling', False):
            # The ChainedOptimizer folds the factor into its grad norm and clip scalar,
            # whose pass delivers the scaled grads Adam loads: no pass over the buffers.
            model_chunk.pending_grad_scaling = scaling
        else:
            model_chunk.scale_gradients(scaling)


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
):
    """All-reduce word-embedding gradients across the first and last PP stages.

    This ensures that the ``word_embeddings`` parameters stay in sync when they
    are shared between the input and output layers.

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


def _allreduce_embedding_grad(
    model: List[torch.nn.Module],
    embd_group: torch.distributed.ProcessGroup,
    pp_group: torch.distributed.ProcessGroup,
    weight_getter: Callable[[torch.nn.Module], Optional[torch.nn.Parameter]],
    skip_if_none: bool = True,
    config: TransformerConfig = None,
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
        torch.distributed.all_reduce(grad, group=embd_group)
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
            if (
                config.moe_router_load_balancing_type == "global_aux_loss"
                or "global_aux_loss" in config.moe_router_load_balancing_type
            ) and hasattr(module, 'reset_global_aux_loss_tracker'):
                module.reset_global_aux_loss_tracker()
            if getattr(module, 'qb_beta_accum', None) is not None:
                module.qb_beta_accum.zero_()
                module.qb_beta_count.zero_()
            if getattr(module, 'qb_histogram', None) is not None:
                module.qb_histogram.zero_()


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
            if getattr(module, 'qb_beta_accum', None) is not None and module.training:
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


_QB_UPDATE = {}
"""The quantile routers' persistent stacked histogram (``'stack'``, each router's ``qb_histogram``
a view of it) and their one-launch update (``'update'``), with the routers and tensors they hold
(``'key'``); only the key where the launch does not cover those routers."""


def mark_quantile_bounds_validated() -> None:
    """Mark the in-place updated bin bounds of the routers the one-launch update covers as
    validated outside capture: a mark made while capturing makes the next eager router forward
    validate them on the host again."""
    if mark_qb_bin_bounds_validated is None:
        return
    for bounds in _QB_UPDATE.get('bounds', ()):
        mark_qb_bin_bounds_validated(bounds)


def _quantile_router_key(modules) -> tuple:
    """The routers and the addresses of their bias, bin bounds and histogram."""
    return tuple(
        (id(m), m.expert_bias.data_ptr(), m.qb_bin_bounds.data_ptr(), m.qb_histogram.data_ptr())
        for m in modules
    )


def _quantile_update_in_place(modules, reduction_groups, config) -> bool:
    """The one-launch form of the update below (``moe_router_quantile_update_cute_dsl``).

    The routers' histograms become views of one stacked buffer, so it is all-reduced in place
    without a stack copy, and one launch writes every router's bias and bin bounds in place.
    Returns False (nothing done) where the kernel is unavailable, and warns once per set of
    routers.
    """
    key = _quantile_router_key(modules)
    if _QB_UPDATE.get('key') != key:
        update = prepare_quantile_update(
            [m.expert_bias for m in modules],
            [m.qb_bin_bounds for m in modules],
            modules[0].qb_histogram.shape[-1],
            config.moe_router_topk,
        )
        if update is None:
            logger.warning(
                "--moe-router-quantile-update-cute-dsl is set but not applied: the CuTe DSL "
                "quantile update does not cover these routers (an SM100+ GPU and "
                "nvidia-cutlass-dsl, fp32 contiguous biases and bin bounds on one device, at "
                "most its maximum expert count). They update through the torch chain."
            )
            _QB_UPDATE.clear()
            _QB_UPDATE['key'] = key
        else:
            # The routers accumulate into views of one buffer from now on.
            stack = torch.stack([m.qb_histogram for m in modules], dim=0)
            for module, histogram in zip(modules, stack):
                module.qb_histogram = histogram
            _QB_UPDATE.update(
                key=_quantile_router_key(modules),
                stack=stack,
                update=update,
                bounds=[m.qb_bin_bounds for m in modules if m.qb_bin_bounds.is_cuda],
            )
    if _QB_UPDATE.get('update') is None:
        return False
    stack = _QB_UPDATE['stack']
    for group in reduction_groups:
        if get_pg_size(group) > 1:
            torch.distributed.all_reduce(stack, group=group)
    _QB_UPDATE['update'](stack)
    return True


def _update_router_expert_bias_with_quantile(
    model: List[torch.nn.Module],
    config: TransformerConfig,
    reduction_groups: tuple[Optional[torch.distributed.ProcessGroup], ...] = (),
):
    """Pool K3 histograms and update every local router once per global batch."""
    modules = []
    for model_chunk in model:
        for module in get_attr_wrapped_model(model_chunk, 'modules')():
            if (
                getattr(module, 'qb_histogram', None) is not None
                and module.training
                and not getattr(module, 'frozen_expert_bias', False)
            ):
                modules.append(module)

    if not modules:
        return

    expert_bias_list = [module.expert_bias for module in modules]
    qb_bin_bounds_list = [module.qb_bin_bounds for module in modules]
    if not (
        config.moe_router_quantile_update_cute_dsl
        and _quantile_update_in_place(modules, reduction_groups, config)
    ):
        stacked_bias = torch.stack(expert_bias_list, dim=0)
        stacked_histogram = torch.stack([module.qb_histogram for module in modules], dim=0)
        stacked_bin_bounds = torch.stack(qb_bin_bounds_list, dim=0)
        for group in reduction_groups:
            if get_pg_size(group) > 1:
                torch.distributed.all_reduce(stacked_histogram, group=group)
        updated_bias, updated_bin_bounds = get_updated_expert_bias_with_quantile(
            stacked_histogram, stacked_bin_bounds, stacked_bias, config.moe_router_topk
        )
        # Every router's bias and bin bounds in one table launch (one copy_ each without it).
        if not cute_dsl_multi_tensor_cast.copy_(
            expert_bias_list + qb_bin_bounds_list, [*updated_bias, *updated_bin_bounds]
        ):
            for bias, bounds, next_bias, next_bounds in zip(
                expert_bias_list, qb_bin_bounds_list, updated_bias, updated_bin_bounds
            ):
                bias.copy_(next_bias)
                bounds.copy_(next_bounds)
    for bounds in qb_bin_bounds_list:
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
        # Flatten in the promoted dtype, as torch.cat would, but with one multi-tensor copy
        # per source dtype instead of one copy kernel per grad.
        numels = [grad.numel() for grad in grads]
        dtype = grads[0].dtype
        for grad in grads[1:]:
            dtype = torch.promote_types(dtype, grad.dtype)
        coalesced = torch.empty(sum(numels), dtype=dtype, device=grads[0].device)
        synced_views = [view.view_as(grad) for view, grad in zip(coalesced.split(numels), grads)]
        grads_by_dtype = {}
        for grad, view in zip(grads, synced_views):
            dsts, srcs = grads_by_dtype.setdefault(grad.dtype, ([], []))
            dsts.append(view)
            srcs.append(grad)
        for dsts, srcs in grads_by_dtype.values():
            torch._foreach_copy_(dsts, srcs)
        # SUM vs AVG per the loss-normalization regime documented above.
        op = (
            torch.distributed.ReduceOp.SUM
            if calculate_per_token_loss
            else torch.distributed.ReduceOp.AVG
        )
        torch.distributed.all_reduce(coalesced, op=op, group=group)
        for dsts, srcs in grads_by_dtype.values():
            torch._foreach_copy_(srcs, dsts)
        for param, buf in zip(params, grads):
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
    global _STEP_TAIL_INLINE_WARNED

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

    # All-reduce / reduce-scatter across DP replicas.
    if config.timers is not None:
        config.timers('all-grads-sync', log_level=1).start(barrier=config.barrier_with_L1_time)
    for model_chunk in model:
        model_chunk.finish_grad_sync(force_all_reduce=force_all_reduce)
    if config.timers is not None:
        config.timers('all-grads-sync').stop()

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

    tail = partial(
        _finalize_model_grads_tail,
        model,
        config,
        pg_collection,
        tp_group,
        pp_group,
        embd_group,
        pos_emb_group,
        dp_cp_group,
        tp_dp_cp_group,
        gtp_remat_group,
        egtp_remat_group,
    )
    if _DEFERRED_STEP_TAIL is not None:
        inline_reason = _step_tail_inline_reason(model, num_tokens, dp_cp_group)
        if inline_reason is None:
            # The caller runs the tail and reduces num_tokens with the step's other scalars.
            _DEFERRED_STEP_TAIL.append(DeferredStepTail(model, num_tokens, tail))
            return
        if not _STEP_TAIL_INLINE_WARNED:
            _STEP_TAIL_INLINE_WARNED = True
            logger.warning(
                "--coalesce-step-tail-reductions: the per-token-loss token count is reduced on "
                "its own and the rest of finalize_model_grads runs inline (not in the step tail "
                "or its CUDA graph): %s.",
                inline_reason,
            )
    tail(num_tokens)

    # normalize gradients for per-token loss normalization.
    # if we are using by the number of tokens, then we use that as a divisor. this number
    # will be the total number of non-padded tokens in the global batch.
    if num_tokens is not None:
        # all-reduce across DP ranks.
        torch.distributed.all_reduce(num_tokens, group=dp_cp_group)
        scale_grads_by_num_tokens(model, num_tokens)


def _finalize_model_grads_tail(
    model: List[torch.nn.Module],
    config: TransformerConfig,
    pg_collection: Optional[ProcessGroupCollection],
    tp_group: Optional[torch.distributed.ProcessGroup],
    pp_group: Optional[torch.distributed.ProcessGroup],
    embd_group: Optional[torch.distributed.ProcessGroup],
    pos_emb_group: Optional[torch.distributed.ProcessGroup],
    dp_cp_group: Optional[torch.distributed.ProcessGroup],
    tp_dp_cp_group: Optional[torch.distributed.ProcessGroup],
    gtp_remat_group: Optional[torch.distributed.ProcessGroup],
    egtp_remat_group: Optional[torch.distributed.ProcessGroup],
    num_tokens: Optional[torch.Tensor],
):
    """finalize_model_grads after the DP grad sync: the non-tensor-parallel, gtp_remat and
    embedding grad all-reduces, the router bias updates, the reset of the routers' temporaries
    and the broadcast of ``num_tokens`` over the pipeline group (not its DP all-reduce).
    """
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
    _allreduce_word_embedding_grads(model, config, embd_group, pp_group)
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

    if num_tokens is not None:
        # the number of tokens is only present on the last stage, so broadcast it
        # to the other ranks in the pipeline parallel group.
        assert not isinstance(pp_group, list)
        last_rank = get_pp_last_rank(pp_group)
        torch.distributed.broadcast(num_tokens, src=last_rank, group=pp_group)
