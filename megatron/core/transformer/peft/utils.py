# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from NVIDIA-NeMo/Megatron-Bridge (Apache-2.0).
# Source: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/
# c031e61d82dafbe4655a2e2d7e742b88f7e81c3a/src/megatron/bridge/peft/utils.py

"""Linear-layout, initialization, and expert-synchronization utilities for PEFT."""

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import version
from typing import Callable, Tuple

import packaging.version
import torch
import torch.nn as nn
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from megatron.core.distributed import finalize_model_grads
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.utils import get_pg_size

try:
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelGroupedLinear,
        TEColumnParallelLinear,
        TELayerNormColumnParallelLinear,
        TELinear,
        TERowParallelGroupedLinear,
        TERowParallelLinear,
    )

    HAVE_TE = True
except ImportError:
    HAVE_TE = False
    TEColumnParallelLinear = TELayerNormColumnParallelLinear = TEColumnParallelGroupedLinear = ()
    TERowParallelLinear = TERowParallelGroupedLinear = TELinear = ()

TECL = (TEColumnParallelLinear, TELayerNormColumnParallelLinear, TEColumnParallelGroupedLinear)
TERL = (TERowParallelLinear, TERowParallelGroupedLinear)


def is_modelopt_linear(module):
    """Return whether the module is defined in MCore's ModelOpt package."""
    return type(module).__module__.startswith("megatron.core.post_training.modelopt")


@dataclass(frozen=True)
class AdapterAttributes:
    """Container for base linear adapter attributes."""

    input_is_parallel: bool
    in_features: int
    out_features: int
    disable_tensor_parallel_comm: bool
    disable_sequence_parallel_comm: bool
    base_linear_is_parallel: bool
    replicate_adapter: bool = False


def get_adapter_attributes_from_linear(
    m: nn.Module,
    is_expert: bool = False,
    pg_collection: ProcessGroupCollection | None = None,
    sequence_parallel_input_regather: bool = False,
) -> AdapterAttributes:
    """Returns attributes from the base layer as an AdapterAttributes dataclass.

    input_is_parallel, in_features, out_features, disable_tensor_parallel_comm,
    disable_sequence_parallel_comm, base_linear_is_parallel

    This function analyzes a linear module and extracts attributes for adapter configuration,
    particularly for PEFT adapters in distributed training scenarios.

    Args:
        m: The linear module to analyze (should have a config attribute).
        is_expert: Whether the linear belongs to an expert module.
        pg_collection: Optional process-group collection associated with the module.
        sequence_parallel_input_regather: Whether LoRA-A should re-gather its sequence-parallel
            input in backward.

    Returns:
        AdapterAttributes containing:
            - input_is_parallel: Whether the input is already parallelized
            - in_features: Input feature dimension
            - out_features: Output feature dimension
            - disable_tensor_parallel_comm: Whether to disable tensor parallel communication
            - disable_sequence_parallel_comm: Whether to disable sequence parallel communication
            - base_linear_is_parallel: Whether the base linear layer uses parallelization

    Raises:
        NotImplementedError: If the layer type is not recognized for LoRA adaptation.
    """
    disable_sequence_parallel_comm = not m.config.sequence_parallel
    base_linear_is_parallel = True
    replicate_adapter = False

    # In some modules (notably MoE shared_experts when moe_shared_expert_overlap is enabled),
    # Megatron disables TP-related communications on the base linear layer by
    # setting `parallel_mode=None` (TE) or `explicit_expert_comm=True` (legacy).
    # https://github.com/NVIDIA/Megatron-LM/blob/5b1ef0703184299fbf71f6131bf2f9a5331e7238/megatron/core/transformer/moe/shared_experts.py#L95-L104
    # The weights are still TP-sharded though, so we must keep using the real TP size
    disable_tensor_parallel_comm = getattr(m, "parallel_mode", "") is None or getattr(
        m, "explicit_expert_comm", False
    )
    if disable_tensor_parallel_comm:
        disable_sequence_parallel_comm = True

    if is_modelopt_linear(m):
        return AdapterAttributes(
            input_is_parallel=False,
            in_features=m.in_features,
            out_features=m.out_features,
            disable_tensor_parallel_comm=False,
            disable_sequence_parallel_comm=True,
            base_linear_is_parallel=False,
        )

    groups = _require_process_groups(pg_collection, required_pgs=["expt_tp" if is_expert else "tp"])
    tp_group = groups.expt_tp if is_expert else groups.tp
    tp_size = get_pg_size(tp_group)
    if isinstance(m, TopKRouter):
        input_is_parallel = False
        in_features = m.weight.shape[1]
        out_features = m.weight.shape[0]
        base_linear_is_parallel = False
        disable_sequence_parallel_comm = True
        # Router tokens may be sequence-sharded; its projections are replicated,
        # not TP-sharded linears operating on the same tokens across TP ranks.
        replicate_adapter = True
    elif HAVE_TE and any(isinstance(m, te_column_parallel) for te_column_parallel in TECL):
        input_is_parallel = False
        # m.in_features and m.out_features are divided by tp_size already,
        # but in_features and out_features passed to ParallelLinearAdapter are not.
        in_features = m.in_features
        out_features = m.out_features * tp_size

        if isinstance(m, TELayerNormColumnParallelLinear):
            # LoRA is applied after layernorm, so layernorm output must be returned
            m.return_layernorm_output = True
            # perf optimization for LoRA + SP
            if hasattr(m, "ub_overlap_ag"):
                ub_overlap_ag = m.ub_overlap_ag
            elif hasattr(m, "ub_overlap_ag_fprop"):
                ub_overlap_ag = m.ub_overlap_ag_fprop
            else:
                ub_overlap_ag = False
            if hasattr(m, "config") and m.config.sequence_parallel and not ub_overlap_ag:
                # The adapter's MCore SP linear must own the gather to retain the local shard.
                # Preserve the existing TE optimization for the default path.
                m.return_layernorm_output_gathered = not sequence_parallel_input_regather
                te_version = packaging.version.Version(version("transformer-engine"))
                if (
                    not sequence_parallel_input_regather
                    and te_version >= packaging.version.Version("1.5.0dev")
                    and (
                        not getattr(m.config, "tp_comm_overlap", False)
                        or getattr(m.config, "tp_comm_overlap_disable_qkv", False)
                    )
                ):
                    # TE 1.5 introduces `return_layernorm_output_gathered`, so the all gather
                    # in the forward method is not needed, so disable sp communications
                    # unless TP communication overlap is used
                    disable_sequence_parallel_comm = True
    elif HAVE_TE and any(isinstance(m, te_row_parallel) for te_row_parallel in TERL):
        input_is_parallel = True
        in_features = m.in_features * tp_size
        out_features = m.out_features
    elif HAVE_TE and isinstance(m, TELinear):  # parallel_mode="duplicated"
        input_is_parallel = False
        in_features = m.in_features
        out_features = m.out_features
        base_linear_is_parallel = False
        replicate_adapter = True
    elif isinstance(m, ColumnParallelLinear):
        input_is_parallel = False
        in_features = m.input_size
        out_features = m.output_size
    elif isinstance(m, RowParallelLinear):
        input_is_parallel = True
        in_features = m.input_size
        out_features = m.output_size
    else:
        raise NotImplementedError(f"Layer type is unrecognized for LoRA: {type(m)}")

    return AdapterAttributes(
        input_is_parallel=input_is_parallel,
        in_features=in_features,
        out_features=out_features,
        disable_tensor_parallel_comm=disable_tensor_parallel_comm,
        disable_sequence_parallel_comm=disable_sequence_parallel_comm,
        base_linear_is_parallel=base_linear_is_parallel,
        replicate_adapter=replicate_adapter,
    )


def is_expert_linear(fqn: str) -> bool:
    """Return whether the current base module is an expert linear module.

    This function checks if a fully qualified name (FQN) corresponds to an expert linear
    module in a Mixture of Experts (MoE) architecture.

    Args:
        fqn: Fully qualified name of the module.

    Returns:
        True if the module is an expert linear module, False otherwise.

    Example:
        >>> is_expert_linear("model.layers.0.mlp.experts.0.linear_fc1")
        True
        >>> is_expert_linear("model.layers.0.mlp.linear_fc1")
        False
    """
    return (
        re.match(r".*mlp\..*experts.*\.linear_fc[1-2]$", fqn) is not None
        and ".shared_experts." not in fqn
    )


def is_grouped_expert_linear(fqn: str) -> bool:
    """Return whether the current base module is a grouped expert linear module."""

    return is_expert_linear(fqn) and ".local_experts." not in fqn


def get_effective_lora_dim(
    module: nn.Module, *, dim: int, normalize_moe_lora: bool, is_expert: bool
) -> int:
    """Return the LoRA rank, reduced for experts when ``normalize_moe_lora`` is enabled."""

    if not normalize_moe_lora or not is_expert:
        return dim
    topk = module.config.moe_router_topk
    if topk is None or topk <= 0:
        raise ValueError(
            f"normalize_moe_lora is enabled but moe_router_topk is {topk!r}; "
            f"it must be set to a positive integer on the model config"
        )
    if dim % topk != 0:
        raise ValueError(
            f"LoRA dim={dim} must be divisible by moe_router_topk={topk} "
            "when normalize_moe_lora is enabled"
        )
    return dim // topk


def align_expert_dim_for_tp(
    module: nn.Module,
    dim: int,
    *,
    normalize_moe_lora: bool,
    is_expert: bool,
    input_is_parallel: bool,
    pg_collection: ProcessGroupCollection | None = None,
) -> int:
    """Round normalized expert LoRA ranks up to the expert-TP granularity when needed."""

    if not normalize_moe_lora or not is_expert or input_is_parallel:
        return dim

    groups = _require_process_groups(pg_collection, required_pgs=["expt_tp"])
    expert_tp_group = groups.expt_tp
    expert_tp_size = get_pg_size(expert_tp_group)
    if expert_tp_size <= 1 or dim % expert_tp_size == 0:
        return dim

    return ((dim + expert_tp_size - 1) // expert_tp_size) * expert_tp_size


# ================= process-group requirements =================


def _require_process_groups(
    pg_collection: ProcessGroupCollection | None, *, required_pgs: list[str]
) -> ProcessGroupCollection:
    """Reject missing groups before Core's size/rank helpers can treat them as single-rank."""
    if pg_collection is None:
        raise ValueError("Adapter construction requires an explicit pg_collection")
    for name in required_pgs:
        if getattr(pg_collection, name, None) is None:
            raise ValueError(f"Adapter construction requires pg_collection.{name}")
    return pg_collection


# ================= initialization and padding utilities =================


def init_method_kaiming_uniform(val: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """Create an initialization method based on Kaiming uniform distribution.

    Args:
        val: The 'a' parameter for Kaiming uniform initialization.

    Returns:
        Initialization function that applies Kaiming uniform distribution to a tensor.
    """

    def init_(tensor: torch.Tensor) -> torch.Tensor:
        return nn.init.kaiming_uniform_(tensor, a=val)

    return init_


def init_method_uniform(bound: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """Create an initialization method based on uniform distribution U(-bound, bound).

    Args:
        bound: Half-width of the uniform distribution.

    Returns:
        Initialization function that applies the uniform distribution to a tensor.
    """

    def init_(tensor: torch.Tensor) -> torch.Tensor:
        return nn.init.uniform_(tensor, -bound, bound)

    return init_


def init_method_const(val: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """Create an initialization method that sets all values to a constant.

    Args:
        val: Constant value to initialize the tensor with.

    Returns:
        Initialization function that sets tensor to constant value.
    """

    def init_(tensor: torch.Tensor) -> torch.Tensor:
        return nn.init.constant_(tensor, val)

    return init_


def pad_seq_to_mult(x: torch.Tensor, mult: int) -> Tuple[torch.Tensor, int]:
    """Pad sequence length to be a multiple of mult.

    This function pads the first dimension of the tensor to ensure it's divisible by mult.
    Used primarily for MoE (Mixture of Experts) operations that require specific sequence lengths.

    Args:
        x: Input tensor to pad.
        mult: Multiple that the sequence length should be divisible by.

    Returns:
        A tuple containing:
            - Padded tensor
            - Number of padding elements added
    """
    if x.shape[0] % mult == 0:
        return x, 0
    pad_len = mult - (x.shape[0] % mult)
    x = nn.functional.pad(x, (0, 0, 0, pad_len))
    return x, pad_len


def unpad_seq_to_mult(x: torch.Tensor, pad_len: int) -> torch.Tensor:
    """Remove sequence padding that was added by pad_seq_to_mult.

    Args:
        x: Padded tensor to unpad.
        pad_len: Number of padding elements to remove from the end.

    Returns:
        Unpadded tensor with pad_len elements removed from the first dimension.
    """
    if pad_len <= 0:
        return x
    return x[:-pad_len, :]


# ================= expert synchronization utilities =================

logger = logging.getLogger(__name__)
_EXPERT_PARALLEL_REPLICATED_ATTR = "expert_parallel_replicated"
_EXPERT_PARALLEL_GRAD_HOOK_ATTR = "_expert_parallel_grad_hook"


def _broadcast_shared_expert_weights(weights: list[torch.Tensor], ep_group: object | None) -> None:
    """Broadcast shared expert adapter weights so all EP ranks start bitwise identical."""

    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return
    if not weights or ep_group is None or get_pg_size(ep_group) <= 1:
        return

    src_rank = torch.distributed.get_global_rank(ep_group, 0)
    with torch.no_grad():
        for weight in weights:
            if weight.is_meta:
                raise RuntimeError(
                    "Shared expert adapter parameters must be materialized "
                    "before EP synchronization"
                )
            if weight.is_cuda or torch.distributed.get_backend(ep_group) != "nccl":
                torch.distributed.broadcast(weight, src=src_rank, group=ep_group)
                continue
            # NCCL cannot broadcast CPU tensors; stage through the current device.
            staged_weight = weight.to(torch.device("cuda", torch.cuda.current_device()))
            torch.distributed.broadcast(staged_weight, src=src_rank, group=ep_group)
            weight.copy_(staged_weight.cpu())


def mark_expert_parallel_replicated(weight: torch.Tensor, *, ep_group: object | None) -> None:
    """Tag ``weight`` as replicated across EP so its gradient is summed over EP every step.

    MCore's DDP reduces ``is_expert`` parameters over expert-DP only;
    :func:`allreduce_expert_parallel_replicated_grads` adds the EP sum once per step. Until
    :func:`enable_expert_parallel_grad_sync_in_finalize` removes it, a per-microbatch fallback
    hook sums eagerly computed gradients across EP so training loops that never install the
    finalize wrapper keep working.

    Args:
        weight: Parameter replicated across the EP group.
        ep_group: Expert-model-parallel process group, or ``None`` without expert parallelism.
    """

    setattr(weight, _EXPERT_PARALLEL_REPLICATED_ATTR, True)
    if ep_group is not None and get_pg_size(ep_group) > 1:
        # Optimizer norms reduce over EP. Count this logical parameter only once,
        # using the same duplicate marker as tied weights on other pipeline ranks.
        weight.shared = ep_group.rank() != 0
    if ep_group is None or get_pg_size(ep_group) <= 1 or not weight.requires_grad:
        return

    def _allreduce_grad_across_ep(grad: torch.Tensor) -> torch.Tensor:
        if getattr(weight, "grad_added_to_main_grad", False):
            # MCore accumulated the gradient into ``main_grad`` and gave autograd a dummy tensor.
            logger.warning(
                "Fused weight-gradient accumulation put an expert-parallel replicated "
                "adapter gradient into "
                "main_grad, which the per-layer fallback hook cannot synchronize. Install "
                "finalize_model_grads_with_expert_adapter_sync as finalize_model_grads_func; "
                "otherwise the shared "
                "adapter weights drift apart across EP ranks."
            )
            return grad
        # Sum across EP first; MCore's expert DDP reduces across expert-DP and scales buffers by
        # 1 / dp_cp_group.size(), i.e. the full EP x expert-DP data-parallel world.
        grad = grad.contiguous()
        torch.distributed.all_reduce(grad, op=torch.distributed.ReduceOp.SUM, group=ep_group)
        return grad

    setattr(
        weight, _EXPERT_PARALLEL_GRAD_HOOK_ATTR, weight.register_hook(_allreduce_grad_across_ep)
    )


def _expert_parallel_replicated_params(
    model: nn.Module | list[nn.Module],
) -> Iterator[nn.Parameter]:
    """Yield the parameters tagged by :func:`mark_expert_parallel_replicated`."""

    for model_chunk in model if isinstance(model, list) else [model]:
        if isinstance(model_chunk, nn.Module):
            yield from (
                p
                for p in model_chunk.parameters()
                if getattr(p, _EXPERT_PARALLEL_REPLICATED_ATTR, False)
            )


def _remove_fallback_hook(param: nn.Parameter) -> bool:
    """Remove the per-layer fallback hook from ``param``; return whether one was still installed."""

    handle = getattr(param, _EXPERT_PARALLEL_GRAD_HOOK_ATTR, None)
    if handle is None:
        return False
    handle.remove()
    delattr(param, _EXPERT_PARALLEL_GRAD_HOOK_ATTR)
    return True


def enable_expert_parallel_grad_sync_in_finalize(model: nn.Module | list[nn.Module]) -> int:
    """Remove per-layer fallback hooks so the finalize step owns the EP sum.

    The sum is handled by :func:`allreduce_expert_parallel_replicated_grads`.

    Bridge's training setup calls this once the model is wrapped.

    Args:
        model: Model chunk or list of model chunks, DDP-wrapped or bare.

    Returns:
        Number of tagged parameters.
    """

    params = list(_expert_parallel_replicated_params(model))
    for param in params:
        _remove_fallback_hook(param)
    return len(params)


def allreduce_expert_parallel_replicated_grads(
    model: nn.Module | list[nn.Module], *, ep_group: object | None = None
) -> None:
    """Sum the tagged parameters' gradients across the EP group once per step, coalesced per dtype.

    Call it after the data-parallel gradient sync (after MCore's ``finalize_model_grads``),
    where MCore also sums sequence-parallel layernorm gradients across TP.
    It reads ``main_grad`` under DDP and
    ``.grad`` otherwise, so fused and eager weight-gradient accumulation give the same result.

    Args:
        model: Model chunk or list of model chunks, DDP-wrapped or bare.
        ep_group: Explicit expert-model-parallel group of the adapted model.
    """

    params = list(_expert_parallel_replicated_params(model))
    if not params or not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return
    if ep_group is None:
        raise ValueError("Expert adapter gradient synchronization requires ep_group")
    if ep_group is None or get_pg_size(ep_group) <= 1:
        return

    grads_by_dtype: dict[tuple[torch.dtype, torch.device], list[torch.Tensor]] = {}
    for param in params:
        hook_was_active = _remove_fallback_hook(param)
        if not param.requires_grad:
            continue
        if hook_was_active and not getattr(param, "grad_added_to_main_grad", False):
            # The fallback hook already summed this step's eagerly computed gradient.
            continue
        grad = getattr(param, "main_grad", None)
        if grad is None:
            grad = param.grad
        if grad is None:
            continue
        # Megatron-FSDP keeps DTensor gradients; reduce the local shard like MCore's finalize step.
        grad = getattr(grad, "_local_tensor", grad).data
        grads_by_dtype.setdefault((grad.dtype, grad.device), []).append(grad)

    for grads in grads_by_dtype.values():
        if len(grads) == 1:
            torch.distributed.all_reduce(
                grads[0], op=torch.distributed.ReduceOp.SUM, group=ep_group
            )
            continue
        coalesced = _flatten_dense_tensors(grads)
        torch.distributed.all_reduce(coalesced, op=torch.distributed.ReduceOp.SUM, group=ep_group)
        for grad, synced in zip(grads, _unflatten_dense_tensors(coalesced, grads), strict=True):
            grad.copy_(synced)


def finalize_model_grads_with_expert_adapter_sync(
    model: list[nn.Module],
    num_tokens: torch.Tensor | None = None,
    pg_collection: ProcessGroupCollection | None = None,
    *,
    ep_group: object | None = None,
    **kwargs: object,
) -> None:
    """Run MCore's ``finalize_model_grads``, then sum replicated expert adapter gradients.

    Drop-in replacement for ``config.finalize_model_grads_func``.
    Bridge's training setup installs it; training
    loops that call ``finalize_model_grads`` themselves should call this instead.

    Args:
        model: List of model chunks.
        num_tokens: Optional global token count used by MCore for per-token loss scaling.
        pg_collection: Process groups for MCore's finalize step.
        ep_group: Expert group bound at adapter setup. Schedules can supply a
            reduced pg_collection without expert groups.
        **kwargs: Forwarded to ``finalize_model_grads`` (for example ``force_all_reduce``).
    """

    finalize_model_grads(model, num_tokens, pg_collection=pg_collection, **kwargs)
    allreduce_expert_parallel_replicated_grads(
        model, ep_group=ep_group if ep_group is not None else getattr(pg_collection, "ep", None)
    )
