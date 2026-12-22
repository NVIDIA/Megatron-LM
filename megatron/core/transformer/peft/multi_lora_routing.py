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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/cce825743d2c6f0ae46ea9cf3dce1811d90e4d6d/src/megatron/bridge/peft/multi_lora_layers.py

"""Token-span routing for packed multi-adapter training batches."""

from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from megatron.core.tensor_parallel.mappings import all_to_all
from megatron.core.transformer.moe.moe_utils import sort_chunks_by_idxs

from .multi_lora import ExpertSlotRouting, MultiLoRAGroupedExpertLinear, MultiLoRALinear


def _iter_multi_lora_modules(model):
    models = model if isinstance(model, list) else [model]
    for model_chunk in models:
        for module in model_chunk.modules():
            if isinstance(module, MultiLoRALinear):
                yield module


def set_tokens_per_adapter_slot(model, tokens_per_adapter: torch.Tensor) -> None:
    """Route a packed micro-batch to its per-slot token spans.

    ``tokens_per_adapter[i]`` is the number of contiguous tokens in the
    upcoming forward that belong to adapter slot ``i``. Must sum to the total
    token count of the micro-batch.
    """
    if tokens_per_adapter.dim() != 1:
        raise ValueError(
            "tokens_per_adapter must be a 1-D tensor of per-slot counts; "
            f"got shape {tuple(tokens_per_adapter.shape)}"
        )
    if tokens_per_adapter.is_floating_point() or tokens_per_adapter.is_complex():
        raise ValueError(
            f"tokens_per_adapter must be an integer tensor; got dtype {tokens_per_adapter.dtype}"
        )
    # One host sync per micro-batch: cache immutable split sizes for every
    # layer's fallback and any sequence-parallel narrowing.
    token_splits = tuple(int(count) for count in tokens_per_adapter.tolist())
    if any(count < 0 for count in token_splits):
        raise ValueError(
            "tokens_per_adapter must be nonnegative (negative counts produce non-monotonic "
            f"grouped-GEMM offsets); got {list(token_splits)}"
        )
    total = sum(token_splits)
    modules = list(_iter_multi_lora_modules(model))
    if modules:
        n_adapters = modules[0].n_adapters
        if len(token_splits) != n_adapters:
            raise ValueError(
                f"tokens_per_adapter has {len(token_splits)} entries but the model was built with "
                f"n_adapters={n_adapters}"
            )
        # The dense grouped GEMM consumes the counts on the model's device; move them
        # once here rather than per layer.
        first_param = next(modules[0].parameters(), None)
        if first_param is not None and tokens_per_adapter.device != first_param.device:
            tokens_per_adapter = tokens_per_adapter.to(first_param.device)
    for module in modules:
        module.tokens_per_adapter = tokens_per_adapter
        module.tokens_per_adapter_splits = token_splits
        module.tokens_per_adapter_total = total


def _split_sizes_to_list(splits) -> Optional[List[int]]:
    """Normalize a dispatcher split spec to the list form ``all_to_all`` expects."""
    if splits is None:
        return None
    if isinstance(splits, torch.Tensor):
        return splits.tolist()
    return [int(s) for s in splits]


def _co_permute_slot_ids(
    dispatcher, slot_ids: torch.Tensor, num_local_experts: int
) -> torch.Tensor:
    """Apply the dispatcher's token permutation to a per-token adapter-slot vector.

    Mirrors :class:`MoEAlltoAllTokenDispatcher`'s dispatch stages in order —
    local expert-major permute, EP all-to-all, then the local-expert sort — using
    the dispatcher's own recorded metadata, so the result is aligned row-for-row
    with the ``permuted_local_hidden_states`` the experts receive.

    The companion all-to-all carries one int32 per dispatched token, i.e.
    ``2/hidden_size`` of the hidden-state exchange it shadows.
    """
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    # Checked by class, not by attribute: the all-gather dispatcher records a
    # permutation mapping too, but its stages (TP*EP all-gather, no EP
    # all-to-all, no local-expert chunk sort) are not the ones replayed here.
    if not isinstance(dispatcher, MoEAlltoAllTokenDispatcher):
        raise NotImplementedError(
            f"Multi-LoRA on MoE experts replays MoEAlltoAllTokenDispatcher's permutation "
            f"stages; got {type(dispatcher).__name__}. Use moe_token_dispatcher_type='alltoall'."
        )
    slot_ids = slot_ids.index_select(0, dispatcher.reversed_local_input_permutation_mapping)

    if getattr(dispatcher, "ep_size", 1) > 1:
        slot_ids = all_to_all(
            dispatcher.ep_group,
            slot_ids,
            _split_sizes_to_list(dispatcher.output_splits),
            _split_sizes_to_list(dispatcher.input_splits),
        )

    # Expert TP is rejected at layer construction; assert here too because the
    # dispatcher would otherwise have gathered rows this vector does not cover.
    if getattr(dispatcher, "tp_size", 1) > 1:
        raise NotImplementedError(
            "Multi-LoRA on MoE experts requires expert_tensor_parallel_size=1, but the token "
            f"dispatcher reports expert TP size {dispatcher.tp_size}."
        )

    if num_local_experts > 1:
        slot_ids, _ = sort_chunks_by_idxs(
            slot_ids,
            dispatcher.num_global_tokens_per_local_expert.ravel(),
            dispatcher.sort_input_by_local_experts,
            fused=False,
        )
    return slot_ids


def _build_expert_slot_routing(
    dispatcher,
    tokens_per_expert: Union[torch.Tensor, Sequence[int]],
    tokens_per_adapter: torch.Tensor,
    n_adapters: int,
    num_local_experts: int,
    device: torch.device,
    tp_group,
) -> ExpertSlotRouting:
    """Derive the per-(slot, expert) segmentation of one MoE layer's dispatched tokens.

    The checks below run before the companion all-to-all in
    :func:`_co_permute_slot_ids`, so they can only fail together on all ranks —
    they depend on the micro-batch and on group sizes, which are uniform within a
    tensor-parallel group. A rank-local data corruption that tripped one of them
    on a single rank would hang its expert-parallel peers in that all-to-all
    rather than surfacing the error; every configuration-level requirement is
    therefore checked at layer construction instead, where failure is uniform.
    """
    slot_ids = torch.repeat_interleave(
        torch.arange(n_adapters, device=device, dtype=torch.int32),
        tokens_per_adapter.to(device=device),
    )

    # ``tokens_per_adapter`` counts the whole micro-batch, while a MoE layer's
    # input is sequence-parallel sharded. The shard is contiguous in the same
    # flattened order the dense layer's spans assume, so slicing by TP rank
    # recovers this rank's slot ids.
    local_tokens = int(dispatcher.hidden_shape_before_permute[0])
    if slot_ids.shape[0] != local_tokens:
        tp_size = tp_group.size()
        if slot_ids.shape[0] != local_tokens * tp_size:
            raise RuntimeError(
                f"Cannot map {slot_ids.shape[0]} adapter-slot token ids onto {local_tokens} "
                f"local MoE tokens with tensor_model_parallel_size={tp_size}. Check that "
                f"set_tokens_per_adapter_slot() was given this micro-batch's token counts."
            )
        tp_rank = tp_group.rank()
        slot_ids = slot_ids.narrow(0, tp_rank * local_tokens, local_tokens)

    slot_ids = _co_permute_slot_ids(dispatcher, slot_ids, num_local_experts)

    if isinstance(tokens_per_expert, torch.Tensor):
        per_expert = tokens_per_expert.to(device=device, dtype=torch.long)
    else:
        per_expert = torch.tensor(list(tokens_per_expert), device=device, dtype=torch.long)
    expert_ids = torch.repeat_interleave(
        torch.arange(num_local_experts, device=device, dtype=torch.long), per_expert
    )
    if expert_ids.shape[0] != slot_ids.shape[0]:
        raise RuntimeError(
            f"Dispatched token count mismatch: tokens_per_expert sums to {expert_ids.shape[0]} "
            f"but the co-permuted slot ids cover {slot_ids.shape[0]} tokens."
        )

    # Slot-major key so a stable sort yields contiguous (slot, expert) groups
    # while preserving the dispatcher's expert order inside each slot.
    keys = slot_ids.long() * num_local_experts + expert_ids
    sort_idx = torch.argsort(keys, stable=True)
    inverse_idx = torch.empty_like(sort_idx)
    inverse_idx.scatter_(0, sort_idx, torch.arange(sort_idx.shape[0], device=device))

    counts = torch.bincount(keys, minlength=n_adapters * num_local_experts)
    return ExpertSlotRouting(
        sort_idx=sort_idx,
        inverse_idx=inverse_idx,
        group_offsets=counts.cumsum(dim=0, dtype=torch.int32),
        slot_token_counts=counts.view(n_adapters, num_local_experts).sum(dim=1),
        num_tokens=int(sort_idx.shape[0]),
    )


def _make_slot_routing_hook(
    moe_layer: nn.Module, expert_layers: List[MultiLoRAGroupedExpertLinear]
):
    """Build the forward pre-hook that publishes slot routing to one MoE layer's adapters.

    The routing is rebuilt from the layer's current ``tokens_per_adapter``, so an
    activation recompute must happen while that still describes the micro-batch
    being recomputed. That holds without pipelining (each micro-batch's backward
    immediately follows its forward) — which is the only supported multi-LoRA
    configuration, since weight sync also requires
    ``pipeline_model_parallel_size == 1``. A pipelined schedule would interleave a
    later micro-batch's forward before the earlier one's recompute and would need
    the counts carried on the graph instead.
    """

    def hook(module: nn.Module, args: Tuple[Any, ...]) -> None:
        if not any(layer._adapter_enabled for layer in expert_layers):
            return None
        if len(args) < 2:
            raise RuntimeError(
                f"Expected the experts module to be called as (hidden_states, tokens_per_expert, "
                f"...); got {len(args)} positional argument(s)."
            )
        hidden_states, tokens_per_expert = args[0], args[1]
        reference = expert_layers[0]
        tokens_per_adapter = reference.tokens_per_adapter
        if tokens_per_adapter is None:
            raise RuntimeError(
                "set_tokens_per_adapter_slot(model, adapter_token_counts) must run before every "
                "forward when MoE experts carry multi-LoRA adapters."
            )
        routing = _build_expert_slot_routing(
            moe_layer.token_dispatcher,
            tokens_per_expert,
            tokens_per_adapter,
            reference.n_adapters,
            reference.num_local_experts,
            hidden_states.device,
            reference.pg_collection.tp,
        )
        for layer in expert_layers:
            layer.expert_slot_routing = routing
        return None

    return hook


def install_moe_slot_routing(model) -> int:
    """Install per-MoE-layer slot routing for wrapped grouped expert linears.

    A forward pre-hook on each MoE layer's ``experts`` module runs after the
    token dispatcher has permuted and exchanged tokens but before the expert
    GEMMs, which is the only point where both the dispatcher's permutation
    metadata and the final row order are available.

    Idempotent, and a no-op on models whose expert linears carry no adapters.
    Returns the number of MoE layers hooked.
    """
    from megatron.core.transformer.moe.moe_layer import BaseMoELayer

    installed = 0
    for model_chunk in model if isinstance(model, list) else [model]:
        for module in model_chunk.modules():
            if not isinstance(module, BaseMoELayer):
                continue
            experts = getattr(module, "experts", None)
            if experts is None:
                continue
            expert_layers = [
                m for m in experts.modules() if isinstance(m, MultiLoRAGroupedExpertLinear)
            ]
            if not expert_layers:
                continue
            if getattr(experts, "_multi_lora_slot_routing_handle", None) is not None:
                continue
            experts._multi_lora_slot_routing_handle = experts.register_forward_pre_hook(
                _make_slot_routing_hook(module, expert_layers)
            )
            installed += 1
    return installed
