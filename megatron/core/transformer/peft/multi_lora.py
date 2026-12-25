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

"""Multi-adapter LoRA layer for Megatron parallel linears.

:class:`MultiLoRALinear` wraps a single Megatron parallel linear module with
*N* concurrent LoRA adapters.  The active adapter is selected at forward time
via per-layer ``tokens_per_adapter`` set by :func:`set_tokens_per_adapter_slot`.

Forward stacks the raw weights of all adapters and uses ``torch._grouped_mm``
as an eligible fast path, with per-slot linear operations as the fallback;
TP/SP collectives are issued once around the two projections to match the
layout of the wrapped base linear.

:class:`MultiLoRAGroupedExpertLinear` is the MoE counterpart, wrapping a grouped
expert linear (``mlp.experts.linear_fc{1,2}`` of a ``TEGroupedMLP``) with one
low-rank pair per (adapter slot, local expert). Inside the experts the token
order is the dispatcher's expert-major permutation rather than the micro-batch's
adapter-major order, so ``tokens_per_adapter`` alone cannot segment it;
:func:`install_moe_slot_routing` co-permutes a per-token slot id through the
dispatcher to recover the per-(slot, expert) segmentation.
"""

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from megatron.core.tensor_parallel.mappings import (
    all_to_all_hp2sp,
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    gather_from_tensor_model_parallel_region,
    reduce_from_tensor_model_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.peft.adapters import ParallelLinearAdapter
from megatron.core.transformer.peft.expert_adapters import GroupedExpertLinearAdapter
from megatron.core.transformer.peft.lora import ModuleDict
from megatron.core.transformer.peft.utils import get_adapter_attributes_from_linear
from megatron.core.transformer.peft.wrappers import AdapterWrapper
from megatron.core.utils import ensure_params_ready

_GROUPED_MM_ALIGNMENT_BYTES = 16
_GROUPED_MM_AUTOGRAD_DTYPES = (torch.bfloat16, torch.float16)
_GROUPED_MM_MIN_CUDA_CAPABILITY = (8, 0)


def _has_grouped_mm_layout(tensor: torch.Tensor) -> bool:
    """Return whether a tensor satisfies PyTorch's CUDA grouped-MM layout contract."""
    if tensor.ndim not in (2, 3) or tensor.numel() == 0:
        return False

    alignment = _GROUPED_MM_ALIGNMENT_BYTES // tensor.element_size()
    if tensor.data_ptr() % _GROUPED_MM_ALIGNMENT_BYTES != 0:
        return False
    if tensor.ndim == 3 and tensor.stride(0) % alignment != 0:
        return False

    rows, columns = tensor.shape[-2:]
    row_stride, column_stride = tensor.stride()[-2:]
    row_major = column_stride == 1 and row_stride >= max(1, columns) and row_stride % alignment == 0
    column_major = (
        row_stride == 1 and column_stride >= max(1, rows) and column_stride % alignment == 0
    )
    return row_major or column_major


def _can_use_grouped_mm(x: torch.Tensor, grouped_weights: torch.Tensor) -> bool:
    """Return whether grouped MM is safe for forward and backward."""
    if not hasattr(torch, "_grouped_mm") or not x.is_cuda or not grouped_weights.is_cuda:
        return False
    if x.dtype not in _GROUPED_MM_AUTOGRAD_DTYPES or grouped_weights.dtype != x.dtype:
        return False
    if torch.cuda.get_device_capability(x.device) < _GROUPED_MM_MIN_CUDA_CAPABILITY:
        return False

    # Backward applies the same 16-byte stride validation to its contiguous
    # output gradient, whose row stride is the projection's output width.
    output_width = grouped_weights.shape[-1]
    if output_width * x.element_size() % _GROUPED_MM_ALIGNMENT_BYTES != 0:
        return False
    return _has_grouped_mm_layout(x) and _has_grouped_mm_layout(grouped_weights)


def _dense_multi_lora_mm(
    x: torch.Tensor,
    stacked_weights: torch.Tensor,
    *,
    token_splits: Tuple[int, ...],
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Apply one dense Multi-LoRA projection with an eligible grouped-MM fast path."""
    grouped_weights = stacked_weights.transpose(-2, -1)
    if all(split > 0 for split in token_splits) and _can_use_grouped_mm(x, grouped_weights):
        return torch._grouped_mm(x, grouped_weights, offsets)

    inputs = x.split(token_splits, dim=0)
    return torch.cat(
        [
            F.linear(adapter_input, adapter_weight)
            for adapter_input, adapter_weight in zip(inputs, stacked_weights)
        ]
    )


class MultiLoRALinear(AdapterWrapper):
    """Megatron parallel linear wrapped with *N* concurrent LoRA adapters.

    Each adapter slot is a :class:`ParallelLinearAdapter` stored in an
    ``ModuleDict``. Forward uses grouped GEMM when eligible and otherwise
    falls back to per-slot linear operations, with one set of TP/SP comms.

    Each slot has independent checkpoint and optimizer parameters.
    """

    def __init__(
        self,
        to_wrap: nn.Module,
        n_adapters: int,
        dim: int,
        alpha: float,
        full_name: str,
        pg_collection,
        column_init_method: str = "xavier",
        row_init_method: str = "zero",
        dropout: float = 0.0,
        dropout_position: str = "pre",
        a2a_experimental: bool = False,
    ) -> None:
        nn.Module.__init__(self)
        # The fused Multi-LoRA forward below never runs each adapter's own
        # ParallelLinearAdapter.forward, so adapter dropout would be silently
        # dropped. Reject dropout>0 loudly instead of pretending to apply it.
        assert dropout == 0.0, (
            f"MultiLoRALinear fused projection path does not apply adapter dropout "
            f"(got dropout={dropout}); set dropout/--lora-dropout to 0."
        )
        self.to_wrap = to_wrap
        self.pg_collection = pg_collection
        self._base_returns_tuple = True
        self._adapter_enabled = True
        self.n_adapters = n_adapters
        self.max_rank = dim
        # Read by forward's diagnostics (and by callers that route on the wrapped
        # module's name), like MultiLoRAGroupedExpertLinear already does.
        self.base_linear_name = full_name

        attrs = get_adapter_attributes_from_linear(to_wrap, pg_collection=pg_collection)

        # input_is_parallel distinguishes column-parallel base (False, e.g. linear_qkv,
        # linear_fc1) from row-parallel base (True, e.g. linear_proj, linear_fc2).
        # It controls which TP collective runs between the two adapter projections and
        # whether the second GEMM's output needs to be all-gathered to match the
        # wrapped base linear's output layout.
        self.input_is_parallel = attrs.input_is_parallel
        self.disable_sequence_parallel_comm = attrs.disable_sequence_parallel_comm
        # False for replicated bases (TELinear parallel_mode="duplicated", e.g. MLA
        # q/kv down-projections): their adapters are unsharded and need no TP
        # collectives between the two adapter projections.
        self.base_linear_is_parallel = attrs.base_linear_is_parallel
        self.replicate_adapter = attrs.replicate_adapter
        self.use_a2a = a2a_experimental
        self._adapter_in_features = attrs.in_features
        self._adapter_out_features = attrs.out_features
        # Row-parallel adapters gather their output to full width; column-parallel
        # adapters keep an output shard; replicated adapters already produce full width.
        self._gather_output = not self.replicate_adapter and (
            attrs.input_is_parallel or not attrs.base_linear_is_parallel
        )

        # One ParallelLinearAdapter per slot gives per-adapter optimizer state
        # isolation, clean checkpoint serialization, and bridge export compatibility.
        # Adapter kwargs mirror the single-LoRA path (LoRA.transform).
        self.adapter = ModuleDict(
            {
                str(i): ParallelLinearAdapter(
                    in_features=attrs.in_features,
                    out_features=attrs.out_features,
                    dim=dim,
                    base_linear_name=full_name,
                    pg_collection=pg_collection,
                    activation="identity",
                    alpha=alpha,
                    input_is_parallel=attrs.input_is_parallel,
                    column_init_method=column_init_method,
                    row_init_method=row_init_method,
                    model_parallel_config=getattr(to_wrap, "config", None),
                    disable_tensor_parallel_comm=attrs.disable_tensor_parallel_comm,
                    disable_sequence_parallel_comm=attrs.disable_sequence_parallel_comm,
                    base_linear_is_parallel=attrs.base_linear_is_parallel,
                    replicate_adapter=attrs.replicate_adapter,
                    a2a_experimental=a2a_experimental,
                    dropout=dropout,
                    dropout_position=dropout_position,
                )
                for i in range(n_adapters)
            }
        )

        self.tokens_per_adapter: Optional[torch.Tensor] = None
        # Immutable host metadata is cached alongside tokens_per_adapter so
        # forward never synchronizes each layer to recover split sizes.
        self.tokens_per_adapter_splits: Optional[Tuple[int, ...]] = None
        self.tokens_per_adapter_total: Optional[int] = None
        # The buffers live where the adapters just built above live: that follows the
        # active construction context (CPU initialization with a visible GPU, a
        # ``torch.device("meta")`` build, or the accelerator), and it also covers a
        # tied output layer (``skip_weight_param_allocation=True``) that owns no
        # weight of its own. The dtype stays the compute dtype -- the wrapped weight's
        # when there is one, else the model-parallel config's ``params_dtype`` -- because
        # the adapters may still be fp32 here and the alpha/rank scaling must never
        # promote the activation dtype.
        device = next(self.adapter.parameters()).device
        reference = next(to_wrap.parameters(), None)
        dtype = reference.dtype if reference is not None else to_wrap.config.params_dtype
        # The recipe restores slot rank and alpha when the wrapper is rebuilt.
        self.register_buffer(
            "alpha_values",
            torch.full((n_adapters,), alpha, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "rank_values",
            torch.full((n_adapters,), dim, dtype=dtype, device=device),
            persistent=False,
        )

    def forward(
        self, x: torch.Tensor, *args: Any, **kwargs: Any
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply the adapter assigned to each contiguous span of packed tokens."""
        linear_output, bias, layernorm_output = self.base_linear_forward(x, *args, **kwargs)

        if not self._adapter_enabled:
            return linear_output, bias

        tokens_per_adapter = self.tokens_per_adapter
        token_splits = self.tokens_per_adapter_splits
        if tokens_per_adapter is None or token_splits is None:
            raise ValueError("Call set_tokens_per_adapter_slot before each microbatch")
        x = layernorm_output.contiguous()

        # SP gather (once) — for column-parallel base layers without an LN-fused
        # gather, the layernorm output is still SP-sharded and must be gathered
        # to full sequence before the adapter matmul.
        if not self.disable_sequence_parallel_comm and not self.input_is_parallel:
            x = gather_from_sequence_parallel_region(x, group=self.pg_collection.tp)

        elif not self.input_is_parallel and not self.replicate_adapter:
            # The raw A matmul bypasses ColumnParallelLinear input-gradient reduction.
            x = copy_to_tensor_model_parallel_region(x, group=self.pg_collection.tp)

        x_flat = x.reshape(-1, x.shape[-1])

        # A replicated base (e.g. MLA q/kv down-projections) does no SP gather —
        # under sequence parallelism it consumes the SP shard directly, so the
        # per-slot spans must be narrowed to this rank's contiguous token window.
        # The shard is contiguous in the same sequence-major flattening the spans
        # address (same invariant as the MoE slot routing's SP narrow).
        total = self.tokens_per_adapter_total
        if self.replicate_adapter and total is not None and x_flat.shape[0] != total:
            tp_size = self.pg_collection.tp.size()
            if x_flat.shape[0] * tp_size != total:
                raise RuntimeError(
                    f"{self.base_linear_name}: adapter token spans cover {total} tokens but the "
                    f"base linear received {x_flat.shape[0]} rows, which is not the full batch "
                    f"or its 1/{tp_size} sequence-parallel shard. Check that "
                    f"set_tokens_per_adapter_slot() was given this micro-batch's counts."
                )
            start = self.pg_collection.tp.rank() * x_flat.shape[0]
            token_splits = _narrow_token_counts_to_window(token_splits, start, x_flat.shape[0])
            tokens_per_adapter = tokens_per_adapter.new_tensor(token_splits)

        if sum(token_splits) != x_flat.shape[0]:
            raise ValueError("Adapter slot counts must cover every token in this microbatch")
        offsets = tokens_per_adapter.cumsum(dim=0, dtype=torch.int32)

        # Reading weights directly bypasses the projection modules' gather pre-hooks.
        ensure_params_ready(self.adapter.parameters())
        stacked_A = torch.stack([a.linear_in.weight for a in self.adapter.values()])
        stacked_B = torch.stack([a.linear_out.weight for a in self.adapter.values()])

        mid = _dense_multi_lora_mm(x_flat, stacked_A, token_splits=token_splits, offsets=offsets)

        # TP collective between A and B: row-parallel A needs an all-reduce;
        # column-parallel A needs an all-gather; replicated A is already complete.
        if not self.replicate_adapter:
            if self.input_is_parallel:
                mid = reduce_from_tensor_model_parallel_region(mid, group=self.pg_collection.tp)
            else:
                mid = gather_from_tensor_model_parallel_region(mid, group=self.pg_collection.tp)

        if not self.replicate_adapter:
            # B owns output shards, so sum its partial dInput across TP.
            mid = copy_to_tensor_model_parallel_region(mid, group=self.pg_collection.tp)
        out = _dense_multi_lora_mm(mid, stacked_B, token_splits=token_splits, offsets=offsets)

        # Per-token scaling is applied *before* the output-side TP/SP comms.
        # ``per_token_scaling`` is indexed by the full token count
        # (``tokens_per_adapter`` sums to it); doing it after a sequence-parallel
        # scatter would leave ``out`` with ``tokens/tp`` rows and crash here.
        # The ratio is computed and applied in the activation dtype: a ratio not
        # exactly representable there (e.g. alpha/rank = 32/24 in bf16) is
        # rounded, while the rollout engine (sglang) multiplies the exact fp32
        # ratio into an fp32 accumulator. Where train/rollout parity at that
        # level matters, keep alpha/rank ratios exactly representable; closing
        # the gap entirely would require applying the scaling in fp32.
        scaling = self.alpha_values / self.rank_values
        per_token_scaling = torch.repeat_interleave(scaling, tokens_per_adapter).unsqueeze(-1)
        out = out * per_token_scaling

        # Match the wrapped base linear's output layout: row-parallel base
        # produces a fully-summed [tokens, h_out] tensor (which we then SP
        # scatter); column-parallel base keeps the [tokens, h_out/tp] shard.
        if self._gather_output:
            out = gather_from_tensor_model_parallel_region(out, group=self.pg_collection.tp)

        if not self.disable_sequence_parallel_comm and self.input_is_parallel:
            if self.use_a2a:
                out = all_to_all_hp2sp(out, group=self.pg_collection.tp)
            else:
                out = scatter_to_sequence_parallel_region(out, group=self.pg_collection.tp)

        out = self.gather_adapter_output(out, *args, **kwargs)
        return linear_output + out.reshape(linear_output.shape), bias

    def _apply_rank_mask(self, idx: int, actual_rank: int) -> None:
        """Zero padded rows of A and padded cols of B for slot ``idx``.

        For column-parallel base layers (``linear_qkv``, ``linear_fc1``)
        ``linear_in.weight`` is sharded across TP — rank ``r`` owns global
        rows ``[r*L : (r+1)*L]`` where ``L = max_rank/tp``. For row-parallel
        base it is replicated. Map the global cutoff ``actual_rank`` into
        the local shard before zeroing.

        With both sides zero in the padded region, the autograd chain through
        the two GEMMs keeps the gradient zero there too — no periodic
        re-masking needed during training.
        """
        if actual_rank >= self.max_rank:
            return
        adapter = self.adapter[str(idx)]
        local_rank_dim = adapter.linear_in.weight.shape[0]
        if local_rank_dim < self.max_rank:
            tp_rank = self.pg_collection.tp.rank()
            shard_start = tp_rank * local_rank_dim
            local_start = max(0, actual_rank - shard_start)
        else:
            local_start = actual_rank
        with torch.no_grad():
            if local_start < local_rank_dim:
                adapter.linear_in.weight.data[local_start:].zero_()
            adapter.linear_out.weight.data[:, actual_rank:].zero_()


@dataclass
class ExpertSlotRouting:
    """Per-forward mapping from dispatched expert tokens to adapter slots.

    Built once per MoE layer forward by :func:`install_moe_slot_routing`'s hook
    and shared by that layer's ``linear_fc1``/``linear_fc2`` adapters, which see
    the same rows in the same order.

    Attributes:
        sort_idx: Permutation ordering the dispatched tokens by
            ``(slot, local_expert)``, so one grouped GEMM covers every
            (slot, expert) pair.
        inverse_idx: Inverse of ``sort_idx``, restoring the base layer's order.
        group_offsets: Inclusive cumsum of the ``n_adapters * num_local_experts``
            group sizes, in ``slot``-major order (group ``s * E + e``).
        slot_token_counts: Tokens per slot, for per-token alpha/rank scaling.
        num_tokens: Row count the routing was built for; guards against a base
            layer that pads its input (e.g. fp8 quantization padding).
    """

    sort_idx: torch.Tensor
    inverse_idx: torch.Tensor
    group_offsets: torch.Tensor
    slot_token_counts: torch.Tensor
    num_tokens: int


class MultiLoRAGroupedExpertLinear(MultiLoRALinear):
    """Grouped MoE expert linear wrapped with *N* concurrent LoRA adapters.

    One :class:`GroupedExpertLinearAdapter` per slot, i.e. an independent
    low-rank pair per (slot, local expert). Reusing the single-LoRA adapter
    class keeps the packed ``[num_local_experts, ...]`` weight layout that the
    bridge's grouped-expert export and distributed checkpointing already
    understand; this class only owns the multi-slot forward.

    Subclassing :class:`MultiLoRALinear` is deliberate: the slot lifecycle
    helpers here and the ``isinstance``-based multi-LoRA discovery in downstream
    consumers (per-slot optimizers, adapter-state zeroing) then pick expert
    layers up with no changes.

    Unlike the dense layer, the wrapped base sits *inside* the experts, where
    rows are the dispatcher's expert-major permutation of tokens from every EP
    rank — ``tokens_per_adapter`` does not segment it. The per-forward
    :class:`ExpertSlotRouting` supplies that segmentation instead.
    """

    def __init__(
        self,
        to_wrap: nn.Module,
        n_adapters: int,
        dim: int,
        alpha: float,
        full_name: str,
        pg_collection,
        num_local_experts: int,
        column_init_method: str = "xavier",
        row_init_method: str = "zero",
        dropout: float = 0.0,
        dropout_position: str = "pre",
    ) -> None:
        nn.Module.__init__(self)
        # Same reason as the dense layer: the grouped-GEMM forward never runs an
        # adapter's own forward, so dropout would be silently dropped.
        assert dropout == 0.0, (
            f"MultiLoRAGroupedExpertLinear grouped-GEMM path does not apply adapter dropout "
            f"(got dropout={dropout}); set dropout/--lora-dropout to 0."
        )
        self.to_wrap = to_wrap
        self.pg_collection = pg_collection
        self._base_returns_tuple = True
        self._adapter_enabled = True
        self.n_adapters = n_adapters
        self.max_rank = dim
        self.base_linear_name = full_name
        self.num_local_experts = num_local_experts

        # Not defensive: the dispatch requirements below are the only thing standing
        # between an unsupported MoE config and silently mis-routed expert tokens, so
        # a missing config must fail rather than let every check read its default.
        config = to_wrap.config
        expert_tp_size = pg_collection.expt_tp.size()
        # Expert TP would shard the adapter's rank axis and require ETP
        # collectives between the two GEMMs. Refuse rather than inherit the
        # single-LoRA grouped adapter's per-shard factorization, which is not
        # equivalent to the full LoRA product for a row-parallel base.
        if expert_tp_size and expert_tp_size > 1:
            raise NotImplementedError(
                f"Multi-LoRA on MoE experts requires expert_tensor_parallel_size=1 "
                f"(got {expert_tp_size}) for {full_name}."
            )
        # TEGroupedMLP pads its input to the quantization alignment before
        # calling the grouped linears, which would desynchronize the row order
        # the slot routing was built for.
        if getattr(config, "fp8", None) or getattr(config, "fp4", None):
            raise NotImplementedError(
                f"Multi-LoRA on MoE experts does not support fp8/fp4 expert quantization "
                f"(quantization padding changes the dispatched token order) for {full_name}."
            )
        # The remaining dispatch requirements are checked here, at model build
        # time, rather than in the routing hook: a hook that raises on only some
        # ranks would leave its peers waiting in the companion all-to-all.
        dispatcher_type = getattr(config, "moe_token_dispatcher_type", None)
        if dispatcher_type != "alltoall":
            raise NotImplementedError(
                f"Multi-LoRA on MoE experts requires moe_token_dispatcher_type='alltoall' "
                f"(got {dispatcher_type!r}) for {full_name}: the slot routing replays that "
                f"dispatcher's permutation stages."
            )
        # With fusion on, the dispatcher's recorded permutation is TE's row_id_map
        # — a per-(expert, token) destination table with -1 for unrouted pairs —
        # which is only meaningful to the matching fused unpermute, not as a
        # gather index over local tokens.
        if getattr(config, "moe_permute_fusion", False):
            raise NotImplementedError(
                f"Multi-LoRA on MoE experts requires moe_permute_fusion=False (got True) for "
                f"{full_name}: the fused permute records a row_id_map instead of a token gather "
                f"index, so the adapter cannot follow the dispatcher's permutation."
            )
        if config.moe_pad_expert_input_to_capacity or config.moe_use_grouped_tensor:
            raise NotImplementedError(
                "Multi-LoRA on MoE experts does not support capacity padding or "
                f"moe_use_grouped_tensor for {full_name} (the drop-and-pad dispatch "
                "has no slot-routing implementation)."
            )

        attrs = get_adapter_attributes_from_linear(
            to_wrap, is_expert=True, pg_collection=pg_collection
        )
        self.input_is_parallel = attrs.input_is_parallel
        # With expert TP disabled the adapter needs no TP/SP collectives at all:
        # the base grouped linear issues none, and the dispatched rows it is
        # handed are already gathered to full sequence.
        self.disable_sequence_parallel_comm = True
        self.use_a2a = False
        self._gather_output = False

        first_param = next(to_wrap.parameters())
        self.adapter = ModuleDict(
            {
                str(i): GroupedExpertLinearAdapter(
                    attrs.in_features,
                    attrs.out_features,
                    dim,
                    num_local_experts=num_local_experts,
                    base_linear_name=full_name,
                    pg_collection=pg_collection,
                    activation="identity",
                    column_init_method=column_init_method,
                    row_init_method=row_init_method,
                    input_is_parallel=attrs.input_is_parallel,
                    dropout=dropout,
                    dropout_position=dropout_position,
                    model_parallel_config=config,
                    alpha=alpha,
                    base_linear_is_parallel=attrs.base_linear_is_parallel,
                    params_device=first_param.device,
                    params_dtype=first_param.dtype,
                )
                for i in range(n_adapters)
            }
        )

        self.tokens_per_adapter: Optional[torch.Tensor] = None
        # Written by set_tokens_per_adapter_slot alongside tokens_per_adapter;
        # unused here (the slot-routing hook owns the expert-side SP narrow).
        self.tokens_per_adapter_total: Optional[int] = None
        # Republished by the MoE-layer forward pre-hook on every experts forward
        # (including recompute replays), so it is never stale when read; the None
        # here only guards a forward that runs before install_moe_slot_routing.
        self.expert_slot_routing: Optional[ExpertSlotRouting] = None
        device = first_param.device
        dtype = first_param.dtype
        self.register_buffer(
            "alpha_values",
            torch.full((n_adapters,), alpha, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "rank_values",
            torch.full((n_adapters,), dim, dtype=dtype, device=device),
            persistent=False,
        )

    def forward(
        self, x: torch.Tensor, *args: Any, **kwargs: Any
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        linear_output, bias, layernorm_output = self.base_linear_forward(x, *args, **kwargs)

        if not self._adapter_enabled:
            return linear_output, bias

        routing = self.expert_slot_routing
        if routing is None:
            raise RuntimeError(
                f"{self.base_linear_name}: no expert slot routing for this forward. "
                f"install_moe_slot_routing(model) must run after MultiLoRA is applied (it is "
                f"called by MultiLoRA.__call__), and set_tokens_per_adapter_slot(model, counts) "
                f"before every forward."
            )

        x_flat = layernorm_output.reshape(-1, layernorm_output.shape[-1])

        # Every slot's weights must stay in the autograd graph even when this
        # rank's experts received no tokens: Megatron's grad buffers expect a
        # grad hook per trainable parameter, and a slot missing from the graph
        # would leave its bucket incomplete. torch.stack below provides that in
        # the normal path; the empty path needs an explicit zero term.
        ensure_params_ready(self.adapter.parameters())
        if routing.num_tokens == 0:
            zero_term = (
                sum(
                    (a.linear_in.weight.sum() + a.linear_out.weight.sum())
                    for a in self.adapter.values()
                )
                * 0.0
            )
            return linear_output + zero_term, bias

        if x_flat.shape[0] != routing.num_tokens:
            raise RuntimeError(
                f"{self.base_linear_name}: base layer received {x_flat.shape[0]} rows but the "
                f"slot routing was built for {routing.num_tokens}. The base grouped linear must "
                f"not pad or reorder its input between dispatch and the expert GEMMs."
            )

        # [n_adapters, num_local_experts, ...] -> one group per (slot, expert),
        # slot-major so group index s*E+e matches the sort key below. The stack
        # is a copy, but it is what keeps every slot in the graph (see above).
        stacked_A = torch.stack([a.linear_in.weight for a in self.adapter.values()])
        stacked_B = torch.stack([a.linear_out.weight for a in self.adapter.values()])
        num_groups = stacked_A.shape[0] * stacked_A.shape[1]
        grouped_A = stacked_A.reshape(num_groups, *stacked_A.shape[2:])
        grouped_B = stacked_B.reshape(num_groups, *stacked_B.shape[2:])

        x_sorted = x_flat.index_select(0, routing.sort_idx)
        a_t = grouped_A.transpose(-2, -1)
        b_t = grouped_B.transpose(-2, -1)
        # A produces a contiguous intermediate with an aligned row width, so it
        # satisfies B's input layout once both projections pass the layout checks.
        if _can_use_grouped_mm(x_sorted, a_t) and _can_use_grouped_mm(x_sorted, b_t):
            mid = torch._grouped_mm(x_sorted, a_t, routing.group_offsets)
            out = torch._grouped_mm(mid, b_t, routing.group_offsets)
        else:
            # Only the per-group linear fallback needs the split sizes on the host.
            splits = tuple(
                routing.group_offsets.diff(prepend=routing.group_offsets.new_zeros(1)).tolist()
            )
            mid = _dense_multi_lora_mm(
                x_sorted, grouped_A, token_splits=splits, offsets=routing.group_offsets
            )
            out = _dense_multi_lora_mm(
                mid, grouped_B, token_splits=splits, offsets=routing.group_offsets
            )

        # Scaling is applied in sorted (slot-major) order, before unsorting.
        # Same dtype caveat as the dense layer: the ratio is rounded to the
        # activation dtype while sglang multiplies an exact fp32 ratio.
        scaling = self.alpha_values / self.rank_values
        out = out * torch.repeat_interleave(scaling, routing.slot_token_counts).unsqueeze(-1)
        out = out.index_select(0, routing.inverse_idx)

        return linear_output + out.reshape(linear_output.shape), bias

    def _apply_rank_mask(self, idx: int, actual_rank: int) -> None:
        """Zero the padded rank rows of A and rank columns of B for slot ``idx``.

        Packed grouped-expert weights are ``[num_local_experts, rank, in]`` and
        ``[num_local_experts, out, rank]``, so the rank axis is 1 and -1
        respectively, for every local expert at once. ``__init__`` rejects
        expert TP, so the rank axis is never sharded and needs no local
        remapping (unlike the dense layer).
        """
        if actual_rank >= self.max_rank:
            return
        adapter = self.adapter[str(idx)]
        with torch.no_grad():
            adapter.linear_in.weight.data[:, actual_rank:, :].zero_()
            adapter.linear_out.weight.data[..., actual_rank:].zero_()


def _narrow_token_counts_to_window(
    counts: Sequence[int], start: int, num_rows: int
) -> Tuple[int, ...]:
    """Intersect contiguous per-slot token spans with the window ``[start, start + num_rows)``.

    ``counts[i]`` tokens of slot ``i`` occupy the rows ``[cum[i-1], cum[i])`` of the
    sequence-major flattened micro-batch. A base linear that consumes the
    sequence-parallel shard sees only ``num_rows`` of those rows starting at
    ``start``, so its spans are the per-slot overlap with that window.
    """
    end = start + num_rows
    slot_start = 0
    narrowed = []
    for count in counts:
        slot_end = slot_start + count
        narrowed.append(max(0, min(slot_end, end) - max(slot_start, start)))
        slot_start = slot_end
    return tuple(narrowed)
