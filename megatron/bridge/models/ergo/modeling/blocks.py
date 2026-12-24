# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Ergo decoder blocks: Megatron-Core modules with Ergo's FP32 norms, residual gates and MoE."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.autograd.function import FunctionCtx
from torch.utils.checkpoint import checkpoint

from megatron.core.dist_checkpointing.utils import replace_prefix_for_sharding
from megatron.core.models.backends import get_backend
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.ops._backends import require
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mlp_layer import MLPLayer
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    is_batch_invariant_mode_enabled,
)
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules, SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.moe_utils import get_align_size_for_quantization
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import (
    MoETransformerLayer,
    TransformerLayer,
    TransformerLayerSubmodules,
)
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    make_sharded_tensors_for_checkpoint,
)
from megatron.core.utils import get_pg_rank, get_pg_size

# :class:`ErgoNorm` ``output_dtype`` that resolves to ``config.params_dtype`` at build time.
PARAMS_DTYPE = "params_dtype"


def uses_nccl_ep(config: TransformerConfig) -> bool:
    """Whether dispatch uses NCCL EP's aligned, device-resident token counts."""
    return (
        config.moe_token_dispatcher_type == "flex"
        and config.moe_flex_dispatcher_backend == "ncclep"
    )


def _parameter_device(config: TransformerConfig) -> str | int:
    if getattr(config, "init_model_with_meta_device", False):
        return "meta"
    return "cpu" if config.use_cpu_initialization else torch.cuda.current_device()


def _ergo_norm_pre_hook(module: nn.Module, args: tuple) -> tuple:
    """Record the caller's dtype and hand the norm an FP32 input."""
    hidden_states = args[0]
    module._ergo_norm_input_dtype = hidden_states.dtype
    return (hidden_states.float(), *args[1:])


def _ergo_norm_post_hook(module: nn.Module, args: tuple, output: Tensor) -> Tensor:
    """Round the FP32 result once, to the configured output dtype or the caller's dtype."""
    output_dtype = module._ergo_norm_output_dtype or module._ergo_norm_input_dtype
    return output.to(output_dtype)


def ergo_norm(
    config: TransformerConfig,
    hidden_size: int,
    eps: float,
    *,
    norm_cls: Callable[..., nn.Module],
    output_dtype: torch.dtype | None = None,
) -> nn.Module:
    """Build the backend RMSNorm with an FP32 weight and FP32 compute, rounded once.

    As in transformers' ``ErgoRMSNorm``; ``output_dtype=None`` keeps the input dtype. The casts are
    forward hooks on the backend module itself, so its weight stays ``<slot>.weight``.
    """
    norm = norm_cls(config=config, hidden_size=hidden_size, eps=eps)
    if getattr(norm, "returns_residual", False):
        raise ValueError(
            "Ergo norms do not support fused residual RMSNorm (fused_residual_rmsnorm)."
        )
    if getattr(norm, "bias", None) is not None:
        raise ValueError(f"Ergo norms are RMSNorms without a bias; {type(norm).__name__} has one.")
    norm.weight.data = norm.weight.data.float()
    mark_keep_in_fp32(norm.weight)
    norm._ergo_norm_output_dtype = output_dtype
    norm._ergo_norm_input_dtype = None
    norm.register_forward_pre_hook(_ergo_norm_pre_hook)
    norm.register_forward_hook(_ergo_norm_post_hook)
    return norm


class ErgoNorm:
    """``ModuleSpec``-usable constructor for :func:`ergo_norm`.

    ``output_dtype=PARAMS_DTYPE`` resolves to ``config.params_dtype`` at build time.
    """

    def __new__(
        cls,
        config: TransformerConfig,
        hidden_size: int,
        eps: float = 1e-5,
        *,
        norm_cls: Callable[..., nn.Module],
        output_dtype: torch.dtype | str | None = None,
    ) -> nn.Module:
        """Build the FP32 norm."""
        if output_dtype == PARAMS_DTYPE:
            output_dtype = config.params_dtype
        return ergo_norm(config, hidden_size, eps, norm_cls=norm_cls, output_dtype=output_dtype)


def _ergo_norm_spec(
    norm_cls: Callable[..., nn.Module], output_dtype: torch.dtype | str | None
) -> ModuleSpec:
    return ModuleSpec(module=ErgoNorm, params={"norm_cls": norm_cls, "output_dtype": output_dtype})


def _round_qk_to_value_dtype(module: nn.Module, args: tuple) -> tuple:
    """Core-attention pre-hook: round the FP32-rotated query and key once, to the value dtype."""
    query, key, value = args[:3]
    return (query.to(value.dtype), key.to(value.dtype), value, *args[3:])


class ErgoSelfAttention(SelfAttention):
    """``SelfAttention`` with RoPE on FP32 Q/K, as in transformers' ``apply_rotary_pos_emb``.

    A core-attention pre-hook rounds the rotated Q/K to the value dtype; NoPE layers get no upcast.
    """

    def __init__(self, config: TransformerConfig, *args: Any, **kwargs: Any) -> None:
        super().__init__(config, *args, **kwargs)
        self.core_attention.register_forward_pre_hook(_round_qk_to_value_dtype)

    def forward_pre_attn_and_core_attn(self, *args: Any, **kwargs: Any) -> Tensor:
        """Refuse dynamic batching, whose attention path bypasses the core-attention pre-hook."""
        context = kwargs.get("inference_context", args[3] if len(args) > 3 else None)
        context = context or kwargs.get("inference_params")
        if context is not None and context.is_dynamic_batching():
            raise ValueError(
                "Ergo does not support dynamic-batching inference; use static batching so core "
                "attention rounds the rotated Q/K."
            )
        return super().forward_pre_attn_and_core_attn(*args, **kwargs)

    def get_query_key_value_tensors(
        self,
        hidden_states: Tensor,
        key_value_states: Tensor | None = None,
        output_gate: bool = False,
        split_qkv: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return the base class's Q, K, V, with Q and K in FP32 on RoPE layers."""
        if not split_qkv or output_gate:
            raise ValueError(
                "Ergo attention needs split Q/K/V without an output gate (no fused QKV RoPE)."
            )
        query, key, value = super().get_query_key_value_tensors(
            hidden_states, key_value_states, output_gate=output_gate, split_qkv=split_qkv
        )
        # NoPE layer (the test Attention.forward uses to skip RoPE): no FP32 upcast.
        if self.config.no_rope_freq and self.config.no_rope_freq[self.layer_number - 1]:
            return query, key, value
        return query.float(), key.float(), value


class ErgoResidualGate(nn.Module):
    """Post-norm a branch and mix it into the FP32 residual with a learned gate.

    As in transformers' ``ErgoResidualGate``. Fills the BDA slot
    (``gate(training, fused)((output, bias), residual, dropout)``) of a stock ``TransformerLayer``.
    """

    def __init__(self, config: TransformerConfig, *, norm_cls: Callable[..., nn.Module]) -> None:
        super().__init__()
        device = _parameter_device(config)
        self.gate = nn.Parameter(
            torch.zeros(config.hidden_size, dtype=torch.float32, device=device)
        )
        self.gate.sequence_parallel = config.sequence_parallel
        mark_keep_in_fp32(self.gate)
        self.post_norm = ergo_norm(
            config,
            config.hidden_size,
            config.layernorm_epsilon,
            norm_cls=norm_cls,
            output_dtype=torch.float32,
        )

    def reset_parameters(self) -> None:
        """Initialize the gate when FSDP materializes a meta module."""
        nn.init.zeros_(self.gate)

    def forward(
        self, training: bool, fused: bool
    ) -> Callable[[tuple[Tensor, Tensor | None], Tensor, float], Tensor]:
        """Return the residual operation for Megatron-Core's BDA call convention."""
        del training, fused
        return self._mix

    def _mix(
        self, output_with_bias: tuple[Tensor, Tensor | None], residual: Tensor, dropout: float
    ) -> Tensor:
        output, bias = output_with_bias
        if bias is not None:
            raise ValueError("Ergo branches are bias-free; the residual gate received a bias.")
        if dropout:
            raise ValueError("Ergo's residual gate requires hidden_dropout=0.")
        branch = self.post_norm(output.float())
        weight = self.gate.float()
        branch_gate = torch.sigmoid(weight)
        residual_gate = torch.sqrt(1.0 + branch_gate) * torch.exp(-0.5 * F.softplus(weight))
        return branch_gate * branch + residual_gate * residual


# Elements of the gathered FP32 expert scales materialized at once (64 MiB).
EXPERT_SCALE_CHUNK_ELEMENTS = 1 << 24


def _row_chunks(rows: int, hidden: int) -> list[slice]:
    step = max(1, EXPERT_SCALE_CHUNK_ELEMENTS // max(1, hidden))
    return [slice(start, start + step) for start in range(0, rows, step)]


class _ExpertScale(torch.autograd.Function):
    """``(normalized * weight[expert_ids]).to(dtype)``, gathering the scales in row chunks.

    Forward and gradients are bitwise the one-shot form of transformers' ``ErgoExpertNorm``: the
    products are elementwise, and ``index_put_`` accumulates the weight gradient row by row in
    the same order whether it gets the rows at once or in consecutive chunks.
    """

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        normalized: Tensor,
        expert_ids: Tensor,
        dtype: torch.dtype,
        *weights: Tensor,
    ) -> Tensor:
        weight = torch.stack(weights)
        output = torch.empty(normalized.shape, dtype=dtype, device=normalized.device)
        for rows in _row_chunks(*normalized.shape):
            output[rows] = normalized[rows] * weight[expert_ids[rows]]
        ctx.save_for_backward(normalized, expert_ids, weight)
        return output

    @staticmethod
    def backward(ctx: FunctionCtx, grad_output: Tensor) -> tuple[Tensor | None, ...]:
        normalized, expert_ids, weight = ctx.saved_tensors
        grad_normalized = torch.empty_like(normalized)
        grad_weight = torch.zeros_like(weight)
        for rows in _row_chunks(*normalized.shape):
            grad = grad_output[rows].float()
            grad_normalized[rows] = grad * weight[expert_ids[rows]]
            grad_weight.index_put_((expert_ids[rows],), grad * normalized[rows], accumulate=True)
        return grad_normalized, None, None, *grad_weight.unbind()


class ErgoExpertNorm(nn.Module):
    """Per-expert FP32 RMSNorm on the routed outputs, as in transformers' ``ErgoExpertNorm``.

    One ``weight{i}`` per local expert: an expert parameter (``allreduce=False``), checkpointed by
    its global expert index.
    """

    # The weight{N} names are what the bridge renumbers under EP; see the FIXME in ergo_bridge.py.
    def __init__(
        self,
        num_local_experts: int,
        hidden_size: int,
        eps: float,
        config: TransformerConfig,
        *,
        pg_collection: ProcessGroupCollection | None = None,
    ) -> None:
        super().__init__()
        self.num_local_experts = num_local_experts
        self.eps = eps
        self.pg_collection = pg_collection
        device = _parameter_device(config)
        for expert in range(num_local_experts):
            weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32, device=device))
            weight.allreduce = False
            weight.sequence_parallel = False
            mark_keep_in_fp32(weight)
            self.register_parameter(f"weight{expert}", weight)

    def reset_parameters(self) -> None:
        """Initialize the scales when FSDP materializes a meta module."""
        for expert in range(self.num_local_experts):
            nn.init.ones_(getattr(self, f"weight{expert}"))

    def forward(self, hidden_states: Tensor, tokens_per_expert: Tensor | list[int]) -> Tensor:
        """Normalize each row with its local expert's scale; rows are grouped by expert."""
        device = hidden_states.device
        if isinstance(tokens_per_expert, Tensor):
            # Pinned host counts copy asynchronously, pageable ones synchronize, device ones no-op.
            counts = tokens_per_expert.to(device, non_blocking=True)
        else:
            counts = torch.as_tensor(tokens_per_expert, device=device)
        weights = [getattr(self, f"weight{e}") for e in range(self.num_local_experts)]
        # Recomputed in backward, so autograd keeps the input, not FP32 [rows, hidden] copies.
        return checkpoint(
            self._normalize,
            hidden_states,
            counts,
            *weights,
            use_reentrant=False,
            preserve_rng_state=False,
        )

    def _normalize(self, hidden_states: Tensor, counts: Tensor, *weights: Tensor) -> Tensor:
        expert_ids = torch.repeat_interleave(
            torch.arange(self.num_local_experts, device=hidden_states.device),
            counts,
            output_size=hidden_states.shape[0],
        )
        normalized = F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), eps=self.eps)
        return _ExpertScale.apply(normalized, expert_ids, hidden_states.dtype, *weights)

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None
    ) -> dict:
        """Key each ``weight{i}`` by its global expert index, as ``TEGroupedLinear`` does."""
        if self.pg_collection is None:
            raise ValueError("ErgoExpertNorm needs the experts' process groups to be checkpointed.")
        ep_group, dp_group = self.pg_collection.ep, self.pg_collection.expt_dp
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        singleton_local_shards = metadata.get("singleton_local_shards", False)
        num_global_experts = get_pg_size(ep_group) * self.num_local_experts
        local_expert_offset = get_pg_rank(ep_group) * self.num_local_experts
        ep_axis = len(sharded_offsets)
        state = self.state_dict(prefix="", keep_vars=True)
        sharded = {}
        for local_index in range(self.num_local_experts):
            global_index = local_expert_offset + local_index
            if singleton_local_shards:
                key_prefix, offsets = f"{global_index}.{prefix}", sharded_offsets
            else:
                key_prefix = prefix
                offsets = (*sharded_offsets, (ep_axis, global_index, num_global_experts))
            sub = make_sharded_tensors_for_checkpoint(
                {"weight": state[f"weight{local_index}"]},
                key_prefix,
                {},
                offsets,
                tp_group=self.pg_collection.expt_tp,
                dp_cp_group=metadata["dp_cp_group"],
            )
            tensor = sub[f"{key_prefix}weight"]
            # Replicated over the expert data-parallel group, like the expert weights.
            tensor.replica_id = (*tensor.replica_id[:2], get_pg_rank(dp_group))
            sharded[f"{prefix}weight{local_index}"] = tensor
        return sharded


class ErgoExperts:
    """Experts mixin that applies the routing weight after the per-expert output norm.

    As in transformers' ``ErgoExperts``: the expert MLPs run with all-ones probabilities.
    """

    def __init__(
        self,
        num_local_experts: int,
        config: TransformerConfig,
        submodules: MLPSubmodules | GroupedMLPSubmodules,
        pg_collection: ProcessGroupCollection | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(
            num_local_experts, config, submodules, pg_collection=pg_collection, name=name
        )
        self.linear_fc2_norm = ErgoExpertNorm(
            num_local_experts,
            self.config.hidden_size,
            self.config.layernorm_epsilon,
            self.config,
            pg_collection=pg_collection,
        )

        self._fused_output = None
        if uses_nccl_ep(config):
            self._alignment = get_align_size_for_quantization(config)
            self._fused_output = require(
                "megatron.bridge.models.ergo.modeling.ops.expert_rmsnorm",
                "fused_expert_rmsnorm",
                needed_by="Ergo NCCL EP",
            ).fused_expert_rmsnorm

    def forward(
        self,
        permuted_local_hidden_states: Tensor,
        tokens_per_expert: Tensor,
        permuted_probs: Tensor,
        **kwargs: Any,
    ) -> tuple[Tensor, None]:
        """Run the experts unweighted, apply the expert norm, then the FP32 routing weight."""
        if any(value is not None for value in kwargs.values()):
            raise ValueError(
                f"Ergo experts do not support the zero-copy expert buffers ({sorted(kwargs)})."
            )
        output, bias = super().forward(
            permuted_local_hidden_states, tokens_per_expert, torch.ones_like(permuted_probs)
        )
        if bias is not None:
            raise ValueError("Ergo experts are bias-free.")
        if self._fused_output is not None:
            # NCCL EP combines BF16 rows. Fuse weighting to avoid a full FP32 routed batch.
            weights = torch.stack(
                [getattr(self.linear_fc2_norm, f"weight{e}") for e in range(self.num_local_experts)]
            )
            return (
                self._fused_output(
                    output,
                    weights.float(),
                    permuted_probs,
                    tokens_per_expert,
                    self.config.layernorm_epsilon,
                    self._alignment,
                ),
                None,
            )
        output = self.linear_fc2_norm(output, tokens_per_expert)
        # FP32 weighted routes, as in transformers; ErgoMoELayer rounds their sum once.
        return output * permuted_probs.unsqueeze(-1).float(), None


class ErgoSequentialExperts(ErgoExperts, SequentialMLP):
    """Ergo experts on ``SequentialMLP`` (local backend, CPU tests)."""

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None
    ) -> dict:
        """``SequentialMLP``'s entries plus the expert norm, keyed as in ``ErgoGroupedExperts``."""
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        sharded = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        norm = self.linear_fc2_norm.sharded_state_dict(
            "linear_fc2_norm.", sharded_offsets, metadata
        )
        if metadata.get("singleton_local_shards", False):
            replace_prefix_for_sharding(norm, "", f"{prefix}experts.")
        else:
            replace_prefix_for_sharding(
                norm, "linear_fc2_norm.", f"{prefix}experts.linear_fc2_norm."
            )
        sharded.update({f"{prefix}{key}": value for key, value in norm.items()})
        return sharded


class ErgoGroupedExperts(ErgoExperts, TEGroupedMLP):
    """Ergo experts on ``TEGroupedMLP`` (Transformer Engine backend).

    ``TEGroupedMLP.sharded_state_dict`` already covers the expert norm.
    """


class ErgoMoELayer(MoELayer):
    """``MoELayer`` that rounds the FP32 routed sum once, then adds the shared expert.

    The reference path combines FP32 routes. NCCL EP combines BF16 routes.
    """

    def postprocess(self, output: Tensor, shared_expert_output: Tensor | None) -> Tensor:
        """Cast the combined routes to the branch dtype, then add the shared expert."""
        output = self.token_dispatcher.combine_postprocess(output).to(self.config.params_dtype)
        if shared_expert_output is not None:
            output = output + shared_expert_output
        # As in MoELayer.postprocess (the flex dispatcher attaches backward work here).
        return self.token_dispatcher.finalize_layer_output(output)


class ErgoSharedExpertMLP(SharedExpertMLP):
    """Shared expert with an output RMSNorm, as in transformers' ``ErgoSharedExpert``."""

    def __init__(
        self,
        config: TransformerConfig,
        submodules: MLPSubmodules,
        gate: bool,
        pg_collection: ProcessGroupCollection | None = None,
        name: str | None = None,
        *,
        norm_cls: Callable[..., nn.Module],
    ) -> None:
        super().__init__(
            config=config, submodules=submodules, gate=gate, pg_collection=pg_collection, name=name
        )
        self.post_norm = ergo_norm(
            self.config, self.config.hidden_size, self.config.layernorm_epsilon, norm_cls=norm_cls
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Shared-expert MLP, then the FP32 RMSNorm rounded to the input dtype."""
        return self.post_norm(super().forward(hidden_states))

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None
    ) -> dict:
        """``SharedExpertMLP``'s entries, with ``post_norm`` sharded on this module's TP group."""
        # FIXME: Drop this override once MLP.sharded_state_dict passes tp_group to its norm.
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        sharded = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        norm_prefix = f"{prefix}post_norm."
        for key in [key for key in sharded if key.startswith(norm_prefix)]:
            del sharded[key]
        sharded.update(
            make_sharded_tensors_for_checkpoint(
                self.post_norm.state_dict(prefix="", keep_vars=True),
                norm_prefix,
                {},
                sharded_offsets,
                tp_group=self.tp_group,
                dp_cp_group=metadata["dp_cp_group"],
            )
        )
        return sharded


class ErgoRouter(TopKRouter):
    """``TopKRouter`` with an FP32 expert bias, frozen as in transformers at bias update rate 0.

    Megatron-Core's sigmoid top-k routing already computes the same scores, selection and weights
    for top_k >= 2 (``ErgoModelConfig`` refuses top-1).
    """

    def __init__(self, config: TransformerConfig, *args: Any, **kwargs: Any) -> None:
        super().__init__(config, *args, **kwargs)
        # Frozen at rate 0, as in transformers: skip Megatron-Core's token-count bias update.
        self.frozen_expert_bias = (
            self.enable_expert_bias and config.moe_router_bias_update_rate == 0.0
        )
        if self.expert_bias is not None:
            mark_keep_in_fp32(self.expert_bias)

    def reset_parameters(self) -> None:
        """Keep the master gate kernel in FP32 for the NCCL EP training path."""
        super().reset_parameters()
        if uses_nccl_ep(self.config):
            self.weight.data = self.weight.data.float()
            mark_keep_in_fp32(self.weight)

    def gating(self, input: Tensor) -> Tensor:
        """Accumulate router logits in FP32 from branch-precision operands."""
        if uses_nccl_ep(self.config):
            return F.linear(input.float(), self.weight.to(input.dtype).float())
        return super().gating(input)

    def _apply(self, fn: Callable, recurse: bool = True) -> ErgoRouter:
        """Keep ``expert_bias`` FP32 and exact across device and dtype moves."""
        bias = self.expert_bias
        result = super()._apply(fn, recurse=recurse)
        if bias is not None:
            # Module._apply replaces buffers; restore the original values on the new device.
            self.expert_bias = mark_keep_in_fp32(
                torch.zeros_like(self.expert_bias, dtype=torch.float32)
                if bias.is_meta
                else bias.to(device=self.expert_bias.device, dtype=torch.float32)
            )
        return result

    def routing(self, logits: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
        """Normalize in sorted top-k order in every grad mode.

        Megatron-Core sorts the selected experts only with grad, so recompute's first forward would
        sum in another order. Dense routing maps only; exact biased-score ties may order otherwise.
        """
        probs, routing_map = super().routing(logits, *args, **kwargs)
        # FIXME: Drop once Megatron-Core sorts top-k independently of grad mode.
        if (
            not self.config.moe_router_fusion
            and not torch.is_grad_enabled()
            and self.topk > 1
            and routing_map.dtype == torch.bool
            and not is_batch_invariant_mode_enabled()
        ):
            probs = self._probs_in_sorted_order(logits, routing_map)
        return probs, routing_map

    def _probs_in_sorted_order(self, logits: Tensor, routing_map: Tensor) -> Tensor:
        """Megatron-Core's sigmoid top-k weights for ``routing_map``, summed in sorted order."""
        logits = logits.view(-1, self.config.num_moe_experts)
        scores = torch.sigmoid(logits.float())
        order = (
            (scores + self.expert_bias.float())
            .masked_fill(~routing_map, float("-inf"))
            .topk(self.topk, dim=1, sorted=True)
            .indices
        )
        scores = torch.gather(scores, dim=1, index=order)
        probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
        if self.config.moe_router_topk_scaling_factor:
            probs = probs * self.config.moe_router_topk_scaling_factor
        return torch.zeros_like(logits).scatter(1, order, probs.type_as(logits))

    def forward(self, input: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
        """Route, then round the weights through the input dtype, as in transformers."""
        probs, routing_map = super().forward(input, *args, **kwargs)
        if probs.dtype != input.dtype:
            probs = probs.to(input.dtype).to(probs.dtype)
        return probs, routing_map


def _ergo_experts(base: partial) -> partial:
    """Swap the backend's experts class for its Ergo counterpart, keeping its submodules."""
    replacements = {TEGroupedMLP: ErgoGroupedExperts, SequentialMLP: ErgoSequentialExperts}
    if not isinstance(base, partial) or base.func not in replacements:
        raise TypeError(
            f"Ergo expects TEGroupedMLP or SequentialMLP experts from the backend, got {base!r}."
        )
    return partial(replacements[base.func], *base.args, **base.keywords)


def get_ergo_hybrid_stack_spec(config: Any) -> ModuleSpec:
    """``HybridStack`` spec with Ergo's attention (``*``), dense MLP (``-``) and MoE (``E``) blocks.

    HF layer ``i`` is positions ``2i`` (attention) and ``2i + 1`` (MLP or MoE). Norms are not fused
    into ``linear_qkv``/``linear_fc1`` because their weights are FP32.
    """
    config = getattr(config, "transformer", config)
    backend = get_backend(config.transformer_impl)
    norm_cls = backend.layer_norm(rms_norm=True, for_qk=False)
    qk_norm_cls = backend.layer_norm(rms_norm=True, for_qk=True)
    column_linear, row_linear = backend.column_parallel_linear(), backend.row_parallel_linear()
    residual_gate = ModuleSpec(
        module=ErgoResidualGate, params={"config": config, "norm_cls": norm_cls}
    )
    branch_norm = _ergo_norm_spec(norm_cls, PARAMS_DTYPE)  # FP32 residual in, branch dtype out

    submodules = HybridStackSubmodules(
        attention_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=branch_norm,
                self_attention=ModuleSpec(
                    module=ErgoSelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=SelfAttentionSubmodules(
                        linear_qkv=column_linear,
                        core_attention=backend.core_attention(),
                        linear_proj=row_linear,
                        q_layernorm=_ergo_norm_spec(qk_norm_cls, None),
                        k_layernorm=_ergo_norm_spec(qk_norm_cls, None),
                    ),
                ),
                self_attn_bda=residual_gate,
            ),
        ),
        mlp_layer=ModuleSpec(
            module=MLPLayer,
            submodules=TransformerLayerSubmodules(
                pre_mlp_layernorm=branch_norm,
                mlp=partial(
                    MLP.as_mlp_submodule,
                    submodules=MLPSubmodules(linear_fc1=column_linear, linear_fc2=row_linear),
                ),
                mlp_bda=residual_gate,
            ),
        ),
        final_norm=_ergo_norm_spec(norm_cls, PARAMS_DTYPE),
    )
    if config.num_moe_experts:
        shared_submodules = MLPSubmodules(
            linear_fc1=column_linear,
            linear_fc2=row_linear,
            activation_func=backend.activation_func(),
        )
        moe = partial(
            ErgoMoELayer,
            submodules=MoESubmodules(
                experts=_ergo_experts(backend.grouped_mlp_modules(bool(config.moe_grouped_gemm))),
                shared_experts=partial(
                    ErgoSharedExpertMLP, submodules=shared_submodules, norm_cls=norm_cls
                ),
                router=ErgoRouter,
            ),
        )
        submodules.moe_layer = ModuleSpec(
            module=MoETransformerLayer,
            submodules=TransformerLayerSubmodules(
                pre_mlp_layernorm=branch_norm, mlp=moe, mlp_bda=residual_gate
            ),
        )
    return ModuleSpec(module=HybridStack, submodules=submodules)
