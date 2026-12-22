# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""NCCL EP dispatch, grouped experts, and combine in one TE MegaMoE operation."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.distributed import ProcessGroup

from megatron.core.activation_policy.recompute.checkpointing import precision_aware_checkpoint
from megatron.core.extensions.transformer_engine import (
    TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT,
    _get_fp8_autocast_for_quant_recipe,
    _get_fused_linears_quant_recipe,
)
from megatron.core.fp8_utils import is_first_last_bf16_layer
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.moe.megakernel.backend import MegakernelBackend
from megatron.core.transformer.moe.moe_layer_mixins import TEMoECudaGraphPartialCaptureSignal
from megatron.core.utils import is_te_min_version

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig


class TEFusedMoEOp(MegakernelBackend):
    """Compose TE operations while native MCore experts own all trainable parameters."""

    def __init__(
        self,
        *,
        config: TransformerConfig,
        ep_group: ProcessGroup,
        routed_experts: nn.Module,
        shared_experts: nn.Module | None,
        num_local_experts: int,
    ) -> None:
        super().__init__()
        if not is_te_min_version("2.21.0"):
            raise ImportError(
                "moe_megakernel_backend='te' requires Transformer Engine 2.21.0 or newer"
            )
        if os.environ.get("NVTE_MOE_OVERLAP") != "1":
            raise ValueError("Set NVTE_MOE_OVERLAP=1 to enable the TE MoE backend.")
        if ep_group.size() < 2:
            raise ValueError("The TE MoE backend requires at least two expert-parallel ranks")
        self.config = config
        self.ep_group = ep_group
        self.num_local_experts = num_local_experts
        self.offload_fused_moe_op = (
            config.fine_grained_activation_offloading and "fused_moe_op" in config.offload_modules
        )
        self._native_experts = (routed_experts, shared_experts)
        self._bf16_layer = False
        self._mega_op = None
        self._mega_op_key = None
        self._ep_config = None

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Native expert modules own the canonical checkpoint entries."""
        return {}

    def invalidate_ep_bootstrap(self) -> None:
        """Discard per-layer state before the runner releases the shared EP context."""
        self._ep_config = None
        self._mega_op = None
        self._mega_op_key = None

    def _ep_recipe(self, recipe, fc1_weight, fc2_weight):
        """Validate the effective expert recipe and derive its EP transport on a cache miss."""
        from transformer_engine.common.recipe import Format, MXFP8BlockScaling
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

        if recipe is not None:
            if (
                not isinstance(recipe, MXFP8BlockScaling)
                or recipe.fp8_format != Format.E4M3
                or recipe.backward_override is not None
            ):
                raise ValueError(
                    "TE MoE experts require BF16 or MXFP8 E4M3 without a backward override"
                )
            if self.config.hidden_size % 512:
                raise ValueError("TE MXFP8 communication requires hidden_size divisible by 512")
        for weight in (fc1_weight, fc2_weight):
            quantizer = getattr(weight, "quantizer", None)
            if quantizer is not None:
                if recipe is None:
                    raise ValueError("TE MoE BF16 compute requires BF16 expert weights")
                if not isinstance(quantizer, MXFP8Quantizer):
                    raise ValueError("TE MoE quantized expert weights must use MXFP8")
        # EP moves activations, independently of 1D/2D quantization of the expert weights.
        return MXFP8BlockScaling() if recipe is not None else None

    def _get_megamoe_op(self, tokens, has_override):
        """Reuse the operation graph, with an independent EP buffer for every invocation.

        TE saves the current buffer in each invocation's autograd context. Updating
        the dispatch/combine bindings therefore does not overwrite the state of an
        earlier microbatch whose backward has not run yet. Native expert pre-hooks
        still execute on every call, including parameter gathering and main_grad setup.
        """
        from transformer_engine.pytorch import ep
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        # TE can retain quantizers across same-class recipe changes. Snapshot the effective
        # autocast recipe by value, as TE's fuser does, including MXFP8 1D vs 2D weights.
        recipe = (
            FP8GlobalStateManager.get_fp8_recipe()
            if FP8GlobalStateManager.is_fp8_enabled()
            else None
        )
        recipe_key = str(recipe) if recipe is not None else None
        experts, _ = self._native_experts
        # The two grouped weights are the only parameters. Optimizer updates and
        # gathers preserve identity, while load_state_dict(assign=True) can replace them.
        # Device and dtype stay fixed for the lifetime of the EP context.
        fc1_weight = experts.linear_fc1.weight
        fc2_weight = experts.linear_fc2.weight
        key = self._mega_op_key
        rebuild = (
            key is None
            or key[0] != recipe_key
            or key[1] is not fc1_weight
            or key[2] is not fc2_weight
        )
        config = self._ep_config
        if rebuild:
            wire = self._ep_recipe(recipe, fc1_weight, fc2_weight)
            # The EP bootstrap is process-wide. Make a new per-layer config without
            # changing the transport of outstanding microbatches during backward.
            config = replace(config, dispatch_fwd_quant_recipe=wire, combine_bwd_quant_recipe=wire)

        # Removing an override can leave the same effective recipe on a cache hit.
        # Only explicitly overridden layers can depart from the requested communication.
        dtype = "bf16" if recipe is None else "mxfp8"
        if (
            not has_override
            and dtype != self.config.moe_dispatch_fwd_dtype
            and not (recipe is None and self._bf16_layer)
        ):
            raise ValueError(
                f"TE MoE detected {dtype.upper()} compute with "
                f"{self.config.moe_dispatch_fwd_dtype.upper()} EP communication. "
                "EP overlap requires matching precision. "
                f"Set --moe-dispatch-fwd-dtype {dtype} --moe-combine-bwd-dtype {dtype}."
            )
        if tokens.shape[0] > config.max_tokens_per_rank:
            raise ValueError(
                "TE MoE input exceeds max_tokens_per_rank; set "
                "moe_megakernel_backend_config['max_tokens_per_rank'] to the per-rank maximum"
            )
        buffer = ep.EpBuffer(
            top_k=config.top_k,
            max_tokens_per_rank=config.max_tokens_per_rank,
            hidden_dim=config.hidden_dim,
            num_local_experts=config.num_local_experts,
            recv_capacity_per_rank=config.recv_capacity_per_rank,
            alignment=config.alignment,
            device=tokens.device,
            dispatch_fwd_quant_recipe=config.dispatch_fwd_quant_recipe,
            combine_bwd_quant_recipe=config.combine_bwd_quant_recipe,
        )
        if rebuild:
            # Keep the graph and its parameters out of the module registry.
            self._mega_op = (self._make_megamoe_op(config, buffer),)
            self._ep_config = config
            self._mega_op_key = (recipe_key, fc1_weight, fc2_weight)
        (mega_op,) = self._mega_op
        mega_op[0].buffer = mega_op[-1].buffer = buffer
        if mega_op.training != self.training:
            mega_op.train(self.training)
        return mega_op, buffer

    def _initialize_ep(self, num_tokens: int) -> None:
        """Size the NCCL EP context once and verify its explicit process-group owner."""
        from transformer_engine.pytorch import ep

        if self._ep_config is not None:
            if not ep.is_ep_bootstrapped() or ep.get_ep_group() is not self.ep_group:
                raise RuntimeError("The TE MoE NCCL EP context was finalized or replaced")
            return
        options = self.config.moe_megakernel_backend_config or {}
        settings = getattr(ep, "_BOOTSTRAP_SETTINGS", None)
        if "max_tokens_per_rank" in options:
            max_tokens = options["max_tokens_per_rank"]
        elif settings is not None:
            max_tokens = settings["max_tokens_per_rank"]
        else:
            bound = torch.tensor(num_tokens, device="cuda", dtype=torch.int64)
            torch.distributed.all_reduce(
                bound, op=torch.distributed.ReduceOp.MAX, group=self.ep_group
            )
            max_tokens = int(bound.item())
        max_tokens = max(64, max_tokens + -max_tokens % 64)
        alignment = TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT
        capacity = None
        if self.config.moe_expert_rank_capacity_factor is not None:
            capacity = int(
                max_tokens
                * self.config.moe_router_topk
                * self.config.moe_expert_rank_capacity_factor
            )
            capacity += -capacity % alignment
        if not ep.is_ep_bootstrapped():
            ep.ep_bootstrap(
                self.ep_group,
                num_experts=self.config.num_moe_experts,
                max_tokens_per_rank=max_tokens,
                hidden_dim=self.config.hidden_size,
                num_topk=self.config.moe_router_topk,
                recv_capacity_per_rank=capacity,
                max_num_sms=self.config.moe_flex_dispatcher_num_sms or 0,
                zero_copy=False,
                drop_on_overflow=False,
            )
        if ep.get_ep_group() is not self.ep_group or ep.get_ep_drop_on_overflow():
            raise RuntimeError("The TE MoE backend requires its own non-dropping NCCL EP context")
        settings = getattr(ep, "_BOOTSTRAP_SETTINGS", None)
        expected = {
            "top_k": self.config.moe_router_topk,
            "hidden_dim": self.config.hidden_size,
            "num_local_experts": self.num_local_experts,
            "max_tokens_per_rank": max_tokens,
            "recv_capacity_per_rank": capacity,
            "zero_copy": False,
        }
        if settings is None or any(settings.get(name) != value for name, value in expected.items()):
            raise RuntimeError("TE MoE layers must use matching process-wide NCCL EP settings")
        self._ep_config = ep.EpConfig(
            top_k=self.config.moe_router_topk,
            hidden_dim=self.config.hidden_size,
            num_local_experts=self.num_local_experts,
            max_tokens_per_rank=max_tokens,
            recv_capacity_per_rank=capacity,
            ep_group=self.ep_group,
            alignment=alignment,
        )

    def _make_megamoe_op(self, config, buffer):
        """Wrap native expert operations in dispatch/combine with internal metadata channels."""
        from transformer_engine.pytorch import ops

        experts, _ = self._native_experts
        experts._grouped_linear_kwargs["split_alignment"] = config.alignment
        fc1, activation, fc2 = experts._make_fused_ops()
        dispatch = ops.MoeDispatch(config, buffer)
        combine = ops.MoeCombine(config, buffer)
        dispatch.set_extra_output_channel(0, "tokens_per_expert", output_to_caller=False)
        dispatch.set_extra_output_channel(1, "routing_weights", output_to_caller=False)
        fc1.set_extra_input_channel(0, "tokens_per_expert")
        activation.set_extra_input_channel(0, "routing_weights")
        fc2.set_extra_input_channel(0, "tokens_per_expert")
        mega_op = ops.Sequential(dispatch, fc1, activation, fc2, combine)
        mega_op.register_forward_pre_hook(experts._make_fused_impl_pre_forward_hook())
        return mega_op

    def forward_moe(
        self, layer, hidden_states, padding_mask, input_ids, packed_seq_params, replay_topk_idx
    ):
        """Partial TE graphs stop at fixed-shape routes before any EP work."""
        # MoELayer may receive its global layer number after construction. Resolve
        # BF16 exceptions before the router can return early during partial capture.
        if self._ep_config is None:
            self._bf16_layer = (self.config.keep_mtp_in_bf16 and layer.is_mtp_layer) or (
                self.config.first_last_layers_bf16
                and not layer.is_mtp_layer
                and layer.layer_number is not None
                and is_first_last_bf16_layer(self.config, layer.layer_number - 1)
            )
        if (
            self.config.cuda_graph_impl == "transformer_engine"
            and CudaGraphModule.moe_router in self.config.cuda_graph_modules
            and layer.training
        ):
            from megatron.core.transformer.cuda_graphs import is_graph_capturing

            if is_graph_capturing():
                try:
                    probs, indices = layer.route(
                        hidden_states,
                        padding_mask,
                        input_ids,
                        packed_seq_params=packed_seq_params,
                        replay_topk_idx=replay_topk_idx,
                    )
                except TEMoECudaGraphPartialCaptureSignal as signal:
                    # Router-only capture ends before padding and dtype conversion.
                    return signal.get_early_return_outputs(hidden_states, None)
                return list(self.prepare_inputs(hidden_states, probs, indices, padding_mask))
        return super().forward_moe(
            layer, hidden_states, padding_mask, input_ids, packed_seq_params, replay_topk_idx
        )

    def _routing_inputs(self, probs, indices, padding_mask):
        """Prepare aligned [num_tokens, topk] weights and IDs for NCCL EP."""
        if (
            indices.ndim != 2
            or indices.shape[1] != self.config.moe_router_topk
            or indices.dtype != torch.int64
        ):
            raise ValueError("Compact routes must contain topk int64 expert IDs per token")
        if probs.shape != indices.shape:
            raise ValueError("Compact routing probabilities and indices must have the same shape")
        indices = indices.contiguous()
        weights = probs.float().contiguous()
        if padding_mask is not None:
            if padding_mask.ndim != 2 or padding_mask.numel() != indices.shape[0]:
                raise ValueError("padding_mask must be [batch, seq] with one entry per token")
            if padding_mask.device != weights.device:
                raise ValueError("padding_mask must be on the probs device")
            # Hidden states/router rows are sequence-first, the layer mask is batch-first.
            mask = padding_mask.transpose(0, 1).reshape(-1, 1).bool()
            indices = indices.masked_fill(mask, -1)
            weights = weights.masked_fill(mask, 0)
        return weights, indices

    def prepare_inputs(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor,
        indices: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare fixed-shape graph outputs without initializing EP or receiving tokens.

        Preserve the logical hidden-state shape for the eager backend's output view.
        The compact weights remain differentiable, including through padding masking.
        Receive counts, buffers, and TE operand preparation belong to ``forward``.
        """
        weights, indices = self._routing_inputs(probs, indices, padding_mask)
        return hidden_states.contiguous(), weights, indices

    def forward(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor,
        routing_map: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        *,
        routing_preprocessed: bool = False,
    ) -> torch.Tensor:
        """Run NCCL EP and grouped MLP with top-k expert IDs in ``routing_map``."""
        if hidden_states.dtype != torch.bfloat16:
            raise TypeError("The TE MoE backend requires BF16 hidden states")
        if routing_preprocessed:
            # Partial graph replay already produced compact, masked routing inputs.
            weights, indices = probs, routing_map
        else:
            hidden_states, weights, indices = self.prepare_inputs(
                hidden_states, probs, routing_map, padding_mask
            )
        shape = hidden_states.shape
        tokens = hidden_states.reshape(-1, shape[-1]).contiguous()
        self._initialize_ep(tokens.shape[0])
        experts, shared_experts = self._native_experts
        override = _get_fused_linears_quant_recipe(
            experts.linear_fc1, experts.linear_fc2, "The TE MoE backend"
        )
        context = (
            nullcontext() if override is None else _get_fp8_autocast_for_quant_recipe(override)
        )
        with context:
            mega_op, buffer = self._get_megamoe_op(tokens, override is not None)
            if self.config.moe_paged_stash:
                from megatron.core.transformer.moe.paged_stash import (
                    get_paged_stash_context,
                    paged_stash_group_commit,
                    paged_stash_group_start,
                )

                config = self._ep_config
                tokens = paged_stash_group_start(tokens)
                activation_context = get_paged_stash_context(
                    name="megamoe",
                    max_num_tokens=config.recv_capacity_per_rank,
                    num_tokens_tensor=buffer.total_recv_tokens,
                    clone_num_tokens=False,
                    avg_num_tokens=int(
                        config.recv_capacity_per_rank / self.config.moe_expert_rank_capacity_factor
                    ),
                )
            elif self.offload_fused_moe_op:
                activation_context = off_interface(True, tokens, "fused_moe_op")
            else:
                activation_context = nullcontext()
            with activation_context as offloaded_tokens:
                if self.offload_fused_moe_op:
                    tokens = offloaded_tokens
                output = mega_op(tokens, indices, weights, indices).view(shape)
        if self.config.moe_paged_stash:
            output = paged_stash_group_commit(output, name="megamoe")
        elif self.offload_fused_moe_op:
            output = activation_context.group_offload(output)
        if shared_experts is not None:
            if (
                self.config.recompute_granularity == "selective"
                and "shared_experts" in self.config.recompute_modules
            ):
                shared_output = precision_aware_checkpoint(
                    shared_experts, self.config, shared_experts.tp_group, hidden_states
                )
            else:
                shared_output = shared_experts(hidden_states)
            output = output + shared_output
        return output
