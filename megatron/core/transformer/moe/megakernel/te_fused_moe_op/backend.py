# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from NVIDIA/Megatron-LM (BSD-3-Clause, see LICENSE).
# https://github.com/NVIDIA/Megatron-LM/blob/3ee1c1cdf3fb2af8685c5bcf9cc9b2f93671455b/megatron/core/transformer/moe/megakernel/te_fused_moe_op/backend.py
"""NCCL EP dispatch, grouped experts, and combine in one TE MegaMoE operation."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING
from weakref import WeakSet

import torch
from torch import nn
from torch.distributed import ProcessGroup

from megatron.core.extensions.transformer_engine import (
    TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT,
    _get_fp8_autocast_for_quant_recipe,
    _get_fp8_autocast_recipe_for_quant_params,
)
from megatron.core.fp8_utils import get_fp8_disabled_context
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.transformer.moe.epco_contract import epco_budgets, fixed_receive_capacity
from megatron.core.transformer.moe.megakernel.backend import MegakernelBackend
from megatron.core.transformer.moe.megakernel.mok.route_adapter import routing_map_to_mok_inputs
from megatron.core.utils import is_te_min_version

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig


def _transport_kwargs(ep, budget: int, reservation: int | None) -> dict:
    """Never combine max_num_sms with EpSmConfig or let TE revert to its auto budget."""
    if reservation is None:
        return {"max_num_sms": budget}
    if not hasattr(ep, "EpSmConfig"):
        raise ImportError("reserved_sms requires Transformer Engine with EpSmConfig")
    return {
        "sm_config": ep.EpSmConfig(
            dispatch_fwd_num_sms=budget,
            combine_fwd_num_sms=budget,
            dispatch_bwd_num_sms=budget,
            combine_bwd_num_sms=budget,
            reserved_sms=reservation,
        )
    }


class _EpContext:
    """Share a single TE EP bootstrap across layers without borrowing an unrelated group."""

    def __init__(self, ep, group, budgets, settings) -> None:
        self.ep = ep
        self.group = group
        self.budgets = budgets
        self.settings = settings
        self.layers: WeakSet[TEFusedMoEOp] = WeakSet()

    def owns_group(self) -> bool:
        """Check whether this adapter owns the active EP communication group."""
        # TE does not record SM budgets in its settings. Identity distinguishes
        # another bootstrap with equal geometry from the one we initialized.
        return (
            self.ep.is_ep_bootstrapped()
            and self.ep.get_ep_group() is self.group
            and self.ep._BOOTSTRAP_SETTINGS is self.settings
        )


_context: _EpContext | None = None


def finalize_epco() -> None:
    """Release MCore's TE context before destroying its borrowed NCCL communicator."""
    global _context
    context = _context
    if context is None:
        return
    _context = None
    for layer in context.layers:
        layer.invalidate_ep_bootstrap()
    if context.owns_group():
        context.ep.ep_finalize()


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
        if ep_group.size() != config.expert_model_parallel_size or (
            ep_group.size() * num_local_experts != config.num_moe_experts
        ):
            raise ValueError("TE EP group and local expert ownership disagree")
        if ep_group.size() < 2:
            raise ValueError("The TE MoE backend requires at least two expert-parallel ranks")
        self.config = config
        self.ep_group = ep_group
        self.num_local_experts = num_local_experts
        self.offload_fused_moe_op = (
            config.fine_grained_activation_offloading
            and "fused_moe_op" in (config.offload_modules or ())
        )
        self._native_experts = (routed_experts, shared_experts)
        self._mega_op = None
        self._mega_op_key = None
        self._ep_config = None
        if config.expert_gtp_weight_remat_size != 1:
            raise ValueError("TE requires unsharded local experts")
        for fc in (routed_experts.linear_fc1, routed_experts.linear_fc2):
            weight = fc.weight
            if (
                not fc.single_grouped_weight
                or not fc.fuse_wgrad_accumulation
                or weight.shape != (num_local_experts, fc.out_features, fc.in_features)
                or not getattr(weight, "muon_grouped_experts", False)
                or getattr(weight, "gtp_weight_remat_size", 1) != 1
            ):
                raise ValueError("Expected unsplit grouped local experts and gradient accumulation")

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

        if (recipe is None) != (self.config.moe_dispatch_fwd_dtype == "bf16"):
            raise RuntimeError("TE expert quantization and EP transport must agree")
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

    def _get_megamoe_op(self, tokens):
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
            # Match the active expert GEMMs without changing the EP config saved
            # by outstanding microbatches for backward.
            config = replace(config, dispatch_fwd_quant_recipe=wire, combine_bwd_quant_recipe=wire)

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

        global _context
        if self._ep_config is not None:
            if _context is None or not _context.owns_group() or _context.group is not self.ep_group:
                raise RuntimeError("The TE MoE NCCL EP context was finalized or replaced")
            return

        config = self.config
        budgets = epco_budgets(config)
        options = config.moe_megakernel_backend_config
        if options is None:
            raise ValueError("Missing the configured TE receive capacity")
        max_tokens = options["max_tokens_per_rank"]
        if num_tokens > max_tokens:
            raise ValueError("Input exceeds max_tokens_per_rank")
        alignment = TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT
        capacity = fixed_receive_capacity(config, max_tokens, alignment)
        expected = {
            "top_k": config.moe_router_topk,
            "hidden_dim": config.hidden_size,
            "num_local_experts": self.num_local_experts,
            "max_tokens_per_rank": max_tokens,
            "recv_capacity_per_rank": capacity,
        }
        if _context is None:
            if ep.is_ep_bootstrapped():
                raise RuntimeError("TE MoE cannot adopt an externally initialized EP context")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up the TE MoE group before CUDA Graph capture")
            ep.ep_bootstrap(
                self.ep_group,
                num_experts=config.num_moe_experts,
                max_tokens_per_rank=max_tokens,
                hidden_dim=config.hidden_size,
                num_topk=config.moe_router_topk,
                recv_capacity_per_rank=capacity,
                zero_copy=False,
                drop_on_overflow=False,
                **_transport_kwargs(ep, *budgets),
            )
            _context = _EpContext(ep, self.ep_group, budgets, ep._BOOTSTRAP_SETTINGS)
        if (
            not _context.owns_group()
            or _context.group is not self.ep_group
            or _context.budgets != budgets
            or ep.get_ep_drop_on_overflow() is not False
            or _context.settings.get("zero_copy") is not False
            or any(_context.settings.get(name) != value for name, value in expected.items())
        ):
            raise RuntimeError("TE MoE layers must share one non-dropping EP group and settings")
        self._ep_config = ep.EpConfig(**expected, ep_group=self.ep_group, alignment=alignment)
        _context.layers.add(self)

    def _make_megamoe_op(self, config, buffer):
        """Wrap native expert operations in dispatch/combine with internal metadata channels."""
        from transformer_engine.pytorch import ops

        from .operations import EpcoSequential

        experts, _ = self._native_experts
        experts._grouped_linear_kwargs["split_alignment"] = config.alignment
        local_ops = experts._make_fused_ops()
        if len(local_ops) != 3:
            raise RuntimeError("Expected exactly FC1, SwiGLU and FC2")
        fc1, activation, fc2 = local_ops[0], local_ops[1], local_ops[2]
        if (
            fc1.weight is not experts.linear_fc1.weight
            or fc2.weight is not experts.linear_fc2.weight
        ):
            raise RuntimeError("TE operation must share MCore's grouped DDP parameters")
        dispatch = ops.MoeDispatch(config, buffer)
        combine = ops.MoeCombine(config, buffer)
        dispatch.set_extra_output_channel(0, "tokens_per_expert", output_to_caller=False)
        dispatch.set_extra_output_channel(1, "routing_weights", output_to_caller=False)
        fc1.set_extra_input_channel(0, "tokens_per_expert")
        activation.set_extra_input_channel(0, "routing_weights")
        fc2.set_extra_input_channel(0, "tokens_per_expert")
        mega_op = EpcoSequential(dispatch, fc1, activation, fc2, combine)
        mega_op.register_forward_pre_hook(experts._make_fused_impl_pre_forward_hook())
        return mega_op

    @staticmethod
    def _assert_fused(mega_op):
        from .operations import ReplayFusedMoE

        ops = [
            op for group in mega_op._module_groups for op, _ in getattr(group, "_forward_ops", ())
        ]
        if len(ops) != 1 or not isinstance(ops[0], ReplayFusedMoE):
            raise RuntimeError(f"TE did not fuse the EP dispatch and both experts: {ops}")

    def forward(self, hidden_states, probs, routing_map):
        """Consume the same boolean routes and padding policy as the MoK control."""
        if hidden_states.dtype != torch.bfloat16 or routing_map.dtype != torch.bool:
            raise TypeError("Expected BF16 hidden states and a logical routing mask")
        shape = hidden_states.shape
        tokens = hidden_states.reshape(-1, shape[-1]).contiguous()
        # Keep the original production router and its gradient mapping. The
        # existing compactor assigns -1 and zero probability to absent routes.
        weights, indices = routing_map_to_mok_inputs(
            probs.reshape(tokens.shape[0], -1),
            routing_map.reshape(tokens.shape[0], -1),
            self.config.moe_router_topk,
        )
        indices = indices.long()
        self._initialize_ep(tokens.shape[0])
        experts, shared_experts = self._native_experts
        linears = (experts.linear_fc1, experts.linear_fc2)
        recipes = [
            _get_fp8_autocast_recipe_for_quant_params(m.te_quant_params, m.training)
            for m in linears
        ]
        if recipes[0] != recipes[1]:
            raise ValueError("TE expert linears must have identical autocast recipes")
        quant = (
            nullcontext() if recipes[0] is None else _get_fp8_autocast_for_quant_recipe(recipes[0])
        )
        with quant:
            mega_op, _ = self._get_megamoe_op(tokens)
            activation = off_interface(
                self.offload_fused_moe_op and self.training, tokens, "fused_moe_op"
            )
            with activation as x:
                output = mega_op(x, indices, weights, indices).view(shape)
                self._assert_fused(mega_op)
                if self.training and torch.is_grad_enabled():
                    for fc in linears:
                        grad = getattr(fc.weight, "main_grad", None)
                        if (
                            grad is None
                            or grad.dtype != torch.float32
                            or grad.shape != fc.weight.shape
                            or getattr(fc.weight, "overwrite_main_grad", False)
                        ):
                            raise RuntimeError(
                                "TE experts need persistent accumulating FP32 gradients"
                            )
            output = activation.group_offload(output, forced_released_tensors=[])
        if shared_experts is not None:
            # Preserve the BF16 shared weights and compute of the MoK control.
            with get_fp8_disabled_context(self.config):
                output = output + shared_experts(hidden_states)
        return output
