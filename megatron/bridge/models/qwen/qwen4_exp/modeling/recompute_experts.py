# Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Checkpoint Qwen4's local grouped expert MLP between dispatch and combine."""

from dataclasses import replace
from functools import partial

import torch
from torch import Tensor

from megatron.core.activation_policy.recompute.checkpointing import precision_aware_checkpoint
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoESubmodules


class Qwen4ExpRecomputedExperts(TEGroupedMLP):
    """Replay only local expert computation, keeping all MoE communication outside."""

    def forward(
        self,
        permuted_local_hidden_states: Tensor,
        tokens_per_expert: Tensor,
        permuted_probs: Tensor,
        output_buffer: Tensor | None = None,
        grad_input_buffer: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Retain dispatched inputs, split sizes and route weights for replay."""
        args = (permuted_local_hidden_states, tokens_per_expert, permuted_probs)
        # Reentrant checkpointing needs a differentiable input. With frozen
        # upstream layers the ordinary forward still computes weight gradients.
        if (
            not self.training
            or not torch.is_grad_enabled()
            or not (permuted_local_hidden_states.requires_grad or permuted_probs.requires_grad)
        ):
            return super().forward(*args, output_buffer, grad_input_buffer)
        if output_buffer is not None or grad_input_buffer is not None:
            # NCCL EP can reuse the symmetric buffers for later layers.
            raise ValueError("Local expert recomputation cannot replay into zero-copy buffers.")
        return precision_aware_checkpoint(super().forward, self.config, self.tp_group, *args)


def with_recomputed_experts(submodules: MoESubmodules) -> MoESubmodules:
    """Keep the backend's grouped linears, model parameters and checkpoint keys."""
    builder = submodules.experts
    if not isinstance(builder, partial) or builder.func is not TEGroupedMLP:
        raise ValueError("Qwen4 local expert recomputation requires TEGroupedMLP.")
    experts = partial(Qwen4ExpRecomputedExperts, *builder.args, **builder.keywords)
    return replace(submodules, experts=experts)
