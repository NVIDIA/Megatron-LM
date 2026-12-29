# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Common interface implemented by MoE megakernel backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch
from torch import nn

from megatron.core.activation_policy.recompute.checkpointing import precision_aware_checkpoint
from megatron.core.typed_torch import apply_module


class MegakernelBackend(nn.Module, ABC):
    """Backend-neutral interface for replacing an MCore MoE layer."""

    def forward_moe(
        self, layer, hidden_states, padding_mask, input_ids, packed_seq_params, replay_topk_idx
    ):
        """Run the entire MoE, retaining routing metadata for checkpoint replay."""

        def run(hidden_states, padding_mask):
            probs, routing_map = layer.route(
                hidden_states,
                padding_mask,
                input_ids,
                packed_seq_params=packed_seq_params,
                replay_topk_idx=replay_topk_idx,
            )
            # Call the module so the expert forward hooks also run during recompute.
            megakernel = apply_module(self)
            if getattr(self, "runs_in_routed_experts", False):
                # Megatron-FSDP v2 shards the routed weights with the experts module, so
                # run the megakernel inside that module's call to get its unshard and
                # gradient-reduction hooks.
                output, _ = layer.experts(
                    hidden_states,
                    probs,
                    routing_map,
                    megakernel=lambda h, p, r: megakernel(h, p, r, padding_mask),
                )
                return output
            return megakernel(hidden_states, probs, routing_map, padding_mask)

        if layer.moe_layer_recompute and layer.training:
            output = precision_aware_checkpoint(
                run, layer.config, layer.tp_group, hidden_states, padding_mask
            )
        else:
            output = run(hidden_states, padding_mask)
        return output, None

    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor,
        routing_map: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute the MoE workload using MCore's authoritative routing result.

        ``padding_mask`` (batch-first ``[bsz, seq_length]``, True = padding) marks tokens that
        must get no routes: the backend neither dispatches nor computes them, so their routed
        output and their probs gradient are zero.
        """

    def refresh_weight_views(self) -> None:
        """Update weight-derived state before a CUDA graph that contains this backend replays.

        A TE CUDA graph whose scope covers the whole MoE (``cuda_graph_modules`` containing
        ``moe``, or empty for whole-layer capture) replays the backend without running Python. The
        layer calls this eagerly before every replay, after the parameter all-gather hooks and on
        the replay stream, so a backend that converts its weights once per optimizer step does
        that here. No-op by default.
        """

    def cuda_graphs_deleted(self) -> None:
        """Release state pinned for the CUDA graphs that contained this backend.

        The layer calls this after ``TECudaGraphHelper.delete_cuda_graphs`` dropped its graphs, so
        no graph references the backend's buffers anymore (for example, MOK's weight views stop
        blocking parameter reloads and moves). No-op by default.
        """
