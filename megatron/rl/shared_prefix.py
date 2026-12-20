# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Shared-prefix policy evaluation for a single packed bin of text rollouts."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributed.nn.functional import all_reduce


@dataclass(frozen=True)
class RolloutLayout:
    """Real sequence spans, excluding packing gaps and the final end sentinel."""

    starts: tuple[int, ...]
    lengths: tuple[int, ...]
    generation_mask: Tensor


@dataclass(frozen=True)
class PredictionEdges:
    """Local prediction rows mapped back to the original packed loss coordinates."""

    rows: Tensor
    destinations: Tensor
    labels: Tensor
    width: int

    def logprobs(self, logits: Tensor, cp_group) -> Tensor:
        """Normalize each physical row once, even if its next tokens disagree.

        All CP ranks consume the same logical loss. The backward reduction here
        and the subsequent data+context-parallel gradient average cancel, as
        they do in the flat packed policy's differentiable all-gather.
        """
        if logits.ndim != 3 or logits.size(0) != 1:
            raise ValueError("Expected [1, local rows, vocabulary] policy logits.")
        local = logits[0]
        norm = torch.cat([chunk.float().logsumexp(-1) for chunk in local.split(256)])
        selected = local[self.rows, self.labels].float() - norm.index_select(0, self.rows)
        full = selected.new_zeros(self.width).index_copy(0, self.destinations, selected)
        if cp_group.size() > 1:
            full = all_reduce(full, group=cp_group)
        return full.to(logits.dtype).unsqueeze(0)


def plan_rollouts(
    tokens: Tensor, positions: Tensor, layout: RolloutLayout, cp_group, *, share: bool = True
):
    """Partition trajectories, preserving every response's first prediction edge.

    Tokens, positions and the generation mask must be identical across CP ranks.
    Every nonzero mask entry must have an in-document predecessor. Padding gaps
    and inter-document transitions are not next-token prediction targets.
    """
    from megatron.core.transformer.experimental_attention_variant.csa_utils.shared_prefix import (
        build_shared_prefix_plan,
    )

    if tokens.ndim != 2 or tokens.size(0) != 1 or tokens.size(1) < 2:
        raise ValueError("Expected one packed bin with at least two tokens.")
    if positions.shape != tokens.shape or layout.generation_mask.shape != tokens.shape:
        raise ValueError("Tokens, positions and generation mask must have identical shapes.")
    if len(layout.starts) != len(layout.lengths):
        raise ValueError("Supply one start and length per rollout.")

    device = tokens.device
    ids, pos, mask = tokens[0].cpu(), positions[0].cpu(), layout.generation_mask[0].cpu()
    spans = []
    prompts = []
    start_min = 0
    for start, length in zip(layout.starts, layout.lengths):
        stop = start + length
        if start < start_min or length < 0 or stop > ids.numel():
            raise ValueError("Invalid or overlapping packed rollout spans.")
        if not length:
            # PAD_ROW aligns rollout counts across DP ranks. It owns no targets.
            continue
        if mask[start_min : start + 1].any():
            raise ValueError("A generated token must have an in-document predecessor.")
        targets = mask[start:stop].nonzero()
        prompts.append(int(targets[0, 0]) if share and targets.numel() else 0)
        spans.append(slice(start, stop))
        start_min = stop
    if mask[start_min:].any():
        raise ValueError("A generated token cannot fall in padding.")

    # Even ranks holding a completely empty training bin must execute the
    # model and participate in gradient collectives. No edges own a loss.
    if not spans:
        spans, prompts = [slice(0, 1)], [0]
    sequences = [ids[span] for span in spans]
    plan = build_shared_prefix_plan(
        sequences,
        [pos[span] for span in spans],
        prompts,
        routes=None,
        media=None,
        cp_size=cp_group.size(),
    )
    offset = cp_group.rank() * plan.local_rows
    local = slice(offset, offset + plan.local_rows)
    inputs = plan.pack(torch.cat(sequences))[local].to(device).unsqueeze(0)
    mapping = plan.logical_to_physical.split([s.numel() for s in sequences])
    rows = torch.cat([indices[:-1] for indices in mapping]) - offset
    destinations = torch.cat([torch.arange(s.start, s.stop - 1, device="cpu") for s in spans])
    owned = (rows >= 0) & (rows < plan.local_rows)
    destinations = destinations[owned]
    edges = PredictionEdges(
        rows[owned].to(device),
        destinations.to(device),
        ids[destinations + 1].to(device),
        ids.numel() - 1,
    )
    return plan, inputs, edges


def _validate_shared_layers(decoder) -> None:
    """Every sequence mixer must consume the branch-aware attention layout."""
    from megatron.core.transformer.experimental_attention_variant.dsv4_layer_config import (
        CSALayerConfig,
    )

    layers = getattr(decoder, "layer_config_list", None)
    if not layers or any(type(layer) is not CSALayerConfig for layer in layers):
        raise ValueError("Shared rollouts require a DSv4-only W/C/H decoder.")


def shared_prefix_logprobs(model, tokens, positions, layout, config, cp_group, *, share=True):
    """Run one dense DSv4 policy pass and return logical [1, bin_size - 1] scores."""
    # A short or empty bin may not use any compressor parameters. Overlapped
    # DDP expects their gradient hooks on the last microbatch, so reject this
    # configuration on every rank before looking at the local rollout lengths.
    if getattr(getattr(model, "ddp_config", None), "overlap_grad_reduce", False):
        raise ValueError("Shared rollouts require overlap_grad_reduce=False.")

    from megatron.core.transformer.experimental_attention_variant.csa_utils.shared_prefix_cp import (
        build_shared_prefix_params,
    )

    if (
        config.experimental_attention_variant != "dsv4_hybrid"
        or config.num_moe_experts is not None
        or config.pipeline_model_parallel_size != 1
        or config.tensor_model_parallel_size != 1
        or config.hidden_dropout
        or config.attention_dropout
        or config.mtp_num_layers
        or config.fp8
        or config.fp4
        or config.dsa_kernel_backend != "none"
        or config.batch_invariant_mode
        or config.apply_rope_fusion
        or not config.csa_dense_mode
    ):
        raise ValueError(
            "Shared rollouts require dense DSv4, TP=PP=1, unfused RoPE, "
            "no dropout, no MTP and no low-precision scaling."
        )
    # Bare HybridModel does not take the wrapper-only fp32_output argument.
    # Retain the policy's output dtype for the reference and old-policy buffers.
    from megatron.core.transformer.module import Float16Module

    wrapped = model
    while not isinstance(wrapped, Float16Module) and hasattr(wrapped, "module"):
        wrapped = wrapped.module
    kwargs = {"fp32_output": False} if isinstance(wrapped, Float16Module) else {}
    bare_model = wrapped.module if isinstance(wrapped, Float16Module) else wrapped
    _validate_shared_layers(getattr(bare_model, "decoder", None))
    plan, inputs, edges = plan_rollouts(tokens, positions, layout, cp_group, share=share)
    params = build_shared_prefix_params(
        plan,
        cp_group.rank(),
        ratios=config.csa_compress_ratios,
        window_size=config.csa_window_size,
        device=tokens.device,
    )
    logits = model(
        inputs,
        params.positions.unsqueeze(0),
        attention_mask=None,
        packed_seq_params=params,
        runtime_gather_output=False,
        **kwargs,
    )
    return edges.logprobs(logits, cp_group)
