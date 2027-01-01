# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Shared-prefix policy evaluation for a single packed bin of text rollouts."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby
from operator import index

import torch
from torch import Tensor
from torch.distributed.nn.functional import all_reduce

from megatron.core.models.hybrid.layers.qwen3_prefix import SharedPrefixSelfAttention
from megatron.core.ops.attention.qwen3_prefix import SharedPrefixParams
from megatron.rl.sequence_packing_utils import RolloutLayout


@dataclass(frozen=True)
class SharedPrefixPlan:
    """Logical trajectories and their shared physical rows, in first occurrence order.

    ``representatives`` selects one logical occurrence per real physical row.
    ``positions`` and ``depths`` have padded_rows elements. Only
    ``positions`` reflects caller-supplied RoPE positions, whereas ``depths``
    counts tokens along a path starting at zero.
    """

    shared_length: int
    num_rows: int
    padded_rows: int
    cp_size: int
    logical_to_physical: Tensor
    representatives: Tensor
    depths: Tensor
    positions: Tensor

    @property
    def local_rows(self) -> int:
        """Number of physical slots per rank, including padding."""
        return self.padded_rows // self.cp_size

    def pack(self, x: Tensor) -> Tensor:
        """Pack concatenated model inputs before applying any trainable layers.

        Never pack labels, advantages or loss masks. A shared final prompt row
        can predict different first response tokens on different trajectories.
        """
        if x.ndim == 0 or x.size(0) != self.logical_to_physical.numel():
            raise ValueError("Expected one model input per logical token.")
        pad = x.new_zeros((self.padded_rows - self.num_rows, *x.shape[1:]))
        return torch.cat((x.index_select(0, self.representatives.to(x.device)), pad))


def build_shared_prefix_plan(
    tokens: Sequence[Tensor],
    positions: Sequence[Tensor],
    prompt_lengths: Sequence[int],
    *,
    cp_size: int = 1,
) -> SharedPrefixPlan:
    """Reuse exact CPU token and position histories before the first generated token.

    Keep continuations separate and pad only the final physical pack for CP.
    """
    cp_size = index(cp_size)
    if cp_size < 1:
        raise ValueError("CP size must be positive.")
    if not tokens or len(tokens) != len(prompt_lengths):
        raise ValueError("Supply a nonempty group with one prompt length per trajectory.")
    lengths = tuple(t.numel() for t in tokens)
    prompts = tuple(index(n) for n in prompt_lengths)
    if any(not 0 <= n <= length for n, length in zip(prompts, lengths)):
        raise ValueError("Prompt lengths must be within their trajectories.")

    shared = min(prompts) if len(tokens) > 1 else 0
    equal = torch.ones(shared, dtype=torch.bool, device="cpu")
    for name, columns in (("tokens", tokens), ("positions", positions)):
        if len(columns) != len(lengths) or any(
            t.device.type != "cpu"
            or t.shape != (length,)
            or t.dtype not in (torch.int32, torch.int64)
            for t, length in zip(columns, lengths)
        ):
            raise ValueError(f"Expected one integer {name} vector per trajectory.")
        if name == "positions" and any((t < 0).any() for t in columns):
            raise ValueError("Expected nonnegative RoPE positions.")
        for column in columns[1:]:
            if shared:
                equal &= column[:shared] == columns[0][:shared]
    different = (~equal).nonzero()
    if different.numel():
        shared = int(different[0, 0])

    logical, physical = 0, shared
    prefix = torch.arange(shared, device="cpu")
    representatives = [prefix]
    depths = [prefix]
    mapping = []
    # Length sorting may interleave multiple rollout groups. Compare the
    # entire prompt suffix by token and position, independent of the group ID.
    seen: dict[tuple[bytes, ...], Tensor] = {}
    for i, (length, prompt) in enumerate(zip(lengths, prompts)):
        start = shared
        mapping.append(prefix)
        if prompt > shared:
            key = tuple(
                column[i][shared:prompt].long().numpy().tobytes() for column in (tokens, positions)
            )
            if key in seen:
                mapping.append(seen[key])
                start = prompt
            else:
                seen[key] = torch.arange(physical, physical + prompt - shared, device="cpu")
        tail = torch.arange(start, length, device="cpu")
        representatives.append(logical + tail)
        depths.append(tail)
        mapping.append(physical + tail - start)
        logical += length
        physical += length - start

    padding = -physical % cp_size
    pad = prefix.new_full((padding,), -1)
    logical_to_physical = torch.cat(mapping)
    selected = torch.cat(representatives)
    depth = torch.cat(depths)
    return SharedPrefixPlan(
        shared_length=shared,
        num_rows=physical,
        padded_rows=physical + padding,
        cp_size=cp_size,
        logical_to_physical=logical_to_physical,
        representatives=selected,
        depths=torch.cat((depth, pad)),
        positions=torch.cat((torch.cat(tuple(positions)).long()[selected], pad)),
    )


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
        sequences, [pos[span] for span in spans], prompts, cp_size=cp_group.size()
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


def _paths(plan: SharedPrefixPlan, rank: int):
    """Read each local query run from its original trajectory, never from a sibling."""
    start = rank * plan.local_rows
    stop = start + plan.local_rows
    reps = plan.representatives[start:stop]
    origins = reps - plan.depths[start : start + reps.numel()]
    roots, counts = origins.unique_consecutive(return_counts=True)
    lengths = counts.tolist()
    paths = []
    end = 0
    for root, length in zip(roots.tolist(), lengths):
        end += length
        paths.append(plan.logical_to_physical[root : int(reps[end - 1]) + 1])
    # A padding-only rank still participates in every attention collective.
    if end < plan.local_rows:
        lengths.append(plan.local_rows - end)
        paths.append(torch.arange(start + end, stop, device="cpu"))
    return tuple(lengths), paths


def attention_params(plan: SharedPrefixPlan, cp_group, device) -> SharedPrefixParams:
    """Derive all CP split sizes from the same host layout once per forward."""
    rank, n = cp_group.rank(), plan.local_rows
    start = rank * n
    lengths, paths = _paths(plan, rank)
    needed = torch.cat(paths).unique(sorted=True)
    owned = torch.arange(start, start + n, device="cpu")
    sends, receives = [], []
    for peer in range(plan.cp_size):
        if peer == rank:
            sends.append(owned[:0])
            receives.append(owned[:0])
            continue
        other = torch.cat(_paths(plan, peer)[1]).unique(sorted=True)
        sends.append(other[other // n == rank] - start)
        receives.append(needed[needed // n == peer])
    table = torch.cat([owned, *receives])
    lookup = torch.full((plan.padded_rows,), -1, dtype=torch.long, device="cpu")
    lookup[table] = torch.arange(table.numel(), device="cpu")
    kv_lengths = tuple(map(len, paths))

    max_position = int(plan.positions.max()) + 1
    return SharedPrefixParams(
        qkv_format="thd",
        cp_group=cp_group,
        max_seqlen_q=max_position,
        max_seqlen_kv=max_position,
        positions=plan.positions[start : start + n].clamp_min(0).to(device),
        batches=tuple(
            (sum(1 for _ in runs), nq, nk) for (nq, nk), runs in groupby(zip(lengths, kv_lengths))
        ),
        path_indices=lookup[torch.cat(paths)].to(device),
        send_indices=torch.cat(sends).to(device),
        sends=list(map(len, sends)),
        receives=list(map(len, receives)),
    )


def shared_prefix_logprobs(model, tokens, positions, layout, config, cp_group, *, share=True):
    """Score a packed dense Qwen3 policy and restore the original logical loss positions."""
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.ssm.mlp_layer import MLPLayer
    from megatron.core.transformer.module import Float16Module

    wrapped = model
    while not isinstance(wrapped, Float16Module) and hasattr(wrapped, "module"):
        wrapped = wrapped.module
    bare = wrapped.module if isinstance(wrapped, Float16Module) else wrapped
    if (
        not isinstance(bare, HybridModel)
        or bare.position_embedding_type != "rope"
        or not bare.decoder.layers
        or len(bare.decoder.layers) % 2
        or any(
            type(getattr(layer, "self_attention", None)) is not SharedPrefixSelfAttention
            for layer in bare.decoder.layers[::2]
        )
        or any(type(layer) is not MLPLayer for layer in bare.decoder.layers[1::2])
        or not config.qk_layernorm
        or config.normalization != "RMSNorm"
        or config.num_moe_experts is not None
        or config.pipeline_model_parallel_size != 1
        or config.tensor_model_parallel_size != 1
        or config.hidden_dropout
        or config.attention_dropout
        or config.mtp_num_layers
        or config.fp8
        or config.fp4
        or config.batch_invariant_mode
        or config.apply_rope_fusion
        or config.context_parallel_size != cp_group.size()
        or config.fused_single_qkv_rope
        or config.window_size is not None
        or config.attn_logit_softcapping is not None
        or config.softmax_type != "vanilla"
        or config.apply_query_key_layer_scaling
    ):
        raise ValueError(
            "Shared packed prompts require a dense Qwen3 *- stack, TP=PP=1, "
            "unfused RoPE, no dropout, no MTP and no low-precision scaling."
        )
    plan, inputs, edges = plan_rollouts(tokens, positions, layout, cp_group, share=share)
    params = attention_params(plan, cp_group, tokens.device)
    kwargs = {"fp32_output": False} if isinstance(wrapped, Float16Module) else {}
    logits = model(
        inputs,
        params.positions.unsqueeze(0),
        attention_mask=None,
        packed_seq_params=params,
        runtime_gather_output=False,
        **kwargs,
    )
    return edges.logprobs(logits, cp_group)
