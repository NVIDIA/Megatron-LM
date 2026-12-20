# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Minimum-activation DSA-GQA training path.

This module keeps a tile-local PyTorch implementation as the correctness oracle and dispatches to
optional Triton kernels for CUDA-supported tiles.  By default, this file does not save full DSA
routing scores, top-k tensors, sparse masks, selected K/V, or attention probabilities across the
forward/backward boundary.  Explicit cache flags may trade bounded sequence-sized tensors for speed.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from megatron.core.models.common.embeddings.rope_utils import _rotate_half
from megatron.core.models.common.embeddings.yarn_rotary_pos_embedding import (
    YarnRotaryEmbedding,
    _yarn_find_correction_range,
    _yarn_get_concentration_factor,
    _yarn_linear_ramp_mask,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import (
    _gather_along_first_dim,
    _reduce_scatter_along_first_dim,
    gather_from_sequence_parallel_region,
)
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    is_batch_invariant_mode_enabled,
)
from megatron.core.transformer.experimental_attention_variant.dsa import rotate_activation
from megatron.core.transformer.experimental_attention_variant.dsa_layout import (
    build_zigzag_allgather_cp_key_reorder,
)
from megatron.core.transformer.experimental_attention_variant.dsa_min_memory_triton import (
    set_min_memory_triton_enabled,
    triton_indexer_loss_grad,
    triton_linear_wgrad,
    triton_scatter_selected_grad_to_sequence,
    triton_simplified_gathered_linear_wgrad,
    triton_simplified_index_scores_block,
    triton_simplified_input_norm_stats,
    triton_simplified_selected_index_scores,
    triton_simplified_selected_index_scores_backward,
    triton_simplified_selected_index_scores_backward_qk,
    triton_sparse_attention_backward_accumulate,
    triton_sparse_attention_backward_path,
    triton_sparse_attention_backward_supported,
    triton_sparse_attention_tile,
    triton_teacher_scores_tile,
)
from megatron.core.utils import ensure_params_ready, get_pg_size

_SIMPLIFIED_LEARNED_K_SUPPORT_CHUNK_SIZE = 64


def _module_weight(module) -> torch.Tensor:
    """Return a module's weight, ready to read.

    These kernels consume the weight directly instead of calling the module, so the forward
    pre-hook that publishes it never runs. Under a sharding backend that gathers parameters
    asynchronously -- DDP with overlap_param_gather, FSDP -- ``weight.data`` would still be the
    unpublished shard here, and reading it would be wrong and silent. The wait belongs on this
    accessor rather than on its callers: a new call site would otherwise have to remember it, which
    is the failure this guards against. Unmarked parameters carry no callback and no-op, and a
    bucket that is already published returns on its own hot path, so repeat calls are cheap.
    """
    weight = getattr(module, "weight", None)
    if weight is None:
        raise RuntimeError(f"{module.__class__.__name__} does not expose a weight tensor.")
    ensure_params_ready([weight])
    return weight


def _grad_accumulator(tensor: torch.Tensor) -> torch.Tensor:
    dtype = torch.float32 if tensor.dtype in (torch.float16, torch.bfloat16) else tensor.dtype
    return torch.zeros(tensor.shape, device=tensor.device, dtype=dtype)


def _gather_sequence_parallel_hidden_states(
    hidden_states: torch.Tensor, pg_collection: ProcessGroupCollection, sequence_parallel: bool
) -> torch.Tensor:
    """Gather sequence-parallel hidden states across TP when needed by the indexer."""
    if not sequence_parallel or pg_collection.tp.size() <= 1:
        return hidden_states
    return gather_from_sequence_parallel_region(hidden_states, group=pg_collection.tp)


def _distributed_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


@contextmanager
def _triton_dispatch_enabled(enabled: bool):
    previous = set_min_memory_triton_enabled(enabled)
    try:
        yield
    finally:
        set_min_memory_triton_enabled(previous)


# Budget for one routing score tile, which is [batch, query_chunk, key_chunk] in fp32 and is what
# the chunk sizes exist to bound. The tile is transient: it is freed before the next query chunk,
# so this trades peak memory for key-block count rather than for anything that accumulates.
#
# 4 GiB buys the whole 131072-key prefix in a single block at batch 1, which is the shape the
# 8B long-context runs use. Scoring a wide block in one pass costs one kernel launch and one
# merge where a narrow block costs many of each, and 4 GiB is a few percent of an 186 GB device.
# Lower this to trade throughput for memory: the planner responds by narrowing the key block and
# iterating, so smaller values stay correct and simply run more passes.
_SCORE_TILE_BUDGET_BYTES = 4 << 30
# Upper bound on the query chunk. Past this the tile stops being the thing that limits occupancy,
# and larger chunks mostly cost temporaries.
_MAX_QUERY_CHUNK = 8192
# Upper bound on the key chunk for the paths that stream keys on the outside -- the dense indexer
# loss. Routing does not use it: both backends route over the whole key length, for the reasons in
# _plan_execution.
_MAX_KEY_CHUNK = 1024


@dataclass(frozen=True)
class _DSAExecutionPlan:
    """Streaming chunk sizes for one min-memory DSA call.

    These are execution details, not model hyperparameters: they set how the index scores are
    tiled, and so the temporary memory and loop counts, without changing what is computed --
    with one exception noted on ``routing_key_chunk``. They are derived from the shapes and the
    backend rather than configured, so that a model definition does not carry kernel tuning.

    Routing only. The dense indexer-warmup teacher tiles a wider tensor and has its own plan;
    see _DenseWarmupPlan.
    """

    query_chunk: int
    routing_key_chunk: int


@dataclass(frozen=True)
class _DenseWarmupPlan:
    """Chunk sizes for the dense indexer-warmup teacher.

    Separate from _DSAExecutionPlan because the teacher tiles a different tensor. Routing scores
    the single simplified indexer head, [batch, query_chunk, key_chunk]; the teacher scores every
    main-attention head against the same keys, [batch, num_query_heads, query_chunk, key_chunk].
    At 32 heads that is 32x the routing plan's model of it, so sizing warmup from the routing
    plan silently understates what it allocates by the head count.
    """

    query_chunk: int
    key_chunk: int


def _plan_dense_warmup(
    batch_size: int,
    query_length: int,
    key_length: int,
    num_query_heads: int,
    query_chunk_override: Optional[int] = None,
    key_chunk_override: Optional[int] = None,
) -> _DenseWarmupPlan:
    """Choose chunk sizes so the dense teacher's logit tile stays inside the score budget.

    The teacher streams keys on the outside, so the key chunk is capped rather than solved for,
    and the query chunk absorbs the budget. num_query_heads is the head count the teacher scores
    -- query.size(2) at the call site -- and enters the tile as a full dimension.
    """
    key_chunk = min(key_length, _MAX_KEY_CHUNK)
    if key_chunk_override is not None and key_chunk_override > 0:
        key_chunk = min(key_chunk_override, key_length)

    tile_row_bytes = max(1, batch_size * num_query_heads * key_chunk * 4)
    affordable = max(1, _SCORE_TILE_BUDGET_BYTES // tile_row_bytes)
    query_chunk = min(query_length, _MAX_QUERY_CHUNK, affordable)
    if query_chunk_override is not None and query_chunk_override > 0:
        query_chunk = min(query_chunk_override, query_length)

    return _DenseWarmupPlan(query_chunk=query_chunk, key_chunk=key_chunk)


def _plan_execution(
    batch_size: int,
    query_length: int,
    key_length: int,
    use_triton: bool,
    query_chunk_override: Optional[int] = None,
    key_chunk_override: Optional[int] = None,
) -> _DSAExecutionPlan:
    """Choose streaming chunk sizes for the given shapes and backend.

    The overrides exist so tests can force multi-chunk paths on small tensors, and so a kernel
    experiment can pin a size without a config field. They are arguments to this module, not a
    model option; nothing in the layer or the config sets them.
    """
    key_chunk = min(key_length, _MAX_KEY_CHUNK)
    if key_chunk_override is not None and key_chunk_override > 0:
        key_chunk = min(key_chunk_override, key_length)

    # Routing scores a [batch, query_chunk, key_chunk] fp32 tile, and the budget bounds it. The
    # two backends absorb that bound on different axes, because only one of them may chunk keys.
    #
    # Torch is the numerical oracle: a streamed torch.topk over key chunks is not tie-equivalent
    # to a single full torch.topk, and exact zero ties are common in standard DSA after ReLU. It
    # must read the whole key length, so it pays for the budget by shrinking the query chunk.
    # This is a correctness rule, not a tuning choice.
    #
    # Triton may chunk keys, so it holds the query chunk at the occupancy cap -- shrinking it
    # would cost launches without buying anything -- and solves instead for the widest key block
    # whose tile fits. The outer routing loop iterates whatever is left and _merge_topk combines
    # the per-block results, which is the same merge a single full pass would produce up to ties.
    if use_triton:
        query_chunk = min(query_length, _MAX_QUERY_CHUNK)
        if query_chunk_override is not None and query_chunk_override > 0:
            query_chunk = min(query_chunk_override, query_length)
        tile_row_bytes = max(1, batch_size * query_chunk * 4)
        routing_key_chunk = min(key_length, max(1, _SCORE_TILE_BUDGET_BYTES // tile_row_bytes))
        if key_chunk_override is not None and key_chunk_override > 0:
            # Honour an explicit override so tests can force a narrower multi-block merge.
            routing_key_chunk = min(key_chunk, key_length)
    else:
        routing_key_chunk = key_length
        tile_row_bytes = max(1, batch_size * routing_key_chunk * 4)
        affordable = max(1, _SCORE_TILE_BUDGET_BYTES // tile_row_bytes)
        query_chunk = min(query_length, _MAX_QUERY_CHUNK, affordable)
        if query_chunk_override is not None and query_chunk_override > 0:
            query_chunk = min(query_chunk_override, query_length)

    return _DSAExecutionPlan(query_chunk=query_chunk, routing_key_chunk=routing_key_chunk)


def _linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(x, weight, None)


def _rope_inv_freq_and_mscale(rotary_pos_emb, device: torch.device) -> Tuple[torch.Tensor, float]:
    if isinstance(rotary_pos_emb, YarnRotaryEmbedding):
        if rotary_pos_emb.inv_freq_extra.device.type == "cpu":
            rotary_pos_emb.inv_freq_extra = rotary_pos_emb.inv_freq_extra.to(device=device)
        if rotary_pos_emb.inv_freq_inter.device.type == "cpu":
            rotary_pos_emb.inv_freq_inter = rotary_pos_emb.inv_freq_inter.to(device=device)

        low, high = _yarn_find_correction_range(
            rotary_pos_emb.beta_fast,
            rotary_pos_emb.beta_slow,
            rotary_pos_emb.dim,
            rotary_pos_emb.rotary_base,
            rotary_pos_emb.original_max_position_embeddings,
            rotary_pos_emb.correction_range_round_to_int,
        )
        inv_freq_mask = 1.0 - _yarn_linear_ramp_mask(
            low, high, rotary_pos_emb.dim // 2, device=rotary_pos_emb.inv_freq_extra.device
        ).to(dtype=torch.float32)
        inv_freq = (
            rotary_pos_emb.inv_freq_inter * (1 - inv_freq_mask)
            + rotary_pos_emb.inv_freq_extra * inv_freq_mask
        )
        mscale = _yarn_get_concentration_factor(
            rotary_pos_emb.scaling_factor, rotary_pos_emb.mscale, rotary_pos_emb.mscale_all_dim
        )
        return inv_freq, mscale

    if rotary_pos_emb.inv_freq.device.type == "cpu":
        rotary_pos_emb.inv_freq = rotary_pos_emb.inv_freq.to(device=device)
    return rotary_pos_emb.inv_freq, 1.0


def _apply_rope_at_positions(
    x: torch.Tensor,
    positions: torch.Tensor,
    index_head_dim: int,
    index_rotary_dim: int,
    rotary_pos_emb,
    rotary_interleaved: bool,
) -> torch.Tensor:
    if rotary_pos_emb is None or index_rotary_dim == 0:
        return x

    x_nope, x_pe = torch.split(x, [index_head_dim - index_rotary_dim, index_rotary_dim], dim=-1)
    inv_freq, mscale = _rope_inv_freq_and_mscale(rotary_pos_emb, x.device)
    inv_freq = inv_freq[: index_rotary_dim // 2]

    positions = positions.to(device=inv_freq.device, dtype=inv_freq.dtype)
    interpolation_factor = getattr(rotary_pos_emb, "seq_len_interpolation_factor", None)
    if interpolation_factor is not None and not isinstance(rotary_pos_emb, YarnRotaryEmbedding):
        positions = positions * (1 / interpolation_factor)
    freqs = positions.unsqueeze(-1) * inv_freq
    if not getattr(rotary_pos_emb, "rotary_interleaved", False):
        freqs = torch.cat((freqs, freqs), dim=-1)
    else:
        freqs = torch.stack((freqs, freqs), dim=-1).flatten(start_dim=-2)
    while freqs.dim() < x_pe.dim():
        freqs = freqs.unsqueeze(-2)

    cos = (torch.cos(freqs) * mscale).to(dtype=x_pe.dtype, device=x_pe.device)
    sin = (torch.sin(freqs) * mscale).to(dtype=x_pe.dtype, device=x_pe.device)
    x_pe = x_pe * cos + _rotate_half(x_pe, rotary_interleaved) * sin
    return torch.cat((x_nope, x_pe), dim=-1)


def _apply_rope_backward_at_positions(
    grad: torch.Tensor,
    positions: torch.Tensor,
    index_head_dim: int,
    index_rotary_dim: int,
    rotary_pos_emb,
    rotary_interleaved: bool,
) -> torch.Tensor:
    if rotary_pos_emb is None or index_rotary_dim == 0:
        return grad

    grad_nope, grad_pe = torch.split(
        grad, [index_head_dim - index_rotary_dim, index_rotary_dim], dim=-1
    )
    inv_freq, mscale = _rope_inv_freq_and_mscale(rotary_pos_emb, grad.device)
    inv_freq = inv_freq[: index_rotary_dim // 2]

    positions = positions.to(device=inv_freq.device, dtype=inv_freq.dtype)
    interpolation_factor = getattr(rotary_pos_emb, "seq_len_interpolation_factor", None)
    if interpolation_factor is not None and not isinstance(rotary_pos_emb, YarnRotaryEmbedding):
        positions = positions * (1 / interpolation_factor)
    freqs = positions.unsqueeze(-1) * inv_freq
    if not getattr(rotary_pos_emb, "rotary_interleaved", False):
        freqs = torch.cat((freqs, freqs), dim=-1)
    else:
        freqs = torch.stack((freqs, freqs), dim=-1).flatten(start_dim=-2)
    while freqs.dim() < grad_pe.dim():
        freqs = freqs.unsqueeze(-2)

    cos = (torch.cos(freqs) * mscale).to(dtype=grad_pe.dtype, device=grad_pe.device)
    sin = (torch.sin(freqs) * mscale).to(dtype=grad_pe.dtype, device=grad_pe.device)
    grad_pe = grad_pe * cos - _rotate_half(grad_pe, rotary_interleaved) * sin
    return torch.cat((grad_nope, grad_pe), dim=-1)


def _backward_indexer_transform(
    grad: torch.Tensor,
    positions: torch.Tensor,
    index_head_dim: int,
    index_rotary_dim: int,
    rotary_pos_emb,
    rotary_interleaved: bool,
    use_indexer_rope: bool,
    use_hadamard: bool,
) -> torch.Tensor:
    if use_hadamard:
        grad = rotate_activation(grad.to(dtype=torch.bfloat16)).to(dtype=torch.float32)
    if use_indexer_rope:
        grad = _apply_rope_backward_at_positions(
            grad, positions, index_head_dim, index_rotary_dim, rotary_pos_emb, rotary_interleaved
        )
    return grad


def _gather_selected_indexer_k(
    full_k_index: torch.Tensor, topk_indices: torch.Tensor
) -> torch.Tensor:
    batch_size = topk_indices.size(0)
    k_by_batch = full_k_index.permute(1, 0, 2)
    batch_index = torch.arange(batch_size, device=topk_indices.device).view(batch_size, 1, 1)
    return k_by_batch[batch_index, topk_indices]


def _mask_dense_causal_scores(
    scores: torch.Tensor, q_start: int, q_end: int, k_start: int, k_end: int
) -> torch.Tensor:
    invalid = _causal_invalid_mask(q_start, q_end, k_start, k_end, scores.device)
    while invalid.dim() < scores.dim():
        invalid = invalid.unsqueeze(0)
    # In place: both callers pass a tile they just built and do not read again, and the
    # out-of-place form doubles the peak by holding the masked copy beside the original.
    return scores.masked_fill_(invalid, float("-inf"))


def _dense_teacher_logits_block(
    query_tile: torch.Tensor,
    key_block: torch.Tensor,
    softmax_scale: float,
    q_start: int,
    k_start: int,
) -> torch.Tensor:
    q_len = query_tile.size(0)
    k_len = key_block.size(0)
    num_query_heads = query_tile.size(2)
    num_query_groups = key_block.size(2)
    assert num_query_heads % num_query_groups == 0, (
        f"num_query_heads ({num_query_heads}) must be divisible by "
        f"num_query_groups ({num_query_groups})."
    )
    repeat_factor = num_query_heads // num_query_groups
    # Write each group into the result rather than collecting the groups and concatenating: a cat
    # would hold every group and the joined tensor at once, doubling the tile the plan budgets for.
    scores = query_tile.new_empty(
        (query_tile.size(1), num_query_heads, q_len, k_len), dtype=torch.float32
    )
    for group_idx in range(num_query_groups):
        head_start = group_idx * repeat_factor
        head_end = head_start + repeat_factor
        q = query_tile[:, :, head_start:head_end, :].permute(1, 2, 0, 3)
        k = key_block[:, :, group_idx, :].permute(1, 0, 2)
        scores[:, head_start:head_end] = torch.einsum("brqd,bkd->brqk", q.float(), k.float()).mul_(
            softmax_scale
        )
    return _mask_dense_causal_scores(scores, q_start, q_start + q_len, k_start, k_start + k_len)


def _update_running_softmax_stats(
    logits: torch.Tensor, running_max: Optional[torch.Tensor], running_sum: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    block_max = logits.max(dim=-1).values
    if running_max is None or running_sum is None:
        running_max = block_max
        running_sum = torch.exp(logits - running_max.unsqueeze(-1)).sum(dim=-1)
        return running_max, running_sum

    new_max = torch.maximum(running_max, block_max)
    running_sum = running_sum * torch.exp(running_max - new_max) + torch.exp(
        logits - new_max.unsqueeze(-1)
    ).sum(dim=-1)
    return new_max, running_sum


def _dense_teacher_mass_block(
    query_tile: torch.Tensor,
    key_block: torch.Tensor,
    teacher_max: torch.Tensor,
    teacher_sum: torch.Tensor,
    softmax_scale: float,
    q_start: int,
    k_start: int,
    pg_collection: ProcessGroupCollection,
) -> torch.Tensor:
    teacher_logits = _dense_teacher_logits_block(
        query_tile, key_block, softmax_scale, q_start, k_start
    )
    teacher = torch.exp(teacher_logits - teacher_max.unsqueeze(-1)) / teacher_sum.unsqueeze(-1)
    teacher = teacher.sum(dim=1)
    if pg_collection.tp.size() > 1:
        teacher = teacher.contiguous()
        torch.distributed.all_reduce(teacher, group=pg_collection.tp)
    return teacher


def _dense_teacher_norm(
    query_tile: torch.Tensor,
    key: torch.Tensor,
    teacher_max: torch.Tensor,
    teacher_sum: torch.Tensor,
    softmax_scale: float,
    q_start: int,
    key_chunk_size: int,
    pg_collection: ProcessGroupCollection,
) -> torch.Tensor:
    teacher_norm = query_tile.new_zeros(
        (query_tile.size(1), query_tile.size(0)), dtype=torch.float32
    )
    k_limit = min(q_start + query_tile.size(0), key.size(0))
    for k_start in range(0, k_limit, key_chunk_size):
        k_end = min(k_start + key_chunk_size, k_limit)
        teacher_mass = _dense_teacher_mass_block(
            query_tile,
            key[k_start:k_end],
            teacher_max,
            teacher_sum,
            softmax_scale,
            q_start,
            k_start,
            pg_collection,
        )
        teacher_norm = teacher_norm + teacher_mass.sum(dim=-1)
    return teacher_norm.clamp_min(1.0e-20)


def _accumulate_linear_weight_grad(
    grad_weight: Optional[torch.Tensor], grad_output: torch.Tensor, input_tensor: torch.Tensor
) -> None:
    if grad_weight is None:
        return
    if triton_linear_wgrad(grad_output, input_tensor, grad_weight):
        return
    grad_2d = grad_output.reshape(-1, grad_output.size(-1)).to(dtype=torch.float32)
    input_2d = input_tensor.reshape(-1, input_tensor.size(-1)).to(dtype=torch.float32)
    grad_weight.add_(grad_2d.t().matmul(input_2d))


def _causal_invalid_mask(
    q_start: int, q_end: int, k_start: int, k_end: int, device: torch.device
) -> torch.Tensor:
    query_positions = torch.arange(q_start, q_end, device=device, dtype=torch.long)
    key_positions = torch.arange(k_start, k_end, device=device, dtype=torch.long)
    return key_positions.view(1, k_end - k_start) > query_positions.view(q_end - q_start, 1)


def _selected_causal_invalid_mask(topk_indices: torch.Tensor, q_start: int) -> torch.Tensor:
    query_positions = torch.arange(
        q_start,
        q_start + topk_indices.size(1),
        device=topk_indices.device,
        dtype=topk_indices.dtype,
    )
    return topk_indices > query_positions.view(1, topk_indices.size(1), 1)


def _merge_topk(
    running_scores: Optional[torch.Tensor],
    running_indices: Optional[torch.Tensor],
    block_scores: torch.Tensor,
    block_indices: torch.Tensor,
    topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if running_scores is None or running_indices is None:
        return block_scores, block_indices
    merged_scores = torch.cat((running_scores, block_scores), dim=-1)
    merged_indices = torch.cat((running_indices, block_indices), dim=-1)
    keep = merged_scores.topk(min(topk, merged_scores.size(-1)), dim=-1).indices
    return torch.gather(merged_scores, -1, keep), torch.gather(merged_indices, -1, keep)


def _sort_topk_support_by_position(
    scores: torch.Tensor, indices: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    order = indices.argsort(dim=-1)
    return torch.gather(scores, -1, order), torch.gather(indices, -1, order)


def _gather_selected_kv(
    tensor: torch.Tensor, group_idx: int, topk_indices: torch.Tensor
) -> torch.Tensor:
    tensor = tensor[:, :, group_idx, :].permute(1, 0, 2)
    batch_size, query_length, topk = topk_indices.shape
    gather_index = topk_indices[:, :, :, None].expand(
        batch_size, query_length, topk, tensor.size(-1)
    )
    return torch.gather(
        tensor[:, None, :, :].expand(batch_size, query_length, tensor.size(1), tensor.size(2)),
        2,
        gather_index,
    )


def _sparse_attention_tile(
    query_tile: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    q_start: int,
) -> torch.Tensor:
    triton_output = triton_sparse_attention_tile(
        query_tile, key, value, topk_indices, softmax_scale, q_start
    )
    if triton_output is not None:
        return triton_output

    query_length, batch_size, num_query_heads, head_dim = query_tile.shape
    num_query_groups = key.size(2)
    repeat_factor = num_query_heads // num_query_groups
    value_head_dim = value.size(-1)
    output = value.new_empty(
        (query_length, batch_size, num_query_heads, value_head_dim), dtype=value.dtype
    )
    selected_invalid = _selected_causal_invalid_mask(topk_indices, q_start).unsqueeze(1)

    for group_idx in range(num_query_groups):
        head_start = group_idx * repeat_factor
        head_end = head_start + repeat_factor
        query_group = query_tile[:, :, head_start:head_end, :].permute(1, 2, 0, 3)
        selected_key = _gather_selected_kv(key, group_idx, topk_indices)
        selected_value = _gather_selected_kv(value, group_idx, topk_indices)
        scores = (
            torch.einsum("brqd,bqkd->brqk", query_group.float(), selected_key.float())
            * softmax_scale
        )
        scores = scores.masked_fill(selected_invalid, float("-inf"))
        probs = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32)
        group_output = torch.einsum(
            "brqk,bqkd->brqd", probs.to(selected_value.dtype), selected_value
        )
        output[:, :, head_start:head_end, :] = group_output.permute(2, 0, 1, 3)

    return output


def _teacher_scores_tile(
    query_tile: torch.Tensor,
    key: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    q_start: int,
    pg_collection: ProcessGroupCollection,
) -> torch.Tensor:
    _, batch_size, num_query_heads, _ = query_tile.shape
    num_query_groups = key.size(2)
    repeat_factor = num_query_heads // num_query_groups
    teacher = triton_teacher_scores_tile(query_tile, key, topk_indices, softmax_scale, q_start)
    if teacher is None:
        teacher = query_tile.new_zeros(
            (batch_size, topk_indices.size(1), topk_indices.size(2)), dtype=torch.float32
        )
        selected_invalid = _selected_causal_invalid_mask(topk_indices, q_start).unsqueeze(1)

        for group_idx in range(num_query_groups):
            head_start = group_idx * repeat_factor
            head_end = head_start + repeat_factor
            query_group = query_tile[:, :, head_start:head_end, :].permute(1, 2, 0, 3)
            selected_key = _gather_selected_kv(key, group_idx, topk_indices)
            scores = (
                torch.einsum("brqd,bqkd->brqk", query_group.float(), selected_key.float())
                * softmax_scale
            )
            scores = scores.masked_fill(selected_invalid, float("-inf"))
            probs = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32)
            teacher = teacher + probs.sum(dim=1)

    if pg_collection.tp.size() > 1:
        teacher = teacher.contiguous()
        torch.distributed.all_reduce(teacher, group=pg_collection.tp)
    return teacher / teacher.sum(dim=-1, keepdim=True)


def _indexer_loss_tile(
    selected_index_scores: torch.Tensor,
    query_tile: torch.Tensor,
    key: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    loss_coeff: float,
    total_positions: int,
    q_start: int,
    pg_collection: ProcessGroupCollection,
) -> torch.Tensor:
    teacher = _teacher_scores_tile(
        query_tile.detach(), key.detach(), topk_indices, softmax_scale, q_start, pg_collection
    )
    student = torch.nn.functional.softmax(selected_index_scores, dim=-1, dtype=torch.float32)
    kl = teacher * (torch.log(teacher + 1e-10) - torch.log(student + 1e-10))
    return kl.sum() * (loss_coeff / total_positions)


def _apply_indexer_input_norm_tile(
    hidden_tile: torch.Tensor, indexer_input_norm, norm_stats: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Apply the detached main-Q input norm using only query-tile scratch."""
    if indexer_input_norm is None:
        return hidden_tile
    weight = indexer_input_norm.weight
    if indexer_input_norm.zero_centered_gamma:
        weight = weight + 1.0
    if indexer_input_norm.normalization == "RMSNorm":
        hidden_float = hidden_tile.float()
        inv_rms = norm_stats
        if inv_rms is None:
            inv_rms = torch.rsqrt(
                hidden_float.square().mean(dim=-1, keepdim=True) + indexer_input_norm.eps
            )
        elif inv_rms.dim() == hidden_tile.dim() - 1:
            inv_rms = inv_rms.unsqueeze(-1)
        return (hidden_float * inv_rms * weight.float()).to(hidden_tile.dtype)
    if indexer_input_norm.normalization == "LayerNorm":
        return F.layer_norm(
            hidden_tile,
            (hidden_tile.size(-1),),
            weight,
            indexer_input_norm.bias,
            indexer_input_norm.eps,
        )
    raise NotImplementedError(
        "DSA cannot reproduce the fused main-Q input normalization "
        f"for normalization={indexer_input_norm.normalization!r}."
    )


_apply_simplified_input_norm_tile = _apply_indexer_input_norm_tile


_INDEXER_K_BUILD_CHUNK = 8192


def _active_cp_group(
    pg_collection: Optional[ProcessGroupCollection], query_len: int, key_len: int, cp_group=None
):
    """Return the CP process group when all-gather CP is active, validating the gathered K."""
    if cp_group is None:
        cp_group = getattr(pg_collection, "cp", None)
    cp_size = get_pg_size(cp_group)
    if cp_size <= 1:
        return None
    if key_len != query_len * cp_size:
        raise ValueError(
            f"DSA all-gather CP expects gathered key length ({key_len}) to equal "
            f"local query length ({query_len}) * cp_size ({cp_size})."
        )
    return cp_group


def _valid_rows_in_tile(global_q_start: int, tile_len: int, valid_query_len: int) -> int:
    """Number of leading non-padding query rows in a contiguous global-position tile."""
    return max(0, min(global_q_start + tile_len, valid_query_len) - global_q_start)


def _query_segments(sq_local: int, cp_group) -> Tuple[Tuple[int, int, int], ...]:
    """Return ``(local_start, local_end, global_start)`` segments for zigzag CP queries.

    Assumes ``attention_cp_layout='zigzag'`` (enforced by ``TransformerConfig`` and
    ``DSGQACoreAttention._forward_min_memory``), where rank ``r`` holds symmetric
    prefix/suffix halves ``[r * half, (r + 1) * half)`` and
    ``[(2 * cp_size - r - 1) * half, (2 * cp_size - r) * half)``.
    """
    cp_size = get_pg_size(cp_group)
    if cp_size <= 1:
        return ((0, sq_local, 0),)
    if sq_local % 2 != 0:
        raise ValueError(
            f"Zigzag CP requires an even local sequence length, got {sq_local} (cp_size={cp_size})."
        )
    cp_rank = cp_group.rank()
    half = sq_local // 2
    return ((0, half, cp_rank * half), (half, sq_local, (2 * cp_size - cp_rank - 1) * half))


def _iter_query_tiles(sq_local: int, query_chunk_size: int, cp_group):
    """Yield ``(local_start, local_end, global_start)`` tiles within each contiguous segment."""
    for seg_start, seg_end, seg_global in _query_segments(sq_local, cp_group):
        for local_start in range(seg_start, seg_end, query_chunk_size):
            local_end = min(local_start + query_chunk_size, seg_end)
            yield local_start, local_end, seg_global + (local_start - seg_start)


def _reduce_scatter_cp_grad_k(
    grad_k_linear_sequence: torch.Tensor, sq_local: int, cp_group
) -> torch.Tensor:
    """Reorder global K-linear gradients back to CP-rank order and reduce-scatter to local."""
    cp_size = get_pg_size(cp_group)
    if cp_size <= 1:
        return grad_k_linear_sequence
    reorder = build_zigzag_allgather_cp_key_reorder(
        sq_local, cp_size, grad_k_linear_sequence.device
    )
    inv_reorder = torch.argsort(reorder)
    ordered = grad_k_linear_sequence.index_select(0, inv_reorder).contiguous()
    return _reduce_scatter_along_first_dim(ordered, cp_group)


def _build_full_indexer_k(
    hidden_states: torch.Tensor,
    linear_k_weight: torch.Tensor,
    index_head_dim: int,
    index_rotary_dim: int,
    rotary_pos_emb,
    rotary_interleaved: bool,
    use_indexer_rope: bool,
    simplified_input_norm=None,
    cp_group=None,
) -> torch.Tensor:
    """Project the indexer K for the whole sequence, in bounded chunks.

    The result is small -- [sequence, batch, 1, index_head_dim] -- but building it in one call
    is not. _apply_indexer_input_norm_tile casts its input to FP32 and forms the normalized
    product there, so a full-sequence call materialises several temporaries the size of
    hidden_states in FP32: at sequence 131072 and hidden size 4096 that is gigabytes, against
    tens of megabytes of result. Chunking bounds those temporaries without changing the output,
    since the projection and its norm are both pointwise and the rotary positions are absolute.
    With all-gather CP, each rank projects its local zigzag tokens at their global positions and
    gathers only the compact indexer K across ``cp_group``.
    """
    rows = hidden_states.size(0)
    chunk = min(_INDEXER_K_BUILD_CHUNK, rows)
    local_k_index = None
    for local_start, local_end, global_start in _iter_query_tiles(rows, chunk, cp_group):
        block = _project_simplified_k_index_block(
            hidden_states,
            local_start,
            local_end,
            linear_k_weight,
            index_head_dim,
            index_rotary_dim,
            rotary_pos_emb,
            rotary_interleaved,
            use_indexer_rope,
            simplified_input_norm,
            pos_offset=global_start,
        )
        if local_k_index is None:
            local_k_index = block.new_empty((rows, *block.shape[1:]))
        # Copy into the result and drop the block, rather than collecting the blocks and
        # concatenating: a cat would hold every block and the joined tensor at the same time.
        local_k_index[local_start:local_end] = block
    cp_size = get_pg_size(cp_group)
    if cp_size <= 1:
        return local_k_index
    gathered = _gather_along_first_dim(local_k_index.contiguous(), cp_group)
    reorder = build_zigzag_allgather_cp_key_reorder(rows, cp_size, hidden_states.device)
    return gathered.index_select(0, reorder)


def _project_simplified_q_index_tile(
    hidden_states: torch.Tensor,
    q_start: int,
    q_end: int,
    linear_q_weight: torch.Tensor,
    index_head_dim: int,
    index_rotary_dim: int,
    rotary_pos_emb,
    rotary_interleaved: bool,
    use_indexer_rope: bool,
    simplified_input_norm=None,
    pos_offset: Optional[int] = None,
) -> torch.Tensor:
    hidden_tile = _apply_simplified_input_norm_tile(
        hidden_states[q_start:q_end], simplified_input_norm
    )
    q_index = _linear(hidden_tile, linear_q_weight).reshape(
        q_end - q_start, hidden_states.size(1), 1, index_head_dim
    )
    if use_indexer_rope:
        start = q_start if pos_offset is None else pos_offset
        positions = torch.arange(
            start, start + (q_end - q_start), device=q_index.device, dtype=torch.long
        )
        q_index = _apply_rope_at_positions(
            q_index, positions, index_head_dim, index_rotary_dim, rotary_pos_emb, rotary_interleaved
        )
    return q_index


def _project_simplified_k_index_block(
    hidden_states: torch.Tensor,
    k_start: int,
    k_end: int,
    linear_k_weight: torch.Tensor,
    index_head_dim: int,
    index_rotary_dim: int,
    rotary_pos_emb,
    rotary_interleaved: bool,
    use_indexer_rope: bool,
    simplified_input_norm=None,
    pos_offset: Optional[int] = None,
) -> torch.Tensor:
    hidden_block = _apply_simplified_input_norm_tile(
        hidden_states[k_start:k_end], simplified_input_norm
    )
    k_index = _linear(hidden_block, linear_k_weight).reshape(
        k_end - k_start, hidden_states.size(1), 1, index_head_dim
    )
    if use_indexer_rope:
        start = k_start if pos_offset is None else pos_offset
        positions = torch.arange(
            start, start + (k_end - k_start), device=k_index.device, dtype=torch.long
        )
        k_index = _apply_rope_at_positions(
            k_index, positions, index_head_dim, index_rotary_dim, rotary_pos_emb, rotary_interleaved
        )
    return k_index


def _simplified_index_scores_block(
    q_index: torch.Tensor, key_block: torch.Tensor, score_scale: float, q_start: int, k_start: int
) -> torch.Tensor:
    scores = triton_simplified_index_scores_block(q_index, key_block, score_scale, q_start, k_start)
    if scores is not None:
        return scores
    scores = (
        torch.einsum("qbd,kbd->bqk", q_index[:, :, 0, :].float(), key_block[:, :, 0, :].float())
        * score_scale
    )
    return _mask_dense_causal_scores(
        scores, q_start, q_start + q_index.size(0), k_start, k_start + key_block.size(0)
    )


def _gather_simplified_selected_key(key: torch.Tensor, topk_indices: torch.Tensor) -> torch.Tensor:
    key_by_batch = key[:, :, 0, :].permute(1, 0, 2)
    batch_size, query_length, topk = topk_indices.shape
    gather_index = topk_indices[..., None].expand(batch_size, query_length, topk, key.size(-1))
    return torch.gather(
        key_by_batch[:, None, :, :].expand(batch_size, query_length, key.size(0), key.size(-1)),
        2,
        gather_index,
    )


def _simplified_selected_index_scores(
    q_index: torch.Tensor,
    key: torch.Tensor,
    topk_indices: torch.Tensor,
    score_scale: float,
    q_start: int,
) -> torch.Tensor:
    scores = triton_simplified_selected_index_scores(
        q_index, key, topk_indices, score_scale, q_start
    )
    if scores is not None:
        return scores
    q = q_index[:, :, 0, :].permute(1, 0, 2).float()
    batch_size, query_len, topk_width = topk_indices.shape
    out = q_index.new_empty(topk_indices.shape, dtype=torch.float32)
    q_chunk_size = max(1, 1024 // max(batch_size, 1))
    support_chunk_size = min(_SIMPLIFIED_LEARNED_K_SUPPORT_CHUNK_SIZE, max(topk_width, 1))
    for q_off in range(0, query_len, q_chunk_size):
        q_lim = min(q_off + q_chunk_size, query_len)
        q_chunk = q[:, q_off:q_lim, :]
        for s_off in range(0, topk_width, support_chunk_size):
            s_lim = min(s_off + support_chunk_size, topk_width)
            idx_chunk = topk_indices[:, q_off:q_lim, s_off:s_lim]
            selected_key = _gather_simplified_selected_key(key, idx_chunk)
            chunk_scores = (
                torch.einsum("bqd,bqkd->bqk", q_chunk, selected_key.float()) * score_scale
            )
            invalid = _selected_causal_invalid_mask(idx_chunk, q_start + q_off)
            out[:, q_off:q_lim, s_off:s_lim] = chunk_scores.masked_fill(invalid, float("-inf"))
    return out


def _simplified_selected_index_scores_backward(
    key: torch.Tensor,
    topk_indices: torch.Tensor,
    grad_scores: torch.Tensor,
    score_scale: float,
    q_start: int,
) -> torch.Tensor:
    grad_q = triton_simplified_selected_index_scores_backward(
        key, topk_indices, grad_scores, score_scale, q_start
    )
    if grad_q is not None:
        return grad_q
    invalid = _selected_causal_invalid_mask(topk_indices, q_start)
    grad_scores = grad_scores.float().masked_fill(invalid, 0.0)
    selected_key = _gather_simplified_selected_key(key, topk_indices)
    grad_q = torch.einsum("bqk,bqkd->bqd", grad_scores, selected_key.float())
    return (grad_q * score_scale).permute(1, 0, 2).unsqueeze(2).contiguous()


def _simplified_selected_index_scores_backward_qk(
    q_index: torch.Tensor,
    selected_k_index: torch.Tensor,
    topk_indices: torch.Tensor,
    grad_scores: torch.Tensor,
    score_scale: float,
    q_start: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    triton_grads = triton_simplified_selected_index_scores_backward_qk(
        q_index, selected_k_index, topk_indices, grad_scores, score_scale, q_start
    )
    if triton_grads is not None:
        return triton_grads
    invalid = _selected_causal_invalid_mask(topk_indices, q_start)
    grad_scores = grad_scores.float().masked_fill(invalid, 0.0)
    q = q_index[:, :, 0, :].permute(1, 0, 2).float()
    selected_k = selected_k_index.float()
    grad_q = torch.einsum("bqk,bqkd->bqd", grad_scores, selected_k) * score_scale
    grad_selected_k = grad_scores.unsqueeze(-1) * q.unsqueeze(2) * score_scale
    return grad_q.permute(1, 0, 2).unsqueeze(2).contiguous(), grad_selected_k.contiguous()


def _accumulate_simplified_learned_k_sequence_grad(
    grad_selected_k: torch.Tensor,
    topk_indices: torch.Tensor,
    grad_k_linear_sequence: torch.Tensor,
    index_head_dim: int,
    index_rotary_dim: int,
    rotary_pos_emb,
    rotary_interleaved: bool,
    use_indexer_rope: bool,
) -> None:
    """Accumulate selected learned-K gradients into an FP32 sequence scratch."""
    grad_k_linear = _backward_indexer_transform(
        grad_selected_k,
        topk_indices,
        index_head_dim,
        index_rotary_dim,
        rotary_pos_emb,
        rotary_interleaved,
        use_indexer_rope,
        False,
    )
    scattered = triton_scatter_selected_grad_to_sequence(
        grad_k_linear, topk_indices, grad_k_linear_sequence.size(0)
    )
    if scattered is not None:
        grad_k_linear_sequence.add_(scattered)
        return

    for batch_idx in range(topk_indices.size(0)):
        grad_k_linear_sequence[:, batch_idx, :].index_add_(
            0,
            topk_indices[batch_idx].reshape(-1),
            grad_k_linear[batch_idx].reshape(-1, index_head_dim).float(),
        )


def _accumulate_simplified_learned_k_wgrad(
    grad_k_linear_sequence: torch.Tensor,
    hidden_states: torch.Tensor,
    grad_linear_k_weight: torch.Tensor,
    simplified_input_norm=None,
    norm_stats: Optional[torch.Tensor] = None,
    row_chunk_size: int = 8192,
    reuse_norm_stats_in_fallback: bool = False,
) -> None:
    """Accumulate learned-K WGRAD from an FP32 sequence-gradient scratch."""
    grad_k_linear = grad_k_linear_sequence.to(dtype=hidden_states.dtype)

    if simplified_input_norm is None:
        _accumulate_linear_weight_grad(grad_linear_k_weight, grad_k_linear, hidden_states)
        return
    if norm_stats is not None:
        sequence_length, batch_size, _ = grad_k_linear.shape
        grad_by_batch = grad_k_linear.permute(1, 0, 2).unsqueeze(2)
        sequence_indices = torch.arange(
            sequence_length, device=hidden_states.device, dtype=torch.long
        ).view(1, sequence_length, 1)
        sequence_indices = sequence_indices.expand(batch_size, -1, -1)
        if triton_simplified_gathered_linear_wgrad(
            grad_by_batch,
            hidden_states,
            sequence_indices,
            simplified_input_norm.weight,
            simplified_input_norm.bias,
            norm_stats,
            simplified_input_norm.normalization,
            simplified_input_norm.zero_centered_gamma,
            grad_linear_k_weight,
        ):
            return

    for row_start in range(0, hidden_states.size(0), row_chunk_size):
        row_end = min(row_start + row_chunk_size, hidden_states.size(0))
        input_chunk = _apply_simplified_input_norm_tile(
            hidden_states[row_start:row_end],
            simplified_input_norm,
            (
                norm_stats[row_start:row_end]
                if reuse_norm_stats_in_fallback and norm_stats is not None
                else None
            ),
        )
        _accumulate_linear_weight_grad(
            grad_linear_k_weight, grad_k_linear[row_start:row_end], input_chunk
        )


def _accumulate_valid_learned_k_wgrad(
    local_grad_k_linear: torch.Tensor,
    hidden_states: torch.Tensor,
    grad_linear_k_weight: torch.Tensor,
    simplified_input_norm,
    norm_stats: Optional[torch.Tensor],
    valid_limit: int,
    key_len: int,
    cp_group,
) -> None:
    """Accumulate learned-K WGRAD over non-padding positions only."""
    if valid_limit >= key_len:
        _accumulate_simplified_learned_k_wgrad(
            local_grad_k_linear,
            hidden_states,
            grad_linear_k_weight,
            simplified_input_norm,
            norm_stats,
        )
        return
    for seg_start, seg_end, seg_global in _query_segments(hidden_states.size(0), cp_group):
        valid_in_seg = _valid_rows_in_tile(seg_global, seg_end - seg_start, valid_limit)
        if valid_in_seg <= 0:
            continue
        seg_slice = slice(seg_start, seg_start + valid_in_seg)
        _accumulate_simplified_learned_k_wgrad(
            local_grad_k_linear[seg_slice],
            hidden_states[seg_slice],
            grad_linear_k_weight,
            simplified_input_norm,
            None if norm_stats is None else norm_stats[seg_slice],
        )


def _simplified_topk_index_tile(
    hidden_states: torch.Tensor,
    key: torch.Tensor,
    q_start: int,
    q_end: int,
    linear_q_weight: torch.Tensor,
    index_topk: int,
    index_head_dim: int,
    index_rotary_dim: int,
    rotary_pos_emb,
    rotary_interleaved: bool,
    use_indexer_rope: bool,
    score_scale: float,
    key_chunk_size: int,
    simplified_input_norm=None,
    linear_k_weight: Optional[torch.Tensor] = None,
    full_k_index: Optional[torch.Tensor] = None,
    global_q_start: Optional[int] = None,
    need_scores: bool = True,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    gq_start = q_start if global_q_start is None else global_q_start
    gq_end = gq_start + (q_end - q_start)
    q_index = _project_simplified_q_index_tile(
        hidden_states,
        q_start,
        q_end,
        linear_q_weight,
        index_head_dim,
        index_rotary_dim,
        rotary_pos_emb,
        rotary_interleaved,
        use_indexer_rope,
        simplified_input_norm,
        pos_offset=gq_start,
    )
    causal_key_limit = min(gq_end, key.size(0))
    topk = min(index_topk, causal_key_limit)
    if is_batch_invariant_mode_enabled():
        from .dsa_gqa_batch_invariant import route_training_tile, training_support

        if full_k_index is None:
            raise RuntimeError("Batch-invariant DSA routing requires the projected indexer K.")
        positions = torch.arange(gq_start, gq_end, device=q_index.device)
        canonical = route_training_tile(q_index, full_k_index, positions, index_topk)
        indices = training_support(canonical, positions, topk)
        if not need_scores:
            return None, indices, q_index
        # Selection reads unscaled scores, as generation does; the loss takes scaled ones.
        scores = _simplified_selected_index_scores(
            q_index, full_k_index, indices, score_scale, gq_start
        )
        return scores, indices, q_index
    running_scores = None
    running_indices = None
    for k_start in range(0, causal_key_limit, key_chunk_size):
        k_end = min(k_start + key_chunk_size, causal_key_limit)
        if linear_k_weight is None:
            key_block = key[k_start:k_end]
        elif full_k_index is not None:
            key_block = full_k_index[k_start:k_end]
        else:
            key_block = _project_simplified_k_index_block(
                hidden_states,
                k_start,
                k_end,
                linear_k_weight,
                index_head_dim,
                index_rotary_dim,
                rotary_pos_emb,
                rotary_interleaved,
                use_indexer_rope,
                simplified_input_norm,
            )
        block_topk = min(topk, k_end - k_start)
        # Score the block, then select. _plan_execution sized the block so this tile fits the
        # score budget, so there is nothing left for a fused select-while-scoring kernel to
        # avoid: the key dimension is already streamed, by this loop.
        block_scores = _simplified_index_scores_block(
            q_index, key_block, score_scale, gq_start, k_start
        )
        block_scores, block_indices = block_scores.topk(block_topk, dim=-1)
        block_indices = block_indices + k_start
        running_scores, running_indices = _merge_topk(
            running_scores, running_indices, block_scores, block_indices, topk
        )
    running_scores, running_indices = _sort_topk_support_by_position(
        running_scores, running_indices
    )
    return running_scores, running_indices, q_index


def _simplified_sparse_forward_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    hidden_states: torch.Tensor,
    linear_q_weight: torch.Tensor,
    index_topk: int,
    index_head_dim: int,
    index_rotary_dim: int,
    rotary_pos_emb,
    use_indexer_rope: bool,
    attention_softmax_scale: float,
    indexer_score_scale: float,
    loss_coeff: float,
    query_chunk_size: int,
    key_chunk_size: int,
    pg_collection: ProcessGroupCollection,
    rotary_interleaved: bool,
    simplified_input_norm=None,
    routing_topk_cache: Optional[list] = None,
    selected_scores_cache: Optional[list] = None,
    linear_k_weight: Optional[torch.Tensor] = None,
    full_k_index: Optional[torch.Tensor] = None,
    cp_group=None,
    valid_query_len: Optional[int] = None,
    loss_denominator: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sq, batch_size, num_query_heads, _ = query.shape
    output = value.new_empty((sq, batch_size, num_query_heads, value.size(-1)))
    indexer_loss = query.new_zeros((), dtype=torch.float32)
    total_positions = batch_size * sq if loss_denominator is None else loss_denominator
    valid_limit = key.size(0) if valid_query_len is None else valid_query_len
    for q_start, q_end, global_q_start in _iter_query_tiles(sq, query_chunk_size, cp_group):
        global_q_end = global_q_start + (q_end - q_start)
        valid_in_tile = _valid_rows_in_tile(global_q_start, q_end - q_start, valid_limit)
        need_scores = loss_coeff > 0 and (selected_scores_cache is not None or valid_in_tile > 0)
        routing_scores, topk_indices, q_index = _simplified_topk_index_tile(
            hidden_states,
            key,
            q_start,
            q_end,
            linear_q_weight,
            index_topk,
            index_head_dim,
            index_rotary_dim,
            rotary_pos_emb,
            rotary_interleaved,
            use_indexer_rope,
            indexer_score_scale,
            key_chunk_size,
            simplified_input_norm,
            linear_k_weight=linear_k_weight,
            full_k_index=full_k_index,
            global_q_start=global_q_start,
            need_scores=need_scores,
        )
        if routing_topk_cache is not None:
            routing_topk_cache.append(topk_indices)
        query_tile = query[q_start:q_end]
        if is_batch_invariant_mode_enabled():
            from .dsa_gqa_batch_invariant import attend_training_tile, canonical_from_support

            positions = torch.arange(global_q_start, global_q_end, device=query.device)
            output[q_start:q_end] = attend_training_tile(
                query_tile,
                key,
                value,
                canonical_from_support(topk_indices, positions, index_topk),
                positions,
                attention_softmax_scale,
            )
        else:
            output[q_start:q_end] = _sparse_attention_tile(
                query_tile, key, value, topk_indices, attention_softmax_scale, global_q_start
            )
        if need_scores:
            # FP32 for the KL below.
            selected_scores = routing_scores.float()
            if selected_scores_cache is not None:
                selected_scores_cache.append(selected_scores)
            if valid_in_tile > 0:
                indexer_loss = indexer_loss + _indexer_loss_tile(
                    selected_scores[:, :valid_in_tile],
                    query_tile[:valid_in_tile],
                    key,
                    topk_indices[:, :valid_in_tile],
                    attention_softmax_scale,
                    loss_coeff,
                    total_positions,
                    global_q_start,
                    pg_collection,
                )
    return output.reshape(sq, batch_size, num_query_heads * value.size(-1)), indexer_loss


class DSASimplifiedMinMemoryGQAFn(torch.autograd.Function):
    """Min-memory sparse attention with a one-head simplified Q/K router."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        hidden_states: torch.Tensor,
        linear_q_weight: torch.Tensor,
        linear_k_weight: torch.Tensor,
        index_topk: int,
        index_head_dim: int,
        index_rotary_dim: int,
        rotary_pos_emb,
        use_indexer_rope: bool,
        attention_softmax_scale: float,
        indexer_score_scale: float,
        loss_coeff: float,
        query_chunk_size: int,
        key_chunk_size: int,
        pg_collection: ProcessGroupCollection,
        rotary_interleaved: bool,
        simplified_input_norm=None,
        cache_routing: bool = False,
        cache_selected_scores: bool = False,
        cache_indexer_k: bool = False,
        use_triton: bool = True,
        sequence_parallel: bool = False,
        gathered_hidden_states: Optional[torch.Tensor] = None,
        cp_group=None,
        valid_query_len: Optional[int] = None,
        loss_denominator: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the sparse forward, streaming index scores so the full score matrix is never held."""
        key_chunk_size = _plan_execution(
            query.size(1), query.size(0), key.size(0), use_triton, key_chunk_override=key_chunk_size
        ).routing_key_chunk
        active_cp_group = _active_cp_group(
            pg_collection, query.size(0), key.size(0), cp_group=cp_group
        )
        routing_topk_cache = [] if cache_routing else None
        selected_scores_cache = [] if cache_selected_scores else None
        with _triton_dispatch_enabled(use_triton):
            with torch.no_grad():
                full_hidden_states = (
                    gathered_hidden_states
                    if gathered_hidden_states is not None
                    else _gather_sequence_parallel_hidden_states(
                        hidden_states, pg_collection, sequence_parallel
                    )
                )
                # Project the indexer K once for the whole sequence. Routing would otherwise
                # reproject the causal prefix inside every query tile: at sequence 131072 with a
                # query chunk of 8192 that is sixteen prefixes totalling 8.5 sequences of work,
                # for keys whose values do not depend on the tile. cache_indexer_k decides only
                # whether this survives into the backward pass, below; the forward projects once
                # either way.
                full_k_index = _build_full_indexer_k(
                    full_hidden_states,
                    linear_k_weight,
                    index_head_dim,
                    index_rotary_dim,
                    rotary_pos_emb,
                    rotary_interleaved,
                    use_indexer_rope,
                    simplified_input_norm,
                    cp_group=active_cp_group,
                )
                output, indexer_loss = _simplified_sparse_forward_impl(
                    query,
                    key,
                    value,
                    full_hidden_states,
                    linear_q_weight,
                    index_topk,
                    index_head_dim,
                    index_rotary_dim,
                    rotary_pos_emb,
                    use_indexer_rope,
                    attention_softmax_scale,
                    indexer_score_scale,
                    loss_coeff,
                    query_chunk_size,
                    key_chunk_size,
                    pg_collection,
                    rotary_interleaved,
                    simplified_input_norm,
                    routing_topk_cache=routing_topk_cache,
                    selected_scores_cache=selected_scores_cache,
                    linear_k_weight=linear_k_weight,
                    full_k_index=full_k_index,
                    cp_group=active_cp_group,
                    valid_query_len=valid_query_len,
                    loss_denominator=loss_denominator,
                )

        # Retaining it costs seq * batch * index_head_dim for the whole span between this
        # layer's forward and its backward; recomputing it costs one projection there.
        cached_k = full_k_index if cache_indexer_k else key.new_empty((0,))
        # Save the SP-sharded hidden_states when sequence_parallel is enabled so we keep
        # 1/TP activation memory across the forward/backward boundary.
        ctx.save_for_backward(
            query, key, value, hidden_states, linear_q_weight, linear_k_weight, cached_k
        )
        ctx.index_topk = index_topk
        ctx.index_head_dim = index_head_dim
        ctx.index_rotary_dim = index_rotary_dim
        ctx.rotary_pos_emb = rotary_pos_emb
        ctx.use_indexer_rope = use_indexer_rope
        ctx.attention_softmax_scale = attention_softmax_scale
        ctx.indexer_score_scale = indexer_score_scale
        ctx.loss_coeff = loss_coeff
        ctx.query_chunk_size = query_chunk_size
        ctx.key_chunk_size = key_chunk_size
        ctx.pg_collection = pg_collection
        ctx.cp_group = cp_group
        ctx.valid_query_len = valid_query_len
        ctx.loss_denominator = loss_denominator
        ctx.rotary_interleaved = rotary_interleaved
        ctx.simplified_input_norm = simplified_input_norm
        ctx.routing_topk_cache = (
            tuple(routing_topk_cache) if routing_topk_cache is not None else None
        )
        ctx.selected_scores_cache = (
            tuple(selected_scores_cache) if selected_scores_cache is not None else None
        )
        ctx.use_triton = use_triton
        ctx.sequence_parallel = sequence_parallel
        return output, indexer_loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor, grad_indexer_loss: torch.Tensor):
        """Recompute the tiles the forward streamed, and accumulate their gradients."""
        query, key, value, hidden_states, linear_q_weight, linear_k_weight, cached_k = (
            ctx.saved_tensors
        )
        full_k_index = cached_k if cached_k.numel() > 0 else None
        sq, batch_size, num_query_heads, _ = query.shape
        cp_group = _active_cp_group(ctx.pg_collection, sq, key.size(0), cp_group=ctx.cp_group)
        valid_limit = key.size(0) if ctx.valid_query_len is None else ctx.valid_query_len
        loss_denom = batch_size * sq if ctx.loss_denominator is None else ctx.loss_denominator
        grad_output = grad_output.reshape(sq, batch_size, num_query_heads, value.size(-1))
        grad_query = _grad_accumulator(query) if ctx.needs_input_grad[0] else None
        grad_key = _grad_accumulator(key) if ctx.needs_input_grad[1] else None
        grad_value = _grad_accumulator(value) if ctx.needs_input_grad[2] else None
        grad_linear_q_weight = (
            _grad_accumulator(linear_q_weight) if ctx.needs_input_grad[4] else None
        )
        grad_linear_k_weight = (
            _grad_accumulator(linear_k_weight) if ctx.needs_input_grad[5] else None
        )
        compute_loss_grad = (
            grad_indexer_loss is not None
            and ctx.loss_coeff > 0
            and (grad_linear_q_weight is not None or grad_linear_k_weight is not None)
        )
        # Skip the SP activation gather (and indexer K rebuild) when sparse indexer loss is off
        # and routing is cached, since attention backward only reads Q, K, V and topk_indices.
        if compute_loss_grad or ctx.routing_topk_cache is None:
            with torch.no_grad():
                hidden_states = _gather_sequence_parallel_hidden_states(
                    hidden_states, ctx.pg_collection, ctx.sequence_parallel
                )
            if full_k_index is None:
                # Not retained from the forward, so project it once here for the same reason the
                # forward does: the tile loop below would otherwise reproject the causal prefix per
                # tile. This is the recompute the empty cached_k asked for, done once rather than
                # once per tile, and it is released when this backward returns.
                with torch.no_grad():
                    full_k_index = _build_full_indexer_k(
                        hidden_states,
                        linear_k_weight,
                        ctx.index_head_dim,
                        ctx.index_rotary_dim,
                        ctx.rotary_pos_emb,
                        ctx.rotary_interleaved,
                        ctx.use_indexer_rope,
                        ctx.simplified_input_norm,
                        cp_group=cp_group,
                    )
        grad_k_linear_sequence = (
            torch.zeros(
                (key.size(0), batch_size, ctx.index_head_dim),
                device=query.device,
                dtype=torch.float32,
            )
            if compute_loss_grad and grad_linear_k_weight is not None
            else None
        )
        needs_query_grad, needs_key_grad, needs_value_grad = ctx.needs_input_grad[:3]
        if any((needs_query_grad, needs_key_grad, needs_value_grad)) and not all(
            (needs_query_grad, needs_key_grad, needs_value_grad)
        ):
            raise RuntimeError(
                "min-memory DSA sparse attention needs gradients for all of query, key and "
                f"value or none, got query={needs_query_grad}, key={needs_key_grad}, "
                f"value={needs_value_grad}. Partial Q/K/V gradients are not supported."
            )
        use_triton_attention_backward = needs_query_grad and needs_key_grad and needs_value_grad
        grad_key_accum = None
        grad_value_accum = None

        with _triton_dispatch_enabled(ctx.use_triton):
            learned_k_norm_stats = None
            if (
                compute_loss_grad
                and grad_linear_k_weight is not None
                and ctx.simplified_input_norm is not None
            ):
                learned_k_norm_stats = triton_simplified_input_norm_stats(
                    hidden_states,
                    ctx.simplified_input_norm.eps,
                    ctx.simplified_input_norm.normalization,
                )
            for chunk_idx, (q_start, q_end, global_q_start) in enumerate(
                _iter_query_tiles(sq, ctx.query_chunk_size, cp_group)
            ):
                global_q_end = global_q_start + (q_end - q_start)
                q_index = None
                routing_scores = None
                if ctx.routing_topk_cache is not None:
                    # Only the indices were cached, so the scores still have to be rebuilt below.
                    topk_indices = ctx.routing_topk_cache[chunk_idx]
                else:
                    with torch.no_grad():
                        routing_scores, topk_indices, q_index = _simplified_topk_index_tile(
                            hidden_states,
                            key,
                            q_start,
                            q_end,
                            linear_q_weight,
                            ctx.index_topk,
                            ctx.index_head_dim,
                            ctx.index_rotary_dim,
                            ctx.rotary_pos_emb,
                            ctx.rotary_interleaved,
                            ctx.use_indexer_rope,
                            ctx.indexer_score_scale,
                            ctx.key_chunk_size,
                            ctx.simplified_input_norm,
                            linear_k_weight=linear_k_weight,
                            full_k_index=full_k_index,
                            global_q_start=global_q_start,
                            need_scores=False,
                        )

                triton_attention_done = False
                if use_triton_attention_backward:
                    query_tile = query[q_start:q_end]
                    grad_output_tile = grad_output[q_start:q_end]
                    grad_query_tile = grad_query[q_start:q_end]
                    if grad_key_accum is None and triton_sparse_attention_backward_supported(
                        query_tile, key, value, topk_indices, grad_output_tile, grad_query_tile
                    ):
                        grad_key_accum = torch.zeros(
                            key.shape, device=key.device, dtype=torch.float32
                        )
                        grad_value_accum = torch.zeros(
                            value.shape, device=value.device, dtype=torch.float32
                        )
                    if grad_key_accum is not None and grad_value_accum is not None:
                        attention_path = triton_sparse_attention_backward_path(
                            query_tile, key, value, topk_indices
                        )
                        triton_attention_done = triton_sparse_attention_backward_accumulate(
                            query_tile,
                            key,
                            value,
                            topk_indices,
                            grad_output_tile,
                            grad_query_tile,
                            grad_key_accum,
                            grad_value_accum,
                            ctx.attention_softmax_scale,
                            global_q_start,
                        )

                if not triton_attention_done:
                    attention_inputs = []
                    query_tile = (
                        query[q_start:q_end].detach().requires_grad_(ctx.needs_input_grad[0])
                    )
                    key_leaf = key.detach().requires_grad_(ctx.needs_input_grad[1])
                    value_leaf = value.detach().requires_grad_(ctx.needs_input_grad[2])
                    if ctx.needs_input_grad[0]:
                        attention_inputs.append(query_tile)
                    if ctx.needs_input_grad[1]:
                        attention_inputs.append(key_leaf)
                    if ctx.needs_input_grad[2]:
                        attention_inputs.append(value_leaf)
                    if attention_inputs:
                        with torch.enable_grad():
                            output_tile = _sparse_attention_tile(
                                query_tile,
                                key_leaf,
                                value_leaf,
                                topk_indices,
                                ctx.attention_softmax_scale,
                                global_q_start,
                            )
                        attention_grads = torch.autograd.grad(
                            output_tile,
                            attention_inputs,
                            grad_outputs=grad_output[q_start:q_end],
                            retain_graph=False,
                            allow_unused=True,
                        )
                        grad_iter = iter(attention_grads)
                        if ctx.needs_input_grad[0]:
                            grad = next(grad_iter)
                            if grad is not None:
                                grad_query[q_start:q_end] = grad
                        if ctx.needs_input_grad[1]:
                            grad = next(grad_iter)
                            if grad is not None:
                                grad_key.add_(grad)
                        if ctx.needs_input_grad[2]:
                            grad = next(grad_iter)
                            if grad is not None:
                                grad_value.add_(grad)

                valid_in_tile = _valid_rows_in_tile(global_q_start, q_end - q_start, valid_limit)
                if compute_loss_grad and valid_in_tile > 0:
                    loss_q_end = q_start + valid_in_tile
                    loss_global_q_end = global_q_start + valid_in_tile
                    topk_loss = topk_indices[:, :valid_in_tile]
                    with torch.no_grad():
                        if q_index is None:
                            q_index_loss = _project_simplified_q_index_tile(
                                hidden_states,
                                q_start,
                                loss_q_end,
                                linear_q_weight,
                                ctx.index_head_dim,
                                ctx.index_rotary_dim,
                                ctx.rotary_pos_emb,
                                ctx.rotary_interleaved,
                                ctx.use_indexer_rope,
                                ctx.simplified_input_norm,
                                pos_offset=global_q_start,
                            )
                        else:
                            q_index_loss = q_index[:valid_in_tile]
                        # Projected once above, whether it came from ctx or was rebuilt here.
                        selected_score_k_index = full_k_index
                        if ctx.selected_scores_cache is not None:
                            selected_scores = ctx.selected_scores_cache[chunk_idx][
                                :, :valid_in_tile
                            ]
                        elif routing_scores is not None:
                            # Routing just scored these keys; reuse rather than score them again.
                            selected_scores = routing_scores[:, :valid_in_tile].float()
                        else:
                            selected_scores = query.new_empty(topk_loss.shape, dtype=torch.float32)
                            support_chunk_size = min(
                                _SIMPLIFIED_LEARNED_K_SUPPORT_CHUNK_SIZE, topk_loss.size(-1)
                            )
                            for support_start in range(0, topk_loss.size(-1), support_chunk_size):
                                support_end = min(
                                    support_start + support_chunk_size, topk_loss.size(-1)
                                )
                                support_slice = slice(support_start, support_end)
                                selected_scores[:, :, support_slice] = (
                                    _simplified_selected_index_scores(
                                        q_index_loss,
                                        selected_score_k_index,
                                        topk_loss[:, :, support_slice].contiguous(),
                                        ctx.indexer_score_scale,
                                        global_q_start,
                                    )
                                )
                        teacher = _teacher_scores_tile(
                            query[q_start:loss_q_end].detach(),
                            key.detach(),
                            topk_loss,
                            ctx.attention_softmax_scale,
                            global_q_start,
                            ctx.pg_collection,
                        )
                        scale = grad_indexer_loss * (ctx.loss_coeff / loss_denom)
                        grad_scores = triton_indexer_loss_grad(selected_scores, teacher, scale)
                        if grad_scores is None:
                            student = torch.nn.functional.softmax(
                                selected_scores, dim=-1, dtype=torch.float32
                            )
                            alpha = teacher * student / (student + 1.0e-10)
                            grad_scores = (
                                student * alpha.sum(dim=-1, keepdim=True) - alpha
                            ) * scale
                    grad_q_index = torch.zeros_like(q_index_loss, dtype=torch.float32)
                    # Bound the FP32 selected-K gradient scratch independently of
                    # top-k. This also keeps learned-K WGRAD memory stable as top-k
                    # is swept during adaptation experiments.
                    support_chunk_size = min(
                        _SIMPLIFIED_LEARNED_K_SUPPORT_CHUNK_SIZE, topk_loss.size(-1)
                    )
                    for support_start in range(0, topk_loss.size(-1), support_chunk_size):
                        support_end = min(support_start + support_chunk_size, topk_loss.size(-1))
                        support_slice = slice(support_start, support_end)
                        selected_k_chunk = _gather_selected_indexer_k(
                            selected_score_k_index[:, :, 0, :], topk_loss[:, :, support_slice]
                        )
                        grad_q_chunk, grad_selected_k_chunk = (
                            _simplified_selected_index_scores_backward_qk(
                                q_index_loss,
                                selected_k_chunk,
                                topk_loss[:, :, support_slice],
                                grad_scores[:, :, support_slice],
                                ctx.indexer_score_scale,
                                global_q_start,
                            )
                        )
                        grad_q_index.add_(grad_q_chunk)
                        if grad_k_linear_sequence is not None:
                            _accumulate_simplified_learned_k_sequence_grad(
                                grad_selected_k_chunk,
                                topk_loss[:, :, support_slice],
                                grad_k_linear_sequence,
                                ctx.index_head_dim,
                                ctx.index_rotary_dim,
                                ctx.rotary_pos_emb,
                                ctx.rotary_interleaved,
                                ctx.use_indexer_rope,
                            )
                    positions = torch.arange(
                        global_q_start, loss_global_q_end, device=query.device, dtype=torch.long
                    )
                    grad_q_linear = _backward_indexer_transform(
                        grad_q_index,
                        positions,
                        ctx.index_head_dim,
                        ctx.index_rotary_dim,
                        ctx.rotary_pos_emb,
                        ctx.rotary_interleaved,
                        ctx.use_indexer_rope,
                        False,
                    ).reshape(valid_in_tile, batch_size, ctx.index_head_dim)
                    # Match BF16/FP16 linear backward: round the activation-gradient operand,
                    # then accumulate the WGRAD reduction in FP32.
                    grad_q_linear = grad_q_linear.to(dtype=hidden_states.dtype)
                    q_input_tile = _apply_simplified_input_norm_tile(
                        hidden_states[q_start:loss_q_end], ctx.simplified_input_norm
                    )
                    _accumulate_linear_weight_grad(
                        grad_linear_q_weight, grad_q_linear, q_input_tile
                    )

            if grad_k_linear_sequence is not None:
                local_grad_k_linear = _reduce_scatter_cp_grad_k(
                    grad_k_linear_sequence, sq, cp_group
                )
                _accumulate_valid_learned_k_wgrad(
                    local_grad_k_linear,
                    hidden_states,
                    grad_linear_k_weight,
                    ctx.simplified_input_norm,
                    learned_k_norm_stats,
                    valid_limit,
                    key.size(0),
                    cp_group,
                )

            if grad_key_accum is not None:
                grad_key.add_(grad_key_accum)
            if grad_value_accum is not None:
                grad_value.add_(grad_value_accum)
        return (
            grad_query,
            grad_key,
            grad_value,
            None,
            grad_linear_q_weight,
            grad_linear_k_weight,
        ) + (None,) * 22


def _simplified_dense_softmax_stats(
    q_index: torch.Tensor,
    query_tile: torch.Tensor,
    key: torch.Tensor,
    hidden_states: torch.Tensor,
    linear_k_weight: Optional[torch.Tensor],
    index_head_dim: int,
    index_rotary_dim: int,
    rotary_pos_emb,
    rotary_interleaved: bool,
    use_indexer_rope: bool,
    simplified_input_norm,
    teacher_softmax_scale: float,
    student_score_scale: float,
    q_start: int,
    key_chunk_size: int,
    full_k_index: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    teacher_max = None
    teacher_sum = None
    student_max = None
    student_sum = None
    k_limit = min(q_start + query_tile.size(0), key.size(0))
    for k_start in range(0, k_limit, key_chunk_size):
        k_end = min(k_start + key_chunk_size, k_limit)
        teacher_logits = _dense_teacher_logits_block(
            query_tile, key[k_start:k_end], teacher_softmax_scale, q_start, k_start
        )
        teacher_max, teacher_sum = _update_running_softmax_stats(
            teacher_logits, teacher_max, teacher_sum
        )
        student_key = (
            key[k_start:k_end]
            if linear_k_weight is None
            else (
                full_k_index[k_start:k_end]
                if full_k_index is not None
                else _project_simplified_k_index_block(
                    hidden_states,
                    k_start,
                    k_end,
                    linear_k_weight,
                    index_head_dim,
                    index_rotary_dim,
                    rotary_pos_emb,
                    rotary_interleaved,
                    use_indexer_rope,
                    simplified_input_norm,
                )
            )
        )
        student_logits = _simplified_index_scores_block(
            q_index, student_key, student_score_scale, q_start, k_start
        )
        student_max, student_sum = _update_running_softmax_stats(
            student_logits, student_max, student_sum
        )
    assert teacher_max is not None and teacher_sum is not None
    assert student_max is not None and student_sum is not None
    return teacher_max, teacher_sum, student_max, student_sum


def _simplified_dense_indexer_kl_loss_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    hidden_states: torch.Tensor,
    linear_q_weight: torch.Tensor,
    linear_k_weight: Optional[torch.Tensor],
    index_head_dim: int,
    index_rotary_dim: int,
    rotary_pos_emb,
    use_indexer_rope: bool,
    teacher_softmax_scale: float,
    student_score_scale: float,
    loss_coeff: float,
    query_chunk_size: int,
    key_chunk_size: int,
    pg_collection: ProcessGroupCollection,
    rotary_interleaved: bool,
    simplified_input_norm,
    cp_group=None,
    valid_query_len: Optional[int] = None,
    loss_denominator: Optional[int] = None,
) -> torch.Tensor:
    total_kl = query.new_zeros((), dtype=torch.float32)
    total_positions = (
        query.size(0) * query.size(1) if loss_denominator is None else loss_denominator
    )
    valid_limit = key.size(0) if valid_query_len is None else valid_query_len
    full_k_index = (
        None
        if linear_k_weight is None
        else _build_full_indexer_k(
            hidden_states,
            linear_k_weight,
            index_head_dim,
            index_rotary_dim,
            rotary_pos_emb,
            rotary_interleaved,
            use_indexer_rope,
            simplified_input_norm,
            cp_group=cp_group,
        )
    )
    for q_start, q_end, global_q_start in _iter_query_tiles(
        query.size(0), query_chunk_size, cp_group
    ):
        valid_in_tile = _valid_rows_in_tile(global_q_start, q_end - q_start, valid_limit)
        if valid_in_tile <= 0:
            continue
        q_end = q_start + valid_in_tile
        query_tile = query[q_start:q_end]
        k_limit = min(global_q_start + query_tile.size(0), key.size(0))
        q_index = _project_simplified_q_index_tile(
            hidden_states,
            q_start,
            q_end,
            linear_q_weight,
            index_head_dim,
            index_rotary_dim,
            rotary_pos_emb,
            rotary_interleaved,
            use_indexer_rope,
            simplified_input_norm,
            pos_offset=global_q_start,
        )
        teacher_max, teacher_sum, student_max, student_sum = _simplified_dense_softmax_stats(
            q_index,
            query_tile,
            key,
            hidden_states,
            linear_k_weight,
            index_head_dim,
            index_rotary_dim,
            rotary_pos_emb,
            rotary_interleaved,
            use_indexer_rope,
            simplified_input_norm,
            teacher_softmax_scale,
            student_score_scale,
            global_q_start,
            key_chunk_size,
            full_k_index=full_k_index,
        )
        teacher_norm = _dense_teacher_norm(
            query_tile,
            key,
            teacher_max,
            teacher_sum,
            teacher_softmax_scale,
            global_q_start,
            key_chunk_size,
            pg_collection,
        )
        for k_start in range(0, k_limit, key_chunk_size):
            k_end = min(k_start + key_chunk_size, k_limit)
            teacher = _dense_teacher_mass_block(
                query_tile,
                key[k_start:k_end],
                teacher_max,
                teacher_sum,
                teacher_softmax_scale,
                global_q_start,
                k_start,
                pg_collection,
            )
            teacher = teacher / teacher_norm.unsqueeze(-1)
            student_key = (
                key[k_start:k_end] if full_k_index is None else full_k_index[k_start:k_end]
            )
            student_logits = _simplified_index_scores_block(
                q_index, student_key, student_score_scale, global_q_start, k_start
            )
            student = torch.exp(student_logits - student_max.unsqueeze(-1)) / student_sum.unsqueeze(
                -1
            )
            total_kl = (
                total_kl
                + (teacher * (torch.log(teacher + 1.0e-10) - torch.log(student + 1.0e-10))).sum()
            )
    return total_kl / total_positions * loss_coeff


class DSASimplifiedDenseIndexerLossFn(torch.autograd.Function):
    """Tiled dense KL for the one-head simplified Q/K indexer."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        hidden_states: torch.Tensor,
        linear_q_weight: torch.Tensor,
        linear_k_weight: torch.Tensor,
        index_head_dim: int,
        index_rotary_dim: int,
        rotary_pos_emb,
        use_indexer_rope: bool,
        teacher_softmax_scale: float,
        student_score_scale: float,
        loss_coeff: float,
        query_chunk_size: int,
        key_chunk_size: int,
        pg_collection: ProcessGroupCollection,
        rotary_interleaved: bool,
        simplified_input_norm=None,
        use_triton: bool = True,
        sequence_parallel: bool = False,
        gathered_hidden_states: Optional[torch.Tensor] = None,
        cp_group=None,
        valid_query_len: Optional[int] = None,
        loss_denominator: Optional[int] = None,
    ) -> torch.Tensor:
        """Compute the dense indexer KL loss without materializing the full score matrix."""
        active_cp_group = _active_cp_group(
            pg_collection, query.size(0), key.size(0), cp_group=cp_group
        )
        with torch.no_grad(), _triton_dispatch_enabled(use_triton):
            full_hidden_states = (
                gathered_hidden_states
                if gathered_hidden_states is not None
                else _gather_sequence_parallel_hidden_states(
                    hidden_states, pg_collection, sequence_parallel
                )
            )
            loss = _simplified_dense_indexer_kl_loss_impl(
                query,
                key,
                full_hidden_states,
                linear_q_weight,
                linear_k_weight if linear_k_weight.numel() > 0 else None,
                index_head_dim,
                index_rotary_dim,
                rotary_pos_emb,
                use_indexer_rope,
                teacher_softmax_scale,
                student_score_scale,
                loss_coeff,
                query_chunk_size,
                key_chunk_size,
                pg_collection,
                rotary_interleaved,
                simplified_input_norm,
                cp_group=active_cp_group,
                valid_query_len=valid_query_len,
                loss_denominator=loss_denominator,
            )
        ctx.save_for_backward(query, key, hidden_states, linear_q_weight, linear_k_weight)
        ctx.index_head_dim = index_head_dim
        ctx.index_rotary_dim = index_rotary_dim
        ctx.rotary_pos_emb = rotary_pos_emb
        ctx.use_indexer_rope = use_indexer_rope
        ctx.teacher_softmax_scale = teacher_softmax_scale
        ctx.student_score_scale = student_score_scale
        ctx.loss_coeff = loss_coeff
        ctx.query_chunk_size = query_chunk_size
        ctx.key_chunk_size = key_chunk_size
        ctx.pg_collection = pg_collection
        ctx.cp_group = cp_group
        ctx.valid_query_len = valid_query_len
        ctx.loss_denominator = loss_denominator
        ctx.rotary_interleaved = rotary_interleaved
        ctx.simplified_input_norm = simplified_input_norm
        ctx.use_triton = use_triton
        ctx.sequence_parallel = sequence_parallel
        return loss

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        """Recompute the dense score tiles and accumulate the indexer's gradients."""
        query, key, hidden_states, linear_q_weight, linear_k_weight = ctx.saved_tensors
        grad_linear_q_weight = (
            _grad_accumulator(linear_q_weight) if ctx.needs_input_grad[3] else None
        )
        grad_linear_k_weight = (
            _grad_accumulator(linear_k_weight) if ctx.needs_input_grad[4] else None
        )
        if (
            grad_loss is None
            or ctx.loss_coeff <= 0
            or (grad_linear_q_weight is None and grad_linear_k_weight is None)
        ):
            return (None, None, None, grad_linear_q_weight, grad_linear_k_weight) + (None,) * 18
        with torch.no_grad():
            hidden_states = _gather_sequence_parallel_hidden_states(
                hidden_states, ctx.pg_collection, ctx.sequence_parallel
            )
        cp_group = _active_cp_group(
            ctx.pg_collection, query.size(0), key.size(0), cp_group=ctx.cp_group
        )
        valid_limit = key.size(0) if ctx.valid_query_len is None else ctx.valid_query_len
        grad_k_linear_sequence = (
            torch.zeros(
                (key.size(0), query.size(1), ctx.index_head_dim),
                device=query.device,
                dtype=torch.float32,
            )
            if grad_linear_k_weight is not None
            else None
        )
        total_positions = (
            query.size(0) * query.size(1) if ctx.loss_denominator is None else ctx.loss_denominator
        )
        loss_scale = grad_loss * (ctx.loss_coeff / total_positions)
        with _triton_dispatch_enabled(ctx.use_triton):
            with torch.no_grad():
                full_k_index = (
                    None
                    if linear_k_weight.numel() == 0
                    else _build_full_indexer_k(
                        hidden_states,
                        linear_k_weight,
                        ctx.index_head_dim,
                        ctx.index_rotary_dim,
                        ctx.rotary_pos_emb,
                        ctx.rotary_interleaved,
                        ctx.use_indexer_rope,
                        ctx.simplified_input_norm,
                        cp_group=cp_group,
                    )
                )
            learned_k_norm_stats = None
            if grad_k_linear_sequence is not None and ctx.simplified_input_norm is not None:
                learned_k_norm_stats = triton_simplified_input_norm_stats(
                    hidden_states,
                    ctx.simplified_input_norm.eps,
                    ctx.simplified_input_norm.normalization,
                )
            for q_start, q_end, global_q_start in _iter_query_tiles(
                query.size(0), ctx.query_chunk_size, cp_group
            ):
                valid_in_tile = _valid_rows_in_tile(global_q_start, q_end - q_start, valid_limit)
                if valid_in_tile <= 0:
                    continue
                q_end = q_start + valid_in_tile
                global_q_end = global_q_start + valid_in_tile
                k_limit = min(global_q_end, key.size(0))
                query_tile = query[q_start:q_end]
                with torch.no_grad():
                    q_index = _project_simplified_q_index_tile(
                        hidden_states,
                        q_start,
                        q_end,
                        linear_q_weight,
                        ctx.index_head_dim,
                        ctx.index_rotary_dim,
                        ctx.rotary_pos_emb,
                        ctx.rotary_interleaved,
                        ctx.use_indexer_rope,
                        ctx.simplified_input_norm,
                        pos_offset=global_q_start,
                    )
                    teacher_max, teacher_sum, student_max, student_sum = (
                        _simplified_dense_softmax_stats(
                            q_index,
                            query_tile,
                            key,
                            hidden_states,
                            linear_k_weight,
                            ctx.index_head_dim,
                            ctx.index_rotary_dim,
                            ctx.rotary_pos_emb,
                            ctx.rotary_interleaved,
                            ctx.use_indexer_rope,
                            ctx.simplified_input_norm,
                            ctx.teacher_softmax_scale,
                            ctx.student_score_scale,
                            global_q_start,
                            ctx.key_chunk_size,
                            full_k_index=full_k_index,
                        )
                    )
                    teacher_norm = _dense_teacher_norm(
                        query_tile,
                        key,
                        teacher_max,
                        teacher_sum,
                        ctx.teacher_softmax_scale,
                        global_q_start,
                        ctx.key_chunk_size,
                        ctx.pg_collection,
                    )
                    student_grad_norm = query_tile.new_zeros(
                        (query_tile.size(1), query_tile.size(0)), dtype=torch.float32
                    )
                    for k_start in range(0, k_limit, ctx.key_chunk_size):
                        k_end = min(k_start + ctx.key_chunk_size, k_limit)
                        teacher = _dense_teacher_mass_block(
                            query_tile,
                            key[k_start:k_end],
                            teacher_max,
                            teacher_sum,
                            ctx.teacher_softmax_scale,
                            global_q_start,
                            k_start,
                            ctx.pg_collection,
                        )
                        teacher = teacher / teacher_norm.unsqueeze(-1)
                        student_key = (
                            key[k_start:k_end]
                            if full_k_index is None
                            else full_k_index[k_start:k_end]
                        )
                        student_logits = _simplified_index_scores_block(
                            q_index, student_key, ctx.student_score_scale, global_q_start, k_start
                        )
                        student = torch.exp(
                            student_logits - student_max.unsqueeze(-1)
                        ) / student_sum.unsqueeze(-1)
                        student_grad_norm = student_grad_norm + (
                            teacher * student / (student + 1.0e-10)
                        ).sum(dim=-1)

                    grad_q_index = query_tile.new_zeros(
                        (q_end - q_start, query.size(1), 1, ctx.index_head_dim), dtype=torch.float32
                    )
                    for k_start in range(0, k_limit, ctx.key_chunk_size):
                        k_end = min(k_start + ctx.key_chunk_size, k_limit)
                        teacher = _dense_teacher_mass_block(
                            query_tile,
                            key[k_start:k_end],
                            teacher_max,
                            teacher_sum,
                            ctx.teacher_softmax_scale,
                            global_q_start,
                            k_start,
                            ctx.pg_collection,
                        )
                        teacher = teacher / teacher_norm.unsqueeze(-1)
                        student_key = (
                            key[k_start:k_end]
                            if full_k_index is None
                            else full_k_index[k_start:k_end]
                        )
                        student_logits = _simplified_index_scores_block(
                            q_index, student_key, ctx.student_score_scale, global_q_start, k_start
                        )
                        student = torch.exp(
                            student_logits - student_max.unsqueeze(-1)
                        ) / student_sum.unsqueeze(-1)
                        alpha = teacher * student / (student + 1.0e-10)
                        grad_scores = (
                            student * student_grad_norm.unsqueeze(-1) - alpha
                        ) * loss_scale
                        key_by_batch = student_key[:, :, 0, :].permute(1, 0, 2).float()
                        grad_q_block = torch.bmm(grad_scores, key_by_batch)
                        grad_q_index[:, :, 0, :].add_(
                            (grad_q_block * ctx.student_score_scale).permute(1, 0, 2)
                        )
                        if grad_k_linear_sequence is not None:
                            q_by_batch = q_index[:, :, 0, :].permute(1, 0, 2).float()
                            grad_k_index = (
                                torch.bmm(grad_scores.transpose(1, 2), q_by_batch)
                                * ctx.student_score_scale
                            )
                            grad_k_index = grad_k_index.permute(1, 0, 2).unsqueeze(2)
                            key_positions = torch.arange(
                                k_start, k_end, device=query.device, dtype=torch.long
                            )
                            grad_k_linear = _backward_indexer_transform(
                                grad_k_index,
                                key_positions,
                                ctx.index_head_dim,
                                ctx.index_rotary_dim,
                                ctx.rotary_pos_emb,
                                ctx.rotary_interleaved,
                                ctx.use_indexer_rope,
                                False,
                            ).reshape(k_end - k_start, query.size(1), ctx.index_head_dim)
                            grad_k_linear_sequence[k_start:k_end].add_(grad_k_linear)

                positions = torch.arange(
                    global_q_start, global_q_end, device=query.device, dtype=torch.long
                )
                grad_q_linear = _backward_indexer_transform(
                    grad_q_index,
                    positions,
                    ctx.index_head_dim,
                    ctx.index_rotary_dim,
                    ctx.rotary_pos_emb,
                    ctx.rotary_interleaved,
                    ctx.use_indexer_rope,
                    False,
                ).reshape(q_end - q_start, query.size(1), ctx.index_head_dim)
                # Match BF16/FP16 linear backward while retaining FP32 WGRAD accumulation.
                grad_q_linear = grad_q_linear.to(dtype=hidden_states.dtype)
                q_input_tile = _apply_simplified_input_norm_tile(
                    hidden_states[q_start:q_end], ctx.simplified_input_norm
                )
                _accumulate_linear_weight_grad(grad_linear_q_weight, grad_q_linear, q_input_tile)
            if grad_k_linear_sequence is not None:
                local_grad_k_linear = _reduce_scatter_cp_grad_k(
                    grad_k_linear_sequence, query.size(0), cp_group
                )
                _accumulate_valid_learned_k_wgrad(
                    local_grad_k_linear,
                    hidden_states,
                    grad_linear_k_weight,
                    ctx.simplified_input_norm,
                    learned_k_norm_stats,
                    valid_limit,
                    key.size(0),
                    cp_group,
                )
        return (None, None, None, grad_linear_q_weight, grad_linear_k_weight) + (None,) * 18


def dsa_min_memory_gqa_forward_only(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    hidden_states: torch.Tensor,
    indexer,
    softmax_scale: float,
    use_indexer_rope: bool,
    # Default to None to match dsa_min_memory_gqa: the tile sizes are no longer configurable, so
    # production callers let _plan_execution choose. Tests still pass explicit sizes.
    query_chunk_size: Optional[int] = None,
    key_chunk_size: Optional[int] = None,
    cache_indexer_k: bool = False,
    use_triton: bool = True,
    simplified_input_norm=None,
    sequence_parallel: bool = False,
    cp_group=None,
) -> torch.Tensor:
    """Run min-memory DSA-GQA for no-grad validation/eval forward passes."""
    if getattr(indexer.config, "dsa_indexer_mode", "standard") == "simplified":
        plan = _plan_execution(
            query.size(1),
            query.size(0),
            key.size(0),
            use_triton,
            query_chunk_override=query_chunk_size,
            key_chunk_override=key_chunk_size,
        )
        query_chunk_size = plan.query_chunk
        key_chunk_size = plan.routing_key_chunk
        linear_k_weight = _module_weight(indexer.linear_k)
        active_cp_group = _active_cp_group(
            indexer.pg_collection, query.size(0), key.size(0), cp_group=cp_group
        )
        with torch.no_grad(), _triton_dispatch_enabled(use_triton):
            hidden_states = _gather_sequence_parallel_hidden_states(
                hidden_states, indexer.pg_collection, sequence_parallel
            )
            # Project once, as the training forward does. Nothing is retained on this path --
            # there is no backward to feed -- so cache_indexer_k has nothing left to decide.
            full_k_index = _build_full_indexer_k(
                hidden_states,
                linear_k_weight,
                indexer.index_head_dim,
                indexer.index_rotary_dim,
                indexer.rotary_pos_emb,
                getattr(indexer.config, "rotary_interleaved", False),
                use_indexer_rope,
                simplified_input_norm,
                cp_group=active_cp_group,
            )
            output, _ = _simplified_sparse_forward_impl(
                query,
                key,
                value,
                hidden_states,
                _module_weight(indexer.linear_q),
                indexer.index_topk,
                indexer.index_head_dim,
                indexer.index_rotary_dim,
                indexer.rotary_pos_emb,
                use_indexer_rope,
                softmax_scale,
                indexer.softmax_scale,
                0.0,
                query_chunk_size,
                key_chunk_size,
                indexer.pg_collection,
                getattr(indexer.config, "rotary_interleaved", False),
                simplified_input_norm,
                linear_k_weight=linear_k_weight,
                full_k_index=full_k_index,
                cp_group=active_cp_group,
            )
        return output


_MAIN_ATTENTION_AUX_MAX_QUERY_BLOCK_SIZE = 2048
_MAIN_ATTENTION_AUX_LOGITS_BUDGET_BYTES = 256 * 1024 * 1024


def dsa_dense_indexer_loss(
    query: torch.Tensor,
    key: torch.Tensor,
    hidden_states: torch.Tensor,
    indexer,
    softmax_scale: float,
    loss_coeff: float,
    use_indexer_rope: bool,
    # Default to None to match dsa_min_memory_gqa: the tile sizes are no longer configurable, so
    # production callers let _plan_execution choose. Tests still pass explicit sizes.
    query_chunk_size: Optional[int] = None,
    key_chunk_size: Optional[int] = None,
    use_triton: bool = True,
    simplified_input_norm=None,
    sequence_parallel: bool = False,
    gathered_hidden_states: Optional[torch.Tensor] = None,
    cp_group=None,
    valid_query_len: Optional[int] = None,
    loss_denominator: Optional[int] = None,
) -> torch.Tensor:
    """Run tiled dense DSA indexer KL for dense-attention warmup."""
    _plan = _plan_dense_warmup(
        query.size(1),
        query.size(0),
        key.size(0),
        query.size(2),
        query_chunk_override=query_chunk_size,
        key_chunk_override=key_chunk_size,
    )
    if getattr(indexer.config, "dsa_indexer_mode", "standard") == "simplified":
        return DSASimplifiedDenseIndexerLossFn.apply(
            query,
            key,
            hidden_states,
            _module_weight(indexer.linear_q),
            _module_weight(indexer.linear_k),
            indexer.index_head_dim,
            indexer.index_rotary_dim,
            indexer.rotary_pos_emb,
            use_indexer_rope,
            softmax_scale,
            indexer.softmax_scale,
            loss_coeff,
            _plan.query_chunk,
            _plan.key_chunk,
            indexer.pg_collection,
            getattr(indexer.config, "rotary_interleaved", False),
            simplified_input_norm,
            use_triton,
            sequence_parallel,
            gathered_hidden_states,
            cp_group,
            valid_query_len,
            loss_denominator,
        )


def dsa_min_memory_gqa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    hidden_states: torch.Tensor,
    indexer,
    softmax_scale: float,
    loss_coeff: float,
    use_indexer_rope: bool,
    # Default to None: the tile sizes are not a model option, so production callers let
    # _plan_execution choose. Tests still pass explicit sizes to exercise tiling.
    query_chunk_size: Optional[int] = None,
    key_chunk_size: Optional[int] = None,
    cache_routing: bool = False,
    cache_indexer_k: bool = False,
    cache_selected_scores: bool = False,
    use_triton: bool = True,
    simplified_input_norm=None,
    sequence_parallel: bool = False,
    gathered_hidden_states: Optional[torch.Tensor] = None,
    cp_group=None,
    valid_query_len: Optional[int] = None,
    loss_denominator: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the minimum-activation DSA-GQA training backend."""
    _plan = _plan_execution(
        query.size(1),
        query.size(0),
        key.size(0),
        use_triton,
        query_chunk_override=query_chunk_size,
        key_chunk_override=key_chunk_size,
    )
    if getattr(indexer.config, "dsa_indexer_mode", "standard") == "simplified":
        return DSASimplifiedMinMemoryGQAFn.apply(
            query,
            key,
            value,
            hidden_states,
            _module_weight(indexer.linear_q),
            _module_weight(indexer.linear_k),
            indexer.index_topk,
            indexer.index_head_dim,
            indexer.index_rotary_dim,
            indexer.rotary_pos_emb,
            use_indexer_rope,
            softmax_scale,
            indexer.softmax_scale,
            loss_coeff,
            _plan.query_chunk,
            _plan.routing_key_chunk,
            indexer.pg_collection,
            getattr(indexer.config, "rotary_interleaved", False),
            simplified_input_norm,
            cache_routing,
            cache_selected_scores,
            cache_indexer_k,
            use_triton,
            sequence_parallel,
            gathered_hidden_states,
            cp_group,
            valid_query_len,
            loss_denominator,
        )
