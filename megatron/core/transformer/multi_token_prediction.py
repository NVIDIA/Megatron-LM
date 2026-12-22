# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
from __future__ import annotations

import inspect
import warnings
from contextlib import AbstractContextManager, nullcontext
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Union

import torch
import torch.nn as nn
from torch import Tensor

from megatron.core import parallel_state, tensor_parallel
from megatron.core.context_parallel import ContextParallelBatch, convert_cp_layout
from megatron.core.context_parallel.module import get_cp_boundary_layout
from megatron.core.context_parallel.sequence_roll import (
    exchange_neighbor_tokens,
    roll_contiguous,
    roll_contiguous_fields,
)
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import apply_prefix_mapping, replace_prefix_for_sharding
from megatron.core.enums import Fp8Recipe
from megatron.core.fp4_utils import get_fp4_context
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.fusions.fused_mtp_acceptance_counts import fused_mtp_acceptance_counts
from megatron.core.fusions.fused_row_copy import cat_last_dim
from megatron.core.inference.utils import InferenceMode
from megatron.core.inference_params import InferenceParams
from megatron.core.models.backends import BackendSpecProvider, get_backend
from megatron.core.ops.mtp_kl_loss import vocab_parallel_kl_div, vocab_parallel_log_normalizer
from megatron.core.ops.norm.torch_norm import LayerNormBuilder
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group, resolve_tp_cp_group
from megatron.core.pipeline_parallel.utils import is_vp_last_stage
from megatron.core.process_groups_config import (
    ProcessGroupCollection,
    warn_global_process_group_fallback,
)
from megatron.core.tensor_observation import is_observing_tensor, observe_tensor
from megatron.core.tensor_parallel import (
    gather_from_sequence_parallel_region,
    gather_from_tensor_model_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.tensor_parallel.inference_layers import (
    inference_all_gather_from_tensor_model_parallel_region,
    is_inference_column_parallel_linear,
)
from megatron.core.transformer.enums import AttnMaskType, LayerType
from megatron.core.transformer.hyper_connection import learned_output_contract
from megatron.core.transformer.module import MegatronModule, estimate_layer_flops, mark_keep_in_fp32
from megatron.core.transformer.soft_mtp import SoftMTPGradientRouter, validate_soft_mtp_config
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import precision_aware_checkpoint
from megatron.core.typed_torch import apply_module
from megatron.core.utils import (
    get_pg_rank,
    get_pg_size,
    make_tp_sharded_tensor_for_checkpoint,
    make_viewless_tensor,
)

if TYPE_CHECKING:
    from megatron.core.context_parallel import CPLayout, THDCPLayoutPlan
    from megatron.core.inference.contexts import BaseInferenceContext
    from megatron.core.models.hybrid.hybrid_block import HybridStackSubmodules


SUPPORTED_ATTN_MASK = [
    AttnMaskType.padding,
    AttnMaskType.causal,
    AttnMaskType.no_mask,
    AttnMaskType.padding_causal,
]

from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout

_HIDDEN_STATE_MIXING_RNG_TRACKER_NAME = 'mtp-hsm-rng'
_HIDDEN_STATE_MIXING_RNG_SEED_OFFSET = 1 << 40


def _initialize_hidden_state_mixing_rng_tracker(
    dp_group: Optional[torch.distributed.ProcessGroup],
    gtp_remat_group: Optional[torch.distributed.ProcessGroup] = None,
) -> Optional[str]:
    """Create one checkpointable HSM RNG stream per distinct-data rank."""
    rng_tracker = tensor_parallel.get_cuda_rng_tracker()
    if not rng_tracker.is_initialized():
        return None
    if _HIDDEN_STATE_MIXING_RNG_TRACKER_NAME not in rng_tracker.get_states():
        # GTP is the innermost sub-axis of the full data-parallel rank. Its peers carry
        # distinct microbatches, while TP/CP peers must retain a common HSM stream.
        data_parallel_rank = get_pg_rank(dp_group) * get_pg_size(gtp_remat_group) + get_pg_rank(
            gtp_remat_group
        )
        seed = (
            torch.cuda.initial_seed() + _HIDDEN_STATE_MIXING_RNG_SEED_OFFSET + data_parallel_rank
        ) % (2**63 - 1)
        rng_tracker.add(_HIDDEN_STATE_MIXING_RNG_TRACKER_NAME, seed)
    return _HIDDEN_STATE_MIXING_RNG_TRACKER_NAME


def _mix_hidden_state_history(
    older_hidden_states: Tensor,
    newest_hidden_state: Tensor,
    *,
    sequence_parallel: bool = False,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    cp_group: Optional[torch.distributed.ProcessGroup] = None,
    rng_tracker_name: Optional[str] = None,
) -> Tensor:
    """Select one accumulated hidden state independently for every token.

    Draw one reproducible mask for this DP replica's full logical sequence, then give
    each SP/CP token owner a disjoint slice. TP ranks with replicated sequence positions
    continue to use the same selections.
    """
    assert older_hidden_states.size(0) > 0, "Hidden State Mixing requires an older state."
    num_older_states = older_hidden_states.size(0)
    num_states = num_older_states + 1

    sequence_length, batch_size, hidden_size = newest_hidden_state.shape
    sequence_parallel_size = get_pg_size(tp_group) if sequence_parallel else 1
    sequence_parallel_rank = get_pg_rank(tp_group) if sequence_parallel else 0
    context_parallel_size = get_pg_size(cp_group)
    context_parallel_rank = get_pg_rank(cp_group)
    sequence_owner_count = sequence_parallel_size * context_parallel_size
    sequence_owner_rank = context_parallel_rank * sequence_parallel_size + sequence_parallel_rank

    rng_tracker = tensor_parallel.get_cuda_rng_tracker()
    rng_context = (
        rng_tracker.fork(rng_tracker_name or tensor_parallel.get_data_parallel_rng_tracker_name())
        if rng_tracker.is_initialized()
        else nullcontext()
    )
    with rng_context:
        all_indices = torch.randint(
            num_states,
            (1, sequence_owner_count * sequence_length, batch_size, 1),
            device=newest_hidden_state.device,
        )
    owner_start = sequence_owner_rank * sequence_length
    indices = all_indices[:, owner_start : owner_start + sequence_length]

    # Rolls zero positions without a valid continuation; use the newest state there.
    selected_is_newest = indices.eq(num_older_states)
    older_indices = indices.clamp_max(num_older_states - 1)
    invalid_locations = ~older_hidden_states.any(dim=-1, keepdim=True)
    selected_is_invalid = torch.gather(invalid_locations, dim=0, index=older_indices)
    use_newest = selected_is_newest | selected_is_invalid
    selected_older = torch.gather(
        older_hidden_states, dim=0, index=older_indices.expand(-1, -1, -1, hidden_size)
    )
    return torch.where(
        use_newest.expand_as(selected_older), newest_hidden_state.unsqueeze(0), selected_older
    ).squeeze(0)


def tie_word_embeddings_state_dict(
    sharded_state_dict: ShardedStateDict,
    word_emb_weight: Tensor,
    word_emb_weight_key: str,
    tp_group: torch.distributed.ProcessGroup,
    dp_cp_group: torch.distributed.ProcessGroup,
) -> None:
    """tie the embedding of the mtp processing stage in a given sharded state dict.

    Args:
        sharded_state_dict (ShardedStateDict): state dict with the weight to tie.
        word_emb_weight (Tensor): weight of the word embedding.
        word_emb_weight_key (str): key of the word embedding in the sharded state dict.
        tp_group (torch.distributed.ProcessGroup): The tensor parallel group
        dp_cp_group (torch.distributed.ProcessGroup): The dp-cp comm group

    Returns: None, acts in-place
    """
    mtp_word_emb_replica_id = (
        1,  # copy of embedding in pre processing stage
        0,
        get_pg_rank(dp_cp_group),
    )
    assert word_emb_weight_key in sharded_state_dict
    del sharded_state_dict[word_emb_weight_key]
    sharded_state_dict[word_emb_weight_key] = make_tp_sharded_tensor_for_checkpoint(
        tensor=word_emb_weight,
        key=word_emb_weight_key,
        replica_id=mtp_word_emb_replica_id,
        allow_shape_mismatch=True,
        tp_group=tp_group,
        dp_cp_group=dp_cp_group,
    )


def tie_output_layer_state_dict(
    sharded_state_dict: ShardedStateDict,
    output_layer_weight: Tensor,
    output_layer_weight_key: str,
    tp_group: torch.distributed.ProcessGroup,
    dp_cp_group: torch.distributed.ProcessGroup,
) -> None:
    """tie the output layer of the mtp processing stage in a given sharded state dict.

    Args:
        sharded_state_dict (ShardedStateDict): state dict with the weight to tie.
        output_layer_weight (Tensor): weight of the output layer.
        output_layer_weight_key (str): key of the output layer in the sharded state dict.
        tp_group (torch.distributed.ProcessGroup): The tensor parallel group
        dp_cp_group (torch.distributed.ProcessGroup): The dp-cp comm group

    Returns: None, acts in-place
    """
    mtp_output_layer_replica_id = (
        1,  # copy of output layer in post processing stage
        0,
        get_pg_rank(dp_cp_group),
    )
    assert output_layer_weight_key in sharded_state_dict
    del sharded_state_dict[output_layer_weight_key]
    sharded_state_dict[output_layer_weight_key] = make_tp_sharded_tensor_for_checkpoint(
        tensor=output_layer_weight,
        key=output_layer_weight_key,
        replica_id=mtp_output_layer_replica_id,
        allow_shape_mismatch=True,
        tp_group=tp_group,
        dp_cp_group=dp_cp_group,
    )


class _ExchangeCPRollBoundaries(torch.autograd.Function):
    """Zigzag CP boundary exchange whose backward returns each gradient to the token's owner."""

    @staticmethod
    def forward(ctx, first_boundary, second_boundary, cp_group):
        """Receive the next rank's first token and the previous rank's second-chunk token."""
        ctx.cp_group = cp_group
        first_received, second_received = exchange_neighbor_tokens(
            (first_boundary, second_boundary), cp_group, (-1, 1)
        )
        # On the last rank the first chunk is followed by this rank's own second chunk.
        ctx.first_is_local = first_received is None
        if first_received is None:
            first_received = second_boundary.clone()
        if second_received is None:
            second_received = torch.zeros_like(second_boundary)
        return first_received, second_received

    @staticmethod
    def backward(ctx, grad_first, grad_second):
        """Send each boundary gradient back in the opposite direction of its token."""
        grad_first_boundary, grad_second_boundary = exchange_neighbor_tokens(
            (grad_first, grad_second), ctx.cp_group, (1, -1)
        )
        if grad_first_boundary is None:
            grad_first_boundary = torch.zeros_like(grad_first)
        if grad_second_boundary is None:
            grad_second_boundary = torch.zeros_like(grad_second)
        if ctx.first_is_local:
            grad_second_boundary = grad_second_boundary + grad_first
        return grad_first_boundary, grad_second_boundary, None


def _exchange_cp_roll_boundaries(first_boundary, second_boundary, cp_group):
    """Exchange both roll boundaries with the adjacent context-parallel ranks."""
    return _ExchangeCPRollBoundaries.apply(first_boundary, second_boundary, cp_group)


def roll_tensor(
    tensor,
    shifts=-1,
    dims=-1,
    cp_group=None,
    packed_seq_params=None,
    return_sum=True,
    cp_layout: CPLayout = "zigzag",
    fill_value=0,
):
    """Roll a tensor along the sequence dimension, exchanging CP boundary tokens when needed.

    Packed rolls respect document boundaries. With zigzag CP > 1, each physical document
    length must be divisible by twice the CP size so every rank receives two equal chunks.
    In the zigzag path, slots after the final physical document roll as a separate trailing
    segment, with its last slot zeroed. The contiguous layout honors fill_value.

    Args:
        tensor (Tensor): The input tensor to roll. If None, returns (None, None).
        shifts (int): The shift of the tensor; only -1 is supported.
        dims (int): The dimension to roll (typically -1 for sequence dimension).
        cp_group (ProcessGroup): The context parallelism process group. None or size 1
            uses a local roll.
        packed_seq_params (PackedSeqParams): Logical and optional physical document
            boundaries for packed sequences.
        return_sum (bool): Whether to calculate and return the rolled tensor sum.
                           Defaults to True.
        cp_layout (CPLayout): "contiguous" selects contiguous CP shards and requires
                              shifts=-1; "zigzag" retains the legacy rolling paths.
        fill_value: Value used outside the same real document in the contiguous path.
                    Other layouts require the default zero fill.
    Returns:
        tuple: (rolled_tensor, sum_of_rolled_tensor). The sum is None when disabled.
    """
    if tensor is None:
        return None, None

    if fill_value != 0 and cp_layout != "contiguous":
        raise ValueError("roll_tensor honors fill_value only with cp_layout='contiguous'.")
    assert shifts == -1, "MTP roll only supports a single-token left shift."
    if cp_layout == "contiguous" or get_pg_size(cp_group) == 1:
        rolled = roll_contiguous(tensor, dims, cp_group, packed_seq_params, fill_value=fill_value)
        return rolled, rolled.sum() if return_sum else None

    # Handle packed sequences cases
    if packed_seq_params is not None:
        rolled = _roll_tensor_packed_seq(tensor, dims, packed_seq_params, cp_group)
        return rolled, rolled.sum() if return_sum else None

    # CP-enabled rolling: Split tensor into chunks and handle boundary communication
    # This matches the batch splitting logic in get_batch_on_this_cp_rank() function
    tensor_list = tensor.chunk(2, dim=dims)
    rolled_tensor_list = []
    for i in range(len(tensor_list)):
        rolled_tensor_list.append(torch.roll(tensor_list[i], shifts=shifts, dims=dims))

    first_received, second_received = _exchange_cp_roll_boundaries(
        rolled_tensor_list[0].select(dims, shifts),
        rolled_tensor_list[1].select(dims, shifts),
        cp_group,
    )

    # Splicing: Replace boundary elements with received elements from adjacent ranks
    # This ensures proper sequence continuity across CP boundaries
    rolled_tensor_list[0].select(dims, shifts).copy_(first_received)
    rolled_tensor_list[1].select(dims, shifts).copy_(second_received)

    # Concatenate the processed chunks back into a single tensor
    rolled_tensor = torch.cat(rolled_tensor_list, dim=dims)

    rolled_sum = rolled_tensor.sum() if return_sum else None
    return rolled_tensor, rolled_sum


def _roll_tensor_packed_seq(tensor, dims, packed_seq_params, cp_group):
    """Roll zigzag-packed documents one token left, exchanging CP boundary tokens.

    With CP > 1, each physical document length must be divisible by ``2 * cp_size``.
    Slots after the final physical boundary roll as a separate segment and end in zero.
    """

    ndim = tensor.dim()
    sequence_dim = dims if dims >= 0 else ndim + dims
    cu_seqlens = packed_seq_params.cu_seqlens_q
    assert cu_seqlens is not None, "Packed sequence parameters must provide cu_seqlens_q."
    physical_cu_seqlens = packed_seq_params.cu_seqlens_q_padded
    if physical_cu_seqlens is None:
        physical_cu_seqlens = cu_seqlens
    physical_cu_seqlens = physical_cu_seqlens.to(device=tensor.device)

    cp_size = cp_group.size()
    rolled_tensor = torch.roll(tensor, shifts=-1, dims=dims)
    rolled_tensor.select(dims, -1).zero_()

    # CP attention requires two equal chunks per rank for every physical document.
    aligned = (torch.diff(physical_cu_seqlens) % (2 * cp_size) == 0).all()
    local_boundaries = torch.div(physical_cu_seqlens, cp_size, rounding_mode='floor').long()
    local_lengths = torch.diff(local_boundaries)
    # Exchange one boundary vector per neighbour for all nonempty documents.
    # RL packing may repeat the final boundary in fixed-size metadata.
    nonempty = torch.nonzero(local_lengths > 0).flatten()
    # nonzero already waits for CUDA, so validate on the host before indexing or communication.
    if not bool(aligned):
        raise ValueError("Packed document lengths must be divisible by twice the CP size")
    if nonempty.numel() == 0:
        return rolled_tensor
    local_starts = local_boundaries[:-1].index_select(0, nonempty)
    local_ends = local_boundaries[1:].index_select(0, nonempty)
    chunk_lengths = local_lengths.index_select(0, nonempty) // 2
    second_starts = local_starts + chunk_lengths
    first_ends = second_starts - 1
    second_ends = local_ends - 1
    first_boundary = tensor.index_select(sequence_dim, local_starts)
    second_boundary = tensor.index_select(sequence_dim, second_starts)
    first_received, second_received = _exchange_cp_roll_boundaries(
        first_boundary, second_boundary, cp_group
    )

    rolled_tensor.index_copy_(sequence_dim, first_ends, first_received)
    rolled_tensor.index_copy_(sequence_dim, second_ends, second_received)
    return rolled_tensor


def roll_tensor_precomputed_embeddings(
    tensor,
    shifts=-1,
    dims=0,
    sp_group=None,
    cp_group=None,
    packed_seq_params=None,
    cp_layout="zigzag",
) -> Tensor:
    """Roll precomputed embeddings while preserving SP and packed-sequence boundaries."""
    assert shifts == -1, "MTP roll only supports a single-token left shift."
    if cp_layout == "contiguous" or get_pg_size(cp_group) == 1:
        return roll_contiguous(tensor, dims, cp_group, packed_seq_params, sp_group=sp_group)
    sp_size = get_pg_size(sp_group)
    if sp_size > 1:
        assert dims == 0, f"Sequence-parallel roll only supports dims=0, got dims={dims}"
        # Differentiable gather: its backward reduce-scatters the gradient back to each SP shard.
        tensor = gather_from_sequence_parallel_region(tensor, group=sp_group)
    rolled, _ = roll_tensor(
        tensor,
        shifts=shifts,
        dims=dims,
        cp_group=cp_group,
        packed_seq_params=packed_seq_params,
        return_sum=False,
        cp_layout=cp_layout,
    )
    if sp_size > 1:
        rolled = rolled.chunk(sp_size, dim=dims)[get_pg_rank(sp_group)].contiguous()
    return rolled


def _packed_seq_params_for_local_hsm_roll(
    packed_seq_params: PackedSeqParams,
    local_seq_length: int,
    cp_group: Optional[torch.distributed.ProcessGroup],
    tp_group: Optional[torch.distributed.ProcessGroup],
) -> Optional[PackedSeqParams]:
    """Re-express zigzag packed document boundaries in this HSM roll's local frame.

    Map each document's owned chunks into local order, adding boundaries at gaps,
    then intersect with this sequence-parallel rank's window.
    Documents outside the slice collapse to repeated boundaries.
    Global ``total_tokens`` and ``seq_idx`` are cleared.

    Returns:
        Translated params, or None when the boundaries cannot be translated, in which
        case the caller should pass the originals through unchanged.
    """
    cu_seqlens = packed_seq_params.cu_seqlens_q
    if cu_seqlens is None:
        return None
    padded = packed_seq_params.cu_seqlens_q_padded
    if padded is not None and padded is not cu_seqlens:
        cp_size = get_pg_size(cp_group)
        cp_rank = get_pg_rank(cp_group)
        chunk_lengths = torch.div(torch.diff(padded), 2 * cp_size, rounding_mode='floor')
        valid_lengths = torch.diff(cu_seqlens)
        owned_lengths = 2 * chunk_lengths
        local_starts = torch.cumsum(owned_lengths, dim=0, dtype=padded.dtype) - owned_lengths
        if cp_rank == cp_size - 1:
            valid = torch.minimum(
                (valid_lengths - cp_rank * chunk_lengths).clamp_min(0), owned_lengths
            )
            boundaries = torch.stack(
                (local_starts + valid, local_starts + owned_lengths), dim=1
            ).flatten()
        else:
            front_valid = torch.minimum(
                (valid_lengths - cp_rank * chunk_lengths).clamp_min(0), chunk_lengths
            )
            back_start = (2 * cp_size - cp_rank - 1) * chunk_lengths
            back_valid = torch.minimum((valid_lengths - back_start).clamp_min(0), chunk_lengths)
            boundaries = torch.stack(
                (
                    local_starts + front_valid,
                    local_starts + chunk_lengths,
                    local_starts + chunk_lengths + back_valid,
                    local_starts + owned_lengths,
                ),
                dim=1,
            ).flatten()
        cp_local = torch.cat((padded.new_zeros(1), boundaries))
        add_zigzag_midpoints = False
    else:
        cp_size = get_pg_size(cp_group)
        cp_local = (
            torch.div(cu_seqlens, cp_size, rounding_mode='floor') if cp_size > 1 else cu_seqlens
        )
        add_zigzag_midpoints = cp_size > 1 and get_pg_rank(cp_group) != cp_size - 1

    window_start = get_pg_rank(tp_group) * local_seq_length
    # A document's local slots are its two zigzag chunks, which are adjacent locally but
    # usually far apart globally, so the midpoint between them is a boundary too: the
    # token after the front chunk's last one lives on another rank, not in the next local
    # slot. The local roll must stop at that seam.
    #
    # The exception is the last CP rank. The zigzag hands rank r chunks r and
    # 2 * cp_size - 1 - r, which for r == cp_size - 1 are chunks cp_size - 1 and cp_size:
    # neighbours. Its local piece really is contiguous, and splitting it there would
    # blank a slot whose continuation is sitting right next to it.
    if add_zigzag_midpoints:
        midpoints = torch.div(cp_local[:-1] + cp_local[1:], 2, rounding_mode='floor')
        cp_local = torch.cat(
            [torch.stack([cp_local[:-1], midpoints], dim=1).flatten(), cp_local[-1:]]
        )
    shard_local = cp_local.clamp(window_start, window_start + local_seq_length) - window_start
    return replace(
        packed_seq_params,
        cu_seqlens_q=shard_local,
        cu_seqlens_kv=shard_local,
        cu_seqlens_q_padded=None,
        cu_seqlens_kv_padded=None,
        total_tokens=None,
        seq_idx=None,
    )


def _roll_hidden_state_history(stacked, packed_seq_params, *, cp_layout, cp_group, sp_group):
    """Align stacked HSM candidates with their next target across CP and SP shards."""
    if cp_layout == "contiguous" or get_pg_size(cp_group) == 1:
        return roll_contiguous(
            stacked,
            dims=1,
            cp_group=cp_group,
            packed_seq_params=packed_seq_params,
            sp_group=sp_group,
        )

    # Zigzag's CP-only exchange cannot fetch continuations from another SP rank.
    use_local_roll = get_pg_size(sp_group) > 1
    if packed_seq_params is not None:
        padded = packed_seq_params.cu_seqlens_q_padded
        # Zigzag CP rolls physical ends; local logical boundaries avoid pulling in padding.
        use_local_roll = use_local_roll or (
            padded is not None and padded is not packed_seq_params.cu_seqlens_q
        )
        if use_local_roll:
            shard_params = _packed_seq_params_for_local_hsm_roll(
                packed_seq_params,
                local_seq_length=stacked.size(1),
                cp_group=cp_group,
                tp_group=sp_group,
            )
            if shard_params is not None:
                packed_seq_params = shard_params
    rolled, _ = roll_tensor(
        stacked,
        dims=1,
        cp_group=None if use_local_roll else cp_group,
        packed_seq_params=packed_seq_params,
        return_sum=False,
    )
    return rolled


class MTPLossLoggingHelper:
    """Helper class for logging MTP losses and acceptance rates."""

    tracker = {}

    @staticmethod
    def save_metrics_to_tracker(
        loss: torch.Tensor,
        correct: torch.Tensor,
        total: torch.Tensor,
        layer_number: int,
        num_layers: int,
        reduce_group: torch.distributed.ProcessGroup = None,
        avg_group: torch.distributed.ProcessGroup = None,
        num_tokens: Optional[torch.Tensor] = None,
        ce_loss: Optional[torch.Tensor] = None,
    ):
        """Save the mtp metrics (loss, correct, total) for logging.

        Args:
            loss (torch.Tensor): Weighted CE + KL mean, or sum when num_tokens is supplied.
            correct (torch.Tensor): Number of correct predictions.
            total (torch.Tensor): Total number of predictions.
            layer_number (int): Layer index of the loss.
            num_layers (int): The number of total layers.
            reduce_group (torch.distributed.ProcessGroup): The group for reducing the loss.
            avg_group (torch.distributed.ProcessGroup): The group for averaging the loss.
            ce_loss (Optional[torch.Tensor]): Unweighted CE mean, or sum with num_tokens.
            num_tokens (torch.Tensor): Local valid-token count for per-token loss logging.
                Sums and counts are accumulated across microbatches and reduced with SUM
                over both groups before division. Omit to preserve legacy mean logging.
        """
        # Skip mtp loss logging if layer_number is None.
        if layer_number is None:
            return

        tracker = MTPLossLoggingHelper.tracker
        per_token = num_tokens is not None
        if tracker.get("per_token", per_token) != per_token:
            # Retain the mode across graph replays, but allow a new model/config
            # to start a fresh logging window in this process. Only this uncommon
            # reconfiguration path synchronizes accumulator contents to the host.
            if any(
                torch.count_nonzero(tracker[key]).item()
                for key in (
                    "loss_values",
                    "correct_values",
                    "total_values",
                    "loss_sums",
                    "loss_token_counts",
                )
                if key in tracker
            ):
                raise ValueError(
                    "Cannot mix calculate_per_token_loss modes within an MTP logging window"
                )
        tracker["per_token"] = per_token
        if "loss_values" not in tracker:
            tracker["loss_values"] = loss.new_zeros(num_layers, dtype=torch.float32)
        if "correct_values" not in tracker:
            tracker["correct_values"] = torch.zeros(num_layers, device=torch.cuda.current_device())
        if "total_values" not in tracker:
            tracker["total_values"] = torch.zeros(num_layers, device=torch.cuda.current_device())

        if per_token:
            assert num_tokens is not None
            if "loss_sums" not in tracker:
                tracker["loss_sums"] = torch.zeros_like(tracker["loss_values"])
                tracker["loss_token_counts"] = torch.zeros_like(tracker["loss_values"])
            tracker["loss_sums"][layer_number] += loss.detach()
            tracker["loss_token_counts"][layer_number] += num_tokens.detach()
            if ce_loss is not None:
                if "ce_loss_sums" not in tracker:
                    tracker["ce_loss_sums"] = torch.zeros_like(tracker["loss_values"])
                tracker["ce_loss_sums"][layer_number] += ce_loss.detach()
                ce_loss = ce_loss / num_tokens.clamp(min=1)
            # Keep local normalized diagnostics available until the global reduction.
            loss = loss / num_tokens.clamp(min=1)
        tracker["loss_values"][layer_number] += loss.detach()
        if ce_loss is not None:
            if "ce_loss_values" not in tracker:
                tracker["ce_loss_values"] = ce_loss.new_zeros(num_layers, dtype=torch.float32)
            tracker["ce_loss_values"][layer_number] += ce_loss.detach()
        tracker["correct_values"][layer_number] += correct.detach()
        tracker["total_values"][layer_number] += total.detach()
        tracker["reduce_group"] = reduce_group
        tracker["avg_group"] = avg_group

    @staticmethod
    def save_kd_loss_to_tracker(loss_sum, count, layer_number, num_layers, avg_group):
        """Accumulate unweighted KL sums/counts, independently of the combined objective tracker."""
        tracker = MTPLossLoggingHelper.tracker
        if "kd_loss_values" not in tracker:
            tracker["kd_loss_values"] = loss_sum.new_zeros(num_layers, dtype=torch.float32)
            tracker["kd_loss_counts"] = loss_sum.new_zeros(num_layers, dtype=torch.float32)
        tracker["kd_loss_values"][layer_number] += loss_sum.detach()
        # Match the source objective's empty-microbatch logging convention.
        tracker["kd_loss_counts"][layer_number] += count.detach().float().clamp(min=1)
        tracker["kd_avg_group"] = avg_group

    @staticmethod
    def reset_metrics_tracker():
        """Discard metrics and mode metadata before model reconfiguration or a test.

        Do not call while a CUDA graph retains references to the current accumulators.
        """
        MTPLossLoggingHelper.tracker = {}

    @staticmethod
    def clean_metrics_in_tracker():
        """Clear the mtp metrics."""
        tracker = MTPLossLoggingHelper.tracker
        for key in ("ce_loss_values", "kd_loss_values", "kd_loss_counts"):
            if key in tracker:
                tracker[key].zero_()
        if "loss_values" in tracker:
            tracker["loss_values"].zero_()
        if "correct_values" in tracker:
            tracker["correct_values"].zero_()
        if "total_values" in tracker:
            tracker["total_values"].zero_()
        for key in ("loss_sums", "loss_token_counts", "ce_loss_sums"):
            if key in tracker:
                tracker[key].zero_()
        # Keep per_token, reduce_group and avg_group across logging intervals: CUDA graph
        # replay updates the tensors but does not repeat save_metrics_to_tracker's Python
        # assignments. A new eager forward will overwrite them.

    @staticmethod
    def reduce_metrics_in_tracker():
        """Collect and reduce the mtp metrics across ranks."""
        tracker = MTPLossLoggingHelper.tracker
        if "loss_values" not in tracker:
            return

        loss_values = tracker["loss_values"]
        if tracker.get("per_token", False):
            for key in ("loss_sums", "loss_token_counts", "ce_loss_sums"):
                if key not in tracker:
                    continue
                for group_key in ("reduce_group", "avg_group"):
                    if tracker.get(group_key) is not None:
                        torch.distributed.all_reduce(
                            tracker[key],
                            group=tracker[group_key],
                            op=torch.distributed.ReduceOp.SUM,
                        )
            denominator = tracker["loss_token_counts"].clamp(min=1)
            loss_values.copy_(tracker["loss_sums"] / denominator)
            if "ce_loss_sums" in tracker:
                tracker["ce_loss_values"].copy_(tracker["ce_loss_sums"] / denominator)
        else:
            for key in ("loss_values", "ce_loss_values"):
                if key not in tracker:
                    continue
                values = tracker[key]
                if tracker.get("reduce_group") is not None:
                    torch.distributed.all_reduce(values, group=tracker["reduce_group"])
                if tracker.get("avg_group") is not None:
                    torch.distributed.all_reduce(
                        values, group=tracker["avg_group"], op=torch.distributed.ReduceOp.AVG
                    )

        for key in ["correct_values", "total_values"]:
            if key not in tracker:
                continue
            values = tracker[key]
            if tracker.get('reduce_group') is not None:
                torch.distributed.all_reduce(values, group=tracker.get('reduce_group'))
            if tracker.get('avg_group') is not None:
                torch.distributed.all_reduce(
                    values, group=tracker['avg_group'], op=torch.distributed.ReduceOp.SUM
                )

    @staticmethod
    def track_mtp_metrics(loss_scale, iteration, writer, wandb_writer=None, total_loss_dict=None):
        """Track the Multi-Token Prediction (MTP) metrics for logging."""
        MTPLossLoggingHelper.reduce_metrics_in_tracker()
        tracker = MTPLossLoggingHelper.tracker
        if "kd_loss_values" in tracker:
            metrics = torch.stack((tracker["kd_loss_values"], tracker["kd_loss_counts"]))
            if tracker.get("kd_avg_group") is not None:
                torch.distributed.all_reduce(metrics, group=tracker["kd_avg_group"])
            # Sums/counts already account for microbatches; do not apply loss_scale again.
            for i, loss in enumerate(metrics[0] / metrics[1].clamp(min=1)):
                name = f"mtp_{i+1} kd_logit_loss"
                if total_loss_dict is not None:
                    total_loss_dict[name] = total_loss_dict.get(name, 0) + loss
                if writer is not None:
                    writer.add_scalar(name, loss, iteration)
                if wandb_writer is not None:
                    wandb_writer.log({name: loss}, iteration)
        if "loss_values" not in tracker:
            MTPLossLoggingHelper.clean_metrics_in_tracker()
            return

        # Per-token losses are already normalized across all scheduled microbatches.
        mtp_losses = tracker["loss_values"] * (
            1.0 if tracker.get("per_token", False) else loss_scale
        )
        mtp_corrects = tracker.get("correct_values", torch.zeros_like(mtp_losses))
        mtp_totals = tracker.get("total_values", torch.ones_like(mtp_losses))

        # Process-local logging state; cumulative rates intentionally reset after restart/resume.
        if (
            "cumulative_correct_values" not in tracker
            or tracker["cumulative_correct_values"].shape != mtp_corrects.shape
        ):
            tracker["cumulative_correct_values"] = torch.zeros_like(mtp_corrects)
        if (
            "cumulative_total_values" not in tracker
            or tracker["cumulative_total_values"].shape != mtp_totals.shape
        ):
            tracker["cumulative_total_values"] = torch.zeros_like(mtp_totals)

        tracker["cumulative_correct_values"] += mtp_corrects
        tracker["cumulative_total_values"] += mtp_totals
        mtp_cumulative_corrects = tracker["cumulative_correct_values"]
        mtp_cumulative_totals = tracker["cumulative_total_values"]

        mtp_num_layers = mtp_corrects.shape[0]
        for i in range(mtp_num_layers):
            loss_name = f"mtp_{i+1} loss"
            step_acc_name = f"mtp_{i+1}_acceptance_rate"
            cum_acc_name = f"mtp_{i+1}_cumulative_acceptance_rate"

            loss = mtp_losses[i]
            if "ce_loss_values" in tracker:
                ce_name = f"mtp_{i+1} ce_loss"
                ce_loss = tracker["ce_loss_values"][i] * (
                    1.0 if tracker.get("per_token", False) else loss_scale
                )
                if total_loss_dict is not None:
                    total_loss_dict[ce_name] = total_loss_dict.get(ce_name, 0) + ce_loss
                if writer is not None:
                    writer.add_scalar(ce_name, ce_loss, iteration)
                if wandb_writer is not None:
                    wandb_writer.log({ce_name: ce_loss}, iteration)
            # Empty masks can leave no valid MTP positions, so clamp denominators to avoid NaNs.
            step_rate = (mtp_corrects[i] / torch.clamp(mtp_totals[i], min=1)) * 100.0
            cum_rate = (
                mtp_cumulative_corrects[i] / torch.clamp(mtp_cumulative_totals[i], min=1)
            ) * 100.0

            if total_loss_dict is not None:
                total_loss_dict[loss_name] = (
                    total_loss_dict.get(loss_name, torch.zeros_like(loss)) + loss
                )

            if writer is not None:
                writer.add_scalar(loss_name, loss, iteration)
                writer.add_scalar(step_acc_name, step_rate, iteration)
                writer.add_scalar(cum_acc_name, cum_rate, iteration)
            if wandb_writer is not None:
                wandb_writer.log({f"{loss_name}": loss}, iteration)
                wandb_writer.log({f"{step_acc_name}": step_rate}, iteration)
                wandb_writer.log({f"{cum_acc_name}": cum_rate}, iteration)

        MTPLossLoggingHelper.clean_metrics_in_tracker()


def _vocab_parallel_argmax(
    vocab_parallel_logits: Tensor, tp_group: torch.distributed.ProcessGroup, tp_size: int
) -> Tensor:
    """Return global argmax ids from logits sharded across the vocab dimension."""
    vocab_shard_size = vocab_parallel_logits.size(-1)
    local_max_vals, local_argmax = vocab_parallel_logits.max(dim=-1)  # [s, b], [s, b]

    gathered_max_vals = [torch.empty_like(local_max_vals) for _ in range(tp_size)]
    gathered_argmax = [torch.empty_like(local_argmax) for _ in range(tp_size)]
    torch.distributed.all_gather(gathered_max_vals, local_max_vals, group=tp_group)
    torch.distributed.all_gather(gathered_argmax, local_argmax, group=tp_group)

    stacked_max_vals = torch.stack(gathered_max_vals, dim=0)
    stacked_argmax = torch.stack(gathered_argmax, dim=0)
    winning_rank = stacked_max_vals.argmax(dim=0)  # [s, b]
    winning_local_argmax = torch.gather(stacked_argmax, 0, winning_rank.unsqueeze(0)).squeeze(
        0
    )  # [s, b]
    return winning_rank * vocab_shard_size + winning_local_argmax  # [s, b]


def _compute_mtp_acceptance_counts(
    mtp_logits: Tensor,
    mtp_labels: Tensor,
    loss_mask: Tensor,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    preds: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Compute MTP acceptance correct/total counts.

    ``preds`` is the argmax of ``mtp_logits`` over the full vocabulary, [s, b], when the loss
    already found it; otherwise it is computed here.
    """
    with torch.no_grad():
        if (
            tp_group is None
            and parallel_state.is_initialized()
            and parallel_state.get_tensor_model_parallel_world_size() > 1
        ):
            raise ValueError(
                "tp_group must be provided when computing MTP acceptance counts "
                "from vocab-sharded logits under tensor model parallelism."
            )
        tp_size = torch.distributed.get_world_size(group=tp_group) if tp_group is not None else 1

        if preds is None:
            if tp_size > 1:
                preds = _vocab_parallel_argmax(mtp_logits, tp_group, tp_size)
            else:
                preds = torch.argmax(mtp_logits, dim=-1)  # [s, b]

        # One kernel for the [s, b] preds against the [b, s] labels and mask; falls back to
        # PyTorch for inputs the kernel does not handle.
        correct, total = fused_mtp_acceptance_counts(preds, mtp_labels, loss_mask)

    return correct, total


@dataclass
class MultiTokenPredictionLayerSubmodules:
    """
    Dataclass for specifying the submodules of a MultiTokenPrediction module.

    Args:
        hnorm: Specification or instance of the hidden states normalization to be applied.
        enorm: Specification or instance of the embedding normalization to be applied.
        eh_proj (Union[ModuleSpec, type]): Specification or instance of the
            linear projection to be applied.
        mtp_model_layer (Union[ModuleSpec, type]): Specification
            or instance of the transformer or mamba block to be applied.
    """

    enorm: LayerNormBuilder
    hnorm: LayerNormBuilder
    # TODO(nschank): Move this back below transformer_layer once eh_proj and transformer_layer have
    # their defaults removed.
    layer_norm: LayerNormBuilder

    eh_proj: Union[ModuleSpec, type] = None
    e_proj: Union[ModuleSpec, type] = None
    h_proj: Union[ModuleSpec, type] = None
    mtp_model_layer: Union[ModuleSpec, type] = None


def get_mtp_layer_spec(
    mtp_model_layer_spec: ModuleSpec, use_transformer_engine: bool, rms_norm: bool = False
) -> ModuleSpec:
    """Get the MTP layer spec.

    Returns:
        ModuleSpec: Module specification with TE modules
    """
    return get_mtp_layer_spec_for_backend(
        mtp_model_layer_spec,
        backend=get_backend("transformer_engine" if use_transformer_engine else "local"),
        rms_norm=rms_norm,
    )


def get_mtp_layer_spec_for_backend(
    mtp_model_layer_spec: ModuleSpec, backend: BackendSpecProvider, rms_norm: bool = False
) -> ModuleSpec:
    """Get the MTP layer spec.

    Args:
        rms_norm: whether the model uses RMSNorm. Must match ``config.normalization``: a
            backend may answer with a LayerNorm-only kernel that refuses an RMSNorm config.

    Returns:
        ModuleSpec: Module specification with modules from the backend.
    """
    column_parallel_linear_impl: type = backend.column_parallel_linear()
    layer_norm_impl = backend.layer_norm(rms_norm=rms_norm)
    mtp_layer_spec = ModuleSpec(
        module=MultiTokenPredictionLayer,
        submodules=MultiTokenPredictionLayerSubmodules(
            enorm=layer_norm_impl,
            hnorm=layer_norm_impl,
            eh_proj=column_parallel_linear_impl,
            mtp_model_layer=mtp_model_layer_spec,
            layer_norm=layer_norm_impl,
        ),
    )
    return mtp_layer_spec


def mtp_on_this_rank(
    layout: PipelineParallelLayerLayout = None,
    mtp_num_layers: Optional[int] = None,
    ignore_virtual: Optional[bool] = True,
    vp_stage: Optional[int] = None,
    pp_group: Optional[torch.distributed.ProcessGroup] = None,
    vp_size: Optional[int] = None,
) -> bool:
    """
    Check if there is MTP on the current rank.

    Behavior:
        - If a custom pipeline model parallel layout is provided:
            - If virtual pipeline parallelism is enabled (and `ignore_virtual` is False), checks
              whether any MTP layers are present on this (pp_rank, vp_stage) pair.
            - Otherwise, checks all virtual pipeline ranks of the current pipeline rank. Returns
              True if any virtual sub-rank includes at least one MTP layer.
        - If no custom layout is provided, assumes all MTP layers (if any) are placed on the last
          pipeline stage. The function returns True only on the last pipeline stage.
    """
    if layout is None and mtp_num_layers is None:
        # No MTP layers anywhere, so the pipeline rank is not needed.
        return False
    mtp_on_this_rank = False
    if pp_group is None:
        warn_global_process_group_fallback("mtp_on_this_rank", "pp_group")
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()
        pp_size = None
    else:
        pp_rank = get_pg_rank(pp_group)
        pp_size = get_pg_size(pp_group)
    if vp_size is None and layout is not None:
        vp_size = layout.virtual_pipeline_model_parallel_size
    elif vp_size is None and not ignore_virtual:
        vp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()

    if layout is not None:
        # with custom PP layout, we support put MTP layers on any pipeline stage
        if not ignore_virtual and vp_size not in (None, 1):
            assert vp_stage is not None, "vp_stage must be passed if virtual pipeline is enabled"
            num_layers_to_build = layout.layout[pp_rank][vp_stage].count(LayerType.mtp)
            mtp_on_this_rank = num_layers_to_build > 0
        else:
            for vpp_rank in range(len(layout.layout[pp_rank])):
                num_layers_to_build = layout.layout[pp_rank][vpp_rank].count(LayerType.mtp)
                if num_layers_to_build > 0:
                    mtp_on_this_rank = True
                    break
    else:
        # without custom PP layout, we only support put all of MTP layers on the last pipeline stage
        if mtp_num_layers is not None:
            if pp_size is None:
                pp_size = parallel_state.get_pipeline_model_parallel_world_size()
            mtp_on_this_rank = pp_rank == pp_size - 1
            if mtp_on_this_rank and not ignore_virtual and vp_size not in (None, 1):
                assert (
                    vp_stage is not None
                ), "vp_stage must be passed if virtual pipeline is enabled"
                mtp_on_this_rank = vp_stage == vp_size - 1
        else:
            mtp_on_this_rank = False
    return mtp_on_this_rank


def get_mtp_ranks(pp_ranks: List[int], config: TransformerConfig) -> List[int]:
    """Get the ranks of the MTP layers."""
    mtp_ranks = set()
    if config.mtp_num_layers is None:
        return []
    if config.pipeline_model_parallel_layout is None:
        return [pp_ranks[-1]]
    layout = config.pipeline_model_parallel_layout.layout
    for pp_rank in range(len(layout)):
        for vpp_rank in range(len(layout[pp_rank])):
            num_layers_to_build = layout[pp_rank][vpp_rank].count(LayerType.mtp)
            if num_layers_to_build:
                mtp_ranks.add(pp_ranks[pp_rank])
    return list(mtp_ranks)


def get_mtp_layer_offset(
    config: TransformerConfig, vp_stage: Optional[int] = None, pp_rank: Optional[int] = None
) -> int:
    """Get the offset of the MTP layer."""
    if config.pipeline_model_parallel_size > 1:
        if config.pipeline_model_parallel_layout:
            if pp_rank is None:
                # Compatibility fallback for callers without explicit pipeline metadata.
                pp_rank = parallel_state.get_pipeline_model_parallel_rank()
            layout = config.pipeline_model_parallel_layout
            if layout.virtual_pipeline_model_parallel_size > 1:
                assert (
                    vp_stage is not None
                ), "vp_stage must be passed if virtual pipeline is enabled"
            else:
                vp_stage = 0
            offset = sum(
                layout.layout[previous_pp_rank][previous_vp_stage].count(LayerType.mtp)
                for previous_vp_stage in range(vp_stage + 1)
                for previous_pp_rank in range(
                    layout.pipeline_model_parallel_size if previous_vp_stage < vp_stage else pp_rank
                )
            )
        else:
            offset = 0
    else:
        offset = 0
    return offset


def get_mtp_num_layers_to_build(
    config: TransformerConfig, vp_stage: Optional[int] = None, pp_rank: Optional[int] = None
) -> int:
    """Get the number of MTP layers to build."""
    if pp_rank is None:
        # Compatibility fallback for callers that have not migrated to explicit PP ranks.
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()

    if config.pipeline_model_parallel_layout is not None:
        # If we have a custom PP layout, get the number of mtp layers in the layout array.
        layout = config.pipeline_model_parallel_layout
        if layout.virtual_pipeline_model_parallel_size > 1:
            assert vp_stage is not None, "vp_stage must be passed if virtual pipeline is enabled"
        else:
            vp_stage = 0
        num_layers_to_build = layout.layout[pp_rank][vp_stage].count(LayerType.mtp)
        assert num_layers_to_build == config.mtp_num_layers or num_layers_to_build == 0, (
            f"Currently, we only support put all of MTP layers on the last pipeline stage, "
            f"so the number of MTP layers to build ({num_layers_to_build}) must match "
            f"mtp_num_layers ({config.mtp_num_layers}) or be 0."
        )
    else:
        vp_size = config.virtual_pipeline_model_parallel_size
        if vp_size not in (None, 1):
            assert vp_stage is not None, "vp_stage must be passed if virtual pipeline is enabled"
        is_last_vp_stage = vp_size in (None, 1) or vp_stage == vp_size - 1
        is_last_pp_stage = pp_rank == config.pipeline_model_parallel_size - 1
        num_layers_to_build = (
            config.mtp_num_layers if is_last_pp_stage and is_last_vp_stage else 0
        ) or 0
    return num_layers_to_build


class MTPLossAutoScaler(torch.autograd.Function):
    """An AutoScaler that triggers the backward pass and scales the grad for mtp loss."""

    main_loss_backward_scale: torch.Tensor = torch.tensor(1.0)

    @staticmethod
    def forward(ctx, output: torch.Tensor, mtp_loss: torch.Tensor):
        """Preserve the mtp by storing it in the context to avoid garbage collection.

        Args:
            output (torch.Tensor): The output tensor.
            mtp_loss (torch.Tensor): The mtp loss tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        ctx.save_for_backward(mtp_loss)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Compute and scale the gradient for mtp loss..

        Args:
            grad_output (torch.Tensor): The gradient of the output.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The gradient of the output, scaled mtp loss
                                               gradient.
        """
        (mtp_loss,) = ctx.saved_tensors
        mtp_loss_backward_scale = MTPLossAutoScaler.main_loss_backward_scale
        scaled_mtp_loss_grad = torch.ones_like(mtp_loss) * mtp_loss_backward_scale
        return grad_output, scaled_mtp_loss_grad

    @staticmethod
    def set_loss_scale(scale: torch.Tensor):
        """set the scale of the mtp loss.

        Args:
            scale (torch.Tensor): The scale value to set. Please ensure that the scale passed in
                                  matches the scale of the main_loss.
        """
        MTPLossAutoScaler.main_loss_backward_scale = scale


class _MTPHeadGradInjector(torch.autograd.Function):
    """Route a gradient that was already computed for an MTP head input into the main graph.

    Used by ``mtp_loss_early_backward``: the head's projection + loss + backward have already
    run, producing ``head_grad`` for the (detached) head input. This node is a no-op in forward
    and, in backward, hands ``head_grad`` to ``head_hidden`` so it flows into the MTP layers and
    the main model exactly as the deferred path would have delivered it.
    """

    @staticmethod
    def forward(ctx, output: torch.Tensor, head_hidden: torch.Tensor, head_grad: torch.Tensor):
        """Pass ``output`` through; stash the precomputed gradient for ``head_hidden``."""
        ctx.save_for_backward(head_grad)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Return the pass-through gradient and the precomputed head-input gradient."""
        (head_grad,) = ctx.saved_tensors
        return grad_output, head_grad, None


def _accepts_return_argmax(compute_language_model_loss: Callable) -> bool:
    """Whether the loss callable takes ``return_argmax`` (LanguageModule's loss does)."""
    try:
        return "return_argmax" in inspect.signature(compute_language_model_loss).parameters
    except (TypeError, ValueError):
        return False


def _roll_mtp_teacher(tensor, cp_group, packed_seq_params, cp_layout):
    """Align projected teacher logits with the next MTP depth's target positions."""
    shifted, _ = roll_tensor(
        tensor.movedim(0, -1),
        cp_group=cp_group,
        packed_seq_params=packed_seq_params,
        return_sum=False,
        cp_layout=cp_layout,
    )
    return shifted.movedim(-1, 0).contiguous()


def process_mtp_loss(
    hidden_states: Tensor,
    labels: Tensor,
    loss_mask: Optional[Tensor],
    output_layer: Callable,
    output_weight: Optional[Tensor],
    is_training: bool,
    compute_language_model_loss: Callable,
    config: TransformerConfig,
    cp_group: Optional[torch.distributed.ProcessGroup] = None,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    packed_seq_params: Optional[PackedSeqParams] = None,
    scale_logits_fn: Optional[Callable[[Tensor], Tensor]] = None,
    input_ids: Optional[Tensor] = None,
    mtp_input_mask: Optional[Tensor] = None,
    metric_avg_group: Optional[torch.distributed.ProcessGroup] = None,
    main_hidden_states: Optional[Tensor] = None,
    soft_mtp_compatible_loss: bool = False,
) -> Tensor:
    """Process Multi-Token Prediction (MTP) loss computation.

    This is a standalone function that handles MTP loss computation. It's used on the
    post_process rank to split concatenated hidden states and compute MTP losses.

    Args:
        hidden_states (Tensor): Hidden states tensor (concatenated with MTP outputs).
        labels (Tensor): Ground truth labels.
        loss_mask (Optional[Tensor]): Mask for loss computation. If None, uses all ones.
        output_layer (Callable): Output layer method to compute logits.
        output_weight (Optional[Tensor]): Optional output weight for shared embeddings.
        is_training (bool): Whether the model is in training mode.
        compute_language_model_loss (Callable): Method to compute language model loss.
        config (TransformerConfig): Model configuration containing mtp_num_layers etc.
        cp_group (Optional[ProcessGroup]): Context parallelism process group.
        tp_group (Optional[ProcessGroup]): Tensor parallelism process group.
        packed_seq_params (Optional[PackedSeqParams]): Packed sequence parameters.
        scale_logits_fn (Optional[Callable[[Tensor], Tensor]]): Optional function to
            scale logits before loss computation (e.g., MuP output scaling).
        input_ids (Optional[Tensor]): Input token IDs. Used to derive labels when
            ``labels`` is None (e.g. RL training), by rolling left to match the SFT
            label convention (``label[i] = input_id[i + 1]``). Ignored when ``labels``
            is provided.
        mtp_input_mask (Optional[Tensor]): Boolean mask over tokens that are valid as
            additional MTP conditioning inputs. The mask accumulates across prediction
            steps so a path stays masked after it reaches an invalid token.
        metric_avg_group (Optional[ProcessGroup]): Group used to average MTP logging metrics.
        main_hidden_states (Optional[Tensor]): Hidden states returned to the main model.
            Defaults to the first chunk of ``hidden_states``.
        soft_mtp_compatible_loss (bool): Caller-supplied compatibility tag confirming that
            this Soft-MTP router can reuse the main supervised next-token cross-entropy
            gradient as its teacher signal. Both paths must share the output projection,
            logit scaling, labels, loss mask and CP layout. Main-loss reduction must follow
            ``config.calculate_per_token_loss``; backward scaling must match
            ``MTPLossAutoScaler``. Must be True when Soft-MTP is active. With context
            parallelism, ``main_hidden_states`` keeps the model's boundary layout, so
            ``global_cp_layout`` must match the MTP heads' ``attention_cp_layout``.

            Set True only for ordinary supervised cross-entropy with these shared settings,
            such as the language-model loss selected by ``megatron.training.losses.build_loss_func``
            without distillation. Distillation and custom losses must leave this False.

    Returns:
        Tensor: Main-model hidden states with the MTP loss attached.
    """
    cp_group = resolve_cp_group(cp_group, packed_seq_params)
    soft_weight = config.soft_mtp_weight
    soft_mtp = soft_weight > 0 and is_training and torch.is_grad_enabled()
    if soft_mtp:
        validate_soft_mtp_config(config)
        if not soft_mtp_compatible_loss:
            raise ValueError(
                "soft_mtp_weight > 0 is not supported by this model: its caller must confirm "
                "a compatible main loss with soft_mtp_compatible_loss=True. Set soft_mtp_weight=0."
            )
        if labels is None:
            raise ValueError(
                "soft_mtp_weight > 0 requires labels; labels derived from input_ids are not "
                "supported."
            )
        if loss_mask is None:
            raise ValueError("soft_mtp_weight > 0 requires a loss mask.")
        if config.sequence_parallel and tp_group is None:
            raise ValueError(
                "soft_mtp_weight > 0 with sequence parallelism requires an explicit tp_group."
            )
        if not config.calculate_per_token_loss and cp_group is not None and cp_group.size() > 1:
            raise ValueError(
                "soft_mtp_weight > 0 with context parallelism requires "
                "calculate_per_token_loss=True."
            )
    # SoftMTPGradientRouter expects [heads, batch, sequence] weights, stacked in head order.
    # Use α * head loss weight on valid positions, zero elsewhere, for backward subtraction.
    corrections = []
    hidden_states_list = torch.chunk(hidden_states, 1 + config.mtp_num_layers, dim=0)
    hidden_states = hidden_states_list[0] if main_hidden_states is None else main_hidden_states

    # When labels are not provided (e.g. RL training), derive them from input_ids by
    # rolling left so that label[i] = input_id[i + 1], matching the SFT label format.
    derived_labels_from_input_ids = False
    if labels is None:
        if input_ids is None:
            return hidden_states
        labels, _ = roll_tensor(
            input_ids,
            shifts=-1,
            dims=-1,
            cp_group=cp_group,
            packed_seq_params=packed_seq_params,
            return_sum=False,
            cp_layout=config.attention_cp_layout,
        )
        derived_labels_from_input_ids = True

    if config.mtp_detach_heads:
        if output_weight is not None:
            output_weight = output_weight.detach()
        else:
            output_weight = output_layer.weight.detach()

    mtp_labels = labels.clone()
    if loss_mask is None:
        loss_mask = torch.ones_like(mtp_labels)
    # Soft-MTP's mean reduction requires CP size 1 (checked above) and a binary loss mask,
    # so its denominator matches the caller's integer token count. Per-token (sum-reduced)
    # losses skip this sync.
    if (
        soft_mtp
        and not config.calculate_per_token_loss
        and not bool(((loss_mask == 0) | (loss_mask == 1)).all())
    ):
        raise ValueError(
            "soft_mtp_weight > 0 with mean loss reduction requires a binary loss mask."
        )
    if derived_labels_from_input_ids:
        # input_ids has no real token beyond the sequence window, so the last rolled-in
        # label is fabricated (zeroed). Roll loss_mask in lockstep with the
        # input_ids -> labels shift so that boundary position is masked.
        loss_mask, _ = roll_tensor(
            loss_mask,
            shifts=-1,
            dims=-1,
            cp_group=cp_group,
            packed_seq_params=packed_seq_params,
            return_sum=False,
            cp_layout=config.attention_cp_layout,
        )

    # Store the original number of tokens before rolling for proper normalization
    # when calculate_per_token_loss is enabled. This ensures MTP gradients are
    # correctly scaled relative to the main loss gradients in finalize_model_grads.
    original_num_tokens = loss_mask.sum()
    cp_size = cp_group.size() if cp_group is not None else 1
    # Preserve CE-only behavior for config-like callers predating KD options.
    ce_enabled = getattr(config, "mtp_ce_loss_weight", 1.0) > 0
    kd_enabled = is_training and getattr(config, "mtp_kl_loss_weight", 0.0) > 0
    if not ce_enabled and not kd_enabled:
        if is_training:
            # HybridModel can return separate main states. Keep all MTP gradient
            # hooks active so overlapping DDP buckets receive zero gradients.
            zero_mtp_loss = sum(state.float().sum() * 0.0 for state in hidden_states_list[1:])
            hidden_states = hidden_states + zero_mtp_loss.to(hidden_states.dtype)
        return hidden_states
    if kd_enabled:
        # Project before shifting: sequence-parallel projection gathers sequence rows.
        # The first chunk uses the MTP CP layout, unlike an optional main_hidden_states.
        with torch.no_grad():
            activation_buffer = getattr(output_layer, "embedding_activation_buffer", None)
            buffered = len(activation_buffer) if activation_buffer is not None else 0
            try:
                teacher_logits, _ = output_layer(
                    hidden_states_list[0].detach(),
                    weight=output_weight,
                    runtime_gather_output=False,
                )
            finally:
                # No teacher backward will consume deferred embedding wgrad activations.
                if activation_buffer is not None:
                    del activation_buffer[buffered:]
            if scale_logits_fn is not None:
                teacher_logits = scale_logits_fn(teacher_logits)
            teacher_normalizer = vocab_parallel_log_normalizer(
                teacher_logits, config.mtp_kd_logit_temperature, tp_group
            )
    if soft_mtp:
        # Undo only the token-count division; preserve loss scaling and microbatch averaging.
        if config.calculate_per_token_loss:
            # Per-token (sum-reduced) main losses have no denominator to undo.
            soft_source_count = None
        else:
            # Mean loss: undo division by max(N0, 1), matching the caller's empty-loss clamp.
            # Count in FP32 because BF16 can round 857 to 856.
            soft_source_count = loss_mask.sum(dtype=torch.float32).clamp(min=1)

    cumulative_mtp_input_mask = None
    rolled_num_tokens = original_num_tokens
    # LanguageModule's loss can return the argmax of the logits from its cross entropy, which
    # spares the acceptance metric a pass over them.
    loss_returns_argmax = is_training and _accepts_return_argmax(compute_language_model_loss)
    if mtp_input_mask is not None:
        assert mtp_input_mask.shape == loss_mask.shape, (
            f"mtp_input_mask shape {mtp_input_mask.shape} must match "
            f"loss_mask shape {loss_mask.shape}"
        )
        mtp_input_mask = mtp_input_mask.to(dtype=torch.bool)

    def _mtp_head_loss(
        mtp_layer_number: int, head_hidden: Tensor, head_labels: Tensor, layer_loss_mask: Tensor
    ):
        """Project one MTP depth to the vocabulary and compute its masked per-token loss.

        Returns the masked loss, acceptance counts, and detached CE/KL sums.
        ``correct``/``total`` are None when not training. All [s, b, v] allocations for
        one head lives here so ``mtp_loss_early_backward`` can run and release it as a unit.
        """
        mtp_logits, _ = output_layer(head_hidden, weight=output_weight, runtime_gather_output=False)
        if scale_logits_fn is not None:
            mtp_logits = scale_logits_fn(mtp_logits)
        if is_observing_tensor("mtp_logits"):
            observe_tensor(
                output_layer,
                f"mtp_logits.{mtp_layer_number}",
                "mtp_logits",
                mtp_logits,
                tp_shard_dim=-1,
                sequence_dim=0,
                batch_dim=1,
            )
        mtp_preds = None
        ce_loss = kd_loss = None
        if ce_enabled:
            # Native CE may overwrite its input; KD backward needs the original logits.
            ce_logits = mtp_logits.clone() if kd_enabled else mtp_logits
            if loss_returns_argmax:
                ce_loss, mtp_preds = compute_language_model_loss(
                    head_labels, ce_logits, return_argmax=True
                )
            else:
                ce_loss = compute_language_model_loss(head_labels, ce_logits)
            ce_loss = layer_loss_mask * ce_loss
        if kd_enabled:
            kd_loss = (
                vocab_parallel_kl_div(
                    mtp_logits,
                    teacher_logits,
                    config.mtp_kd_logit_temperature,
                    tp_group,
                    teacher_normalizer,
                    loss_scale=config.mtp_kd_loss_scale,
                ).transpose(0, 1)
                * layer_loss_mask
            )
        head_loss = (
            getattr(config, "mtp_ce_loss_weight", 1.0) * ce_loss if ce_loss is not None else 0
        )
        if kd_loss is not None:
            head_loss = head_loss + config.mtp_kl_loss_weight * kd_loss
        correct = total = None
        if is_training:
            correct, total = _compute_mtp_acceptance_counts(
                mtp_logits, head_labels, layer_loss_mask, tp_group=tp_group, preds=mtp_preds
            )
        # Only detached scalars escape with the loss, including during early backward.
        return (
            head_loss,
            correct,
            total,
            ce_loss.detach().sum() if ce_loss is not None else None,
            kd_loss.detach().sum() if kd_loss is not None else None,
        )

    # Early backward: fwd(head) -> bwd(head) per depth so at most one head's logits/softmax is
    # resident at a time. Needs a live graph and cannot run inside CUDA-graph capture/warmup.
    early_backward = False
    if getattr(config, "mtp_loss_early_backward", False) and torch.is_grad_enabled():
        from megatron.core.transformer.cuda_graphs import is_graph_capturing, is_graph_warmup

        early_backward = not (is_graph_capturing() or is_graph_warmup())

    for mtp_layer_number in range(config.mtp_num_layers):
        if config.attention_cp_layout == "contiguous":
            mtp_labels, loss_mask, mtp_input_mask = roll_contiguous_fields(
                (mtp_labels, loss_mask, mtp_input_mask), cp_group, packed_seq_params
            )
            layer_loss_mask = loss_mask
            if mtp_input_mask is not None:
                cumulative_mtp_input_mask = (
                    mtp_input_mask
                    if cumulative_mtp_input_mask is None
                    else cumulative_mtp_input_mask & mtp_input_mask
                )
                layer_loss_mask = loss_mask * cumulative_mtp_input_mask
            num_tokens = layer_loss_mask.sum()
        else:
            mtp_labels, _ = roll_tensor(
                mtp_labels,
                shifts=-1,
                dims=-1,
                cp_group=cp_group,
                packed_seq_params=packed_seq_params,
                return_sum=False,
            )
            if mtp_input_mask is not None:
                # Each MTP step consumes one additional token. Accumulate validity so
                # one invalid conditioning token also masks every later step on that path.
                mask_metadata = torch.cat(
                    (loss_mask, mtp_input_mask.to(dtype=loss_mask.dtype)), dim=0
                )
                mask_metadata, _ = roll_tensor(
                    mask_metadata,
                    shifts=-1,
                    dims=-1,
                    cp_group=cp_group,
                    packed_seq_params=packed_seq_params,
                    return_sum=False,
                )
                loss_mask, mtp_input_mask = mask_metadata.chunk(2, dim=0)
                mtp_input_mask = mtp_input_mask.to(dtype=torch.bool)
                if cumulative_mtp_input_mask is None:
                    cumulative_mtp_input_mask = mtp_input_mask
                else:
                    cumulative_mtp_input_mask = cumulative_mtp_input_mask & mtp_input_mask
                layer_loss_mask = loss_mask * cumulative_mtp_input_mask
                num_tokens = layer_loss_mask.sum()
            else:
                loss_mask, rolled_num_tokens = roll_tensor(
                    loss_mask,
                    shifts=-1,
                    dims=-1,
                    cp_group=cp_group,
                    packed_seq_params=packed_seq_params,
                )
                layer_loss_mask = loss_mask
                # roll_tensor already computed this reduction. Preserve the legacy
                # no-mask fast path for all non-multimodal MTP callers.
                num_tokens = rolled_num_tokens

        if kd_enabled:
            teacher_logits = _roll_mtp_teacher(
                teacher_logits, cp_group, packed_seq_params, config.attention_cp_layout
            )
            teacher_normalizer = _roll_mtp_teacher(
                teacher_normalizer, cp_group, packed_seq_params, config.attention_cp_layout
            )

        head_hidden = hidden_states_list[mtp_layer_number + 1]
        # In early-backward mode the head runs on a detached leaf so its backward stops at the
        # head input; the resulting gradient is re-injected into the main graph below.
        head_input = head_hidden.detach().requires_grad_(True) if early_backward else head_hidden
        mtp_loss, correct, total, ce_sum, kd_sum = _mtp_head_loss(
            mtp_layer_number, head_input, mtp_labels, layer_loss_mask
        )

        # CP ranks own disjoint parts of the same examples. Use their combined
        # counts so moving a target across a CP boundary cannot change its weight,
        # including when a rank has no LM targets but receives a rolled MTP target.
        if cp_size > 1:
            token_counts = torch.stack((original_num_tokens, num_tokens))
            torch.distributed.all_reduce(
                token_counts, op=torch.distributed.ReduceOp.SUM, group=cp_group
            )
            normalization_original_tokens, normalization_tokens = token_counts.unbind()
        else:
            normalization_original_tokens = original_num_tokens
            normalization_tokens = num_tokens
        safe_normalization_tokens = normalization_tokens.clamp(min=1)

        if is_training:
            # Logging only: detach so nothing here keeps this head's graph alive.
            combined_sum = getattr(config, "mtp_ce_loss_weight", 1.0) * ce_sum if ce_enabled else 0
            if kd_enabled:
                combined_sum = combined_sum + config.mtp_kl_loss_weight * kd_sum
            mtp_loss_for_log = combined_sum
            ce_loss_for_log = ce_sum if ce_enabled else None
            if not config.calculate_per_token_loss:
                mtp_loss_for_log = (
                    mtp_loss_for_log * (normalization_tokens > 0).to(mtp_loss.dtype) * cp_size
                ) / safe_normalization_tokens
                if ce_loss_for_log is not None:
                    ce_loss_for_log = (
                        ce_loss_for_log * (normalization_tokens > 0).to(mtp_loss.dtype) * cp_size
                    ) / safe_normalization_tokens

            if metric_avg_group is None:
                # Compatibility fallback for callers that have not migrated to explicit groups.
                metric_avg_group = parallel_state.get_data_parallel_group(
                    with_context_parallel=True
                )
            MTPLossLoggingHelper.save_metrics_to_tracker(
                mtp_loss_for_log,
                correct,
                total,
                mtp_layer_number,
                config.mtp_num_layers,
                avg_group=metric_avg_group,
                ce_loss=ce_loss_for_log,
                num_tokens=num_tokens if config.calculate_per_token_loss else None,
            )
            if kd_enabled:
                MTPLossLoggingHelper.save_kd_loss_to_tracker(
                    kd_sum, num_tokens, mtp_layer_number, config.mtp_num_layers, metric_avg_group
                )
        mtp_loss_scale = config.mtp_loss_scaling_factor / config.mtp_num_layers
        # Normalize each masked MTP head loss: mtp_loss_normalized = c_k * mtp_loss.
        # N0 is the main mask sum; Nk is this head's shifted/conditioned mask sum.
        # With base = mtp_loss_scale = lambda / K (overall MTP weight / number of heads):
        #   summed:    c_k = base
        #   per-token: c_k = base * N0 / max(Nk, 1)  (counts summed over CP)
        #   mean:      c_k = base * CP / max(Nk, 1)  (counts summed over CP; Soft-MTP needs CP=1)

        # The head loss always keeps these standard expressions, so with Soft-MTP its forward
        # value and hard-label gradients match standard MTP bit for bit. The router's
        # correction uses c_k, computed separately and equal up to rounding. See "Multi-Token
        # Prediction Done Right", Appendix B.5: https://arxiv.org/abs/2610.38331
        # The router undoes any main-loss mean via soft_source_count, then subtracts
        # α * c_k times the aligned NTP gradient, preserving shared backward scaling.
        if config.calculate_per_token_loss and getattr(
            config, "mtp_normalize_loss_by_main_tokens", False
        ):
            # Case 1: summed loss, normalized later by the global main-token count.
            # Preserve the loss as a sum. Gradient finalization divides the accumulated main
            # and MTP gradients once by the global main-loss token count, making the result
            # invariant to rank and microbatch partitioning.
            mtp_loss_normalized = mtp_loss_scale * mtp_loss
            if soft_mtp:
                head_loss_coefficient = mtp_loss.new_full((), mtp_loss_scale)
        elif config.calculate_per_token_loss:
            # Case 2: per-token loss, adjusted by the CP-summed main/head token ratio.
            # finalize_model_grads divides by the global main-loss token count.
            # Use the CP-wide main/MTP ratio for this logical microbatch. Keep
            # local counts unchanged for logging, which sums them over DP+CP.
            # This preserves CP partition invariance, not a global MTP-token mean
            # across different DP microbatches with different main/MTP ratios.
            mtp_loss_normalized = (
                mtp_loss_scale
                * mtp_loss
                * (normalization_original_tokens / safe_normalization_tokens)
            )
            if soft_mtp:
                # Form the ratio in the count dtype before casting, preserving its rounding.
                head_loss_coefficient = mtp_loss_scale * (
                    normalization_original_tokens / safe_normalization_tokens
                ).to(mtp_loss.dtype)
        else:
            # Case 3: mean loss, divided by this head's CP-wide valid-token count.
            # The legacy path averages parameter gradients over DP and CP.
            # Compensate the CP average when using a CP-wide denominator.
            mtp_loss_normalized = mtp_loss_scale * cp_size * mtp_loss / safe_normalization_tokens
            if soft_mtp:
                # Soft-MTP rejects mean reduction with CP > 1, so cp_size is 1 here.
                head_loss_coefficient = (
                    mtp_loss_scale * cp_size / safe_normalization_tokens.to(mtp_loss.dtype)
                )

        if soft_mtp:
            # Save α * head loss weight at valid positions for the router's correction.
            # Use a boolean mask: the NTP gradient already contains the target's loss-mask weight.
            # Multiplying by 0.5 again, for example, would turn that target's weight into 0.25.
            corrections.append(soft_weight * head_loss_coefficient * (layer_loss_mask != 0))

        if early_backward:
            # Same upstream gradient MTPLossAutoScaler.backward would supply, applied now. This
            # frees this head's logits/softmax and accumulates the output-layer weight gradient
            # before the next head (or the main head) allocates its own logits.
            torch.autograd.backward(
                mtp_loss_normalized,
                torch.ones_like(mtp_loss_normalized) * MTPLossAutoScaler.main_loss_backward_scale,
            )
            head_grad = head_input.grad
            head_input.grad = None
            del mtp_loss, mtp_loss_normalized, head_input
            hidden_states = _MTPHeadGradInjector.apply(hidden_states, head_hidden, head_grad)
        else:
            hidden_states = MTPLossAutoScaler.apply(hidden_states, mtp_loss_normalized)

    if soft_mtp:
        # Attach last, so this node sees only the main cross-entropy gradient. Route it to the
        # live head states. Early backward is rejected above (not validated with the router yet).
        # For 1-based head k, logical positions i (MTP) and i+k (NTP) share target i+k+1.
        # The router repeats this label roll k times to align their stored positions.
        roll = partial(
            _roll_soft_mtp_gradient,
            cp_group=cp_group,
            packed_seq_params=packed_seq_params,
            cp_layout=config.attention_cp_layout,
        )
        hidden_states = SoftMTPGradientRouter.apply(
            hidden_states,
            torch.stack(corrections),
            soft_source_count,
            roll,
            tp_group if config.sequence_parallel else None,
            *hidden_states_list[1:],
        )
    return hidden_states


def _roll_soft_mtp_gradient(
    gradient: Tensor,
    cp_group: Optional[torch.distributed.ProcessGroup],
    packed_seq_params: Optional[PackedSeqParams],
    cp_layout: CPLayout,
) -> Tensor:
    """Shift the teacher-gradient copy left once, using the MTP label alignment.

    For 1-based head depth k and logical sequence position i, the MTP target is
    token i+k+1. NTP predicts that token at position i+k. After k rolls, its
    teacher gradient reaches the head's stored position i.
    Only the teacher copy is shifted; the original NTP gradient stays unchanged.
    Document boundaries and CP layout follow the same roll as the labels.
    """
    rolled, _ = roll_tensor(
        gradient,
        shifts=-1,
        dims=-1,
        cp_group=cp_group,
        packed_seq_params=packed_seq_params,
        return_sum=False,
        cp_layout=cp_layout,
    )
    return rolled


class MultiTokenPredictionLayer(MegatronModule):
    """The implementation for Multi-Token Prediction (MTP) which extends
    the prediction scope to multiple future tokens at each position.

    This MTP implementation sequentially predict additional tokens and keep the complete
    causal chain at each prediction depth, by using D sequential modules to predict
    D additional tokens.

    The k-th MTP module consists of a shared embedding layer, a projection matrix,
    a Transformer block, and a shared output head.

    For the i-th input token at the (k - 1)-th prediction depth, we first combine
    the representation of the i-th token and the embedding of the (i + K)-th token with
    the linear projection. The combined serves as the input of the Transformer block at
    the k-th depth to produce the output representation.

    For more information, refer to DeepSeek-V3 Technical Report
    https://arxiv.org/pdf/2412.19437.pdf
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: MultiTokenPredictionLayerSubmodules,
        layer_number: int = 1,
        vp_stage: Optional[int] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        # For hybrid path - architecture and submodules to build inner layers directly
        mtp_layer_pattern: Optional[str] = None,
        hybrid_submodules: Optional[HybridStackSubmodules] = None,
        mamba_submodules: Optional[HybridStackSubmodules] = None,
        hash_moe_layer_threshold: Optional[int] = None,
        name: str | None = None,
        mtp_layer_config_list: Optional[Sequence[TransformerConfig]] = None,
    ):
        """
        Args:
            name (str | None): module instance name passed top-down from its paranet module
        """
        if config.keep_mtp_in_bf16:
            config = deepcopy(config)
            config.fp4 = None
            config.fp8 = None
        super().__init__(config=config)
        if mamba_submodules is not None:
            if hybrid_submodules is not None:
                raise ValueError(
                    "Cannot specify both hybrid_submodules and mamba_submodules. "
                    "mamba_submodules has been deprecated; use hybrid_submodules instead."
                )
            warnings.warn(
                "mamba_submodules has been deprecated. Use hybrid_submodules instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            hybrid_submodules = mamba_submodules
        if mtp_layer_pattern is not None and mtp_layer_config_list is not None:
            raise ValueError(
                "Exactly one of mtp_layer_pattern or mtp_layer_config_list may be provided"
            )
        if mtp_layer_pattern is not None:
            from megatron.core.models.hybrid.hybrid_layer_allocation import validate_segment_layers

            mtp_layer_config_list = validate_segment_layers(mtp_layer_pattern, self.config)
        self.mtp_layer_config_list = (
            tuple(mtp_layer_config_list) if mtp_layer_config_list is not None else None
        )
        self.is_hybrid_mtp = self.mtp_layer_config_list is not None
        if self.is_hybrid_mtp and not self.mtp_layer_config_list:
            raise ValueError("Hybrid MTP layer config list must be non-empty")
        if self.is_hybrid_mtp and hybrid_submodules is None:
            raise ValueError(
                "Hybrid MTP requires hybrid_submodules with either mtp_layer_pattern "
                "or mtp_layer_config_list"
            )
        if self.config.enable_mhc_connections and (
            not self.is_hybrid_mtp or hybrid_submodules is None
        ):
            raise ValueError(
                "Multi-token prediction with hyper connections requires the HybridModel "
                "MTP contract: hybrid layer configuration and hybrid_submodules must be provided."
            )
        self.sequence_parallel = config.sequence_parallel
        self.submodules = submodules
        self.layer_number = layer_number + get_mtp_layer_offset(
            self.config, vp_stage, pp_rank=pg_collection.pp.rank()
        )
        self.vp_stage = vp_stage
        self.cp_group = pg_collection.cp
        self.tp_group = pg_collection.tp if pg_collection is not None else None
        self.mhc_enabled = self.config.enable_mhc_connections

        # Validate attention mask type if using transformer-based inner layers
        if self.submodules.mtp_model_layer is not None and hasattr(
            self.submodules.mtp_model_layer, 'submodules'
        ):
            from megatron.core.models.hybrid.hybrid_block import HybridStackSubmodules
            from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules

            layer_submodules = None
            if isinstance(self.submodules.mtp_model_layer.submodules, HybridStackSubmodules):
                attention_layer_spec = self.submodules.mtp_model_layer.submodules.attention_layer
                if hasattr(attention_layer_spec, 'submodules'):
                    assert isinstance(attention_layer_spec.submodules, TransformerLayerSubmodules)
                    layer_submodules = attention_layer_spec.submodules
            elif isinstance(self.submodules.mtp_model_layer.submodules, TransformerLayerSubmodules):
                layer_submodules = self.submodules.mtp_model_layer.submodules
            else:
                raise ValueError(
                    "Unsupported mtp_model_layer submodules type for attention mask validation."
                )
            if layer_submodules:
                self_attention_spec = layer_submodules.self_attention
                attn_mask_type = self_attention_spec.params.get('attn_mask_type', '')
                assert attn_mask_type in SUPPORTED_ATTN_MASK, (
                    f"Multi-Token Prediction (MTP) is not yet supported with "
                    f"{attn_mask_type} attention mask type. "
                    f"The supported attention mask types are {SUPPORTED_ATTN_MASK}."
                )

        self.enorm = self.submodules.enorm(
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        self.hnorm = self.submodules.hnorm(
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        if self.mhc_enabled:
            projection_kwargs = {
                "config": self.config,
                "init_method": self.config.init_method,
                "gather_output": False,
                "bias": False,
                "skip_bias_add": False,
                "is_expert": False,
                "tp_group": pg_collection.tp if pg_collection is not None else None,
                # Pass the collection, not just tp: the linear reads its GTP axis from it.
                # With only tp_group it falls back to the MPU globals, which a MIMO run
                # never creates, and the projection is then silently built unsharded.
                "pg_collection": pg_collection,
            }
            self.e_proj = build_module(
                self.submodules.e_proj,
                self.config.hidden_size,
                self.config.hidden_size,
                tp_comm_buffer_name="mtp_e_proj",
                name=(name + ".e_proj") if name is not None else None,
                **projection_kwargs,
            )
            self.h_proj = build_module(
                self.submodules.h_proj,
                self.config.hidden_size,
                self.config.hidden_size,
                tp_comm_buffer_name="mtp_h_proj",
                name=(name + ".h_proj") if name is not None else None,
                **projection_kwargs,
            )
            self.eh_proj = None
        else:
            # Combine each hidden state with the corresponding future-token embedding.
            self.eh_proj = build_module(
                self.submodules.eh_proj,
                self.config.hidden_size * 2,
                self.config.hidden_size,
                config=self.config,
                init_method=self.config.init_method,
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name="mtp_eh_proj",
                tp_group=pg_collection.tp if pg_collection is not None else None,
                # Same reason as projection_kwargs above: the GTP axis comes from the
                # collection, and tp_group alone leaves it to the MPU fallback.
                pg_collection=pg_collection,
                name=(name + ".eh_proj") if name is not None else None,
            )
            self.e_proj = None
            self.h_proj = None
            # eh_proj's input all-gather reuses the shared "tp" symmetric buffer right
            # after the preceding layer's all-gather (the fused rs-add-norm-ag terminates
            # with one, as does the previous MTP step's output all-gather), so it must
            # barrier before overwriting. Only the inference-optimized linear implements
            # this all-gather; other eh_proj impls have no such buffer to guard.
            if is_inference_column_parallel_linear(self.eh_proj):
                self.eh_proj.set_barrier_before_all_gather(True)

        # Build inner layers: two possible paths
        # 1. Hybrid path: use HybridStack for hybrid architecture support
        # 2. GPT path: single TransformerLayer
        if self.is_hybrid_mtp:
            from megatron.core.models.hybrid.hybrid_block import HybridStack
            from megatron.core.models.hybrid.hybrid_layer_allocation import (
                clone_hybrid_layer_config_list,
            )

            layer_config_list = clone_hybrid_layer_config_list(self.mtp_layer_config_list)
            for layer_config in layer_config_list:
                layer_config.num_layers = self.config.num_layers
                layer_config.mtp_num_layers = self.config.mtp_num_layers
                layer_config.mtp_use_repeated_layer = self.config.mtp_use_repeated_layer
                if self.config.keep_mtp_in_bf16:
                    layer_config.fp4 = None
                    layer_config.fp8 = None
            stack_config = self.config
            if self.config.moe_shortcut_disable_mtp:
                # The stack groups its layers from its own config, and each layer reads its
                # layer config, so both drop shortcut MoE. The decoder's config is untouched.
                stack_config = copy(self.config)
                for shortcut_config in (stack_config, *layer_config_list):
                    shortcut_config.moe_shortcut_connection = False
                    shortcut_config.moe_shortcut_parallel = False
                    shortcut_config.moe_shortcut_post_norm = False
            self.mtp_model_layer = HybridStack(
                config=stack_config,
                submodules=hybrid_submodules,
                layer_config_list=layer_config_list,
                pp_layer_offset=0,
                pre_process=True,  # Always receives input from eh_proj
                post_layer_norm=False,  # MTP has its own final_layernorm
                post_process=True,  # MTP layer is self-contained
                pg_collection=pg_collection,
                is_mtp_layer=True,
                boundary_layout=self.config.attention_cp_layout,
                mtp_layer_number=self.layer_number,
                hash_moe_layer_threshold=hash_moe_layer_threshold,
                name=(name + ".mtp_model_layer") if name is not None else None,
            )
        elif self.config.mtp_num_layers is not None:
            # GPT path: Uses the transformer block spec for MTP layer
            # MTP inner layers use their own layer numbering (self.layer_number = 1, 2, etc.)
            # rather than continuing from decoder layer numbers. This is consistent with the
            # Mamba path and ensures proper aux loss tracking in router.py.
            self.mtp_model_layer = build_module(
                self.submodules.mtp_model_layer,
                config=self.config,
                vp_stage=self.vp_stage,
                layer_number=self.layer_number,
                is_mtp_layer=True,
                pg_collection=pg_collection,
                name=(name + ".mtp_model_layer") if name is not None else None,
            )

        # The MTP inner block's first all-gather reuses the same "tp" symmetric buffer
        # that _concat_embeddings' output all-gather just wrote, with no reduce-scatter in
        # between, so it must barrier before overwriting. Later all-gathers in the inner
        # block are each preceded by a reduce-scatter and need no barrier. modules() yields
        # in forward order, so the first inference column-parallel linear is that all-gather.
        if self.is_hybrid_mtp:
            # Hybrid path: HybridStack of layers.
            first_inner_layer = self.mtp_model_layer.layers[0]
        else:
            # GPT path: single TransformerLayer.
            first_inner_layer = self.mtp_model_layer

        for module in first_inner_layer.modules():
            if is_inference_column_parallel_linear(module):
                module.set_barrier_before_all_gather(True)
                break

        self.final_layernorm = self.submodules.layer_norm(
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )
        if self.mhc_enabled:
            hc_mult = self.config.mhc_num_residual_streams
            hc_dim = self.config.hidden_size * hc_mult
            if self.config.mhc_learned_output_contract:
                self.hc_head_fn = mark_keep_in_fp32(nn.Parameter(torch.randn(hc_mult, hc_dim)))
                self.hc_head_base = mark_keep_in_fp32(nn.Parameter(torch.zeros(hc_mult)))
                self.hc_head_scale = mark_keep_in_fp32(nn.Parameter(torch.ones(1)))
                nn.init.xavier_uniform_(self.hc_head_fn)
                if self.config.sequence_parallel:
                    setattr(self.hc_head_fn, "sequence_parallel", True)
                    setattr(self.hc_head_base, "sequence_parallel", True)
                    setattr(self.hc_head_scale, "sequence_parallel", True)
        self.offload_context = nullcontext()

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
        forward_grad_enabled: bool | None = None,
    ) -> float:
        """Count the inner layer and this depth's norms and embedding projection."""
        hidden_size = self.config.hidden_size
        streams = self.config.mhc_num_residual_streams if self.config.enable_mhc_connections else 1
        # Embed and normalize the token once, process each hidden stream, then normalize
        # the contracted output once before the vocabulary head.
        norm_width = (2 + streams) * hidden_size
        projection_width = (1 + streams) * hidden_size**2
        return estimate_layer_flops(
            self.mtp_model_layer,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            include_backward=include_backward,
            forward_grad_enabled=forward_grad_enabled,
        ) + (6 if include_backward else 2) * total_real_tokens_in_batch * (
            norm_width + projection_width
        )

    def get_inner_quantization_context(self) -> AbstractContextManager:
        """Return the quantization context for fine-grained MTP execution."""
        if self.config.fp8 and self.config.fp8_recipe != Fp8Recipe.delayed:
            return get_fp8_context(self.config)
        if self.config.fp4:
            return get_fp4_context(self.config)
        return nullcontext()

    def _get_embeddings(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        embedding: Callable,
        hidden_states: torch.Tensor,
        packed_seq_params: Optional[PackedSeqParams] = None,
        padding_mask: Optional[torch.Tensor] = None,
        mtp_input_mask: Optional[torch.Tensor] = None,
    ):
        """
        Preprocesses input data for the Multi-Token Prediction (MTP) layers.

        This function computes the decoder input and sends updated input_ids and position_ids to
        the next layer.

        Args:
            input_ids (torch.Tensor): The input token IDs.
            position_ids (torch.Tensor): The position IDs corresponding to the input tokens.
            embedding (Callable): The embedding module
                from gpt model to compute the decoder input.
            hidden_states (torch.Tensor): hidden states tensor of shape [s, b, h] where s is the
                sequence length, b is the batch size, and h is the hidden size.
            packed_seq_params (PackedSeqParams): Parameters for packed sequence processing.
            padding_mask (torch.Tensor, optional): Padding flags of shape [b, s/tp] with
                sequence parallelism, otherwise [b, s]. True marks padding.
            mtp_input_mask (torch.Tensor, optional): Mask of conditioning tokens backed by
                regular token embeddings. Shape: [b, s].
        """
        cp_group = resolve_cp_group(self.cp_group, packed_seq_params)

        if mtp_input_mask is not None:
            assert mtp_input_mask.shape == input_ids.shape, (
                f"mtp_input_mask shape {mtp_input_mask.shape} must match "
                f"input_ids shape {input_ids.shape}"
            )
        if padding_mask is not None and self.config.sequence_parallel:
            # The mask is SP-sharded, while IDs and CP metadata cover the full
            # CP-local sequence. Restore that sequence before either layout's roll.
            padding_mask = gather_from_sequence_parallel_region(
                padding_mask.transpose(0, 1).contiguous(),
                tensor_parallel_output_grad=False,
                group=self.tp_group,
            ).transpose(0, 1)
        if self.config.attention_cp_layout == "contiguous":
            input_ids, position_ids, padding_mask, mtp_input_mask = roll_contiguous_fields(
                (input_ids, position_ids, padding_mask, mtp_input_mask),
                cp_group,
                packed_seq_params,
                fill_values=(0, 0, True, False),
            )
            if mtp_input_mask is not None:
                mtp_input_mask = mtp_input_mask.to(dtype=torch.bool)
        else:
            if mtp_input_mask is None:
                input_ids, _ = roll_tensor(
                    input_ids,
                    shifts=-1,
                    dims=-1,
                    cp_group=cp_group,
                    packed_seq_params=packed_seq_params,
                    return_sum=False,
                )
            else:
                # Roll IDs and validity together so CP performs one boundary exchange.
                token_metadata = torch.cat(
                    (input_ids, mtp_input_mask.to(dtype=input_ids.dtype)), dim=0
                )
                token_metadata, _ = roll_tensor(
                    token_metadata,
                    shifts=-1,
                    dims=-1,
                    cp_group=cp_group,
                    packed_seq_params=packed_seq_params,
                    return_sum=False,
                )
                input_ids, mtp_input_mask = token_metadata.chunk(2, dim=0)
                mtp_input_mask = mtp_input_mask.to(dtype=torch.bool)
            position_ids, _ = roll_tensor(
                position_ids,
                shifts=-1,
                dims=-1,
                cp_group=cp_group,
                packed_seq_params=packed_seq_params,
                return_sum=False,
            )
            if padding_mask is not None:
                # Roll validity so zero-filled sequence ends remain padding.
                valid_mask, _ = roll_tensor(
                    ~padding_mask,
                    shifts=-1,
                    dims=-1,
                    cp_group=cp_group,
                    packed_seq_params=packed_seq_params,
                    return_sum=False,
                )
                padding_mask = ~valid_mask
        if padding_mask is not None and self.config.sequence_parallel:
            padding_mask = (
                scatter_to_sequence_parallel_region(
                    padding_mask.transpose(0, 1).contiguous(), group=self.tp_group
                )
                .transpose(0, 1)
                .contiguous()
            )
        # embedding
        decoder_input = embedding(input_ids=input_ids, position_ids=position_ids)

        if mtp_input_mask is not None:
            # Keep invalid placeholder values in the forward pass, but prevent
            # later causal positions from updating their shared embedding rows.
            valid_decoder_input = mtp_input_mask.transpose(0, 1).unsqueeze(-1)
            decoder_input = torch.where(valid_decoder_input, decoder_input, decoder_input.detach())

        # Mirror the scatter in the model's own forward (see hybrid_model.py:
        # "the embedding skips SP scatter for models whose outer wrapper
        # scatters instead"). Multimodal LMs build LanguageModelEmbedding with
        # scatter_to_sequence_parallel=False so they can insert media into a
        # full-length embedding before scattering. The MTP block calls the
        # embedding directly and so must apply the same scatter, otherwise
        # decoder_input stays full-length while the backbone hidden_states
        # arrive sequence-parallel sharded and _concat_embeddings fails.
        if self.config.sequence_parallel and not getattr(
            embedding, "scatter_to_sequence_parallel", True
        ):
            decoder_input = scatter_to_sequence_parallel_region(decoder_input, group=self.tp_group)

        if self.config.mtp_detach_heads:
            decoder_input = decoder_input.detach()

        hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)
        # make_viewless_tensor no-ops when hidden_states is not a view (_base is None),
        # which happens after detach() with mtp_detach_heads. Activation
        # checkpointing (CheckpointFunction.apply) requires at least one input tensor
        # with requires_grad=True to produce a differentiable output, so we ensure it
        # here to maintain gradient flow to MTP layer parameters.
        if not hidden_states.requires_grad:
            hidden_states.requires_grad_(True)

        return (input_ids, position_ids, padding_mask, mtp_input_mask, decoder_input, hidden_states)

    def _get_precomputed_embeddings(self, decoder_input: torch.Tensor, hidden_states: torch.Tensor):
        """Prepare externally composed embeddings for an MTP depth."""
        row_norms = decoder_input.norm(dim=-1)
        zero_norm_mask = row_norms < 1e-6
        if zero_norm_mask.any():
            non_zero_mask = ~zero_norm_mask
            if non_zero_mask.any():
                fill_embedding = decoder_input[non_zero_mask].mean(dim=0)
                decoder_input = decoder_input.clone()
                decoder_input[zero_norm_mask] = fill_embedding

        if self.config.mtp_detach_heads:
            decoder_input = decoder_input.detach()

        hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)
        if not hidden_states.requires_grad:
            hidden_states.requires_grad_(True)

        return decoder_input, hidden_states

    def _concat_embeddings(self, hidden_states: torch.Tensor, decoder_input: torch.Tensor):
        """
        Concatenate the tokens before sending to transformer layer.
        """
        decoder_input = apply_module(self.enorm)(decoder_input)
        decoder_input = make_viewless_tensor(inp=decoder_input, requires_grad=True, keep_graph=True)
        if self.mhc_enabled:
            n = self.config.mhc_num_residual_streams
            h = self.config.hidden_size
            seq_len, batch_size, _ = hidden_states.shape
            hidden_streams = hidden_states.view(seq_len, batch_size, n, h)
            hidden_streams = apply_module(self.hnorm)(hidden_streams)
            hidden_streams = make_viewless_tensor(
                inp=hidden_streams, requires_grad=True, keep_graph=True
            )
            embedded, _ = self.e_proj(decoder_input)
            embedded = gather_from_tensor_model_parallel_region(embedded, group=self.tp_group)
            projected_hidden, _ = self.h_proj(hidden_streams)
            projected_hidden = gather_from_tensor_model_parallel_region(
                projected_hidden, group=self.tp_group
            )
            seq_len, batch_size, n, h = projected_hidden.shape
            embedded = embedded.unsqueeze(2).expand(seq_len, batch_size, n, h)
            hidden_states = (embedded + projected_hidden).reshape(seq_len, batch_size, n * h)
            if self.sequence_parallel:
                hidden_states = scatter_to_sequence_parallel_region(
                    hidden_states, group=self.tp_group
                )
        else:
            hidden_states = apply_module(self.hnorm)(hidden_states)
            hidden_states = make_viewless_tensor(
                inp=hidden_states, requires_grad=True, keep_graph=True
            )
            hidden_states = cat_last_dim(decoder_input, hidden_states)
            hidden_states, _ = self.eh_proj(hidden_states)
            if InferenceMode.is_active():
                hidden_states = inference_all_gather_from_tensor_model_parallel_region(
                    hidden_states, self.tp_group, self.config, barrier_before=True
                )
            else:
                hidden_states = gather_from_tensor_model_parallel_region(
                    hidden_states, group=self.tp_group
                )
            if self.sequence_parallel:
                hidden_states = scatter_to_sequence_parallel_region(
                    hidden_states, group=self.tp_group
                )
        return hidden_states

    def _proj_and_transformer_layer(
        self,
        hidden_states: Tensor,
        decoder_input: Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        rotary_pos_cos: Optional[torch.Tensor] = None,
        rotary_pos_sin: Optional[torch.Tensor] = None,
        attention_bias: Optional[torch.Tensor] = None,
        inference_params: Optional[InferenceParams] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[torch.Tensor] = None,
        packed_seq_params_by_layout: Optional[dict[CPLayout, PackedSeqParams | None]] = None,
        cp_layout_plan: Optional[THDCPLayoutPlan] = None,
    ) -> torch.Tensor:
        """
        Concatenates embeddings with hidden states and then applies transformer layer forward.
        """
        if self.config.sequence_parallel:
            rng_context = tensor_parallel.get_cuda_rng_tracker().fork()
        else:
            rng_context = nullcontext()

        # Unlike transformer_block.py which needs to support mixed-precision in
        # different layers, currently MTP only uses a global quantization context.
        # FP8 and FP4 are mutually exclusive.
        if self.config.fp8:
            quantization_context = get_fp8_context(self.config)
            transformer_layer_quantization_context = get_fp8_context(self.config)
        elif self.config.fp4:
            quantization_context = get_fp4_context(self.config)
            transformer_layer_quantization_context = get_fp4_context(self.config)
        else:
            quantization_context = nullcontext()
            transformer_layer_quantization_context = nullcontext()

        with rng_context:
            with quantization_context:
                hidden_states = self._concat_embeddings(hidden_states, decoder_input)

            # Use a separate quantization context for the transformer layer. This is to ensure
            # that when the transformer layer is cudagraphed, the
            # FP8GlobalStateManager.is_first_fp8_module() is True so that the fp8 weight caching
            # can be triggered correctly.
            with transformer_layer_quantization_context:
                if self.is_hybrid_mtp:
                    hidden_states = self.mtp_model_layer(
                        hidden_states=hidden_states,
                        attention_mask=attention_mask,
                        padding_mask=padding_mask,
                        rotary_pos_emb=rotary_pos_emb,
                        inference_context=inference_params,
                        packed_seq_params=packed_seq_params,
                        packed_seq_params_by_layout=packed_seq_params_by_layout,
                        cp_layout_plan=cp_layout_plan,
                    )
                else:
                    # GPT path: single TransformerLayer
                    hidden_states, _ = self.mtp_model_layer(
                        hidden_states,
                        attention_mask=attention_mask,
                        context=context,
                        context_mask=context_mask,
                        rotary_pos_emb=rotary_pos_emb,
                        rotary_pos_cos=rotary_pos_cos,
                        rotary_pos_sin=rotary_pos_sin,
                        attention_bias=attention_bias,
                        inference_context=inference_params,
                        packed_seq_params=packed_seq_params,
                        sequence_len_offset=sequence_len_offset,
                        padding_mask=padding_mask,
                    )

        if not self.mhc_enabled:
            hidden_states = self._postprocess(hidden_states)

        return hidden_states

    def _postprocess(self, hidden_states: torch.Tensor):
        """
        Postprocesses the output of the transformer layers.
        """

        if self.mhc_enabled:
            if self.config.mhc_learned_output_contract:
                hidden_states = learned_output_contract(
                    hidden_states,
                    self.hc_head_fn,
                    self.hc_head_base,
                    self.hc_head_scale,
                    self.config.mhc_num_residual_streams,
                    self.config.layernorm_epsilon,
                )
            else:
                n = self.config.mhc_num_residual_streams
                # fp32 accumulation for the stream-average contract (slime-align;
                # see HyperConnectionModule.output_contract for the rationale).
                hidden_states = (
                    hidden_states.unflatten(-1, (n, self.config.hidden_size))
                    .float()
                    .mean(dim=-2)
                    .to(hidden_states.dtype)
                )

        # Layer norm before shared head layer.
        hidden_states = apply_module(self.final_layernorm)(hidden_states)
        # TENorm produces a "viewed" tensor. This will result in schedule.py's
        # deallocate_output_tensor() throwing an error, so a viewless tensor is
        # created to prevent this.
        hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)

        return hidden_states

    def forward_single_position(
        self,
        hidden_states: Tensor,
        next_token_ids: Tensor,
        position_ids: Tensor,
        embedding: Callable,
        attention_mask: Optional[Tensor] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        rotary_pos_cos: Optional[Tensor] = None,
        rotary_pos_sin: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[Tensor] = None,
        inference_context: Optional["BaseInferenceContext"] = None,
    ) -> Tensor:
        """Forward for single positions without roll_tensor (speculative decoding).

        Unlike the regular forward which rolls input_ids to get the next token's
        embedding, this method directly takes the correct next_token_ids. This is
        used in speculative decoding where the correct next token is known after
        verification.

        Args:
            hidden_states (Tensor): Hidden states at positions of interest [N, B, H].
            next_token_ids (Tensor): The correct next token IDs [B, N].
            position_ids (Tensor): Position IDs for the next tokens [B, N].
            embedding (Callable): The embedding module.

        Returns:
            Tensor: MTP hidden states [N, B, H].
        """
        decoder_input = embedding(input_ids=next_token_ids, position_ids=position_ids)
        # As in the training forward: an embedding built without SP scatter (multimodal LMs)
        # returns all N rows while hidden_states arrive sequence-parallel sharded.
        if self.config.sequence_parallel and not getattr(
            embedding, "scatter_to_sequence_parallel", True
        ):
            decoder_input = scatter_to_sequence_parallel_region(decoder_input, group=self.tp_group)
        hidden_states = make_viewless_tensor(
            inp=hidden_states, requires_grad=False, keep_graph=False
        )
        hidden_states = self._proj_and_transformer_layer(
            hidden_states=hidden_states,
            decoder_input=decoder_input,
            attention_mask=attention_mask,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            inference_params=inference_context,
        )
        return hidden_states

    def _checkpointed_forward(
        self,
        hidden_states: Tensor,
        decoder_input: Tensor,
        attention_mask: Optional[Tensor] = None,
        padding_mask: Optional[Tensor] = None,
        context: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        rotary_pos_cos: Optional[Tensor] = None,
        rotary_pos_sin: Optional[Tensor] = None,
        attention_bias: Optional[Tensor] = None,
        inference_params: Optional[InferenceParams] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[Tensor] = None,
        packed_seq_params_by_layout: Optional[dict[CPLayout, PackedSeqParams | None]] = None,
        cp_layout_plan: Optional[THDCPLayoutPlan] = None,
    ):
        """Forward a legacy GPT MTP layer with activation recomputation.

        Mirrors ``transformer_block._checkpointed_forward``:

        * Non-tensor objects are captured by the ``custom_forward`` closure; only tensor / ``None``
          arguments flow positionally through the underlying checkpoint primitive.
        * Quantized recipes (fp8, fp4) route through ``te_checkpoint``;
          everything else uses ``tensor_parallel.checkpoint``.
        * Only ``fp8 + delayed scaling`` needs an outer quantization
          context entered before ``te_checkpoint``; see the
          ``outer_quantization_context`` block below.
        """

        assert (
            not self.is_hybrid_mtp
        ), "Hybrid MTP delegates full activation recomputation to its nested HybridStack."

        def custom_forward(
            hidden_states,
            decoder_input,
            attention_mask,
            padding_mask,
            context,
            context_mask,
            rotary_pos_emb,
            rotary_pos_cos,
            rotary_pos_sin,
            sequence_len_offset,
        ):
            return self._proj_and_transformer_layer(
                hidden_states=hidden_states,
                decoder_input=decoder_input,
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                context=context,
                context_mask=context_mask,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                attention_bias=attention_bias,
                inference_params=inference_params,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                packed_seq_params_by_layout=packed_seq_params_by_layout,
                cp_layout_plan=cp_layout_plan,
            )

        # Decide the outer quantization context, matching
        # ``transformer_block._checkpointed_forward``. Only ``fp8 + delayed
        # scaling`` needs an active context at the ``te_checkpoint`` entry
        # point: TE's ``_CheckpointFunction.forward`` samples
        # ``FP8GlobalStateManager.is_fp8_enabled()`` there to gate the
        # phase-1 amax-buffer stash that phase-2 backward looks up via
        # ``global_fp8_buffer_pos_fwd_recompute``. With fp8 only entered
        # *inside* ``_proj_and_transformer_layer``, TE samples fp8 as off,
        # phase-1 skips the stash, and phase-2 raises ``KeyError``.
        # Non-delayed fp8 recipes (MXFP8BlockScaling, Float8CurrentScaling)
        # and fp4 (NVFP4BlockScaling) treat the stash/lookup as a noop, so
        # the inner context entered inside ``_proj_and_transformer_layer``
        # is sufficient.
        if self.config.fp8 and self.config.fp8_recipe == Fp8Recipe.delayed:
            outer_quantization_context = get_fp8_context(self.config)
        else:
            outer_quantization_context = nullcontext()

        def checkpoint_handler():
            """Checkpoint ``custom_forward`` with the implementation its precision requires."""
            # tensor_parallel.checkpoint stashes args via autograd's
            # ``save_for_backward``, which only accepts tensors and ``None``.
            # Pass tensor / ``None`` args positionally and capture the
            # non-tensor objects via the ``custom_forward`` closure.
            return precision_aware_checkpoint(
                custom_forward,
                self.config,
                self.tp_group,
                hidden_states,
                decoder_input,
                attention_mask,
                padding_mask,
                context,
                context_mask,
                rotary_pos_emb,
                rotary_pos_cos,
                rotary_pos_sin,
                sequence_len_offset,
                distribute_saved_activations=self.config.distribute_saved_activations,
            )

        if self.config.recompute_method == 'uniform':
            # Uniformly divide the total number of Transformer layers and checkpoint
            # the input activation of each divided chunk.
            # A method to further reduce memory usage reducing checkpoints.
            assert (
                self.config.recompute_num_layers == 1
            ), "recompute_num_layers must be 1 for MTP recompute"
            with outer_quantization_context:
                outputs = checkpoint_handler()
        elif self.config.recompute_method == 'block':
            # TODO: implement block-based recompute for MTP
            warnings.warn(
                "recompute_method == 'block' is not supported for MTP yet." " Skipping recompute."
            )
            outputs = self._proj_and_transformer_layer(
                hidden_states=hidden_states,
                decoder_input=decoder_input,
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                context=context,
                context_mask=context_mask,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                attention_bias=attention_bias,
                inference_params=inference_params,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                packed_seq_params_by_layout=packed_seq_params_by_layout,
                cp_layout_plan=cp_layout_plan,
            )
        else:
            raise ValueError("Invalid activation recompute method.")

        return outputs

    def forward(
        self,
        input_ids: Optional[Tensor],
        position_ids: Optional[Tensor],
        hidden_states: Tensor,
        attention_mask: Tensor,
        padding_mask: Optional[Tensor] = None,
        context: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        rotary_pos_cos: Optional[Tensor] = None,
        rotary_pos_sin: Optional[Tensor] = None,
        attention_bias: Optional[Tensor] = None,
        inference_params: Optional[InferenceParams] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[Tensor] = None,
        embedding=None,
        decoder_input: Optional[Tensor] = None,
        mtp_input_mask: Optional[Tensor] = None,
        packed_seq_params_by_layout: Optional[dict[CPLayout, PackedSeqParams | None]] = None,
        cp_layout_plan: Optional[THDCPLayoutPlan] = None,
    ):
        """
        Execute the forward pass through the Multi-Token Prediction (MTP) layer.

        Args:
            input_ids (Tensor): Input token IDs .
            position_ids (Tensor): Positional IDs of the input tokens.
            hidden_states (Tensor): Hidden states tensor of shape [s, b, h] where s is the
                sequence length, b is the batch size, and h is the hidden size.
            attention_mask (Tensor): Boolean tensor of shape [1, 1, s, s] for masking
                self-attention.
            context (Tensor, optional): Context tensor for cross-attention, if applicable.
            context_mask (Tensor, optional): Mask for cross-attention context, if applicable.
            rotary_pos_emb (Tensor, optional): Rotary positional embeddings.
            rotary_pos_cos (Tensor, optional): Cosine component of rotary positional embeddings.
            rotary_pos_sin (Tensor, optional): Sine component of rotary positional embeddings.
            sequence_len_offset (Tensor, optional): Offset for sequence length, if applicable.
            embedding (Callable): The embedding module from gpt model to compute the decoder input.
            mtp_input_mask (Tensor, optional): Mask of valid MTP conditioning tokens.

        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]: The output hidden states tensor of shape
            [s, b, h], and optionally the updated context tensor if cross-attention is used.
        """
        assert context is None, "multi token prediction + cross attention is not yet supported."
        if decoder_input is None:
            assert input_ids is not None and position_ids is not None
            (
                input_ids,
                position_ids,
                padding_mask,
                mtp_input_mask,
                decoder_input,
                hidden_states,
            ) = self._get_embeddings(
                input_ids=input_ids,
                position_ids=position_ids,
                padding_mask=padding_mask,
                embedding=embedding,
                hidden_states=hidden_states,
                packed_seq_params=packed_seq_params,
                mtp_input_mask=mtp_input_mask,
            )
        else:
            decoder_input, hidden_states = self._get_precomputed_embeddings(
                decoder_input=decoder_input, hidden_states=hidden_states
            )

        # Legacy GPT MTP owns one outer checkpoint around its projection and Transformer
        # layer. Hybrid MTP instead delegates full recompute to the nested HybridStack so
        # that ``recompute_num_layers`` controls its layer chunks without nesting checkpoints.
        use_outer_recompute = (
            self.config.recompute_granularity == 'full' and self.training and not self.is_hybrid_mtp
        )
        if use_outer_recompute:
            hidden_states = self._checkpointed_forward(
                hidden_states=hidden_states,
                decoder_input=decoder_input,
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                context=context,
                context_mask=context_mask,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                attention_bias=attention_bias,
                inference_params=inference_params,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                packed_seq_params_by_layout=packed_seq_params_by_layout,
                cp_layout_plan=cp_layout_plan,
            )
        else:
            hidden_states = self._proj_and_transformer_layer(
                hidden_states=hidden_states,
                decoder_input=decoder_input,
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                context=context,
                context_mask=context_mask,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                attention_bias=attention_bias,
                inference_params=inference_params,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                packed_seq_params_by_layout=packed_seq_params_by_layout,
                cp_layout_plan=cp_layout_plan,
            )

        return hidden_states, input_ids, position_ids, padding_mask, mtp_input_mask

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """
        Generate a sharded state dictionary for the multi token prediction layer.

        Args:
            prefix (str, optional): Prefix to be added to all keys in the state dict.
            sharded_offsets (tuple, optional): Tuple of sharding offsets.
            metadata (Optional[dict], optional): Additional metadata for sharding.

        Returns:
            ShardedStateDict: A dictionary containing the sharded state of the multi
            token prediction layer.
        """
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)

        # Backward compatibility: GPT MTP checkpoints were saved with the submodule
        # named 'transformer_layer'. Remap checkpoint keys so old checkpoints load
        # correctly. Hybrid MTP models keep 'mtp_model_layer' as their native format
        # since no older checkpoints exist for them.
        if not self.is_hybrid_mtp:
            apply_prefix_mapping(
                sharded_state_dict, {f'{prefix}mtp_model_layer.': f'{prefix}transformer_layer.'}
            )

        return sharded_state_dict


@dataclass
class MultiTokenPredictionBlockSubmodules:
    """
    Dataclass for specifying the submodules of a multi token prediction block.

    This class defines the structure for configuring the layers, allowing for
    flexible and customizable architecture designs.

    Args:
        layer_specs (List[ModuleSpec], optional): A list of module specifications for
            the layers within the multi token prediction block. Each specification typically
            defines a complete multi token prediction layer (e.g., shared embedding,
            projection matrix, transformer block, shared output head).
    """

    layer_specs: Optional[List[ModuleSpec]] = None


@dataclass(eq=False)
class MultiTokenPredictionInputs:
    """Inputs prepared in the CP layout consumed by an MTP block."""

    input_ids: Optional[Tensor]
    position_ids: Optional[Tensor]
    hidden_states: Tensor
    decoder_input: Optional[Tensor]
    mhc_multistream: Optional[Tensor]
    labels: Optional[Tensor]
    loss_mask: Optional[Tensor]
    mtp_input_mask: Optional[Tensor]
    packed_seq_params: Optional[PackedSeqParams]
    padding_mask: Optional[Tensor] = None


def _get_mtp_block_submodules(
    config: TransformerConfig, spec: Union[MultiTokenPredictionBlockSubmodules, ModuleSpec]
) -> MultiTokenPredictionBlockSubmodules:
    """
    Retrieve or construct MultiTokenPredictionBlockSubmodules based on the provided specification.

    Args:
        config (TransformerConfig): Configuration object for the transformer model.
        spec (Union[MultiTokenPredictionBlockSubmodules, ModuleSpec]): Specification for the
            multi token prediction block submodules.
            Can be either a MultiTokenPredictionBlockSubmodules instance or a ModuleSpec.

    Returns:
        MultiTokenPredictionBlockSubmodules: The submodules for the multi token prediction block.
    """

    # Transformer block submodules.
    if isinstance(spec, MultiTokenPredictionBlockSubmodules):
        return spec
    elif isinstance(spec, ModuleSpec):
        if issubclass(spec.module, MultiTokenPredictionBlock):
            return spec.submodules
        else:
            raise Exception(f"specialize for {spec.module.__name__}.")
    else:
        raise Exception(f"specialize for {type(spec).__name__}.")


class MultiTokenPredictionBlock(MegatronModule):
    """The implementation for Multi-Token Prediction (MTP) which extends
    the prediction scope to multiple future tokens at each position.

    This MTP implementation sequentially predict additional tokens and keep the complete
    causal chain at each prediction depth, by using D sequential modules to predict
    D additional tokens.

    The k-th MTP module consists of a shared embedding layer, a projection matrix,
    a Transformer block, and a shared output head.

    For the i-th input token at the (k - 1)-th prediction depth, we first combine
    the representation of the i-th token and the embedding of the (i + K)-th token with
    the linear projection. The combined serves as the input of the Transformer block at
    the k-th depth to produce the output representation.

    When `mtp_use_repeated_layer=True` in config, instead of creating N separate MTP layers,
    only 1 layer is created and applied mtp_num_layers times.

    For more information, please refer to DeepSeek-V3 Technical Report
    https://arxiv.org/pdf/2412.19437.pdf
    """

    def __init__(
        self,
        config: TransformerConfig,
        spec: Union[TransformerBlockSubmodules, ModuleSpec],
        vp_stage: Optional[int] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        # For the hybrid path with either pattern or config-list architecture
        mtp_layer_pattern: Optional[str] = None,
        mtp_num_depths: int = 0,
        hybrid_submodules: Optional["HybridStackSubmodules"] = None,
        mamba_submodules: Optional["HybridStackSubmodules"] = None,
        hash_moe_layer_threshold: Optional[int] = None,
        name: str | None = None,
        mtp_layer_config_list: Optional[Sequence[TransformerConfig]] = None,
    ):
        """
        Args:
            name (str | None): module instance name passed top-down from its paranet module
        """
        super().__init__(config=config)
        if self.config.mtp_hsm and (
            self.config.mtp_num_layers is None
            or self.config.mtp_num_layers < 2
            or 0 < mtp_num_depths < 2
        ):
            raise ValueError("mtp_hsm=True requires mtp_num_layers >= 2.")
        if mamba_submodules is not None:
            if hybrid_submodules is not None:
                raise ValueError(
                    "Cannot specify both hybrid_submodules and mamba_submodules. "
                    "mamba_submodules has been deprecated; use hybrid_submodules instead."
                )
            warnings.warn(
                "mamba_submodules has been deprecated. Use hybrid_submodules instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            hybrid_submodules = mamba_submodules
        if mtp_layer_pattern is not None and mtp_layer_config_list is not None:
            raise ValueError(
                "Exactly one of mtp_layer_pattern or mtp_layer_config_list may be provided"
            )
        if mtp_layer_pattern is not None:
            from megatron.core.models.hybrid.hybrid_layer_allocation import validate_segment_layers

            mtp_layer_config_list = validate_segment_layers(mtp_layer_pattern, self.config)
        self.mtp_layer_config_list = (
            tuple(mtp_layer_config_list) if mtp_layer_config_list is not None else None
        )
        self.is_hybrid_mtp = self.mtp_layer_config_list is not None
        if self.is_hybrid_mtp and not self.mtp_layer_config_list:
            raise ValueError("Hybrid MTP layer config list must be non-empty")
        if self.is_hybrid_mtp and hybrid_submodules is None:
            raise ValueError(
                "Hybrid MTP requires hybrid_submodules with either mtp_layer_pattern "
                "or mtp_layer_config_list"
            )
        self.submodules = _get_mtp_block_submodules(config, spec)
        self.mtp_loss_scaling_factor = config.mtp_loss_scaling_factor
        self.vp_stage = vp_stage
        self.mtp_num_depths = mtp_num_depths
        self.hybrid_submodules = hybrid_submodules
        self.hash_moe_layer_threshold = hash_moe_layer_threshold
        self.mtp_use_repeated_layer = self.config.mtp_use_repeated_layer
        self.name = name

        vp_size = config.virtual_pipeline_model_parallel_size
        assert is_vp_last_stage(vp_stage=vp_stage, vp_size=vp_size), (
            f"MTP layers must be placed on the last virtual pipeline stage. "
            f"Got vp_stage={vp_stage} with vp_size={vp_size}. "
            f"Placing MTP layers on different VPP stages is not currently supported."
        )

        # Initialize Context Parallelism (CP) support for MTP
        # This enables MTP to work with CP > 1 by providing the CP process group
        # to the roll_tensor function for proper boundary communication
        if pg_collection is None:
            warn_global_process_group_fallback(type(self).__name__)
            # hcp feeds TEDotProductAttention's a2a+p2p path in the MTP layers.
            required_pgs = ['cp', 'hcp', 'tp', 'pp'] + (
                ['dp', 'gtp_remat'] if self.config.mtp_hsm else []
            )
            if self.config.test_mode and self.config.qk_layernorm:
                # SelfAttention.run_realtime_tests in the MTP layers compares the Q/K layernorm
                # parameters across the data-parallel group.
                required_pgs += [g for g in ('dp', 'dp_gtp_remat') if g not in required_pgs]
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=required_pgs)
        # Ensure the provided process groups include TP, CP, and PP.
        for group_name in ('tp', 'cp', 'pp'):
            if vars(pg_collection).get(group_name) is None:
                raise ValueError(
                    f"MultiTokenPredictionBlock pg_collection must have {group_name} process group"
                )
        if self.config.mtp_hsm:
            for group_name in ('dp', 'gtp_remat'):
                if vars(pg_collection).get(group_name) is None:
                    raise ValueError(
                        f"MultiTokenPredictionBlock with HSM requires a {group_name} process group"
                    )

        self._build_layers(pg_collection)
        assert len(self.layers) > 0, "MultiTokenPredictionBlock must have at least one layer."

        if self.mtp_use_repeated_layer:
            # One layer object, called once per MTP depth, every call adding into the same
            # main_grad. A True would make one of those calls overwrite instead of add.
            for m in self.layers.modules():
                if hasattr(m, 'is_first_microbatch'):
                    m.is_repeated_layer = True
        self.cp_group = pg_collection.cp
        self.tp_group = pg_collection.tp
        self.tp_cp_group = getattr(pg_collection, 'tp_cp', None)
        self.pp_rank = pg_collection.pp.rank()
        self.dp_group = pg_collection.dp if self.config.mtp_hsm else None
        self.gtp_remat_group = pg_collection.gtp_remat if self.config.mtp_hsm else None
        self.hidden_state_mixing_rng_tracker_name = (
            _initialize_hidden_state_mixing_rng_tracker(self.dp_group, self.gtp_remat_group)
            if self.config.mtp_hsm
            else None
        )
        self.sequence_parallel = config.sequence_parallel

        if self.config.mtp_detach_heads:
            # Tag MTP params so the optimizer can clip their gradients separately.
            for param in self.parameters():
                param.grad_norm_group = 'mtp'

    def estimate_flops(self, *, forward_grad_enabled: bool | None = None, **kwargs) -> float:
        """Count each prediction depth, including repeated uses of a shared layer."""
        return sum(
            estimate_layer_flops(
                self.layers[0 if self.mtp_use_repeated_layer else depth],
                forward_grad_enabled=forward_grad_enabled,
                **kwargs,
            )
            for depth in range(self.config.mtp_num_layers)
        )

    def prepare_cp_layout(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        hidden_states: Tensor,
        decoder_input: Optional[Tensor],
        mhc_multistream: Optional[Tensor],
        labels: Optional[Tensor],
        loss_mask: Optional[Tensor],
        mtp_input_mask: Optional[Tensor],
        packed_seq_params: Optional[PackedSeqParams],
        cp_batch: Optional[ContextParallelBatch],
        padding_mask: Optional[Tensor] = None,
    ) -> MultiTokenPredictionInputs:
        """Prepare MTP inputs, including the batch-major, optionally SP-sharded padding mask."""
        source_layout = (
            cp_batch.boundary_layout
            if cp_batch is not None
            else (
                getattr(packed_seq_params, "cp_partition_mode", None)
                or get_cp_boundary_layout(self.config)
            )
        )
        target_layout = self.config.attention_cp_layout
        runtime_cp_group = resolve_cp_group(self.cp_group, packed_seq_params)
        assert runtime_cp_group is not None, "MTP requires a context-parallel group"
        runtime_tp_cp_group = resolve_tp_cp_group(
            self.tp_cp_group,
            packed_seq_params,
            sequence_parallel=self.sequence_parallel,
            tp_group=self.tp_group,
        )
        requires_conversion = runtime_cp_group.size() > 1 and source_layout != target_layout

        if requires_conversion:
            if cp_batch is None:
                raise ValueError("cp_batch is required when MTP uses a different CP layout")
            hidden_states = convert_cp_layout(
                hidden_states,
                source_layout,
                target_layout,
                runtime_cp_group,
                self.sequence_parallel,
                self.tp_group,
                runtime_tp_cp_group,
                cp_batch.thd_plan,
            )
            if decoder_input is not None:
                decoder_input = convert_cp_layout(
                    decoder_input,
                    source_layout,
                    target_layout,
                    runtime_cp_group,
                    self.sequence_parallel,
                    self.tp_group,
                    runtime_tp_cp_group,
                    cp_batch.thd_plan,
                )
            if mhc_multistream is not None:
                mhc_multistream = convert_cp_layout(
                    mhc_multistream,
                    source_layout,
                    target_layout,
                    runtime_cp_group,
                    self.sequence_parallel,
                    self.tp_group,
                    runtime_tp_cp_group,
                    cp_batch.thd_plan,
                )
            if padding_mask is not None:
                # Convert validity so any new THD padding slots (zero-filled by
                # layout conversion) remain excluded from routing.
                padding_mask = (
                    ~convert_cp_layout(
                        (~padding_mask).transpose(0, 1).contiguous(),
                        source_layout,
                        target_layout,
                        runtime_cp_group,
                        self.sequence_parallel,
                        self.tp_group,
                        runtime_tp_cp_group,
                        cp_batch.thd_plan,
                    )
                    .transpose(0, 1)
                    .contiguous()
                )
            packed_seq_params = cp_batch.get_packed_seq_params(target_layout)
            layout_batch = cp_batch.get_batch(target_layout)
            input_ids = layout_batch["tokens"]
            position_ids = layout_batch["position_ids"]
            labels = layout_batch["labels"]
            loss_mask = layout_batch["loss_mask"]
            if mtp_input_mask is not None:
                mtp_input_mask = layout_batch["mtp_input_mask"]

        return MultiTokenPredictionInputs(
            input_ids=input_ids,
            position_ids=position_ids,
            hidden_states=hidden_states,
            decoder_input=decoder_input,
            mhc_multistream=mhc_multistream,
            labels=labels,
            loss_mask=loss_mask,
            mtp_input_mask=mtp_input_mask,
            packed_seq_params=packed_seq_params,
            padding_mask=padding_mask,
        )

    def _build_layers(self, pg_collection):
        # Determine number of depths to build
        if self.mtp_num_depths > 0:
            num_depths = self.mtp_num_depths
        else:
            num_depths = self.config.mtp_num_layers or len(self.submodules.layer_specs)

        def build_layer_legacy(layer_spec, layer_number):
            """Build layer using legacy spec-based approach."""
            if self.config.fp8:
                quant_init_context = get_fp8_context(self.config, is_init=True)
            elif self.config.fp4:
                quant_init_context = get_fp4_context(self.config, is_init=True)
            else:
                quant_init_context = nullcontext()
            with quant_init_context:
                module = build_module(
                    layer_spec,
                    config=self.config,
                    layer_number=layer_number,
                    vp_stage=self.vp_stage,
                    pg_collection=pg_collection,
                    mtp_layer_pattern=None,
                    name=(
                        self.name + f".layers.{layer_number - 1}" if self.name is not None else None
                    ),
                )
            return module

        def build_hybrid_layer(layer_spec, layer_number):
            """Build a hybrid MTP layer from the canonical config list."""
            if self.config.fp8:
                quant_init_context = get_fp8_context(self.config, is_init=True)
            elif self.config.fp4:
                quant_init_context = get_fp4_context(self.config, is_init=True)
            else:
                quant_init_context = nullcontext()
            with quant_init_context:
                module = build_module(
                    layer_spec,
                    config=self.config,
                    layer_number=layer_number,
                    vp_stage=self.vp_stage,
                    pg_collection=pg_collection,
                    hybrid_submodules=self.hybrid_submodules,
                    mtp_layer_config_list=self.mtp_layer_config_list,
                    hash_moe_layer_threshold=self.hash_moe_layer_threshold,
                    name=(
                        self.name + f".layers.{layer_number - 1}" if self.name is not None else None
                    ),
                )
            return module

        # Hybrid path: use layer configs with hybrid submodules.
        if self.is_hybrid_mtp:
            if self.mtp_use_repeated_layer:
                # Shared/repeated layer: build one layer, use it for all depths
                layer_spec = self.submodules.layer_specs[0]
                shared_layer = build_hybrid_layer(layer_spec, layer_number=1)
                self.layers = torch.nn.ModuleList([shared_layer])
            else:
                # Non-shared: each depth gets its own layers
                self.layers = torch.nn.ModuleList(
                    [
                        build_hybrid_layer(
                            self.submodules.layer_specs[
                                min(i, len(self.submodules.layer_specs) - 1)
                            ],
                            layer_number=i + 1,
                        )
                        for i in range(num_depths)
                    ]
                )
        elif self.mtp_use_repeated_layer:
            # Legacy repeated layer mode
            if len(self.submodules.layer_specs) != 1:
                warnings.warn(
                    "Repeated MTP mode expects exactly 1 layer spec, got "
                    f"{len(self.submodules.layer_specs)} instead. "
                    f"The first layer will be applied {self.config.mtp_num_layers} times."
                )
            self.layers = torch.nn.ModuleList(
                [build_layer_legacy(self.submodules.layer_specs[0], layer_number=1)]
            )
        else:
            # Legacy mode: build from layer_specs
            self.layers = torch.nn.ModuleList(
                [
                    build_layer_legacy(layer_spec, i + 1)
                    for i, layer_spec in enumerate(self.submodules.layer_specs)
                ]
            )

    def forward(
        self,
        input_ids: Optional[Tensor],
        position_ids: Optional[Tensor],
        hidden_states: Tensor,
        attention_mask: Tensor,
        padding_mask: Optional[Tensor] = None,
        context: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        rotary_pos_cos: Optional[Tensor] = None,
        rotary_pos_sin: Optional[Tensor] = None,
        attention_bias: Optional[Tensor] = None,
        inference_params: Optional[InferenceParams] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[Tensor] = None,
        extra_block_kwargs: Optional[dict] = None,
        embedding=None,
        decoder_input: Optional[Tensor] = None,
        mtp_input_mask: Optional[Tensor] = None,
        mhc_multistream: Optional[Tensor] = None,
        packed_seq_params_by_layout: Optional[dict[CPLayout, PackedSeqParams | None]] = None,
        cp_layout_plan: Optional[THDCPLayoutPlan] = None,
    ) -> Tensor:
        """
        Perform the forward pass through all of the MTP modules.

        Args:
            hidden_states (Tensor): Hidden states for input token with the shape [s, b, h]
                where s is the sequence length, b is the batch size, and h is the hidden size.
            mhc_multistream (Tensor, optional): Pre-contraction decoder output [s, b, n*h]
                used as the input to MTP depths when hyper connections are enabled.
            attention_mask (Tensor): Boolean tensor of shape [1, 1, s, s] for masking
                self-attention.
            mtp_input_mask (Tensor, optional): Mask of valid MTP conditioning tokens.

        Returns:
            (Tensor): The mtp loss tensor of shape [b, s].
        """
        cp_group = resolve_cp_group(self.cp_group, packed_seq_params)
        # get hidden states from previous mtp stages
        offset = get_mtp_layer_offset(self.config, self.vp_stage, pp_rank=self.pp_rank)
        hidden_states_list = list(torch.chunk(hidden_states, 1 + offset, dim=0))
        if mhc_multistream is not None:
            mhc_chunks = list(torch.chunk(mhc_multistream, 1 + offset, dim=0))
            hidden_states = mhc_chunks[offset]
        else:
            hidden_states = hidden_states_list[offset]

        if self.config.mtp_detach_heads:
            hidden_states = hidden_states.detach()

        hidden_state_mixing_enabled = self.config.mtp_hsm and self.training
        if hidden_state_mixing_enabled:
            hidden_state_history = [hidden_states]

        sp_group = self.tp_group if self.sequence_parallel else None
        for iteration in range(self.config.mtp_num_layers):
            layer_idx = 0 if self.mtp_use_repeated_layer else iteration

            if decoder_input is not None:
                decoder_input = roll_tensor_precomputed_embeddings(
                    decoder_input,
                    shifts=-1,
                    dims=0,
                    sp_group=sp_group,
                    cp_group=cp_group,
                    packed_seq_params=packed_seq_params,
                    cp_layout=self.config.attention_cp_layout,
                )
                if padding_mask is not None:
                    # Precomputed embeddings bypass the layer's _get_embeddings,
                    # so shift validity here alongside those embeddings.
                    valid_mask = roll_tensor_precomputed_embeddings(
                        (~padding_mask).transpose(0, 1).contiguous(),
                        shifts=-1,
                        dims=0,
                        sp_group=sp_group,
                        cp_group=cp_group,
                        packed_seq_params=packed_seq_params,
                        cp_layout=self.config.attention_cp_layout,
                    )
                    padding_mask = ~valid_mask.transpose(0, 1).contiguous()

            # Older HSM entries predict earlier targets than the newest entry. Roll
            # them once per depth so all candidates correspond to the same target.
            if hidden_state_mixing_enabled and len(hidden_state_history) > 1:
                newest_entry = hidden_state_history[-1]
                stacked = torch.stack(hidden_state_history[:-1], dim=0)
                rolled_older_hidden_states = _roll_hidden_state_history(
                    stacked,
                    packed_seq_params,
                    cp_layout=self.config.attention_cp_layout,
                    cp_group=cp_group,
                    sp_group=sp_group,
                )
                hidden_states_input = _mix_hidden_state_history(
                    rolled_older_hidden_states,
                    newest_entry,
                    sequence_parallel=self.sequence_parallel,
                    tp_group=self.tp_group,
                    cp_group=cp_group,
                    rng_tracker_name=self.hidden_state_mixing_rng_tracker_name,
                )
                hidden_state_history = list(rolled_older_hidden_states.unbind(0)) + [newest_entry]
            else:
                hidden_states_input = hidden_states

            hidden_states, input_ids, position_ids, padding_mask, mtp_input_mask = self.layers[
                layer_idx
            ](
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=hidden_states_input,
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                inference_params=inference_params,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                packed_seq_params=packed_seq_params,
                packed_seq_params_by_layout=packed_seq_params_by_layout,
                cp_layout_plan=cp_layout_plan,
                sequence_len_offset=sequence_len_offset,
                embedding=embedding,
                decoder_input=decoder_input,
                mtp_input_mask=mtp_input_mask,
                **(extra_block_kwargs or {}),
            )

            if hidden_state_mixing_enabled:
                hidden_state_history.append(hidden_states)

            if mhc_multistream is not None:
                mhc_chunks.append(hidden_states)
                hidden_states_list.append(self.layers[layer_idx]._postprocess(hidden_states))
            else:
                hidden_states_list.append(hidden_states)

        # concat the hidden states of all mtp layers
        hidden_states = torch.cat(hidden_states_list, dim=0)
        return hidden_states

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """
        Generate a sharded state dictionary for the multi token prediction module.

        Args:
            prefix (str, optional): Prefix to be added to all keys in the state dict.
            sharded_offsets (tuple, optional): Tuple of sharding offsets.
            metadata (Optional[dict], optional): Additional metadata for sharding.

        Returns:
            ShardedStateDict: A dictionary containing the sharded state of the multi
            token prediction module.
        """
        sharded_state_dict = {}
        layer_prefix = f'{prefix}layers.'
        for layer in self.layers:
            offset = get_mtp_layer_offset(self.config, self.vp_stage, pp_rank=self.pp_rank)
            sharded_prefix = f'{layer_prefix}{layer.layer_number - 1}.'

            state_dict_prefix = f'{layer_prefix}{layer.layer_number - 1 - offset}.'
            sharded_pp_offset = []
            layer_sharded_state_dict = layer.sharded_state_dict(
                state_dict_prefix, sharded_pp_offset, metadata
            )
            replace_prefix_for_sharding(layer_sharded_state_dict, state_dict_prefix, sharded_prefix)
            sharded_state_dict.update(layer_sharded_state_dict)
        return sharded_state_dict
