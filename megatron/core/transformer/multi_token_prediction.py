# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from __future__ import annotations

import inspect
import warnings
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable, Iterator, List, Optional, Sequence, Union

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from megatron.core import InferenceParams, parallel_state, tensor_parallel
from megatron.core.context_parallel import ContextParallelBatch, convert_cp_layout
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import apply_prefix_mapping, replace_prefix_for_sharding
from megatron.core.enums import Fp8Recipe
from megatron.core.fp4_utils import get_fp4_context
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.fusions.fused_mtp_prefix import mtp_e2e_prefix_objective
from megatron.core.fusions.fused_mtp_tv import vocab_parallel_tv_distance
from megatron.core.inference.utils import InferenceMode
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
from megatron.core.transformer.attention_residual import AttentionResidual
from megatron.core.transformer.enums import AttnMaskType, LayerType
from megatron.core.transformer.experimental_attention_variant.dsa_masking import (
    indexer_loss_padding_mask,
    indexer_loss_padding_mask_in_scope,
)
from megatron.core.transformer.hyper_connection import learned_output_contract
from megatron.core.transformer.linear_cross_entropy import materialize_gtp_output_weight
from megatron.core.transformer.loop.guards import uses_split_mtp_heads
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.mtp_sequence_roll import (  # for backward compatibility; pylint: disable=unused-import
    ContiguousPackedCPRollContext,
    ContiguousPackedCPRollHalos,
    ContiguousPackedSeqRollPlan,
    MTPSequenceRollContext,
    MTPSequenceRollField,
    MTPSequenceRollHalos,
    prepare_mtp_sequence_roll_context,
    prepare_mtp_sequence_roll_fields,
    roll_tensor,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import precision_aware_checkpoint
from megatron.core.typed_torch import apply_module
from megatron.core.utils import (
    get_pg_rank,
    get_pg_size,
    is_torch_min_version,
    make_tp_sharded_tensor_for_checkpoint,
    make_viewless_tensor,
    nvtx_range_pop,
    nvtx_range_push,
)

if TYPE_CHECKING:
    from megatron.core.context_parallel import CPLayout, THDCPLayoutPlan
    from megatron.core.inference.contexts import BaseInferenceContext
    from megatron.core.models.hybrid.hybrid_block import HybridStackSubmodules

if is_torch_min_version("1.13.0"):
    dist_all_gather_func = torch.distributed.all_gather_into_tensor
else:
    dist_all_gather_func = torch.distributed._all_gather_base

SUPPORTED_ATTN_MASK = [
    AttnMaskType.padding,
    AttnMaskType.causal,
    AttnMaskType.no_mask,
    AttnMaskType.padding_causal,
]


# The repeated MTP layer runs once per prediction depth under one physical layer number. The MTP
# block marks which depth is running for that layer, so attention that shares tensors across
# depths (DSA) lets depth 0 publish and later depths reuse. A checkpoint replay re-enters the
# depth its first call ran at.
_MTP_REPEATED_DEPTHS: ContextVar[Optional[dict]] = ContextVar("mtp_repeated_depths", default=None)


def mtp_repeated_depth(layer_number: int) -> Optional[int]:
    """Return the prediction depth the repeated MTP layer ``layer_number`` is running, or None."""
    depths = _MTP_REPEATED_DEPTHS.get()
    return None if depths is None else depths.get(layer_number)


@contextmanager
def mtp_repeated_depth_scope(layer_number: Optional[int], depth: Optional[int]) -> Iterator[None]:
    """Mark ``depth`` as the running prediction depth of repeated MTP layer ``layer_number``.

    ``layer_number=None`` or ``depth=None`` marks nothing.
    """
    if layer_number is None or depth is None:
        yield
        return
    depths = dict(_MTP_REPEATED_DEPTHS.get() or {})
    depths[layer_number] = depth
    token = _MTP_REPEATED_DEPTHS.set(depths)
    try:
        yield
    finally:
        _MTP_REPEATED_DEPTHS.reset(token)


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

    # roll_tensor zeroes positions without a local continuation; use the newest state there.
    selected_is_newest = indices.eq(num_older_states)
    older_indices = indices.clamp_max(num_older_states - 1)
    invalid_locations = older_hidden_states.eq(0).all(dim=-1, keepdim=True)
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


def roll_tensor_precomputed_embeddings(
    tensor, shifts=-1, dims=0, sp_group=None, cp_group=None, packed_seq_params=None, return_sum=True
):
    """Roll precomputed embeddings while preserving SP and packed-sequence boundaries."""
    sp_size = get_pg_size(sp_group)
    if sp_size == 1:
        return roll_tensor(
            tensor,
            shifts=shifts,
            dims=dims,
            cp_group=cp_group,
            packed_seq_params=packed_seq_params,
            return_sum=return_sum,
        )

    sp_rank = get_pg_rank(sp_group)
    gathered_shape = list(tensor.shape)
    gathered_shape[dims] *= sp_size
    full_tensor = torch.empty(gathered_shape, dtype=tensor.dtype, device=tensor.device)
    dist_all_gather_func(full_tensor, tensor.contiguous(), group=sp_group)

    rolled_full, rolled_sum = roll_tensor(
        full_tensor,
        shifts=shifts,
        dims=dims,
        cp_group=cp_group,
        packed_seq_params=packed_seq_params,
        return_sum=return_sum,
    )
    local_tensor = rolled_full.chunk(sp_size, dim=dims)[sp_rank].contiguous()
    return local_tensor, rolled_sum


def _packed_seq_params_for_local_hsm_roll(
    packed_seq_params: PackedSeqParams,
    local_seq_length: int,
    cp_group: Optional[torch.distributed.ProcessGroup],
    tp_group: Optional[torch.distributed.ProcessGroup],
) -> Optional[PackedSeqParams]:
    """Re-express packed document boundaries in this HSM roll's local frame.

    ``cu_seqlens`` is global, while a sequence-parallel rank holds a 1/tp slice of the
    context-parallel-local sequence. ``_roll_tensor_packed_seq`` maps global to local by
    dividing by ``cp_size`` alone -- a scale with no offset, so it is correct only for
    the rank whose slice starts at zero. Dividing and then subtracting where this slice
    starts fixes that: documents keep their order and stay contiguous in CP-local space,
    so their intersections with a contiguous slice tile it exactly. Documents outside
    the slice collapse to zero length, which the roll already skips.

    The padded boundaries define physical CP ownership, while the unpadded boundaries
    identify valid-token ends. Both become local roll boundaries; the padded variants
    and ``total_tokens`` are then cleared because their global coordinates no longer match.

    Returns:
        Translated params, or None when the boundaries cannot be translated, in which
        case the caller should pass the originals through unchanged.
    """
    cu_seqlens = packed_seq_params.cu_seqlens_q
    if cu_seqlens is None:
        return None
    padded = packed_seq_params.cu_seqlens_q_padded
    if getattr(packed_seq_params, "cp_partition_mode", "zigzag") == "contiguous":
        physical = cu_seqlens if padded is None else padded
        cp_local_length = local_seq_length * get_pg_size(tp_group)
        window_start = (
            get_pg_rank(cp_group) * cp_local_length + get_pg_rank(tp_group) * local_seq_length
        )
        valid_ends = physical[:-1] + (cu_seqlens[1:] - cu_seqlens[:-1])
        boundaries = torch.cat([physical, valid_ends]).sort().values.unique_consecutive()
        shard_local = boundaries.clamp(window_start, window_start + local_seq_length) - window_start
        return replace(
            packed_seq_params,
            cu_seqlens_q=shard_local,
            cu_seqlens_kv=shard_local,
            cu_seqlens_q_padded=None,
            cu_seqlens_kv_padded=None,
            total_tokens=None,
            seq_idx=None,
            cp_group=None,
            local_cp_size=None,
        )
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


class MTPLossLoggingHelper:
    """Helper class for logging MTP losses and acceptance rates."""

    tracker = {}

    @staticmethod
    def configure_acceptance_collection(enabled: bool):
        """Configure whether every microbatch collects acceptance statistics.

        Training enables collection only when TensorBoard or W&B consumes the
        metric. Standalone callers that do not configure a policy retain the
        legacy collect-every-call behavior.
        """
        tracker = MTPLossLoggingHelper.tracker
        tracker["acceptance_collection_enabled"] = enabled
        if not enabled:
            MTPLossLoggingHelper._clean_acceptance_in_tracker()

    @staticmethod
    def should_collect_acceptance() -> bool:
        """Return whether this microbatch should collect acceptance statistics."""
        return MTPLossLoggingHelper.tracker.get("acceptance_collection_enabled", True)

    @staticmethod
    def _save_acceptance_counts(
        correct: torch.Tensor,
        total: torch.Tensor,
        layer_number: int,
        num_layers: int,
        reduce_group: Optional[torch.distributed.ProcessGroup],
        avg_group: Optional[torch.distributed.ProcessGroup],
    ):
        """Accumulate packed correct/total counters for one later collective."""
        tracker = MTPLossLoggingHelper.tracker
        expected_shape = (2, num_layers)
        if (
            "acceptance_counts" not in tracker
            or tracker["acceptance_counts"].shape != expected_shape
        ):
            tracker["acceptance_counts"] = torch.zeros(
                expected_shape, device=torch.cuda.current_device()
            )
            # Keep the historical tracker names as views for compatibility; both
            # counters are nevertheless reduced together as one packed tensor.
            tracker["correct_values"] = tracker["acceptance_counts"][0]
            tracker["total_values"] = tracker["acceptance_counts"][1]

        tracker["acceptance_counts"][0, layer_number] += correct.detach()
        tracker["acceptance_counts"][1, layer_number] += total.detach()
        tracker["acceptance_reduce_group"] = reduce_group
        tracker["acceptance_avg_group"] = avg_group

    @staticmethod
    def save_metrics_to_tracker(
        loss: torch.Tensor,
        correct: torch.Tensor,
        total: torch.Tensor,
        layer_number: int,
        num_layers: int,
        reduce_group: Optional[torch.distributed.ProcessGroup] = None,
        avg_group: Optional[torch.distributed.ProcessGroup] = None,
        num_tokens: Optional[torch.Tensor] = None,
        ce_loss: Optional[torch.Tensor] = None,
    ):
        """Save normalized MTP loss and acceptance counts for logging.

        This compatibility path is used by tests and callers that already
        computed a normalized per-layer loss. Dynamic-CP code uses
        ``save_loss_to_tracker`` to normalize each local contribution safely.

        ``num_tokens`` selects per-token logging and forwards raw sums to
        ``save_loss_to_tracker``. ``ce_loss`` optionally records the unweighted CE
        component when CE is combined with KD.
        """
        if layer_number is None:
            return
        if num_tokens is not None:
            # Per-token callers use the raw-sum tracker shared with process_mtp_loss.
            MTPLossLoggingHelper.save_loss_to_tracker(
                loss,
                num_tokens,
                layer_number,
                num_layers,
                correct=correct,
                total=total,
                reduce_group=reduce_group,
                avg_group=avg_group,
                calculate_per_token_loss=True,
                ce_loss_sum=ce_loss,
            )
            return

        tracker = MTPLossLoggingHelper.tracker
        if "loss_values" not in tracker:
            tracker["loss_values"] = torch.zeros(num_layers, device=torch.cuda.current_device())
        tracker["loss_values"][layer_number] += loss.detach()
        if ce_loss is not None:
            if "ce_loss_values" not in tracker:
                tracker["ce_loss_values"] = torch.zeros(
                    num_layers, device=torch.cuda.current_device()
                )
            tracker["ce_loss_values"][layer_number] += ce_loss.detach()
        MTPLossLoggingHelper._save_acceptance_counts(
            correct, total, layer_number, num_layers, reduce_group, avg_group
        )
        tracker["reduce_group"] = reduce_group
        tracker["avg_group"] = avg_group

    @staticmethod
    def save_loss_to_tracker(
        loss_sum: torch.Tensor,
        num_tokens: torch.Tensor,
        layer_number: int,
        num_layers: int,
        correct: Optional[torch.Tensor] = None,
        total: Optional[torch.Tensor] = None,
        reduce_group: Optional[torch.distributed.ProcessGroup] = None,
        avg_group: Optional[torch.distributed.ProcessGroup] = None,
        calculate_per_token_loss: bool = False,
        ce_loss_sum: Optional[torch.Tensor] = None,
        cp_size: int = 1,
    ):
        """Accumulate MTP loss for logging.

        With per-token loss normalization, store raw loss sums and token
        counts so logging reports ``sum(loss) / sum(tokens)``. Otherwise,
        preserve the legacy microbatch-normalized logging contract.

        Args:
            loss_sum (torch.Tensor): Sum of per-element losses on this rank.
            num_tokens (torch.Tensor): Number of valid tokens on this rank.
            layer_number (int): Layer index of the loss.
            num_layers (int): The number of total layers.
            correct (Optional[torch.Tensor]): Number of correct MTP predictions.
            total (Optional[torch.Tensor]): Total number of MTP predictions.
            reduce_group (torch.distributed.ProcessGroup): Group for summing losses.
            avg_group (torch.distributed.ProcessGroup): Group for averaging losses.
            calculate_per_token_loss (bool): Whether the main training path uses
                per-token loss normalization.
            ce_loss_sum (Optional[torch.Tensor]): Unweighted CE sum on this rank, logged
                as a separate component when CE is enabled.
            cp_size (int): Context-parallel size. In legacy mode ``num_tokens`` is then
                the CP-wide count and each rank logs ``cp_size * loss_sum / num_tokens``
                because logging averages over CP.
        """
        if layer_number is None:
            return

        tracker = MTPLossLoggingHelper.tracker
        if "loss_sums" not in tracker:
            tracker["loss_sums"] = torch.zeros(num_layers, device=torch.cuda.current_device())
            tracker["calculate_per_token_loss"] = calculate_per_token_loss
            if calculate_per_token_loss:
                tracker["num_tokens"] = torch.zeros(num_layers, device=torch.cuda.current_device())
        else:
            assert (
                tracker.get("calculate_per_token_loss") == calculate_per_token_loss
            ), "MTP loss tracker cannot mix per-token and microbatch-normalized logging modes."

        if ce_loss_sum is not None and "ce_loss_sums" not in tracker:
            tracker["ce_loss_sums"] = torch.zeros_like(tracker["loss_sums"])
        if calculate_per_token_loss:
            tracker["loss_sums"][layer_number] += loss_sum.detach()
            tracker["num_tokens"][layer_number] += num_tokens.detach()
            if ce_loss_sum is not None:
                tracker["ce_loss_sums"][layer_number] += ce_loss_sum.detach()
        else:
            valid = (num_tokens > 0).to(loss_sum.dtype)
            safe_num_tokens = num_tokens.clamp(min=1)
            loss_sum = (loss_sum * valid * cp_size) / safe_num_tokens
            tracker["loss_sums"][layer_number] += loss_sum.detach()
            if ce_loss_sum is not None:
                ce_loss_sum = (ce_loss_sum * valid * cp_size) / safe_num_tokens
                tracker["ce_loss_sums"][layer_number] += ce_loss_sum.detach()
        if correct is not None and total is not None:
            MTPLossLoggingHelper._save_acceptance_counts(
                correct, total, layer_number, num_layers, reduce_group, avg_group
            )
        tracker["reduce_group"] = reduce_group
        tracker["avg_group"] = avg_group

    @staticmethod
    def _clean_acceptance_in_tracker():
        """Clear per-step acceptance counters while retaining replay metadata."""
        tracker = MTPLossLoggingHelper.tracker
        if "acceptance_counts" in tracker:
            tracker["acceptance_counts"].zero_()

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
        """Clear all MTP metrics through the legacy entry point."""
        MTPLossLoggingHelper.clean_loss_in_tracker()

    @staticmethod
    def reduce_metrics_in_tracker():
        """Collect and reduce the MTP metrics across ranks."""
        tracker = MTPLossLoggingHelper.tracker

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

        if (
            not tracker.get("acceptance_collection_enabled", True)
            or "acceptance_counts" not in tracker
        ):
            return

        acceptance_counts = tracker["acceptance_counts"]
        if tracker.get("acceptance_reduce_group") is not None:
            torch.distributed.all_reduce(
                acceptance_counts, group=tracker["acceptance_reduce_group"]
            )
        if tracker.get("acceptance_avg_group") is not None:
            torch.distributed.all_reduce(
                acceptance_counts,
                group=tracker["acceptance_avg_group"],
                op=torch.distributed.ReduceOp.SUM,
            )

    @staticmethod
    def clean_loss_in_tracker():
        """Clear per-step MTP loss and acceptance counters."""
        tracker = MTPLossLoggingHelper.tracker
        if "loss_sums" in tracker:
            tracker["loss_sums"].zero_()
        if "num_tokens" in tracker:
            tracker["num_tokens"].zero_()
        if "values" in tracker:
            tracker["values"].zero_()
        if "loss_values" in tracker:
            tracker["loss_values"].zero_()
        for key in (
            "ce_loss_sums",
            "ce_values",
            "ce_loss_values",
            "kd_loss_values",
            "kd_loss_counts",
        ):
            if key in tracker:
                tracker[key].zero_()
        # Keep the reduce_group and avg_group across logging intervals: CUDA graph replay
        # updates the tensors but does not repeat save_metrics_to_tracker's Python
        # assignments. A new eager forward will overwrite the groups.
        MTPLossLoggingHelper._clean_acceptance_in_tracker()

    @staticmethod
    def reduce_loss_in_tracker():
        """Collect and reduce the mtp losses across ranks.

        Per-token mode reduces raw numerators and denominators before dividing.
        Legacy mode reduces already-normalized microbatch losses.
        """
        tracker = MTPLossLoggingHelper.tracker
        if "loss_sums" not in tracker:
            return
        if tracker.get("calculate_per_token_loss", False):
            fields = [tracker["loss_sums"], tracker["num_tokens"]]
            if "ce_loss_sums" in tracker:
                fields.append(tracker["ce_loss_sums"])
            packed = torch.cat(fields)
            for group_key in ('reduce_group', 'avg_group'):
                group = tracker.get(group_key)
                if group is not None:
                    torch.distributed.all_reduce(packed, group=group)
            reduced = packed.chunk(len(fields))
            safe_num_tokens = reduced[1].clamp(min=1)
            tracker["values"] = reduced[0] / safe_num_tokens
            if len(reduced) > 2:
                tracker["ce_values"] = reduced[2] / safe_num_tokens
            return

        for source_key, value_key in (("loss_sums", "values"), ("ce_loss_sums", "ce_values")):
            if source_key not in tracker:
                continue
            values = tracker[source_key]
            if tracker.get('reduce_group') is not None:
                torch.distributed.all_reduce(values, group=tracker['reduce_group'])
            if tracker.get('avg_group') is not None:
                torch.distributed.all_reduce(
                    values, group=tracker['avg_group'], op=torch.distributed.ReduceOp.AVG
                )
            tracker[value_key] = values

    @staticmethod
    def track_mtp_metrics(loss_scale, iteration, writer, wandb_writer=None, total_loss_dict=None):
        """Track per-step MTP loss and acceptance metrics."""
        MTPLossLoggingHelper.reduce_loss_in_tracker()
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
        if "loss_sums" in tracker and "values" in tracker:
            mtp_losses = tracker["values"] * loss_scale
        elif "loss_values" in tracker:
            mtp_losses = tracker["loss_values"] * loss_scale
        else:
            MTPLossLoggingHelper.clean_loss_in_tracker()
            return

        if "loss_sums" in tracker and "values" in tracker:
            ce_values = tracker.get("ce_values")
        else:
            ce_values = tracker.get("ce_loss_values")
        mtp_ce_losses = ce_values * loss_scale if ce_values is not None else None
        has_acceptance = (
            tracker.get("acceptance_collection_enabled", True) and "acceptance_counts" in tracker
        )
        if has_acceptance:
            mtp_corrects, mtp_totals = tracker["acceptance_counts"]

            # Process-local logging state; cumulative rates intentionally
            # reset after restart/resume.
            if (
                "cumulative_acceptance_counts" not in tracker
                or tracker["cumulative_acceptance_counts"].shape
                != tracker["acceptance_counts"].shape
            ):
                tracker["cumulative_acceptance_counts"] = torch.zeros_like(
                    tracker["acceptance_counts"]
                )

            tracker["cumulative_acceptance_counts"] += tracker["acceptance_counts"]
            mtp_cumulative_corrects, mtp_cumulative_totals = tracker["cumulative_acceptance_counts"]

        mtp_num_layers = mtp_losses.shape[0]
        for i in range(mtp_num_layers):
            loss_name = f"mtp_{i+1} loss"
            loss = mtp_losses[i]

            if total_loss_dict is not None:
                total_loss_dict[loss_name] = (
                    total_loss_dict.get(loss_name, torch.zeros_like(loss)) + loss
                )

            if writer is not None:
                writer.add_scalar(loss_name, loss, iteration)
            if wandb_writer is not None:
                wandb_writer.log({f"{loss_name}": loss}, iteration)

            if mtp_ce_losses is not None:
                ce_name = f"mtp_{i+1} ce_loss"
                ce_loss = mtp_ce_losses[i]
                if total_loss_dict is not None:
                    total_loss_dict[ce_name] = (
                        total_loss_dict.get(ce_name, torch.zeros_like(ce_loss)) + ce_loss
                    )
                if writer is not None:
                    writer.add_scalar(ce_name, ce_loss, iteration)
                if wandb_writer is not None:
                    wandb_writer.log({ce_name: ce_loss}, iteration)
            if has_acceptance:
                step_acc_name = f"mtp_{i+1}_acceptance_rate"
                cum_acc_name = f"mtp_{i+1}_cumulative_acceptance_rate"
                # Empty masks can leave no valid MTP positions, so clamp denominators.
                step_rate = (mtp_corrects[i] / torch.clamp(mtp_totals[i], min=1)) * 100.0
                cum_rate = (
                    mtp_cumulative_corrects[i] / torch.clamp(mtp_cumulative_totals[i], min=1)
                ) * 100.0

                if writer is not None:
                    writer.add_scalar(step_acc_name, step_rate, iteration)
                    writer.add_scalar(cum_acc_name, cum_rate, iteration)
                if wandb_writer is not None:
                    wandb_writer.log({f"{step_acc_name}": step_rate}, iteration)
                    wandb_writer.log({f"{cum_acc_name}": cum_rate}, iteration)

        MTPLossLoggingHelper.clean_loss_in_tracker()


def _mtp_logits_are_vocab_sharded(
    output_layer: Callable, runtime_gather_output: Optional[bool]
) -> bool:
    """Return whether MTP logits are still vocab-sharded across tensor-parallel ranks."""
    if runtime_gather_output is not None:
        return not runtime_gather_output
    return not getattr(output_layer, "gather_output", False)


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

        labels_match = mtp_labels.transpose(0, 1).contiguous()  # [b, s] => [s, b]
        mask_match = loss_mask.transpose(0, 1).contiguous()  # [b, s] => [s, b]
        valid_positions = mask_match.bool()
        correct = ((preds == labels_match) & valid_positions).sum().float()
        total = valid_positions.sum().float()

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
    mtp_model_layer_spec: ModuleSpec,
    use_transformer_engine: bool,
    enable_hyper_connections: bool = False,
    rms_norm: bool = False,
) -> ModuleSpec:
    """Get the MTP layer spec.

    Returns:
        ModuleSpec: Module specification with TE modules
    """
    return get_mtp_layer_spec_for_backend(
        mtp_model_layer_spec,
        backend=get_backend("transformer_engine" if use_transformer_engine else "local"),
        rms_norm=rms_norm,
        enable_hyper_connections=enable_hyper_connections,
    )


def get_mtp_layer_spec_for_backend(
    mtp_model_layer_spec: ModuleSpec,
    backend: BackendSpecProvider,
    enable_hyper_connections: bool = False,
    rms_norm: bool = False,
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

    submodules_kwargs = dict(
        enorm=layer_norm_impl,
        hnorm=layer_norm_impl,
        mtp_model_layer=mtp_model_layer_spec,
        layer_norm=layer_norm_impl,
    )
    if enable_hyper_connections:
        submodules_kwargs["e_proj"] = column_parallel_linear_impl
        submodules_kwargs["h_proj"] = column_parallel_linear_impl
    else:
        submodules_kwargs["eh_proj"] = column_parallel_linear_impl

    mtp_layer_spec = ModuleSpec(
        module=MultiTokenPredictionLayer,
        submodules=MultiTokenPredictionLayerSubmodules(**submodules_kwargs),
    )
    return mtp_layer_spec


def mtp_on_this_rank(
    layout: PipelineParallelLayerLayout = None,
    mtp_num_layers: Optional[int] = None,
    ignore_virtual: Optional[bool] = True,
    vp_stage: Optional[int] = None,
    pp_group: Optional[torch.distributed.ProcessGroup] = None,
    vp_size: Optional[int] = None,
    shifted_heads: bool = False,
    include_loss_stage: bool = False,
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
          pipeline stage. A shifted ring builds the block on the penultimate stage.
        - For data loading, include_loss_stage also requests token IDs and position IDs on
          the shifted projection rank, including when losses derive labels from input IDs.
    """
    if layout is not None and hasattr(layout, "pipeline_model_parallel_layout"):
        # Backward-compat: some callers pass a TransformerConfig as the first
        # positional argument instead of (layout, mtp_num_layers). Unpack it.
        _config = layout
        layout = _config.pipeline_model_parallel_layout
        mtp_num_layers = _config.mtp_num_layers
        shifted_heads = uses_split_mtp_heads(_config)
        include_loss_stage = include_loss_stage or bool(
            getattr(_config, "loop_ring_mtp_split_depth", 0)
        )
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
        # The shifted ring places the recurrent MTP block one PP hop before the loss.
        if mtp_num_layers is not None:
            if pp_size is None:
                pp_size = parallel_state.get_pipeline_model_parallel_world_size()
            mtp_stage = pp_size - (2 if shifted_heads else 1)
            mtp_on_this_rank = pp_rank == mtp_stage or (
                include_loss_stage and pp_rank == pp_size - 1
            )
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
        if getattr(config, "loop_ring_mtp_split_depth", 0):
            return list(pp_ranks[-2:])
        return [pp_ranks[-2 if uses_split_mtp_heads(config) else -1]]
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
        mtp_stage = config.pipeline_model_parallel_size - (2 if uses_split_mtp_heads(config) else 1)
        split_depth = getattr(config, "loop_ring_mtp_split_depth", 0)
        if split_depth and is_last_vp_stage and pp_rank == config.pipeline_model_parallel_size - 1:
            return config.mtp_num_layers - split_depth
        num_layers_to_build = (
            (split_depth or config.mtp_num_layers)
            if pp_rank == mtp_stage and is_last_vp_stage
            else 0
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


class _OffloadedTVTeacher:
    """Share one frozen teacher projection across all draft checkpoints of a microbatch."""

    def __init__(self, logits: Tensor):
        self.logits = logits
        self.device = logits.device

    def offload(self):
        """Move the shared teacher logits to CPU after the last forward uses them."""
        self.logits = self.logits.cpu()

    def get(self) -> Tensor:
        """Bring the teacher logits back once for all draft replays."""
        if self.logits.device != self.device:
            self.logits = self.logits.to(self.device)
        return self.logits


_GRAPH_TV_SCALE: ContextVar[Optional[Tensor]] = ContextVar("graph_tv_scale", default=None)


@contextmanager
def graph_tv_scale_scope(scale: Tensor):
    """Bind the scheduler's device scale only for the current microbatch forward."""
    if scale.dtype != torch.float32 or scale.numel() != 1 or scale.requires_grad:
        raise ValueError("Graph TV requires a detached scalar FP32 loss scale.")
    token = _GRAPH_TV_SCALE.set(scale)
    try:
        yield
    finally:
        _GRAPH_TV_SCALE.reset(token)


class _GraphTVGradInjector(torch.autograd.Function):
    """Connect each draft to its own rows in a single microbatch-local gradient buffer."""

    @staticmethod
    def forward(ctx, main, packed_grads, *drafts):
        """Keep the precomputed draft gradients alive until the main backward."""
        if len(drafts) != packed_grads.size(0) or packed_grads.requires_grad:
            raise RuntimeError("Invalid graph TV gradient buffer.")
        # The gradient allocation has a consumer in the captured outer backward.
        # Saving it here keeps the storage live through that use in the graph pool.
        ctx.save_for_backward(packed_grads)
        return main

    @staticmethod
    def backward(ctx, main_grad):
        """Pass through the main gradient and return one gradient per draft."""
        (packed_grads,) = ctx.saved_tensors
        return main_grad, None, *packed_grads.unbind(0)


def _inject_tv_chunk_gradients(
    draft_distance: Callable,
    depth_args: list,
    rows: slice,
    chain_mask: Tensor,
    scale: float,
    normalizer: Tensor,
    per_token: bool,
    acceptance_out: Tensor,
    prefix_out: Tensor,
    *,
    upstream_scale: Optional[Tensor] = None,
) -> tuple[Tensor, ...]:
    """Differentiate one token slice jointly across depths, stopping at the draft inputs."""
    inputs = []
    distances = []
    for hidden, target, indices, valid, halo in depth_args:
        leaf = hidden[rows].detach().requires_grad_(True)
        inputs.append(leaf)
        distances.append(draft_distance(leaf, target, indices[rows], valid[rows], halo))

    # Later depths contribute to the gradient of every earlier acceptance.
    acceptance = 1.0 - torch.stack(distances)
    loss, prefixes = mtp_e2e_prefix_objective(acceptance)
    acceptance_out[:, rows].copy_(acceptance.detach())
    prefix_out[:, rows].copy_(prefixes.detach())
    term = scale * (loss * chain_mask[rows])
    term = term * normalizer if per_token else term / normalizer
    # The schedule publishes the same FP32 scale as MTPLossAutoScaler before
    # forward. Scaling a stored BF16 dHidden afterwards changes rounding.
    if upstream_scale is None:
        upstream_scale = MTPLossAutoScaler.main_loss_backward_scale
    upstream = torch.ones_like(term) * upstream_scale
    return torch.autograd.grad(term, inputs, grad_outputs=upstream)


def _process_mtp_e2e_tv_loss(
    hidden_states_list: tuple[Tensor, ...],
    loss_mask: Tensor,
    output_layer: Callable,
    output_weight: Tensor,
    runtime_gather_output: Optional[bool],
    is_training: bool,
    config: TransformerConfig,
    cp_group: Optional[torch.distributed.ProcessGroup],
    tp_group: Optional[torch.distributed.ProcessGroup],
    dp_cp_group: Optional[torch.distributed.ProcessGroup],
    packed_seq_params: Optional[PackedSeqParams],
    scale_logits_fn: Optional[Callable[[Tensor], Tensor]],
    sequence_roll_context: Optional[MTPSequenceRollContext],
    derived_labels_from_input_ids: bool,
    main_hidden_states: Optional[Tensor] = None,
    mtp_input_mask: Optional[Tensor] = None,
) -> Tensor:
    """Apply the end-to-end TV objective to MTP draft hidden states.

    The frozen backbone is projected once. For depth ``i``, its target logits are
    shifted by ``i + 1`` positions to align with the MTP draft distribution for
    the same future token. Only start positions with a complete chain across all
    configured MTP depths contribute to the objective.
    """
    hidden_states = hidden_states_list[0]
    logits_are_vocab_sharded = _mtp_logits_are_vocab_sharded(output_layer, runtime_gather_output)
    early = (
        is_training
        and torch.is_grad_enabled()
        and getattr(config, "mtp_loss_early_backward", False)
    )
    graph_tv = early and getattr(config, "mtp_tv_full_graph_early_backward", False)
    graph_scale = None
    if graph_tv:
        graph_scale = _GRAPH_TV_SCALE.get()
        if graph_scale is None or graph_scale.device != output_weight.device:
            raise RuntimeError("Graph TV needs the current microbatch's device loss scale.")
    if early and (not config.mtp_detach_heads or output_weight.requires_grad):
        raise ValueError("Early TV backward requires detached output weights and MTP inputs.")

    # Project the frozen backbone once, then align each target distribution by
    # rolling logits. Re-projecting one shifted hidden tensor per MTP depth would
    # add a full vocabulary GEMM for every draft step.
    with torch.no_grad():
        target_logits, _ = output_layer(
            hidden_states.detach(),
            weight=output_weight,
            runtime_gather_output=runtime_gather_output,
        )
        if scale_logits_fn is not None:
            target_logits = scale_logits_fn(target_logits)
    if mtp_input_mask is not None:
        assert mtp_input_mask.shape == loss_mask.shape, "MTP input mask must match loss mask."
        mtp_input_mask = mtp_input_mask.bool()
    num_depths = config.mtp_num_layers
    max_offset = num_depths + int(derived_labels_from_input_ids)
    # Absolute addressing covers the target logits and loss mask only. A conditioning
    # mask or the contiguous attention CP layout keeps the cumulative-roll path.
    tv_roll_context = None
    if mtp_input_mask is None and getattr(config, "attention_cp_layout", None) != "contiguous":
        tv_roll_context = prepare_mtp_sequence_roll_fields(
            sequence_roll_context,
            (
                MTPSequenceRollField("target_logits", target_logits, 0, 1, 0),
                MTPSequenceRollField("loss_mask", loss_mask, -1, 0, 0),
            ),
            max_offset=max_offset,
        )
    use_prepared_roll_rows = tv_roll_context is not None
    if early and not use_prepared_roll_rows:
        raise ValueError("Early TV backward needs prepared target rows for all draft depths.")

    # The legacy path keeps vocabulary before sequence because roll_tensor
    # operates on the final dimension. The addressed path leaves target logits
    # in their native [sequence, batch, vocab] layout and reads them directly.
    if use_prepared_roll_rows:
        assert tv_roll_context is not None
        aligned_loss_masks = tv_roll_context.materialize_all("loss_mask")
        current_loss_mask = loss_mask
        original_loss_mask = aligned_loss_masks[0] if derived_labels_from_input_ids else loss_mask
    else:
        target_logits = target_logits.permute(1, 2, 0)
        current_loss_mask = loss_mask
        if derived_labels_from_input_ids:
            current_loss_mask = roll_tensor(
                [current_loss_mask],
                shifts=-1,
                dims=-1,
                cp_group=cp_group,
                packed_seq_params=packed_seq_params,
                cp_layout=config.attention_cp_layout,
                roll_context=sequence_roll_context,
                sequence_fields=["loss_mask"],
                roll_depth=0,
            )[0]
        original_loss_mask = current_loss_mask

    original_num_tokens = original_loss_mask.sum() if config.calculate_per_token_loss else None
    chain_valid = torch.ones_like(loss_mask, dtype=torch.bool)
    tv_distances = []
    depth_args = []
    recompute_draft = (
        is_training and torch.is_grad_enabled() and getattr(config, "mtp_recompute_tv_heads", False)
    )
    teacher = None
    if recompute_draft and getattr(config, "mtp_offload_tv_teacher", False):
        if not use_prepared_roll_rows:
            raise ValueError("mtp_offload_tv_teacher requires addressed MTP target rows")
        teacher = _OffloadedTVTeacher(tv_roll_context.address("target_logits", 1).source)

    def draft_distance(draft_hidden, target, row_indices, valid_rows, halo, span=None):
        if isinstance(target, _OffloadedTVTeacher):
            target = target.get()
        draft_logits, _ = output_layer(
            draft_hidden, weight=output_weight, runtime_gather_output=runtime_gather_output
        )
        if scale_logits_fn is not None:
            draft_logits = scale_logits_fn(draft_logits)
        if span is not None:
            start, width, shards, local_length = span

            def select_rows(tensor):
                # Sequence-parallel projections gather this slice from each TP
                # rank in rank-major order. Keep batch and vocabulary intact.
                return (
                    tensor.unflatten(0, (shards, local_length))
                    .narrow(1, start, width)
                    .flatten(0, 1)
                )

            if row_indices is None:
                target = select_rows(target)
            else:
                row_indices = select_rows(row_indices).contiguous()
                valid_rows = select_rows(valid_rows).contiguous()
        if row_indices is None:
            return vocab_parallel_tv_distance(
                draft_logits,
                target,
                tp_group=tp_group,
                logits_are_vocab_sharded=logits_are_vocab_sharded,
            )
        return vocab_parallel_tv_distance(
            draft_logits,
            target,
            tp_group=tp_group,
            logits_are_vocab_sharded=logits_are_vocab_sharded,
            target_row_indices=row_indices,
            target_valid_rows=valid_rows,
            target_halo_logits=halo,
        )

    def compare(draft_hidden, target, *args):
        if recompute_draft:
            return torch_checkpoint(
                draft_distance,
                draft_hidden,
                teacher if teacher is not None else target,
                *args,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        return draft_distance(draft_hidden, target, *args)

    def compare_depth(draft_hidden, target, row_indices, valid_rows, halo):
        chunk_size = getattr(config, "mtp_tv_head_chunk_size", 0)
        local_length = draft_hidden.size(0)
        if not chunk_size or chunk_size >= local_length:
            return compare(draft_hidden, target, row_indices, valid_rows, halo)
        # The full teacher projection already assembled all sequence-parallel
        # shards. Apply the same rank ordering to addresses and scalar distances.
        shards = target.size(0) // local_length
        chunks = []
        for start in range(0, local_length, chunk_size):
            hidden_chunk = draft_hidden[start : start + chunk_size]
            width = hidden_chunk.size(0)
            distance = compare(
                hidden_chunk,
                target,
                row_indices,
                valid_rows,
                halo,
                (start, width, shards, local_length),
            )
            chunks.append(distance.unflatten(0, (shards, width)))
        return torch.cat(chunks, dim=1).flatten(0, 1)

    for mtp_layer_number in range(num_depths):
        if use_prepared_roll_rows:
            assert tv_roll_context is not None
            target_address = tv_roll_context.address("target_logits", mtp_layer_number + 1)
            current_loss_mask = aligned_loss_masks[
                mtp_layer_number + int(derived_labels_from_input_ids)
            ]
        else:
            target_logits = roll_tensor(
                [target_logits],
                shifts=-1,
                dims=-1,
                cp_group=cp_group,
                packed_seq_params=packed_seq_params,
                cp_layout=config.attention_cp_layout,
                fill_values=[0],
            )[0]
            mask_fields = [current_loss_mask]
            mask_names = ["loss_mask"]
            if mtp_input_mask is not None:
                mask_fields.append(mtp_input_mask)
                mask_names.append("mtp_input_mask")
            rolled_masks = roll_tensor(
                mask_fields,
                shifts=-1,
                dims=-1,
                cp_group=cp_group,
                packed_seq_params=packed_seq_params,
                cp_layout=config.attention_cp_layout,
                # RL labels have already advanced once; conditioning validity has not.
                roll_context=(
                    None
                    if derived_labels_from_input_ids and mtp_input_mask is not None
                    else sequence_roll_context
                ),
                sequence_fields=mask_names,
                roll_depth=mtp_layer_number + int(derived_labels_from_input_ids),
            )
            current_loss_mask = rolled_masks[0]
            if mtp_input_mask is not None:
                mtp_input_mask = rolled_masks[1]
                chain_valid &= mtp_input_mask
        chain_valid &= current_loss_mask.bool()

        if use_prepared_roll_rows:
            args = (
                hidden_states_list[mtp_layer_number + 1],
                target_address.source,
                target_address.row_indices,
                target_address.valid_rows,
                target_address.halo,
            )
        else:
            args = (
                hidden_states_list[mtp_layer_number + 1],
                target_logits.permute(2, 0, 1),
                None,
                None,
                None,
            )
        if early:
            depth_args.append(args)
        else:
            tv_distances.append(compare_depth(*args))

    if teacher is not None:
        # All original draft forwards have consumed the same GPU tensor. The
        # checkpoints retain this holder and restore its logits once on replay.
        teacher.offload()
    main_output = hidden_states if main_hidden_states is None else main_hidden_states
    chain_mask = chain_valid.transpose(0, 1).float()
    num_tokens = chain_mask.sum()
    assert config.mtp_loss_scaling_factor is not None
    masked_e2e_tv_loss = None
    if early:
        # Local TP1 rows already match the teacher address order. Reuse the
        # single CP halo and normalize by counts for the entire microbatch.
        drafts = hidden_states_list[1:]
        length = drafts[0].size(0)
        if len(drafts) != num_depths or any(h.shape[:2] != chain_mask.shape for h in drafts):
            raise ValueError("Early TV backward needs one local draft row per mask position.")
        chunk_size = config.mtp_tv_head_chunk_size
        normalizer = num_tokens.clamp(min=1)
        if config.calculate_per_token_loss:
            assert original_num_tokens is not None
            normalizer = original_num_tokens / normalizer
        per_step_acceptance = chain_mask.new_empty((num_depths, *chain_mask.shape))
        prefix_losses = torch.empty_like(per_step_acceptance)
        if graph_tv:
            # Capture both the chunk writers and all draft consumers in this iteration.
            # Never reuse a module-global buffer across microbatches or graph instances.
            if any(h.shape != drafts[0].shape or h.dtype != drafts[0].dtype for h in drafts):
                raise ValueError("Graph TV draft shapes and dtypes must match.")
            buffers = drafts[0].new_empty((num_depths, *drafts[0].shape))
        else:
            buffers = [torch.empty_like(h) for h in drafts]
        for start in range(0, length, chunk_size):
            rows = slice(start, start + chunk_size)
            gradients = _inject_tv_chunk_gradients(
                draft_distance,
                depth_args,
                rows,
                chain_mask,
                config.mtp_loss_scaling_factor,
                normalizer,
                config.calculate_per_token_loss,
                per_step_acceptance,
                prefix_losses,
                upstream_scale=graph_scale,
            )
            for depth, grad in enumerate(gradients):
                buffers[depth][rows].copy_(grad)
            del grad, gradients
        if graph_tv:
            main_output = _GraphTVGradInjector.apply(main_output, buffers, *drafts)
        else:
            for draft, buffer in zip(drafts, buffers):
                main_output = _MTPHeadGradInjector.apply(main_output, draft, buffer)
    else:
        per_step_acceptance = 1.0 - torch.stack(tv_distances, dim=0)
        e2e_tv_loss, prefix_losses = mtp_e2e_prefix_objective(per_step_acceptance)
        masked_e2e_tv_loss = e2e_tv_loss * chain_mask

    if is_training:
        collect_acceptance = MTPLossLoggingHelper.should_collect_acceptance()
        for mtp_layer_number in range(config.mtp_num_layers):
            correct = None
            total = None
            if collect_acceptance:
                correct = torch.sum(per_step_acceptance[mtp_layer_number] * chain_mask)
                total = num_tokens
            MTPLossLoggingHelper.save_loss_to_tracker(
                torch.sum(prefix_losses[mtp_layer_number] * chain_mask),
                num_tokens,
                mtp_layer_number,
                config.mtp_num_layers,
                correct=correct,
                total=total,
                avg_group=dp_cp_group,
                calculate_per_token_loss=config.calculate_per_token_loss,
            )

    if early:
        # The injected gradients already contain the full loss scale.
        return main_output
    assert masked_e2e_tv_loss is not None
    if config.calculate_per_token_loss:
        assert original_num_tokens is not None
        normalized_loss = (
            config.mtp_loss_scaling_factor
            * masked_e2e_tv_loss
            * (original_num_tokens / num_tokens.clamp(min=1))
        )
    else:
        normalized_loss = (
            config.mtp_loss_scaling_factor * masked_e2e_tv_loss / num_tokens.clamp(min=1)
        )
    return MTPLossAutoScaler.apply(main_output, normalized_loss)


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
    labels: Optional[Tensor],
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
    sequence_roll_context: Optional[MTPSequenceRollContext] = None,
    mtp_input_mask: Optional[Tensor] = None,
    metric_avg_group: Optional[torch.distributed.ProcessGroup] = None,
    main_hidden_states: Optional[Tensor] = None,
    dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
    runtime_gather_output: Optional[bool] = None,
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
        sequence_roll_context (Optional[MTPSequenceRollContext]): Layout-specific
            metadata shared by MTP rolls in this microbatch.
        dp_cp_group (Optional[ProcessGroup]): Data and context parallelism process group.
            Training callers that omit it use the default MPU group for either objective.
        runtime_gather_output (Optional[bool]): Compatibility argument. MTP losses always
            use vocab-sharded logits, independently of the outer model output format.

    Returns:
        Tensor: Updated hidden states after MTP loss processing (first chunk only).
    """
    runtime_gather_output = False
    cp_group = resolve_cp_group(cp_group, packed_seq_params)
    hidden_states_list = torch.chunk(hidden_states, 1 + config.mtp_num_layers, dim=0)
    hidden_states = hidden_states_list[0] if main_hidden_states is None else main_hidden_states

    derived_labels_from_input_ids = labels is None
    if derived_labels_from_input_ids:
        if input_ids is None:
            return hidden_states
        if loss_mask is None:
            loss_mask = torch.ones_like(input_ids)
    elif loss_mask is None:
        loss_mask = torch.ones_like(labels)

    assert loss_mask is not None

    # Standalone callers may pass the owner directly. Detaching the shard first
    # would discard its GTP group before the draft and teacher project logits.
    output_weight = materialize_gtp_output_weight(output_layer, output_weight)
    if config.mtp_detach_heads:
        if output_weight is not None:
            output_weight = output_weight.detach()
        else:
            output_weight = output_layer.weight.detach()

    if dp_cp_group is None:
        dp_cp_group = metric_avg_group
    if is_training and dp_cp_group is None:
        # Migration fallback for training callers that omit the logging group.
        dp_cp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
    if metric_avg_group is None:
        metric_avg_group = dp_cp_group

    # Preserve CE-only behavior for config-like callers predating KD options.
    ce_enabled = getattr(config, "mtp_ce_loss_weight", 1.0) > 0
    kd_enabled = is_training and getattr(config, "mtp_kl_loss_weight", 0.0) > 0

    if config.mtp_loss_type == "e2e_tv":
        assert getattr(config, "mtp_ce_loss_weight", 1.0) == 1.0 and not (
            getattr(config, "mtp_kl_loss_weight", 0.0) > 0
        ), "mtp_loss_type='e2e_tv' does not support MTP CE/KD loss weights."
        assert output_weight is not None
        return _process_mtp_e2e_tv_loss(
            # The first MTP chunk is already in the draft's CP layout. The separate
            # decoder output may use a different layout and is only the return payload.
            hidden_states_list=hidden_states_list,
            loss_mask=loss_mask,
            output_layer=output_layer,
            output_weight=output_weight,
            runtime_gather_output=runtime_gather_output,
            is_training=is_training,
            config=config,
            cp_group=cp_group,
            tp_group=tp_group,
            dp_cp_group=metric_avg_group,
            packed_seq_params=packed_seq_params,
            scale_logits_fn=scale_logits_fn,
            sequence_roll_context=sequence_roll_context,
            derived_labels_from_input_ids=derived_labels_from_input_ids,
            main_hidden_states=main_hidden_states,
            mtp_input_mask=mtp_input_mask,
        )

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

    label_source = input_ids if derived_labels_from_input_ids else labels
    assert label_source is not None
    label_key = "input_ids" if derived_labels_from_input_ids else "labels"
    max_offset = config.mtp_num_layers + int(derived_labels_from_input_ids)
    cumulative_mtp_input_mask = None
    # LanguageModule's loss can return the argmax of the logits from its cross entropy, which
    # spares the acceptance metric a pass over them. Only request it when acceptance counts
    # are collected for this microbatch.
    loss_returns_argmax = (
        is_training
        and MTPLossLoggingHelper.should_collect_acceptance()
        and _accepts_return_argmax(compute_language_model_loss)
    )
    if mtp_input_mask is not None:
        assert mtp_input_mask.shape == loss_mask.shape, "MTP input mask must match loss mask."
        mtp_input_mask = mtp_input_mask.to(dtype=torch.bool)
    # Absolute addressing covers the labels and loss mask only. A conditioning mask or
    # the contiguous attention CP layout keeps the cumulative-roll path.
    loss_roll_context = None
    if mtp_input_mask is None and getattr(config, "attention_cp_layout", None) != "contiguous":
        loss_roll_context = prepare_mtp_sequence_roll_fields(
            sequence_roll_context,
            (
                MTPSequenceRollField(label_key, label_source, -1, 0, 0),
                MTPSequenceRollField("loss_mask", loss_mask, -1, 0, 0),
            ),
            max_offset=max_offset,
        )
    use_prepared_roll_rows = loss_roll_context is not None
    if use_prepared_roll_rows:
        assert loss_roll_context is not None
        aligned_labels = loss_roll_context.materialize_all(label_key)
        aligned_loss_masks = loss_roll_context.materialize_all("loss_mask")
        original_loss_mask = aligned_loss_masks[0] if derived_labels_from_input_ids else loss_mask
        mtp_labels = label_source
    else:
        # Preserve the original cumulative-roll path exactly. RL first derives
        # SFT-format labels/mask at offset one; every MTP depth then rolls once.
        mtp_labels = label_source
        if derived_labels_from_input_ids:
            mtp_labels, loss_mask = roll_tensor(
                [mtp_labels, loss_mask],
                shifts=-1,
                dims=-1,
                cp_group=cp_group,
                packed_seq_params=packed_seq_params,
                cp_layout=config.attention_cp_layout,
                roll_context=sequence_roll_context,
                sequence_fields=["input_ids", "loss_mask"],
                roll_depth=0,
            )
        original_loss_mask = loss_mask

    # Store the original number of tokens before rolling for proper normalization
    # when calculate_per_token_loss is enabled. This ensures MTP gradients are
    # correctly scaled relative to the main loss gradients in finalize_model_grads.
    original_num_tokens = original_loss_mask.sum()
    cp_size = cp_group.size() if cp_group is not None else 1

    # KD needs materialized student logits, so it uses the unfused projection.
    fuse_linear_cross_entropy = (
        config.cross_entropy_loss_fusion
        and config.cross_entropy_fusion_impl == "linear"
        and not kd_enabled
    )
    contiguous_roll = config.attention_cp_layout == "contiguous" or (
        packed_seq_params is not None and packed_seq_params.cp_partition_mode == "contiguous"
    )
    # Early backward: fwd(head) -> bwd(head) per depth so at most one head's logits/softmax is
    # resident at a time. Needs a live graph and cannot run inside CUDA-graph capture/warmup.
    early_backward = False
    if getattr(config, "mtp_loss_early_backward", False) and torch.is_grad_enabled():
        from megatron.core.transformer.cuda_graphs import is_graph_capturing, is_graph_warmup

        early_backward = not (is_graph_capturing() or is_graph_warmup())

    for mtp_layer_number in range(config.mtp_num_layers):
        if use_prepared_roll_rows:
            offset_index = mtp_layer_number + int(derived_labels_from_input_ids)
            mtp_labels = aligned_labels[offset_index]
            loss_mask = aligned_loss_masks[offset_index]
            layer_loss_mask = loss_mask
        else:
            roll_fields = [mtp_labels, loss_mask]
            sequence_fields = [label_key, "loss_mask"]
            if mtp_input_mask is not None:
                if contiguous_roll:
                    # Contiguous CP exchanges all fields in one grouped P2P batch.
                    roll_fields.append(mtp_input_mask)
                    sequence_fields.append("mtp_input_mask")
                else:
                    # Zigzag CP rolls each field separately. Co-roll both masks so
                    # conditioning validity adds no communication round trip.
                    roll_fields[1] = torch.cat(
                        (loss_mask, mtp_input_mask.to(dtype=loss_mask.dtype)), dim=0
                    )
            # RL labels have already rolled once; conditioning validity has not.
            # A grouped fallback preserves those distinct depths without reusing a
            # label-depth prefetched halo for the conditioning mask.
            roll_context = (
                None
                if derived_labels_from_input_ids and mtp_input_mask is not None
                else sequence_roll_context
            )
            rolled_fields = roll_tensor(
                roll_fields,
                shifts=-1,
                dims=-1,
                cp_group=cp_group,
                packed_seq_params=packed_seq_params,
                cp_layout=config.attention_cp_layout,
                roll_context=roll_context,
                sequence_fields=sequence_fields,
                roll_depth=mtp_layer_number + int(derived_labels_from_input_ids),
            )
            mtp_labels, loss_mask = rolled_fields[:2]
            layer_loss_mask = loss_mask
            if mtp_input_mask is not None:
                if contiguous_roll:
                    mtp_input_mask = rolled_fields[2]
                else:
                    loss_mask, mtp_input_mask = loss_mask.chunk(2, dim=0)
                    mtp_input_mask = mtp_input_mask.to(dtype=torch.bool)
                cumulative_mtp_input_mask = (
                    mtp_input_mask
                    if cumulative_mtp_input_mask is None
                    else cumulative_mtp_input_mask & mtp_input_mask
                )
                layer_loss_mask = loss_mask * cumulative_mtp_input_mask
        num_tokens = layer_loss_mask.sum()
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
        ce_loss = kd_loss = None
        if fuse_linear_cross_entropy:
            mtp_hidden_states = head_input
            if scale_logits_fn is not None:
                # The fused kernel never materialises the logits; the output layer has no bias,
                # so muP's logit scaling is applied to its input instead.
                mtp_hidden_states = scale_logits_fn(mtp_hidden_states)
            ce_loss = output_layer(
                mtp_hidden_states,
                weight=output_weight,
                runtime_gather_output=runtime_gather_output,
                output_cross_entropy_loss=True,
                labels=mtp_labels,
            )
            # Fused linear cross entropy does not materialize logits, so MTP
            # acceptance counts cannot be computed for this layer.
            mtp_logits = None
            mtp_preds = None
        else:
            mtp_logits, _ = output_layer(
                head_input, weight=output_weight, runtime_gather_output=runtime_gather_output
            )
            if scale_logits_fn is not None:
                mtp_logits = scale_logits_fn(mtp_logits)
            if is_observing_tensor("mtp_logits"):
                gather_output = (
                    getattr(output_layer, "gather_output")
                    if runtime_gather_output is None
                    else runtime_gather_output
                )
                observe_tensor(
                    output_layer,
                    f"mtp_logits.{mtp_layer_number}",
                    "mtp_logits",
                    mtp_logits,
                    tp_shard_dim=None if gather_output else -1,
                    sequence_dim=0,
                    batch_dim=1,
                )
            mtp_preds = None
            if ce_enabled:
                # Native CE may overwrite its input; KD backward needs the original logits.
                ce_logits = mtp_logits.clone() if kd_enabled else mtp_logits
                if loss_returns_argmax:
                    ce_loss, mtp_preds = compute_language_model_loss(
                        mtp_labels, ce_logits, return_argmax=True
                    )
                else:
                    ce_loss = compute_language_model_loss(mtp_labels, ce_logits)
                # Drop the alias now. Under early backward it would otherwise keep this head's
                # [s, b, v] logits (or their KD clone) alive while the next head projects.
                del ce_logits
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
        if ce_loss is not None:
            ce_loss = layer_loss_mask * ce_loss
        ce_weight = getattr(config, "mtp_ce_loss_weight", 1.0)
        mtp_loss = ce_loss if ce_loss is None or ce_weight == 1.0 else ce_weight * ce_loss
        if kd_loss is not None:
            kd_term = config.mtp_kl_loss_weight * kd_loss
            mtp_loss = kd_term if mtp_loss is None else mtp_loss + kd_term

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
            correct = None
            total = None
            if mtp_logits is not None and MTPLossLoggingHelper.should_collect_acceptance():
                correct, total = _compute_mtp_acceptance_counts(
                    mtp_logits, mtp_labels, layer_loss_mask, tp_group=tp_group, preds=mtp_preds
                )

            if metric_avg_group is None:
                metric_avg_group = parallel_state.get_data_parallel_group(
                    with_context_parallel=True
                )
            per_token = config.calculate_per_token_loss
            MTPLossLoggingHelper.save_loss_to_tracker(
                torch.sum(mtp_loss.detach()),
                num_tokens if per_token else normalization_tokens,
                mtp_layer_number,
                config.mtp_num_layers,
                correct=correct,
                total=total,
                avg_group=metric_avg_group,
                calculate_per_token_loss=per_token,
                ce_loss_sum=torch.sum(ce_loss.detach()) if ce_loss is not None else None,
                cp_size=1 if per_token else cp_size,
            )
            if kd_enabled:
                MTPLossLoggingHelper.save_kd_loss_to_tracker(
                    torch.sum(kd_loss.detach()),
                    num_tokens,
                    mtp_layer_number,
                    config.mtp_num_layers,
                    metric_avg_group,
                )
        mtp_loss_scale = config.mtp_loss_scaling_factor / config.mtp_num_layers
        if config.calculate_per_token_loss and getattr(
            config, "mtp_normalize_loss_by_main_tokens", False
        ):
            # Preserve the loss as a sum. Gradient finalization divides the accumulated main
            # and MTP gradients once by the global main-loss token count, making the result
            # invariant to rank and microbatch partitioning.
            mtp_loss_normalized = mtp_loss_scale * mtp_loss
        elif config.calculate_per_token_loss:
            # finalize_model_grads divides by the global main-loss token count.
            # Use one main/MTP token ratio for this logical microbatch, independent
            # of its CP partition. Rolling and masking can leave different ratios
            # (or no valid tokens) on individual ranks. Keep the local counts above
            # unchanged for logging, which reduces them separately over DP+CP.
            # Clamp only after the collective; empty ranks must participate too.
            # This preserves CP partition invariance, not a global MTP-token mean
            # across different DP microbatches with different main/MTP ratios.
            mtp_loss_normalized = (
                mtp_loss_scale
                * mtp_loss
                * (normalization_original_tokens / safe_normalization_tokens)
            )
        else:
            # The legacy path averages parameter gradients over DP and CP.
            # Compensate the CP average when using a CP-wide denominator.
            mtp_loss_normalized = mtp_loss_scale * cp_size * mtp_loss / safe_normalization_tokens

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
            del mtp_loss, mtp_loss_normalized, mtp_logits, mtp_preds, head_input
            del ce_loss, kd_loss
            hidden_states = _MTPHeadGradInjector.apply(hidden_states, head_hidden, head_grad)
        else:
            hidden_states = MTPLossAutoScaler.apply(hidden_states, mtp_loss_normalized)

    return hidden_states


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

    # Class-level default so layers assembled without ``__init__`` (unit tests build them
    # with ``__new__`` and a minimal config namespace) take the plain MTP forward path;
    # ``__init__`` overrides it from ``config.enable_attention_residuals``.
    attn_res_enabled: bool = False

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
            hash_moe_layer_threshold (int, optional): Global Hybrid layer-number threshold used
                to select hash-routed MoE layers in the nested HybridStack.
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
        if self.config.mtp_repeated_layer_shared_components and self.is_hybrid_mtp:
            from megatron.core.transformer.experimental_attention_variant.dsa_layer_config import (
                DSALayerConfig,
            )
            from megatron.core.transformer.moe.moe_layer_config import MoELayerConfig

            if tuple(type(layer) for layer in self.mtp_layer_config_list) != (
                DSALayerConfig,
                MoELayerConfig,
            ):
                raise ValueError(
                    "Hybrid repeated MTP sharing requires a "
                    "/DE depth (one DSA and one MoE sublayer)."
                )
        if self.is_hybrid_mtp and not self.mtp_layer_config_list:
            raise ValueError("Hybrid MTP layer config list must be non-empty")
        if self.is_hybrid_mtp and hybrid_submodules is None:
            raise ValueError(
                "Hybrid MTP requires hybrid_submodules with either mtp_layer_pattern "
                "or mtp_layer_config_list"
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

        self.mhc_enabled = self.config.enable_hyper_connections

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
            # eh_proj's input all-gather reuses the shared "tp" symmetric buffer right
            # after the preceding layer's all-gather (the fused rs-add-norm-ag terminates
            # with one, as does the previous MTP step's output all-gather), so it must
            # barrier before overwriting. Only the inference-optimized linear implements
            # this all-gather; other eh_proj impls have no such buffer to guard.
            if is_inference_column_parallel_linear(self.eh_proj):
                self.eh_proj.set_barrier_before_all_gather(True)
            self.e_proj = None
            self.h_proj = None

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
            if self.config.mtp_repeated_layer_shared_components:
                # The hybrid trunk's cross-layer index cache belongs to its own loop scope.
                # /DE depth zero must start a new selector. Hybrid IDs count the D and E
                # sublayers separately, so using that ID in the trunk's top-k cadence can
                # incorrectly turn the source into a skip layer (e.g. sublayer 157).
                layer_config_list[0].dsa_indexer_skip_topk_offset = self.config.num_layers + 1
            stack_config = self.config
            if self.config.moe_shortcut_disable_mtp:
                # The stack groups its layers from its own config, and each layer reads its
                # layer config, so both drop shortcut MoE. The decoder's config is untouched.
                stack_config = copy(self.config)
                for shortcut_config in (stack_config, *layer_config_list):
                    shortcut_config.moe_shortcut_connection = False
                    shortcut_config.moe_shortcut_parallel = False
                    shortcut_config.moe_shortcut_post_norm = False
            _loop_groups = getattr(stack_config, "loop_ring_recompute_group_sizes", None)
            _mtp_outer_full = stack_config.recompute_granularity == "full" or (
                stack_config.recompute_granularity == "selective"
                and _loop_groups is not None
                and any(g > 0 for g in _loop_groups)
            )
            if self.config.mtp_repeated_layer_shared_components and _mtp_outer_full:
                # One checkpoint encloses the entire /DE depth. Its latent-KV output is an
                # explicit autograd edge into all six consuming depths. Nested checkpoints
                # inside the stack would hide this edge from the source DSA backward.
                stack_config = copy(stack_config)
                stack_config.recompute_granularity = None
                stack_config.recompute_modules = None
                for layer_config in layer_config_list:
                    layer_config.recompute_granularity = None
                    layer_config.recompute_modules = None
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
                mtp_layer_number=self.layer_number,
                hash_moe_layer_threshold=hash_moe_layer_threshold,
                boundary_layout=self.config.attention_cp_layout,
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

        self.attn_res_enabled = self.config.enable_attention_residuals
        if self.attn_res_enabled:
            # Per-depth AttnRes output head: aggregates the trunk depth history
            # plus this MTP depth's partial sum before its final layernorm.
            self.final_attn_res = AttentionResidual(self.config)

        self.offload_context = nullcontext()

    def get_inner_quantization_context(self) -> AbstractContextManager:
        """Return the quantization context for fine-grained MTP execution."""
        if self.config.fp8 and self.config.fp8_recipe != Fp8Recipe.delayed:
            return get_fp8_context(self.config)
        if self.config.fp4:
            return get_fp4_context(self.config)
        return nullcontext()

    def _align_embedding_inputs(
        self,
        input_ids,
        position_ids,
        embedding,
        packed_seq_params,
        padding_mask,
        sequence_roll_context,
        roll_depth,
        mtp_input_mask,
        _inputs_pre_aligned,
        return_rolled_padding_mask,
    ):
        """Align token fields for one depth, including prefix depths on another stage."""
        rolled_padding_mask = padding_mask
        if not _inputs_pre_aligned:
            cp_group = resolve_cp_group(self.cp_group, packed_seq_params)

            # The parent model keeps a full-length mask, while subsequent MTP depths
            # receive the SP-local mask returned below. Gather only the latter.
            if (
                padding_mask is not None
                and self.config.sequence_parallel
                and padding_mask.shape != input_ids.shape
            ):
                padding_mask = gather_from_sequence_parallel_region(
                    padding_mask.transpose(0, 1).contiguous(),
                    tensor_parallel_output_grad=False,
                    group=self.tp_group,
                ).transpose(0, 1)
            tensors_to_roll = [input_ids]
            fill_values = [0]
            sequence_fields = ["input_ids"]
            roll_position_ids = getattr(embedding, 'add_position_embedding', True)
            if roll_position_ids:
                tensors_to_roll.append(position_ids)
                fill_values.append(0)
                sequence_fields.append("position_ids")
            if padding_mask is not None:
                tensors_to_roll.append(padding_mask)
                fill_values.append(True)
                sequence_fields.append("padding_mask")
            if mtp_input_mask is not None:
                assert (
                    mtp_input_mask.shape == input_ids.shape
                ), "MTP input mask must match token IDs."
                tensors_to_roll.append(mtp_input_mask.bool())
                fill_values.append(False)
                sequence_fields.append("mtp_input_mask")

            rolled_tensors = roll_tensor(
                tensors_to_roll,
                shifts=-1,
                dims=-1,
                cp_group=cp_group,
                packed_seq_params=packed_seq_params,
                cp_layout=self.config.attention_cp_layout,
                fill_values=fill_values,
                roll_context=sequence_roll_context,
                sequence_fields=sequence_fields,
                roll_depth=roll_depth,
            )
            input_ids = rolled_tensors[0]
            next_rolled_tensor = 1
            if roll_position_ids:
                position_ids = rolled_tensors[next_rolled_tensor]
                next_rolled_tensor += 1
            if padding_mask is not None:
                padding_mask = rolled_tensors[next_rolled_tensor]
                next_rolled_tensor += 1

            if mtp_input_mask is not None:
                mtp_input_mask = rolled_tensors[next_rolled_tensor].bool()
            rolled_padding_mask = padding_mask
            if padding_mask is not None and self.config.sequence_parallel:
                padding_mask = (
                    scatter_to_sequence_parallel_region(
                        padding_mask.transpose(0, 1).contiguous(), group=self.tp_group
                    )
                    .transpose(0, 1)
                    .contiguous()
                )
        else:
            # The block selects pre-aligned rows only without a conditioning mask, and
            # it scatters the aligned padding mask to the SP-local layout itself.
            assert mtp_input_mask is None, "Pre-aligned MTP inputs carry no conditioning mask."
            if (
                return_rolled_padding_mask
                and padding_mask is not None
                and padding_mask.shape != input_ids.shape
            ):
                rolled_padding_mask = (
                    gather_from_sequence_parallel_region(
                        padding_mask.transpose(0, 1).contiguous(),
                        tensor_parallel_output_grad=False,
                        group=self.tp_group,
                    )
                    .transpose(0, 1)
                    .contiguous()
                )
        return input_ids, position_ids, padding_mask, mtp_input_mask, rolled_padding_mask

    def _get_embeddings(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        embedding: Callable,
        hidden_states: torch.Tensor,
        packed_seq_params: Optional[PackedSeqParams] = None,
        padding_mask: Optional[torch.Tensor] = None,
        sequence_roll_context: Optional[MTPSequenceRollContext] = None,
        roll_depth: int = 0,
        mtp_input_mask: Optional[Tensor] = None,
        _inputs_pre_aligned: bool = False,
        return_rolled_padding_mask: bool = False,
    ):
        """Roll MTP inputs once and compute the next-depth token embeddings.

        Args:
            input_ids: Current-depth token IDs.
            position_ids: Position IDs corresponding to input_ids.
            embedding: Parent model's embedding module.
            hidden_states: Current-depth hidden states in [s, b, h] layout.
            packed_seq_params: Packed sequence layout metadata.
            padding_mask: Optional padding mask rolled with input IDs.
            sequence_roll_context: Layout-specific state shared by MTP rolls
                in this microbatch.
            roll_depth: Zero-based prediction depth selecting the prefetched
                successor row for this repeated roll.
            _inputs_pre_aligned: Internal block-to-layer contract indicating that
                input, learned position, and padding fields already represent the
                absolute shifted row for this depth.
            return_rolled_padding_mask: Also return, as a seventh value, the rolled
                full-length ``[b, s]`` padding mask before any sequence-parallel scatter
                (None without a padding mask): the indexer-loss row mask of this depth.
        """
        input_ids, position_ids, padding_mask, mtp_input_mask, rolled_padding_mask = (
            MultiTokenPredictionLayer._align_embedding_inputs(
                self,
                input_ids,
                position_ids,
                embedding,
                packed_seq_params,
                padding_mask,
                sequence_roll_context,
                roll_depth,
                mtp_input_mask,
                _inputs_pre_aligned,
                return_rolled_padding_mask,
            )
        )
        decoder_input = embedding(input_ids=input_ids, position_ids=position_ids)
        if mtp_input_mask is not None:
            valid_decoder_input = mtp_input_mask.transpose(0, 1).unsqueeze(-1)
            decoder_input = torch.where(valid_decoder_input, decoder_input, decoder_input.detach())
        if self.config.sequence_parallel and not getattr(
            embedding, "scatter_to_sequence_parallel", True
        ):
            decoder_input = scatter_to_sequence_parallel_region(decoder_input, group=self.tp_group)

        if self.config.mtp_detach_heads:
            decoder_input = decoder_input.detach()

        hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)
        # make_viewless_tensor no-ops when hidden_states is not a view (_base is None),
        # which happens after detach() with mtp_detach_heads. Activation
        # checkpointing requires at least one differentiable tensor input, so keep
        # MTP parameter gradients enabled explicitly.
        if not hidden_states.requires_grad:
            hidden_states.requires_grad_(True)

        if return_rolled_padding_mask:
            return (
                input_ids,
                position_ids,
                padding_mask,
                mtp_input_mask,
                decoder_input,
                hidden_states,
                rolled_padding_mask,
            )
        return input_ids, position_ids, padding_mask, mtp_input_mask, decoder_input, hidden_states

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
            n = self.config.num_residual_streams
            h = self.config.hidden_size
            # hidden_states is [s, b, n*h] (multi-stream).
            # hnorm operates per-stream on the h dimension.
            s, b, _ = hidden_states.shape
            hs_streams = hidden_states.view(s, b, n, h)
            hs_streams = apply_module(self.hnorm)(hs_streams)
            hs_streams = make_viewless_tensor(inp=hs_streams, requires_grad=True, keep_graph=True)
            # e_proj/h_proj are column-parallel projections on the same TP group with
            # gather_output=False, so both outputs hold the same hidden partition.
            # Add within the partition first, then gather once across TP ranks.
            e_out, _ = self.e_proj(decoder_input)
            # h_proj: applied per-stream on the h dimension
            h_out, _ = self.h_proj(hs_streams)
            s, b, n, _ = h_out.shape
            hidden_states = e_out.unsqueeze(2) + h_out
            if InferenceMode.is_active():
                hidden_states = inference_all_gather_from_tensor_model_parallel_region(
                    hidden_states, self.tp_group, self.config, barrier_before=True
                )
            else:
                hidden_states = gather_from_tensor_model_parallel_region(
                    hidden_states, group=self.tp_group
                )
            # Combine and flatten back to [s, b, n*h].
            s, b, n, h = hidden_states.shape
            hidden_states = hidden_states.reshape(s, b, n * h)
            if self.sequence_parallel:
                hidden_states = scatter_to_sequence_parallel_region(
                    hidden_states, group=self.tp_group
                )
        else:
            hidden_states = apply_module(self.hnorm)(hidden_states)
            hidden_states = make_viewless_tensor(
                inp=hidden_states, requires_grad=True, keep_graph=True
            )
            hidden_states = torch.cat((decoder_input, hidden_states), -1)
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
        input_ids: Optional[torch.Tensor] = None,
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
        attn_res_sources: Optional[tuple] = None,
        indexer_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Concatenates embeddings with hidden states and then applies transformer layer forward.

        ``indexer_padding_mask`` (``[b, s]`` bool, full length): when given, the transformer
        layer runs inside ``indexer_loss_padding_mask`` of it (the depth's rolled padding mask,
        so query rows whose input token is padding do not train its DSA indexer); None leaves
        any enclosing scope as it is.
        """
        if self.config.sequence_parallel:
            rng_context = tensor_parallel.get_cuda_rng_tracker().fork()
        else:
            rng_context = nullcontext()
        indexer_context = (
            nullcontext()
            if indexer_padding_mask is None
            else indexer_loss_padding_mask(indexer_padding_mask)
        )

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
            with transformer_layer_quantization_context, indexer_context:
                # Only AttnRes-enabled inner layers (a nested AttnRes HybridStack or
                # the GPT AttnResTransformerLayer) accept the trunk depth-source
                # tuple; plain MTP inner layers must not see the keyword.
                attn_res_kwargs = (
                    {"attn_res_sources": attn_res_sources} if self.attn_res_enabled else {}
                )
                if self.is_hybrid_mtp:
                    hidden_states = self.mtp_model_layer(
                        hidden_states=hidden_states,
                        attention_mask=attention_mask,
                        padding_mask=padding_mask,
                        rotary_pos_emb=rotary_pos_emb,
                        inference_context=inference_params,
                        packed_seq_params=packed_seq_params,
                        input_ids=input_ids,
                        packed_seq_params_by_layout=packed_seq_params_by_layout,
                        cp_layout_plan=cp_layout_plan,
                        **attn_res_kwargs,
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
                        input_ids=input_ids,
                        **attn_res_kwargs,
                    )

        if not self.mhc_enabled:
            hidden_states = self._postprocess(hidden_states, attn_res_sources=attn_res_sources)

        return hidden_states

    def _postprocess(self, hidden_states: torch.Tensor, attn_res_sources: Optional[tuple] = None):
        """
        Postprocesses the output of the transformer layers.
        """

        if self.attn_res_enabled:
            assert (
                attn_res_sources is not None
            ), "AttnRes MTP postprocess requires the trunk depth-source tuple."
            # Per-depth output head: this depth's partial sum joins the trunk
            # depth history for the final aggregation.
            nvtx_range_push(msg="attn_res.mtp_final_aggregate")
            hidden_states = self.final_attn_res([*attn_res_sources, hidden_states])
            nvtx_range_pop(msg="attn_res.mtp_final_aggregate")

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
        hidden_states = make_viewless_tensor(
            inp=hidden_states, requires_grad=False, keep_graph=False
        )
        hidden_states = self._proj_and_transformer_layer(
            hidden_states=hidden_states,
            decoder_input=decoder_input,
            input_ids=next_token_ids,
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
        input_ids: Optional[Tensor] = None,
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
        indexer_padding_mask: Optional[Tensor] = None,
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
            not self.is_hybrid_mtp or self.config.mtp_repeated_layer_shared_components
        ), "Ordinary hybrid MTP delegates full recomputation to its nested HybridStack."
        layer_kwargs = (
            {} if indexer_padding_mask is None else {"indexer_padding_mask": indexer_padding_mask}
        )

        # Source shared tensors must leave checkpoint as outputs and enter consumers as
        # explicit inputs. Capturing only their payload would bypass checkpoint's
        # autograd boundary and lose the consumer-to-source KV gradient path.
        shared_attention = None
        bind_sharing_carrier = nullcontext
        is_source = False
        shared_inputs = ()
        # /DE puts the repeated DSA in the first physical sublayer. Its physical index is
        # trunk_depth + 1, just as in a GPT MTP layer. The second sublayer runs its own MoE.
        attention_layer = (
            self.mtp_model_layer.layers[0] if self.is_hybrid_mtp else self.mtp_model_layer
        )
        core_attention = getattr(
            getattr(attention_layer, "self_attention", None), "core_attention", None
        )
        layer_number = getattr(core_attention, "layer_number", None)
        # The replay runs after the MTP block has moved on; it restores this call's depth.
        repeated_depth = mtp_repeated_depth(layer_number) if layer_number is not None else None
        if repeated_depth is not None and hasattr(core_attention, "get_mtp_checkpoint_tensors"):
            from megatron.core.transformer.experimental_attention_variant.dsa import (
                dsa_forward_carrier_binder,
            )

            # The replay receives a detached copy of the mask; rebind this forward's carrier.
            bind_sharing_carrier = dsa_forward_carrier_binder(
                packed_seq_params, attention_mask, self.config
            )
        if getattr(self.config, "mtp_repeated_layer_shared_components", None):
            shared_attention = core_attention
            if repeated_depth is None:
                raise RuntimeError(
                    "Repeated-MTP sharing requires the MTP block to mark the running prediction "
                    "depth before the MTP layer runs."
                )
            is_source = repeated_depth == 0
            if not is_source:
                shared_inputs = shared_attention.get_mtp_checkpoint_tensors(
                    packed_seq_params, attention_mask
                )

        def custom_forward(
            hidden_states,
            decoder_input,
            input_ids,
            attention_mask,
            padding_mask,
            context,
            context_mask,
            rotary_pos_emb,
            rotary_pos_cos,
            rotary_pos_sin,
            sequence_len_offset,
            *shared_tensors,
        ):
            with mtp_repeated_depth_scope(layer_number, repeated_depth), bind_sharing_carrier():
                return layer_forward(
                    hidden_states,
                    decoder_input,
                    input_ids,
                    attention_mask,
                    padding_mask,
                    context,
                    context_mask,
                    rotary_pos_emb,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    sequence_len_offset,
                    shared_tensors,
                )

        def layer_forward(
            hidden_states,
            decoder_input,
            input_ids,
            attention_mask,
            padding_mask,
            context,
            context_mask,
            rotary_pos_emb,
            rotary_pos_cos,
            rotary_pos_sin,
            sequence_len_offset,
            shared_tensors,
        ):
            if shared_attention is not None and not is_source:
                shared_attention.set_mtp_checkpoint_tensors(
                    shared_tensors, packed_seq_params, attention_mask
                )
            outputs = self._proj_and_transformer_layer(
                hidden_states=hidden_states,
                decoder_input=decoder_input,
                input_ids=input_ids,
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
                **layer_kwargs,
            )

            if shared_attention is not None and is_source:
                return (
                    outputs,
                    *shared_attention.get_mtp_checkpoint_tensors(packed_seq_params, attention_mask),
                )
            return outputs

        if getattr(self.config, "dsa_indexer_reuse_checkpoint_topk", False):
            from megatron.core.transformer.experimental_attention_variant.dsa import (
                dsa_checkpoint_phase_wrapper,
            )

            # DSA layers reuse their first call's top-k in this checkpoint's replay.
            custom_forward = dsa_checkpoint_phase_wrapper(custom_forward)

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
                input_ids,
                attention_mask,
                padding_mask,
                context,
                context_mask,
                rotary_pos_emb,
                rotary_pos_cos,
                rotary_pos_sin,
                sequence_len_offset,
                *shared_inputs,
                distribute_saved_activations=self.config.distribute_saved_activations,
            )

        _loop_groups_ckpt = getattr(self.config, "loop_ring_recompute_group_sizes", None)
        if (
            self.config.recompute_method == 'uniform'
            or (
                self.is_hybrid_mtp
                and self.config.recompute_method == 'block'
                and self.config.recompute_num_layers > 0
            )
            or (
                self.is_hybrid_mtp
                and self.config.recompute_granularity == 'selective'
                and _loop_groups_ckpt is not None
                and any(g > 0 for g in _loop_groups_ckpt)
            )
        ):
            # A repeated /DE exports its source KV across one complete depth checkpoint.
            assert (
                self.is_hybrid_mtp or self.config.recompute_num_layers == 1
            ), "recompute_num_layers must be 1 for GPT MTP recompute"
            with outer_quantization_context:
                outputs = checkpoint_handler()
            if shared_attention is not None and is_source:
                outputs, shared_tensors = outputs[0], outputs[1:]
                shared_attention.set_mtp_checkpoint_tensors(
                    shared_tensors, packed_seq_params, attention_mask
                )
        elif self.config.recompute_method == 'block':
            # TODO: implement block-based recompute for MTP
            warnings.warn(
                "recompute_method == 'block' is not supported for MTP yet." " Skipping recompute."
            )
            outputs = self._proj_and_transformer_layer(
                hidden_states=hidden_states,
                decoder_input=decoder_input,
                input_ids=input_ids,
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
                **layer_kwargs,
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
        sequence_roll_context: Optional[MTPSequenceRollContext] = None,
        roll_depth: int = 0,
        sequence_len_offset: Optional[Tensor] = None,
        embedding=None,
        decoder_input: Optional[Tensor] = None,
        mtp_input_mask: Optional[Tensor] = None,
        packed_seq_params_by_layout: Optional[dict[CPLayout, PackedSeqParams | None]] = None,
        cp_layout_plan: Optional[THDCPLayoutPlan] = None,
        attn_res_sources: Optional[tuple] = None,
        _inputs_pre_aligned: bool = False,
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
            sequence_roll_context: Layout-specific state shared by MTP rolls
                in this microbatch.
            roll_depth: Zero-based prediction depth selecting the prefetched
                successor row for this repeated roll.
            _inputs_pre_aligned: Internal block-to-layer contract indicating that
                sequence fields are already aligned to this absolute depth.
            sequence_len_offset (Tensor, optional): Offset for sequence length, if applicable.
            embedding (Callable): The embedding module from gpt model to compute the decoder input.
            mtp_input_mask (Tensor, optional): Mask of valid MTP conditioning tokens.
            attn_res_sources (tuple, optional): Immutable trunk depth-source tuple consumed
                by this depth's AttnRes aggregations when Attention Residuals are enabled.

        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]: The output hidden states tensor of shape
            [s, b, h], and optionally the updated context tensor if cross-attention is used.
        """
        assert context is None, "multi token prediction + cross attention is not yet supported."
        # Inside an indexer-loss row-mask scope (loop models, around the head), this depth's
        # DSA indexers train on the rows whose rolled input token is real: the depth enters
        # the scope with its rolled, full-length (pre-SP-scatter) padding mask. Outside any
        # scope nothing changes.
        layer_kwargs = {}
        if decoder_input is None:
            assert input_ids is not None and position_ids is not None
            in_scope = indexer_loss_padding_mask_in_scope() is not None
            embedding_kwargs = {"return_rolled_padding_mask": True} if in_scope else {}
            embeddings = self._get_embeddings(
                input_ids=input_ids,
                position_ids=position_ids,
                padding_mask=padding_mask,
                embedding=embedding,
                hidden_states=hidden_states,
                packed_seq_params=packed_seq_params,
                mtp_input_mask=mtp_input_mask,
                sequence_roll_context=sequence_roll_context,
                roll_depth=roll_depth,
                _inputs_pre_aligned=_inputs_pre_aligned,
                **embedding_kwargs,
            )
            input_ids, position_ids, padding_mask, mtp_input_mask, decoder_input, hidden_states = (
                embeddings[:6]
            )
            if in_scope and embeddings[6] is not None:
                layer_kwargs["indexer_padding_mask"] = embeddings[6]
        else:
            decoder_input, hidden_states = self._get_precomputed_embeddings(
                decoder_input=decoder_input, hidden_states=hidden_states
            )

        # Legacy GPT MTP owns one outer checkpoint around its projection and Transformer
        # layer. An ordinary hybrid MTP delegates full recompute to its nested HybridStack.
        # A sharing /DE depth checkpoints the enclosing depth to export source KV to consumers.
        _loop_groups_fwd = getattr(self.config, "loop_ring_recompute_group_sizes", None)
        _mtp_outer_recomp_enabled = self.config.recompute_granularity == 'full' or (
            self.config.recompute_granularity == 'selective'
            and _loop_groups_fwd is not None
            and any(g > 0 for g in _loop_groups_fwd)
        )
        use_outer_recompute = (
            _mtp_outer_recomp_enabled
            and self.training
            and (not self.is_hybrid_mtp or self.config.mtp_repeated_layer_shared_components)
        )
        if use_outer_recompute:
            assert (
                not self.attn_res_enabled
            ), "Attention residuals do not support full recompute (rejected in config)."
            hidden_states = self._checkpointed_forward(
                hidden_states=hidden_states,
                decoder_input=decoder_input,
                input_ids=input_ids,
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
                **layer_kwargs,
            )
        else:
            # Thread the depth sources only when attention residuals are on, so overrides of
            # ``_proj_and_transformer_layer`` with the pre-AttnRes signature keep working.
            attn_res_kwargs = (
                {"attn_res_sources": attn_res_sources} if self.attn_res_enabled else {}
            )
            hidden_states = self._proj_and_transformer_layer(
                hidden_states=hidden_states,
                decoder_input=decoder_input,
                input_ids=input_ids,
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
                **attn_res_kwargs,
                **layer_kwargs,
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
    # Immutable trunk depth-source tuple (Attention Residuals), in the MTP layout.
    attn_res_sources: Optional[tuple] = None


def mtp_cp_layouts(config, cp_batch):
    """Return decoder-boundary and MTP attention layouts for this microbatch."""
    source_layout = (
        cp_batch.boundary_layout
        if cp_batch is not None
        else (
            config.linear_cp_layout
            if getattr(config, "_linear_cp_layout_explicit", True)
            else config.cp_partition_mode
        )
    )
    target_layout = (
        config.attention_cp_layout
        if getattr(config, "_linear_cp_layout_explicit", True)
        else source_layout
    )
    return source_layout, target_layout


def _scatter_mtp_padding_mask(
    padding_mask: Optional[Tensor], *, sequence_parallel: bool, tp_group
) -> Optional[Tensor]:
    """Convert one globally aligned MTP routing mask to its TP-local layout."""
    if padding_mask is None or not sequence_parallel:
        return padding_mask
    if tp_group is None:
        raise ValueError("MTP sequence-parallel padding-mask scatter requires a TP group.")
    return (
        tensor_parallel.scatter_to_sequence_parallel_region(
            padding_mask.transpose(0, 1).contiguous(), group=tp_group
        )
        .transpose(0, 1)
        .contiguous()
    )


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
            hash_moe_layer_threshold (int, optional): Global Hybrid layer-number threshold passed
                to each nested MTP HybridStack.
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
        attn_res_sources: Optional[tuple] = None,
    ) -> MultiTokenPredictionInputs:
        """Prepare MTP inputs, including the batch-major, optionally SP-sharded padding mask."""
        source_layout, target_layout = mtp_cp_layouts(self.config, cp_batch)
        runtime_cp_group = resolve_cp_group(self.cp_group, packed_seq_params)
        assert runtime_cp_group is not None, "MTP requires a context-parallel group"
        runtime_tp_cp_group = resolve_tp_cp_group(
            self.tp_cp_group,
            packed_seq_params,
            sequence_parallel=self.sequence_parallel,
            tp_group=self.tp_group,
        )
        requires_conversion = runtime_cp_group.size() > 1 and source_layout != target_layout
        padding_mask_is_replicated = (
            padding_mask is not None
            and self.sequence_parallel
            and padding_mask.shape[1] != hidden_states.shape[0]
        )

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
            if attn_res_sources is not None:
                # Every trunk depth source is an [s, b, h] activation in the
                # decoder layout. MTP depths aggregate them token-aligned with
                # the converted trunk hidden state, so convert each one the same
                # way; the result stays an immutable tuple.
                attn_res_sources = tuple(
                    convert_cp_layout(
                        source,
                        source_layout,
                        target_layout,
                        runtime_cp_group,
                        self.sequence_parallel,
                        self.tp_group,
                        runtime_tp_cp_group,
                        cp_batch.thd_plan,
                    )
                    for source in attn_res_sources
                )
            if padding_mask is not None:
                # Convert validity so any new THD padding slots (zero-filled by
                # layout conversion) remain excluded from routing.
                validity = (~padding_mask).transpose(0, 1).unsqueeze(-1).contiguous()
                if padding_mask_is_replicated:
                    validity = scatter_to_sequence_parallel_region(validity, group=self.tp_group)
                validity = convert_cp_layout(
                    validity,
                    source_layout,
                    target_layout,
                    runtime_cp_group,
                    self.sequence_parallel,
                    self.tp_group,
                    runtime_tp_cp_group,
                    cp_batch.thd_plan,
                )
                if padding_mask_is_replicated:
                    validity = gather_from_sequence_parallel_region(validity, group=self.tp_group)
                padding_mask = (~validity).squeeze(-1).transpose(0, 1).contiguous()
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
            attn_res_sources=attn_res_sources,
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
        sequence_roll_context: Optional[MTPSequenceRollContext] = None,
        sequence_len_offset: Optional[Tensor] = None,
        extra_block_kwargs: Optional[dict] = None,
        embedding=None,
        decoder_input: Optional[Tensor] = None,
        mtp_input_mask: Optional[Tensor] = None,
        mhc_multistream: Optional[Tensor] = None,
        packed_seq_params_by_layout: Optional[dict[CPLayout, PackedSeqParams | None]] = None,
        cp_layout_plan: Optional[THDCPLayoutPlan] = None,
        attn_res_sources: Optional[tuple] = None,
        sequence_roll_padding_mask: Optional[Tensor] = None,
        prefix_packet: Optional[Tensor] = None,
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
            padding_mask (Tensor, optional): Padding mask for MoE routing (True = padded).
                This is already TP-local under sequence parallelism and remains the
                source for the cumulative-roll fallback.
            sequence_roll_padding_mask (Tensor, optional): Unsharded padding-mask source
                used to prepare and materialize absolute roll rows. Each row is scattered
                to the MTP layer's TP-local layout after materialization.
            sequence_roll_context: Layout-specific metadata shared across all MTP
                depths.
            mtp_input_mask (Tensor, optional): Mask of valid MTP conditioning tokens.
            attn_res_sources: Complete immutable trunk depth-source tuple used by
                every MTP depth when Attention Residuals are enabled. With
                ``mtp_detach_heads``, the tuple is detached together with the
                trunk hidden state before entering the first depth.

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

        split_depth = getattr(self.config, "loop_ring_mtp_split_depth", 0)
        if split_depth and packed_seq_params is not None:
            from megatron.core.transformer.experimental_attention_variant.dsa import (
                split_mtp_forward_params,
            )

            packed_seq_params, packed_seq_params_by_layout = split_mtp_forward_params(
                packed_seq_params, packed_seq_params_by_layout
            )
        depth_start = split_depth if prefix_packet is not None else 0
        depth_end = (
            split_depth if split_depth and prefix_packet is None else self.config.mtp_num_layers
        )
        prefix_key = None
        received_kv = None
        if prefix_packet is not None:
            from megatron.core.transformer.loop.ring_mtp import unpack_mtp_prefix

            hidden_states_list, received_kv = unpack_mtp_prefix(
                prefix_packet,
                depth_start,
                self.config.hidden_size,
                self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim,
                cp_group,
            )
            hidden_states = hidden_states_list[-1]

        if self.config.mtp_detach_heads and not depth_start:
            hidden_states = hidden_states.detach()
            if attn_res_sources is not None:
                # Keep the detach semantics: MTP depths must not backprop into
                # the trunk through the depth-source history either.
                attn_res_sources = tuple(source.detach() for source in attn_res_sources)

        hidden_state_mixing_enabled = self.config.mtp_hsm and self.training
        if hidden_state_mixing_enabled:
            hidden_state_history = [hidden_states]

        if sequence_roll_padding_mask is not None and padding_mask is None:
            raise ValueError(
                "MTP sequence_roll_padding_mask requires the corresponding TP-local padding_mask."
            )

        roll_position_ids = getattr(embedding, "add_position_embedding", True)
        # A local padding mask without its unsharded source cannot participate in
        # absolute addressing. Fall back for the complete consumer group so input IDs,
        # positions, and padding retain the established cumulative-roll semantics.
        # Precomputed decoder inputs, a conditioning mask and the contiguous attention CP
        # layout also keep the cumulative-roll path; absolute rows cover none of them.
        roll_fields = []
        prepared_roll_context = None
        if (
            (padding_mask is None or sequence_roll_padding_mask is not None)
            and decoder_input is None
            and mtp_input_mask is None
            and getattr(self.config, "attention_cp_layout", None) != "contiguous"
        ):
            roll_fields.append(MTPSequenceRollField("input_ids", input_ids, -1, 0, 0))
            if roll_position_ids:
                roll_fields.append(MTPSequenceRollField("position_ids", position_ids, -1, 0, 0))
            if sequence_roll_padding_mask is not None:
                roll_fields.append(
                    MTPSequenceRollField("padding_mask", sequence_roll_padding_mask, -1, 0, True)
                )
            prepared_roll_context = prepare_mtp_sequence_roll_fields(
                sequence_roll_context, roll_fields, max_offset=self.config.mtp_num_layers
            )
        use_prepared_roll_rows = prepared_roll_context is not None
        aligned_rows = None
        if use_prepared_roll_rows:
            assert prepared_roll_context is not None
            # Materialize the complete group before invoking any MTP layer. A
            # depth therefore either consumes only absolute rows or stays wholly
            # on the established cumulative-roll path.
            aligned_rows = {
                field.key: prepared_roll_context.materialize_all(field.key) for field in roll_fields
            }

        repeated_layer_number = None
        bind_sharing_carrier = nullcontext
        if self.mtp_use_repeated_layer and (
            self.config.mtp_repeated_layer_shared_components
            or getattr(self.config, "experimental_attention_variant", None) == "dsa"
        ):
            from megatron.core.transformer.experimental_attention_variant.dsa import (
                dsa_forward_carrier_binder,
            )

            # DSA keeps per-depth state for the one repeated layer number; without
            # PackedSeqParams that state gets a carrier of this forward's own.
            repeated_layer_number = self.config.num_layers + offset + 1
            bind_sharing_carrier = dsa_forward_carrier_binder(
                packed_seq_params, attention_mask, self.config, fresh=True
            )
        if split_depth:
            shared_attention = (
                self.layers[0].mtp_model_layer.layers[0].self_attention.core_attention
            )
            if depth_start:
                from megatron.core.transformer.loop.ring_selector_p2p import (
                    current_ring_selector_link,
                )

                assert received_kv is not None
                indices, lengths = current_ring_selector_link().consume()
                with bind_sharing_carrier():
                    shared_attention.seed_remote_mtp_sharing(
                        received_kv, indices, lengths, packed_seq_params, attention_mask
                    )

        for iteration in range(depth_end):
            layer_idx = 0 if self.mtp_use_repeated_layer else iteration
            if aligned_rows is not None:
                input_ids = aligned_rows["input_ids"][iteration]
                if roll_position_ids:
                    position_ids = aligned_rows["position_ids"][iteration]
                if sequence_roll_padding_mask is not None:
                    padding_mask = aligned_rows["padding_mask"][iteration]
                    padding_mask = _scatter_mtp_padding_mask(
                        padding_mask,
                        sequence_parallel=getattr(self.config, "sequence_parallel", False),
                        tp_group=getattr(self.layers[layer_idx], "tp_group", None),
                    )

            if decoder_input is not None:
                decoder_input, _ = roll_tensor_precomputed_embeddings(
                    decoder_input,
                    shifts=-1,
                    dims=0,
                    sp_group=self.tp_group if self.sequence_parallel else None,
                    cp_group=cp_group,
                    packed_seq_params=packed_seq_params,
                    return_sum=False,
                )
                if padding_mask is not None:
                    # Precomputed embeddings bypass the layer's _get_embeddings,
                    # so shift validity here alongside those embeddings.
                    valid_mask = (~padding_mask).transpose(0, 1).contiguous()
                    if self.sequence_parallel and valid_mask.shape[0] != decoder_input.shape[0]:
                        # The parent may supply a full CP-local mask. Match the
                        # embedding shard before the roll gathers its SP slices.
                        valid_mask = scatter_to_sequence_parallel_region(
                            valid_mask, group=self.tp_group
                        )
                    valid_mask, _ = roll_tensor_precomputed_embeddings(
                        valid_mask,
                        shifts=-1,
                        dims=0,
                        sp_group=self.tp_group if self.sequence_parallel else None,
                        cp_group=cp_group,
                        packed_seq_params=packed_seq_params,
                        return_sum=False,
                    )
                    padding_mask = ~valid_mask.transpose(0, 1).contiguous()

            if iteration < depth_start:
                if aligned_rows is None and decoder_input is None:
                    input_ids, position_ids, padding_mask, mtp_input_mask, _ = self.layers[
                        0
                    ]._align_embedding_inputs(
                        input_ids,
                        position_ids,
                        embedding,
                        packed_seq_params,
                        padding_mask,
                        sequence_roll_context,
                        iteration,
                        mtp_input_mask,
                        False,
                        False,
                    )
                continue

            # Older HSM entries predict earlier targets than the newest entry. Roll
            # them once per depth so all candidates correspond to the same target.
            if hidden_state_mixing_enabled and len(hidden_state_history) > 1:
                entries_to_roll = hidden_state_history[:-1]
                newest_entry = hidden_state_history[-1]
                num_entries = len(entries_to_roll)
                sequence_length, batch_size, hidden_size = entries_to_roll[0].shape
                stacked = torch.stack(entries_to_roll, dim=0)
                flattened = stacked.permute(0, 2, 3, 1).reshape(
                    num_entries * batch_size, hidden_size, sequence_length
                )
                # Under sequence parallelism this rank holds a 1/tp slice of its CP
                # chunks, not the chunk pair roll_tensor's CP branch assumes, so that
                # branch's neighbour exchange fills the boundary slots with tokens from
                # unrelated positions -- and a plausible-looking hidden state is one
                # the mixing step cannot recognise as invalid. Withholding cp_group takes the
                # contiguous path, which zeroes the slot that has no local continuation
                # so the mix falls back to the newest entry there instead.
                sequence_parallel_size = get_pg_size(self.tp_group) if self.sequence_parallel else 1
                # Document boundaries are global too, so they need the same treatment:
                # translated into this shard's frame, the withheld cp_group leaves the
                # roll on its cp_size == 1 path, which then rolls each document's local
                # piece within its own bounds and zeroes the seam.
                roll_packed_seq_params = packed_seq_params
                use_local_packed_roll = sequence_parallel_size > 1
                if packed_seq_params is not None:
                    padded_cu_seqlens = packed_seq_params.cu_seqlens_q_padded
                    genuinely_padded = (
                        padded_cu_seqlens is not None
                        and padded_cu_seqlens is not packed_seq_params.cu_seqlens_q
                    )
                    use_local_packed_roll = use_local_packed_roll or (
                        genuinely_padded and self.config.attention_cp_layout != "contiguous"
                    )
                if use_local_packed_roll and packed_seq_params is not None:
                    shard_params = _packed_seq_params_for_local_hsm_roll(
                        packed_seq_params,
                        local_seq_length=sequence_length,
                        cp_group=cp_group,
                        tp_group=self.tp_group if self.sequence_parallel else None,
                    )
                    if shard_params is not None:
                        roll_packed_seq_params = shard_params
                rolled, _ = roll_tensor(
                    flattened,
                    shifts=-1,
                    dims=-1,
                    cp_group=None if use_local_packed_roll else cp_group,
                    packed_seq_params=roll_packed_seq_params,
                    return_sum=False,
                    cp_layout=self.config.attention_cp_layout,
                )
                rolled_older_hidden_states = rolled.reshape(
                    num_entries, batch_size, hidden_size, sequence_length
                ).permute(0, 3, 1, 2)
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

            alignment_kwargs = {}
            if aligned_rows is not None:
                alignment_kwargs["_inputs_pre_aligned"] = True
            # Depth 0 of a repeated MTP layer publishes its shared DSA tensors; later depths
            # reuse them.
            with mtp_repeated_depth_scope(repeated_layer_number, iteration), bind_sharing_carrier():
                layer_outputs = self.layers[layer_idx](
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
                    sequence_roll_context=sequence_roll_context,
                    roll_depth=iteration,
                    packed_seq_params_by_layout=packed_seq_params_by_layout,
                    cp_layout_plan=cp_layout_plan,
                    sequence_len_offset=sequence_len_offset,
                    embedding=embedding,
                    decoder_input=decoder_input,
                    mtp_input_mask=mtp_input_mask,
                    attn_res_sources=attn_res_sources,
                    **alignment_kwargs,
                    **(extra_block_kwargs or {}),
                )
                if split_depth and iteration == 0:
                    # Export in the producer depth scope so the first call's
                    # graph-connected key survives later checkpoint consumers.
                    prefix_key, _, _ = shared_attention.get_mtp_checkpoint_tensors(
                        packed_seq_params, attention_mask
                    )
            hidden_states, input_ids, position_ids, padding_mask, mtp_input_mask = layer_outputs

            if hidden_state_mixing_enabled:
                hidden_state_history.append(hidden_states)

            if mhc_multistream is not None:
                mhc_chunks.append(hidden_states)
                hidden_states_list.append(self.layers[layer_idx]._postprocess(hidden_states))
            else:
                hidden_states_list.append(hidden_states)

        if split_depth and not depth_start:
            from megatron.core.transformer.loop.ring_mtp import pack_mtp_prefix

            assert prefix_key is not None
            return pack_mtp_prefix(hidden_states_list, prefix_key, cp_group)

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
        if (
            getattr(self.config, "loop_ring_mtp_split_depth", 0)
            and self.pp_rank == self.config.pipeline_model_parallel_size - 1
        ):
            from megatron.core.transformer.loop.mtp_replica import mark_pipeline_checkpoint_replica

            mark_pipeline_checkpoint_replica(sharded_state_dict)
        return sharded_state_dict
