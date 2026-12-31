# Copyright (c) 2025 NVIDIA CORPORATION.  All rights reserved.

import enum
from functools import partial
from typing import Any, Callable, Dict, Optional, Sequence, Type

import torch

from megatron.core.context_parallel import get_batches_on_this_cp_rank
from megatron.core.context_parallel.groups import get_valid_dynamic_context_parallel_group_sizes
from megatron.core.context_parallel.module import get_cp_boundary_layout
from megatron.core.datasets.data_schedule_utils import (
    align_sample_id_groups,
    broadcast_scalars,
    broadcast_tensor,
    build_packed_microbatches,
    create_data_iterator,
    get_batch_and_global_seqlens,
    get_global_real_seqlen_stats,
    get_packed_sequence_alignment,
    get_packed_sequence_length,
    next_dynamic_cp_group_packing_aware,
    pack_rank_microbatches,
    pad_packed_batch_before_cp_slice,
    reroute_samples_to_dcp_blocks,
    reroute_samples_to_dcp_ranks,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.multi_token_prediction import (
    mtp_on_this_rank as mtp_on_this_pipeline_rank,
)

try:
    # Register the TE CUDA kernels
    import transformer_engine  # pylint: disable=unused-import

    # Alias the PyTorch wrapper so we can call tex.* APIs
    import transformer_engine_torch as tex
except ImportError:
    # TE isn't installed or the torch wrapper is missing
    tex = None

# Stands for the masked sequence of a block that has run out of samples.
_FILLER_SAMPLE_ID = -1


def _build_thd_padding_mask(
    cu_seqlens: torch.Tensor, cu_seqlens_padded: torch.Tensor
) -> torch.Tensor:
    """Build a 1D THD padding mask from scheduler sequence metadata."""
    assert cu_seqlens.dim() == 1
    assert cu_seqlens_padded.dim() == 1
    assert cu_seqlens.numel() == cu_seqlens_padded.numel()

    total_tokens = int(cu_seqlens_padded[-1].item())
    if total_tokens == 0:
        return torch.empty((0,), dtype=torch.bool, device=cu_seqlens.device)

    num_sequences = cu_seqlens.numel() - 1
    if num_sequences <= 0:
        return torch.ones((total_tokens,), dtype=torch.bool, device=cu_seqlens.device)

    positions = torch.arange(
        total_tokens, dtype=cu_seqlens_padded.dtype, device=cu_seqlens_padded.device
    )
    seq_indices = torch.searchsorted(cu_seqlens_padded[1:].contiguous(), positions, right=True)

    valid_lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).clamp(min=0)
    valid_ends = cu_seqlens_padded[:-1] + valid_lengths
    return positions >= valid_ends[seq_indices]


def _sanitize_thd_padding_values(batch: Dict[str, Any], padding_mask: torch.Tensor) -> None:
    """Replace padded token-like slots with safe neutral values in-place."""
    assert padding_mask.dim() == 1
    pad_values = {'tokens': 0, 'labels': 0, 'loss_mask': 0.0, 'position_ids': 0}
    for key, pad_value in pad_values.items():
        tensor = batch.get(key)
        if tensor is None:
            continue
        assert tensor.dim() == 1, f"{key} must be 1D before CP slicing, got {tensor.dim()}D"
        assert tensor.numel() == padding_mask.numel(), (
            f"{key} length ({tensor.numel()}) must match padding_mask length "
            f"({padding_mask.numel()}) before CP slicing."
        )
        batch[key] = tensor.masked_fill(padding_mask, pad_value)


class BasePackingScheduler:
    """Base class for sequence packing schedulers."""

    def __init__(
        self,
        max_seqlen_per_dp_cp_rank: int,
        cp_size: int,
        dp_size: int,
        microbatch_group_size_per_vp_stage: Optional[int],
        pad_sequences: bool = False,
        max_num_seqs: Optional[int] = None,
    ):
        """
        Args:
            max_seqlen_per_dp_cp_rank: The maximum sequence length per DPxCP rank.
            cp_size: The context parallel size.
            dp_size: The data parallel size.
            microbatch_group_size_per_vp_stage: The microbatch group size per virtual
            pipeline stage, only used when enabling VPP, otherwise None.
            pad_sequences: Account for per-sequence zigzag padding when packing.
            max_num_seqs: Bound packed documents for fixed CUDA-graph metadata.
        """
        self.max_seqlen_per_dp_cp_rank = max_seqlen_per_dp_cp_rank
        self.cp_size = cp_size
        self.dp_size = dp_size
        self.microbatch_group_size_per_vp_stage = microbatch_group_size_per_vp_stage
        self.pad_sequences = pad_sequences
        self.max_num_seqs = max_num_seqs

    def get_required_sample_keys(self):
        """Return the required key of each batch."""
        raise NotImplementedError

    def get_groups_and_subsamples(self, sample_id_seqlens):
        """schedule the samples into groups"""
        raise NotImplementedError

    def run(
        self,
        data_iterator,
        num_microbatches,
        dp_group,
        tp_group,
        pp_group,
        dp_cp_group,
        dev,
        config,
    ):
        """
        Run the scheduler and return the new data_iterator.

        Args:
            data_iterator: The data iterator.
            num_microbatches: The number of microbatches to fetch.
            dp_group: Data parallel process group.
            tp_group: Tensor parallel process group.
            pp_group: Pipeline parallel process group.
            dp_cp_group: Data parallel + context parallel process group.
            dev: CUDA device.
            config: Model parallel config.

        Returns:
            new_data_iterator: The new data iterator (or list for VPP).
            num_micro_batches: Number of micro batches after scheduling.
            seqlen_sum_this_global_batch: Total tokens for FLOPs calculation.
            seqlen_squared_sum_this_global_batch: Sum of squared seqlens for FLOPs.
        """
        raise NotImplementedError


class DpBalancedScheduler(BasePackingScheduler):
    """Packs sequences in their original order until reaching the max limit of sequence length."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_seq_len_all_ranks = self.max_seqlen_per_dp_cp_rank * self.cp_size
        self.is_dynamic_cp = False

    def get_required_sample_keys(self):
        """Return the required key of each batch."""
        return [
            "tokens",
            "labels",
            "loss_mask",
            "position_ids",
            "original_seq_len",  # Length of the original sequence length, should be a gpu tensor.
            "padded_seq_len",  # Length of the padded sequence length, should be a gpu tensor.
        ]

    def get_groups_and_subsamples(self, sample_id_seqlens):
        """
        Packs sequences in their original order until reaching the max limit of sequence length.
        """
        sample_id_groups = []
        packed_id_groups = []
        sum_seqlen = 0
        single_microbatch = []

        for i in range(len(sample_id_seqlens)):
            seq_len = get_packed_sequence_length(
                sample_id_seqlens[i][1], self.cp_size, self.pad_sequences
            )
            if seq_len > self.max_seq_len_all_ranks:
                raise ValueError("A padded sequence exceeds the static CP packing capacity")
            if sum_seqlen + seq_len <= self.max_seq_len_all_ranks and (
                self.max_num_seqs is None or len(single_microbatch) < self.max_num_seqs
            ):
                single_microbatch.append(i)
                sum_seqlen += seq_len
            else:
                packed_id_groups.append(single_microbatch)
                single_microbatch = [i]
                sum_seqlen = seq_len
        if len(single_microbatch) > 0:
            packed_id_groups.append(single_microbatch)

        # we want the number of packed sequences to be multiple of dp_size
        # so we move few samples from previous microbatch
        # to the end of the microbatches if needed
        num_packed_sequence = len(packed_id_groups)

        # when enabling vpp, we want the number of packed sequences to be
        # multiple of dp_size * microbatch_group_size_per_vp_stage
        multiple = self.dp_size * (
            self.microbatch_group_size_per_vp_stage
            if self.microbatch_group_size_per_vp_stage is not None
            else 1
        )
        if num_packed_sequence % multiple != 0:
            remainder = num_packed_sequence % multiple
            num_to_move = multiple - remainder
            i = num_packed_sequence - 1
            while num_to_move > 0:
                assert i >= 0, "Not enough samples to move"
                if len(packed_id_groups[i]) > 1:
                    seq_id = packed_id_groups[i].pop()
                    packed_id_groups.append([seq_id])
                    num_to_move -= 1
                else:
                    i -= 1

        num_micro_batches = int(len(packed_id_groups) / self.dp_size)
        for i in range(num_micro_batches):
            sample_id_groups.append([])
            for j in range(self.cp_size * self.dp_size):
                seq_id = int(i * self.dp_size + j / self.cp_size)
                sample_id_groups[i].append(packed_id_groups[seq_id])
        return sample_id_groups

    def _schedule_and_pack(
        self,
        batch,
        global_id_seqlens,
        global_ids_this_rank,
        offsets,
        dp_group,
        dp_cp_group,
        sample_keys,
        dev: torch.device,
    ):
        """Schedule the global batch and return this rank's packed microbatches."""
        # Step 3: Schedule samples into groups
        sample_id_groups = self.get_groups_and_subsamples(global_id_seqlens)

        # Validate scheduling result
        set_gbs = set()
        for group in sample_id_groups:
            for sub in group:
                set_gbs.update(sub)
        assert len(set_gbs) == len(global_id_seqlens), (
            f"set_gbs length: {len(set_gbs)} != "
            f"global_id_seqlens length: {len(global_id_seqlens)}"
        )

        # Step 4: Reroute samples to DCP ranks
        samples_this_rank_with_id = reroute_samples_to_dcp_ranks(
            batch,
            global_ids_this_rank,
            global_id_seqlens,
            sample_id_groups,
            offsets,
            dp_group,
            dp_cp_group,
            sample_keys=sample_keys,
        )

        # Step 5: Build packed microbatches
        return build_packed_microbatches(
            samples_this_rank_with_id,
            sample_id_groups,
            dp_cp_group.rank(),
            dev,
            is_dynamic_cp=self.is_dynamic_cp,
        )

    def run(
        self,
        data_iterator,
        num_microbatches: int,
        dp_group,
        tp_group,
        pp_group,
        dp_cp_group,
        dev: torch.device,
        config,
    ):
        """
        Run the complete scheduling pipeline.

        Every PP stage owns the packed dataset on TP rank zero. Each stage runs
        the same schedule locally, then keeps only the data fields required by
        its pipeline/VPP position. This avoids a PP metadata broadcast and lets
        arbitrary PP layouts (including middle-stage MTP) consume the same
        per-microbatch runtime CP metadata.

        Args:
            data_iterator: The data iterator.
            num_microbatches: The number of microbatches to fetch.
            dp_group: Data parallel process group.
            tp_group: Tensor parallel process group.
            pp_group: Pipeline parallel process group.
            dp_cp_group: Data parallel + context parallel process group.
            dev: CUDA device.
            config: Model parallel config.

        Returns:
            new_data_iterator: The new data iterator (or list for VPP).
            num_micro_batches: Number of micro batches after scheduling.
            seqlen_sum_this_global_batch: Total real (unpadded) tokens for FLOPs calculation.
            seqlen_squared_sum_this_global_batch: Sum of squared real seqlens for FLOPs.
        """

        is_first_pp = pp_group.rank() == 0
        is_last_pp = pp_group.rank() == pp_group.size() - 1
        vpp_size = config.virtual_pipeline_model_parallel_size or 1
        mtp_on_this_pp = mtp_on_this_pipeline_rank(
            layout=getattr(config, 'pipeline_model_parallel_layout', None),
            mtp_num_layers=getattr(config, 'mtp_num_layers', None),
            ignore_virtual=True,
            pp_group=pp_group,
            vp_size=vpp_size,
        )

        vpp_needs_data = None
        if vpp_size > 1:
            assert data_iterator is None or len(data_iterator) == vpp_size
            if data_iterator is not None:
                data_iterator = next(
                    (iterator for iterator in data_iterator if iterator is not None), None
                )

            vpp_needs_data = [False] * vpp_size
            if is_first_pp:
                vpp_needs_data[0] = True
            if is_last_pp:
                vpp_needs_data[-1] = True
            if mtp_on_this_pp:
                for vp_stage in range(vpp_size):
                    if mtp_on_this_pipeline_rank(
                        layout=getattr(config, 'pipeline_model_parallel_layout', None),
                        mtp_num_layers=getattr(config, 'mtp_num_layers', None),
                        ignore_virtual=False,
                        vp_stage=vp_stage,
                        pp_group=pp_group,
                        vp_size=vpp_size,
                    ):
                        vpp_needs_data[vp_stage] = True

        # Only TP rank 0 reads data, so a rank that runs out must tell the others
        # before any collective; otherwise they block in the broadcasts and gathers below.
        # Reducing over TP, then DPxCP, then PP reaches every rank of the grid.
        batch_list = None
        exhausted = torch.zeros(1, dtype=torch.int32, device=dev)
        if data_iterator is not None:
            try:
                batch_list = [next(data_iterator) for _ in range(num_microbatches)]
            except StopIteration:
                exhausted.fill_(1)
        for group in (tp_group, dp_cp_group, pp_group):
            torch.distributed.all_reduce(exhausted, op=torch.distributed.ReduceOp.MAX, group=group)
        if exhausted.item():
            raise StopIteration

        if data_iterator is not None:
            assert tp_group.rank() == 0, "Only TP rank 0 should have a packed data iterator"

            # Read FLOPs metadata before unpacking discards the original SFT pack.
            samples = (
                sample
                for item in batch_list
                for sample in (item if isinstance(item, list) else [item])
            )
            seqlen_sum_this_global_batch, seqlen_squared_sum_this_global_batch = (
                get_global_real_seqlen_stats(samples, dp_group, dev)
            )
            # Step 1: Gather global sequence lengths for the fetched batches
            batch, global_id_seqlens, global_ids_this_rank, offsets, _ = (
                get_batch_and_global_seqlens(iter(batch_list), num_microbatches, dp_group)
            )

            # Step 2: Check required sample keys
            for sample in batch:
                for key in self.get_required_sample_keys():
                    assert key in sample, f"Batch missing required key {key}"

            # Retain only fields consumed on this PP rank. Metadata used by the
            # scheduler remains on every stage; MTP stages require both sides.
            keys_to_keep = {'original_seq_len', 'padded_seq_len'}
            if is_first_pp or mtp_on_this_pp:
                keys_to_keep.update(('tokens', 'position_ids'))
            if is_last_pp or mtp_on_this_pp:
                keys_to_keep.update(('labels', 'loss_mask'))
            for sample in batch:
                for key in list(sample):
                    if key not in keys_to_keep:
                        del sample[key]

            # Steps 3-5: Schedule, reroute, and pack this rank's microbatches
            new_samples = self._schedule_and_pack(
                batch,
                global_id_seqlens,
                global_ids_this_rank,
                offsets,
                dp_group,
                dp_cp_group,
                keys_to_keep,
                dev,
            )
            num_micro_batches = len(new_samples)

        else:
            (
                new_samples,
                num_micro_batches,
                seqlen_sum_this_global_batch,
                seqlen_squared_sum_this_global_batch,
            ) = (None, None, None, None)

        # Broadcast the schedule shape and FLOPs metadata inside each TP group.
        num_micro_batches, seqlen_sum_this_global_batch, seqlen_squared_sum_this_global_batch = (
            broadcast_scalars(
                [
                    num_micro_batches,
                    seqlen_sum_this_global_batch,
                    seqlen_squared_sum_this_global_batch,
                ],
                tp_group,
                dev,
            )
        )
        num_micro_batches = int(num_micro_batches)

        # Build an independent iterator for each VPP stage so rerun/rewind state
        # and per-stage field stripping cannot leak between virtual stages.
        new_data_iterator = create_data_iterator(
            new_samples,
            tp_group,
            config,
            vpp_needs_data=vpp_needs_data,
            is_dynamic_cp=self.is_dynamic_cp,
        )

        return (
            new_data_iterator,
            num_micro_batches,
            seqlen_sum_this_global_batch,
            seqlen_squared_sum_this_global_batch,
        )


class PackingSchedulerEnum(enum.Enum):
    """Enum for supported sequence packing algorithms."""

    DP_BALANCED = "dp_balanced"
    DEFAULT_DYNAMIC_CP = "default_dynamic_cp"


class DefaultDynamicCPScheduler(DpBalancedScheduler):
    """Balance packed samples while selecting a runtime CP size per microbatch.

    By default one schedule covers the full DPxCP domain and every rank computes
    all of it. With ``block_size`` set, the domain is split into blocks of that
    many adjacent ranks and every block packs the samples its own ranks loaded,
    in CP groups of at most the block. Nothing moves between blocks, so the
    cost of scheduling and the routing buffer do not grow with the number of
    blocks. This fits data that gives every rank the same number of tokens per
    step, such as fixed token windows cut into documents: every block then
    carries the same load. The blocks agree on the number of microbatches with
    one all-reduce.
    """

    def __init__(
        self,
        *args,
        min_cp_size: int = 1,
        cp_group_sizes: Sequence[int] | None = None,
        block_size: int | None = None,
        block_group: Optional[torch.distributed.ProcessGroup] = None,
        filler_seq_len: int = 32,
        **kwargs,
    ):
        """
        Args:
            min_cp_size: Smallest runtime CP group size.
            cp_group_sizes: Runtime CP group sizes that exist; default all valid sizes.
            block_size: Number of adjacent DPxCP ranks scheduled together; default all.
            block_group: This rank's block; required with ``block_size``.
            filler_seq_len: Length of the masked sequence a block runs, in CP groups
                of ``min_cp_size`` ranks, when it has fewer microbatches than
                another block.
        """
        super().__init__(*args, **kwargs)
        self.is_dynamic_cp = True
        self.total_dpxcp_ranks = self.dp_size * self.cp_size
        valid_sizes = get_valid_dynamic_context_parallel_group_sizes(self.total_dpxcp_ranks)
        self.cp_group_sizes = tuple(
            sorted(set(valid_sizes if cp_group_sizes is None else cp_group_sizes))
        )
        if set(self.cp_group_sizes) - set(valid_sizes):
            raise ValueError(
                f"Unsupported Dynamic CP group sizes {list(self.cp_group_sizes)} for "
                f"DPxCP size {self.total_dpxcp_ranks}; expected a subset of {valid_sizes}"
            )
        if min_cp_size not in self.cp_group_sizes:
            raise ValueError(
                f"min_cp_size={min_cp_size} is not a valid group size for DPxCP size "
                f"{self.total_dpxcp_ranks}; expected one of {list(self.cp_group_sizes)}"
            )
        self.min_cp_size = min_cp_size

        if block_size == self.total_dpxcp_ranks:
            block_size = None
        if block_size is not None:
            if block_size not in self.cp_group_sizes or block_size < min_cp_size:
                raise ValueError(
                    f"block_size={block_size} is not one of the Dynamic CP group sizes "
                    f"{list(self.cp_group_sizes)} from min_cp_size={min_cp_size} up"
                )
            if block_group is None or block_group.size() != block_size:
                raise ValueError("Dynamic CP scheduling blocks require the block group")
        self.block_size = block_size
        self.block_group = block_group
        self.filler_seq_len = filler_seq_len

    def _pack_microbatches(
        self, sample_id_seqlens, total_ranks, cp_group_sizes, fill_limit_per_rank=None
    ):
        """Pack samples, longest first, into microbatches over ``total_ranks`` ranks."""
        sample_id_groups = []
        while sample_id_seqlens:
            _, sample_id_seqlens, _, sample_ids = next_dynamic_cp_group_packing_aware(
                sample_id_seqlens,
                total_ranks,
                max_seq_len_per_rank=self.max_seqlen_per_dp_cp_rank,
                min_cp_size=self.min_cp_size,
                cp_group_sizes=cp_group_sizes,
                pad_sequences=self.pad_sequences,
                fill_limit_per_rank=fill_limit_per_rank,
            )
            sample_id_groups.append(sample_ids)
        return sample_id_groups

    def _spread_microbatches(
        self, sample_id_groups, lengths, total_ranks, cp_group_sizes, num_microbatches=None
    ):
        """Spread the last microbatches' samples so that none is left nearly empty.

        The packer fills one microbatch after another to the rank capacity, so the
        last one gets what remains: often a few short samples, which the ranks run
        as very small packed sequences. A microbatch costs about the same however
        few tokens it has, so when the last one is under half full, the last two
        are packed again with a lower fill limit and share their samples. With
        ``num_microbatches`` above the number packed (a block that needs fewer
        microbatches than another block), the last ones are spread over the
        difference too, instead of leaving it to fillers.
        """
        num_packed = len(sample_id_groups)
        num_target = max(num_packed, num_microbatches or 0)
        if num_packed == 0:
            return sample_id_groups

        def get_samples(groups):
            sample_ids = {
                sample_id for group in groups for rank_ids in group for sample_id in rank_ids
            }
            return sorted(
                ((sample_id, lengths[sample_id]) for sample_id in sample_ids),
                key=lambda item: (-item[1], item[0]),
            )

        capacity = self.max_seqlen_per_dp_cp_rank
        last_tokens = sum(length for _, length in get_samples(sample_id_groups[-1:]))
        num_tail = 1
        if num_packed > 1 and 2 * last_tokens < total_ranks * capacity:
            num_tail = 2
        num_spread = num_tail + num_target - num_packed
        if num_spread == 1:
            return sample_id_groups

        tail = get_samples(sample_id_groups[-num_tail:])
        fill_limit = sum(length for _, length in tail) / (num_spread * total_ranks)
        while fill_limit < capacity:
            fill_limit = min(int(fill_limit * 1.25) + 1, capacity)
            spread = self._pack_microbatches(tail, total_ranks, cp_group_sizes, fill_limit)
            if len(spread) <= num_spread:
                return sample_id_groups[:-num_tail] + spread
        return sample_id_groups

    def get_groups_and_subsamples(self, sample_id_seqlens):
        sample_id_seqlens = sorted(sample_id_seqlens, key=lambda item: item[1], reverse=True)
        lengths_by_id = dict(sample_id_seqlens)
        sample_id_groups = self._pack_microbatches(
            sample_id_seqlens, self.total_dpxcp_ranks, self.cp_group_sizes
        )
        sample_id_groups = self._spread_microbatches(
            sample_id_groups, lengths_by_id, self.total_dpxcp_ranks, self.cp_group_sizes
        )

        if (
            self.microbatch_group_size_per_vp_stage is not None
            and self.microbatch_group_size_per_vp_stage > 1
        ):
            sample_id_groups = align_sample_id_groups(
                sample_id_groups,
                self.microbatch_group_size_per_vp_stage,
                cp_group_sizes=self.cp_group_sizes,
                sample_lengths=lengths_by_id,
                max_seq_len_per_rank=self.max_seqlen_per_dp_cp_rank,
                pad_sequences=self.pad_sequences,
            )

        return sample_id_groups

    def schedule_block(self, sample_id_seqlens):
        """Pack the samples one block loaded into microbatches; requires ``block_size``.

        Returns the microbatches, each a list of sample IDs per rank of the block.
        """
        capacity = self.block_size * self.max_seqlen_per_dp_cp_rank
        for sample_id, seq_len in sample_id_seqlens:
            if get_packed_sequence_length(seq_len, self.block_size, self.pad_sequences) > capacity:
                raise ValueError(
                    f"Sample {sample_id} of {seq_len} tokens does not fit a scheduling block: "
                    f"{self.block_size} ranks of {self.max_seqlen_per_dp_cp_rank} tokens. A CP "
                    "group cannot span blocks; raise the block size or the tokens per rank."
                )
        return self._pack_microbatches(
            sorted(sample_id_seqlens, key=lambda item: (-item[1], item[0])),
            self.block_size,
            tuple(size for size in self.cp_group_sizes if size <= self.block_size),
        )

    def get_rank_microbatches(self, own_microbatches, position: int, num_micro_batches: int):
        """Return one rank's sample IDs and CP size for each of ``num_micro_batches``.

        ``position`` is the rank's index inside its block. A block that has fewer
        microbatches than ``num_micro_batches`` and could not spread its samples
        over them runs a short sequence without loss in the smallest CP groups.
        """
        assert len(own_microbatches) <= num_micro_batches, "Too few microbatches for this block"
        sample_ids_per_microbatch = []
        local_cp_sizes = []
        for microbatch in own_microbatches:
            sample_ids = microbatch[position]
            assert sample_ids, "Dynamic CP must assign at least one sample to every rank"
            sample_ids_per_microbatch.append(sample_ids)
            local_cp_sizes.append(sum(sample_ids[0] in rank_ids for rank_ids in microbatch))
        for _ in range(num_micro_batches - len(own_microbatches)):
            sample_ids_per_microbatch.append([_FILLER_SAMPLE_ID])
            local_cp_sizes.append(self.min_cp_size)
        return sample_ids_per_microbatch, local_cp_sizes

    def _schedule_and_pack(
        self,
        batch,
        global_id_seqlens,
        global_ids_this_rank,
        offsets,
        dp_group,
        dp_cp_group,
        sample_keys,
        dev: torch.device,
    ):
        """Schedule the global batch and return this rank's packed microbatches."""
        if self.block_size is None:
            return super()._schedule_and_pack(
                batch,
                global_id_seqlens,
                global_ids_this_rank,
                offsets,
                dp_group,
                dp_cp_group,
                sample_keys,
                dev,
            )
        assert dp_cp_group.size() == self.total_dpxcp_ranks
        block, position = divmod(dp_cp_group.rank(), self.block_size)

        # Step 3: Pack the samples this block's ranks loaded. A sample belongs to the rank
        # that carries it: the CP sibling of the loading rank at ``global ID % CP size``.
        # ``global_id_seqlens`` lists every sample of the job in ID order; only this
        # block's are looked at.
        offset_values = [int(value) for value in offsets.tolist()]
        first_rank = block * self.block_size
        last_rank = first_rank + self.block_size - 1
        lengths = {
            sample_id: global_id_seqlens[sample_id][1]
            for dp_rank in range(first_rank // self.cp_size, last_rank // self.cp_size + 1)
            for sample_id in range(offset_values[dp_rank], offset_values[dp_rank + 1])
            if first_rank <= dp_rank * self.cp_size + sample_id % self.cp_size <= last_rank
        }
        own_microbatches = self.schedule_block(list(lengths.items()))

        # All ranks run the same number of microbatches, that of the block with the most.
        num_micro_batches = torch.tensor([len(own_microbatches)], dtype=torch.int32, device=dev)
        torch.distributed.all_reduce(
            num_micro_batches, op=torch.distributed.ReduceOp.MAX, group=dp_cp_group
        )
        num_micro_batches = int(num_micro_batches.item())
        if self.microbatch_group_size_per_vp_stage is not None:
            num_micro_batches += -num_micro_batches % self.microbatch_group_size_per_vp_stage
        # A block with fewer microbatches spreads its last ones over the difference.
        own_microbatches = self._spread_microbatches(
            own_microbatches,
            lengths,
            self.block_size,
            tuple(size for size in self.cp_group_sizes if size <= self.block_size),
            num_micro_batches,
        )
        sample_ids_per_microbatch, local_cp_sizes = self.get_rank_microbatches(
            own_microbatches, position, num_micro_batches
        )

        # Step 4: Reroute the block's samples to this rank
        samples_this_rank_with_id = reroute_samples_to_dcp_blocks(
            batch,
            global_ids_this_rank,
            lengths,
            lengths.keys(),
            {sample_id for sample_ids in sample_ids_per_microbatch for sample_id in sample_ids}
            - {_FILLER_SAMPLE_ID},
            offsets,
            dp_group,
            dp_cp_group,
            self.block_group,
            sample_keys=sample_keys,
        )
        filler = {
            'tokens': torch.zeros(self.filler_seq_len, dtype=torch.int64, device=dev),
            'labels': torch.zeros(self.filler_seq_len, dtype=torch.int64, device=dev),
            'loss_mask': torch.zeros(self.filler_seq_len, dtype=torch.float32, device=dev),
            'position_ids': torch.arange(self.filler_seq_len, dtype=torch.int64, device=dev),
            'original_seq_len': torch.tensor([self.filler_seq_len], device=dev),
            'padded_seq_len': torch.tensor([self.filler_seq_len], device=dev),
        }
        samples_this_rank_with_id[_FILLER_SAMPLE_ID] = {
            key: value for key, value in filler.items() if key in sample_keys
        }

        # Step 5: Build packed microbatches
        return pack_rank_microbatches(
            samples_this_rank_with_id, sample_ids_per_microbatch, local_cp_sizes, dev
        )


scheduler_map: Dict[PackingSchedulerEnum, Type[BasePackingScheduler]] = {
    PackingSchedulerEnum.DP_BALANCED: DpBalancedScheduler,
    PackingSchedulerEnum.DEFAULT_DYNAMIC_CP: DefaultDynamicCPScheduler,
}


def wrap_data_iterator(
    data_iterator, config, num_microbatches, pg_collection: ProcessGroupCollection
):
    """
    A wrapper function that wraps around an existing data_iterator
    and return the num_micro_batches for sequence packing.

    Args:
        data_iterator: The original data_iterator to wrap around
        config: The config object containing the max_seqlen_per_dp_cp_rank
        pg_collection: Caller-owned process groups; must define dp_cp, dp, tp, and pp.
    """

    # GTP_remat peers consume distinct samples, so packing must span them like the rest of DP.
    dp_cp_group = pg_collection.dp_cp_gtp_remat or pg_collection.dp_cp
    dp_group = pg_collection.dp_gtp_remat or pg_collection.dp
    tp_group = pg_collection.tp
    pp_group = pg_collection.pp
    assert (
        dp_cp_group is not None
        and dp_group is not None
        and tp_group is not None
        and pp_group is not None
    ), "dp_cp, dp, tp, and pp must be defined in pg_collection for sequence packing"

    dev = torch.cuda.current_device()
    dp_size = dp_group.size()
    cp_size = dp_cp_group.size() // dp_size

    # Convert string to enum
    scheduler_type = config.sequence_packing_scheduler
    scheduler_type = PackingSchedulerEnum[scheduler_type.upper()]

    scheduler_kwargs = {}
    if scheduler_type == PackingSchedulerEnum.DEFAULT_DYNAMIC_CP:
        scheduler_kwargs['min_cp_size'] = config.min_dynamic_context_parallel_size
        if not pg_collection.dynamic_cp:
            raise ValueError("pg_collection.dynamic_cp is required for dynamic CP scheduling")
        scheduler_kwargs['cp_group_sizes'] = tuple(pg_collection.dynamic_cp)
        block_size = getattr(config, 'dynamic_context_parallel_block_size', None)
        if block_size is not None and block_size < dp_cp_group.size():
            scheduler_kwargs['block_size'] = block_size
            scheduler_kwargs['block_group'] = pg_collection.dynamic_cp.get(block_size)

    capacity = config.max_seqlen_per_dp_cp_rank
    alignment, pad_enabled = get_packed_sequence_alignment(config, tp_group.size())
    scheduler_kwargs['pad_sequences'] = pad_enabled
    if scheduler_type == PackingSchedulerEnum.DEFAULT_DYNAMIC_CP:
        # At least 32 tokens per rank, in whole alignment units.
        scheduler_kwargs['filler_seq_len'] = (
            scheduler_kwargs['min_cp_size'] * alignment * -(-32 // alignment)
        )
    if scheduler_type == PackingSchedulerEnum.DP_BALANCED:
        metadata_capacity = getattr(config, "cuda_graph_thd_max_packed_sequences", None)
        if metadata_capacity is not None:
            # Main's implicit MXFP8 alignment can append a dummy document too.
            scheduler_kwargs["max_num_seqs"] = metadata_capacity - int(pad_enabled)
            if scheduler_kwargs["max_num_seqs"] < 1:
                raise ValueError("THD metadata capacity must leave room for a real document.")
    if pad_enabled:
        capacity -= capacity % alignment
        if capacity < alignment:
            raise ValueError(f"Packed sequence capacity must fit alignment {alignment}")

    scheduler = scheduler_map[scheduler_type](
        capacity,
        cp_size,
        dp_size,
        # When VPP is enabled, align num_micro_batches to this multiple.
        (
            None
            if config.virtual_pipeline_model_parallel_size is None
            else config.microbatch_group_size_per_vp_stage
        ),
        **scheduler_kwargs,
    )

    (
        new_data_iterator,
        num_micro_batches,
        seqlen_sum_this_global_batch,
        seqlen_squared_sum_this_global_batch,
    ) = scheduler.run(
        data_iterator, num_microbatches, dp_group, tp_group, pp_group, dp_cp_group, dev, config
    )

    return (
        new_data_iterator,
        num_micro_batches,
        seqlen_sum_this_global_batch,
        seqlen_squared_sum_this_global_batch,
    )


def _get_dynamic_cp_group(
    group_size: int, groups: Dict[int, torch.distributed.ProcessGroup], name: str
) -> torch.distributed.ProcessGroup:
    """Select a pre-created runtime group from the caller's parallel grid."""
    group = groups.get(group_size)
    if group is None:
        raise ValueError(f"pg_collection.{name} has no group for runtime CP size {group_size}")
    return group


def _sequence_parallel_tp_cp_group(
    config,
    tp_group: torch.distributed.ProcessGroup,
    dynamic_cp: bool,
    local_cp_size: int | None,
    dynamic_tp_cp_group_func: Optional[Callable[..., torch.distributed.ProcessGroup]],
    tp_cp_group: Optional[torch.distributed.ProcessGroup],
) -> Optional[torch.distributed.ProcessGroup]:
    """Return the TP x CP group sequence parallelism needs, or None without it."""
    if not (getattr(config, "sequence_parallel", False) and tp_group.size() > 1):
        return None
    if dynamic_cp:
        assert local_cp_size is not None, "dynamic CP requires a runtime CP size"
        if dynamic_tp_cp_group_func is None:
            raise ValueError(
                "dynamic_tp_cp_group_func is required for dynamic CP with sequence parallelism"
            )
        return dynamic_tp_cp_group_func(group_size=local_cp_size)
    if tp_cp_group is None:
        raise ValueError(
            "tp_cp_group (or pg_collection.tp_cp) is required for sequence parallelism"
        )
    return tp_cp_group


def get_batch_on_this_rank_for_sequence_packing(
    data_iterator,
    vpp_size: Optional[int] = None,
    mtp_on_this_rank: bool = False,
    vp_stage: Optional[int] = None,
    dynamic_cp: bool = False,
    pg_collection: Optional[ProcessGroupCollection] = None,
    config=None,
    return_context_parallel_batch: bool = False,
    dynamic_cp_group_func: Optional[Callable[..., torch.distributed.ProcessGroup]] = None,
    dynamic_tp_cp_group_func: Optional[Callable[..., torch.distributed.ProcessGroup]] = None,
    tp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
    required_cp_layouts=None,
):
    """
    Get a batch of data for sequence packing.
    Args:
        data_iterator (Iterator): The data iterator to get the batch from.
        mtp_on_this_rank (bool): Whether to use multi-token prediction.
        vp_stage (Optional[int]): The stage of the pipeline.
        return_context_parallel_batch (bool): Return layout-keyed batch views
            instead of the legacy GPT tuple.
        dynamic_cp_group_func (Callable, optional): Overrides the collection's runtime CP
            group lookup for ``group_size`` ranks containing this rank.
        dynamic_tp_cp_group_func (Callable, optional): Returns the TP x runtime-DPxCP group
            of ``group_size`` ranks. Overrides ``pg_collection.dynamic_tp_cp``.
        tp_cp_group (torch.distributed.ProcessGroup, optional): Static TP x CP group for
            sequence parallelism. Defaults to ``pg_collection.tp_cp``.
        pg_collection (ProcessGroupCollection): Caller-owned parallel grid. Runtime groups
            default to its ``dynamic_cp`` and ``dynamic_tp_cp`` maps; callbacks may override them.
    Returns:
        tuple of (tokens, labels, loss_mask, attention_mask, position_ids,
        packed_seq_params, padding_mask)
    """

    if pg_collection is None:
        raise ValueError("pg_collection is required for sequence packing")
    if dynamic_cp and config is None:
        raise ValueError("config is required for dynamic CP")
    tp_group = pg_collection.tp
    pp_group = pg_collection.pp
    cp_group = pg_collection.cp
    if tp_group is None or pp_group is None or cp_group is None:
        raise ValueError("pg_collection must define tp, pp, and cp for sequence packing")
    if tp_cp_group is None:
        tp_cp_group = pg_collection.tp_cp
    if dynamic_cp and dynamic_cp_group_func is None:
        if not pg_collection.dynamic_cp:
            raise ValueError("pg_collection.dynamic_cp is required when dynamic_cp is True")
        dynamic_cp_group_func = partial(
            _get_dynamic_cp_group, groups=pg_collection.dynamic_cp, name="dynamic_cp"
        )
    if dynamic_cp and dynamic_tp_cp_group_func is None:
        dynamic_tp_cp_group_func = partial(
            _get_dynamic_cp_group, groups=pg_collection.dynamic_tp_cp or {}, name="dynamic_tp_cp"
        )

    tp_src_rank = torch.distributed.get_process_group_ranks(tp_group)[0]

    is_tp_rank_0 = tp_group.rank() == 0
    is_first_stage = pp_group.rank() == 0 and (vp_stage is None or vp_stage == 0)
    is_last_stage = pp_group.rank() == pp_group.size() - 1 and (
        vp_stage is None or vp_stage == vpp_size - 1
    )

    dev = torch.cuda.current_device()

    # data_iterator should return a batch including the following keys.
    batch_keys = ['cu_seqlens', 'cu_seqlens_padded', 'max_seqlen']
    if dynamic_cp:
        batch_keys.append('local_cp_size')
    if is_first_stage or mtp_on_this_rank:
        batch_keys.append('tokens')
        batch_keys.append('position_ids')
    if is_last_stage or mtp_on_this_rank:
        batch_keys.append('labels')
        batch_keys.append('loss_mask')

    # Get a batch from data_iterator or create an emtpy batch.
    if is_tp_rank_0:
        assert data_iterator is not None
        batch = next(data_iterator)
        for key in batch_keys:
            assert key in batch, f"{key} is missing in current batch."
    else:
        assert data_iterator is None, "Non TP 0 rank should not have data_iterator"
        batch = {}

    # The scheduler chooses one runtime CP group for this packed microbatch.
    # CP1 carries a real singleton group, but does not need THD partitioning.
    if dynamic_cp and is_tp_rank_0:
        local_cp_size = batch['local_cp_size']
        if isinstance(local_cp_size, torch.Tensor):
            local_cp_size = int(local_cp_size.item())
        cp_group = dynamic_cp_group_func(group_size=local_cp_size)

    # Build padding_mask before CP slicing while tensors still have the full
    # packed length represented by cu_seqlens_padded[-1].
    if is_tp_rank_0:
        batch['padding_mask'] = _build_thd_padding_mask(
            batch['cu_seqlens'], batch['cu_seqlens_padded']
        )
        _sanitize_thd_padding_values(batch, batch['padding_mask'])
        pad_packed_batch_before_cp_slice(batch, config, cp_group.size(), tp_group.size())

    # Partition padding_mask for context parallel on every PP stage. Partition
    # token-like tensors only on stages that own them.
    if is_tp_rank_0 and not return_context_parallel_batch:
        cp_size = local_cp_size if dynamic_cp else cp_group.size()
        cp_rank = cp_group.rank()
        # If cp_size == 1, no need to do further processing.
        if cp_size > 1:
            # Transformer Engine has a bug of cu_seqlens, we must treat cu_seqlens_padded as
            # cu_seqlens to get the correct result.
            # TODO: Revert this workaround once TE fixes the issue.
            cu_seqlens = batch["cu_seqlens_padded"]
            total_tokens = int(cu_seqlens[-1].item())
            assert (
                tex is not None
            ), "Transformer Engine is required to use Context Parallel with THD format data."
            index = tex.thd_get_partitioned_indices(cu_seqlens, total_tokens, cp_size, cp_rank)
            cp_slice_keys = ['padding_mask']
            if is_first_stage or mtp_on_this_rank:
                cp_slice_keys.extend(['tokens', 'position_ids'])
            if is_last_stage or mtp_on_this_rank:
                cp_slice_keys.extend(['labels', 'loss_mask'])
            for key in cp_slice_keys:
                batch[key] = batch[key].index_select(0, index)

    # Broadcast the receive-buffer shapes inside the TP group:
    # - cu_seqlen_size is needed to allocate cu_seqlens / cu_seqlens_padded on non TP 0 ranks.
    # - total_tokens is needed because padding_mask is prepared on every PP stage, and
    #   tokens/labels/loss_mask/position_ids use the same length on stages that own them.
    shapes = (
        [batch['cu_seqlens'].size(0), batch['padding_mask'].size(0)] if is_tp_rank_0 else [0, 0]
    )
    cu_seqlen_size, total_tokens = broadcast_scalars(shapes, tp_group, dev, dtype=torch.int32)

    # Step1: Prepare "tokens", "position_ids" on all ranks.
    if is_first_stage or mtp_on_this_rank:
        if is_tp_rank_0:
            assert batch['tokens'].dtype == torch.int64
            assert batch['position_ids'].dtype == torch.int64
            batch['tokens'] = batch['tokens'].view(1, total_tokens)
            batch['position_ids'] = batch['position_ids'].view(1, total_tokens)
        else:
            batch['tokens'] = torch.empty([1, total_tokens], dtype=torch.int64, device=dev)
            batch['position_ids'] = torch.empty([1, total_tokens], dtype=torch.int64, device=dev)
    else:
        # Non first stage rank doesn't need tokens and position_ids.
        batch['tokens'] = None
        batch['position_ids'] = None

    # Step2: Prepare "labels", "loss_mask" on all ranks.
    if is_last_stage or mtp_on_this_rank:
        if is_tp_rank_0:
            assert batch['labels'].dtype == torch.int64
            assert batch['loss_mask'].dtype == torch.float32
            batch['labels'] = batch['labels'].view(1, total_tokens)
            batch['loss_mask'] = batch['loss_mask'].view(1, total_tokens)
        else:
            batch['labels'] = torch.empty([1, total_tokens], dtype=torch.int64, device=dev)
            batch['loss_mask'] = torch.empty([1, total_tokens], dtype=torch.float32, device=dev)
    else:
        # Non last stage rank doesn't need labels and loss_mask.
        batch['labels'] = None
        batch['loss_mask'] = None

    # Step3: Prepare "padding_mask" on all TP ranks.
    if is_tp_rank_0:
        assert batch['padding_mask'].dtype == torch.bool
        batch['padding_mask'] = batch['padding_mask'].view(1, total_tokens)
    else:
        batch['padding_mask'] = torch.empty([1, total_tokens], dtype=torch.bool, device=dev)

    # Step4: Prepare "cu_seqlens", "cu_seqlens_padded", "max_seqlen" on all ranks.
    if is_tp_rank_0:
        assert batch['cu_seqlens'].dtype == torch.int32
        assert batch['cu_seqlens_padded'].dtype == torch.int32
        assert batch['cu_seqlens'].dim() == 1
        assert batch['cu_seqlens_padded'].dim() == 1
        if type(batch['max_seqlen']) == int:
            batch['max_seqlen'] = torch.tensor(batch['max_seqlen'], dtype=torch.int32, device=dev)
        else:
            assert batch['max_seqlen'].dtype == torch.int32
            assert batch['max_seqlen'].numel() == 1
    else:
        batch['cu_seqlens'] = torch.empty([cu_seqlen_size], dtype=torch.int32, device=dev)
        batch['cu_seqlens_padded'] = torch.empty([cu_seqlen_size], dtype=torch.int32, device=dev)
        batch['max_seqlen'] = torch.empty(1, dtype=torch.int32, device=dev)

    if dynamic_cp:
        if is_tp_rank_0:
            if isinstance(batch['local_cp_size'], int):
                batch['local_cp_size'] = torch.tensor(
                    [batch['local_cp_size']], dtype=torch.int32, device=dev
                )
            else:
                batch['local_cp_size'] = batch['local_cp_size'].reshape(1).to(torch.int32)
        else:
            batch['local_cp_size'] = torch.empty(1, dtype=torch.int32, device=dev)
    else:
        batch['local_cp_size'] = None

    # Broadcast batch inside TP group.
    broadcast_tensor(batch['tokens'], tp_src_rank, tp_group)
    broadcast_tensor(batch['position_ids'], tp_src_rank, tp_group)
    broadcast_tensor(batch['labels'], tp_src_rank, tp_group)
    broadcast_tensor(batch['loss_mask'], tp_src_rank, tp_group)
    broadcast_tensor(batch['padding_mask'], tp_src_rank, tp_group)
    broadcast_tensor(batch['cu_seqlens'], tp_src_rank, tp_group)
    broadcast_tensor(batch['cu_seqlens_padded'], tp_src_rank, tp_group)
    broadcast_tensor(batch['max_seqlen'], tp_src_rank, tp_group)
    broadcast_tensor(batch['local_cp_size'], tp_src_rank, tp_group)

    if return_context_parallel_batch:
        if config is None:
            raise ValueError("config is required when returning ContextParallelBatch")
        runtime_cp_group = (
            dynamic_cp_group_func(group_size=int(batch['local_cp_size'].item()))
            if dynamic_cp
            else cp_group
        )
        batch['dynamic_cp_group'] = runtime_cp_group if dynamic_cp else None
        # The CP batch sharders expect (1, num_seqs + 1) cu_seqlens, as returned by
        # flatten_batch_for_packed_sequences; the per-document sharder reads row 0.
        batch['cu_seqlens'] = batch['cu_seqlens'].unsqueeze(0)
        batch['cu_seqlens_padded'] = batch['cu_seqlens_padded'].unsqueeze(0)
        boundary_layout = get_cp_boundary_layout(config)
        additional_layouts = set(
            required_cp_layouts
            if required_cp_layouts is not None
            else (config.linear_attention_cp_layout, config.attention_cp_layout)
        ) - {boundary_layout}
        cp_batch = get_batches_on_this_cp_rank(
            batch,
            boundary_layout=boundary_layout,
            dynamic_cp=dynamic_cp,
            cp_group=runtime_cp_group,
            additional_layouts=additional_layouts,
            dynamic_cp_group_func=dynamic_cp_group_func,
            sequence_parallel=config.sequence_parallel,
            tp_group=tp_group,
            tp_cp_group=_sequence_parallel_tp_cp_group(
                config,
                tp_group,
                dynamic_cp,
                runtime_cp_group.size(),
                dynamic_tp_cp_group_func,
                tp_cp_group,
            ),
            tokens_per_sample=None,
        )

        if getattr(config, "cuda_graph_thd_max_packed_sequences", None) is not None:
            # The general batch builder retains TE's physical-offset workaround
            # for some layouts. Graph padding must keep logical boundaries and
            # the fixed max-seqlen bound through this new HybridModel return path.
            for layout, params in cp_batch.packed_seq_params_by_layout.items():
                values = cp_batch.get_batch(layout)
                params.cu_seqlens_q = params.cu_seqlens_kv = values["cu_seqlens"].squeeze(0)
                bound = params.cu_seqlens_q_padded[-1].to(torch.int32)
                params.max_seqlen_q = params.max_seqlen_kv = int(bound.item())
                params.pad_between_seqs = True
                values["max_seqlen"] = bound
        cp_batch.prepare_module_layouts()
        return cp_batch

    # Extract the data from batch after broadcasting.
    tokens = batch['tokens']
    position_ids = batch['position_ids']
    labels = batch['labels']
    loss_mask = batch['loss_mask']
    padding_mask = batch['padding_mask']
    cu_seqlens = batch['cu_seqlens']
    cu_seqlens_padded = batch['cu_seqlens_padded']
    max_seqlen = batch['max_seqlen'].item()
    local_cp_size = int(batch['local_cp_size'].item()) if dynamic_cp else None
    runtime_cp_group = dynamic_cp_group_func(group_size=local_cp_size) if dynamic_cp else None
    runtime_tp_cp_group = (
        _sequence_parallel_tp_cp_group(
            config, tp_group, dynamic_cp, local_cp_size, dynamic_tp_cp_group_func, tp_cp_group
        )
        if dynamic_cp and config is not None
        else None
    )

    packed_seq_params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens_padded,
        cu_seqlens_kv_padded=cu_seqlens_padded,
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
        local_cp_size=local_cp_size,
        cp_group=runtime_cp_group,
        tp_cp_group=runtime_tp_cp_group,
        total_tokens=int(cu_seqlens_padded[-1].item()),
        pad_between_seqs=not torch.equal(cu_seqlens, cu_seqlens_padded),
    )

    # "attention_mask" is not valid for sequence packing, so set it to None.
    return tokens, labels, loss_mask, None, position_ids, packed_seq_params, padding_mask
