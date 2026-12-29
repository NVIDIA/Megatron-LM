# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from itertools import accumulate
from math import ceil, lcm, log2
from typing import Dict, List, Literal, Optional, Sequence, Tuple, TypeVar

import torch

from megatron.core.context_parallel.groups import get_valid_dynamic_context_parallel_group_sizes
from megatron.core.extensions.transformer_engine import get_thd_partitioned_indices
from megatron.core.packed_seq_params import resolve_thd_tail_padding_policy
from megatron.core.rerun_state_machine import RerunDataIterator

_DYNAMIC_CP_WORKLOAD_CAP_DELTA = 0.05

# Dynamic CP rerouting currently owns the text-only GPT/SFT sample schema.
# Multimodal metadata needs explicit element-layout and routing semantics
# before it can be added here.
_REROUTE_KEY_ORDER = (
    "tokens",
    "labels",
    "loss_mask",
    "position_ids",
    "original_seq_len",
    "padded_seq_len",
)
_REROUTE_KEY_SET = frozenset(_REROUTE_KEY_ORDER)
_REROUTE_SCALAR_KEYS = frozenset(("original_seq_len", "padded_seq_len"))
_SequenceLength = TypeVar('_SequenceLength', int, torch.Tensor)


def get_cp_slice_for_thd(
    batch,
    cp_group,
    keys: Optional[Sequence[str]] = None,
    cp_partition_mode: Literal["zigzag", "contiguous"] = "zigzag",
    partition_total_tokens: Optional[int] = None,
):
    """Partition sequence data for context parallelism in THD format.

    ``zigzag`` uses TE's THD partitioned indices. ``contiguous`` splits the flattened rows into
    ``cp_size`` equal slices and assigns one slice to each rank.
    Only keys present in the batch are sliced.

    Args:
        batch: Dict with packed sequence data.
        cp_group: Context parallel process group.
        keys: Sequence data keys to slice. Defaults to the original THD data tensors.
        cp_partition_mode: How to assign packed rows to CP ranks.
        partition_total_tokens: Optional total used to tail-pad tensors selected by ``keys``
            before slicing. Existing cu_seqlens metadata is left unchanged.
    """
    cp_size = cp_group.size()
    if cp_size <= 1 and partition_total_tokens is None:
        return
    cp_rank = cp_group.rank()
    # Partition with padded cumulative lengths so CP slices match the THD
    # sequence boundaries consumed by attention kernels.
    cu_seqlens = batch["cu_seqlens_padded"]
    # Use cu_seqlens_padded[-1] for total_tokens instead of batch['tokens'].size(0):
    # under VPP, the last PP stage has labels/loss_mask but no tokens, so
    # batch['tokens'] is None on that stage. cu_seqlens_padded is always populated.
    total_tokens = (
        int(cu_seqlens[-1].item())
        if partition_total_tokens is None
        else int(partition_total_tokens)
    )
    if keys is None:
        keys = ('tokens', 'position_ids', 'labels', 'loss_mask')
    if partition_total_tokens is not None:
        for key in keys:
            if key not in batch or batch[key] is None:
                continue
            pad_len = total_tokens - batch[key].numel()
            if pad_len < 0:
                raise RuntimeError(
                    f"partition_total_tokens={total_tokens} is smaller than {key} length "
                    f"{batch[key].numel()}."
                )
            if pad_len > 0:
                pad_value = True if key == 'padding_mask' else 0
                batch[key] = torch.cat([batch[key], batch[key].new_full((pad_len,), pad_value)])
    if cp_size <= 1:
        return
    if cp_partition_mode == "contiguous":
        if total_tokens % cp_size != 0:
            raise RuntimeError(
                f"Contiguous CP slicing requires total_tokens={total_tokens} to be divisible by "
                f"cp_size={cp_size}."
            )
        local_rows = total_tokens // cp_size
        # Rank r takes [r * local_rows, (r + 1) * local_rows).
        row_slice = slice(cp_rank * local_rows, (cp_rank + 1) * local_rows)
        for key in keys:
            if key in batch and batch[key] is not None:
                batch[key] = batch[key][row_slice]
        return

    if cp_partition_mode != "zigzag":
        raise ValueError(f"Unsupported CP partition mode: {cp_partition_mode}")

    cu_seqlens_for_index = (
        cu_seqlens if cu_seqlens.dtype == torch.int32 else cu_seqlens.to(dtype=torch.int32)
    )
    index = get_thd_partitioned_indices(cu_seqlens_for_index, total_tokens, cp_size, cp_rank)
    for key in keys:
        if key in batch and batch[key] is not None:
            batch[key] = batch[key].index_select(0, index)


def get_packed_sequence_alignment(config, tp_size: int) -> tuple[int, bool]:
    """Return CP-local alignment and whether post-pack padding is enabled.

    The user-facing alignment is in pre-SP units. MXFP8's quantization
    block constraint applies after SP and must therefore include the TP size.
    """
    requested = getattr(config, 'pad_packed_seq_alignment', None)
    mxfp8 = (
        getattr(config, 'fp8', None) is not None and getattr(config, 'fp8_recipe', None) == 'mxfp8'
    )
    sp_size = tp_size if getattr(config, 'sequence_parallel', False) else 1
    alignment = lcm(2 * sp_size, 32 * sp_size if mxfp8 else 1)
    if requested not in (None, 'max'):
        if int(requested) <= 0:
            raise ValueError("pad_packed_seq_alignment must be positive")
        alignment = lcm(alignment, int(requested))
    return alignment, requested is not None or mxfp8


def get_packed_sequence_length(
    seq_len: _SequenceLength, cp_size: int, pad_sequences: bool
) -> _SequenceLength:
    """Return the physical length used by eager per-sequence zigzag padding."""
    alignment = 2 * cp_size if pad_sequences and cp_size > 1 else 1
    return seq_len + (-seq_len % alignment)


def _pad_packed_graph_metadata(batch: Dict, max_num_seqs: Optional[int]) -> None:
    """Fix metadata shapes without treating physical padding as real tokens."""
    if max_num_seqs is None:
        return
    for key in ("cu_seqlens", "cu_seqlens_padded"):
        offsets = batch[key]
        remaining = max_num_seqs + 1 - offsets.numel()
        if remaining < 0:
            raise ValueError("Packed documents exceed cuda_graph_thd_max_packed_sequences.")
        if remaining:
            batch[key] = torch.cat((offsets, offsets[-1:].expand(remaining)))
    # A stable upper bound is needed by TE capture even when document lengths vary.
    batch["max_seqlen"] = batch["cu_seqlens_padded"][-1].to(torch.int32)


def _host_to_device(values: List[int], like: torch.Tensor) -> torch.Tensor:
    """Copy host boundaries to ``like``'s dtype and device without a stream synchronization."""
    return torch.tensor(values, dtype=like.dtype).to(like.device, non_blocking=True)


def pad_packed_batch_before_cp_slice(
    batch: Dict, config, cp_size: int, tp_size: int
) -> Optional[List[int]]:
    """Pad global THD data and metadata before constructing any CP layout.

    Preserve compact logical boundaries and existing physical gaps. Align each
    physical sequence for zigzag CP, then pad the tail to the requested CP-local
    target. ``thd_tail_padding_policy`` selects the tail representation:
    ``append_dummy_seq`` (default) appends a masked dummy sequence with equal
    logical and physical lengths, and ``extend_last`` keeps the logical
    boundaries and extends the final physical sequence.

    CUDA graphs replay captured shapes, so with ``cuda_graph_impl`` set every pack
    is padded to ``max_seqlen_per_dp_cp_rank``. ``thd_max_packed_sequences`` pads
    both boundary tensors to ``thd_max_packed_sequences + 1`` entries. Either
    setting also fixes ``max_seqlen`` to the global padded length, so every pack
    presents the same graph inputs.

    ``cuda_graph_thd_max_packed_sequences`` instead fixes the metadata shapes by
    repeating the final offsets up to that capacity + 1 entries. Its dummy tail has
    zero logical length, and ``max_seqlen`` is the global padded length.

    This runs once per microbatch on the host path before every training step, so the
    boundaries (a few integers) are read to the host in one copy and the padded layout is
    planned there. Token-like tensors are gathered on device only when a physical sequence
    moves; when every sequence is already aligned and contiguous they are only extended by
    the tail.

    Returns:
        The padded ``cu_seqlens_padded`` as a host list, or ``None`` when padding is disabled.
    """
    alignment, enabled = get_packed_sequence_alignment(config, tp_size)
    graph_metadata_capacity = getattr(config, "cuda_graph_thd_max_packed_sequences", None)
    if not enabled:
        _pad_packed_graph_metadata(batch, graph_metadata_capacity)
        return None
    logical = batch['cu_seqlens']
    physical = batch['cu_seqlens_padded']
    if logical.dtype == physical.dtype and logical.device == physical.device:
        boundaries = torch.cat((logical, physical)).tolist()
        logical_host, physical_host = boundaries[: logical.numel()], boundaries[logical.numel() :]
    else:
        logical_host, physical_host = logical.tolist(), physical.tolist()
    lengths_host = [end - start for start, end in zip(physical_host, physical_host[1:])]
    padded_lengths_host = [
        get_packed_sequence_length(length, cp_size, pad_sequences=True) for length in lengths_host
    ]
    global_length = sum(padded_lengths_host)
    local_length = (global_length + cp_size - 1) // cp_size
    limit = getattr(config, 'max_seqlen_per_dp_cp_rank', None)
    graph_impl = getattr(config, 'cuda_graph_impl', None)
    static_tokens = limit is not None and graph_impl not in (None, 'none')
    if getattr(config, 'pad_packed_seq_alignment', None) == 'max' or static_tokens:
        if limit is None or limit % alignment:
            raise ValueError(
                f"Packed padding target must be a multiple of {alignment}, got {limit}"
            )
        target = limit
    else:
        target = local_length + (-local_length % alignment)
    if target < local_length or (limit is not None and target > limit):
        raise ValueError(
            f"Padded CP-local length {target} (input {local_length}) exceeds "
            f"max_seqlen_per_dp_cp_rank={limit}; increase the limit or reduce packing."
        )

    padded_host = physical_host[:1] + list(accumulate(padded_lengths_host))
    # When the padded layout equals the physical one, position p reads source row p and every
    # row is inside its sequence, so the gather and mask below are the identity.
    identity = padded_host == physical_host
    source_indices = within_source = None
    if not identity:
        padded_boundaries = _host_to_device(padded_host, physical)
        lengths = physical.diff()
        positions = torch.arange(global_length, device=physical.device)
        seq_ids = torch.searchsorted(padded_boundaries[1:], positions, right=True)
        offsets = positions - padded_boundaries[seq_ids]
        source_indices = physical[seq_ids] + offsets
        within_source = offsets < lengths[seq_ids]
        source_indices = source_indices.clamp(max=physical_host[-1] - 1).long()
    tail = target * cp_size - global_length
    for key in ('tokens', 'labels', 'loss_mask', 'position_ids', 'padding_mask'):
        tensor = batch.get(key)
        if tensor is None:
            continue
        fill = key == 'padding_mask'
        if identity:
            # A prefix view: callers pass freshly built tensors and nothing writes to them later.
            if tensor.size(0) < global_length:
                raise IndexError(
                    f"{key} has {tensor.size(0)} rows; cu_seqlens_padded needs {global_length}."
                )
            padded = tensor[:global_length]
        else:
            padded = tensor.index_select(0, source_indices).masked_fill(~within_source, fill)
        batch[key] = torch.cat((padded, tensor.new_full((tail,), fill))) if tail else padded

    new_logical_host = logical_host
    if tail and resolve_thd_tail_padding_policy(config) == 'extend_last':
        # Keep the logical boundaries; the final physical sequence absorbs the tail.
        padded_host = padded_host[:-1] + [padded_host[-1] + tail]
    elif tail:
        logical_tail = tail if graph_metadata_capacity is None else 0
        new_logical_host = logical_host + [logical_host[-1] + logical_tail] if logical_host else []
        padded_host = padded_host + [padded_host[-1] + tail] if padded_host else []
    max_num_seqs = getattr(config, 'thd_max_packed_sequences', None)
    if max_num_seqs is not None:
        # Repeating the final boundary adds zero-length sequences, so the static
        # cu_seqlens buffers keep one shape for every pack.
        new_logical_host = _pad_host_cu_seqlens(new_logical_host, max_num_seqs + 1)
        padded_host = _pad_host_cu_seqlens(padded_host, max_num_seqs + 1)
    if graph_metadata_capacity is not None:
        # The host form of _pad_packed_graph_metadata: fixed metadata shapes whose dummy
        # tail has zero logical length.
        entries = graph_metadata_capacity + 1
        if len(padded_host) > entries or len(new_logical_host) > entries:
            raise ValueError("Packed documents exceed cuda_graph_thd_max_packed_sequences.")
        logical_pad = entries - len(new_logical_host)
        new_logical_host = new_logical_host + new_logical_host[-1:] * logical_pad
        padded_host = padded_host + padded_host[-1:] * (entries - len(padded_host))
    if new_logical_host != logical_host:
        batch['cu_seqlens'] = _host_to_device(new_logical_host, logical)
    batch['cu_seqlens_padded'] = _host_to_device(padded_host, physical)
    if graph_metadata_capacity is not None:
        # A stable upper bound is needed by TE capture even when document lengths vary.
        batch['max_seqlen'] = torch.tensor(padded_host[-1], dtype=torch.int32).to(
            physical.device, non_blocking=True
        )
    elif static_tokens or max_num_seqs is not None:
        batch['max_seqlen'] = torch.tensor(target * cp_size, dtype=torch.int32).to(
            physical.device, non_blocking=True
        )
    else:
        batch['max_seqlen'] = batch['cu_seqlens_padded'].diff().max().to(torch.int32)
    return padded_host


def _pad_host_cu_seqlens(cu_seqlens: List[int], target_entries: int) -> List[int]:
    """Host-list form of ``_pad_cu_seqlens``: repeat the final boundary to ``target_entries``."""
    actual_entries = len(cu_seqlens)
    assert actual_entries <= target_entries, (
        f"Actual num_seqs ({actual_entries - 1}) exceeds thd_max_packed_sequences "
        f"({target_entries - 1}). Increase --thd-max-packed-sequences, decrease "
        f"--max-seqlen-per-dp-cp-rank, or filter shorter samples upstream so "
        f"the packing scheduler stops earlier."
    )
    if actual_entries == target_entries:
        return cu_seqlens
    return cu_seqlens + [cu_seqlens[-1]] * (target_entries - actual_entries)


def _unpack_batch(batch: List[Dict[str, torch.Tensor]]) -> List[Dict[str, torch.Tensor]]:
    """
    Unpacks the packed samples into a list of sub-samples.
    Since each sub-sample may be routed to different DPxCP ranks,
    we unpack the sample here to avoid unnecessarily transferring
    the entire packed sample.

    Two mutually exclusive input shapes are accepted, and every sample in
    ``batch`` must use the same one:

      * **Pre-packed** (e.g. :class:`SFTDataset`): each sample carries a
        ``cu_seqlens`` tensor and the tokens of multiple sub-samples
        concatenated together. We slice them apart and synthesize
        ``original_seq_len`` / ``padded_seq_len`` from the cu_seqlens deltas.

      * **Already unpacked** (e.g. :class:`VarlenDataset`): each sample is a
        single sub-sample that already carries ``padded_seq_len`` (and
        usually ``original_seq_len``). We just normalize the leading batch
        dimension introduced by the default collate_fn and return as-is.

    The shape is decided once for the whole batch and asserted per sample, so a
    dataset that emits both keys cannot silently bypass the ``cu_seqlens``
    slicing below.
    """
    if not batch:
        return batch

    # Pick the input shape from the first sample, then validate every sample
    # against it and normalize the collate dimension in the same pass.
    is_unpacked = "padded_seq_len" in batch[0]
    for i, sample in enumerate(batch):
        assert ("padded_seq_len" in sample) == is_unpacked, (
            f"_unpack_batch got a mixed batch: sample {i} and sample 0 disagree on "
            "whether they carry 'padded_seq_len' (already unpacked) or not (pre-packed)."
        )
        assert ("cu_seqlens" in sample) != is_unpacked, (
            f"_unpack_batch: sample {i} must carry exactly one of 'padded_seq_len' "
            "(already unpacked, e.g. VarlenDataset) or 'cu_seqlens' (pre-packed, "
            "e.g. SFTDataset)."
        )
        for key, value in sample.items():
            if value.ndim == 2:
                # Drop the redundant batch dimension added by the default
                # collate_fn in the pytorch dataloader. squeeze(0) is a silent
                # no-op when the leading dimension is not 1, so assert on it
                # instead of slicing along the batch dimension further down.
                # The packing path installs an identity collate_fn (see
                # build_pretraining_data_loader), which never adds this
                # dimension in the first place and therefore supports
                # micro_batch_size > 1; the default collate_fn only works here
                # with micro_batch_size == 1.
                assert value.shape[0] == 1, (
                    f"_unpack_batch got '{key}' with shape {tuple(value.shape)}; the "
                    "packed-sequence path needs one sub-sample per collated entry. Use "
                    "micro_batch_size 1 with the default collate_fn, or an identity "
                    "collate_fn."
                )
                sample[key] = value.squeeze(0)

    # Short-circuit for datasets that already emit one sub-sample per index.
    if is_unpacked:
        for sample in batch:
            if "original_seq_len" not in sample:
                sample["original_seq_len"] = sample["padded_seq_len"].clone()
        return batch

    batch_unpacked = []
    device = batch[0]["tokens"].device
    original_seq_lens = []
    padded_seq_lens = []
    for sample in batch:
        for sub_sample in range(sample["cu_seqlens"].shape[0] - 1):
            sub_sample_dict = {}
            start_idx = sample["cu_seqlens"][sub_sample]
            end_idx = sample["cu_seqlens"][sub_sample + 1]
            if end_idx - start_idx == 0:
                continue
            for key in ["tokens", "labels", "loss_mask", "position_ids"]:
                sub_sample_dict[key] = sample[key][start_idx:end_idx]
            # Since sft_dataset.py does not provide cu_seqlens_original,
            # we assume original_seq_len equals padded_seq_len here.
            # Ideally the dataset should define the pre-padding seq_len.
            seq_len = (end_idx - start_idx).item()
            original_seq_lens.append(seq_len)
            padded_seq_lens.append(seq_len)
            batch_unpacked.append(sub_sample_dict)

    # Single H2D transfer for all seq lens
    original_seq_lens_cuda = torch.tensor(original_seq_lens, device=device)
    padded_seq_lens_cuda = torch.tensor(padded_seq_lens, device=device)
    for i, sub_sample_dict in enumerate(batch_unpacked):
        sub_sample_dict["original_seq_len"] = original_seq_lens_cuda[i : i + 1]
        sub_sample_dict["padded_seq_len"] = padded_seq_lens_cuda[i : i + 1]

    return batch_unpacked


def _get_global_seqlens_and_ids(subsample_seqlens: torch.Tensor, dp_group):
    """
    Gathers the sequence lengths of all subsamples from all DP ranks and calculates global IDs.
    """
    # Collect the number of subsamples from all ranks
    num_local_subsamples = subsample_seqlens.shape[0]
    local_len = torch.tensor([num_local_subsamples], dtype=torch.int32).cuda()
    dp_subsample_count = [torch.zeros_like(local_len) for _ in range(dp_group.size())]
    torch.distributed.all_gather(dp_subsample_count, local_len, group=dp_group)

    # Find the max number of subsamples across all ranks and pad subsample_seqlens to max length
    dp_subsample_counts = torch.stack(dp_subsample_count, dim=0).cpu().view(-1)
    max_sub_samples = int(dp_subsample_counts.max().item())
    if max_sub_samples == 0:
        raise ValueError("Packed global batch contains no sequences with supervised targets")

    if num_local_subsamples < max_sub_samples:
        subsample_seqlens_padded = torch.cat(
            [
                subsample_seqlens,
                torch.zeros(max_sub_samples - num_local_subsamples, dtype=torch.int32).cuda(),
            ],
            dim=0,
        )
    else:
        subsample_seqlens_padded = subsample_seqlens

    # Gather the subsample_seqlens from all ranks
    seqlens_gathered = [torch.empty_like(subsample_seqlens_padded) for _ in range(dp_group.size())]
    torch.distributed.all_gather(seqlens_gathered, subsample_seqlens_padded, group=dp_group)

    # Trim each seqlens_gathered to the length of the correct sample
    for dp_rank, seqlen in enumerate(seqlens_gathered):
        seqlens_gathered[dp_rank] = seqlen[: dp_subsample_counts[dp_rank]]

    seqlens_gathered = torch.cat(seqlens_gathered, dim=0)
    seqlens_gathered = seqlens_gathered.cpu().tolist()

    # Calculate the offsets to assign unique global ID to each subsample.
    csum = torch.cumsum(dp_subsample_counts, dim=0, dtype=torch.int32)
    offsets = torch.cat([torch.zeros(1, dtype=torch.int32), csum], dim=0)

    # Calculate global ID for each subsample
    dp_rank = dp_group.rank()
    global_ids = torch.arange(len(seqlens_gathered), dtype=torch.int32).cuda()

    # Create a list of (global_id, seqlen) tuples for scheduling
    global_id_seqlens = [(i, seqlens_gathered[i]) for i in range(len(global_ids))]

    # Get the global IDs locally present on this rank
    start_idx = offsets[dp_rank]
    end_idx = offsets[dp_rank + 1]

    global_ids_this_rank = global_ids[start_idx:end_idx]

    return global_id_seqlens, global_ids_this_rank, offsets, seqlens_gathered


def _pack_sequences(
    samples: List,
    padded_lengths: torch.Tensor,
    original_lengths: torch.Tensor,
    local_cp_size: Optional[torch.Tensor],
    dev: torch.device,
    zigzag_cp_min_chunk_size: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Pack multiple samples into a single packed sample."""

    def _pack_tensors(tensors):
        return torch.cat([t.reshape(-1) for t in tensors], dim=0)

    new_sample = {}
    for key in ('tokens', 'labels', 'loss_mask', 'position_ids'):
        if key in samples[0]:
            new_sample[key] = _pack_tensors([sample[key] for sample in samples])

    padded_lengths = padded_lengths.to(device=dev, dtype=torch.int32, non_blocking=True).reshape(-1)
    cu_seqlens_padded = torch.empty(padded_lengths.numel() + 1, device=dev, dtype=torch.int32)
    cu_seqlens_padded[0] = 0
    cu_seqlens_padded[1:] = torch.cumsum(padded_lengths, dim=0)
    max_seqlen = torch.max(padded_lengths).to(dtype=torch.int32)

    new_sample["cu_seqlens_padded"] = cu_seqlens_padded
    new_sample["max_seqlen"] = max_seqlen

    original_lengths = original_lengths.to(
        device=dev, dtype=torch.int32, non_blocking=True
    ).reshape(-1)
    cu_seqlens = torch.empty(original_lengths.numel() + 1, device=dev, dtype=torch.int32)
    cu_seqlens[0] = 0
    cu_seqlens[1:] = torch.cumsum(original_lengths, dim=0).reshape(-1)
    new_sample["cu_seqlens"] = cu_seqlens
    if local_cp_size is not None:
        new_sample["local_cp_size"] = local_cp_size
    if zigzag_cp_min_chunk_size is not None:
        new_sample["zigzag_cp_min_chunk_size"] = torch.tensor(
            zigzag_cp_min_chunk_size, dtype=torch.int32, device=dev
        )

    return new_sample


def broadcast_tensor(item, src_rank, group) -> None:
    """Broadcast a tensor from src_rank to all ranks in the group."""
    if item is not None:
        torch.distributed.broadcast(item, src_rank, group=group)


def broadcast_scalars(values: List, group, dev, dtype=torch.float32) -> List:
    """
    Broadcast scalar values from rank 0 to all ranks in the group.

    Args:
        values: List of scalar values to broadcast (only used on rank 0).
        group: The process group to broadcast within.
        dev: The device to use for the tensor.
        dtype: The data type for the tensor.

    Returns:
        List of broadcasted values.
    """
    if group.size() <= 1:
        return values

    src_rank = torch.distributed.get_process_group_ranks(group)[0]
    num_values = len(values)

    if group.rank() == 0:
        info_to_broadcast = torch.tensor(values, dtype=dtype, device=dev)
    else:
        info_to_broadcast = torch.zeros(num_values, dtype=dtype, device=dev)

    broadcast_tensor(info_to_broadcast, src_rank, group)

    if group.rank() != 0:
        values = info_to_broadcast.cpu().tolist()

    return values


def create_data_iterator(
    new_samples, tp_group, config, vpp_needs_data=None, is_dynamic_cp: bool = False
):
    """Build packed-data iterators for the local pipeline stage.

    Every virtual stage gets an independent ``RerunDataIterator``. Stages at
    the model boundary, and stages containing MTP, receive the data fields;
    all other virtual stages receive only packed-sequence metadata.
    """
    if (
        config.virtual_pipeline_model_parallel_size is not None
        and config.virtual_pipeline_model_parallel_size > 1
    ):
        vpp_size = config.virtual_pipeline_model_parallel_size
        if tp_group.rank() == 0:
            metadata_keys = [
                "max_seqlen",
                "cu_seqlens",
                "cu_seqlens_padded",
                "zigzag_cp_min_chunk_size",
            ]
            if is_dynamic_cp:
                metadata_keys.append("local_cp_size")
            new_data_iterator = []
            for vp_stage in range(vpp_size):
                if vpp_needs_data is not None and vpp_needs_data[vp_stage]:
                    samples = [dict(sample) for sample in new_samples]
                else:
                    # Keep dictionaries independent: CP batch preparation mutates
                    # sequence-valued entries in-place.
                    samples = [
                        {key: sample[key] for key in metadata_keys if key in sample}
                        for sample in new_samples
                    ]
                new_data_iterator.append(RerunDataIterator(iter(samples)))
        else:
            new_data_iterator = [None for _ in range(vpp_size)]
    else:
        new_data_iterator = RerunDataIterator(iter(new_samples)) if tp_group.rank() == 0 else None

    return new_data_iterator


def reroute_samples_to_dcp_ranks(
    batch,
    global_ids_this_rank,
    global_id_seqlens,
    sample_id_groups,
    offsets,
    dp_group,
    dp_cp_group,
    sample_keys=None,
):
    """
    Reroutes the sub-samples to the correct rank after scheduling.

    Each CP lane gathers the samples from its DP group, then keeps only the
    samples assigned to its DPxCP rank. Gathering within ``dp_group`` avoids
    collecting the identical input held by every CP sibling and avoids the
    fully connected P2P transport created by NCCL all-to-all.

    The gather is issued one data key at a time to bound temporary memory to
    one global field. Selected slices are cloned before the next key so the
    full gather buffer can be released.

    This is intentionally a text-only contract. Multimodal fields are rejected
    until their per-token, per-sample, or per-media routing layout is defined.
    """

    dcp_rank = dp_cp_group.rank()
    dp_rank = dp_group.rank()
    dp_size = dp_group.size()

    batch_keys = set(batch[0]) if batch else set(sample_keys or _REROUTE_KEY_ORDER)
    unsupported_keys = batch_keys - _REROUTE_KEY_SET
    assert not unsupported_keys, (
        "Dynamic CP reroute currently supports only the text sample schema; "
        f"cannot reroute unsupported sample keys {sorted(unsupported_keys)}. "
        "extend _REROUTE_KEY_ORDER and classify their element layout."
    )
    for sample_idx, sample in enumerate(batch[1:], start=1):
        sample_keys = set(sample)
        assert sample_keys == batch_keys, (
            f"Sample {sample_idx} keys {sorted(sample_keys)} do not match sample 0 keys "
            f"{sorted(batch_keys)}."
        )
    data_keys = [key for key in _REROUTE_KEY_ORDER if key in batch_keys]

    offset_values = [int(value) for value in offsets.tolist()]
    assert (
        len(offset_values) == dp_size + 1
    ), f"Expected {dp_size + 1} DP offsets, got {len(offset_values)}."
    local_ids = [int(gid) for gid in global_ids_this_rank.tolist()]
    expected_local_ids = list(range(offset_values[dp_rank], offset_values[dp_rank + 1]))
    assert (
        local_ids == expected_local_ids
    ), f"Local sample IDs {local_ids} do not match DP-rank range {expected_local_ids}."
    assert len(batch) == len(
        local_ids
    ), f"Local batch size {len(batch)} does not match sample-ID count {len(local_ids)}."

    recv_ids = sorted(
        {gid for sample_id_group in sample_id_groups for gid in sample_id_group[dcp_rank]}
    )
    recv_samples = {gid: {key: None for key in data_keys} for gid in recv_ids}
    seq_len_by_gid = dict(global_id_seqlens)

    def _build_layout(is_scalar):
        sample_numels = {
            gid: 1 if is_scalar else int(seq_len_by_gid[gid]) for gid in range(offset_values[-1])
        }
        rank_numels = [
            sum(sample_numels[gid] for gid in range(offset_values[rank], offset_values[rank + 1]))
            for rank in range(dp_size)
        ]
        max_rank_numel = max(rank_numels)

        sample_slices = {}
        for source_rank in range(dp_size):
            cursor = source_rank * max_rank_numel
            for gid in range(offset_values[source_rank], offset_values[source_rank + 1]):
                sample_numel = sample_numels[gid]
                sample_slices[gid] = (cursor, sample_numel)
                cursor += sample_numel

        return rank_numels, max_rank_numel, sample_slices

    layouts = {False: _build_layout(is_scalar=False), True: _build_layout(is_scalar=True)}

    for key in data_keys:
        rank_numels, max_rank_numel, sample_slices = layouts[key in _REROUTE_SCALAR_KEYS]

        scalars = (
            [sample[key].reshape(-1) for sample in batch] if key in _REROUTE_SCALAR_KEYS else None
        )
        if scalars and len({(s.dtype, s.device) for s in scalars}) == 1:
            # A rank holds every sample of its DP rank (the whole global batch when DP is 1), so
            # per-sample copies and int64 casts of these one-element fields grow with the batch:
            # concatenate them where they are, then move and cast them once.
            local_tensor = torch.cat(scalars).to(
                device=torch.cuda.current_device(), dtype=torch.int64, non_blocking=True
            )
        else:
            local_tensor = (
                torch.cat(
                    [
                        sample[key]
                        .to(
                            device=torch.cuda.current_device(),
                            non_blocking=True,
                            dtype=torch.int64 if key in _REROUTE_SCALAR_KEYS else sample[key].dtype,
                        )
                        .reshape(-1)
                        for sample in batch
                    ],
                    dim=0,
                )
                if batch
                else torch.empty(
                    0,
                    device=torch.cuda.current_device(),
                    dtype=torch.float32 if key == 'loss_mask' else torch.int64,
                )
            )
        assert (
            local_tensor.numel() == rank_numels[dp_rank]
        ), f"Packed {key} has {local_tensor.numel()} elements, expected {rank_numels[dp_rank]}."

        if local_tensor.numel() < max_rank_numel:
            gather_input = local_tensor.new_zeros(max_rank_numel)
            gather_input[: local_tensor.numel()].copy_(local_tensor)
        else:
            gather_input = local_tensor.contiguous()

        if dp_size == 1:
            gathered_tensor = gather_input
        else:
            gathered_tensor = local_tensor.new_empty(dp_size * max_rank_numel)
            torch.distributed.all_gather_into_tensor(gathered_tensor, gather_input, group=dp_group)

        for gid in recv_ids:
            start, sample_numel = sample_slices[gid]
            recv_samples[gid][key] = gathered_tensor[start : start + sample_numel].clone()

    return recv_samples


def build_packed_microbatches(
    samples_this_rank_with_id: Dict[int, Dict[str, torch.Tensor]],
    sample_id_groups: List[List[List[int]]],
    dcp_rank: int,
    dev: torch.device,
    is_dynamic_cp: bool = False,
    global_id_seqlens: Optional[List[Tuple[int, int]]] = None,
) -> List[Dict[str, torch.Tensor]]:
    """Build this rank's packed samples and attach its runtime CP size.

    When ``global_id_seqlens`` (a host mapping from global sample ID to its physical
    padded length) is given, each packed sample also carries the minimum zigzag
    half-chunk size, computed without a model-forward D2H copy; zero means the
    physical lengths do not admit one-hop certification.
    """
    num_micro_batches = len(sample_id_groups)
    seg_starts: List[int] = [0]
    original_lens_tensors = []
    padded_lens_tensors = []

    grouped_samples = [
        [
            samples_this_rank_with_id[sub_sample_id]
            for sub_sample_id in sample_id_groups[i][dcp_rank]
        ]
        for i in range(num_micro_batches)
    ]

    # Effective CP size per microbatch: the number of DPxCP ranks sharing this
    # rank's representative sample. Dynamic CP and the zigzag certificate need it.
    effective_cp_sizes: List[int] = []
    if is_dynamic_cp or global_id_seqlens is not None:
        for i in range(num_micro_batches):
            sample_ids_this_rank = sample_id_groups[i][dcp_rank]
            assert sample_ids_this_rank, "Packing must assign at least one sample to every rank"
            representative_id = sample_ids_this_rank[0]
            effective_cp_sizes.append(
                sum(representative_id in rank_ids for rank_ids in sample_id_groups[i])
            )
    local_cp_sizes = None
    if is_dynamic_cp:
        local_cp_sizes = torch.tensor(effective_cp_sizes, dtype=torch.int32, device=dev)

    padded_length_by_id = dict(global_id_seqlens) if global_id_seqlens is not None else None

    for i in range(num_micro_batches):
        samples = grouped_samples[i]
        seg_starts.append(seg_starts[-1] + len(samples))
        original_lens_tensors.extend([s["original_seq_len"].reshape(-1) for s in samples])
        padded_lens_tensors.extend([s["padded_seq_len"].reshape(-1) for s in samples])

    padded_lens_all_gpu = torch.cat(padded_lens_tensors, dim=0).to(dtype=torch.int32)
    original_lens_all_gpu = torch.cat(original_lens_tensors, dim=0).to(dtype=torch.int32)

    new_samples: List[Dict[str, torch.Tensor]] = []
    for i in range(num_micro_batches):
        samples = grouped_samples[i]
        lens_padded = padded_lens_all_gpu[seg_starts[i] : seg_starts[i + 1]]
        lens_original = original_lens_all_gpu[seg_starts[i] : seg_starts[i + 1]]
        local_cp_size = local_cp_sizes[i] if is_dynamic_cp else None
        zigzag_cp_min_chunk_size = None
        if padded_length_by_id is not None:
            divisor = 2 * effective_cp_sizes[i]
            padded_lengths_host = [
                padded_length_by_id[sample_id] for sample_id in sample_id_groups[i][dcp_rank]
            ]
            if any(length % divisor != 0 for length in padded_lengths_host):
                zigzag_cp_min_chunk_size = 0
            else:
                zigzag_cp_min_chunk_size = min(length // divisor for length in padded_lengths_host)
        new_sample = _pack_sequences(
            samples,
            lens_padded,
            lens_original,
            local_cp_size,
            dev,
            zigzag_cp_min_chunk_size=zigzag_cp_min_chunk_size,
        )
        new_samples.append(new_sample)

    return new_samples


def get_batch_and_global_seqlens(data_iterator, num_microbatches, dp_group):
    """
    Get the batch and global sequence lengths.
    Each DP rank loads the same number of sequences, so we need to gather the sequence
    lengths from all ranks then we can schedule the sequences into groups.
    Args:
        data_iterator: The data iterator.
        num_microbatches: The number of microbatches.
        dp_group: The data parallel group.

    Returns:
        batch (List[Dict[str, torch.Tensor]]): The sub-samples pulled from this rank's
            ``data_iterator`` over ``num_microbatches`` steps, flattened and unpacked
            (see :func:`_unpack_batch`). Every dict carries ``tokens`` / ``labels`` /
            ``loss_mask`` / ``position_ids`` plus the ``original_seq_len`` and
            ``padded_seq_len`` scalars used for scheduling.
        global_id_seqlens (List[Tuple[int, int]]): ``(global_id, padded_seq_len)`` for
            every sub-sample in the DP group, ordered by DP rank and then by local
            index. Identical on all ranks; this is the scheduler's input.
        global_ids_this_rank (torch.Tensor): int32 CUDA tensor holding the global IDs of
            the sub-samples loaded by this rank, i.e. ``batch[i]`` has global ID
            ``global_ids_this_rank[i]``.
        offsets (torch.Tensor): int32 CPU tensor of shape ``[dp_size + 1]`` with the
            exclusive prefix sum of the per-rank sub-sample counts, so DP rank ``r`` owns
            global IDs ``offsets[r]:offsets[r + 1]``. Used by
            :func:`reroute_samples_to_dcp_ranks` to map a global ID back to its source
            rank.
        seqlens_gathered (List[int]): Padded sequence length of every sub-sample in the
            DP group, indexed by global ID (``seqlens_gathered[gid]`` equals
            ``global_id_seqlens[gid][1]``). These lengths size the schedule; FLOPs
            accounting counts real tokens with :func:`get_global_real_seqlen_stats`.
    """

    batch_list = [next(data_iterator) for _ in range(num_microbatches)]

    batch = []
    for item in batch_list:
        if isinstance(item, dict):
            batch.append(item)
        elif isinstance(item, list):
            batch.extend(item)
        else:
            raise ValueError(f"Invalid item type: {type(item)}")

    # in sft_dataset.py, sequences are already packed before rescheduling,
    # so we need to unpack them here and repack after rescheduling.
    # This is only to adapt to the current megatron-lm sft_dataset.
    # If you implement your own dataset, just have __getitem__ return List[Dict]
    # and this step can be skipped.
    batch = _unpack_batch(batch)

    subsample_seqlens = (
        torch.cat([sample["padded_seq_len"] for sample in batch]) if batch else torch.empty(0)
    ).to(dtype=torch.int32, device=torch.cuda.current_device())

    global_id_seqlens, global_ids_this_rank, offsets, seqlens_gathered = (
        _get_global_seqlens_and_ids(subsample_seqlens, dp_group)
    )

    return batch, global_id_seqlens, global_ids_this_rank, offsets, seqlens_gathered


def get_global_real_seqlen_stats(batch, dp_group, dev) -> Tuple[float, float]:
    """Sum the real (unpadded) sub-sample lengths of the global batch and their squares.

    Args:
        batch: This DP rank's sub-samples as returned by :func:`get_batch_and_global_seqlens`.
        dp_group: The DP group whose padded lengths were gathered for scheduling.
        dev: Device for the reduction.

    Returns:
        ``(sum_i L_i, sum_i L_i**2)`` over the real lengths ``L_i`` of every sub-sample in
        ``dp_group``, as expected by ``num_floating_point_operations``.
    """
    seqlens = [sample["original_seq_len"].reshape(-1) for sample in batch]
    seqlens = (torch.cat(seqlens) if seqlens else torch.zeros(0)).to(
        device=dev, dtype=torch.float64
    )
    stats = torch.stack((seqlens.sum(), seqlens.square().sum()))
    if dp_group.size() > 1:
        torch.distributed.all_reduce(stats, group=dp_group)
    seqlen_sum, seqlen_squared_sum = stats.tolist()
    return seqlen_sum, seqlen_squared_sum


# =============================================================================
# Dynamic CP scheduling algorithms (used by DefaultDynamicCPScheduler)
# =============================================================================


def next_dynamic_cp_group_packing_aware(
    sample_seqlens: List[Tuple[int, int]],
    total_gpus: int,
    max_seq_len_per_rank: int,
    min_cp_size: int = 1,
    cp_group_sizes: Optional[Sequence[int]] = None,
    pad_sequences: bool = False,
) -> Tuple[List[List[int]], List[Tuple[int, int]], List[float], List[List[int]]]:
    """Form one DCP microbatch with packing-aware CP group selection.

    This differs from the legacy DCP scheduler in two ways:
    1. Short sequences may use a larger CP group than their minimum required
       CP size when that lowers the critical-path rank workload.
    2. Candidate placements are bounded by ``tall * max_seq_len_per_rank``,
       the per-rank workload upper bound for packing sequences no longer than
       the local tallest sequence in the microbatch.

    The scheduler keeps the legacy invariant that each returned microbatch has
    no empty DPxCP rank after the fill step. For non-power-of-two DPxCP layouts,
    it falls back to the full DPxCP group if power-of-two expansion cannot fill
    every rank.
    """
    valid_group_sizes: List[int] = get_valid_dynamic_context_parallel_group_sizes(total_gpus)
    if cp_group_sizes is None:
        cp_group_sizes = valid_group_sizes
    else:
        cp_group_sizes = sorted(set(cp_group_sizes))
        unsupported_group_sizes = set(cp_group_sizes) - set(valid_group_sizes)
        if unsupported_group_sizes:
            raise ValueError(
                f"Unsupported Dynamic CP group sizes {sorted(unsupported_group_sizes)} for "
                f"DPxCP size {total_gpus}; expected a subset of {valid_group_sizes}"
            )
    if min_cp_size not in cp_group_sizes:
        raise ValueError(
            f"min_cp_size={min_cp_size} is not available; configured Dynamic CP group "
            f"sizes are {list(cp_group_sizes)}"
        )
    enabled_cp_sizes = tuple(size for size in cp_group_sizes if size >= min_cp_size)

    if not sample_seqlens:
        return (
            [[] for _ in range(total_gpus)],
            [],
            [0.0 for _ in range(total_gpus)],
            [[] for _ in range(total_gpus)],
        )

    def cp_min_fn(seq_len: int) -> int:
        for size in enabled_cp_sizes:
            if per_rank_length(seq_len, size) <= max_seq_len_per_rank:
                return size
        raise ValueError(
            f"Sequence length {seq_len}, including CP padding, exceeds the capacity of "
            f"configured CP groups {enabled_cp_sizes} at {max_seq_len_per_rank} tokens per rank"
        )

    def per_rank_length(seq_len: int, cp_size: int) -> float:
        return get_packed_sequence_length(seq_len, cp_size, pad_sequences) / cp_size

    def workload(seq_len: int, cp_size: int) -> float:
        return (seq_len * seq_len) / cp_size

    sample_seqlens = sorted(sample_seqlens, key=lambda x: x[1], reverse=True)
    local_tall = sample_seqlens[0][1]
    cap = float(local_tall) * float(max_seq_len_per_rank) * (1.0 + _DYNAMIC_CP_WORKLOAD_CAP_DELTA)

    micro_batches: List[List[int]] = [[] for _ in range(total_gpus)]
    exec_times: List[float] = [0.0 for _ in range(total_gpus)]
    sample_ids_per_gpu: List[List[int]] = [[] for _ in range(total_gpus)]
    packing_sequence_len: Dict[int, float] = {}

    gpu_group_id: List[Optional[int]] = [None] * total_gpus
    group_members: Dict[int, List[int]] = {}
    group_size: Dict[int, int] = {}
    next_gid = 0

    sample_id, seq_len = sample_seqlens[0]
    cp_size = cp_min_fn(seq_len)
    assert cp_size <= total_gpus, (
        f"Sequence length {seq_len} requires CP size {cp_size}, "
        f"but only {total_gpus} DPxCP ranks are available."
    )
    group_id = next_gid
    next_gid += 1
    members = list(range(cp_size))
    group_members[group_id] = members
    group_size[group_id] = cp_size
    packing_sequence_len[group_id] = per_rank_length(seq_len, cp_size)
    per_gpu_cost = workload(seq_len, cp_size)
    for rank in members:
        gpu_group_id[rank] = group_id
        micro_batches[rank].append(seq_len)
        exec_times[rank] += per_gpu_cost
        sample_ids_per_gpu[rank].append(sample_id)

    leftovers: List[Tuple[int, int]] = []
    # Exact early exit. A sample is placed either by adding it to a group it still fits in
    # or by forming a new group on free ranks. Samples are sorted longest first, so once no
    # rank is free and the shortest sample fits no group, no later sample can be placed and
    # the rest become leftovers in order, as the full scan would make them. The state only
    # changes on a placement, so the check only reruns after one. A sample's per-rank cost
    # is its (CP-padded) length over the group size, never below seq_len / size, so the
    # unpadded check stays exact with pad_sequences. Non-positive lengths keep the full scan.
    shortest_seq_len = sample_seqlens[-1][1]
    placed = True
    for index in range(1, len(sample_seqlens)):
        if (
            placed
            and shortest_seq_len > 0
            and None not in gpu_group_id
            and all(
                packing_sequence_len[group_id] + shortest_seq_len / size > max_seq_len_per_rank
                for group_id, size in group_size.items()
            )
        ):
            leftovers.extend((sample_id, seq_len) for sample_id, seq_len in sample_seqlens[index:])
            break
        placed = False

        sample_id, seq_len = sample_seqlens[index]
        min_needed = cp_min_fn(seq_len)
        best = None

        for cp_size in enabled_cp_sizes:
            if cp_size < min_needed or per_rank_length(seq_len, cp_size) > max_seq_len_per_rank:
                continue
            per_gpu_cost = workload(seq_len, cp_size)

            for group_id, size in list(group_size.items()):
                if size != cp_size:
                    continue
                if (
                    packing_sequence_len.get(group_id, 0) + per_rank_length(seq_len, cp_size)
                    > max_seq_len_per_rank
                ):
                    continue
                members = group_members[group_id]
                member_set = set(members)
                projected_max = max(
                    time + per_gpu_cost if rank in member_set else time
                    for rank, time in enumerate(exec_times)
                )
                if projected_max <= cap and (best is None or projected_max < best[0]):
                    best = (projected_max, cp_size, "add", group_id, None)

            free_ranks = [
                rank
                for rank, assigned_group_id in enumerate(gpu_group_id)
                if assigned_group_id is None
            ]
            if len(free_ranks) >= cp_size:
                chosen_members = sorted(free_ranks, key=lambda rank: exec_times[rank])[:cp_size]
                chosen_set = set(chosen_members)
                projected_max = max(
                    time + per_gpu_cost if rank in chosen_set else time
                    for rank, time in enumerate(exec_times)
                )
                if projected_max <= cap and (best is None or projected_max < best[0]):
                    best = (projected_max, cp_size, "new", None, chosen_members)

        if best is None:
            leftovers.append((sample_id, seq_len))
            continue

        placed = True
        _, selected_cp_size, action, group_id, chosen_members = best
        per_gpu_cost = workload(seq_len, selected_cp_size)
        if action == "add":
            members = group_members[group_id]
            packing_sequence_len[group_id] += per_rank_length(seq_len, selected_cp_size)
            for rank in members:
                micro_batches[rank].append(seq_len)
                exec_times[rank] += per_gpu_cost
                sample_ids_per_gpu[rank].append(sample_id)
        else:
            group_id = next_gid
            next_gid += 1
            group_members[group_id] = chosen_members
            group_size[group_id] = selected_cp_size
            packing_sequence_len[group_id] = per_rank_length(seq_len, selected_cp_size)
            for rank in chosen_members:
                gpu_group_id[rank] = group_id
                micro_batches[rank].append(seq_len)
                exec_times[rank] += per_gpu_cost
                sample_ids_per_gpu[rank].append(sample_id)

    def fill_empty_gpus_once() -> bool:
        nonlocal micro_batches, exec_times, sample_ids_per_gpu

        empty_ranks = [rank for rank, micro_batch in enumerate(micro_batches) if not micro_batch]
        if not empty_ranks:
            return False
        assert all(
            not micro_batches[rank] for rank in range(empty_ranks[0], total_gpus)
        ), "fill_empty_gpus_once assumes empty ranks are contiguous at the tail"

        existing_group_sizes = set(group_size.values())
        if not existing_group_sizes:
            return False
        min_group_size = min(existing_group_sizes)
        current_group_index = enabled_cp_sizes.index(min_group_size)
        if current_group_index + 1 >= len(enabled_cp_sizes):
            return False
        next_group_size = enabled_cp_sizes[current_group_index + 1]

        for group_id, size in list(group_size.items()):
            if size != min_group_size:
                continue

            members = group_members[group_id]
            if (
                sum(
                    per_rank_length(length, next_group_size) for length in micro_batches[members[0]]
                )
                > max_seq_len_per_rank
            ):
                continue
            needed_count = next_group_size - min_group_size
            group_start_rank = members[0]
            group_end_rank = members[-1]
            empty_rank = empty_ranks[0]
            if group_end_rank + 1 > empty_rank or group_end_rank + needed_count >= total_gpus:
                continue

            work_to_push = micro_batches[group_end_rank + 1 : empty_rank]
            exec_times_to_push = exec_times[group_end_rank + 1 : empty_rank]
            sample_ids_to_push = sample_ids_per_gpu[group_end_rank + 1 : empty_rank]
            # Expanding across a gap shifts every intervening group to the
            # right. A sparse configured size family (for example
            # 1, 2, 14) can otherwise choose an expansion that fits by itself
            # but pushes an existing group past the end of the DPxCP domain.
            if group_end_rank + needed_count + len(work_to_push) >= total_gpus:
                continue

            new_micro_batches: List[List[int]] = [[] for _ in range(total_gpus)]
            new_exec_times: List[float] = [0.0 for _ in range(total_gpus)]
            new_sample_ids_per_gpu: List[List[int]] = [[] for _ in range(total_gpus)]

            for rank in range(group_start_rank):
                new_micro_batches[rank] = micro_batches[rank]
                new_exec_times[rank] = exec_times[rank]
                new_sample_ids_per_gpu[rank] = sample_ids_per_gpu[rank]

            for rank in range(group_start_rank, group_end_rank + needed_count + 1):
                new_micro_batches[rank] = list(micro_batches[group_end_rank])
                new_exec_times[rank] = sum(
                    workload(length, next_group_size) for length in micro_batches[group_end_rank]
                )
                new_sample_ids_per_gpu[rank] = list(sample_ids_per_gpu[group_end_rank])

            for idx, work in enumerate(work_to_push):
                target_rank = group_end_rank + needed_count + 1 + idx
                new_micro_batches[target_rank] = work
                new_exec_times[target_rank] = exec_times_to_push[idx]
                new_sample_ids_per_gpu[target_rank] = sample_ids_to_push[idx]

            group_size[group_id] = next_group_size
            group_members[group_id] = list(
                range(group_start_rank, group_end_rank + needed_count + 1)
            )
            for other_group_id in list(group_size.keys()):
                if other_group_id == group_id:
                    continue
                if min(group_members[other_group_id]) > group_end_rank:
                    group_members[other_group_id] = [
                        rank + needed_count for rank in group_members[other_group_id]
                    ]

            micro_batches = new_micro_batches
            exec_times = new_exec_times
            sample_ids_per_gpu = new_sample_ids_per_gpu
            return True

        return False

    def fill_with_full_dpxcp_group() -> None:
        nonlocal micro_batches, exec_times, sample_ids_per_gpu, leftovers

        if total_gpus not in enabled_cp_sizes:
            raise ValueError(
                "Cannot fill DPxCP ranks with configured Dynamic CP group sizes "
                f"{enabled_cp_sizes}; full-domain group {total_gpus} is unavailable"
            )

        selected: List[Tuple[int, int]] = []
        next_leftovers: List[Tuple[int, int]] = []
        packed_sequence_len = 0.0

        for sample_id, seq_len in sample_seqlens:
            per_rank_len = per_rank_length(seq_len, total_gpus)
            if packed_sequence_len + per_rank_len <= max_seq_len_per_rank:
                selected.append((sample_id, seq_len))
                packed_sequence_len += per_rank_len
            else:
                next_leftovers.append((sample_id, seq_len))

        assert selected, (
            "At least one sequence should fit in the full DPxCP group; "
            "try to increase 'max-seqlen-per-dp-cp-rank'."
        )

        selected_ids = [sample_id for sample_id, _ in selected]
        selected_lens = [seq_len for _, seq_len in selected]
        per_rank_work = sum(workload(seq_len, total_gpus) for _, seq_len in selected)

        micro_batches = [list(selected_lens) for _ in range(total_gpus)]
        exec_times = [per_rank_work for _ in range(total_gpus)]
        sample_ids_per_gpu = [list(selected_ids) for _ in range(total_gpus)]
        leftovers = next_leftovers

    while any(not micro_batch for micro_batch in micro_batches):
        if not fill_empty_gpus_once():
            fill_with_full_dpxcp_group()
            break

    return micro_batches, leftovers, exec_times, sample_ids_per_gpu


def align_sample_id_groups(
    sample_id_groups: List,
    microbatch_group_size_per_vp_stage: int,
    *,
    cp_group_sizes: Optional[Sequence[int]] = None,
    sample_lengths: Optional[Dict[int, int]] = None,
    max_seq_len_per_rank: Optional[int] = None,
    pad_sequences: bool = False,
) -> List:
    """Split microbatches for VPP without dropping samples or inventing CP groups.

    Expand only through the configured group family, falling back to the full
    DPxCP group if smaller groups cannot fill a non-power-of-two domain. A full
    domain group can itself be split when it contains multiple packed samples.
    Every loop either adds a microbatch/rank or terminates with an explicit error.
    """
    multiple = int(microbatch_group_size_per_vp_stage)
    if multiple < 1:
        raise ValueError("microbatch_group_size_per_vp_stage must be positive")
    if not sample_id_groups:
        return sample_id_groups
    total_ranks = len(sample_id_groups[0])
    valid_sizes = tuple(
        sorted(cp_group_sizes or get_valid_dynamic_context_parallel_group_sizes(total_ranks))
    )

    def fits(ids, size):
        if sample_lengths is None or max_seq_len_per_rank is None:
            return True
        return (
            sum(get_packed_sequence_length(sample_lengths[sid], size, pad_sequences) for sid in ids)
            <= size * max_seq_len_per_rank
        )

    def fill(groups):
        groups = list(groups)
        assigned = sum(size for _, size in groups)
        while assigned < total_ranks:
            # Expanding the smallest group first preserves power-of-two alignment.
            groups.sort(key=lambda group: group[1], reverse=True)
            for i in range(len(groups) - 1, -1, -1):
                ids, size = groups[i]
                larger_sizes = [candidate for candidate in valid_sizes if candidate > size]
                if not larger_sizes:
                    continue
                next_size = larger_sizes[0]
                if next_size - size <= total_ranks - assigned and fits(ids, next_size):
                    groups[i] = (ids, next_size)
                    assigned += next_size - size
                    break
            else:
                # E.g. two CP2 groups and two empty ranks in a DPxCP=6 domain.
                # CP4 does not exist there, so merge into the supported full group.
                ids = [sid for group_ids, _ in groups for sid in group_ids]
                if total_ranks not in valid_sizes or not fits(ids, total_ranks):
                    return None
                groups = [(ids, total_ranks)]
                assigned = total_ranks
        groups.sort(key=lambda group: group[1], reverse=True)
        return [list(ids) for ids, size in groups for _ in range(size)]

    def split_group(microbatch):
        groups = []
        rank = 0
        while rank < total_ranks:
            ids = microbatch[rank]
            if not ids:
                raise ValueError("VPP alignment requires nonempty input ranks")
            end = rank + 1
            while end < total_ranks and microbatch[end] == ids:
                end += 1
            groups.append((ids, end - rank))
            rank = end

        if len(groups) == 1:
            ids, size = groups[0]
            if len(ids) < 2:
                return None, None
            mid = len(ids) // 2
            return fill([(ids[:mid], size)]), fill([(ids[mid:], size)])

        # Prefer balanced rank counts, but try other boundaries if padding
        # prevents a particular pair of expanded batches from fitting.
        cuts = sorted(
            range(1, len(groups)),
            key=lambda cut: abs(2 * sum(size for _, size in groups[:cut]) - total_ranks),
        )
        for cut in cuts:
            left, right = fill(groups[:cut]), fill(groups[cut:])
            if left is not None and right is not None:
                return left, right
        return None, None

    remainder = (-len(sample_id_groups)) % multiple
    for _ in range(remainder):
        for i in range(len(sample_id_groups) - 1, -1, -1):
            left, right = split_group(sample_id_groups[i])
            if left is not None and right is not None:
                sample_id_groups[i] = left
                sample_id_groups.append(right)
                break
        else:
            raise ValueError(
                "Cannot align packed microbatches for VPP: no microbatch can be split "
                "within the configured CP groups and padded capacity. Increase the "
                "number of input samples or reduce microbatch_group_size_per_vp_stage."
            )
    return sample_id_groups


def dcp_gpus_needed(seq_len: int, max_seq_len_per_rank: int, min_cp_size: int = 1) -> int:
    """Number of GPUs needed, rounded up to the next power of 2, lower-bounded by min_cp_size."""
    raw = max(1, 2 ** ceil(log2(seq_len / max_seq_len_per_rank)))
    return max(min_cp_size, raw)
