# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
"""Multimodal Sequence Parallel (SP) and Context Parallel (CP) functionality."""

import logging
import math

import torch

from megatron.core._rank_utils import log_single_rank
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.parallel_state import (
    get_context_parallel_group,
    get_context_parallel_rank,
    get_context_parallel_world_size,
)
from megatron.core.process_groups_config import warn_global_process_group_fallback
from megatron.core.utils import get_pg_rank, get_pg_size

logger = logging.getLogger(__name__)


def get_padding(
    seq_len,
    cp_size,
    tp_size,
    has_sp,
    decoder_tp_comm_overlap=False,
    decoder_seq_len=None,
    fp8_enabled=False,
    fp8_recipe=None,
):
    """Calculate padding needed for SP, CP, TP comm overlap, and FP8.

    Args:
        seq_len (int): Model sequence length.
        cp_size (int): Context parallel size.
        tp_size (int): Tensor parallel size.
        has_sp (bool): Model uses sequence parallelism.
        decoder_tp_comm_overlap (bool): Decoder (LLM) uses tensor parallel communication overlap.
        decoder_seq_len (int): Decoder (LLM) maximum sequence length.
        fp8_enabled (bool): FP8 is enabled.
        fp8_recipe (str): FP8 recipe. Affects required padding.

    Returns:
        padding (int): Padding needed given model configuration.
    """

    padding = 0
    # TP Comm overlap is performed with combined text+image embeddings.
    if has_sp and decoder_tp_comm_overlap:
        # If TP Comm Overlap is enabled for combined text+image embedding in LM backbone,
        # user needs to provide decoder_seq_len with any potential padding needed for SP+CP
        assert (
            decoder_seq_len is not None
        ), "Please provide decoder seq length when using TP comm overlap for LM backbone"
        padding = decoder_seq_len - seq_len
        return padding

    padding_factor = 1
    if has_sp and cp_size > 1:
        # Padding to multiple of tp_size * cp_size * 2 when using CP + SP.
        padding_factor = tp_size * cp_size * 2
    elif cp_size > 1:
        padding_factor = cp_size * 2
    elif has_sp:
        padding_factor = tp_size
    elif fp8_enabled:
        padding_factor = 32 if fp8_recipe == "mxfp8" else 16

    padding = int((seq_len + padding_factor - 1) // padding_factor * padding_factor) - seq_len

    return padding


def get_packed_seq_params(tokens, img_seq_len, padding_needed, cp_size, use_packed_sequence=False):
    """Get PackedSeqParams for CP.

    Args:
        tokens (torch.Tensor): [batch, seq_len] input tokens.
        img_seq_len (int): Image sequence length.
        padding_needed (int): Padding to add.
        cp_size (int): Context parallel size.
        use_packed_sequence (bool): Uses sequence packing.

    Returns:
        packed_seq_params (PackedSeqParams): Parameters to be sent to Transformer Engine.
    """
    batch_size = tokens.shape[0]
    # Calculate the valid token seq len that LM backbone should compute on
    combined_valid_seqlen = tokens.shape[1] + img_seq_len - padding_needed
    cu_seqlens = torch.arange(
        0,
        (batch_size + 1) * (combined_valid_seqlen),
        step=(combined_valid_seqlen),
        dtype=torch.int32,
        device=tokens.device,
    )
    # Calculate the total padded token seq len
    combined_padded_seqlen = tokens.shape[1] + img_seq_len
    cu_seqlens_padded = None
    qkv_format = 'sbhd'
    if cp_size > 1 and (padding_needed > 0 or use_packed_sequence):
        # Provide cu_seqlens_<q/kv>_padded for CP support
        cu_seqlens_padded = torch.arange(
            0,
            (batch_size + 1) * (combined_padded_seqlen),
            step=(combined_padded_seqlen),
            dtype=torch.int32,
            device=tokens.device,
        )
        # CP with padding mask type requires THD format
        qkv_format = 'thd'

    packed_seq_params = PackedSeqParams(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens_padded,
        cu_seqlens_kv_padded=cu_seqlens_padded,
        max_seqlen_q=combined_padded_seqlen,
        max_seqlen_kv=combined_padded_seqlen,
        qkv_format=qkv_format,
    )

    return packed_seq_params


def split_to_context_parallel_ranks(global_t, pad_value=0, cp_group=None):
    """Split the tensor global_t into context parallel world size parts.

    Args:
        global_t: [batch, ...]
        pad_value: Value to pad the last rank with.
        cp_group: The context parallel process group to split across. Omitting it is deprecated:
            the global context-parallel group is used and a FutureWarning is emitted.

    Returns:
        local_t: [samples_per_rank, ...]. samples_per_rank is the # of samples per CP rank.
        global_pad: Total padding to have equal samples_per_rank across context parallel ranks.
    """
    if cp_group is None:
        warn_global_process_group_fallback("split_to_context_parallel_ranks", "cp_group")
        cp_size = get_context_parallel_world_size()
        cp_rank = get_context_parallel_rank()
    else:
        cp_size = get_pg_size(cp_group)
        cp_rank = get_pg_rank(cp_group)

    samples_per_rank = (global_t.shape[0] + cp_size - 1) // cp_size
    local_t = global_t[cp_rank * samples_per_rank : (cp_rank + 1) * samples_per_rank]
    global_pad = samples_per_rank * cp_size - global_t.shape[0]

    if local_t.shape[0] < samples_per_rank:
        local_pad = samples_per_rank - local_t.shape[0]
        zeros = torch.full(
            (local_pad, *local_t.shape[1:]), pad_value, device=local_t.device, dtype=local_t.dtype
        )
        local_t = torch.cat([local_t, zeros], dim=0)

    return local_t, global_pad


def _gather_along_second_dim(local_t, cp_group=None):
    if cp_group is None:
        cp_group = get_context_parallel_group()
    cp_size = get_pg_size(cp_group)
    if cp_size == 1:
        return local_t

    tensor_list = [
        torch.empty(local_t.shape, device=local_t.device, dtype=local_t.dtype)
        for _ in range(cp_size)
    ]
    torch.distributed.all_gather(tensor_list, local_t, group=cp_group)
    return torch.cat(tensor_list, dim=1)


def _reduce_scatter_along_second_dim(global_t, cp_group=None):
    if cp_group is None:
        cp_group = get_context_parallel_group()
    cp_size = get_pg_size(cp_group)
    if cp_size == 1:
        return global_t

    assert global_t.shape[1] % cp_size == 0
    samples_per_rank = global_t.shape[1] // cp_size

    tensor_list = [
        global_t[:, cp_rank * samples_per_rank : (cp_rank + 1) * samples_per_rank]
        for cp_rank in range(cp_size)
    ]

    local_t = torch.zeros(
        global_t.shape[0],
        samples_per_rank,
        *global_t.shape[2:],
        device=global_t.device,
        dtype=global_t.dtype,
    )

    torch.distributed.reduce_scatter(local_t, tensor_list, group=cp_group)
    return local_t


class GatherFromContextParallelRanks(torch.autograd.Function):
    """Gather the input from context parallel ranks."""

    @staticmethod
    def symbolic(graph, input_, cp_group=None):
        """Symbolic forward used during ``torch.jit`` tracing."""
        return _gather_along_second_dim(input_, cp_group)

    @staticmethod
    def forward(ctx, input_, cp_group=None):
        """All-gather ``input_`` along its second dimension across CP ranks."""
        if cp_group is None:
            warn_global_process_group_fallback("GatherFromContextParallelRanks", "cp_group")
        ctx.cp_group = cp_group
        return _gather_along_second_dim(input_, cp_group)

    @staticmethod
    def backward(ctx, grad_output):
        """Reduce-scatter the gradient along the second dimension."""
        # One gradient per forward input; cp_group is not differentiable.
        return _reduce_scatter_along_second_dim(grad_output, ctx.cp_group), None


def gather_from_context_parallel_ranks(local_t, global_pad, cp_group=None):
    """Gather ``local_t`` across CP ranks, removing ``global_pad`` trailing pad tokens.

    Omitting ``cp_group`` is deprecated: the global context-parallel group is used and a
    FutureWarning is emitted.
    """
    global_t = GatherFromContextParallelRanks.apply(local_t, cp_group)
    if global_pad > 0:
        global_t = global_t[:, :-global_pad]
    return global_t


def gather_from_context_parallel_ranks_dynamic_res(local_t, num_padded_imgs=0, cp_group=None):
    """Gather dynamic-resolution tensors (variable seq per rank) from CP ranks.

    Omitting ``cp_group`` is deprecated: the global context-parallel group is used and a
    FutureWarning is emitted.
    """
    if cp_group is None:
        warn_global_process_group_fallback(
            "gather_from_context_parallel_ranks_dynamic_res", "cp_group"
        )
        cp_group = get_context_parallel_group()
    return gather_dynamic_res_vision_tensors((local_t,), num_padded_imgs, cp_group=cp_group)[0]


def gather_dynamic_res_vision_tensors(
    local_tensors: tuple[torch.Tensor, ...],
    num_padded_imgs: int = 0,
    *,
    cp_group: torch.distributed.ProcessGroup,
) -> tuple[torch.Tensor, ...]:
    """Share one shape exchange for same-device tensors gathered along dimension zero.

    Each nonempty tuple must describe the same sequence of tensors on every rank.
    Payloads retain their own dtypes and autograd paths. The trailing dummy ranks
    participate in the exchanges but are excluded from each result.
    """
    cp_size = get_pg_size(cp_group)
    local_shapes = torch.tensor(
        [dim for tensor in local_tensors for dim in tensor.shape],
        dtype=torch.int64,
        device=local_tensors[0].device,
    )
    all_shapes = local_shapes.new_empty((cp_size, local_shapes.numel()))
    torch.distributed.all_gather(list(all_shapes.unbind()), local_shapes, group=cp_group)
    # Materialize Python shape integers in one step before allocating receive buffers.
    rank_shapes = all_shapes.tolist()

    gathered = []
    offset = 0
    for tensor in local_tensors:
        end = offset + tensor.ndim
        outputs = [
            torch.empty(shape[offset:end], dtype=tensor.dtype, device=tensor.device)
            for shape in rank_shapes
        ]
        torch.distributed.nn.functional.all_to_all(outputs, [tensor] * cp_size, group=cp_group)
        if num_padded_imgs > 0:
            outputs = outputs[:-num_padded_imgs]
        gathered.append(torch.cat(outputs, dim=0))
        offset = end

    return tuple(gathered)


def _compute_tubelet_aware_split_points(num_frames, temporal_patch_size, cp_size, total_frames):
    """Compute frame-space split points that respect tubelet boundaries within videos.

    Returns ``cp_size + 1`` split points in **frame** indices (not tubelet indices),
    since callers slice per-frame ``cu_seqlens`` and ``imgs_sizes`` with these bounds.
    Splits land on either media boundaries or tubelet boundaries inside a media so
    that no rank receives a partial tubelet. The caller must first add enough dummy
    media to provide at least one indivisible image or tubelet per CP rank.
    """
    T = temporal_patch_size
    unit_lengths = []
    for nf in num_frames:
        num_tubelets = math.ceil(nf / T)
        if num_tubelets <= 1:
            unit_lengths.append(nf)
            continue
        for start in range(0, nf, T):
            unit_lengths.append(min(T, nf - start))

    derived_total_frames = sum(unit_lengths)
    if derived_total_frames != total_frames:
        total_frames = derived_total_frames

    if len(unit_lengths) < cp_size:
        raise ValueError(
            f"Expected at least {cp_size} image/tubelet units after padding, got "
            f"{len(unit_lengths)} for num_frames={num_frames} and "
            f"temporal_patch_size={temporal_patch_size}."
        )

    unit_boundaries = [0]
    for unit_length in unit_lengths:
        unit_boundaries.append(unit_boundaries[-1] + unit_length)

    split_points = [0]
    previous_unit_index = 0
    for rank in range(1, cp_size):
        remaining_ranks = cp_size - rank
        minimum_unit_index = previous_unit_index + 1
        maximum_unit_index = len(unit_lengths) - remaining_ranks
        target_split = rank * total_frames / cp_size

        best_unit_index = min(
            range(minimum_unit_index, maximum_unit_index + 1),
            key=lambda unit_index: abs(unit_boundaries[unit_index] - target_split),
        )
        split_points.append(unit_boundaries[best_unit_index])
        previous_unit_index = best_unit_index

    split_points.append(total_frames)
    return split_points


def _split_num_frames(num_frames, lb, ub):
    """Return per-media frame counts clipped to the frame range ``[lb, ub)``.

    ``lb`` and ``ub`` are frame indices (the same coordinate system used by
    :func:`_compute_tubelet_aware_split_points` and the per-frame ``seqlens``
    array in :func:`split_to_context_parallel_ranks_dynamic_res`). The returned
    list has one entry per media that contributes at least one frame to the
    range, with the value being the number of frames of that media in the
    range.
    """
    new_num_frames = []
    frame_idx = 0
    for nf in num_frames:
        media_start = frame_idx
        media_end = frame_idx + nf
        overlap_start = max(media_start, lb)
        overlap_end = min(media_end, ub)
        if overlap_start < overlap_end:
            new_num_frames.append(overlap_end - overlap_start)
        frame_idx = media_end
    return new_num_frames


def _partition_contiguous_weights(weights, num_parts):
    """Partition positive weights into non-empty contiguous parts.

    Return boundaries for a partition that minimizes the maximum part sum.
    """
    weights = [int(weight) for weight in weights]
    if num_parts <= 0:
        raise ValueError(f"num_parts must be positive, got {num_parts}")
    if len(weights) < num_parts:
        raise ValueError(f"cannot create {num_parts} non-empty parts from {len(weights)} weights")
    if any(weight <= 0 for weight in weights):
        raise ValueError(f"weights must be positive, got {weights}")

    def required_parts(max_part_sum):
        parts = 1
        part_sum = 0
        for weight in weights:
            if part_sum + weight > max_part_sum:
                parts += 1
                part_sum = weight
            else:
                part_sum += weight
        return parts

    lower = max(max(weights), math.ceil(sum(weights) / num_parts))
    upper = sum(weights)
    while lower < upper:
        candidate = (lower + upper) // 2
        if required_parts(candidate) <= num_parts:
            upper = candidate
        else:
            lower = candidate + 1

    boundaries = [len(weights)]
    end = len(weights)
    for part in range(num_parts - 1, 0, -1):
        start = end - 1
        part_sum = weights[start]
        while start > part and part_sum + weights[start - 1] <= lower:
            start -= 1
            part_sum += weights[start]
        boundaries.append(start)
        end = start
    boundaries.append(0)
    boundaries.reverse()
    return boundaries


def _build_vision_partition_units(seqlens, num_frames=None, temporal_patch_size=1):
    """Build frame boundaries and post-compression token weights for vision units."""
    frame_weights = seqlens.tolist() if hasattr(seqlens, "tolist") else list(seqlens)
    frame_weights = [int(weight) for weight in frame_weights]
    if num_frames is None or temporal_patch_size <= 1:
        unit_boundaries = list(range(len(frame_weights) + 1))
    else:
        num_frames_list = num_frames.tolist() if hasattr(num_frames, "tolist") else list(num_frames)
        unit_boundaries = [0]
        frame_offset = 0
        for media_num_frames in num_frames_list:
            media_num_frames = int(media_num_frames)
            step = 1 if media_num_frames == 1 else temporal_patch_size
            for unit_start in range(0, media_num_frames, step):
                unit_boundaries.append(frame_offset + min(unit_start + step, media_num_frames))
            frame_offset += media_num_frames
        if frame_offset != len(frame_weights):
            raise ValueError(
                f"sum(num_frames)={frame_offset} does not match "
                f"{len(frame_weights)} frame weights"
            )

    unit_weights = [
        frame_weights[unit_boundaries[index]] for index in range(len(unit_boundaries) - 1)
    ]
    return unit_boundaries, unit_weights


def _compute_token_balanced_split_points(seqlens, cp_size, num_frames=None, temporal_patch_size=1):
    """Compute contiguous frame boundaries balanced by post-compression token count."""
    unit_boundaries, unit_weights = _build_vision_partition_units(
        seqlens, num_frames=num_frames, temporal_patch_size=temporal_patch_size
    )
    unit_split_points = _partition_contiguous_weights(unit_weights, cp_size)
    return [unit_boundaries[index] for index in unit_split_points]


def _vision_cp_partition_loads(seqlens, split_points, num_frames=None, temporal_patch_size=1):
    """Return the vision-token load assigned to each CP partition."""
    unit_boundaries, unit_weights = _build_vision_partition_units(
        seqlens, num_frames=num_frames, temporal_patch_size=temporal_patch_size
    )
    boundary_to_unit = {
        frame_boundary: unit_index for unit_index, frame_boundary in enumerate(unit_boundaries)
    }
    return [
        sum(
            unit_weights[
                boundary_to_unit[split_points[index]] : boundary_to_unit[split_points[index + 1]]
            ]
        )
        for index in range(len(split_points) - 1)
    ]


def split_to_context_parallel_ranks_dynamic_res(
    global_t,
    global_imgs_sizes,
    global_packed_seq_params,
    *,
    cp_group=None,
    patch_dim,
    dummy_image_size=None,
    fp8_enabled=False,
    fp8_recipe=None,
    num_frames=None,
    temporal_patch_size=1,
    balance_by_tokens=False,
    profile_partition=False,
):
    """Split patched vision input across CP ranks.

    ``global_packed_seq_params`` provides per-image seqlens; the split respects them
    so each rank owns an integer number of images. When ``temporal_patch_size > 1``,
    splits also respect tubelet boundaries and ``num_frames`` is required.

    Args:
        global_t: ``[1, total_patches, C * patch_dim * patch_dim]`` patched tokens
            (pre-embedder). The last dim must equal ``3 * patch_dim * patch_dim``.
        global_imgs_sizes: ``[num_imgs, 2]`` per-image (H, W) in pixels.
        global_packed_seq_params: ``PackedSeqParams`` with per-image ``cu_seqlens_q``.
        patch_dim: Patch size of the vision backbone (e.g. 14 for SigLIP, 16 for
            many ViTs). Required because dummy padding tensors are sized in patch
            units and the default would silently mismatch some backbones.
        dummy_image_size: Side length in pixels for dummy images used to prevent
            empty CP shards, which the current vision path does not support.
            Their outputs are discarded during gathering. Defaults to one patch;
            use a larger grid when required by downstream compression, such as
            2x2 patches for pixel shuffle or a native spatial merger.
        fp8_enabled: If True, pad each rank's local sequence to the FP8 multiple
            (16 by default; 32 for ``mxfp8``).
        fp8_recipe: Forwarded to :func:`get_padding` so the FP8 padding multiple
            matches the active recipe.
        num_frames: Per-media frame count, required when ``temporal_patch_size > 1``.
        temporal_patch_size: Tubelet size for temporal compression.
        balance_by_tokens: Balance contiguous shards by post-compression vision tokens.
        profile_partition: Log the selected per-rank token loads from CP=0.
            The caller selects which TP ranks enable profiling.

    Returns:
        (local_t, local_imgs_sizes, local_packed_seq_params, has_padding,
         num_padded_ranks, local_num_frames)
    """
    if cp_group is None:
        warn_global_process_group_fallback(
            "split_to_context_parallel_ranks_dynamic_res", "cp_group"
        )
        cp_size = get_context_parallel_world_size()
        cp_rank = get_context_parallel_rank()
    else:
        cp_size = get_pg_size(cp_group)
        cp_rank = get_pg_rank(cp_group)

    use_tubelet_aware_split = temporal_patch_size > 1
    if use_tubelet_aware_split:
        assert num_frames is not None, (
            f"num_frames must be provided when using temporal compression "
            f"(temporal_patch_size={temporal_patch_size})"
        )
        num_frames_list = num_frames.tolist() if hasattr(num_frames, "tolist") else list(num_frames)

    cu_seqlens = global_packed_seq_params.cu_seqlens_q

    # Pad otherwise-empty CP shards because the current vision path assumes
    # at least one image/tubelet (e.g. RADIO concatenates per-image tensors).
    # Dummy inputs keep those ranks on the normal encoder/projector path;
    # their outputs are discarded during the CP gather.
    # This is separate from FP8 alignment padding.
    num_imgs = len(global_imgs_sizes)
    if use_tubelet_aware_split:
        T = temporal_patch_size
        total_tubelets = sum(math.ceil(nf / T) for nf in num_frames_list)
        num_padded_imgs = max(0, cp_size - total_tubelets)
    else:
        num_padded_imgs = max(0, cp_size - num_imgs)

    # This function operates on pre-embedder patches, so the hidden dim is
    # exactly ``3 * patch_dim * patch_dim``. Both the dummy padding image and
    # the FP8 right-pad tensor below assume this layout.
    expected_hidden = 3 * patch_dim * patch_dim
    assert int(global_t.shape[2]) == expected_hidden, (
        f"split_to_context_parallel_ranks_dynamic_res expects pre-embedder patches "
        f"with hidden dim 3*patch_dim*patch_dim={expected_hidden}, got "
        f"{int(global_t.shape[2])} (patch_dim={patch_dim})."
    )

    # Dummy images must form a valid patch grid for downstream processing.
    # One patch suffices by default; pixel shuffle and native spatial mergers
    # each require a 2x2 grid, so the caller increases dummy_image_size accordingly.
    if dummy_image_size is None:
        dummy_image_size = patch_dim
    dummy_image_size = int(dummy_image_size)
    if dummy_image_size <= 0 or dummy_image_size % patch_dim != 0:
        raise ValueError(
            f"dummy_image_size must be a positive multiple of patch_dim={patch_dim}, "
            f"got {dummy_image_size}."
        )
    dummy_patches_per_side = dummy_image_size // patch_dim
    dummy_img_size = torch.tensor(
        [[dummy_image_size, dummy_image_size]],
        device=global_imgs_sizes.device,
        dtype=global_imgs_sizes.dtype,
    )
    hidden_dim = expected_hidden
    dummy_seqlen = dummy_patches_per_side * dummy_patches_per_side
    dummy_img = torch.zeros(
        [1, dummy_seqlen, hidden_dim], device=global_t.device, dtype=global_t.dtype
    )

    def _add_dummies(n, global_t, global_imgs_sizes, cu_seqlens, num_frames_list):
        seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
        for _ in range(n):
            global_imgs_sizes = torch.cat([global_imgs_sizes, dummy_img_size], dim=0)
            global_t = torch.cat([global_t, dummy_img], dim=1)
            seqlens = torch.cat(
                [seqlens, torch.tensor([dummy_seqlen], device=seqlens.device, dtype=seqlens.dtype)]
            )
        if use_tubelet_aware_split:
            num_frames_list = num_frames_list + [1] * n
        cu_seqlens = torch.cat(
            [
                torch.tensor([0], device=cu_seqlens.device, dtype=cu_seqlens.dtype),
                torch.cumsum(seqlens, dim=0),
            ]
        )
        return global_t, global_imgs_sizes, cu_seqlens, num_frames_list

    if num_padded_imgs > 0:
        global_t, global_imgs_sizes, cu_seqlens, num_frames_list = _add_dummies(
            num_padded_imgs,
            global_t,
            global_imgs_sizes,
            cu_seqlens,
            num_frames_list if use_tubelet_aware_split else None,
        )

    seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
    total_frames = len(global_imgs_sizes)
    num_padded_ranks = num_padded_imgs

    if use_tubelet_aware_split:
        # Balance vision-token counts across contiguous shards without splitting
        # tubelets, whose frames must stay together for temporal compression.
        if balance_by_tokens:
            split_points = _compute_token_balanced_split_points(
                seqlens,
                cp_size,
                num_frames=num_frames_list,
                temporal_patch_size=temporal_patch_size,
            )
        else:
            for _retry in range(cp_size):
                total_frames = len(global_imgs_sizes)
                split_points = _compute_tubelet_aware_split_points(
                    num_frames_list, temporal_patch_size, cp_size, total_frames
                )
                num_empty = sum(
                    1 for rank in range(cp_size) if split_points[rank] == split_points[rank + 1]
                )
                if num_empty == 0:
                    break
                global_t, global_imgs_sizes, cu_seqlens, num_frames_list = _add_dummies(
                    num_empty, global_t, global_imgs_sizes, cu_seqlens, num_frames_list
                )
                num_padded_imgs += num_empty
                seqlens = cu_seqlens[1:] - cu_seqlens[:-1]

        original_total_frames = total_frames - num_padded_imgs
        if num_padded_imgs > 0 and original_total_frames not in split_points:
            for k in range(cp_size):
                if split_points[k] < original_total_frames < split_points[k + 1]:
                    split_points[k + 1] = original_total_frames
                    break

        num_padded_ranks = 0
        if num_padded_imgs > 0:
            for i in range(cp_size - 1, -1, -1):
                if split_points[i] >= original_total_frames:
                    num_padded_ranks += 1
                else:
                    break

        lb = split_points[cp_rank]
        ub = split_points[cp_rank + 1]
        local_num_frames = _split_num_frames(num_frames_list, lb, ub)
    else:
        # Balance by vision-token count rather than image count because
        # different image resolutions produce different numbers of tokens.
        if balance_by_tokens:
            split_points = _compute_token_balanced_split_points(seqlens, cp_size)
            lb = split_points[cp_rank]
            ub = split_points[cp_rank + 1]
        else:
            seq_per_rank = total_frames // cp_size
            lb = cp_rank * seq_per_rank
            # The last rank absorbs the remainder so the union of [lb, ub) ranges
            # exactly covers the [0, total_frames) image set.
            ub = (cp_rank + 1) * seq_per_rank if cp_rank < cp_size - 1 else total_frames
            split_points = [rank * seq_per_rank for rank in range(cp_size)] + [total_frames]
        local_num_frames = None

    if profile_partition and cp_rank == 0:
        partition_loads = _vision_cp_partition_loads(
            seqlens,
            split_points,
            num_frames=num_frames_list if use_tubelet_aware_split else None,
            temporal_patch_size=temporal_patch_size,
        )
        mean_load = sum(partition_loads) / len(partition_loads)
        # Preserve diagnostics for each selected DP replica, not just global rank 0.
        global_rank = torch.distributed.get_rank()
        log_single_rank(
            logger,
            logging.INFO,
            "VISION_CP_PARTITION_PROFILE "
            f"mode={'token_balanced' if balance_by_tokens else 'legacy'} "
            f"global_rank={global_rank} "
            f"min_tokens={min(partition_loads)} "
            f"max_tokens={max(partition_loads)} "
            f"mean_tokens={mean_load:.3f} "
            f"max_over_mean={max(partition_loads) / mean_load:.6f} "
            f"loads={','.join(str(load) for load in partition_loads)}",
            rank=global_rank,
        )

    seqlens_local = torch.cat([torch.tensor([0], device=seqlens.device), seqlens[lb:ub]])
    cu_seqlens_local = torch.cumsum(seqlens_local, dim=0).to(torch.int32)

    final_seqlen = cu_seqlens_local[-1]

    pad_img = None
    if fp8_enabled:
        padding_needed = get_padding(
            final_seqlen, 1, 1, False, fp8_enabled=True, fp8_recipe=fp8_recipe
        )
        if padding_needed > 0:
            pad_img = torch.zeros(
                [1, padding_needed, patch_dim * patch_dim * 3],
                device=global_t.device,
                dtype=global_t.dtype,
            )
            cu_seqlens_local = torch.cat(
                [
                    cu_seqlens_local,
                    torch.tensor(
                        [final_seqlen + padding_needed],
                        device=cu_seqlens_local.device,
                        dtype=cu_seqlens_local.dtype,
                    ),
                ]
            )

    has_padding = pad_img is not None

    local_packed_seq_params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens_local,
        cu_seqlens_kv=cu_seqlens_local,
        cu_seqlens_q_padded=None,
        cu_seqlens_kv_padded=None,
    )
    max_seqlen_local = max(seqlens_local).to(torch.int32)
    local_packed_seq_params.max_seqlen_q = max_seqlen_local
    local_packed_seq_params.max_seqlen_kv = max_seqlen_local

    local_imgs_sizes = global_imgs_sizes[lb:ub]
    if has_padding:
        local_imgs_sizes = torch.cat(
            [
                local_imgs_sizes,
                torch.tensor(
                    [[patch_dim, patch_dim * padding_needed]],
                    device=local_imgs_sizes.device,
                    dtype=local_imgs_sizes.dtype,
                ),
            ]
        )

    offset = torch.cumsum(seqlens[:lb], dim=0)[-1] if lb > 0 else 0

    if not has_padding:
        local_t = global_t[:, offset + cu_seqlens_local[0] : offset + cu_seqlens_local[-1]]
    else:
        local_t = torch.cat(
            [global_t[:, offset + cu_seqlens_local[0] : offset + cu_seqlens_local[-2]], pad_img],
            dim=1,
        )

    if local_num_frames is not None:
        local_num_frames = torch.tensor(
            local_num_frames, dtype=torch.int32, device=global_imgs_sizes.device
        )

    assert lb < ub and local_imgs_sizes.numel() > 0, (
        "Context-parallel split produced an empty local vision shard: "
        f"cp_rank={cp_rank}, cp_size={cp_size}, "
        f"frame_index_range=[{lb}, {ub}) (start inclusive, end exclusive), "
        f"num_padded_imgs={num_padded_imgs}, split_points={split_points}, "
        f"temporal_patch_size={temporal_patch_size}"
    )

    return (
        local_t,
        local_imgs_sizes,
        local_packed_seq_params,
        has_padding,
        num_padded_ranks,
        local_num_frames,
    )
