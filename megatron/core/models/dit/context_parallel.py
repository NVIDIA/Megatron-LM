# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Partition DiT packed documents for native Transformer Engine context parallelism."""

from dataclasses import replace

import torch


def shard_dit_batch(batch, cp_size, cp_rank):
    """Select this rank's two symmetric chunks from every padded document.

    The native sampler supplies identical samples to ranks in the same CP group.
    Flow noise is generated before this operation, so partitioning cannot change
    a token's input or target. Only the short text-refiner stream stays replicated.
    Real and padded cumulative lengths describe the global sequence to TE; local
    modality indices refer to this rank's padded main-transformer stream.
    """
    if type(cp_size) is not int or cp_size < 1:
        raise ValueError("Context parallel size must be a positive integer")
    if type(cp_rank) is not int or not 0 <= cp_rank < cp_size:
        raise ValueError("Context parallel rank must be in [0, cp_size)")
    if batch.context_parallel_size != 1 or batch.cu_seqlens_padded is not None:
        raise ValueError("DiT batches must be partitioned for context parallelism only once")
    if cp_size == 1:
        return batch
    if batch.position_ids.device.type != "cpu" or batch.cu_seqlens.device.type != "cpu":
        raise ValueError("Partition DiT batches on CPU before transferring them to CUDA")

    boundaries = batch.cu_seqlens.tolist()
    total_rows = batch.position_ids.shape[0]
    if (
        len(boundaries) < 2
        or boundaries[0] != 0
        or boundaries[-1] != total_rows
        or any(end <= start for start, end in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("DiT CP requires valid nonempty packed document boundaries")

    source_rows, padded_boundaries, padded_lengths = [], [0], []
    for start, end in zip(boundaries, boundaries[1:]):
        length = end - start
        padded_length = (length + 2 * cp_size - 1) // (2 * cp_size) * (2 * cp_size)
        chunk = padded_length // (2 * cp_size)
        offsets = torch.cat(
            [
                torch.arange(cp_rank * chunk, (cp_rank + 1) * chunk),
                torch.arange((2 * cp_size - cp_rank - 1) * chunk, (2 * cp_size - cp_rank) * chunk),
            ]
        )
        source_rows.append(torch.where(offsets < length, offsets + start, -1))
        padded_boundaries.append(padded_boundaries[-1] + padded_length)
        padded_lengths.append(padded_length)

    source_rows = torch.cat(source_rows)
    real_rows = source_rows >= 0
    safe_rows = source_rows.clamp_min(0)

    def select_rows(tensor, fill=0):
        result = tensor.index_select(0, safe_rows)
        result[~real_rows] = fill
        return result

    def modality_rows(global_indices):
        # A tag alone cannot distinguish a keyframe's vision-conditioning text
        # from a real video latent. Use the original modality indices instead.
        inverse = torch.full((total_rows,), -1, dtype=torch.long)
        inverse[global_indices] = torch.arange(global_indices.numel())
        selected = inverse[safe_rows]
        included = real_rows & (selected >= 0)
        return included.nonzero(as_tuple=True)[0], selected[included]

    video_indices, video_source = modality_rows(batch.video_indices)
    audio_indices, audio_source = modality_rows(batch.audio_indices)
    text_indices, text_source = modality_rows(batch.text_indices)
    if (
        video_indices.numel() + audio_indices.numel() + text_indices.numel()
        != real_rows.sum().item()
    ):
        raise ValueError("DiT modality indices must cover every real local row exactly once")

    optional = {}
    if batch.per_token_timesteps is not None:
        optional["per_token_timesteps"] = select_rows(batch.per_token_timesteps)
    if batch.global_token_indices is not None:
        optional["global_token_indices"] = select_rows(batch.global_token_indices, -1)
    positions = select_rows(batch.position_ids)
    if positions.shape[1] == 9:
        # Fourier coordinate metadata must remain well-defined for CP padding.
        positions[~real_rows, 3:] = 1
    return replace(
        batch,
        **optional,
        hidden_states=batch.hidden_states.index_select(0, video_source),
        audio_hidden_states=batch.audio_hidden_states.index_select(0, audio_source),
        position_ids=positions,
        token_tags=select_rows(batch.token_tags, batch.padding_tag),
        timestep_indices=select_rows(batch.timestep_indices),
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
        video_target=batch.video_target.index_select(0, video_source),
        audio_target=batch.audio_target.index_select(0, audio_source),
        video_loss_mask=batch.video_loss_mask.index_select(0, video_source),
        cu_seqlens_padded=torch.tensor(padded_boundaries, dtype=torch.int32),
        max_seqlen=max(padded_lengths),
        text_source_indices=text_source,
        context_parallel_size=cp_size,
    )
