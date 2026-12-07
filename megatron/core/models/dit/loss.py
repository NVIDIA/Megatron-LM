# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Per-modality flow-matching objective for packed DiT batches."""

import torch
import torch.distributed as dist


def dit_loss(batch, outputs, dp_group=None, dp_cp_group=None):
    """Return loss and native Megatron reporting pairs.

    Each modality is normalized by its generated latent-element count across
    DP and CP for this microbatch. Multiply the local objective only by DP size:
    the native two-item loss schedule supplies CP size and averages accumulation
    microbatches, compensating MFSDPv2 gradient averaging over DP x CP.

    dp_group excludes CP ranks. Pass dp_cp_group when outputs/targets are
    CP-local shards; otherwise counts reduce over dp_group, preserving the
    CP=1 and standalone behavior. A local shard may contain no generated video
    or audio; both modalities must have positive global counts. Empty-slice sums
    keep zero gradients connected to their parameters.
    Conditioning keyframes never contribute to video loss. Reporting pairs stay
    local: native training reduces their numerators and denominators once.
    """
    video, audio = outputs
    if video.shape != batch.video_target.shape or audio.shape != batch.audio_target.shape:
        raise ValueError("DiT output and flow-target shapes must match")
    mask = batch.video_loss_mask
    if mask.dtype != torch.bool or mask.shape != (video.shape[0],):
        raise ValueError("video_loss_mask must be one boolean per video row")
    video_error = video.float()[mask] - batch.video_target.float()[mask]
    audio_error = audio.float() - batch.audio_target.float()
    sums = torch.stack((video_error.square().sum(), audio_error.square().sum()))
    counts = sums.new_tensor((video_error.numel(), audio_error.numel()))
    global_counts = counts.clone()
    # An explicit group is required for distributed normalization. None is the
    # standalone CPU/single-device path, never an implicit world-group lookup.
    dp_size = dist.get_world_size(dp_group) if dp_group is not None else 1
    count_group = dp_cp_group if dp_cp_group is not None else dp_group
    if count_group is not None:
        dist.all_reduce(global_counts, group=count_group)
    if (global_counts <= 0).any():
        raise ValueError("DiT loss requires positive global counts for both video and audio")
    loss = dp_size * (sums / global_counts).sum()
    report = {
        name: torch.stack((sums[index].detach(), counts[index]))
        for index, name in enumerate(("video loss", "audio loss"))
    }
    return loss, report
