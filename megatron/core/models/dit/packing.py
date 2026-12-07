# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Source: huggingface/diffusers v0.42.1 (Apache-2.0):
# https://github.com/huggingface/diffusers/blob/v0.42.1/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py
# https://github.com/huggingface/diffusers/blob/v0.42.1/src/diffusers/modular_pipelines/minimax_h3/modular_pipeline.py

"""Packed text, keyframe, audio, and video coordinates for a single-stream DiT.

Adapted from the attributed reference above. Model-specific rotary clocks and
modality tags are supplied by DiTDataLayout; samples supply their latent dimensions.
The floating-point construction order is retained for checkpoint parity, including
NumPy spatial grids and the final-keyframe anchor.
"""

import numpy as np
import torch

from megatron.core.models.dit.config import DiTDataLayout


def patchify_video_latents(latents: torch.Tensor, patch_size: tuple[int, int, int]) -> torch.Tensor:
    r"""
    Pack video latents into transformer rows.

    Args:
        latents (`torch.Tensor` of shape `(batch_size, channels, num_frames, height, width)`):
            The latents to pack.
        patch_size (`tuple[int, int, int]`): The `(t, h, w)` patch.

    Returns:
        `torch.Tensor` of shape `(batch_size * num_patches, channels * prod(patch_size))`: The
        packed rows, ordered
        frame-major then row-major.
    """
    patch_t, patch_h, patch_w = patch_size
    batch_size, channels, num_frames, height, width = latents.shape
    if num_frames % patch_t or height % patch_h or width % patch_w:
        raise ValueError(
            f"Latents of shape {tuple(latents.shape)} are not divisible by the patch {patch_size}."
        )

    latents = latents.reshape(
        batch_size,
        channels,
        num_frames // patch_t,
        patch_t,
        height // patch_h,
        patch_h,
        width // patch_w,
        patch_w,
    )
    latents = latents.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return latents.reshape(-1, channels * patch_t * patch_h * patch_w).contiguous()


def _spatial_position_grid(dim: int, patch: int, sqrt_area: float, scale: float) -> torch.Tensor:
    r"""
    One aspect-normalized spatial rotary axis: `dim // patch` coordinates centred on the unit
    interval, multiplied by the configured scale. The right endpoint is excluded.
    """
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    # Built with numpy: `np.linspace(..., endpoint=False)` is `start + arange(num) * (stop - start)
    # / num`, which is
    # not what `torch.linspace` computes, and the float64 grid has to be reproduced exactly.
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False) * scale
    return torch.from_numpy(grid).to(torch.float64)


def _temporal_position_grid(
    num_latent_frames: int, origin: float, layout: DiTDataLayout
) -> torch.Tensor:
    r"""
    The rotary time of every latent frame, starting at `origin`, with cyclic spans.
    """
    spans = torch.tensor(
        [
            layout.rope_frame_rescale
            * layout.rope_frames_per_latent[index % len(layout.rope_frames_per_latent)]
            for index in range(num_latent_frames)
        ],
        dtype=torch.float64,
    )
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _frame_position_grid(
    latent_height: int, latent_width: int, patch_h: int, patch_w: int, spatial_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    The `(h, w)` rotary coordinates of one latent frame, and the width axis they were built from.
    """
    sqrt_area = np.sqrt(latent_height * latent_width)
    height_grid = _spatial_position_grid(latent_height, patch_h, sqrt_area, spatial_scale)
    width_grid = _spatial_position_grid(latent_width, patch_w, sqrt_area, spatial_scale)
    grids = torch.meshgrid(height_grid, width_grid, indexing="ij")
    return torch.stack([grid.reshape(-1) for grid in grids], dim=-1), width_grid


def build_packed_sequence(
    text_token_tags: torch.Tensor,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    patch_size: tuple[int, int, int],
    layout: DiTDataLayout,
    keyframe_anchors: tuple[str, ...] = (),
    *,
    audio_channels: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    r"""
    Build the `[text | keyframe conditions | target audio | target video]` layout used by the `t2va`
    and `fl2va`
    tasks.

    Args:
        text_token_tags (`torch.Tensor` of shape `(num_text_tokens,)`):
            The modality tag of every text row; keyframe vision features use the video tag.
        num_latent_frames (`int`): Number of target latent frames.
        latent_height (`int`): Target latent height.
        latent_width (`int`): Target latent width.
        num_audio_latents (`int`): Number of target audio latents per channel.
        patch_size (`tuple[int, int, int]`): The transformer's `(t, h, w)` patch.
        layout (`DiTDataLayout`): Model-specific rotary clocks and modality tags.
        keyframe_anchors (`tuple[str, ...]`):
            One entry per keyframe conditioning block, in packed order: `"first"` anchors the block
            at the first
            latent frame, `"last"` at the last one.
        audio_channels (`int`): Number of channels in this sample, either one or two.

    Returns:
        `tuple`: `position_ids`, `token_tags`, `video_indices`, `audio_indices`, `text_indices`, and
        the number of
        leading video and audio rows that are conditioning rather than generated.
    """
    if type(audio_channels) is not int or audio_channels not in (1, 2):
        raise ValueError("Packed audio supports one or two channels")
    _, patch_h, patch_w = patch_size
    rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
    num_text_tokens = text_token_tags.shape[0]
    num_condition_rows = len(keyframe_anchors) * rows_per_frame
    num_audio_rows = num_audio_latents * audio_channels
    num_video_rows = num_latent_frames * rows_per_frame
    sequence_length = num_text_tokens + num_condition_rows + num_audio_rows + num_video_rows

    condition_start = num_text_tokens
    audio_start = condition_start + num_condition_rows
    video_start = audio_start + num_audio_rows

    # 1. The (t, h, w) grid. Text rows sit on the time axis at their row index, and the media rows
    # continue the time
    # axis from there, so text length shifts the whole media clock.
    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
    position_ids[:num_text_tokens, 0] = torch.arange(num_text_tokens, dtype=torch.float64)

    frame_grid, width_grid = _frame_position_grid(
        latent_height, latent_width, patch_h, patch_w, layout.rope_spatial_scale
    )

    for index, anchor in enumerate(keyframe_anchors):
        if anchor == "first":
            anchor_time = float(num_text_tokens)
        elif anchor == "last":
            # The rotary time the generated frames span, summed by numpy's pairwise summation
            # because that is
            # how the reference computes this anchor. The soundtrack span in the `ref2va` layout
            # sums the same
            # series sequentially, and the two orders differ in the last ulp from 16 latent frames
            # onwards, so
            # the port keeps both — one per call site.
            spans = np.ones(num_latent_frames, dtype=np.float64) * layout.rope_frame_rescale
            for offset in range(len(layout.rope_frames_per_latent)):
                spans[
                    offset :: len(layout.rope_frames_per_latent)
                ] *= layout.rope_frames_per_latent[offset]
            anchor_time = float(num_text_tokens) + float(spans.sum()) - layout.rope_frame_rescale
        else:
            raise ValueError(f"A keyframe anchor must be 'first' or 'last', got {anchor!r}.")
        rows = slice(
            condition_start + index * rows_per_frame, condition_start + (index + 1) * rows_per_frame
        )
        position_ids[rows, 0] = anchor_time
        position_ids[rows, 1:] = frame_grid

    # Audio rows are channel-major. Stereo channels sit at the width endpoints.
    audio_time = float(num_text_tokens) + (
        torch.arange(num_audio_latents, dtype=torch.float64) * layout.audio_rope_step
    )
    position_ids[audio_start:video_start, 0] = audio_time.repeat(audio_channels)
    position_ids[audio_start:video_start, 2] = torch.cat(
        [
            torch.full((num_audio_latents,), float(width_grid[0]), dtype=torch.float64),
            torch.full(
                (num_audio_rows - num_audio_latents,), float(width_grid[-1]), dtype=torch.float64
            ),
        ]
    )

    video_position_ids = torch.empty(num_latent_frames, rows_per_frame, 3, dtype=torch.float64)
    video_position_ids[:, :, 0] = _temporal_position_grid(
        num_latent_frames, float(num_text_tokens), layout
    )[:, None]
    video_position_ids[:, :, 1:] = frame_grid[None]
    position_ids[video_start:] = video_position_ids.reshape(-1, 3)

    # 2. Row indices and modality tags.
    video_indices = torch.cat(
        [torch.arange(condition_start, audio_start), torch.arange(video_start, sequence_length)]
    )
    audio_indices = torch.arange(audio_start, video_start)
    text_indices = torch.arange(num_text_tokens)

    token_tags = torch.empty(sequence_length, dtype=torch.long)
    token_tags[text_indices] = text_token_tags.to(torch.long)
    token_tags[audio_indices] = layout.audio_tag
    token_tags[video_indices] = layout.video_tag

    return (
        position_ids,
        token_tags,
        video_indices,
        audio_indices,
        text_indices,
        num_condition_rows,
        0,
    )
