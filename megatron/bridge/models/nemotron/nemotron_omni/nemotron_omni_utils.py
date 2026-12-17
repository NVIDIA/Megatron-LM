# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/models/nemotron_omni/nemotron_omni_utils.py
# and https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/models/nemotron_vl/nemotron_vl_utils.py (adjust_image_tokens).
# Source license: Apache-2.0.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Media helpers of the Nemotron Omni collator: temporal video frames, audio features and
image placeholder expansion."""

from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any, TypeVar, Union

import numpy as np
import torch

_FrameT = TypeVar("_FrameT")


COMPACT_IMAGE_PLACEHOLDER = "<img><image></img>"


def patchify_temporal_frame(frame: Any, *, height: int, width: int, patch_dim: int) -> torch.Tensor:
    """Resize and normalize one frame for the fixed temporal RADIO policy.

    This compatibility helper intentionally places every frame on the supplied
    canvas. It is shared by fixed-policy training collation and inference so
    both paths use the same antialiased bicubic interpolation, RADIO
    normalization, and patch layout.

    Args:
        frame: PIL-compatible image with ``convert("RGB")`` support.
        height: Compatibility-canvas height.
        width: Compatibility-canvas width.
        patch_dim: Vision patch edge length.

    Returns:
        A tensor with shape ``[num_patches, 3 * patch_dim * patch_dim]``.
    """
    if patch_dim < 1 or height % patch_dim or width % patch_dim:
        raise ValueError(f"Image {height}x{width} is not divisible by patch_dim={patch_dim}.")
    image = np.asarray(frame.convert("RGB"), dtype=np.uint8).copy()
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)
    if tensor.shape[-2:] != (height, width):
        tensor = torch.nn.functional.interpolate(
            tensor, size=(height, width), mode="bicubic", align_corners=False, antialias=True
        )
    tensor = tensor.squeeze(0) / 255.0
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
    tensor = (tensor - mean) / std
    patch_rows, patch_cols = height // patch_dim, width // patch_dim
    return (
        tensor.reshape(3, patch_rows, patch_dim, patch_cols, patch_dim)
        .permute(1, 3, 0, 2, 4)
        .reshape(patch_rows * patch_cols, 3 * patch_dim * patch_dim)
    )


def temporal_model_frames(frames: Sequence[_FrameT], temporal_patch_size: int) -> list[_FrameT]:
    """Return frames passed to MCore for one temporal-video sample.

    MCore pads incomplete groups with the final frame, so odd multi-frame
    samples retain their original metadata. A single frame needs explicit
    repetition to select the temporal embedder instead of the image embedder.

    Args:
        frames: Sampled frames in prompt order.
        temporal_patch_size: Number of frames fused into one temporal tubelet.

    Returns:
        Frames for model patchification and ``num_frames`` metadata.
    """
    if temporal_patch_size <= 0:
        raise ValueError("temporal_patch_size must be greater than 0.")
    model_frames = list(frames)
    if len(model_frames) == 1 and temporal_patch_size > 1:
        model_frames *= temporal_patch_size
    return model_frames


def temporal_video_frame_labels(
    num_frames: int,
    *,
    temporal_patch_size: int,
    source_fps: float | None,
    frame_indices: Sequence[int] | None,
) -> list[str]:
    """Build one source-timestamped label per temporal tubelet.

    Args:
        num_frames: Number of sampled frames represented in the prompt.
        temporal_patch_size: Number of consecutive frames per tubelet.
        source_fps: Source-video frame rate, when available.
        frame_indices: Source-frame index for every sampled frame, when available.

    Returns:
        Frame-label prefixes aligned one-to-one with temporal tubelets.
    """
    if num_frames < 0:
        raise ValueError("num_frames must be non-negative.")
    if temporal_patch_size <= 0:
        raise ValueError("temporal_patch_size must be greater than 0.")

    fps = float(source_fps or 0)
    frame_duration_ms = int(1000.0 / fps) if fps > 0 else None
    labels: list[str] = []
    for frame_start in range(0, num_frames, temporal_patch_size):
        parts: list[str] = []
        for offset in range(min(temporal_patch_size, num_frames - frame_start)):
            frame_position = frame_start + offset
            prefix = "Frame" if offset == 0 else "frame"
            if (
                frame_duration_ms is not None
                and frame_indices is not None
                and frame_position < len(frame_indices)
            ):
                timestamp = int(frame_indices[frame_position]) * frame_duration_ms / 1000.0
                parts.append(f"{prefix} {frame_position + 1} sampled at {timestamp:.2f} seconds")
            elif fps > 0:
                timestamp = frame_position / fps
                parts.append(f"{prefix} {frame_position + 1} sampled at {timestamp:.2f} seconds")
            else:
                parts.append(f"{prefix} {frame_position + 1}")
        labels.append(" and ".join(parts) + ": ")
    return labels


def processor_patchify_temporal_frames(
    frames: Sequence[Any], *, image_processor: Any, patch_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the public processor's video resize policy and pack normalized frames.

    The Nemotron Omni remote image processor selects a patch-grid size using a
    separate aspect-preserving video policy. It exposes that policy through the
    same temporary ``_is_video_mode`` switch used by the public multimodal
    processor. Reusing the processor output here keeps Bridge pixels, grid
    metadata, and placeholder counts aligned with HF/vLLM preprocessing.

    Args:
        frames: Frames belonging to one source video, in model order.
        image_processor: Nemotron Omni dynamic-resolution image processor.
        patch_dim: Vision patch edge length.

    Returns:
        A pair containing packed patches with shape
        ``[1, total_patches, 3 * patch_dim**2]`` and one ``(height, width)``
        metadata row per frame.

    Raises:
        ValueError: If the processor contract or returned frame metadata is
            incompatible with RADIO's packed temporal input.
    """
    if not frames:
        raise ValueError("Processor-driven temporal preprocessing requires at least one frame.")
    if patch_dim <= 0:
        raise ValueError("patch_dim must be greater than 0.")
    if not hasattr(image_processor, "_is_video_mode"):
        raise ValueError(
            "Processor-driven temporal preprocessing requires a Nemotron Omni image processor "
            "with the public '_is_video_mode' video contract."
        )

    previous_video_mode = image_processor._is_video_mode
    image_processor._is_video_mode = True
    try:
        processed = image_processor(images=list(frames), return_tensors=None)
    finally:
        image_processor._is_video_mode = previous_video_mode

    pixel_values = processed.get("pixel_values")
    if isinstance(pixel_values, list):
        frame_tensors = [torch.as_tensor(value) for value in pixel_values]
    elif torch.is_tensor(pixel_values) and pixel_values.ndim == 4:
        frame_tensors = list(pixel_values.unbind(0))
    elif torch.is_tensor(pixel_values) and pixel_values.ndim == 3:
        frame_tensors = [pixel_values]
    else:
        shape = getattr(pixel_values, "shape", None)
        raise ValueError(f"Video image processor returned unsupported pixel_values shape {shape}.")

    raw_imgs_sizes = processed.get("imgs_sizes")
    if raw_imgs_sizes is None:
        raise ValueError("Video image processor must return imgs_sizes metadata.")
    imgs_sizes = torch.as_tensor(raw_imgs_sizes, dtype=torch.long)
    if imgs_sizes.ndim != 2 or imgs_sizes.shape != (len(frame_tensors), 2):
        raise ValueError(
            "Video image processor must return one (height, width) row per frame; "
            f"got {tuple(imgs_sizes.shape)} for {len(frame_tensors)} frames."
        )
    if len(frame_tensors) != len(frames):
        raise ValueError(
            f"Video image processor returned {len(frame_tensors)} tensors for {len(frames)} frames."
        )

    reported_tokens = processed.get("num_tokens")
    if reported_tokens is None or len(reported_tokens) != len(frame_tensors):
        count = None if reported_tokens is None else len(reported_tokens)
        raise ValueError(
            "Video image processor must return one num_tokens entry per frame; "
            f"got {count} entries for {len(frame_tensors)} frames."
        )

    patches = []
    for frame_index, (frame, size, reported_count) in enumerate(
        zip(frame_tensors, imgs_sizes.tolist(), reported_tokens, strict=True)
    ):
        if frame.ndim != 3:
            raise ValueError(
                f"Processed video frame {frame_index} must have shape [3,H,W], got "
                f"{tuple(frame.shape)}."
            )
        channels, height, width = frame.shape
        expected_height, expected_width = (int(value) for value in size)
        if channels != 3 or (height, width) != (expected_height, expected_width):
            raise ValueError(
                f"Processed video frame {frame_index} shape {tuple(frame.shape)} does not match "
                f"imgs_sizes row {(expected_height, expected_width)}."
            )
        if height % patch_dim or width % patch_dim:
            raise ValueError(
                f"Video frame {height}x{width} is not divisible by patch_dim={patch_dim}."
            )
        patch_rows, patch_cols = height // patch_dim, width // patch_dim
        if patch_rows % 2 or patch_cols % 2:
            raise ValueError(
                f"Video patch grid {patch_rows}x{patch_cols} is not divisible by the 2x2 pixel "
                "shuffle."
            )
        expected_count = (patch_rows * patch_cols) // 4
        if int(reported_count) != expected_count:
            raise ValueError(
                f"Video image processor reported {int(reported_count)} tokens for frame "
                f"{frame_index}, "
                f"but grid {patch_rows}x{patch_cols} produces {expected_count}."
            )
        patches.append(
            frame.reshape(channels, patch_rows, patch_dim, patch_cols, patch_dim)
            .permute(1, 3, 0, 2, 4)
            .reshape(patch_rows * patch_cols, channels * patch_dim * patch_dim)
            .contiguous()
        )

    return torch.cat(patches, dim=0).unsqueeze(0).contiguous(), imgs_sizes


def temporal_tubelet_feature_counts(
    imgs_sizes: torch.Tensor,
    num_frames: torch.Tensor,
    *,
    temporal_patch_size: int,
    patch_dim: int,
    pixel_shuffle_factor: int = 2,
) -> torch.Tensor:
    """Compute projected RADIO feature counts in temporal tubelet order.

    Args:
        imgs_sizes: One ``(height, width)`` row per ungrouped input frame.
        num_frames: Number of frame rows owned by each image or video item.
        temporal_patch_size: Frames fused into one video tubelet.
        patch_dim: Vision patch edge length.
        pixel_shuffle_factor: Spatial reduction factor per dimension.

    Returns:
        One feature count per image or temporal tubelet, aligned with compact
        ``<img><image></img>`` wrappers.

    Raises:
        ValueError: If metadata is inconsistent, a patch grid cannot be
            shuffled, or frames inside one tubelet use different grids.
    """
    if imgs_sizes.ndim != 2 or imgs_sizes.shape[1] != 2:
        raise ValueError(f"imgs_sizes must have shape [N, 2], got {tuple(imgs_sizes.shape)}.")
    if temporal_patch_size <= 0:
        raise ValueError("temporal_patch_size must be greater than 0.")
    if patch_dim <= 0:
        raise ValueError("patch_dim must be greater than 0.")
    if pixel_shuffle_factor <= 0:
        raise ValueError("pixel_shuffle_factor must be greater than 0.")

    frame_counts = [int(count) for count in num_frames.reshape(-1).tolist()]
    if not frame_counts or any(count <= 0 for count in frame_counts):
        raise ValueError("num_frames must contain positive entries.")
    if sum(frame_counts) != imgs_sizes.shape[0]:
        raise ValueError(
            f"num_frames accounts for {sum(frame_counts)} frames but imgs_sizes has "
            f"{imgs_sizes.shape[0]} rows."
        )

    sizes = [(int(height), int(width)) for height, width in imgs_sizes.tolist()]
    feature_counts = []
    frame_offset = 0
    for media_index, frame_count in enumerate(frame_counts):
        group_width = 1 if frame_count == 1 else temporal_patch_size
        for group_start in range(0, frame_count, group_width):
            group = sizes[
                frame_offset
                + group_start : frame_offset
                + min(group_start + group_width, frame_count)
            ]
            if any(size != group[0] for size in group[1:]):
                raise ValueError(
                    f"Temporal tubelet {len(feature_counts)} in media item {media_index} has "
                    "inconsistent "
                    f"frame sizes {group}."
                )
            height, width = group[0]
            if height <= 0 or width <= 0 or height % patch_dim or width % patch_dim:
                raise ValueError(
                    f"Frame size {height}x{width} is not divisible by patch_dim={patch_dim}."
                )
            patch_rows, patch_cols = height // patch_dim, width // patch_dim
            if patch_rows % pixel_shuffle_factor or patch_cols % pixel_shuffle_factor:
                raise ValueError(
                    f"Patch grid {patch_rows}x{patch_cols} is not divisible by the "
                    f"{pixel_shuffle_factor}x{pixel_shuffle_factor} pixel shuffle."
                )
            feature_counts.append((patch_rows * patch_cols) // (pixel_shuffle_factor**2))
        frame_offset += frame_count

    return torch.tensor(feature_counts, dtype=torch.int, device=imgs_sizes.device)


def load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load an audio file and resample to ``target_sr`` Hz.

    Supports WAV, MP3, FLAC, and other formats handled by *soundfile*
    (with *librosa* as a fallback for MP3 and other FFmpeg-decoded formats).

    Args:
        path: Path to the audio file.
        target_sr: Target sampling rate in Hz.

    Returns:
        1-D float32 numpy array of the mono waveform at ``target_sr``.
    """
    try:
        import soundfile as sf

        waveform, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        import librosa

        waveform, sr = librosa.load(path, sr=None, mono=True)

    if waveform.ndim > 1:
        waveform = waveform.mean(axis=-1)

    if sr != target_sr:
        import librosa

        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)

    return waveform.astype(np.float32)


@lru_cache(maxsize=None)
def _parakeet_feature_extractor(num_mel_bins: int, sampling_rate: int) -> Any:
    """Construct one reusable feature extractor per audio configuration."""
    from transformers import ParakeetFeatureExtractor

    return ParakeetFeatureExtractor(feature_size=num_mel_bins, sampling_rate=sampling_rate)


def valid_audio_feature_lengths(attention_mask: torch.Tensor, *, num_frames: int) -> torch.Tensor:
    """Convert Parakeet feature masks to contiguous-prefix frame lengths.

    Parakeet retains a padded boundary frame in ``input_features`` while its
    feature-level attention mask records the semantic frame count. Bridge's
    sound encoder accepts that mask in compressed form as ``sound_length``.

    Args:
        attention_mask: Binary mask with shape ``(batch, frames)``.
        num_frames: Physical frame width of the corresponding feature tensor.

    Returns:
        Long tensor containing one valid frame length per batch item.

    Raises:
        ValueError: If the mask is empty, non-binary, has the wrong shape, or
            is not a non-empty contiguous prefix for every batch item.
    """
    mask = torch.as_tensor(attention_mask)
    if mask.ndim != 2:
        raise ValueError(
            f"Parakeet feature attention_mask must be 2-D, got shape {tuple(mask.shape)}."
        )
    if num_frames < 1 or mask.shape[1] != num_frames:
        raise ValueError(
            "Parakeet feature attention_mask width must match the physical feature width; "
            f"got mask shape {tuple(mask.shape)} and num_frames={num_frames}."
        )
    if not bool(torch.all((mask == 0) | (mask == 1))):
        raise ValueError("Parakeet feature attention_mask must contain only binary values.")

    prefix_mask = mask.to(dtype=torch.bool)
    lengths = prefix_mask.sum(dim=1, dtype=torch.long)
    if bool(torch.any(lengths == 0)):
        raise ValueError(
            "Parakeet feature attention_mask must contain at least one valid frame per sample."
        )
    expected_mask = torch.arange(num_frames, device=mask.device)[None, :] < lengths[:, None]
    if not torch.equal(prefix_mask, expected_mask):
        raise ValueError(
            "Parakeet feature attention_mask must contain one contiguous valid prefix per sample."
        )
    return lengths


def compute_mel_features_with_length(
    waveform: Union[np.ndarray, list], sampling_rate: int = 16000, num_mel_bins: int = 128
) -> tuple[torch.Tensor, int]:
    """Convert one waveform to physical mel features and its valid frame length.

    Args:
        waveform: 1-D float32 numpy array (or list) of the mono waveform.
        sampling_rate: Sampling rate of *waveform* (must match the extractor).
        num_mel_bins: Number of mel frequency bins.

    Returns:
        A ``(mel, valid_length)`` pair. ``mel`` has physical shape
        ``(frames, num_mel_bins)`` and may include padded boundary rows;
        ``valid_length`` is derived from Parakeet's feature attention mask.
    """
    extractor = _parakeet_feature_extractor(num_mel_bins, sampling_rate)
    features = extractor(
        waveform, sampling_rate=sampling_rate, return_tensors="pt", return_attention_mask=True
    )
    input_features = torch.as_tensor(features["input_features"])
    if input_features.ndim != 3 or input_features.shape[0] != 1:
        raise ValueError(
            "compute_mel_features_with_length expects one waveform and Parakeet features with "
            "shape "
            f"(1, frames, mel_bins), got {tuple(input_features.shape)}."
        )
    mel = input_features.squeeze(0)
    lengths = valid_audio_feature_lengths(features["attention_mask"], num_frames=mel.shape[0])
    return mel, int(lengths[0].item())


def adjust_image_tokens(
    input_ids: torch.Tensor | dict[str, torch.Tensor],
    num_tiles: int | list[int] | torch.Tensor,
    img_start_token_id: int,
    img_end_token_id: int,
    *,
    padding_values: Mapping[str, int | float] | None = None,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Adjust each image placeholder without merging samples in the batch.

    ``num_tiles`` contains one desired media-token count per image, flattened
    in row-major sample order. A text-only row consumes no entry, while a row
    with multiple images consumes one entry for each ``<img>...</img>`` region.
    Every tensor in an input dictionary is adjusted at the same positions and
    rows are right-padded back to a common length. If the dictionary contains
    ``attention_mask``, trailing masked positions are discarded before the
    adjustment so stale processor padding cannot pin the adjusted batch width.

    Example:
        input_ids decoded may look like this
        System: ...
        User:...
        Image 1: <img><image>...<image></img>  # adjust number of <image> tokens to be num_tiles[0]
        Image 2: <img><image>...<image></img>  # adjust number of <image> tokens to be num_tiles[1]
        ...
        etc

    Args:
        input_ids: A 2D token tensor, or a dictionary containing ``input_ids``
            and other sequence-aligned 2D tensors with the same shape.
        num_tiles: Desired media-token counts for all images in row-major order.
        img_start_token_id: Token ID for ``<img>``.
        img_end_token_id: Token ID for ``</img>``.
        padding_values: Per-tensor values used when adjusted rows have different
            lengths. Unspecified tensors default to zero.

    Returns:
        The adjusted tensor or dictionary, preserving the input batch size.

    Raises:
        ValueError: If tensors are not aligned, image boundaries are malformed,
            or the number of tile counts does not match the number of images.
    """
    input_is_dict = isinstance(input_ids, dict)
    if input_is_dict:
        if "input_ids" not in input_ids:
            raise ValueError("input_ids must be a dictionary containing an 'input_ids' tensor.")
        aligned_tensors = dict(input_ids)
    else:
        aligned_tensors = {"input_ids": input_ids}

    token_ids = aligned_tensors["input_ids"]
    if token_ids.dim() != 2:
        raise ValueError(f"input_ids must be 2D, got shape {tuple(token_ids.shape)}.")
    for key, tensor in aligned_tensors.items():
        if tensor.shape != token_ids.shape:
            raise ValueError(
                f"Tensor {key} has shape {tuple(tensor.shape)} but input_ids has shape "
                f"{tuple(token_ids.shape)}."
            )

    valid_lengths = [token_ids.shape[1]] * token_ids.shape[0]
    attention_mask = aligned_tensors.get("attention_mask")
    if attention_mask is not None:
        valid_lengths = []
        for row in attention_mask:
            valid_positions = torch.where(row != 0)[0]
            valid_lengths.append(
                int(valid_positions[-1].item()) + 1 if valid_positions.numel() else 0
            )

    if isinstance(num_tiles, int):
        tile_counts = [num_tiles]
    elif isinstance(num_tiles, torch.Tensor):
        tile_counts = [int(count) for count in num_tiles.detach().cpu().reshape(-1).tolist()]
    else:
        tile_counts = [int(count) for count in num_tiles]
    if any(count < 0 for count in tile_counts):
        raise ValueError(f"num_tiles values must be non-negative, got {tile_counts}.")

    boundaries_by_row: list[list[tuple[int, int]]] = []
    total_images = 0
    for row_index, row in enumerate(token_ids):
        row = row[: valid_lengths[row_index]]
        starts = (row == img_start_token_id).nonzero(as_tuple=True)[0].tolist()
        ends = (row == img_end_token_id).nonzero(as_tuple=True)[0].tolist()
        if len(starts) != len(ends):
            raise ValueError(
                f"Mismatched image boundaries: found {len(starts)} starts and {len(ends)} ends."
            )

        boundaries: list[tuple[int, int]] = []
        previous_end = -1
        for start, end in zip(starts, ends, strict=True):
            if start <= previous_end or end <= start:
                raise ValueError(f"Malformed image boundaries at positions {start} and {end}.")
            media_tokens = row[start + 1 : end]
            if media_tokens.numel() == 0:
                raise ValueError(
                    f"Image boundary at position {start} does not contain a media token."
                )
            if not torch.all(media_tokens == media_tokens[0]):
                raise ValueError(
                    f"Image boundary at position {start} contains mixed media token IDs."
                )
            boundaries.append((start, end))
            previous_end = end

        boundaries_by_row.append(boundaries)
        total_images += len(boundaries)

    if len(tile_counts) != total_images:
        raise ValueError(
            f"Received {len(tile_counts)} tile counts for {total_images} image regions."
        )

    adjusted_rows: dict[str, list[torch.Tensor]] = {key: [] for key in aligned_tensors}
    tile_offset = 0
    for row_index, boundaries in enumerate(boundaries_by_row):
        row_tile_counts = tile_counts[tile_offset : tile_offset + len(boundaries)]
        tile_offset += len(boundaries)
        for key, tensor in aligned_tensors.items():
            row = tensor[row_index, : valid_lengths[row_index]]
            pieces: list[torch.Tensor] = []
            cursor = 0
            for (start, end), count in zip(boundaries, row_tile_counts, strict=True):
                pieces.append(row[cursor : start + 1])
                if count > 0:
                    pieces.append(row[start + 1 : start + 2].expand(count))
                pieces.append(row[end : end + 1])
                cursor = end + 1
            pieces.append(row[cursor:])
            adjusted_rows[key].append(torch.cat(pieces))

    max_length = max(row.numel() for row in adjusted_rows["input_ids"])
    padding_values = padding_values or {}
    adjusted_tensors: dict[str, torch.Tensor] = {}
    for key, rows in adjusted_rows.items():
        pad_value = padding_values.get(key, 0)
        padded_rows = [
            (
                torch.cat([row, row.new_full((max_length - row.numel(),), pad_value)])
                if row.numel() < max_length
                else row
            )
            for row in rows
        ]
        adjusted_tensors[key] = torch.stack(padded_rows).contiguous()

    if input_is_dict:
        return adjusted_tensors
    return adjusted_tensors["input_ids"]
