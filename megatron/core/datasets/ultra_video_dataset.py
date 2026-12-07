# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Read original ultraVideo real-latent manifests and caption caches."""

import json
import math
from pathlib import Path

import torch
from torch.utils.data import Dataset

_VIDEO_FPS = 24
_AUDIO_LATENTS_PER_SECOND = 40
_AUDIO_CHANNELS = 2
_SPATIAL_STRIDE = 16
_VIDEO_FRAMES_PER_CHUNK = 17
_VIDEO_LATENTS_PER_CHUNK = 5
_VIDEO_FIRST_CHUNK_FRAMES = 5
_VIDEO_FIRST_CHUNK_LATENTS = 2


def _validate_codec_geometry(metadata, video, audio):
    """Check the released ultraVideo cache's codec geometry before returning a sample."""
    if any(
        type(metadata.get(name)) is not int or metadata[name] <= 0
        for name in ("num_frames", "height", "width")
    ):
        raise ValueError("ultraVideo num_frames, height and width must be positive integers")
    if metadata.get("fps") != _VIDEO_FPS:
        raise ValueError(f"ultraVideo fps must be {_VIDEO_FPS}")
    frames, height, width = (metadata[name] for name in ("num_frames", "height", "width"))
    if height % _SPATIAL_STRIDE or width % _SPATIAL_STRIDE:
        raise ValueError(f"ultraVideo canvas must be divisible by spatial stride {_SPATIAL_STRIDE}")
    remaining = frames - _VIDEO_FIRST_CHUNK_FRAMES
    if remaining < 0 or remaining % _VIDEO_FRAMES_PER_CHUNK:
        raise ValueError(
            f"ultraVideo num_frames must be {_VIDEO_FRAMES_PER_CHUNK} * n + "
            f"{_VIDEO_FIRST_CHUNK_FRAMES}"
        )
    latent_frames = (
        remaining // _VIDEO_FRAMES_PER_CHUNK * _VIDEO_LATENTS_PER_CHUNK + _VIDEO_FIRST_CHUNK_LATENTS
    )
    if tuple(video.shape[1:]) != (
        latent_frames,
        height // _SPATIAL_STRIDE,
        width // _SPATIAL_STRIDE,
    ):
        raise ValueError("ultraVideo video_latent shape does not match codec geometry")
    audio_frames = int(round(frames / _VIDEO_FPS * _AUDIO_LATENTS_PER_SECOND))
    if audio.ndim != 3 or tuple(audio.shape[:2]) != (_AUDIO_CHANNELS, audio_frames):
        raise ValueError("ultraVideo audio_latent must match stereo codec geometry")


def _records(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: manifest rows must be objects")
            yield row


def _clip_id(value):
    if not isinstance(value, str) or "/" in value or "\\" in value:
        raise ValueError(f"Invalid ultraVideo clip_id: {value!r}")
    clip = value.removesuffix(".mp4")
    if not clip or clip in (".", ".."):
        raise ValueError(f"Invalid ultraVideo clip_id: {value!r}")
    return clip


def _data_file(directory, name):
    flat = directory / name
    return flat if flat.is_file() else directory / Path(name).stem[-2:] / name


class UltraVideoDataset(Dataset):
    """Join original real-cache records in source order; callers own sampling and noise."""

    def __init__(self, root, num_frames=None, *, cache_profile=None) -> None:
        if cache_profile not in (None, "wan22_preview"):
            raise ValueError(f"Unknown ultraVideo cache profile: {cache_profile}")
        if num_frames is None and cache_profile is None:
            num_frames = 124
        self.root, self.num_frames = Path(root), num_frames
        self.cache_profile = cache_profile
        captions = {}
        mapping = self.root / "ultravideo_prompts" / "ultravideo_index_to_clipid.jsonl"
        for row in _records(mapping):
            caption = row.get("index")
            if type(caption) is not int or caption < 0 or not isinstance(row.get("clip_ids"), list):
                raise ValueError(f"{mapping}: expected integer index and clip_ids list")
            for name in row["clip_ids"]:
                clip = _clip_id(name)
                if clip in captions and captions[clip] != caption:
                    raise ValueError(f"{mapping}: conflicting caption mappings for {clip}")
                captions[clip] = caption

        self.samples, seen = [], set()
        for manifest in sorted((self.root / "real_latents").glob("manifest_rank*.jsonl")):
            for row in _records(manifest):
                if "skip" in row or (
                    num_frames is not None and row.get("num_frames") != num_frames
                ):
                    continue
                if cache_profile is not None and row.get("cache_profile") != cache_profile:
                    raise ValueError(
                        f"{manifest}: expected {cache_profile} features; re-encode source media "
                        "with the selected model's encoders"
                    )
                clip = _clip_id(row.get("clip_id"))
                if clip in seen:
                    raise ValueError(f"{manifest}: duplicate clip_id {clip}")
                if clip not in captions:
                    raise ValueError(f"{manifest}: missing caption mapping for {clip}")
                seen.add(clip)
                self.samples.append(dict(row, clip_id=clip, caption_index=captions[clip]))
        if not self.samples:
            raise ValueError(f"No matching real clips found under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = self.samples[index]
        clip, caption = row["clip_id"], row["caption_index"]
        latent_path = _data_file(self.root / "real_latents" / "latents", f"{clip}.pt")
        condition_path = _data_file(
            self.root / "prompt_cache" / "conditions", f"condition_{caption:08d}.pt"
        )
        latent = torch.load(latent_path, map_location="cpu", weights_only=True)
        condition = torch.load(condition_path, map_location="cpu", weights_only=True)
        if not isinstance(latent, dict) or not isinstance(latent.get("meta"), dict):
            raise ValueError(f"{latent_path}: expected latent tensors and metadata")
        if _clip_id(latent["meta"].get("clip_id")) != clip:
            raise ValueError(f"{latent_path}: clip_id does not match the manifest")
        for key in ("num_frames", "fps", "height", "width"):
            if latent["meta"].get(key) != row[key]:
                raise ValueError(f"{latent_path}: {key} does not match the manifest")
        for name in ("video_latent", "audio_latent"):
            value = latent.get(name)
            if not isinstance(value, torch.Tensor) or list(value.shape) != row[f"{name}_shape"]:
                raise ValueError(f"{latent_path}: {name} shape does not match the manifest")
        if self.cache_profile is None:
            _validate_codec_geometry(row, latent["video_latent"], latent["audio_latent"])
        else:
            _validate_multimodal_cache(row, latent, self.cache_profile)
        if not isinstance(condition, dict) or condition.get("source_index") != caption:
            raise ValueError(f"{condition_path}: source_index does not match caption {caption}")
        positive = condition["conditioning"]["positive"]
        if self.cache_profile is not None:
            if condition.get("text_encoder") != "qwen3.5-27b":
                raise ValueError(f"{condition_path}: incompatible text encoder")
            embeds = positive.get("prompt_embeds")
            if (
                not isinstance(embeds, torch.Tensor)
                or embeds.ndim != 3
                or embeds.shape[0] != 1
                or embeds.shape[-1] != 5120
            ):
                raise ValueError(f"{condition_path}: expected [1, text_tokens, 5120] text features")
        sample = dict(
            clip_id=clip,
            caption_index=caption,
            video_latent=latent["video_latent"],
            audio_latent=latent["audio_latent"],
            prompt_embeds=positive["prompt_embeds"],
            text_token_tags=positive["text_token_tags"],
            metadata=dict(row),
        )

        for key in ("ref_image_latents", "ref_image_special_tokens"):
            if key in latent:
                sample[key] = latent[key]
        return sample


def _validate_multimodal_cache(metadata, latent, profile):
    """Require explicit encoder provenance and validate pre-encoded real shapes."""
    identities = {
        "cache_profile": profile,
        "video_codec": "wan2.2-ti2v-5b",
        "audio_codec": "stable-audio-open-1.0",
        "text_encoder": "qwen3.5-27b",
    }
    for name, expected in identities.items():
        if metadata.get(name) != expected or latent["meta"].get(name) != expected:
            raise ValueError(f"ultraVideo cache requires {name}={expected!r}")
    if any(
        type(metadata.get(key)) is not int or metadata[key] < 1
        for key in ("num_frames", "height", "width")
    ):
        raise ValueError("Encoded clip geometry must contain positive integer dimensions")
    fps = metadata.get("fps")
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Encoded clips require a finite positive fps")
    video, audio = latent["video_latent"], latent["audio_latent"]
    if video.ndim != 4 or video.shape[0] != 48 or min(video.shape[1:]) < 1:
        raise ValueError("Video codec features must be [48, T, H, W]")
    if metadata["height"] != video.shape[2] * 16 or metadata["width"] != video.shape[3] * 16:
        raise ValueError("Video features must match the codec spatial stride of 16")
    stride = metadata.get("temporal_stride")
    if type(stride) is not int or stride <= 0 or latent["meta"].get("temporal_stride") != stride:
        raise ValueError("Encoded cache must record its positive temporal_stride")
    if (metadata["num_frames"] - 1) // stride + 1 != video.shape[1]:
        raise ValueError("Video features must match the recorded temporal stride")
    if audio.ndim != 3 or audio.shape[0] != 1 or audio.shape[2] != 64:
        raise ValueError("Audio codec features must be [1, audio_frames, 64]")
    if audio.shape[1] < 1:
        raise ValueError("Preview training requires real encoded audio")
    for key in ("video_latent", "audio_latent"):
        value = latent[key]
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"{key} must contain finite floating-point features")
