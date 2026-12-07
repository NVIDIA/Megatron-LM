# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Packed DiT batch contract, preserving conditioning precision through model wrappers."""

from collections import defaultdict
from dataclasses import dataclass, fields, replace

import torch

from megatron.core.models.dit.noise import (
    DiTNoiseConfig,
    interpolate_noise,
    linear_flow_pair,
    sample_noise_level,
    shift_noise_level,
)
from megatron.core.models.dit.packing import build_packed_sequence, patchify_video_latents


@dataclass
class DiTBatch:
    """THD inputs and per-modality velocity targets.

    Keeping these tensors in a dataclass prevents Float16Module from casting
    continuous timesteps and FP32 latent inputs before DiT applies its own dtype
    policy. ``video_loss_mask`` is true only on generated video rows.
    """

    hidden_states: torch.Tensor
    audio_hidden_states: torch.Tensor
    encoder_hidden_states: torch.Tensor
    timestep: torch.Tensor
    timestep_indices: torch.Tensor
    token_tags: torch.Tensor
    position_ids: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int
    cu_seqlens_text: torch.Tensor
    max_seqlen_text: int
    video_target: torch.Tensor
    audio_target: torch.Tensor
    video_loss_mask: torch.Tensor
    token_counts: tuple[tuple[int, int, int], ...]
    # CP shards keep the full text-refiner input, then select its local output rows.
    cu_seqlens_padded: torch.Tensor | None = None
    text_source_indices: torch.Tensor | None = None
    context_parallel_size: int = 1
    padding_tag: int = 0
    # Optional contracts used by coordinate-packed multistream specs.
    per_token_timesteps: torch.Tensor | None = None
    global_token_indices: torch.Tensor | None = None
    video_grid_shapes: tuple[tuple[int, int, int], ...] = ()

    @property
    def num_samples(self):
        """Number of logical packed documents, independent of CP sharding."""
        return len(self.token_counts)

    @property
    def model_inputs(self) -> dict:
        """DiT forward arguments and optional CP metadata, sharing stored tensors."""
        excluded = {
            "video_target",
            "audio_target",
            "video_loss_mask",
            "token_counts",
            "padding_tag",
            "per_token_timesteps",
            "global_token_indices",
            "video_grid_shapes",
        }
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name not in excluded}

    def to(self, device, *, non_blocking: bool = True):
        """Move tensors without changing floating-point or index dtypes."""
        return replace(
            self,
            **{
                f.name: getattr(self, f.name).to(device=device, non_blocking=non_blocking)
                for f in fields(self)
                if isinstance(getattr(self, f.name), torch.Tensor)
            },
        )

    def pin_memory(self):
        """Support PyTorch DataLoader pinning for standalone custom collators."""
        return replace(
            self,
            **{
                f.name: getattr(self, f.name).pin_memory()
                for f in fields(self)
                if isinstance(getattr(self, f.name), torch.Tensor)
            },
        )


def _validate_sample(sample, model_config):
    """Validate raw cache shapes, per-sample conditions and finite features."""
    if not isinstance(sample, dict):
        raise ValueError("DiT samples must be dictionaries of pre-encoded tensors")
    c = model_config
    layout = c.data_layout
    for name in ("video_latent", "audio_latent", "prompt_embeds"):
        if not isinstance(sample.get(name), torch.Tensor):
            raise ValueError(f"DiT sample requires a tensor named {name}")
    video, audio, text = (sample[k] for k in ("video_latent", "audio_latent", "prompt_embeds"))
    if video.ndim != 4 or video.shape[0] != c.in_channels or min(video.shape[1:]) < 1:
        raise ValueError(
            "video_latent must be [in_channels, latent_frames, latent_height, latent_width]"
        )
    if any(size % patch for size, patch in zip(video.shape[1:], c.patch_size)):
        raise ValueError("Video latent dimensions must be divisible by the patch size")
    if tuple(c.patch_size)[0] != 1:
        raise ValueError("DiT packed geometry supports temporal patch size 1")
    if (
        audio.ndim != 3
        or audio.shape[0] not in (1, 2)
        or audio.shape[1] < 1
        or audio.shape[2] != c.audio_in_channels
    ):
        raise ValueError(
            "audio_latent must be nonempty [1 or 2 channels, audio_frames, audio_in_channels]"
        )
    if text.ndim != 3 or text.shape[0] != 1 or text.shape[1] < 1 or text.shape[2] != c.text_dim:
        raise ValueError("prompt_embeds must be nonempty [1, text_tokens, text_dim]")
    tags = sample.get("text_token_tags")
    if not isinstance(tags, torch.Tensor) or tags.shape != (text.shape[1],):
        raise ValueError("text_token_tags must have one entry per text feature row")
    if (
        tags.dtype not in (torch.int32, torch.int64)
        or not ((tags == layout.video_tag) | (tags == layout.text_tag)).all()
    ):
        raise ValueError(
            "text_token_tags must contain integer video or text tags from the data layout"
        )
    if "keyframes" not in sample:
        if not (tags == layout.text_tag).all():
            raise ValueError("Samples without keyframes require text-only features")
    else:
        expected = (2, c.in_channels, 1, video.shape[2], video.shape[3])
        if (
            not isinstance(sample.get("keyframes"), torch.Tensor)
            or tuple(sample["keyframes"].shape) != expected
        ):
            raise ValueError(
                f"keyframes must contain first/last frame latents with shape {expected}"
            )
        if not (tags == layout.video_tag).any():
            raise ValueError(
                "Samples with keyframes require tagged vision rows in the text features"
            )
    for name in ("video_latent", "audio_latent", "prompt_embeds", "keyframes"):
        if name in sample:
            value = sample[name]
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"{name} must contain finite floating-point features")


def prepare_dit_batch(samples, model_config, *, noise_config: DiTNoiseConfig, seed: int = 0):
    """Pack CPU documents and construct independent, reproducible flow pairs.

    Each document samples one base noise level shared by its video/audio
    shifted schedules. Distinct documents may have different timesteps.
    Sequence boundaries keep their attention and text-refiner contexts isolated.
    Optional first/last keyframe latents and vision tags belong to each sample;
    samples with and without keyframes may share the same packed batch.
    """
    if not samples:
        raise ValueError("Cannot pack an empty DiT batch")
    parts, counts = defaultdict(list), []
    offset, text_offset, bounds, text_bounds = 0, 0, [0], [0]
    patch = tuple(model_config.patch_size)
    layout = model_config.data_layout
    for doc, sample in enumerate(samples):
        _validate_sample(sample, model_config)
        video = sample["video_latent"].float().cpu()
        audio = sample["audio_latent"].transpose(1, 2).float().cpu()
        text = sample["prompt_embeds"].squeeze(0).float().cpu()
        anchors = ("first", "last") if "keyframes" in sample else ()
        pos, tags, vi, ai, ti, num_cond, _ = build_packed_sequence(
            sample["text_token_tags"].cpu(),
            *video.shape[1:],
            audio.shape[-1],
            patch,
            layout,
            anchors,
            audio_channels=audio.shape[0],
        )
        video_chunks = [
            patchify_video_latents(k[None].float().cpu(), patch)
            for k in sample.get("keyframes", [])
        ]
        x0_v = torch.cat(video_chunks + [patchify_video_latents(video[None], patch)])
        x0_a = audio.transpose(-1, -2).reshape(-1, model_config.audio_in_channels)
        valid = torch.arange(len(x0_v)) >= num_cond
        generator = torch.Generator().manual_seed(
            (int(sample.get("_seed", seed + doc)) ^ 0x5DEECE66D) % (2**63 - 1)
        )
        u = sample_noise_level(noise_config, generator=generator)
        sigma_v, sigma_a = [
            shift_noise_level(u, shift)
            for shift in (noise_config.video_shift, noise_config.audio_shift)
        ]
        # Preserve sample-local draw order, including the video rows replaced
        # by fixed-timestep conditions: base level, video, audio, conditions.
        eps_v = torch.randn(x0_v.shape, generator=generator)
        eps_a = torch.randn(x0_a.shape, generator=generator)
        noisy_v, target_v, model_t_v = linear_flow_pair(x0_v, eps_v, sigma_v)
        noisy_a, target_a, model_t_a = linear_flow_pair(x0_a, eps_a, sigma_a)
        if num_cond:
            noise_cond = torch.randn(x0_v[:num_cond].shape, generator=generator)
            noisy_v[:num_cond] = interpolate_noise(
                x0_v[:num_cond],
                noise_cond,
                clean_weight=layout.keyframe_timestep,
                noise_weight=1 - layout.keyframe_timestep,
            )
        row_t = torch.full((len(pos),), model_t_v, dtype=torch.float32)
        row_t[ai] = model_t_a
        row_t[vi[:num_cond]] = layout.keyframe_timestep
        tensors = dict(
            hidden_states=noisy_v,
            audio_hidden_states=noisy_a,
            encoder_hidden_states=text,
            position_ids=pos,
            token_tags=tags,
            video_indices=vi + offset,
            audio_indices=ai + offset,
            text_indices=ti + offset,
            video_target=target_v,
            audio_target=target_a,
            video_loss_mask=valid,
            row_t=row_t,
        )
        for name, tensor in tensors.items():
            parts[name].append(tensor)
        counts.append((len(ti), len(vi), len(ai)))
        offset += len(pos)
        text_offset += len(ti)
        bounds.append(offset)
        text_bounds.append(text_offset)
    packed = {name: torch.cat(values) for name, values in parts.items()}
    packed["timestep"], packed["timestep_indices"] = torch.unique(
        packed.pop("row_t"), sorted=True, return_inverse=True
    )
    return DiTBatch(
        **packed,
        cu_seqlens=torch.tensor(bounds, dtype=torch.int32),
        max_seqlen=max(map(sum, counts)),
        cu_seqlens_text=torch.tensor(text_bounds, dtype=torch.int32),
        max_seqlen_text=max(c[0] for c in counts),
        token_counts=tuple(counts),
        padding_tag=layout.text_tag,
    )
