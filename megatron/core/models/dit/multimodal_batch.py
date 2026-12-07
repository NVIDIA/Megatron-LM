# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Packed multimodal flow inputs with coordinate metadata and clean references.

Representation equations follow SandAI's Apache-2.0 inference data proxies:
https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61/inference/pipeline
This is an independent training implementation; the public release does not
specify the original training distribution or distillation objective.
"""

from collections import defaultdict

import torch

from .batch import DiTBatch
from .noise import linear_flow_pair, sample_noise_level, shift_noise_level


def _features(value, name, ndim, width=None):
    if not isinstance(value, torch.Tensor) or value.ndim != ndim:
        raise ValueError(f"{name} must be a rank-{ndim} tensor")
    if not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite floating-point features")
    if width is not None and value.shape[-1] != width:
        raise ValueError(f"{name} feature width must be {width}")
    return value.detach().float().cpu()


def _video_rows(value, config, name="video_latent"):
    value = _features(value, name, 4)
    if value.shape[0] != config.in_channels or min(value.shape[1:]) < 1:
        raise ValueError(f"{name} must be [in_channels, T, H, W] with positive grid dimensions")
    if tuple(config.patch_size) != (1, 1, 1):
        raise ValueError("This coordinate protocol requires the released unit patch size")
    return value.permute(1, 2, 3, 0).reshape(-1, config.in_channels), tuple(value.shape[1:])


def _audio_rows(value, config, name="audio_latent"):
    if value is None:
        return torch.empty(0, config.audio_in_channels)
    if isinstance(value, torch.Tensor) and value.ndim == 3 and value.shape[0] == 1:
        value = value.squeeze(0)
    return _features(value, name, 2, config.audio_in_channels)


def _coordinates(shape, reference=None, offset=(0, 0, 0)):
    reference = shape if reference is None else reference
    axes = [torch.arange(size, dtype=torch.float32) + shift for size, shift in zip(shape, offset)]
    xyz = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    metadata = torch.tensor((*shape, *reference), dtype=torch.float32).expand(len(xyz), -1)
    return torch.cat((xyz, metadata), dim=-1)


def _audio_coordinates(length):
    return _coordinates((length, 1, 1), ((length - 1) // 8 + 1, 1, 1))


def prepare_multistream_batch(samples, model_config, *, noise_config, seed=0):
    """Build time-conditioned video/audio flow inputs with optional clean images."""
    if not samples:
        raise ValueError("Cannot pack an empty DiT batch")
    config = model_config
    parts = defaultdict(list)
    boundaries, text_boundaries, counts, grids = [0], [0], [], []
    for document, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError("DiT samples must be dictionaries")
        video, grid = _video_rows(sample.get("video_latent"), config)
        audio = _audio_rows(sample.get("audio_latent"), config)
        text = sample.get("prompt_embeds")
        if isinstance(text, torch.Tensor) and text.ndim == 3 and text.shape[0] == 1:
            text = text.squeeze(0)
        text = _features(text, "prompt_embeds", 2, config.text_dim)
        if len(text) == 0 or len(audio) == 0:
            raise ValueError("The main multimodal model requires nonempty text and audio")
        if (
            "keyframes" in sample
            or "text_token_tags" in sample
            and not (sample["text_token_tags"] == 2).all()
        ):
            raise ValueError(
                "Use separately encoded reference images, not another codec's keyframes"
            )

        generator = torch.Generator().manual_seed(
            (int(sample.get("_seed", seed + document)) ^ 0x5DEECE66D) % (2**63 - 1)
        )
        u = sample_noise_level(noise_config, generator=generator)
        sigma_v = shift_noise_level(u, noise_config.video_shift)
        sigma_a = shift_noise_level(u, noise_config.audio_shift)
        noisy_v, clean_velocity_v, _ = linear_flow_pair(
            video, torch.randn(video.shape, generator=generator), sigma_v
        )
        noisy_a, clean_velocity_a, _ = linear_flow_pair(
            audio, torch.randn(audio.shape, generator=generator), sigma_a
        )
        velocity_v, velocity_a = -clean_velocity_v, -clean_velocity_a
        video_rows, audio_rows, text_rows = [noisy_v], [noisy_a], [text]
        video_targets, audio_targets = [velocity_v], [velocity_a]
        video_masks = [torch.ones(len(video), dtype=torch.bool)]
        coords = [
            _coordinates(grid),
            _audio_coordinates(len(audio)),
            _coordinates((len(text), 1, 1), (1, 1, 1), (-len(text), 0, 0)),
        ]
        tags = [
            torch.full((len(video),), 0, dtype=torch.long),
            torch.full((len(audio),), 1, dtype=torch.long),
            torch.full((len(text),), 2, dtype=torch.long),
        ]
        times = [
            torch.full((len(video),), sigma_v),
            torch.full((len(audio),), sigma_a),
            torch.zeros(len(text)),
        ]

        def reference(rows, tag, positions):
            coords.append(positions)
            tags.append(torch.full((len(rows),), tag, dtype=torch.long))
            times.append(torch.zeros(len(rows)))
            if tag == 0:
                video_rows.append(rows)
                video_targets.append(torch.zeros_like(rows))
                video_masks.append(torch.zeros(len(rows), dtype=torch.bool))
            else:
                text_rows.append(rows)

        images = sample.get("ref_image_latents", ())
        special = sample.get("ref_image_special_tokens")
        if len(images):
            special = _features(special, "ref_image_special_tokens", 2, config.text_dim)
            if len(special) != len(images):
                raise ValueError("Each reference image needs one encoded special text token")
        elif special is not None and len(special):
            raise ValueError("Reference special tokens require matching image latents")
        for image_index, image in enumerate(images):
            rows, image_grid = _video_rows(image, config, "ref_image_latents")
            if image_grid[0] != 1:
                raise ValueError("Reference images must contain one latent frame")
            _, height, width = image_grid
            ref_offset = grid[0] + 2 + image_index
            reference(
                special[image_index : image_index + 1],
                2,
                torch.tensor(
                    [[ref_offset, -1, -1, 1, height, width, 1, height, width]], dtype=torch.float32
                ),
            )
            reference(rows, 0, _coordinates(image_grid, offset=(ref_offset, 0, 0)))

        tags = torch.cat(tags)
        offset = boundaries[-1]
        tensors = {
            "hidden_states": torch.cat(video_rows),
            "audio_hidden_states": torch.cat(audio_rows),
            "encoder_hidden_states": torch.cat(text_rows),
            "video_target": torch.cat(video_targets),
            "audio_target": torch.cat(audio_targets),
            "video_loss_mask": torch.cat(video_masks),
            "position_ids": torch.cat(coords),
            "token_tags": tags,
            "video_indices": (tags == 0).nonzero(as_tuple=True)[0] + offset,
            "audio_indices": (tags == 1).nonzero(as_tuple=True)[0] + offset,
            "text_indices": (tags == 2).nonzero(as_tuple=True)[0] + offset,
            "per_token_timesteps": torch.cat(times),
        }
        for key, value in tensors.items():
            parts[key].append(value)
        nv, na, nt = (
            len(tensors[name])
            for name in ("hidden_states", "audio_hidden_states", "encoder_hidden_states")
        )
        counts.append((nt, nv, na))
        grids.append(grid)
        boundaries.append(offset + len(tags))
        text_boundaries.append(text_boundaries[-1] + nt)
    packed = {key: torch.cat(values) for key, values in parts.items()}
    packed["timestep"], packed["timestep_indices"] = torch.unique(
        packed["per_token_timesteps"], sorted=True, return_inverse=True
    )
    return DiTBatch(
        **packed,
        cu_seqlens=torch.tensor(boundaries, dtype=torch.int32),
        max_seqlen=max(map(sum, counts)),
        cu_seqlens_text=torch.tensor(text_boundaries, dtype=torch.int32),
        max_seqlen_text=max(count[0] for count in counts),
        token_counts=tuple(counts),
        video_grid_shapes=tuple(grids),
        global_token_indices=torch.arange(boundaries[-1]),
        padding_tag=2,
    )
