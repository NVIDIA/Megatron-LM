# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Small raw tensor fixtures for DiT numerical tests, independent of data loading."""

import torch


def make_dit_sample(
    index, model_config, data_config, seed=1234, *, keyframes=False, keyframe_text_tokens=2
):
    """Create reproducible raw features, retaining the canonical fixture draw order."""
    c, d = model_config, data_config
    layout = c.data_layout
    sample_seed = (int(seed) + int(index)) % (2**63 - 1)
    generator = torch.Generator().manual_seed(sample_seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float32)

    # The fixture independently encodes the ultraVideo codec, not model configuration.
    frames = (d.frames - 5) // 17 * 5 + 2
    audio_frames = int(round(d.frames / 24 * 40))
    height, width = d.height // 16, d.width // 16
    tags = torch.full((d.text_tokens,), layout.text_tag, dtype=torch.long)
    sample = {
        "video_latent": randn(c.in_channels, frames, height, width),
        "audio_latent": randn(2, c.audio_in_channels, audio_frames).transpose(1, 2),
        "prompt_embeds": randn(d.text_tokens, c.text_dim).unsqueeze(0),
        "text_token_tags": tags,
        "_seed": sample_seed,
    }
    if keyframes:
        sample["keyframes"] = randn(2, c.in_channels, 1, height, width)
        tags[: 2 * keyframe_text_tokens] = layout.video_tag
    return sample
