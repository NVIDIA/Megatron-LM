# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Timestep sampling and noise processes for diffusion-transformer training.

The sampled value is a base noise fraction u, before schedule shifting.
The linear flow path uses model time t = 1 - sigma: t=1 is clean data.
These helpers own no parameters or global RNG state.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DiTNoiseConfig:
    """Training noise policy, independent of dataset storage and model weights.

    logit_mean/std parameterize the Gaussian before sigmoid, not the mean/std
    of the final model timestep. Each audio/video document shares one base
    draw; video_shift and audio_shift map it to modality-specific noise levels.
    """

    timestep_distribution: str = "uniform"
    logit_mean: float = 0.0
    logit_std: float = 1.0
    video_shift: float = 1.0
    audio_shift: float = 1.0

    def __post_init__(self):
        """Reject unsupported distributions and non-finite schedule parameters."""
        if self.timestep_distribution not in ("uniform", "logit-normal"):
            raise ValueError("timestep_distribution must be uniform or logit-normal")
        if not math.isfinite(self.logit_mean):
            raise ValueError("logit_mean must be finite")
        if not math.isfinite(self.logit_std) or self.logit_std <= 0:
            raise ValueError("logit_std must be finite and positive")
        for name in ("video_shift", "audio_shift"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


def sample_noise_level(config: DiTNoiseConfig, *, generator: torch.Generator) -> float:
    """Draw one base noise fraction with the caller's sample-local CPU RNG.

    Uniform retains the original scalar draw exactly. Logit-normal samples
    sigmoid(logit_mean + logit_std * Z), where Z is a standard normal draw.
    """
    if config.timestep_distribution == "uniform":
        return torch.rand((), generator=generator).item()
    # Keep the draw separate from its affine transform. Promoting the scalar
    # prevents finite Python parameters from becoming opposing float32
    # infinities and producing NaN before sigmoid.
    z = torch.randn((), generator=generator).double()
    return torch.sigmoid(config.logit_mean + config.logit_std * z).item()


def shift_noise_level(u: float, shift: float) -> float:
    """Map a base noise fraction to sigma, preserving the linear-flow schedule."""
    if not math.isfinite(u) or not 0 <= u <= 1:
        raise ValueError("Base noise fraction must be finite and in [0, 1]")
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("Noise shift must be finite and positive")
    # Sigmoid can saturate at an endpoint. Avoid cancellation in the
    # denominator at u=1 for very small positive shifts.
    if u in (0, 1):
        return float(u)
    return shift * u / (1 + (shift - 1) * u)


def interpolate_noise(
    clean: torch.Tensor, noise: torch.Tensor, *, clean_weight: float, noise_weight: float
) -> torch.Tensor:
    """Mix clean features and noise using explicit coefficients.

    Explicit coefficients retain the original arithmetic for fixed-timestep
    conditions, without converting their model time to sigma and back.
    """
    if clean.shape != noise.shape or clean.dtype != noise.dtype or clean.device != noise.device:
        raise ValueError("Clean features and noise must have the same shape, dtype and device")
    for name, value in (("clean_weight", clean_weight), ("noise_weight", noise_weight)):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and in [0, 1]")
    return clean_weight * clean + noise_weight * noise


def linear_flow_pair(
    clean: torch.Tensor, noise: torch.Tensor, sigma: float
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return noisy input, velocity target and clean-directed model time.

    x = (1 - sigma) * clean + sigma * noise
    target = clean - noise = dx/dt, with t = 1 - sigma.
    Noise is supplied by the caller so multimodal draw ordering stays explicit.
    """
    model_t = 1 - sigma
    noisy = interpolate_noise(clean, noise, clean_weight=model_t, noise_weight=sigma)
    return noisy, clean - noise, model_t
