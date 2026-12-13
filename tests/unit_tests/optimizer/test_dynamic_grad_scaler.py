# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for DynamicGradScaler FP32 overflow protection."""

import pytest
import torch

from megatron.core.optimizer.grad_scaler import DynamicGradScaler


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dynamic_grad_scaler_does_not_overflow_to_inf():
    """Growth must not overflow _scale to inf, and backoff must remain recoverable."""
    initial_scale = 2.0**127
    scaler = DynamicGradScaler(
        initial_scale=initial_scale,
        min_scale=1.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=1,
        hysteresis=1,
    )

    # Attempting to grow past FP32 max (~3.4e38) must keep _scale finite.
    scaler.update(found_inf=False)
    assert torch.isfinite(scaler.scale).all()
    assert scaler.scale.item() == pytest.approx(initial_scale)
    assert scaler.inv_scale.item() > 0.0

    # Backoff after an overflow must reduce the scale normally.
    scaler.update(found_inf=True)
    assert torch.isfinite(scaler.scale).all()
    assert scaler.scale.item() == pytest.approx(initial_scale * 0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dynamic_grad_scaler_normal_growth_and_backoff():
    """Normal finite growth and backoff behavior is preserved."""
    scaler = DynamicGradScaler(
        initial_scale=1024.0,
        min_scale=1.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=2,
        hysteresis=2,
    )

    scaler.update(found_inf=False)
    assert scaler.scale.item() == pytest.approx(1024.0)
    scaler.update(found_inf=False)
    assert scaler.scale.item() == pytest.approx(2048.0)

    # First inf decrements hysteresis without backing off.
    scaler.update(found_inf=True)
    assert scaler.scale.item() == pytest.approx(2048.0)
    # Second consecutive inf backs off.
    scaler.update(found_inf=True)
    assert scaler.scale.item() == pytest.approx(1024.0)
