# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.optimizer.grad_scaler import ConstantGradScaler, DynamicGradScaler

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_dynamic_grad_scaler_growth_overflow_stays_finite_and_recovers():
    scaler = DynamicGradScaler(
        initial_scale=2.0**127,
        min_scale=1.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=1,
        hysteresis=1,
    )

    # Repeated growth attempts near FP32 max must not overflow _scale to inf.
    for _ in range(3):
        scaler.update(found_inf=False)
        assert torch.isfinite(scaler.scale).all()
        assert scaler.scale.item() == pytest.approx(2.0**127)
        assert torch.isfinite(scaler.inv_scale).all()
        assert scaler.inv_scale.item() > 0.0

    # Backoff must still reduce the scale normally rather than staying trapped at inf.
    scaler.update(found_inf=True)
    assert torch.isfinite(scaler.scale).all()
    assert scaler.scale.item() == pytest.approx(2.0**126)
    assert scaler.inv_scale.item() == pytest.approx(2.0**-126)


def test_dynamic_grad_scaler_non_power_of_two_overflow_guard():
    initial_scale = 2.0e38
    scaler = DynamicGradScaler(
        initial_scale=initial_scale,
        min_scale=1.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=2,
        hysteresis=2,
    )

    # Trigger one inf before growth to verify hysteresis tracker still resets on growth interval.
    scaler.update(found_inf=True)
    assert scaler._hysteresis_tracker == 1
    assert scaler._growth_tracker == 0

    scaler.update(found_inf=False)
    assert scaler._growth_tracker == 1
    scaler.update(found_inf=False)
    assert scaler._growth_tracker == 0
    assert scaler._hysteresis_tracker == 2
    assert torch.isfinite(scaler.scale).all()
    assert scaler.scale.item() == pytest.approx(initial_scale)

    # Two consecutive infs (hysteresis=2) should back off cleanly.
    scaler.update(found_inf=True)
    assert scaler.scale.item() == pytest.approx(initial_scale)
    scaler.update(found_inf=True)
    assert scaler.scale.item() == pytest.approx(initial_scale * 0.5)


def test_dynamic_grad_scaler_normal_growth_backoff_and_state_dict():
    scaler = DynamicGradScaler(
        initial_scale=4.0,
        min_scale=2.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=2,
        hysteresis=1,
    )

    scaler.update(found_inf=False)
    assert scaler.scale.item() == 4.0
    scaler.update(found_inf=False)
    assert scaler.scale.item() == 8.0

    state = scaler.state_dict()
    restored = DynamicGradScaler(
        initial_scale=1.0,
        min_scale=1.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=2,
        hysteresis=1,
    )
    restored.load_state_dict(state)
    assert restored.scale.item() == 8.0

    # Backoff clamps at min_scale.
    scaler.update(found_inf=True)
    assert scaler.scale.item() == 4.0
    scaler.update(found_inf=True)
    assert scaler.scale.item() == 2.0
    scaler.update(found_inf=True)
    assert scaler.scale.item() == 2.0


def test_constant_grad_scaler_unchanged():
    scaler = ConstantGradScaler(initial_scale=16.0)
    scaler.update(found_inf=True)
    scaler.update(found_inf=False)
    assert scaler.scale.item() == 16.0
    assert scaler.inv_scale.item() == pytest.approx(1.0 / 16.0)
