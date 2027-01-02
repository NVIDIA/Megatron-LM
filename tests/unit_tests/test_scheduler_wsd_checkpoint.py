# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest

from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler


def make_scheduler(**overrides):
    kwargs = dict(
        optimizer=SimpleNamespace(param_groups=[{}]),
        init_lr=0.0,
        max_lr=1.0,
        min_lr=0.01,
        lr_warmup_steps=0,
        lr_decay_steps=100,
        lr_decay_style="WSD",
        wsd_decay_steps=40,
        lr_wsd_decay_style="cosine",
        start_wd=0.0,
        end_wd=0.0,
        wd_incr_steps=100,
        wd_incr_style="constant",
    )
    kwargs.update(overrides)
    return OptimizerParamScheduler(**kwargs)


@pytest.mark.parametrize(
    "overrides",
    [
        {"lr_decay_style": "linear", "wsd_decay_steps": None, "lr_wsd_decay_style": None},
        {"wsd_decay_steps": 20, "lr_wsd_decay_style": "linear"},
    ],
)
def test_wsd_checkpoint_restores_remaining_lr_trajectory(overrides):
    original = make_scheduler()
    original.step(80)
    resumed = make_scheduler(**overrides)
    resumed.load_state_dict(original.state_dict())

    for increment in (0, 10, 10, 1):
        original.step(increment)
        resumed.step(increment)
        assert resumed.optimizer.param_groups[0]["lr"] == pytest.approx(
            original.optimizer.param_groups[0]["lr"]
        )


def test_wsd_checkpoint_respects_override():
    original = make_scheduler()
    original.step(80)
    resumed = make_scheduler(
        wsd_decay_steps=20,
        lr_wsd_decay_style="linear",
        use_checkpoint_opt_param_scheduler=False,
        override_opt_param_scheduler=True,
    )
    resumed.load_state_dict(original.state_dict())
    assert resumed.wsd_decay_steps == 20
    assert resumed.lr_wsd_decay_style == "linear"
    assert resumed.optimizer.param_groups[0]["lr"] == 1.0


@pytest.mark.parametrize("overrides", [{"wsd_decay_steps": 20}, {"lr_wsd_decay_style": "linear"}])
def test_wsd_checkpoint_rejects_mismatch_without_override(overrides):
    resumed = make_scheduler(use_checkpoint_opt_param_scheduler=False, **overrides)
    with pytest.raises(AssertionError):
        resumed.load_state_dict(make_scheduler().state_dict())


def test_legacy_wsd_checkpoint_keeps_constructor_settings():
    original = make_scheduler()
    original.step(80)
    state = original.state_dict()
    state.pop("wsd_decay_steps", None)
    state.pop("lr_wsd_decay_style", None)
    resumed = make_scheduler(wsd_decay_steps=20, lr_wsd_decay_style="linear")
    resumed.load_state_dict(state)
    assert resumed.wsd_decay_steps == 20
    assert resumed.lr_wsd_decay_style == "linear"
    assert resumed.optimizer.param_groups[0]["lr"] == 1.0
