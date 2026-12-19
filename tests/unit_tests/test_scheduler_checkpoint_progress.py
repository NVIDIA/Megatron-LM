# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler


@pytest.mark.parametrize("progress_key", ["num_steps", "num_iters"])
@pytest.mark.parametrize("tensor_lr", [False, True])
def test_loading_scheduler_replaces_progress(progress_key, tensor_lr):
    lr = torch.tensor(0.0) if tensor_lr else 0.0
    optimizer = SimpleNamespace(param_groups=[{"lr": lr}])
    scheduler = OptimizerParamScheduler(
        optimizer=optimizer,
        init_lr=0.0,
        max_lr=1.0,
        min_lr=0.0,
        lr_warmup_steps=0,
        lr_decay_steps=100,
        lr_decay_style="linear",
        start_wd=0.0,
        end_wd=0.0,
        wd_incr_steps=100,
        wd_incr_style="constant",
    )
    scheduler.step(40)
    state = scheduler.state_dict()
    if progress_key == "num_iters":
        state[progress_key] = state.pop("num_steps")
    scheduler.step(5)

    for _ in range(2):
        scheduler.load_state_dict(state)
        assert scheduler.num_steps == 40
        assert float(optimizer.param_groups[0]["lr"]) == pytest.approx(0.6)
        if tensor_lr:
            assert optimizer.param_groups[0]["lr"] is lr

    scheduler.step(10)
    assert scheduler.num_steps == 50
    assert float(optimizer.param_groups[0]["lr"]) == pytest.approx(0.5)
