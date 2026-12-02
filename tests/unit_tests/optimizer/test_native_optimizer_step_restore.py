# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU contract for the per-parameter step that the distributed optimizer restores on the
native torch.optim fallback (no TE or Apex).

torch.optim Adam/AdamW increments ``state[param]["step"]`` in place, so every parameter must
own its step tensor after a load, or a step shared by N parameters advances N times per
optimizer step and skews Adam's bias correction.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.optimizer import distrib_optimizer
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

NUMELS = (6, 10)


def _make_dist_opt(foreach):
    params = [torch.nn.Parameter(torch.ones(n)) for n in NUMELS]
    optimizer = torch.optim.AdamW(params, lr=1e-2, foreach=foreach)
    return SimpleNamespace(
        optimizer=optimizer,
        ddp_config=SimpleNamespace(use_megatron_fsdp=False),
        config=SimpleNamespace(use_precision_aware_optimizer_no_fp8_or_ds_fp8=False, fp16=False),
        grad_scaler=None,
        optimizer_state_keys=("exp_avg", "exp_avg_sq"),
        _get_state_key_dtype=lambda key: torch.float32,
        gbuf_ranges=[
            {torch.float32: [{"param_map": {p: {"gbuf_world": range(p.numel())} for p in params}}]}
        ],
        model_param_group_index_map={p: (0, i) for i, p in enumerate(params)},
    )


def _train(dist_opt, num_steps):
    for _ in range(num_steps):
        for p in dist_opt.optimizer.param_groups[0]["params"]:
            p.grad = torch.ones_like(p)
        dist_opt.optimizer.step()


def _steps(dist_opt):
    state = dist_opt.optimizer.state
    return [state[p]["step"].item() for p in dist_opt.optimizer.param_groups[0]["params"]]


@pytest.mark.parametrize("allocated", [True, False], ids=["existing_state", "fresh_state"])
@pytest.mark.parametrize("foreach", [False, True])
def test_restored_step_advances_once_per_optimizer_step(foreach, allocated, monkeypatch):
    monkeypatch.setattr(distrib_optimizer, "HAVE_APEX_OR_TE", False)
    # load_state_dict allocates the state of a fresh optimizer on the current CUDA device.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")

    source = _make_dist_opt(foreach)
    _train(source, num_steps=3)
    saved = DistributedOptimizer.state_dict(source)

    target = _make_dist_opt(foreach)
    if allocated:
        _train(target, num_steps=1)
    DistributedOptimizer.load_state_dict(target, saved)
    assert _steps(target) == [3.0, 3.0]

    first, second = target.optimizer.param_groups[0]["params"]
    assert target.optimizer.state[first]["step"] is not target.optimizer.state[second]["step"]
    _train(target, num_steps=1)
    assert _steps(target) == [4.0, 4.0]
