# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for Megatron-FSDP v2 optimizer state initialization and exception recovery."""

import pytest
import torch
from torch import nn

import megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.optimizer as opt_mod
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.optimizer import (
    fully_shard_optimizer,
    init_optimizer_state,
)


class _MixedGradParam(nn.Parameter):
    """Parameter subclass exposing a grad_dtype attribute that enforces grad dtype match."""

    def __new__(cls, data: torch.Tensor, grad_dtype: torch.dtype):
        obj = super().__new__(cls, data, requires_grad=True)
        obj._grad_dtype = grad_dtype
        obj._mixed_grad = None
        return obj

    @property
    def grad_dtype(self) -> torch.dtype:
        return self._grad_dtype

    @grad_dtype.setter
    def grad_dtype(self, value: torch.dtype) -> None:
        if self._mixed_grad is not None and self._mixed_grad.dtype != value:
            raise RuntimeError("cannot change grad_dtype while a mismatched grad is attached")
        self._grad_dtype = value

    @property
    def grad(self):
        return self._mixed_grad

    @grad.setter
    def grad(self, value) -> None:
        if value is not None and value.dtype != self._grad_dtype:
            raise RuntimeError(f"grad dtype {value.dtype} != grad_dtype {self._grad_dtype}")
        self._mixed_grad = value


@pytest.mark.parametrize(
    "optimizer_factory",
    [
        lambda params: torch.optim.AdamW(params, lr=0.1, weight_decay=0.1),
        lambda params: torch.optim.AdamW(
            params, lr=torch.tensor(0.1, device=params[0].device), weight_decay=0.1
        ),
        lambda params: torch.optim.SGD(params, lr=0.1, momentum=0.9, weight_decay=0.1),
    ],
    ids=["adamw", "adamw_tensor_lr", "sgd_momentum_wd"],
)
def test_init_optimizer_state_zero_weight_perturbation(optimizer_factory):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = [nn.Parameter(torch.randn(8, 8, device=device)) for _ in range(3)]
    before = [p.detach().clone() for p in params]
    opt = optimizer_factory(params)
    orig_lr = opt.param_groups[0]["lr"]
    orig_wd = opt.param_groups[0]["weight_decay"]

    init_optimizer_state(opt)

    for p, b in zip(params, before):
        torch.testing.assert_close(p.detach(), b, rtol=0, atol=0)
        assert opt.state.get(p), "expected optimizer state to be initialized"
        assert p.grad is None
    if isinstance(orig_lr, torch.Tensor):
        torch.testing.assert_close(opt.param_groups[0]["lr"], orig_lr, rtol=0, atol=0)
    else:
        assert opt.param_groups[0]["lr"] == orig_lr
    assert opt.param_groups[0]["weight_decay"] == orig_wd


def test_init_optimizer_state_initializes_partial_and_empty_dict_entries():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = [nn.Parameter(torch.ones(8, device=device) * (i + 1)) for i in range(4)]
    opt = torch.optim.AdamW(params, lr=0.1, weight_decay=0.1)

    # Initialize params[0] and params[1] via a real step.
    params[0].grad = torch.ones_like(params[0])
    params[1].grad = torch.ones_like(params[1])
    opt.step()
    opt.zero_grad()

    # Leave an empty defaultdict entry on params[2] and no entry on params[3].
    _ = opt.state[params[2]]
    assert opt.state[params[2]] == {}
    assert params[3] not in opt.state

    step_0_before = opt.state[params[0]]["step"].clone()
    before = [p.detach().clone() for p in params]

    init_optimizer_state(opt)

    for p, b in zip(params, before):
        torch.testing.assert_close(p.detach(), b, rtol=0, atol=0)
        assert opt.state.get(p), "all params must have non-empty state after init_optimizer_state"
    # Already-initialized parameter's step counter must not advance.
    torch.testing.assert_close(opt.state[params[0]]["step"], step_0_before, rtol=0, atol=0)


def test_init_optimizer_state_preserves_live_grads():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = [nn.Parameter(torch.ones(8, device=device)) for _ in range(4)]
    opt = torch.optim.AdamW(params, lr=0.1, weight_decay=0.1)
    live_grads = [torch.full_like(p, float(i + 1)) for i, p in enumerate(params)]
    for p, g in zip(params, live_grads):
        p.grad = g
    before = [p.detach().clone() for p in params]

    init_optimizer_state(opt)

    for p, b, g in zip(params, before, live_grads):
        torch.testing.assert_close(p.detach(), b, rtol=0, atol=0)
        assert p.grad is g
        torch.testing.assert_close(p.grad, g, rtol=0, atol=0)
        assert opt.state.get(p)


def test_fully_shard_optimizer_recovers_casted_grads_on_step_exception(monkeypatch):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    monkeypatch.setattr(opt_mod, "get_containing_parameter_group", lambda _p: object())
    monkeypatch.setattr(opt_mod, "sync_model_weights_from_main_weights", lambda _params: None)

    p_mp = _MixedGradParam(torch.ones(8, device=device, dtype=torch.float32), torch.bfloat16)
    orig_grad = torch.ones(8, device=device, dtype=torch.bfloat16)
    p_mp.grad = orig_grad

    class _FlakyAdamW(torch.optim.AdamW):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.fail_once = True

        def step(self, closure=None):
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("transient step failure")
            return super().step(closure=closure)

    opt = _FlakyAdamW([p_mp], lr=1e-2)
    fully_shard_optimizer(opt)

    with pytest.raises(RuntimeError, match="transient step failure"):
        opt.step()

    assert p_mp.grad_dtype == torch.bfloat16
    assert p_mp.grad is orig_grad
    assert p_mp.grad.dtype == torch.bfloat16

    # Subsequent step must succeed cleanly without AssertionError on stale casted_grads.
    before = p_mp.detach().clone()
    opt.step()
    assert p_mp.grad_dtype == torch.bfloat16
    assert p_mp.grad is orig_grad
    assert not torch.equal(p_mp.detach(), before)


def test_fully_shard_optimizer_recovers_on_midway_pre_hook_failure(monkeypatch):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    monkeypatch.setattr(opt_mod, "get_containing_parameter_group", lambda _p: object())
    monkeypatch.setattr(opt_mod, "sync_model_weights_from_main_weights", lambda _params: None)

    p_first = _MixedGradParam(torch.ones(8, device=device, dtype=torch.float32), torch.bfloat16)
    orig_grad = torch.ones(8, device=device, dtype=torch.bfloat16)
    p_first.grad = orig_grad

    opt = torch.optim.AdamW([p_first], lr=1e-2)
    fully_shard_optimizer(opt)

    # Inject a bad non-Parameter entry after p_first so step_pre_hook fails after casting p_first.
    bad_tensor = torch.ones(8, device=device)
    opt.param_groups[0]["params"].append(bad_tensor)
    with pytest.raises(TypeError, match="nn.Parameter"):
        opt.step()

    assert p_first.grad_dtype == torch.bfloat16
    assert p_first.grad is orig_grad
    assert p_first.grad.dtype == torch.bfloat16

    # Removing the bad entry allows subsequent steps to succeed.
    opt.param_groups[0]["params"].pop()
    opt.step()
    assert p_first.grad_dtype == torch.bfloat16
    assert p_first.grad is orig_grad


def test_init_optimizer_state_with_fully_shard_optimizer_mixed_grad_dtype(monkeypatch):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    monkeypatch.setattr(opt_mod, "get_containing_parameter_group", lambda _p: object())
    monkeypatch.setattr(opt_mod, "sync_model_weights_from_main_weights", lambda _params: None)

    p_mp = _MixedGradParam(torch.ones(8, device=device, dtype=torch.float32), torch.bfloat16)
    before = p_mp.detach().clone()
    opt = torch.optim.AdamW([p_mp], lr=0.1, weight_decay=0.1)
    fully_shard_optimizer(opt)

    init_optimizer_state(opt)

    torch.testing.assert_close(p_mp.detach(), before, rtol=0, atol=0)
    assert p_mp.grad is None
    assert p_mp.grad_dtype == torch.bfloat16
    assert opt.state.get(p_mp)
