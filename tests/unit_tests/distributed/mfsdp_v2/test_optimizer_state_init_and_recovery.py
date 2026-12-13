# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for MFSDP v2 ``init_optimizer_state`` and ``fully_shard_optimizer`` recovery."""

import weakref

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Partial, Replicate, Shard

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    Placements,
    PrefetchOrder,
    RuntimePolicy,
    fully_shard,
    fully_shard_context,
    fully_shard_optimizer,
    init_optimizer_state,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import (
    _CONTAINING_PARAMETER_GROUP_ATTR,
    get_containing_parameter_group,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.mixed_precision import MixedPrecisionPolicy


class _TwoLinear(nn.Module):
    """Two separately shardable linear layers."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run two linear layers with a ReLU between them."""
        return self.fc2(torch.relu(self.fc1(x)))


class _MixedGradParam(nn.Parameter):
    """Parameter subclass permitting a lower-precision ``.grad`` for hook-recovery testing."""

    @property
    def grad(self):
        """Return the stored gradient tensor."""
        return self.__dict__.get("_custom_grad", None)

    @grad.setter
    def grad(self, value) -> None:
        """Store a gradient tensor without enforcing identical dtype."""
        self.__dict__["_custom_grad"] = value


class _DummyFSDPGroup:
    """Minimal stand-in parameter group for single-GPU hook exception tests."""

    def sync_model_weight_from_main_weight(self) -> None:
        """Record a no-op compute-weight sync."""
        self.sync_calls = getattr(self, "sync_calls", 0) + 1


def _attach_dummy_group(param: nn.Parameter) -> _DummyFSDPGroup:
    """Attach a weak FSDP parameter-group backedge to ``param``."""
    group = _DummyFSDPGroup()
    setattr(param, _CONTAINING_PARAMETER_GROUP_ATTR, weakref.ref(group))
    return group


def _default_placements() -> Placements:
    """Return 1-D ZeRO-3 placements."""
    return Placements(dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)])


def test_init_optimizer_state_preserves_weights_and_grads_single_gpu():
    """``init_optimizer_state`` must not decay weights or step/wipe live gradients."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    p1 = nn.Parameter(torch.randn(8, 8, device=device, dtype=torch.float32))
    p2 = nn.Parameter(torch.randn(8, 8, device=device, dtype=torch.float32))
    p1_before = p1.detach().clone()
    p2_before = p2.detach().clone()

    # Pre-existing live gradient on p1; p2 has no gradient yet.
    live_grad = torch.randn_like(p1)
    p1.grad = live_grad.clone()

    # Exercise both float lr and 0-D tensor lr (capturable / CUDA-graph style).
    tensor_lr = torch.tensor(0.1, device=device)
    opt = torch.optim.AdamW(
        [
            {"params": [p1], "lr": 0.1, "weight_decay": 0.2},
            {"params": [p2], "lr": tensor_lr, "weight_decay": 0.2},
        ]
    )

    init_optimizer_state(opt)

    assert torch.equal(p1.detach(), p1_before)
    assert torch.equal(p2.detach(), p2_before)
    assert p1 in opt.state and opt.state[p1]
    assert p2 in opt.state and opt.state[p2]
    assert opt.param_groups[0]["lr"] == 0.1
    assert opt.param_groups[0]["weight_decay"] == 0.2
    assert opt.param_groups[1]["lr"] is tensor_lr
    assert opt.param_groups[1]["weight_decay"] == 0.2
    assert p1.grad is not None and torch.equal(p1.grad, live_grad)
    assert p2.grad is None


def test_init_optimizer_state_completes_partial_state_without_disturbing_existing():
    """Partial state initialization must materialize only missing parameters."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1)
    p1 = nn.Parameter(torch.randn(8, 8, device=device, dtype=torch.float32))
    p2 = nn.Parameter(torch.randn(8, 8, device=device, dtype=torch.float32))
    opt = torch.optim.AdamW([p1, p2], lr=0.05, weight_decay=0.1)

    # Step only p1 so optimizer.state is non-empty while p2 is still uninitialized.
    p1.grad = torch.ones_like(p1)
    opt.step()
    opt.zero_grad(set_to_none=True)
    # Also simulate an accidental empty defaultdict lookup on p2.
    _ = opt.state[p2]
    assert p2 in opt.state and not opt.state[p2]

    p1_before = p1.detach().clone()
    p2_before = p2.detach().clone()
    p1_step_before = opt.state[p1]["step"].clone()
    p1_exp_avg_before = opt.state[p1]["exp_avg"].clone()

    init_optimizer_state(opt)

    assert torch.equal(p1.detach(), p1_before)
    assert torch.equal(p2.detach(), p2_before)
    assert torch.equal(opt.state[p1]["step"], p1_step_before)
    assert torch.equal(opt.state[p1]["exp_avg"], p1_exp_avg_before)
    assert opt.state[p2] and "exp_avg" in opt.state[p2] and "exp_avg_sq" in opt.state[p2]


def test_fully_shard_optimizer_restores_grads_after_step_exception():
    """An exception inside ``step()`` must restore ``grad_dtype`` and never poison later steps."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    param = _MixedGradParam(torch.ones(8, device=device, dtype=torch.float32))
    orig_grad = torch.full((8,), 2.0, device=device, dtype=torch.bfloat16)
    param.grad_dtype = torch.bfloat16
    param.grad = orig_grad
    group = _attach_dummy_group(param)

    class _TransientFailingSGD(torch.optim.SGD):
        """SGD subclass that raises once on its first ``step()`` call."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.should_fail = True

        def step(self, closure=None):
            """Fail on the first step, then behave like normal SGD."""
            if self.should_fail:
                self.should_fail = False
                raise RuntimeError("transient step failure")
            return super().step(closure)

    opt = _TransientFailingSGD([param], lr=0.1)
    events: list[str] = []
    opt.register_step_pre_hook(lambda _o, _a, _k: events.append("pre_before"))
    fully_shard_optimizer(opt)
    opt.register_step_post_hook(lambda _o, _a, _k: events.append("post_after"))

    with pytest.raises(RuntimeError, match="transient step failure"):
        opt.step()

    # Original grad and grad_dtype must be restored immediately; compute weights not synced.
    assert param.grad_dtype == torch.bfloat16
    assert param.grad is orig_grad
    assert getattr(group, "sync_calls", 0) == 0

    # Next step must succeed cleanly without AssertionError, restore grads, and run hooks in order.
    events.clear()
    opt.step()
    assert param.grad_dtype == torch.bfloat16
    assert param.grad is orig_grad
    assert getattr(group, "sync_calls", 0) == 1
    assert events == ["pre_before", "post_after"]
    torch.testing.assert_close(param.detach(), torch.full((8,), 0.8, device=device))


def test_fully_shard_optimizer_restores_grads_after_pre_hook_exception():
    """A mid-loop failure in ``step_pre_hook`` must roll back already-cast gradients."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    param = _MixedGradParam(torch.ones(4, device=device, dtype=torch.float32))
    orig_grad = torch.ones(4, device=device, dtype=torch.bfloat16)
    param.grad_dtype = torch.bfloat16
    param.grad = orig_grad
    group = _attach_dummy_group(param)
    # Keep strong reference to dummy group for the lifetime of the test.
    assert get_containing_parameter_group(param) is group

    bad_tensor = torch.ones(4, device=device, dtype=torch.float32)
    opt = torch.optim.SGD([param, bad_tensor], lr=0.1)
    fully_shard_optimizer(opt)

    with pytest.raises(TypeError, match="nn.Parameter"):
        opt.step()

    assert param.grad_dtype == torch.bfloat16
    assert param.grad is orig_grad

    # Replacing the invalid tensor lets subsequent steps succeed cleanly.
    opt.param_groups[0]["params"] = [param]
    opt.step()
    assert param.grad_dtype == torch.bfloat16
    assert param.grad is orig_grad
    torch.testing.assert_close(param.detach(), torch.full((4,), 0.9, device=device))


def test_distributed_init_optimizer_state_preserves_fsdp_weights_and_completes_partial():
    """Distributed MFSDP v2 test: weight preservation + partial-state init across all DP ranks."""
    if not dist.is_initialized():
        pytest.skip("Requires torch.distributed process group.")

    world_size = dist.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device())
    mesh = init_device_mesh("cuda", (world_size,))
    mp = MixedPrecisionPolicy(main_params_dtype=torch.float32, main_grads_dtype=torch.float32)

    # 1. Bitwise weight preservation on both main_weight and model_weight under AdamW(wd > 0).
    torch.manual_seed(2026)
    model = _TwoLinear().to(device=device, dtype=torch.bfloat16)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(
            model.fc1, mesh=mesh, placements=_default_placements(), mixed_precision_policy=mp
        )
        fully_shard(
            model.fc2, mesh=mesh, placements=_default_placements(), mixed_precision_policy=mp
        )

    opt = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.1)
    fully_shard_optimizer(opt)

    before_main = [p.to_local().detach().clone() for p in model.parameters()]
    groups = [g for mod in (model.fc1, model.fc2) for g in mod.parameter_groups]
    before_comp = [g.model_weight.local_buffer.detach().clone() for g in groups]

    init_optimizer_state(opt)

    for param, expected in zip(model.parameters(), before_main):
        assert torch.equal(param.to_local().detach(), expected)
        assert opt.state.get(param)
    for group, expected in zip(groups, before_comp):
        assert torch.equal(group.model_weight.local_buffer.detach(), expected)

    # 2. Partial-state initialization across FSDP units leaves stepped unit untouched.
    torch.manual_seed(2026)
    model2 = _TwoLinear().to(device=device, dtype=torch.bfloat16)
    policy = RuntimePolicy(prefetch_order=PrefetchOrder.RECORDED)
    with fully_shard_context(FsdpContext(device=device, runtime_policy=policy)):
        fully_shard(
            model2.fc1, mesh=mesh, placements=_default_placements(), mixed_precision_policy=mp
        )
        fully_shard(
            model2.fc2, mesh=mesh, placements=_default_placements(), mixed_precision_policy=mp
        )
    opt2 = torch.optim.AdamW(model2.parameters(), lr=0.01, weight_decay=0.05)
    fully_shard_optimizer(opt2)

    x = torch.randn(4, 8, device=device, dtype=torch.bfloat16)
    model2.fc1(x).sum().backward()
    opt2.step()
    opt2.zero_grad(set_to_none=True)

    fc1_params = list(model2.fc1.parameters())
    fc2_params = list(model2.fc2.parameters())
    fc1_steps_before = [opt2.state[p]["step"].clone() for p in fc1_params]
    fc2_weights_before = [p.to_local().detach().clone() for p in fc2_params]

    init_optimizer_state(opt2)

    for p, step_before in zip(fc1_params, fc1_steps_before):
        assert torch.equal(opt2.state[p]["step"], step_before)
    for p, weight_before in zip(fc2_params, fc2_weights_before):
        assert torch.equal(p.to_local().detach(), weight_before)
        assert opt2.state.get(p)


def test_distributed_2d_hsdp_init_optimizer_state_bitwise_preservation():
    """Verify 2-D HSDP (outer x inner, e.g. 2x8 on 16xH200 IB NDR) preserves weights bitwise."""
    if not dist.is_initialized():
        pytest.skip("Requires torch.distributed process group.")
    world_size = dist.get_world_size()
    if world_size < 4 or world_size % 2 != 0:
        pytest.skip("Requires an even world size >= 4 for 2-D HSDP.")

    inner_size = 8 if world_size >= 16 and world_size % 8 == 0 else 2
    outer_size = world_size // inner_size
    device = torch.device("cuda", torch.cuda.current_device())
    mesh = init_device_mesh("cuda", (outer_size, inner_size))
    placements = Placements(
        dp_axes=[0, 1],
        parameter=[Replicate(), Shard(0)],
        gradient=[Partial("avg"), Shard(0)],
        optimizer=[Shard(0), Shard(0)],
    )
    mp = MixedPrecisionPolicy(main_params_dtype=torch.float32, main_grads_dtype=torch.float32)

    torch.manual_seed(77)
    model = _TwoLinear().to(device=device, dtype=torch.bfloat16)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model.fc1, mesh=mesh, placements=placements, mixed_precision_policy=mp)
        fully_shard(model.fc2, mesh=mesh, placements=placements, mixed_precision_policy=mp)

    opt = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.1)
    fully_shard_optimizer(opt)
    before_main = [p.to_local().detach().clone() for p in model.parameters()]

    init_optimizer_state(opt)

    for p, expected in zip(model.parameters(), before_main):
        assert torch.equal(p.to_local().detach(), expected)
        assert opt.state.get(p)
