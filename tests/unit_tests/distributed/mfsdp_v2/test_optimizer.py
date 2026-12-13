# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for Megatron-FSDP optimizer behavior."""

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor
from transformer_engine.pytorch.optimizers import FusedAdam

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    Placements,
    fully_shard,
    fully_shard_context,
    fully_shard_optimizer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.mixed_precision import MixedPrecisionPolicy
from megatron.core.optimizer.fully_sharded_optimizer import clip_sharded_parameter_grads


class TinyModel(nn.Module):
    """Small model with two separately shardable units."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the tiny model."""
        return self.fc2(self.relu(self.fc1(x)))


def _default_placements() -> Placements:
    return Placements(dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)])


def test_adam_without_adapter_raises_precision_error(distributed_setup):
    """Raw Adam should fail on mixed-precision FSDP parameters without the adapter."""
    world_size = distributed_setup.world_size
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (world_size,))
    torch.manual_seed(2026)
    model = TinyModel().to(device=device, dtype=torch.bfloat16)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model.fc1, mesh=mesh, placements=_default_placements())
        fully_shard(model.fc2, mesh=mesh, placements=_default_placements())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    x = torch.randn(6, 8, device=device, dtype=torch.bfloat16)
    optimizer.zero_grad(set_to_none=True)
    loss = model(x).sum()
    loss.backward()

    with pytest.raises(RuntimeError, match="dtype"):
        optimizer.step()


def test_fused_adam_adapter_accepts_mismatched_grads(distributed_setup):
    """TE FusedAdam should handle mixed-precision FSDP grads through the adapter."""
    world_size = distributed_setup.world_size
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (world_size,))
    torch.manual_seed(2026)
    model = TinyModel().to(device=device, dtype=torch.bfloat16)
    # These are the defaults, but spell them out so the test clearly exercises
    # mismatched parameter and gradient precision.
    mixed_precision_policy = MixedPrecisionPolicy(
        main_params_dtype=torch.float32, main_grads_dtype=torch.bfloat16
    )
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(
            model.fc1,
            mesh=mesh,
            placements=_default_placements(),
            mixed_precision_policy=mixed_precision_policy,
        )
        fully_shard(
            model.fc2,
            mesh=mesh,
            placements=_default_placements(),
            mixed_precision_policy=mixed_precision_policy,
        )
    optimizer = FusedAdam(model.parameters(), lr=0.01)
    fully_shard_optimizer(optimizer, precision_aware=True)

    x = torch.randn(6, 8, device=device, dtype=torch.bfloat16)
    optimizer.zero_grad(set_to_none=True)
    loss = model(x).sum()
    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert parameter.dtype != parameter.grad.dtype

    params_before_step = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer.step()

    assert any(
        not torch.equal(parameter_before, parameter.detach())
        for parameter_before, parameter in zip(params_before_step, model.parameters())
    )


@pytest.mark.parametrize(
    "parameter_placements",
    [
        pytest.param([Replicate(), Shard(0)], id="hfsdp"),  # ZeRO-1 / ZeRO-3
        pytest.param([Replicate(), Replicate()], id="hybrid_zero2"),  # ZeRO-1 / ZeRO-2
        pytest.param([Shard(0), Shard(0)], id="fsdp"),  # ZeRO-3 / ZeRO-3
    ],
)
@pytest.mark.parametrize("inner_dp_size", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_next_forward_uses_optimizer_updated_weights(
    distributed_setup, parameter_placements, inner_dp_size, dtype
):
    """The next forward should observe weights updated by the previous optimizer step."""
    world_size = distributed_setup.world_size
    device = distributed_setup.device
    if world_size < 2 or world_size % inner_dp_size:
        pytest.skip("Requires at least two ranks and a world size divisible by inner_dp_size.")

    mesh = init_device_mesh(device.type, (world_size // inner_dp_size, inner_dp_size))
    placements = Placements(
        dp_axes=[0, 1],
        parameter=parameter_placements,
        # Reduce gradients inner-then-outer into the optimizer's two-axis shards.
        gradient=[Partial("avg"), Shard(0)],
        optimizer=[Shard(0), Shard(0)],
    )
    # Uneven rows and a bias exercise padding in both gather stages.
    model = nn.Linear(5, 7, device=device, dtype=dtype)
    nn.init.ones_(model.weight)
    nn.init.zeros_(model.bias)

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(
            model,
            mesh=mesh,
            placements=placements,
            mixed_precision_policy=MixedPrecisionPolicy(main_params_dtype=torch.float32),
        )
    # SGD's foreach/fused CUDA paths require matching parameter and gradient dtypes.
    # Use the scalar path to exercise FP32 main weights with default BF16 main grads.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25, foreach=False)
    fully_shard_optimizer(optimizer)
    x = torch.ones(1, 5, device=device, dtype=dtype)

    def train_iteration() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()
        return loss.detach().float()

    # Each step subtracts 0.25 from all five weights and the bias of each row.
    for expected in (35.0, 24.5, 14.0):
        torch.testing.assert_close(train_iteration(), torch.tensor(expected, device=device))


def test_optimizer_post_step_syncs_once_per_parameter_group(distributed_setup, monkeypatch):
    """Optimizer synchronization should run once per group, not once per microbatch."""
    world_size = distributed_setup.world_size
    device = distributed_setup.device
    if world_size < 2:
        pytest.skip("This test requires at least 2 ranks.")

    mesh = init_device_mesh(device.type, (world_size,))
    model = TinyModel().to(device=device, dtype=torch.bfloat16)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model.fc1, mesh=mesh, placements=_default_placements())
        fully_shard(model.fc2, mesh=mesh, placements=_default_placements())
    parameter_groups = (*model.fc1.parameter_groups, *model.fc2.parameter_groups)
    sync_counts = {parameter_group: 0 for parameter_group in parameter_groups}

    def make_count_sync(parameter_group):
        sync_model_weight = parameter_group.sync_model_weight_from_main_weight

        def count_sync():
            sync_counts[parameter_group] += 1
            sync_model_weight()

        return count_sync

    for parameter_group in parameter_groups:
        monkeypatch.setattr(
            parameter_group, "sync_model_weight_from_main_weight", make_count_sync(parameter_group)
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    fully_shard_optimizer(optimizer)
    inputs = torch.randn(3, 2, 8, device=device, dtype=torch.bfloat16)

    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        for microbatch_input in inputs:
            (model(microbatch_input).sum() / len(inputs)).backward()

        assert all(sync_count == step for sync_count in sync_counts.values())
        optimizer.step()
        assert all(sync_count == step + 1 for sync_count in sync_counts.values())


def test_clip_sharded_grads_scales_owned_shards_and_skips_empty(distributed_setup):
    """Clipping scales each local shard and leaves zero-element shards untouched."""
    world_size = distributed_setup.world_size
    device = distributed_setup.device
    if world_size < 2:
        pytest.skip("An empty ZeRO-3 shard needs at least two ranks.")

    mesh = init_device_mesh(device.type, (world_size,))
    owned = nn.Parameter(torch.empty(world_size, device=device))
    owned_values = torch.arange(1, world_size + 1, device=device, dtype=torch.float32)
    owned.grad = distribute_tensor(owned_values, mesh, [Shard(0)])
    # One element sharded across the whole mesh: only rank 0 owns it.
    empty_owner = nn.Parameter(torch.empty(1, device=device))
    empty_owner.grad = distribute_tensor(
        torch.tensor([4.0], device=device), mesh, [Shard(0)]
    )
    total_norm = torch.tensor(10.0, device=device)

    clip_sharded_parameter_grads([owned, empty_owner], 1.0, total_norm)

    coefficient = 1.0 / (10.0 + 1.0e-6)
    local_owned = owned.grad.to_local()
    assert local_owned.numel() == 1
    torch.testing.assert_close(
        local_owned, torch.tensor([distributed_setup.rank + 1], device=device) * coefficient
    )
    local_empty = empty_owner.grad.to_local()
    if distributed_setup.rank == 0:
        torch.testing.assert_close(local_empty, torch.tensor([4.0], device=device) * coefficient)
    else:
        assert local_empty.numel() == 0

    # A coefficient of one is a no-op, including for the rank that owns the single element.
    before = owned.grad.to_local().clone()
    clip_sharded_parameter_grads([owned, empty_owner], 1.0e9, total_norm)
    torch.testing.assert_close(owned.grad.to_local(), before)


def test_clip_sharded_grads_rejects_partial_gradients(distributed_setup):
    """A Partial gradient is unreduced, so clipping it would scale the wrong value."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    parameter = nn.Parameter(torch.zeros(2, device=device))
    parameter.grad = DTensor.from_local(torch.ones(2, device=device), mesh, [Partial()])

    with pytest.raises(RuntimeError, match="Partial"):
        clip_sharded_parameter_grads([parameter], 0.1, torch.tensor(10.0, device=device))
