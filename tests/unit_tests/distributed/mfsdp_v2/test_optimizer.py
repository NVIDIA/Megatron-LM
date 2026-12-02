# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for Megatron-FSDP optimizer behavior."""

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Partial, Replicate, Shard
from transformer_engine.pytorch.optimizers import FusedAdam

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    Placements,
    fully_shard,
    fully_shard_context,
    fully_shard_optimizer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.optimizer import (
    OptimizerStateHostOffload,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.mixed_precision import MixedPrecisionPolicy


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


@pytest.mark.parametrize("split_optimizers", [True, False], ids=["split", "single"])
@pytest.mark.parametrize(
    "placements",
    [
        pytest.param(_default_placements(), id="zero3"),
        pytest.param(
            Placements(
                dp_axes=[0],
                parameter=[Replicate()],
                gradient=[Partial("avg")],
                optimizer=[Shard(0)],
            ),
            id="zero1",
        ),
    ],
)
def test_host_offload_matches_resident_training(distributed_setup, placements, split_optimizers):
    """Offloading main weights and Adam state between steps should not change training.

    With ``split_optimizers``, weights and biases go to separate optimizers, as with chained Muon
    and Adam: both share each FSDP parameter group's main weights, so both are reloaded before
    either steps. Each optimizer's state goes back to the host right after its step, the main
    weights at the next zero_grad.
    """
    world_size = distributed_setup.world_size
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (world_size,))
    policy = MixedPrecisionPolicy(main_params_dtype=torch.float32)

    def build():
        torch.manual_seed(2026)
        model = TinyModel().to(device=device, dtype=torch.bfloat16)
        with fully_shard_context(FsdpContext(device=device)):
            for module in (model.fc1, model.fc2):
                fully_shard(module, mesh=mesh, placements=placements, mixed_precision_policy=policy)
        if split_optimizers:
            optimizers = [
                torch.optim.Adam([model.fc1.weight, model.fc2.weight], lr=0.01),
                torch.optim.Adam([model.fc1.bias, model.fc2.bias], lr=0.02),
            ]
        else:
            optimizers = [torch.optim.Adam(model.parameters(), lr=0.01)]
        for optimizer in optimizers:
            fully_shard_optimizer(optimizer)
        return model, optimizers

    resident_model, resident_optimizers = build()
    offload_model, offload_optimizers = build()
    host_offloads = [OptimizerStateHostOffload(optimizer) for optimizer in offload_optimizers]
    parameter_groups = (*offload_model.fc1.parameter_groups, *offload_model.fc2.parameter_groups)
    torch.manual_seed(7 + torch.distributed.get_rank())
    inputs = torch.randn(4, 6, 8, device=device, dtype=torch.bfloat16)

    def assert_state_offloaded(optimizer):
        for state in optimizer.state.values():
            for value in state.values():
                local = value.to_local() if hasattr(value, "to_local") else value
                if isinstance(local, torch.Tensor) and local.is_cuda:
                    assert local.untyped_storage().nbytes() == 0

    def main_weight_bytes():
        return [
            parameter_group.main_weight.local_buffer.untyped_storage().nbytes()
            for parameter_group in parameter_groups
        ]

    for step, x in enumerate(inputs):
        losses = []
        for model, optimizers, offloads in (
            (resident_model, resident_optimizers, []),
            (offload_model, offload_optimizers, host_offloads),
        ):
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            for offload in offloads:
                offload.offload()
            # Forward and backward run with the state on the host.
            if offloads:
                assert not any(main_weight_bytes())
                for optimizer in optimizers:
                    assert_state_offloaded(optimizer)
            loss = model(x).float().sum()
            loss.backward()
            if offloads:
                # Start every reload before any step, as FullyShardedOptimizer.prepare_grads()
                # does; alternate the asynchronous prefetch with the synchronous reload.
                for offload in offloads:
                    if step % 2:
                        offload.prefetch()
                    else:
                        offload.reload()
                for optimizer, offload in zip(optimizers, offloads):
                    offload.reload()
                    optimizer.step()
                    offload.offload(state_only=True)
                    assert_state_offloaded(optimizer)
                assert all(main_weight_bytes())
            else:
                for optimizer in optimizers:
                    optimizer.step()
            losses.append(loss.detach())
        torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)

    for offload in host_offloads:
        offload.reload()
    for resident_optimizer, offload_optimizer in zip(resident_optimizers, offload_optimizers):
        resident_params = resident_optimizer.param_groups[0]["params"]
        offloaded_params = offload_optimizer.param_groups[0]["params"]
        for resident_parameter, offloaded_parameter in zip(resident_params, offloaded_params):
            torch.testing.assert_close(
                offloaded_parameter.to_local(), resident_parameter.to_local(), rtol=0, atol=0
            )
            for key, value in resident_optimizer.state[resident_parameter].items():
                other = offload_optimizer.state[offloaded_parameter][key]
                if hasattr(value, "to_local"):
                    value, other = value.to_local(), other.to_local()
                torch.testing.assert_close(other, value, rtol=0, atol=0)
