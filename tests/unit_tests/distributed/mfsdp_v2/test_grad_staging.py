# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Training parity and observable gradient release against ordinary PyTorch."""

import copy

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    Placements,
    SchedulePolicy,
    finalize_gradients,
    fully_shard,
    fully_shard_context,
    fully_shard_optimizer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.mixed_precision import MixedPrecisionPolicy


class SharedModel(nn.Module):
    """A small model with optional shared weights and a second CUDA stream."""

    def __init__(self, shared: bool, side_stream: bool) -> None:
        super().__init__()
        self.input = nn.Linear(8, 16)
        self.middle = nn.Linear(16, 16)
        self.output = nn.Linear(16, 4)
        self.shared = shared
        self.side_stream = side_stream
        self._side_stream = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run the same computation with ordinary PyTorch or FSDP parameters."""
        hidden = self.input(inputs).relu()
        if self.side_stream:
            if self._side_stream is None:
                self._side_stream = torch.cuda.Stream(device=inputs.device)
            current = torch.cuda.current_stream()
            self._side_stream.wait_stream(current)
            with torch.cuda.stream(self._side_stream):
                hidden = self.middle(hidden).relu()
                if self.shared:
                    hidden = self.middle(hidden).relu()
            current.wait_stream(self._side_stream)
        else:
            hidden = self.middle(hidden).relu()
            if self.shared:
                hidden = self.middle(hidden).relu()
        return self.output(hidden)


def _gather_shards(tensor):
    """Reconstruct each public parameter/gradient, including unequal packed shards."""
    shards = [None] * dist.get_world_size()
    dist.all_gather_object(shards, tensor.to_local().detach().cpu())
    return torch.cat(shards, dim=0)


@pytest.mark.parametrize("main_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("grad_comm_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "shared,side_stream,set_to_none,explicit_count",
    [(False, False, True, False), (True, True, False, True)],
    ids=["ordinary", "shared_multi_stream_explicit_count"],
)
def test_training_matches_pytorch(
    distributed_setup, main_dtype, grad_comm_dtype, shared, side_stream, set_to_none, explicit_count
):
    """Losses, full gradients and SGD updates match PyTorch over four microbatches."""
    setup = distributed_setup
    mesh = init_device_mesh(setup.device.type, (setup.world_size,))
    torch.manual_seed(1234)
    # Both methods start from the same BF16-representable master weights.
    reference = SharedModel(shared, side_stream).to(device=setup.device, dtype=torch.bfloat16)
    model = copy.deepcopy(reference)
    reference.to(dtype=main_dtype)
    original_parameters = tuple(model.parameters())
    schedule = SchedulePolicy(
        grad_accumulation_count=len(original_parameters) if explicit_count else None
    )
    with fully_shard_context(FsdpContext(device=setup.device)):
        fully_shard(
            model,
            mesh=mesh,
            placements=Placements([0], [Shard(0)], [Shard(0)], [Shard(0)]),
            mixed_precision_policy=MixedPrecisionPolicy(
                main_params_dtype=main_dtype,
                main_grads_dtype=main_dtype,
                grad_comm_dtype=grad_comm_dtype,
            ),
            schedule_policy=schedule,
        )

    released = 0

    def observe_release(parameter):
        nonlocal released
        assert parameter.grad is None
        released += 1

    for parameter in original_parameters:
        parameter.register_post_accumulate_grad_hook(observe_release)

    reference_optimizer = torch.optim.SGD(
        reference.parameters(), lr=0.03, momentum=0.9, foreach=False
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9, foreach=False)
    fully_shard_optimizer(optimizer)
    # Identical batches isolate packing from differences in collective summation order.
    torch.manual_seed(5678)
    for _ in range(2):
        reference_optimizer.zero_grad(set_to_none=set_to_none)
        optimizer.zero_grad(set_to_none=set_to_none)
        for microbatch in range(4):
            inputs = torch.randn(4, 8, device=setup.device, dtype=torch.bfloat16)
            target = torch.randn(4, 4, device=setup.device, dtype=torch.bfloat16)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                expected_output = reference(inputs)
            expected_loss = (expected_output.float() - target.float()).square().mean()
            expected_loss.backward()
            with finalize_gradients(model.context, enabled=microbatch == 3):
                actual_loss = (model(inputs).float() - target.float()).square().mean()
                actual_loss.backward()
            model.context.finish_grad_sync()
            assert released == len(original_parameters)
            released = 0
            torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
            for expected, actual in zip(reference.parameters(), model.parameters(), strict=True):
                assert expected.grad is not None and actual.grad is not None
                torch.testing.assert_close(
                    _gather_shards(actual.grad), expected.grad.cpu(), rtol=0, atol=0
                )
        reference_optimizer.step()
        optimizer.step()
        for expected, actual in zip(reference.parameters(), model.parameters(), strict=True):
            torch.testing.assert_close(
                _gather_shards(actual), expected.detach().cpu(), rtol=0, atol=0
            )
