# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Loss, gradient, and update parity for parameter-group-scheduled MFSDP training.

A bias-free linear gathers its weight while computing the weight gradient,
then reduces that gradient while computing the input gradient, without hooks.
"""

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Partial, Replicate, Shard

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    ParameterGrouping,
    Placements,
    RuntimePolicy,
    SchedulePolicy,
    ShardLayout,
    fully_shard,
    fully_shard_context,
    fully_shard_optimizer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import (
    get_containing_parameter_group,
)


class ScheduledLinearFunction(torch.autograd.Function):
    """Own the linear weight's forward and backward lifecycle."""

    @staticmethod
    def forward(ctx, inputs, sharded_weight, fsdp_context):
        """Gather W, run the forward GEMM, and release full weight storage."""
        group = get_containing_parameter_group(sharded_weight)
        (fsdp_parameter,) = group.fsdp_parameters
        allgather_stream = fsdp_context.allgather_stream
        compute_stream = fsdp_context.current_stream()
        allgather_stream.wait_stream(compute_stream)
        with torch.cuda.stream(allgather_stream):
            group.unshard_parameters()
        compute_stream.wait_stream(allgather_stream)
        weight = fsdp_parameter.unsharded
        ctx.weight = weight
        ctx.fsdp_context = fsdp_context
        ctx.save_for_backward(inputs)
        output = F.linear(inputs, weight)
        allgather_stream.wait_stream(compute_stream)
        with torch.cuda.stream(allgather_stream):
            group.reshard_parameters()
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Overlap gathering W with dW, then reducing dW with dX."""
        weight = ctx.weight
        group = get_containing_parameter_group(weight)
        (inputs,) = ctx.saved_tensors
        allgather_stream = ctx.fsdp_context.allgather_stream
        reduction_stream = ctx.fsdp_context.inner_reduction_stream
        compute_stream = ctx.fsdp_context.current_stream()
        allgather_stream.wait_stream(compute_stream)
        with torch.cuda.stream(allgather_stream):
            group.unshard_parameters()

        # dW depends on the input and output gradient, so it need not wait for W.
        weight.grad = grad_output.t().matmul(inputs)
        reduction_stream.wait_stream(compute_stream)
        with torch.cuda.stream(reduction_stream):
            group.reduce_gradients()

        compute_stream.wait_stream(allgather_stream)
        grad_input = grad_output.matmul(weight) if ctx.needs_input_grad[0] else None
        allgather_stream.wait_stream(compute_stream)
        with torch.cuda.stream(allgather_stream):
            group.reshard_parameters()
        # The group reduction installs optimizer gradients directly.
        return grad_input, None, None


class ScheduledLinear(nn.Linear):
    """Delegate the linear computation and weight lifecycle to a custom Function."""

    def forward(self, inputs, fsdp_context):
        """Apply the manually scheduled linear operation."""
        return ScheduledLinearFunction.apply(inputs, self.weight, fsdp_context)


@pytest.mark.parametrize(
    "shard_layout, mesh_ndim",
    [
        pytest.param(ShardLayout.PADDED, 1, id="padded"),
        pytest.param(ShardLayout.UNPADDED, 1, id="unpadded"),
        pytest.param(ShardLayout.PADDED, 2, id="2d_hsdp"),
    ],
)
def test_manual_schedule_matches_dense_training(distributed_setup, shard_layout, mesh_ndim):
    """Three momentum-SGD steps match dense training on rank-local inputs."""
    setup = distributed_setup
    device = setup.device
    if mesh_ndim == 2 and (setup.world_size < 2 or setup.world_size % 2):
        pytest.skip("2-D mesh coverage requires an even number of ranks.")
    mesh_shape = (setup.world_size,) if mesh_ndim == 1 else (2, setup.world_size // 2)
    mesh = init_device_mesh(device.type, mesh_shape)
    torch.manual_seed(42)
    baseline = nn.Linear(1024, 2048, bias=False).to(device)
    model = ScheduledLinear(1024, 2048, bias=False).to(device)
    model.load_state_dict(baseline.state_dict())
    placement = Shard(0)
    placements = Placements(list(range(mesh_ndim)), *[[placement] * mesh_ndim for _ in range(3)])
    if mesh_ndim == 2:
        placements = Placements(
            [0, 1], [Replicate(), placement], [Partial("avg"), placement], [Replicate(), placement]
        )
    context = FsdpContext(
        device=device, runtime_policy=RuntimePolicy(caller_managed_grad_sync=True)
    )
    with fully_shard_context(context):
        fully_shard(
            model,
            mesh,
            placements,
            schedule_policy=SchedulePolicy(register_hooks=False),
            shard_layout=shard_layout,
            parameter_grouping=ParameterGrouping.PER_PARAMETER,
        )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    fully_shard_optimizer(optimizer)
    reference_optimizer = torch.optim.SGD(baseline.parameters(), lr=0.05, momentum=0.9)
    torch.manual_seed(123 + setup.rank)
    batches = torch.randn(3, 512, 1024, device=device)
    replicated = [Replicate()] * mesh_ndim

    def train(model, optimizer, *, fsdp_context=None):
        history = {"losses": [], "input_gradients": [], "weight_gradients": [], "weights": []}
        for step, batch in enumerate(batches):
            optimizer.zero_grad(set_to_none=True)
            inputs = batch.detach().requires_grad_(step > 0)
            output = model(inputs) if fsdp_context is None else model(inputs, fsdp_context)
            loss = output.square().mean()
            history["losses"].append(loss.detach())
            loss.backward()

            if fsdp_context is None:
                dist.all_reduce(model.weight.grad, op=dist.ReduceOp.AVG)
                full_grad = model.weight.grad
            else:
                # Join reductions before inspecting gradients or updating weights.
                fsdp_context.finish_grad_sync()
                (group,) = model.parameter_groups
                full_grad = group.pre_optimizer_main_grad.redistribute(replicated).get_tensor_view(
                    0
                )
            history["weight_gradients"].append(full_grad.detach().clone())
            if inputs.grad is not None:
                history["input_gradients"].append(inputs.grad.detach().clone())

            optimizer.step()
            if fsdp_context is None:
                full_weight = model.weight
            else:
                full_weight = group.main_weight.redistribute(replicated).get_tensor_view(0)
            history["weights"].append(full_weight.detach().clone())
        return history

    baseline_history = train(baseline, reference_optimizer)
    sharded_history = train(model, optimizer, fsdp_context=context)
    torch.testing.assert_close(sharded_history, baseline_history)
