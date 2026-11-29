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
    """Compute a linear and explicitly schedule its weight's backward lifecycle."""

    @staticmethod
    def forward(ctx, inputs, weight, fsdp_context):
        """Run the forward GEMM with the gathered weight."""
        ctx.weight = weight
        ctx.fsdp_context = fsdp_context
        ctx.save_for_backward(inputs)
        return F.linear(inputs, weight)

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
    """Gather and release the linear weight explicitly, with execution hooks disabled."""

    def forward(self, inputs, fsdp_context):
        """Gather W for forward compute and release it afterward."""
        group = get_containing_parameter_group(self.weight)
        allgather_stream = fsdp_context.allgather_stream
        compute_stream = fsdp_context.current_stream()
        allgather_stream.wait_stream(compute_stream)
        with torch.cuda.stream(allgather_stream):
            group.unshard_parameters()
        compute_stream.wait_stream(allgather_stream)
        output = ScheduledLinearFunction.apply(inputs, self.weight, fsdp_context)
        allgather_stream.wait_stream(compute_stream)
        with torch.cuda.stream(allgather_stream):
            group.reshard_parameters()
        return output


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
    torch.manual_seed(123 + dist.get_rank())
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        inputs = torch.randn(512, 1024, device=device, requires_grad=step > 0)
        reference_loss = baseline(inputs).square().mean()
        reference_loss.backward()

        model_inputs = inputs.detach().requires_grad_(inputs.requires_grad)
        loss = model(model_inputs, context).square().mean()
        torch.testing.assert_close(loss, reference_loss)
        loss.backward()
        # Join gradient reductions before inspecting gradients or updating weights.
        context.finish_grad_sync()
        if inputs.requires_grad:
            torch.testing.assert_close(model_inputs.grad, inputs.grad)

        for reference in baseline.parameters():
            dist.all_reduce(reference.grad, op=dist.ReduceOp.AVG)
        # MFSDP shard geometry need not match DTensor's ordinary chunk geometry.
        references = dict(baseline.named_parameters())
        for group in model.parameter_groups:
            full_grad = group.pre_optimizer_main_grad.redistribute([Replicate()] * mesh_ndim)
            for index, parameter in enumerate(group.fsdp_parameters):
                reference = references[parameter.fqns[0]]
                torch.testing.assert_close(full_grad.get_tensor_view(index), reference.grad)
        optimizer.step()
        reference_optimizer.step()

        for group in model.parameter_groups:
            full_weight = group.main_weight.redistribute([Replicate()] * mesh_ndim)
            for index, parameter in enumerate(group.fsdp_parameters):
                reference = references[parameter.fqns[0]]
                torch.testing.assert_close(full_weight.get_tensor_view(index), reference)
