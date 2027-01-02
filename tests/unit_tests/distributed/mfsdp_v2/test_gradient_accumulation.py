# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tests for how MFSDP v2 accumulates and reduces gradients.

Covers gradient and reduce-scatter dtypes, local accumulation across microbatches, repeated
backward calls, and the layout and scaling of reduced gradients.
"""

from contextlib import nullcontext

import pytest
import torch
import torch.distributed as dist
import transformer_engine.pytorch as te
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from transformer_engine.common.recipe import MXFP8BlockScaling

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
    Placements,
    RuntimePolicy,
    SchedulePolicy,
    fully_shard,
    fully_shard_context,
    fully_shard_optimizer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import (
    FsdpParameterGroup,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.quantized_dbuffer import (
    QuantizedDBuffer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.mixed_precision import MixedPrecisionPolicy
from megatron.core.models.common.combined_1f1b_mfsdp_scheduler import complete_fsdp_unit_backward
from tests.unit_tests.distributed.mfsdp_v2.training_utils import train_model


class TinyModel(nn.Module):
    """Two separately shardable linear layers."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the tiny model."""
        return self.fc2(torch.relu(self.fc1(x)))


def _default_placements() -> Placements:
    return Placements(dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)])


@pytest.mark.parametrize(
    ("main_grads_dtype", "grad_comm_dtype", "expected_comm_dtype"),
    [
        # Default: reduce in the main-gradient dtype even though compute grads are bf16.
        (torch.float32, None, torch.float32),
        # Explicit override: reduce in bf16, then accumulate into fp32 main_grad.
        (torch.float32, torch.bfloat16, torch.bfloat16),
        # No main_grads_dtype: both main_grad and the reduction follow the parameter dtype.
        (None, None, torch.bfloat16),
    ],
)
def test_partial_grad_buffer_follows_grad_comm_dtype(
    distributed_setup, monkeypatch, main_grads_dtype, grad_comm_dtype, expected_comm_dtype
):
    """partial_grad is allocated in grad_comm_dtype, defaulting to the main_grad dtype."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.Linear(8, 8, device=device, dtype=torch.bfloat16)
    policy = MixedPrecisionPolicy(
        main_params_dtype=torch.float32,
        main_grads_dtype=main_grads_dtype,
        grad_comm_dtype=grad_comm_dtype,
    )
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(
            model, mesh=mesh, placements=_default_placements(), mixed_precision_policy=policy
        )

    # Observe the dtype of the partial-grad buffer FSDP allocates during backward.
    allocated_dtypes: list[torch.dtype] = []
    original = FsdpParameterGroup.allocate_partial_gradients

    def spy(self: FsdpParameterGroup):
        original(self)
        assert self.partial_grad is not None
        allocated_dtypes.append(self.partial_grad.dtype)

    monkeypatch.setattr(FsdpParameterGroup, "allocate_partial_gradients", spy)

    x = torch.randn(4, 8, device=device, dtype=torch.bfloat16)
    model(x).float().sum().backward()

    expected_dtypes = [expected_comm_dtype] if distributed_setup.world_size > 1 else []
    assert allocated_dtypes == expected_dtypes, allocated_dtypes
    for name, parameter in model.named_parameters():
        assert parameter.grad.dtype == (main_grads_dtype or torch.bfloat16), name


@pytest.mark.parametrize("dp_inner_size", [1, 2])
def test_fused_wgrad_destination_dtype(distributed_setup, dp_inner_size):
    """TE accumulates in FP32 locally or writes BF16 for an inner reduce-scatter."""
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    if world_size % dp_inner_size:
        pytest.skip(f"Cannot form DP-inner groups of {dp_inner_size} from {world_size} ranks.")
    mesh = init_device_mesh(device.type, (world_size // dp_inner_size, dp_inner_size))
    placements = Placements(
        dp_axes=[0, 1],
        parameter=[Replicate(), Shard(0)],
        gradient=[Partial("avg"), Shard(0)],
        optimizer=[Replicate(), Shard(0)],
    )
    model = te.Linear(
        16, 16, bias=False, params_dtype=torch.bfloat16, device=device, fuse_wgrad_accumulation=True
    )
    policy = MixedPrecisionPolicy(
        main_params_dtype=torch.float32,
        main_grads_dtype=torch.float32,
        grad_comm_dtype=torch.bfloat16,
    )
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=placements, mixed_precision_policy=policy)

    def check_te_wgrad_destination(module, _grad_output):
        # With one inner rank, TE accumulates directly into FP32 main_grad.
        # With two, it writes into the BF16 reduce-scatter input.
        expected = torch.float32 if dp_inner_size == 1 else torch.bfloat16
        assert module.weight.main_grad.dtype == expected
        if dp_inner_size == 1:
            (group,) = module.parameter_groups
            assert (
                module.weight.main_grad.data_ptr() == group.main_grad.get_tensor_view(0).data_ptr()
            )

    model.register_full_backward_pre_hook(check_te_wgrad_destination)
    x = torch.randn(4, 16, device=device, dtype=torch.bfloat16)
    model(x).float().sum().backward()
    assert model.weight.grad.dtype == torch.float32


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] < 10,
    reason="MXFP8 requires Blackwell-or-newer CUDA hardware.",
)
@pytest.mark.parametrize(
    ("main_grads_dtype", "grad_comm_dtype", "expected_comm_dtype"),
    [
        (torch.float32, None, torch.float32),
        (torch.float32, torch.bfloat16, torch.bfloat16),
        # MXFP8 weights are stored as uint8 planes, but their gradients are bf16, so the
        # fallback must follow the parameter's compute dtype, not the storage dtype.
        (None, None, torch.bfloat16),
    ],
)
def test_mxfp8_partial_grad_buffer_follows_grad_comm_dtype(
    distributed_setup, monkeypatch, main_grads_dtype, grad_comm_dtype, expected_comm_dtype
):
    """The quantized (MXFP8) parameter group reduces its gradients in grad_comm_dtype too."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    recipe = MXFP8BlockScaling()
    with te.quantized_model_init(recipe=recipe, preserve_high_precision_init_val=True):
        torch.manual_seed(2026)
        model = te.Linear(64, 128, params_dtype=torch.bfloat16, device=device)
    policy = MixedPrecisionPolicy(
        main_params_dtype=torch.float32,
        main_grads_dtype=main_grads_dtype,
        grad_comm_dtype=grad_comm_dtype,
    )
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(
            model, mesh=mesh, placements=_default_placements(), mixed_precision_policy=policy
        )
    # The weight is an MXFP8 group (QuantizedDBuffer); the bias is a regular bf16 group.
    groups_by_kind = {
        isinstance(g.model_weight, QuantizedDBuffer): g for g in model.parameter_groups
    }
    assert set(groups_by_kind) == {True, False}
    for group in groups_by_kind.values():
        assert group.grad_comm_dtype == expected_comm_dtype
        assert group.main_grad.dtype == (main_grads_dtype or torch.bfloat16)

    allocated_dtypes: list[torch.dtype] = []
    original = FsdpParameterGroup.allocate_partial_gradients

    def spy(self: FsdpParameterGroup):
        original(self)
        assert self.partial_grad is not None
        allocated_dtypes.append(self.partial_grad.dtype)

    monkeypatch.setattr(FsdpParameterGroup, "allocate_partial_gradients", spy)

    # FP8 GEMMs need the token count divisible by 8 and the feature dim by 16.
    x = torch.randn(32, 64, device=device, dtype=torch.bfloat16)
    with te.autocast(recipe=recipe):
        output = model(x)
    output.float().sum().backward()

    # Communicating meshes pack both groups; singleton meshes accumulate locally.
    expected_dtypes = [expected_comm_dtype] * 2 if distributed_setup.world_size > 1 else []
    assert allocated_dtypes == expected_dtypes, allocated_dtypes


@pytest.mark.parametrize(
    ("grad_comm_dtype", "atol"),
    [
        # fp32 reduction: the only difference from the baseline is the reduction order of
        # fp32 sums of bf16-representable values; observed bit-exact on 4 to 256 ranks.
        pytest.param(None, 1e-6, id="fp32"),
        # bf16 reduction rounds the partial sums of distinct per-rank gradients to bf16.
        # Measured max |loss diff| over 5 seeds: 4.5e-4 on 4 ranks, 1.0e-3 on 16 ranks (it
        # keeps growing with the DP size: 1.6e-2 on 256 ranks with a 256-wide hidden layer).
        pytest.param(torch.bfloat16, 3e-3, id="bf16"),
    ],
)
def test_grad_comm_dtype_losses_match_baseline(distributed_setup, grad_comm_dtype, atol):
    """Mixed-precision FSDP Adam tracks an unsharded mixed-precision Adam baseline.

    The baseline keeps fp32 master weights and computes in bf16 autocast, i.e. the same
    scheme as FSDP with fp32 main params/grads, so the only remaining difference is the
    gradient reduction. Every rank feeds distinct data so the reduce-scatter really averages
    different gradients; the baseline all-reduces its gradients to match.
    """
    rank = distributed_setup.rank
    world_size = distributed_setup.world_size
    device = distributed_setup.device
    if world_size < 2:
        pytest.skip("This test requires at least 2 ranks.")

    mesh = init_device_mesh(device.type, (world_size,))
    torch.manual_seed(2026)
    model = TinyModel().to(device=device, dtype=torch.bfloat16)
    baseline = TinyModel().to(device=device, dtype=torch.float32)
    baseline.load_state_dict({name: value.float() for name, value in model.state_dict().items()})
    policy = MixedPrecisionPolicy(
        main_params_dtype=torch.float32,
        main_grads_dtype=torch.float32,
        grad_comm_dtype=grad_comm_dtype,
    )
    with fully_shard_context(FsdpContext(device=device)):
        for layer in (model.fc1, model.fc2):
            fully_shard(
                layer, mesh=mesh, placements=_default_placements(), mixed_precision_policy=policy
            )

    baseline_optimizer = torch.optim.Adam(baseline.parameters(), lr=0.01)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    fully_shard_optimizer(optimizer)

    # Keep initialization identical, but exercise reduction of distinct rank-local gradients.
    torch.manual_seed(5678 + rank)
    x = torch.randn(3, 8, device=device, dtype=torch.bfloat16)
    target = torch.randn(3, 4, device=device, dtype=torch.bfloat16)

    def train(module, module_optimizer, *, reduce_grads: bool) -> list[torch.Tensor]:
        losses = []
        for _ in range(3):
            module_optimizer.zero_grad()
            # The fp32 baseline computes in bf16 like the FSDP model's bf16 compute weights.
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=reduce_grads):
                output = module(x)
            loss = torch.nn.functional.mse_loss(output.float(), target.float())
            losses.append(loss.detach())
            loss.backward()
            if reduce_grads:
                # The unsharded baseline needs the same DP average as FSDP.
                for parameter in module.parameters():
                    dist.all_reduce(parameter.grad, op=dist.ReduceOp.AVG)
            module_optimizer.step()
        return losses

    baseline_losses = train(baseline, baseline_optimizer, reduce_grads=True)
    sharded_losses = train(model, optimizer, reduce_grads=False)

    torch.testing.assert_close(
        torch.stack(sharded_losses), torch.stack(baseline_losses), rtol=0, atol=atol
    )


@pytest.mark.parametrize("sharding", ["replicated", "hsdp", "hfsdp"])
@pytest.mark.parametrize("set_to_none", [False, True])
@pytest.mark.parametrize("grad_scale", [1.0, 0.5, 1 / 3])
@pytest.mark.parametrize(
    "gradient_finalization_mode",
    [GradientFinalizationMode.REDUCE_OUTER_AND_WAIT, GradientFinalizationMode.REDUCE_OUTER],
)
def test_local_accumulation_matches_reference(
    distributed_setup, sharding, set_to_none, grad_scale, gradient_finalization_mode
):
    """Scaled singleton-inner accumulation matches dense training, with replicated DP as a control."""
    setup = distributed_setup
    if setup.world_size < 2:
        pytest.skip("Requires different contributions from at least two ranks.")
    if sharding == "replicated":
        mesh = init_device_mesh(setup.device.type, (setup.world_size,))
        placements = Placements([0], [Replicate()], [Replicate()], [Replicate()])
        grad_comm_dtype = None
    else:
        mesh = init_device_mesh(setup.device.type, (setup.world_size, 1))
        placements = Placements(
            [0, 1],
            [Replicate(), Shard(0)],
            [Partial("avg"), Shard(0)],
            [Shard(0) if sharding == "hfsdp" else Replicate(), Shard(0)],
        )
        # No inner communication: a BF16 communication policy must not round local sums.
        grad_comm_dtype = torch.bfloat16

    torch.manual_seed(1234)
    model = nn.Linear(8, 8 * setup.world_size, bias=False, device=setup.device)
    reference = nn.Linear(8, 8 * setup.world_size, bias=False, device=setup.device)
    reference.load_state_dict(model.state_dict())
    reference.weight.register_hook(lambda grad: grad * grad_scale)
    context = FsdpContext(
        device=setup.device, runtime_policy=RuntimePolicy(overlap_outer_communication=True)
    )
    with fully_shard_context(context):
        fully_shard(
            model,
            mesh,
            placements,
            mixed_precision_policy=MixedPrecisionPolicy(
                main_grads_dtype=torch.float32, grad_comm_dtype=grad_comm_dtype
            ),
            grad_scale=grad_scale,
        )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    fully_shard_optimizer(optimizer)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    generator = torch.Generator(device=setup.device).manual_seed(5678 + setup.rank)
    num_microbatches = 2
    inputs = torch.randn(num_microbatches, 4, 8, device=setup.device, generator=generator)
    targets = torch.randn(
        num_microbatches, 4, 8 * setup.world_size, device=setup.device, generator=generator
    )
    microbatches = tuple(zip(inputs.unbind(), targets.unbind()))

    actual_losses = train_model(
        model,
        optimizer,
        microbatches,
        fsdp_context=context,
        set_to_none=set_to_none,
        finalization_mode=gradient_finalization_mode,
    )
    expected_losses = train_model(
        reference, reference_optimizer, microbatches, set_to_none=set_to_none
    )
    torch.testing.assert_close(torch.stack(actual_losses), torch.stack(expected_losses))


@pytest.mark.parametrize("grad_comm_dtype", [None, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("scale", [1.0, 0.5, 1 / 64, 4.0])
def test_local_accumulation_scaling_matches_reference(distributed_setup, grad_comm_dtype, scale):
    """Local accumulation matches separate FP32 scaling and addition, regardless of comm dtype.

    Power-of-two scales are exact, so averaging identical contributions on every rank is too.
    test_local_accumulation_matches_reference covers other scales with a tolerance.
    """
    setup = distributed_setup
    if setup.world_size < 2 or setup.world_size & (setup.world_size - 1):
        pytest.skip(
            "Averaging identical contributions is exact only for a power-of-two world size."
        )
    mesh = init_device_mesh(setup.device.type, (setup.world_size, 1))
    model = nn.Linear(4096, 8, bias=False, device=setup.device, dtype=torch.bfloat16)
    context = FsdpContext(device=setup.device)
    with fully_shard_context(context):
        fully_shard(
            model,
            mesh,
            Placements(
                [0, 1], [Replicate(), Shard(0)], [Partial("avg"), Shard(0)], [Replicate(), Shard(0)]
            ),
            mixed_precision_policy=MixedPrecisionPolicy(
                main_grads_dtype=torch.float32, grad_comm_dtype=grad_comm_dtype
            ),
            grad_scale=scale,
        )
    # Every rank sees the same inputs, and a weight's gradient equals its input element.
    generator = torch.Generator(device=setup.device).manual_seed(0)
    inputs = torch.randn(3, 1, 4096, device=setup.device, dtype=torch.bfloat16, generator=generator)
    expected = torch.zeros(8, 4096, device=setup.device)
    for index, x in enumerate(inputs):
        with context.finalize_gradients(
            mode=(
                GradientFinalizationMode.REDUCE_OUTER_AND_WAIT
                if index == len(inputs) - 1
                else GradientFinalizationMode.REDUCE_INNER_ONLY
            )
        ):
            model(x).float().sum().backward()
        context.finish_grad_sync()
        expected = expected + x.float() * scale

    actual = model.weight.grad.to_local().reshape(8, 4096)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _shard_unit(setup, model) -> None:
    """Shard one unit with caller-managed execution and gradient synchronization."""
    mesh = init_device_mesh(setup.device.type, (setup.world_size,))
    with fully_shard_context(FsdpContext(device=setup.device)):
        fully_shard(
            model,
            mesh=mesh,
            placements=_default_placements(),
            schedule_policy=SchedulePolicy(register_hooks=False),
        )


def _forward_backward(model, inputs, node, *, sharded: bool) -> torch.Tensor:
    """Run one node, explicitly unsharding and resharding for the sharded model."""
    if sharded:
        model.context.allgather_stream.wait_stream(model.context.current_stream())
        model.unshard()
    loss = model[node](inputs).square().mean()
    loss.backward()
    if sharded:
        model.reshard()
    return loss.detach()


def _full_tensor(tensor: DTensor) -> torch.Tensor:
    # DTensor.full_tensor() assumes the standard Shard(0) sizes.
    local = tensor.to_local().detach()
    group = tensor.device_mesh.get_group()
    local_rows = local.new_tensor([local.shape[0]], dtype=torch.int64)
    rows_per_rank = local.new_empty((group.size(),), dtype=torch.int64)
    dist.all_gather_into_tensor(rows_per_rank, local_rows, group=group)
    shards = [local.new_empty((rows, *local.shape[1:])) for rows in rows_per_rank.tolist()]
    dist.all_gather(shards, local, group=group)
    return torch.cat(shards, dim=0)


def test_multiple_backward_calls_match_baseline(distributed_setup):
    """Match dense losses, gradients, and updates with multiple backward calls per microbatch."""
    setup = distributed_setup
    torch.manual_seed(0)
    baseline = nn.Sequential(nn.Linear(16, 16, bias=False), nn.Linear(16, 16, bias=False)).to(
        setup.device
    )
    model = nn.Sequential(nn.Linear(16, 16, bias=False), nn.Linear(16, 16, bias=False)).to(
        setup.device
    )
    model.load_state_dict(baseline.state_dict())
    _shard_unit(setup, model)

    # One layer contributes twice and the other once, in separate backward calls.
    nodes = (0, 1, 0)
    modes = (GradientFinalizationMode.REDUCE_INNER_ONLY, GradientFinalizationMode.REDUCE_OUTER)
    torch.manual_seed(123 + setup.rank)
    steps = torch.randn(2, len(modes), len(nodes), 4, 16, device=setup.device)

    def train(module, *, sharded: bool):
        optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
        context = module.context if sharded else None
        if sharded:
            fully_shard_optimizer(optimizer)
        losses, gradients = [], []
        weights: list[torch.Tensor] = []
        for microbatches in steps:
            optimizer.zero_grad()
            for mode, inputs in zip(modes, microbatches):
                with context.finalize_gradients(mode) if context is not None else nullcontext():
                    for node, node_inputs in zip(nodes, inputs):
                        losses.append(_forward_backward(module, node_inputs, node, sharded=sharded))
                    if sharded:
                        complete_fsdp_unit_backward(module)
            if context is not None:
                context.finish_grad_sync()
            for parameter in module.parameters():
                if sharded:
                    gradients.append(_full_tensor(parameter.grad))
                else:
                    dist.all_reduce(parameter.grad, op=dist.ReduceOp.AVG)
                    gradients.append(parameter.grad.detach().clone())
            optimizer.step()
            weights.extend(
                _full_tensor(parameter) if sharded else parameter.detach().clone()
                for parameter in module.parameters()
            )
        return losses, gradients, weights

    baseline_losses, baseline_gradients, baseline_weights = train(baseline, sharded=False)
    sharded_losses, sharded_gradients, sharded_weights = train(model, sharded=True)
    torch.testing.assert_close(sharded_losses, baseline_losses)
    torch.testing.assert_close(sharded_gradients, baseline_gradients)
    torch.testing.assert_close(sharded_weights, baseline_weights)


@pytest.mark.parametrize("sharding", ["hsdp", "hfsdp"])
def test_grad_keeps_optimizer_layout_through_outer_reduction(distributed_setup, sharding):
    """.grad has its parameter's layout from the first backward and survives the outer reduction."""
    setup = distributed_setup
    if setup.world_size < 2:
        pytest.skip("Requires a DP-outer axis of at least two ranks.")
    mesh = init_device_mesh(setup.device.type, (setup.world_size, 1))
    model = nn.Linear(4, 4 * setup.world_size, bias=False, device=setup.device)
    context = FsdpContext(device=setup.device)
    with fully_shard_context(context):
        fully_shard(
            model,
            mesh,
            Placements(
                [0, 1],
                [Replicate(), Shard(0)],
                [Partial("avg"), Shard(0)],
                [Shard(0) if sharding == "hfsdp" else Replicate(), Shard(0)],
            ),
        )

    with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_INNER_ONLY):
        model(torch.ones(1, 4, device=setup.device)).sum().backward()
    # The accumulator is (Partial("avg"), Shard(0)). Under HFSDP its local shard is also
    # world_size times larger than the parameter's.
    weight = model.weight
    grad = weight.grad
    assert grad.placements == weight.placements
    assert grad.to_local().shape == weight.to_local().shape
    # The placements no longer show it, but the gradient still awaits its outer reduction.
    (parameter_group,) = model.parameter_groups
    assert not parameter_group.has_finalized_gradients()

    # The outer reduction writes into the attached view instead of replacing it.
    model(torch.ones(1, 4, device=setup.device)).sum().backward()
    assert weight.grad is grad
    assert parameter_group.has_finalized_gradients()


@pytest.mark.parametrize("set_to_none", [False, True])
def test_local_accumulation_scales_before_narrowing(distributed_setup, set_to_none):
    setup = distributed_setup
    if setup.world_size < 2:
        pytest.skip("Requires a distinct optimizer view after outer reduction.")
    mesh = init_device_mesh(setup.device.type, (setup.world_size, 1))
    model = nn.Linear(1, 8, bias=False, device=setup.device, dtype=torch.bfloat16)
    context = FsdpContext(device=setup.device)
    with fully_shard_context(context):
        fully_shard(
            model,
            mesh,
            Placements(
                [0, 1], [Replicate(), Shard(0)], [Partial("avg"), Shard(0)], [Replicate(), Shard(0)]
            ),
            mixed_precision_policy=MixedPrecisionPolicy(main_grads_dtype=torch.float16),
            grad_scale=0.5,
        )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    x = torch.ones(1, 1, device=setup.device, dtype=torch.bfloat16)
    model(x).float().sum().backward()
    optimizer.zero_grad(set_to_none=set_to_none)

    # 99840 overflows FP16 before scaling. The accumulated gradient is 49920 + 32.
    with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_INNER_ONLY):
        model(x.fill_(99840)).sum().backward()
    model(x.fill_(64)).sum().backward()
    actual = model.weight.grad.to_local()
    torch.testing.assert_close(actual, torch.full_like(actual, 49952), rtol=0, atol=0)


def test_register_post_accumulate_grad_hook_keeps_fsdp_reduction(distributed_setup):
    """Another post-accumulate hook fires once per backward without stopping FSDP's."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    # Weight and bias, so the hook must wait for both gradients.
    model = nn.Linear(16, 16).to(device)
    nn.init.zeros_(model.weight)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=_default_placements())

    callback_modules = []
    model.register_post_accumulate_grad_hook(callback_modules.append)
    for step in range(1, 3):
        model(torch.ones(2, 16, device=device)).sum().backward()
        assert callback_modules == [model] * step
        # Each step adds 2 per weight and bias element: two rows, each with output gradient 1.
        for parameter in model.parameters():
            grad = parameter.grad.to_local()
            torch.testing.assert_close(grad, torch.full_like(grad, 2.0 * step))


@pytest.mark.parametrize("set_to_none", [False, True])
def test_reduced_accumulation_scales_in_main_grad_dtype(distributed_setup, set_to_none):
    """Mixed-dtype reduced accumulation scales both stale and later microbatches in FP32."""
    setup = distributed_setup
    if setup.world_size < 2 or setup.world_size & (setup.world_size - 1):
        pytest.skip(
            "Requires inner reduction with a power-of-two world size for exact BF16 averaging."
        )
    mesh = init_device_mesh(setup.device.type, (setup.world_size,))
    model = nn.Linear(
        4096, 8 * setup.world_size, bias=False, device=setup.device, dtype=torch.bfloat16
    )
    scale = 0.1
    context = FsdpContext(device=setup.device)
    with fully_shard_context(context):
        fully_shard(
            model,
            mesh,
            _default_placements(),
            grad_scale=scale,
            mixed_precision_policy=MixedPrecisionPolicy(
                main_grads_dtype=torch.float32, grad_comm_dtype=torch.bfloat16
            ),
        )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    fully_shard_optimizer(optimizer)
    generator = torch.Generator(device=setup.device).manual_seed(0)
    # Only rank 0 contributes nonzero gradients, so BF16 ReduceOp.AVG only adds zeros
    # and divides by a power-of-two world_size without multi-rank ring-sum rounding.
    inputs = torch.randn(2, 1, 4096, device=setup.device, dtype=torch.bfloat16, generator=generator)
    dist.broadcast(inputs, src=0)
    rank_inputs = inputs if setup.rank == 0 else torch.zeros_like(inputs)
    reduced = inputs.float() / setup.world_size
    expected = (reduced[0] * scale + reduced[1] * scale).expand(8, 4096)

    for _ in range(2):
        optimizer.zero_grad(set_to_none=set_to_none)
        with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_INNER_ONLY):
            model(rank_inputs[0]).float().sum().backward()
        model(rank_inputs[1]).float().sum().backward()
        context.finish_grad_sync()
        actual = model.weight.grad.to_local().reshape(8, 4096)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        optimizer.step()


@pytest.mark.parametrize(("length", "scale"), [(2, 64.0), (5, 64.0), (64, 64.0), (5, 3.0)])
def test_local_fused_gradient_scaling(distributed_setup, length, scale):
    """Keep TE writes, ordinary wgrads and a tied weight's extra gradient exactly once."""
    device = distributed_setup.device
    world = distributed_setup.world_size
    rank = distributed_setup.rank
    mesh = init_device_mesh(device.type, (world,))
    width = max(320, world * length + 32)
    torch.manual_seed(203)

    class Mixed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fused = te.Linear(
                width,
                128,
                bias=False,
                params_dtype=torch.bfloat16,
                device=device,
                fuse_wgrad_accumulation=True,
            )
            self.ordinary = nn.Linear(width, 128, bias=False, device=device, dtype=torch.bfloat16)

        def forward(self, x):
            tied = nn.functional.linear(x, self.fused.weight)
            return self.fused(x) + 2 * tied - 4 * self.ordinary(x)

    model = Mixed()
    context = FsdpContext(
        device=device, runtime_policy=RuntimePolicy(autograd_completes_execution=False)
    )
    with fully_shard_context(context):
        fully_shard(
            model,
            mesh=mesh,
            placements=Placements([0], [Replicate()], [Partial("avg")], [Shard(0)]),
            mixed_precision_policy=MixedPrecisionPolicy(
                main_params_dtype=torch.float32, main_grads_dtype=torch.float32
            ),
            grad_scale=scale,
        )

    basis = torch.zeros((length, 32, width), dtype=torch.bfloat16, device=device)
    for i in range(length):
        basis[i, :, world * i + rank] = 1
    basis[:, :, -1] = 1
    inputs = basis.clone()

    def run():
        for i in range(length):
            mode = (
                GradientFinalizationMode.REDUCE_OUTER
                if i + 1 == length
                else GradientFinalizationMode.REDUCE_INNER_ONLY
            )
            with context.finalize_gradients(mode):
                model(inputs[i]).float().sum().backward()
        context.post_backward()
        context.finish_grad_sync()

    def check(amplitude):
        for weight, coefficient in [(model.fused.weight, 3), (model.ordinary.weight, -4)]:
            observed = _full_tensor(weight.grad)
            expected = torch.zeros((128, width), device=device)
            expected[:, : world * length] = coefficient * amplitude * 32 * scale / world
            expected[:, -1] = coefficient * amplitude * 32 * scale * length
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for clear in (True, False, True, False):
            model.zero_grad(set_to_none=clear)
            run()
            check(1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            model.zero_grad(set_to_none=False)
            run()
        for amplitude in (2, -1, 1):
            inputs.copy_(basis).mul_(amplitude)
            graph.replay()
            check(amplitude)
    torch.cuda.current_stream().wait_stream(stream)
