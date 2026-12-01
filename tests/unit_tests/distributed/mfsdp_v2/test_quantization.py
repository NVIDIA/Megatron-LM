# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Quantized training tests for the experimental Megatron-FSDP path."""

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformer_engine.pytorch as te
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Partial, Replicate, Shard
from transformer_engine.common.recipe import MXFP8BlockScaling
from transformer_engine.pytorch.distributed import checkpoint as te_checkpoint
from transformer_engine.pytorch.optimizers import FusedAdam
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
    Placements,
    PrefetchOrder,
    RuntimePolicy,
    SchedulePolicy,
    fully_shard,
    fully_shard_context,
    fully_shard_optimizer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.dbuffer import DBuffer
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module_utils import (
    is_in_backward,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.placement import (
    BlockAtomic,
    ShardLayout,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.quantized_dbuffer import (
    QuantizedDBuffer,
)


def _make_mlp(device):
    kwargs = {"params_dtype": torch.bfloat16, "device": device}
    return nn.Sequential(te.Linear(64, 128, **kwargs), nn.GELU(), te.Linear(128, 32, **kwargs))


class _RecomputedMLP(nn.Module):
    """Two-layer MLP that optionally recomputes each linear layer in backward."""

    def __init__(self, device, use_reentrant: bool | None) -> None:
        super().__init__()
        kwargs = {"params_dtype": torch.bfloat16, "device": device}
        self.fc1 = te.Linear(64, 128, **kwargs)
        self.fc2 = te.Linear(128, 32, **kwargs)
        self.use_reentrant = use_reentrant

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the MLP, checkpointing each linear layer unless use_reentrant is None."""
        if self.use_reentrant is None:
            return self.fc2(F.gelu(self.fc1(x)))
        # TE's checkpoint restores the MXFP8 autocast state during recomputation.
        x = te_checkpoint(self.fc1, x, use_reentrant=self.use_reentrant)
        return te_checkpoint(self.fc2, F.gelu(x), use_reentrant=self.use_reentrant)


class _RecomputedBlockWithOwnedProj(nn.Module):
    """Block that checkpoints only its ``proj`` submodule.

    When the block is an FsdpModule, the checkpoint recomputes ``proj`` without re-entering
    the block's forward hooks, like MultiTokenPredictionLayer.eh_proj under the root.
    """

    def __init__(self, device, use_reentrant: bool | None) -> None:
        super().__init__()
        self.proj = te.Linear(64, 64, params_dtype=torch.bfloat16, device=device)
        self.mlp = _make_mlp(device)
        self.use_reentrant = use_reentrant

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the block, checkpointing ``proj`` unless use_reentrant is None."""
        if self.use_reentrant is None:
            return self.mlp(self.proj(x))
        # TE's checkpoint restores the MXFP8 autocast state during recomputation.
        return self.mlp(te_checkpoint(self.proj, x, use_reentrant=self.use_reentrant))


_ZERO3_PLACEMENTS = Placements(
    dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)]
)
# Sharded compute weights gather MXFP8 planes per phase; replicated ones need no gather.
_MXFP8_PLACEMENTS = [
    pytest.param(_ZERO3_PLACEMENTS, id="zero3"),
    pytest.param(
        Placements(dp_axes=[0], parameter=[Replicate()], gradient=[Shard(0)], optimizer=[Shard(0)]),
        id="zero2",
    ),
    pytest.param(
        Placements(
            dp_axes=[0], parameter=[Replicate()], gradient=[Partial("avg")], optimizer=[Replicate()]
        ),
        id="no_shard",
    ),
]

# Compute weights replicated across DP-outer and sharded within DP-inner. HSDP also
# replicates optimizer weights across DP-outer; HFSDP shards them, so each step
# all-gathers updated compute weights across DP-outer before the per-phase unshard.
_MXFP8_2D_PLACEMENTS = [
    pytest.param(
        Placements(
            dp_axes=[0, 1],
            parameter=[Replicate(), Shard(0)],
            gradient=[Partial("avg"), Shard(0)],
            optimizer=[Replicate(), Shard(0)],
        ),
        id="hsdp",
    ),
    pytest.param(
        Placements(
            dp_axes=[0, 1],
            parameter=[Replicate(), Shard(0)],
            gradient=[Partial("avg"), Shard(0)],
            optimizer=[Shard(0), Shard(0)],
        ),
        id="hfsdp",
    ),
]

requires_mxfp8 = pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] < 10,
    reason="MXFP8 requires Blackwell-or-newer CUDA hardware.",
)


def _unsharded_mxfp8_weight(module):
    """Return the unsharded buffer of the module's single MXFP8 parameter group."""
    groups = [g for g in module.parameter_groups if isinstance(g.model_weight, QuantizedDBuffer)]
    assert len(groups) == 1, f"Expected one MXFP8 parameter group, got {len(groups)}."
    return groups[0]._unsharded_model_weight


def _is_rowwise_allocated(module):
    """Return whether the module's unsharded MXFP8 rowwise planes are allocated."""
    return _unsharded_mxfp8_weight(module).is_rowwise_allocated


def _is_columnwise_allocated(module):
    """Return whether the module's unsharded MXFP8 columnwise planes are allocated."""
    return _unsharded_mxfp8_weight(module).is_columnwise_allocated


def _check_recompute_matches_no_recompute(distributed_setup, recipe, build, use_reentrant):
    """Train builds without and with recomputation and check they match bit-exactly.

    ``build(use_reentrant)`` returns a fully sharded model and its optimizer.
    """
    torch.manual_seed(1234 + distributed_setup.rank)
    inputs = torch.randn(3, 32, 64, dtype=torch.bfloat16, device=distributed_setup.device)

    def train(model, optimizer):
        """Return per-step losses and sharded gradients, and the final sharded weights."""
        losses, grads = [], []
        for x in inputs:
            optimizer.zero_grad(set_to_none=True)
            # Reentrant checkpointing produces gradients only for inputs requiring grad.
            x = x.clone().requires_grad_()
            with te.autocast(recipe=recipe):
                output = model(x)
            loss = output.float().square().mean()
            loss.backward()
            losses.append(loss.detach())
            grads.append([parameter.grad.to_local().clone() for parameter in model.parameters()])
            optimizer.step()
        weights = [parameter.to_local().clone() for parameter in model.parameters()]
        return losses, grads, weights

    expected_losses, expected_grads, expected_weights = train(*build(None))
    losses, grads, weights = train(*build(use_reentrant))
    torch.testing.assert_close(losses, expected_losses, rtol=0, atol=0)
    torch.testing.assert_close(grads, expected_grads, rtol=0, atol=0)
    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)


def _check_mxfp8_mlp_matches_reference(
    distributed_setup,
    mesh,
    placements,
    num_microbatches,
    shard_layout: ShardLayout = ShardLayout.PADDED,
):
    """Train an MXFP8 MLP with MFSDP and check its losses track an unsharded reference."""
    device = distributed_setup.device
    recipe = MXFP8BlockScaling()
    with te.quantized_model_init(recipe=recipe, preserve_high_precision_init_val=True):
        torch.manual_seed(2026)
        model = _make_mlp(device)
        torch.manual_seed(2026)
        reference = _make_mlp(device)
    with fully_shard_context(FsdpContext(device=device)) as context:
        fully_shard(model, mesh=mesh, placements=placements, shard_layout=shard_layout)

    # MLP weights share one quantized group; biases use a regular DBuffer.
    [weight_group] = [
        g for g in model.parameter_groups if isinstance(g.model_weight, QuantizedDBuffer)
    ]
    assert len(weight_group.fsdp_parameters) == 2
    assert weight_group.main_weight.placements == tuple(
        BlockAtomic(32) if isinstance(placement, Shard) else placement
        for placement in placements.optimizer
    )
    [bias_group] = [g for g in model.parameter_groups if g is not weight_group]
    assert isinstance(bias_group.model_weight, DBuffer)

    optimizer = FusedAdam(model.parameters(), lr=0.01)
    fully_shard_optimizer(optimizer)
    # The reference has MXFP8 weights, so Adam needs separate FP32 weights for updates.
    # MFSDP doesn't need master_weights=True because it already passes FP32 master
    # weights to the optimizer.
    reference_optimizer = FusedAdam(reference.parameters(), lr=0.01, master_weights=True)
    # Match MFSDP's preserved initialization instead of dequantizing MXFP8 weights.
    for parameter in reference.parameters():
        # FP32 reconstruction from 16-bit remainders requires BF16 weight bits.
        # MXFP8 quantization loses some of those bits, so store full FP32 masters.
        reference_optimizer.initialize_state(parameter, store_param_remainders=False)
        if isinstance(parameter, MXFP8Tensor):
            reference_optimizer.set_scaled_state(
                parameter,
                "master_param",
                parameter.get_high_precision_init_val().to(device=device, dtype=torch.float32),
            )
            parameter.clear_high_precision_init_val()
    # Different rank inputs make an incorrect gradient reduction observable.
    torch.manual_seed(1234 + distributed_setup.rank)
    inputs = torch.randn(5, num_microbatches, 32, 64, dtype=torch.bfloat16, device=device)
    targets = torch.randn(5, num_microbatches, 32, 32, dtype=torch.bfloat16, device=device)

    def train(model, optimizer):
        losses = []
        for step_inputs, step_targets in zip(inputs, targets):
            optimizer.zero_grad(set_to_none=True)
            for index, (x, target) in enumerate(zip(step_inputs, step_targets)):
                # HSDP/HFSDP reduce gradients across DP-outer only on the last microbatch.
                with context.finalize_gradients(
                    mode=(
                        GradientFinalizationMode.REDUCE_OUTER_AND_WAIT
                        if index == num_microbatches - 1
                        else GradientFinalizationMode.SKIP_OUTER
                    )
                ):
                    with te.autocast(recipe=recipe):
                        output = model(x)
                    loss = (output.float() - target.float()).square().mean()
                    (loss / num_microbatches).backward()
                losses.append(loss.detach())

            # The unwrapped reference needs explicit data-parallel averaging.
            if model is reference:
                for parameter in model.parameters():
                    dist.all_reduce(parameter.grad, op=dist.ReduceOp.AVG)

            optimizer.step()
        return losses

    reference_losses = train(reference, reference_optimizer)
    sharded_losses = train(model, optimizer)
    # BF16 reduction order can make the independent optimizer updates differ.
    torch.testing.assert_close(
        torch.stack(sharded_losses), torch.stack(reference_losses), rtol=0, atol=3e-3
    )


@pytest.mark.launch_on_gb200
@requires_mxfp8
@pytest.mark.parametrize("placements", _MXFP8_PLACEMENTS)
@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_mxfp8_mlp_training_matches_reference(distributed_setup, placements, shard_layout):
    """MXFP8 MLP losses track an independently trained unsharded model.

    With ``ShardLayout.UNPADDED`` the two weights (128x64 and 32x128) pack into 12288 elements
    split at 32-row block boundaries, so on 8 ranks some ranks own no weight rows at all.
    """
    if distributed_setup.world_size < 2:
        pytest.skip("Distributed MXFP8 coverage requires at least two ranks.")
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    _check_mxfp8_mlp_matches_reference(
        distributed_setup, mesh, placements, num_microbatches=1, shard_layout=shard_layout
    )


@pytest.mark.launch_on_gb200
@requires_mxfp8
@pytest.mark.parametrize("placements", _MXFP8_2D_PLACEMENTS)
@pytest.mark.parametrize("num_microbatches", [1, 3])
@pytest.mark.parametrize("inner_dp_size", [1, 4])
def test_mxfp8_mlp_training_on_2d_mesh_matches_reference(
    distributed_setup, placements, num_microbatches, inner_dp_size
):
    """MXFP8 MLP losses on a 2-D DP mesh track an independently trained unsharded model."""
    world_size = distributed_setup.world_size
    if world_size < 2 * inner_dp_size or world_size % inner_dp_size != 0:
        pytest.skip("Requires at least two outer ranks and world size divisible by inner DP size.")
    mesh = init_device_mesh(
        distributed_setup.device.type,
        (world_size // inner_dp_size, inner_dp_size),
        mesh_dim_names=("dp_outer", "dp_inner"),
    )
    _check_mxfp8_mlp_matches_reference(distributed_setup, mesh, placements, num_microbatches)


@pytest.mark.launch_on_gb200
@requires_mxfp8
def test_mxfp8_unshard_gathers_rowwise_for_forward_and_columnwise_for_backward(distributed_setup):
    """Forward unshards and prefetches only rowwise planes; backward only columnwise ones.

    fc1 and fc2 are separate FsdpModules, so each phase checks both a module unsharded
    for its own compute and the successor it prefetched.
    """
    device = distributed_setup.device
    if distributed_setup.world_size < 2:
        pytest.skip("Distributed MXFP8 coverage requires at least two ranks.")

    recipe = MXFP8BlockScaling()
    with te.quantized_model_init(recipe=recipe, preserve_high_precision_init_val=True):
        model = _RecomputedMLP(device, use_reentrant=None)
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model.fc1, mesh=mesh, placements=_ZERO3_PLACEMENTS)
        fully_shard(model.fc2, mesh=mesh, placements=_ZERO3_PLACEMENTS)
        fully_shard(model, mesh=mesh, placements=_ZERO3_PLACEMENTS)

    def installed_planes(module):
        """Return whether the module's weight carries (rowwise, columnwise) data."""
        weight = module.weight
        return weight._rowwise_data is not None, weight._columnwise_data is not None

    checked_phases = []

    # Registered after fully_shard(), so these run after the FSDP pre-hooks have
    # unsharded the module and prefetched its successor.
    def check_forward(_module, _args):
        # fc1 runs forward GEMMs and prefetches fc2 for its forward GEMMs.
        for module in (model.fc1, model.fc2):
            assert _is_rowwise_allocated(module)
            assert not _is_columnwise_allocated(module)
            assert installed_planes(module) == (True, False)
        checked_phases.append("forward")

    def check_backward(_module, _grad_output):
        # fc2 runs data-gradient GEMMs and prefetches fc1 for its data-gradient GEMMs.
        for module in (model.fc2, model.fc1):
            assert not _is_rowwise_allocated(module)
            assert _is_columnwise_allocated(module)
            assert installed_planes(module) == (False, True)
        checked_phases.append("backward")

    model.fc1.register_forward_pre_hook(check_forward)
    model.fc2.register_full_backward_pre_hook(check_backward)

    x = torch.randn(32, 64, dtype=torch.bfloat16, device=device)
    with te.autocast(recipe=recipe):
        output = model(x)
    output.float().square().mean().backward()

    assert checked_phases == ["forward", "backward"]
    for module in (model.fc1, model.fc2):
        assert not _is_rowwise_allocated(module)
        assert not _is_columnwise_allocated(module)


@pytest.mark.launch_on_gb200
@requires_mxfp8
@pytest.mark.parametrize("placements", _MXFP8_PLACEMENTS)
@pytest.mark.parametrize("use_reentrant", [False, True], ids=["non_reentrant", "reentrant"])
def test_mxfp8_activation_recompute_matches_no_recompute(
    distributed_setup, use_reentrant, placements
):
    """Recomputation regathers rowwise planes in backward without changing numerics."""
    device = distributed_setup.device
    if distributed_setup.world_size < 2:
        pytest.skip("Distributed MXFP8 coverage requires at least two ranks.")

    recipe = MXFP8BlockScaling()
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))

    def build(use_reentrant):
        with te.quantized_model_init(recipe=recipe, preserve_high_precision_init_val=True):
            torch.manual_seed(2026)
            model = _RecomputedMLP(device, use_reentrant)
        runtime_policy = RuntimePolicy(prefetch_order=PrefetchOrder.RECORDED)
        with fully_shard_context(FsdpContext(device=device, runtime_policy=runtime_policy)):
            fully_shard(model.fc1, mesh=mesh, placements=placements)
            fully_shard(model.fc2, mesh=mesh, placements=placements)
            fully_shard(model, mesh=mesh, placements=placements)
        optimizer = FusedAdam(model.parameters(), lr=0.01)
        fully_shard_optimizer(optimizer)
        return model, optimizer

    _check_recompute_matches_no_recompute(distributed_setup, recipe, build, use_reentrant)


@pytest.mark.launch_on_gb200
@requires_mxfp8
@pytest.mark.parametrize("use_reentrant", [False, True], ids=["non_reentrant", "reentrant"])
def test_mxfp8_recorded_order_prefetches_rowwise_for_recompute(distributed_setup, use_reentrant):
    """Checks a recorded order prefetches rowwise planes before each recomputation.

    Backward prefetch gathers only columnwise planes, so without recorded recomputation
    events the rowwise planes would be gathered on demand.
    """
    device = distributed_setup.device
    if distributed_setup.world_size < 2:
        pytest.skip("Distributed MXFP8 coverage requires at least two ranks.")

    recipe = MXFP8BlockScaling()
    with te.quantized_model_init(recipe=recipe, preserve_high_precision_init_val=True):
        model = _RecomputedMLP(device, use_reentrant)
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    runtime_policy = RuntimePolicy(prefetch_order=PrefetchOrder.RECORDED)
    with fully_shard_context(FsdpContext(device=device, runtime_policy=runtime_policy)):
        fully_shard(model.fc1, mesh=mesh, placements=_ZERO3_PLACEMENTS)
        fully_shard(model.fc2, mesh=mesh, placements=_ZERO3_PLACEMENTS)
        fully_shard(model, mesh=mesh, placements=_ZERO3_PLACEMENTS)

    # Reentrant checkpointing produces gradients only for inputs requiring grad.
    x = torch.randn(32, 64, dtype=torch.bfloat16, device=device, requires_grad=True)

    def train_step():
        with te.autocast(recipe=recipe):
            output = model(x)
        output.float().square().mean().backward()

    # The first step records the execution order.
    train_step()

    def check_rowwise_prefetched(module, _args):
        if is_in_backward():
            assert _is_rowwise_allocated(module)

    for module in (model.fc1, model.fc2):
        # Check before FSDP's own hook, so on-demand unsharding cannot satisfy the assertion.
        module.register_forward_pre_hook(check_rowwise_prefetched, prepend=True)
    train_step()


@pytest.mark.launch_on_gb200
@requires_mxfp8
@pytest.mark.parametrize("use_reentrant", [False, True], ids=["non_reentrant", "reentrant"])
def test_mxfp8_recompute_inside_fsdp_module_matches_no_recompute(distributed_setup, use_reentrant):
    """Checks recomputing ``proj`` inside the opted-in root matches no recompute bit-exactly."""
    device = distributed_setup.device
    if distributed_setup.world_size < 2:
        pytest.skip("Distributed MXFP8 coverage requires at least two ranks.")

    recipe = MXFP8BlockScaling()
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    policy = SchedulePolicy(unshard_all_planes_in_backward=True)

    def build(use_reentrant):
        with te.quantized_model_init(recipe=recipe, preserve_high_precision_init_val=True):
            torch.manual_seed(2026)
            model = _RecomputedBlockWithOwnedProj(device, use_reentrant)
        with fully_shard_context(FsdpContext(device=device)):
            fully_shard(model, mesh=mesh, placements=_ZERO3_PLACEMENTS, schedule_policy=policy)
        optimizer = FusedAdam(model.parameters(), lr=0.01)
        fully_shard_optimizer(optimizer)
        return model, optimizer

    _check_recompute_matches_no_recompute(distributed_setup, recipe, build, use_reentrant)


@pytest.mark.launch_on_gb200
@requires_mxfp8
@pytest.mark.parametrize("use_reentrant", [False, True], ids=["non_reentrant", "reentrant"])
@pytest.mark.parametrize(
    "unshard_all_planes_in_backward", [False, True], ids=["on_demand", "all_planes_in_backward"]
)
def test_mxfp8_backward_unshard_gathers_rowwise_for_recompute_inside_fsdp_module(
    distributed_setup, use_reentrant, unshard_all_planes_in_backward
):
    """Checks recomputing ``proj`` inside the root fails without the opt-in.

    With the opt-in, checks both planes are ready during recomputation and released after
    backward.
    """
    device = distributed_setup.device
    if distributed_setup.world_size < 2:
        pytest.skip("Distributed MXFP8 coverage requires at least two ranks.")

    recipe = MXFP8BlockScaling()
    with te.quantized_model_init(recipe=recipe, preserve_high_precision_init_val=True):
        model = _RecomputedBlockWithOwnedProj(device, use_reentrant)
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    policy = SchedulePolicy(unshard_all_planes_in_backward=unshard_all_planes_in_backward)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=_ZERO3_PLACEMENTS, schedule_policy=policy)

    # Reentrant checkpointing produces gradients only for inputs requiring grad.
    x = torch.randn(32, 64, dtype=torch.bfloat16, device=device, requires_grad=True)
    with te.autocast(recipe=recipe):
        output = model(x)
    loss = output.float().square().mean()
    if not unshard_all_planes_in_backward:
        with pytest.raises(Exception, match="row-scaled"):
            loss.backward()
        return

    recomputed = []

    def check_recompute(_module, _args):
        if is_in_backward():
            assert _is_rowwise_allocated(model)
            assert _is_columnwise_allocated(model)
            recomputed.append(True)

    model.proj.register_forward_pre_hook(check_recompute)
    loss.backward()
    assert recomputed == [True]
    assert not _is_rowwise_allocated(model)
    assert not _is_columnwise_allocated(model)


@pytest.mark.launch_on_gb200
@requires_mxfp8
@pytest.mark.parametrize(
    "unshard_all_planes_in_forward", [False, True], ids=["phase_planes", "all_planes_in_forward"]
)
def test_mxfp8_forward_unshard_gathers_columnwise_only_when_requested(
    distributed_setup, unshard_all_planes_in_forward
):
    """Checks a unit's forward gathers its columnwise planes only with the opt-in.

    Only ``fc1`` opts in; ``fc2`` keeps rowwise-only forward planes, and backward still
    releases every plane.
    """
    device = distributed_setup.device
    if distributed_setup.world_size < 2:
        pytest.skip("Distributed MXFP8 coverage requires at least two ranks.")

    recipe = MXFP8BlockScaling()
    with te.quantized_model_init(recipe=recipe, preserve_high_precision_init_val=True):
        model = _RecomputedMLP(device, use_reentrant=None)
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    policy = SchedulePolicy(unshard_all_planes_in_forward=unshard_all_planes_in_forward)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model.fc1, mesh=mesh, placements=_ZERO3_PLACEMENTS, schedule_policy=policy)
        fully_shard(model.fc2, mesh=mesh, placements=_ZERO3_PLACEMENTS)
        fully_shard(model, mesh=mesh, placements=_ZERO3_PLACEMENTS)

    planes = []

    # Registered after fully_shard(), so it runs after fc1's FSDP pre-hook has unsharded it.
    def record_forward_planes(_module, _args):
        planes.append(
            (
                (_is_rowwise_allocated(model.fc1), _is_columnwise_allocated(model.fc1)),
                (_is_rowwise_allocated(model.fc2), _is_columnwise_allocated(model.fc2)),
            )
        )

    model.fc1.register_forward_pre_hook(record_forward_planes)
    x = torch.randn(32, 64, dtype=torch.bfloat16, device=device)
    with te.autocast(recipe=recipe):
        output = model(x)
    output.float().square().mean().backward()

    # fc1 prefetched fc2 for its forward GEMMs, which need only rowwise planes.
    assert planes == [((True, unshard_all_planes_in_forward), (True, False))]
    for module in (model.fc1, model.fc2):
        assert not _is_rowwise_allocated(module)
        assert not _is_columnwise_allocated(module)


@pytest.mark.launch_on_gb200
@requires_mxfp8
def test_mxfp8_backward_gathers_rowwise_only_for_named_parameters(distributed_setup):
    """Checks only the named parameters gather rowwise planes in backward.

    They form their own parameter group: ``fc1.weight`` gathers both planes in backward, while
    ``fc2.weight`` in the same unit gathers only its columnwise ones. Backward releases both.
    """
    device = distributed_setup.device
    if distributed_setup.world_size < 2:
        pytest.skip("Distributed MXFP8 coverage requires at least two ranks.")

    recipe = MXFP8BlockScaling()
    with te.quantized_model_init(recipe=recipe, preserve_high_precision_init_val=True):
        model = _RecomputedMLP(device, use_reentrant=None)
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    policy = SchedulePolicy(all_planes_in_backward_parameters=frozenset({"fc1.weight"}))
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=_ZERO3_PLACEMENTS, schedule_policy=policy)
    mxfp8_groups = {
        group.fsdp_parameters[0].fqns[0]: group._unsharded_model_weight
        for group in model.parameter_groups
        if isinstance(group.model_weight, QuantizedDBuffer)
    }
    assert sorted(mxfp8_groups) == ["fc1.weight", "fc2.weight"]

    def planes():
        return {
            name: (weight.is_rowwise_allocated, weight.is_columnwise_allocated)
            for name, weight in mxfp8_groups.items()
        }

    recorded = []
    model.fc2.register_full_backward_pre_hook(lambda *_: recorded.append(planes()))
    x = torch.randn(32, 64, dtype=torch.bfloat16, device=device)
    with te.autocast(recipe=recipe):
        output = model(x)
    output.float().square().mean().backward()

    assert recorded == [{"fc1.weight": (True, True), "fc2.weight": (False, True)}]
    assert planes() == {"fc1.weight": (False, False), "fc2.weight": (False, False)}

    unknown = SchedulePolicy(all_planes_in_backward_parameters=frozenset({"fc3.weight"}))
    with fully_shard_context(FsdpContext(device=device)), pytest.raises(ValueError, match="own"):
        fully_shard(
            _make_mlp(device), mesh=mesh, placements=_ZERO3_PLACEMENTS, schedule_policy=unknown
        )


class _BatchedProjectionBlock(nn.Module):
    """DSv4-style grouped projection followed by a dense output layer."""

    def __init__(self, device) -> None:
        super().__init__()
        from megatron.core.extensions.te_batched_linear import TEBatchedLinear

        self.proj = TEBatchedLinear(
            2, 128, 128, input_batch_dim=-2, bias=False, dtype=torch.bfloat16, device=device
        )
        self.out = te.Linear(256, 64, params_dtype=torch.bfloat16, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project each group, then mix the groups."""
        return self.out(self.proj(x).flatten(-2))


@pytest.mark.launch_on_gb200
@requires_mxfp8
def test_mxfp8_batched_linear_trains_with_all_planes_in_forward(distributed_setup):
    """Checks DSv4's batched projection trains as a sharded MXFP8 unit with the opt-in.

    TE's BatchedLinear saves the weight for backward, so the projection rejects a forward
    whose unit gathered only rowwise planes. MCore requests both planes for modules that
    declare ``needs_all_weight_planes_in_forward``.
    """
    from megatron.core.extensions.te_batched_linear import TEBatchedLinear

    if TEBatchedLinear is None:
        pytest.skip("Transformer Engine BatchedLinear is unavailable.")
    device = distributed_setup.device
    if distributed_setup.world_size < 2:
        pytest.skip("Distributed MXFP8 coverage requires at least two ranks.")
    assert TEBatchedLinear.needs_all_weight_planes_in_forward

    recipe = MXFP8BlockScaling()
    with te.quantized_model_init(recipe=recipe, preserve_high_precision_init_val=True):
        model = _BatchedProjectionBlock(device)
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    policy = SchedulePolicy(unshard_all_planes_in_forward=True)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model.proj, mesh=mesh, placements=_ZERO3_PLACEMENTS, schedule_policy=policy)
        fully_shard(model.out, mesh=mesh, placements=_ZERO3_PLACEMENTS)
        fully_shard(model, mesh=mesh, placements=_ZERO3_PLACEMENTS)

    torch.manual_seed(1234 + distributed_setup.rank)
    for _ in range(2):
        x = torch.randn(128, 2, 128, dtype=torch.bfloat16, device=device, requires_grad=True)
        with te.autocast(recipe=recipe):
            output = model(x)
        output.float().square().mean().backward()
        assert torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad)
        assert not _is_rowwise_allocated(model.proj)
        assert not _is_columnwise_allocated(model.proj)
