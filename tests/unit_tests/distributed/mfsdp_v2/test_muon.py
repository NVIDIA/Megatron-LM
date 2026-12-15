# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Compare FSDP Muon training losses with unsharded Emerging Optimizers Muon."""

import copy
import types

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Partial, Replicate

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    Placements,
    fully_shard,
    fully_shard_context,
    fully_shard_optimizer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.placement import RowAtomic

pytest.importorskip("emerging_optimizers")
from emerging_optimizers.orthogonalized_optimizers.muon import Muon

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import muon


class TinyModel(nn.Module):
    """Hidden matrices optimized by Muon, with an output layer optimized by SGD."""

    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Linear(8, 16, bias=False), nn.ReLU(), nn.Linear(16, 4, bias=False)
        )
        self.block2 = nn.Sequential(
            nn.Linear(4, 16, bias=False),
            nn.ReLU(),
            nn.Linear(16, 1, bias=False),
            nn.Linear(1, 1),  # Output projection and bias belong to another optimizer.
        )

    def forward(self, x):
        """Run both blocks."""
        return self.block2(self.block1(x))


def _train(
    model: nn.Module, optimizers: tuple[torch.optim.Optimizer, ...], inputs: torch.Tensor
) -> torch.Tensor:
    """Train on the given batches and return the loss curve."""
    losses = []
    for x in inputs:
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=inputs.dtype, enabled=inputs.dtype == torch.bfloat16):
            loss = model(x).float().sum()
        losses.append(loss.detach())
        loss.backward()
        for optimizer in optimizers:
            optimizer.step()
    return torch.stack(losses)


@pytest.mark.parametrize(
    "dp_mode",
    [
        "fsdp",
        # CUDA 999 during NVLS setup: https://github.com/NVIDIA/Megatron-LM/issues/9572
        pytest.param("hsdp", marks=pytest.mark.flaky_in_dev),
        pytest.param("hfsdp", marks=pytest.mark.flaky_in_dev),
    ],
)
@pytest.mark.parametrize("num_groups_in_flight", [0, 2, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("weight_decay_method", ["decoupled", "independent", "l2", "palm"])
@pytest.mark.parametrize(
    "nesterov,kernel_options",
    [
        pytest.param(False, {}, id="momentum"),
        pytest.param(
            True,
            dict(
                coefficient_type="simple",
                num_ns_steps=3,
                scale_mode="shape_scaling",
                extra_scale_factor=0.2,
            ),
            id="nesterov",
        ),
    ],
)
def test_muon_matches_reference(
    distributed_setup,
    dp_mode,
    dtype,
    weight_decay_method,
    nesterov,
    kernel_options,
    num_groups_in_flight,
):
    """FSDP, HSDP, HFSDP, and unsharded Muon should produce identical loss curves.

    Each linear layer is its own FSDP group, so several groups' communication is in flight at once;
    with 8, all four Muon groups are.
    """
    _check_muon_matches_reference(
        distributed_setup,
        dp_mode,
        dtype,
        weight_decay_method,
        nesterov,
        kernel_options,
        num_groups_in_flight,
    )


def _check_muon_matches_reference(
    distributed_setup,
    dp_mode,
    dtype,
    weight_decay_method,
    nesterov,
    kernel_options,
    num_groups_in_flight,
    update_hook=None,
):
    world_size = distributed_setup.world_size
    if dp_mode == "fsdp":
        if world_size < 2 or world_size % 2:
            pytest.skip("Requires an even number of ranks for two-rank DP meshes.")
        # With more than two GPUs, also exercise meshes whose global ranks do not start at zero.
        mesh = init_device_mesh("cuda", (world_size // 2, 2), mesh_dim_names=("replica", "dp"))
        mesh = mesh["dp"]
        placements = Placements(
            dp_axes=[0], parameter=[RowAtomic()], gradient=[RowAtomic()], optimizer=[RowAtomic()]
        )
    else:
        if world_size < 4 or world_size % 4:
            pytest.skip("Requires a multiple of four ranks for (2, 2) DP meshes.")
        mesh = init_device_mesh(
            "cuda", (world_size // 4, 2, 2), mesh_dim_names=("replica", "dp_outer", "dp_shard")
        )
        mesh = mesh["dp_outer", "dp_shard"]
        # HSDP replicates the optimizer state across dp_outer; HFSDP also shards it there.
        outer_optimizer = Replicate() if dp_mode == "hsdp" else RowAtomic()
        placements = Placements(
            dp_axes=[0, 1],
            parameter=[Replicate(), RowAtomic()],
            gradient=[Partial("avg"), RowAtomic()],
            optimizer=[outer_optimizer, RowAtomic()],
        )
    device = distributed_setup.device
    torch.manual_seed(1234)
    model = TinyModel().to(device=device, dtype=dtype)
    # Match FSDP's FP32 optimizer weights; autocast handles BF16 computation.
    reference = copy.deepcopy(model).float()
    reference_params = dict(reference.named_parameters())
    with fully_shard_context(FsdpContext(device=device)):
        for layer in model.modules():
            if isinstance(layer, nn.Linear):
                fully_shard(layer, mesh=mesh, placements=placements)
    params = dict(model.named_parameters())
    kwargs = dict(
        lr=0.05,
        momentum=0.9,
        nesterov=nesterov,
        weight_decay_method=weight_decay_method,
        **kernel_options,
    )
    excluded_names = ["block2.3.weight", "block2.3.bias"]
    muon_names = [name for name in params if name not in excluded_names]
    optimizer = muon.FsdpMuon(
        [params[name] for name in muon_names], num_groups_in_flight=num_groups_in_flight, **kwargs
    )
    fully_shard_optimizer(optimizer, precision_aware=True)
    reference_optimizer = Muon([reference_params[name] for name in muon_names], **kwargs)
    hook_calls = []
    if update_hook is not None:

        def pre_hook(self, weight, update):
            hook_calls.append(self)
            update.mul_(0.75)

        def post_hook(self, weight):
            hook_calls.append(self)
            weight.add_(0.001)

        name, hook = (
            ("pre_weight_update_fn_inplace", pre_hook)
            if update_hook == "pre"
            else ("post_weight_update_fn_inplace", post_hook)
        )
        for opt in (optimizer, reference_optimizer):
            setattr(opt, name, types.MethodType(hook, opt))

    other_optimizer = torch.optim.SGD([params[n] for n in excluded_names], lr=0.01, foreach=False)
    fully_shard_optimizer(other_optimizer)
    reference_other = torch.optim.SGD([reference_params[n] for n in excluded_names], lr=0.01)

    # Every rank uses identical batches, so the reference needs no gradient reduction.
    inputs = torch.randn(5, 4, 8, device=device, dtype=dtype)
    reference_losses = _train(reference, (reference_optimizer, reference_other), inputs)
    losses = _train(model, (optimizer, other_optimizer), inputs)
    torch.testing.assert_close(losses, reference_losses, atol=0, rtol=0)
    if update_hook is not None:
        assert any(opt is optimizer for opt in hook_calls)
        assert any(opt is reference_optimizer for opt in hook_calls)


@pytest.mark.parametrize("weight_decay_method", ["decoupled", "independent", "l2", "palm"])
@pytest.mark.parametrize("nesterov", [False, True], ids=["momentum", "nesterov"])
def test_muon_batches_each_optimizer_group(distributed_setup, weight_decay_method, nesterov):
    """One FSDP group holds two optimizer groups of two matrices each.

    Each optimizer group is updated as one batch with its own learning rate and weight decay.
    """
    mesh = init_device_mesh("cuda", (distributed_setup.world_size,))
    placements = Placements(
        dp_axes=[0], parameter=[RowAtomic()], gradient=[RowAtomic()], optimizer=[RowAtomic()]
    )
    torch.manual_seed(1234)
    model = nn.Sequential(*(nn.Linear(8, 8, bias=False) for _ in range(4)))
    model = model.to(distributed_setup.device)
    reference = copy.deepcopy(model)
    with fully_shard_context(FsdpContext(device=distributed_setup.device)):
        fully_shard(model, mesh=mesh, placements=placements)
    kwargs = dict(
        lr=0.05,
        momentum=0.9,
        nesterov=nesterov,
        weight_decay=0.1,
        weight_decay_method=weight_decay_method,
    )
    optimizer = muon.FsdpMuon(
        [
            {"params": [model[0].weight, model[2].weight]},
            {"params": [model[1].weight, model[3].weight], "lr": 0.02, "weight_decay": 0.3},
        ],
        **kwargs,
    )
    fully_shard_optimizer(optimizer, precision_aware=True)
    reference_optimizer = Muon(
        [
            {"params": [reference[0].weight, reference[2].weight]},
            {"params": [reference[1].weight, reference[3].weight], "lr": 0.02, "weight_decay": 0.3},
        ],
        **kwargs,
    )
    inputs = torch.randn(5, 4, 8, device=distributed_setup.device)
    reference_losses = _train(reference, (reference_optimizer,), inputs)
    losses = _train(model, (optimizer,), inputs)
    torch.testing.assert_close(losses, reference_losses, atol=0, rtol=0)


@pytest.mark.parametrize(
    "fp32_matmul_prec,update_dtype",
    [("medium", torch.bfloat16), ("highest", torch.float32)],
    ids=["bf16_newton_schulz", "fp32_newton_schulz"],
)
def test_muon_scatters_bf16_updates_only_when_exact(
    distributed_setup, fp32_matmul_prec, update_dtype
):
    """Updates travel in BF16 exactly when Newton-Schulz returns BF16 values, and match EO."""
    world_size = distributed_setup.world_size
    if world_size < 2 or world_size % 2:
        pytest.skip("Requires an even number of ranks for two-rank DP meshes.")
    mesh = init_device_mesh("cuda", (world_size // 2, 2), mesh_dim_names=("replica", "dp"))["dp"]
    placements = Placements(
        dp_axes=[0], parameter=[RowAtomic()], gradient=[RowAtomic()], optimizer=[RowAtomic()]
    )
    device = distributed_setup.device
    torch.manual_seed(1234)
    model = TinyModel().to(device=device)
    reference = copy.deepcopy(model)
    with fully_shard_context(FsdpContext(device=device)):
        for layer in model.modules():
            if isinstance(layer, nn.Linear):
                fully_shard(layer, mesh=mesh, placements=placements)
    kwargs = dict(lr=0.05, momentum=0.9, fp32_matmul_prec=fp32_matmul_prec)
    names = [name for name, _ in model.named_parameters() if not name.startswith("block2.3")]
    params = dict(model.named_parameters())
    reference_params = dict(reference.named_parameters())
    optimizer = muon.FsdpMuon([params[name] for name in names], **kwargs)
    fully_shard_optimizer(optimizer, precision_aware=True)
    assert all(
        optimizer._update_dtype(pipeline.assignment) == update_dtype
        for pipeline in optimizer._group_pipelines
    )
    reference_optimizer = Muon([reference_params[name] for name in names], **kwargs)
    other = torch.optim.SGD([params[n] for n in params if n not in names], lr=0.01, foreach=False)
    fully_shard_optimizer(other)
    reference_other = torch.optim.SGD(
        [reference_params[n] for n in reference_params if n not in names], lr=0.01
    )
    inputs = torch.randn(4, 4, 8, device=device)
    reference_losses = _train(reference, (reference_optimizer, reference_other), inputs)
    losses = _train(model, (optimizer, other), inputs)
    torch.testing.assert_close(losses, reference_losses, atol=0, rtol=0)


@pytest.mark.parametrize("update_hook", ["pre", "post"])
def test_muon_preserves_instance_weight_update_hooks(distributed_setup, update_hook):
    """Instance-installed hooks affect updates just as they do in unsharded Muon."""
    _check_muon_matches_reference(
        distributed_setup,
        "hfsdp",
        torch.float32,
        "decoupled",
        False,
        {},
        8,
        update_hook=update_hook,
    )


def test_muon_syrk_warmup_preserves_rng_and_matches_tp_backend(distributed_setup):
    """First-use SYRK tuning completes before pipelined P2P and leaves training RNG alone."""
    from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon
    from megatron.core.process_groups_config import ProcessGroupCollection

    device = distributed_setup.device
    mesh = init_device_mesh("cuda", (distributed_setup.world_size, 1), mesh_dim_names=("dp", "tp"))
    placements = Placements(
        dp_axes=[0], parameter=[RowAtomic()], gradient=[RowAtomic()], optimizer=[RowAtomic()]
    )
    torch.manual_seed(137)
    model = nn.Sequential(nn.Linear(3072, 3072, bias=False), nn.Linear(3072, 3072, bias=False)).to(
        device
    )
    reference = copy.deepcopy(model)
    with fully_shard_context(FsdpContext(device=device)):
        for layer in model:
            fully_shard(layer, mesh=mesh["dp"], placements=placements)
    kwargs = dict(
        lr=1e-4,
        momentum=0.9,
        nesterov=False,
        weight_decay=0.0,
        use_syrk=True,
        num_ns_steps=2,
        coefficient_type="quintic",
        scale_mode="spectral",
        extra_scale_factor=1.0,
        fp32_matmul_prec="medium",
    )
    optimizer = muon.FsdpMuon(model.parameters(), num_groups_in_flight=8, **kwargs)
    fully_shard_optimizer(optimizer, precision_aware=True)
    reference_optimizer = TensorParallelMuon(
        reference.parameters(),
        pg_collection=ProcessGroupCollection(tp=mesh["tp"].get_group()),
        **kwargs,
    )
    inputs = torch.randn(2, 1, 3072, device=device)
    rng = torch.cuda.get_rng_state(device).clone()
    # Run the sharded path first, before the reference can populate tuning caches.
    losses = _train(model, (optimizer,), inputs)
    assert torch.equal(torch.cuda.get_rng_state(device), rng)
    reference_losses = _train(reference, (reference_optimizer,), inputs)
    torch.testing.assert_close(losses, reference_losses, atol=0, rtol=0)
    assert losses.isfinite().all()
