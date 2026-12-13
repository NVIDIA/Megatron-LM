# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for micro-batch Quantile Balancing frozen_expert_bias and zero-count safety."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed.finalize_model_grads import _update_router_qb_beta
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig


def _make_stub_qb_router(
    beta_values, accum_values=None, count_value=0, frozen=False, training=True, device="cpu"
):
    """Create a lightweight module carrying micro-batch QB buffers."""
    router = torch.nn.Module()
    beta = torch.tensor(beta_values, dtype=torch.float32, device=device)
    accum = (
        torch.zeros_like(beta)
        if accum_values is None
        else torch.tensor(accum_values, dtype=torch.float32, device=device)
    )
    router.register_buffer("qb_beta", beta)
    router.register_buffer("qb_beta_accum", accum, persistent=False)
    router.register_buffer(
        "qb_beta_count",
        torch.tensor(count_value, dtype=torch.long, device=device),
        persistent=False,
    )
    router.frozen_expert_bias = frozen
    router.train(training)
    return router


@pytest.mark.parametrize("ema", [0.0, 0.9])
def test_qb_microbatch_zero_count_preserves_beta(ema):
    """Zero accumulated microbatches must preserve qb_beta rather than wiping/decaying it."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    init_beta = [0.5, -0.5, 0.25, -0.25]
    model = torch.nn.Module()
    model.router = _make_stub_qb_router(init_beta, count_value=0, device=device)
    cfg = SimpleNamespace(moe_router_quantile_balancing_ema=ema)

    _update_router_qb_beta([model], cfg, dp_cp_group=None)

    expected = torch.tensor(init_beta, dtype=torch.float32, device=device)
    assert torch.equal(model.router.qb_beta, expected)


def test_qb_microbatch_partial_freeze_updates_only_unfrozen_routers():
    """Frozen routers (e.g., base layers during MTP/QAD training) must not change qb_beta."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_init = [0.4, -0.4, 0.2, -0.2]
    mtp_init = [0.1, -0.1, 0.05, -0.05]

    model = torch.nn.Module()
    model.base_router = _make_stub_qb_router(
        base_init, accum_values=[1.0, -1.0, 0.5, -0.5], count_value=2, frozen=True, device=device
    )
    model.mtp_router = _make_stub_qb_router(
        mtp_init, accum_values=[2.0, 0.0, -2.0, 0.0], count_value=2, frozen=False, device=device
    )
    cfg = SimpleNamespace(moe_router_quantile_balancing_ema=0.0)

    _update_router_qb_beta([model], cfg, dp_cp_group=None)

    assert torch.equal(
        model.base_router.qb_beta, torch.tensor(base_init, dtype=torch.float32, device=device)
    )
    torch.testing.assert_close(
        model.mtp_router.qb_beta,
        torch.tensor([1.0, 0.0, -1.0, 0.0], dtype=torch.float32, device=device),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TopKRouter requires CUDA")
def test_topk_router_microbatch_qb_respects_frozen_expert_bias():
    """TopKRouter._quantile_balancing_routing skips accumulation when frozen_expert_bias=True."""
    pg = ProcessGroupCollection()
    pg.tp = None
    pg.expt_tp = None
    pg.cp = None
    pg.tp_cp = None
    pg.tp_dp_cp = None

    cfg = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_router_load_balancing_type="quantile_balancing",
        moe_router_quantile_balancing_estimation_scope="micro_batch",
        moe_aux_loss_coeff=0.0,
        moe_router_quantile_balancing_ema=0.0,
        bf16=False,
        params_dtype=torch.float32,
    )
    router = TopKRouter(cfg, pg_collection=pg).cuda()
    router.train()
    init_beta = torch.tensor([0.5, -0.5, 0.25, -0.25], device="cuda", dtype=torch.float32)
    router.qb_beta.copy_(init_beta)

    x = torch.randn(16, 1, 32, device="cuda", requires_grad=True)

    # Frozen bias: forward routes normally without mutating qb_beta_accum / qb_beta_count.
    router.frozen_expert_bias = True
    router(x)
    assert router.qb_beta_count.item() == 0
    assert torch.count_nonzero(router.qb_beta_accum).item() == 0

    model = torch.nn.Module()
    model.router = router
    _update_router_qb_beta([model], cfg, dp_cp_group=None)
    assert torch.equal(router.qb_beta, init_beta)

    # Unfrozen + torch.no_grad(): zero observations must preserve qb_beta instead of zeroing it.
    router.frozen_expert_bias = False
    with torch.no_grad():
        router(x)
    assert router.qb_beta_count.item() == 0
    _update_router_qb_beta([model], cfg, dp_cp_group=None)
    assert torch.equal(router.qb_beta, init_beta)

    # Unfrozen + grad enabled: accumulates and updates qb_beta cleanly.
    router(x)
    assert router.qb_beta_count.item() == 1
    _update_router_qb_beta([model], cfg, dp_cp_group=None)
    assert not torch.equal(router.qb_beta, init_beta)
    assert torch.abs(router.qb_beta.mean()).item() < 1e-6


def test_qb_microbatch_uneven_dp_counts_exact_weighted_average():
    """Distributed check: zero-count or uneven-count ranks must not bias the global qb_beta mean."""
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size() < 2:
        pytest.skip("Requires distributed world_size >= 2")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    init_beta = [0.5, -0.5, 0.25, -0.25]

    model = torch.nn.Module()
    if rank == 0:
        # Rank 0 observed 3 microbatches with mean [2.0, -2.0, 1.0, -1.0].
        model.router = _make_stub_qb_router(
            init_beta, accum_values=[6.0, -6.0, 3.0, -3.0], count_value=3, device=device
        )
    elif rank == 1:
        # Rank 1 observed 1 microbatch with mean [0.0, 0.0, -1.0, 1.0].
        model.router = _make_stub_qb_router(
            init_beta, accum_values=[0.0, 0.0, -1.0, 1.0], count_value=1, device=device
        )
    else:
        # Remaining ranks observed 0 microbatches.
        model.router = _make_stub_qb_router(
            init_beta, accum_values=[0.0, 0.0, 0.0, 0.0], count_value=0, device=device
        )

    cfg = SimpleNamespace(moe_router_quantile_balancing_ema=0.0)
    _update_router_qb_beta([model], cfg, dp_cp_group=torch.distributed.group.WORLD)

    # Exact count-weighted mean across all ranks: ([6, -6, 2, -2] / 4) = [1.5, -1.5, 0.5, -0.5].
    expected = torch.tensor([1.5, -1.5, 0.5, -0.5], dtype=torch.float32, device=device)
    torch.testing.assert_close(model.router.qb_beta, expected, atol=1e-6, rtol=1e-6)

    # All-zero across every rank must preserve qb_beta identically across all ranks.
    model.router.qb_beta.copy_(torch.tensor(init_beta, dtype=torch.float32, device=device))
    model.router.qb_beta_accum.zero_()
    model.router.qb_beta_count.zero_()
    _update_router_qb_beta([model], cfg, dp_cp_group=torch.distributed.group.WORLD)
    assert world_size >= 2
    assert torch.equal(
        model.router.qb_beta, torch.tensor(init_beta, dtype=torch.float32, device=device)
    )
