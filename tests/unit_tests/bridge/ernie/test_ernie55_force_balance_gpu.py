# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_force_balance_gpu.py
# Source license: Apache-2.0.

"""Check forced routing, real RNG replay, expert loads and bias updates at EP4."""

from __future__ import annotations

import math

import pytest
import torch

from tests.unit_tests.bridge.ernie.ernie55_test_utils import assert_all_ranks
from tests.unit_tests.bridge.ernie.test_ernie55_expert_load_gpu import _require_dispatcher
from tests.unit_tests.bridge.ernie.test_ernie55_moe_gpu import (  # noqa: F401 - pytest fixtures
    SEED,
    _fresh_moe_metrics,
    build_moe,
    ep4,
    make_config,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.run_only_on("GPU"),
    pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="the ERNIE 5.5 force-balance GPU test needs CUDA devices",
    ),
]

HYBRIDEP = dict(moe_token_dispatcher_type="flex", moe_flex_dispatcher_backend="hybridep")
CASES = {
    "alltoall": {},
    # The replay check of both trackers, which a node without HybridEP does not skip.
    "alltoall_recompute": dict(recompute_granularity="selective", recompute_modules=["moe"]),
    "hybridep": HYBRIDEP,
    "hybridep_recompute": dict(
        HYBRIDEP, recompute_granularity="selective", recompute_modules=["moe"]
    ),
}
HOT_RANK = 2
HOT_BIAS = 5.0
MICROBATCHES = 4
TOKENS = 1024
SIGMAS = 5.0


def _watch(moe) -> list[tuple[str, bool, torch.Tensor]]:
    """``(what, grad enabled, copy)`` of every router routing map and every experts' tokens-per-expert input."""
    seen: list[tuple[str, bool, torch.Tensor]] = []

    def router_output(module, args, output) -> None:
        seen.append(("routing map", torch.is_grad_enabled(), output[1].detach().clone()))

    def expert_input(module, args) -> None:
        seen.append(
            (
                "tokens per expert",
                torch.is_grad_enabled(),
                torch.as_tensor(args[1]).detach().cpu().clone(),
            )
        )

    moe.router.register_forward_hook(router_output)
    moe.experts.register_forward_pre_hook(expert_input)
    return seen


def _forward_backward(moe, hidden: torch.Tensor, generator: torch.Generator) -> tuple[bool, bool]:
    """One micro-batch; returns whether the output and the input gradient are finite."""
    hidden = hidden.requires_grad_(True)
    output, _ = moe(hidden)
    cotangent = torch.randn(output.shape, generator=generator, dtype=torch.float64)
    output.backward(cotangent.to(device=output.device, dtype=output.dtype))
    return bool(torch.isfinite(output).all()), bool(torch.isfinite(hidden.grad).all())


def run_force_balance_case(
    moe, pg_collection, *, microbatches: int, tokens: int, device
) -> list[str]:
    """Finish all collectives before reporting failures on any rank."""
    import torch.distributed as dist

    from megatron.core.distributed.finalize_model_grads import _update_router_expert_bias

    failures: list[str] = []
    ep_group, ep_rank, ep_size = pg_collection.ep, pg_collection.ep.rank(), pg_collection.ep.size()
    rank, local = dist.get_rank(), moe.num_local_experts
    config, router = moe.config, moe.router
    experts, topk = config.num_moe_experts, config.moe_router_topk
    replayed = bool(moe.moe_layer_recompute)
    seen = _watch(moe)

    routed_total = torch.zeros(experts, dtype=torch.int64, device=device)
    maps = []
    for microbatch in range(microbatches):
        first = len(seen)
        generator = torch.Generator().manual_seed(SEED + 1000 * microbatch + 17 * rank)
        hidden = torch.randn(
            tokens, 1, config.hidden_size, generator=generator, dtype=torch.float64
        )
        finite = _forward_backward(
            moe, hidden.to(device=device, dtype=config.params_dtype), generator
        )
        if not all(finite):
            failures.append(f"micro-batch {microbatch}: output/input gradient finite {finite}")
        events = seen[first:]
        route_events = [(grad, value) for what, grad, value in events if what == "routing map"]
        expert_events = [
            (grad, value) for what, grad, value in events if what == "tokens per expert"
        ]
        # With the MoE recompute: the forward without grad, then its replay with grad.
        expected_grads = [False, True] if replayed else [True]
        route_grads, expert_grads = [grad for grad, _ in route_events], [
            grad for grad, _ in expert_events
        ]
        if route_grads != expected_grads or expert_grads != expected_grads:
            failures.append(
                f"micro-batch {microbatch}: router/expert calls with grad {route_grads}/{expert_grads}, expected "
                f"{expected_grads}"
            )
            routed = torch.zeros(experts, dtype=torch.int64, device=device)
        else:
            forward_map = route_events[0][1]
            maps.append(forward_map)
            if not (forward_map.sum(dim=-1) == topk).all():
                failures.append(f"micro-batch {microbatch}: not {topk} experts per token")
            if replayed:
                if not torch.equal(route_events[1][1], forward_map):
                    failures.append(
                        f"micro-batch {microbatch}: the recompute replay selected other experts"
                    )
                if not torch.equal(expert_events[1][1], expert_events[0][1]):
                    failures.append(
                        f"micro-batch {microbatch}: the replay dispatched other tokens per expert"
                    )
            routed = forward_map.sum(dim=0).to(torch.int64)
        routed_total += routed
        # Every rank joins this collective, whatever its own checks found.
        routed_global = routed.clone()
        dist.all_reduce(routed_global, group=ep_group)
        received = expert_events[0][1].to(torch.int64).tolist() if expert_events else None
        expected = routed_global[ep_rank * local : (ep_rank + 1) * local].tolist()
        if received != expected:
            failures.append(
                f"micro-batch {microbatch}: local experts received {received}, routed {expected}"
            )
    if len(maps) == microbatches and any(torch.equal(a, b) for a, b in zip(maps, maps[1:])):
        failures.append("two micro-batches drew the same selection")

    # Load: the per-expert counts over ranks and micro-batches are Binomial(N, k / E).
    dist.all_reduce(routed_total, group=ep_group)
    total_tokens = tokens * microbatches * ep_size
    p = topk / experts
    mean, sigma = total_tokens * p, math.sqrt(total_tokens * p * (1 - p))
    deviation = (routed_total.double() - mean).abs().max().item() / sigma
    if deviation > SIGMAS:
        failures.append(
            f"per-expert counts {routed_total.tolist()}: max deviation {deviation:.2f} sigma > {SIGMAS}"
        )

    # The same tokens on every rank: the expert-parallel RNG state differs per EP rank, so the selections differ.
    generator = torch.Generator().manual_seed(SEED + 999)
    hidden = torch.randn(tokens, 1, config.hidden_size, generator=generator, dtype=torch.float64)
    first = len(seen)
    _forward_backward(moe, hidden.to(device=device, dtype=config.params_dtype), generator)
    same_tokens_map = next(value for what, _, value in seen[first:] if what == "routing map").to(
        torch.uint8
    )
    gathered = [torch.zeros_like(same_tokens_map) for _ in range(ep_size)]
    dist.all_gather(gathered, same_tokens_map, group=ep_group)
    if ep_size > 1 and any(
        torch.equal(gathered[ep_rank], other) for i, other in enumerate(gathered) if i != ep_rank
    ):
        failures.append("another EP rank drew the same selection for the same tokens")

    # Megatron-Core's bias update on the forced counts, an all-reduce of the int64 counts and
    # b <- b + rate * sign(mean(c) - c) in fp32 (written out as get_updated_expert_bias computes it).
    counts = router.local_tokens_per_expert.clone()
    dist.all_reduce(counts, group=pg_collection.tp_dp_cp)
    direction = torch.sign(counts.sum() - counts * experts).to(router.expert_bias.dtype)
    expected_bias = router.expert_bias + direction * config.moe_router_bias_update_rate
    _update_router_expert_bias([router], config, tp_dp_cp_group=pg_collection.tp_dp_cp)
    if not (
        torch.isfinite(router.expert_bias).all() and torch.equal(router.expert_bias, expected_bias)
    ):
        failures.append(
            f"bias update {router.expert_bias.tolist()}, expected {expected_bias.tolist()}"
        )

    return failures


@pytest.mark.parametrize(
    "case,tracker",
    [
        ("alltoall", "megatron"),
        ("alltoall_recompute", "megatron"),
        ("alltoall_recompute", "te"),
        ("hybridep", "megatron"),
        ("hybridep_recompute", "te"),
    ],
)
def test_forced_balance_routes_uniformly_and_replays_the_same_experts(ep4, case, tracker):
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    _require_dispatcher(CASES[case])
    device = torch.cuda.current_device()
    model_parallel_cuda_manual_seed(SEED, te_rng_tracker=tracker == "te", force_reset_rng=True)
    try:
        config = make_config(
            ernie_router_force_balance=True, use_te_rng_tracker=tracker == "te", **CASES[case]
        )
        moe = build_moe(config, ep4, device=device)
        assert moe.router.force_balance and moe.moe_layer_recompute is ("recompute" in case)
        local = moe.num_local_experts
        with torch.no_grad():
            moe.router.expert_bias[HOT_RANK * local : (HOT_RANK + 1) * local] += HOT_BIAS
        failures = run_force_balance_case(
            moe, ep4, microbatches=MICROBATCHES, tokens=TOKENS, device=device
        )
    finally:
        model_parallel_cuda_manual_seed(SEED, force_reset_rng=True)
    assert_all_ranks(failures, f"{case} {tracker}")
