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

# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_force_balance.py
# Source license: Apache-2.0.

"""Compare forced expert routing against the score-based gate and gradient oracle.

Exercise both ordinary and graph-safe RNG trackers through real checkpoint replay.
The GPU companion checks distributed execution. Forced routing changes training math."""

import contextlib
import logging
import math

import pytest
import torch

from megatron.bridge.models.ernie.modeling_ernie55 import fused_dispatch
from megatron.bridge.models.ernie.modeling_ernie55 import moe as ernie_moe
from megatron.bridge.models.ernie.modeling_ernie55 import validate_ernie55_moe_config
from megatron.core.distributed.finalize_model_grads import _update_router_expert_bias
from megatron.core.tensor_parallel import random as tp_random
from megatron.core.transformer.utils import precision_aware_checkpoint
from tests.unit_tests.bridge.ernie.ernie55_test_utils import SINGLE_PROCESS_SKIP
from tests.unit_tests.bridge.ernie.test_ernie55_moe import (  # noqa: F401 - pytest fixtures
    BATCH,
    EXPERTS,
    HIDDEN,
    PROB_TOL,
    RATE,
    SEQ,
    TOL,
    TOPK,
    _assert_close,
    _config,
    _fresh_moe_metrics,
    _moe,
    _oracle_scores,
    _router,
    _router_tensors,
    pg_collection,
)

pytestmark = [pytest.mark.unit, SINGLE_PROCESS_SKIP]

SEED = 1234
# The states model_parallel_cuda_manual_seed(SEED) adds on rank 0 (TP, EP and ETP rank 0).
_TRACKER_SEEDS = {
    tp_random.get_data_parallel_rng_tracker_name(): SEED,
    tp_random._MODEL_PARALLEL_RNG_TRACKER_NAME: SEED + 2718,
    tp_random.get_expert_parallel_rng_tracker_name(): SEED + 1024,
}
_MOE_RECOMPUTE = dict(recompute_granularity="selective", recompute_modules=["moe"])
_FULL_RECOMPUTE = dict(
    recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1
)


def _get_cpu_rng_state(device="cuda", clone: bool = False, graph_safe: bool = False):
    if not graph_safe:
        return torch.get_rng_state()
    return torch.default_generator.clone_state() if clone else torch.default_generator


def _set_cpu_rng_state(new_state, device=-1, graph_safe: bool = False) -> None:
    """``_set_cuda_rng_state`` on the CPU generator; a graph-safe state is a generator, whose contents are taken."""
    if graph_safe:
        torch.default_generator.set_state(new_state.get_state())
    else:
        torch.set_rng_state(new_state)


def _install_cpu_rng_tracker(monkeypatch, tracker, states: dict) -> None:
    """Install ``tracker`` with ``states`` as the process tracker and point the CUDA state accessors at the CPU
    generator, which ``RandomSTE`` draws from for CPU tensors."""
    tracker.set_states(states)
    monkeypatch.setattr(tp_random, "_CUDA_RNG_STATE_TRACKER", tracker)
    monkeypatch.setattr(tp_random, "_CUDA_RNG_STATE_TRACKER_INITIALIZED", True)
    monkeypatch.setattr(tp_random, "_get_cuda_rng_state", _get_cpu_rng_state)
    monkeypatch.setattr(tp_random, "_set_cuda_rng_state", _set_cpu_rng_state)
    # fork() warns when the CPU generator moves inside it; here the CPU generator is the one it forks.
    monkeypatch.setattr(logging.getLogger(tp_random.__name__), "disabled", True)


@pytest.fixture
def cpu_rng_tracker(monkeypatch):
    """Let Core run its native checkpoint path against the CPU generator."""
    tracker = tp_random.CudaRNGStatesTracker()
    states = {
        name: torch.Generator().manual_seed(seed).get_state()
        for name, seed in _TRACKER_SEEDS.items()
    }
    _install_cpu_rng_tracker(monkeypatch, tracker, states)
    return tracker


class _GraphSafeCpuRNGStatesTracker(tp_random.CudaRNGStatesTracker):
    """Model TE's live generator handles by copying CPU states into and out of each fork."""

    def __init__(self) -> None:
        super().__init__()  # use_cudagraphable_rng=True here would assert that torch has CUDA graphs
        self.use_cudagraphable_rng = True

    @contextlib.contextmanager
    def fork(self, name: str = tp_random._MODEL_PARALLEL_RNG_TRACKER_NAME):
        generator, outer = self.states_[name], torch.default_generator.get_state()
        torch.default_generator.set_state(generator.get_state())
        try:
            yield
        finally:
            generator.set_state(torch.default_generator.get_state())
            torch.default_generator.set_state(outer)


@pytest.fixture
def graph_safe_cpu_rng_tracker(monkeypatch):
    tracker = _GraphSafeCpuRNGStatesTracker()
    _install_cpu_rng_tracker(
        monkeypatch,
        tracker,
        {name: torch.Generator().manual_seed(seed) for name, seed in _TRACKER_SEEDS.items()},
    )
    # The checkpoint asks this before a graph-safe snapshot or restore; a CPU build of torch raises instead of False.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert tp_random.is_graph_safe_cuda_rng_tracker(tracker)
    return tracker


# The recompute tests run with each tracker; Megatron-Core's checkpoint takes this kind of snapshot of it.
_RNG_TRACKERS = {"megatron": "cpu_rng_tracker", "graph_safe": "graph_safe_cpu_rng_tracker"}


def _copy_states(states: dict) -> dict:
    """A copy of tracker states (state tensors, or a graph-safe tracker's generators), to start several runs from the
    same draws (``set_states`` keeps the dict it gets)."""
    return {
        name: state.clone_state() if isinstance(state, torch.Generator) else state.clone()
        for name, state in states.items()
    }


def _hidden(seed: int) -> torch.Tensor:
    return torch.randn(
        SEQ, BATCH, HIDDEN, generator=torch.Generator().manual_seed(seed)
    ).requires_grad_(True)


def _oracle_gates(
    scores: torch.Tensor, routing_map: torch.Tensor, scale: torch.Tensor, *, normalize: bool
) -> torch.Tensor:
    """fp64 gate values ``[N, E]`` of a given selection: the selected unbiased scores, normalized, times the scale."""
    selected = routing_map.to(scores.dtype)
    gates = scores * selected
    if normalize and routing_map.sum(dim=-1).max() > 1:
        gates = gates / (gates.sum(dim=-1, keepdim=True) + 1e-20)
    return gates * scale * selected


def test_selection_is_uniform_and_ignores_the_scores_and_the_bias(pg_collection, cpu_rng_tracker):
    """Scores and bias that send every token to experts 0..k-1; forced, every expert gets N k / E within 5 sigma."""
    experts, topk, tokens = 64, 8, 65536
    scores = torch.full((tokens, experts), 0.1)
    scores[:, :topk] = 1.9
    bias = torch.zeros(experts)
    bias[:topk] = 1.0

    natural = _router(_config(num_moe_experts=experts, moe_router_topk=topk), pg_collection)
    with torch.no_grad():
        natural.expert_bias.copy_(bias)
    assert not natural.force_balance
    before = cpu_rng_tracker.get_states()
    _, natural_map = natural.routing(scores)
    assert natural_map[:, :topk].all() and not natural_map[:, topk:].any()
    after = cpu_rng_tracker.get_states()
    assert all(
        after[name] is before[name] for name in before
    ), "the off path forked the RNG tracker"

    forced = _router(
        _config(num_moe_experts=experts, moe_router_topk=topk, ernie_router_force_balance=True),
        pg_collection,
    )
    assert forced.force_balance is True
    with torch.no_grad():
        forced.expert_bias.copy_(bias)
    start = _copy_states(cpu_rng_tracker.get_states())
    probs, routing_map = forced.routing(scores)
    assert torch.equal(
        routing_map.sum(dim=-1), torch.full((tokens,), topk)
    ), "k distinct experts per token"
    assert torch.equal(
        forced.local_tokens_per_expert, routing_map.sum(dim=0)
    ), "the forced selection is counted"

    counts = routing_map.sum(dim=0).double()
    p = topk / experts
    mean, variance = tokens * p, tokens * p * (1 - p)
    deviation = (counts - mean).abs().max().item()
    assert deviation <= 5 * math.sqrt(variance), f"max |count - {mean}| = {deviation} > 5 sigma"
    statistic = (experts - 1) / experts * ((counts - mean) ** 2).sum().item() / variance
    assert statistic <= 140, f"chi-square statistic {statistic:.1f} (63 degrees of freedom) > 140"

    # Bias updates use the forced counts, but the changed bias cannot influence the selection.
    _update_router_expert_bias([forced], forced.config, tp_dp_cp_group=pg_collection.tp_dp_cp)
    direction = torch.sign(counts.mean() - counts)
    torch.testing.assert_close(
        forced.expert_bias.double(), bias.double() + RATE * direction, rtol=0, atol=2**-24
    )
    cpu_rng_tracker.set_states(_copy_states(start))
    _, replay = forced.routing(scores)
    assert torch.equal(replay, routing_map)

    # The draw alone selects: other scores and another bias from the same RNG state select the same experts.
    cpu_rng_tracker.set_states(_copy_states(start))
    with torch.no_grad():
        forced.expert_bias.copy_(-bias)
    _, same_map = forced.routing(
        torch.rand(tokens, experts, generator=torch.Generator().manual_seed(7))
    )
    assert torch.equal(same_map, routing_map)
    # The tracker moves on: the next call draws other experts.
    _, next_map = forced.routing(scores)
    assert not torch.equal(next_map, routing_map)
    assert torch.isfinite(probs).all() and (probs >= 0).all()


@pytest.mark.parametrize("normalize", [True, False])
def test_gates_and_gradients_match_the_oracle_of_the_drawn_selection(
    pg_collection, cpu_rng_tracker, normalize
):
    """Gates are the unbiased scores of the drawn experts, normalized and scaled; gradients reach every gate param."""
    router = _router(
        _config(ernie_norm_topk_prob=normalize, ernie_router_force_balance=True),
        pg_collection,
        seed=11,
    )
    hidden = torch.randn(
        SEQ, BATCH, HIDDEN, generator=torch.Generator().manual_seed(4), dtype=torch.float64
    )
    hidden_module = hidden.float().requires_grad_(True)
    hidden_oracle = hidden_module.detach().double().requires_grad_(True)
    state, _ = _router_tensors(router)

    probs, routing_map = router(hidden_module)
    scores = _oracle_scores(hidden_oracle.reshape(-1, HIDDEN), state["weight"], state["weight_1"])
    natural_map = torch.zeros_like(routing_map).scatter(
        -1, (scores + router.expert_bias.double()).topk(TOPK, dim=-1).indices, True
    )
    assert not torch.equal(
        routing_map, natural_map
    ), "the draw happened to pick the natural selection"
    expected = _oracle_gates(
        scores, routing_map, state["routed_scaling_factor_param"], normalize=normalize
    )
    assert (probs.double() - expected.detach()).abs().max().item() <= PROB_TOL
    assert torch.equal(probs != 0, routing_map)

    cotangent = torch.randn(
        probs.shape, generator=torch.Generator().manual_seed(5), dtype=torch.float64
    )
    (probs * cotangent.float()).sum().backward()
    (expected * cotangent).sum().backward()
    for name in ("weight", "weight_1", "routed_scaling_factor_param"):
        _assert_close(getattr(router, name).grad, state[name].grad, TOL, f"d {name}")
    _assert_close(hidden_module.grad, hidden_oracle.grad, TOL, "d input")
    assert router.expert_bias.grad is None


def test_saturated_scores_keep_the_gates_and_gradients_finite(pg_collection, cpu_rng_tracker):
    """Drawn experts whose scores are exactly 0 (saturated sigmoids) give 0 gates and finite gradients, never NaN."""
    router = _router(_config(ernie_router_force_balance=True), pg_collection, seed=13)
    scores = torch.zeros(512, EXPERTS)
    scores[::2, : EXPERTS // 2] = (
        2.0  # odd rows: all zero; even rows: half the experts saturated high
    )
    scores.requires_grad_(True)
    probs, routing_map = router.routing(scores)
    assert torch.isfinite(probs).all() and (probs >= 0).all()
    assert not probs[1::2].any(), "rows of zero scores must give zero gates"
    cotangent = torch.rand(probs.shape, generator=torch.Generator().manual_seed(6)) - 0.5
    (probs * cotangent).sum().backward()
    assert torch.isfinite(scores.grad).all()
    assert torch.isfinite(router.routed_scaling_factor_param.grad).all()


def _forward_backward(moe, hidden: torch.Tensor, *, full_recompute: bool) -> torch.Tensor:
    if full_recompute:
        # What megatron.core.recompute.checkpointed_forward does around the layers (BF16: tensor_parallel.checkpoint).
        output = precision_aware_checkpoint(lambda x: moe(x)[0], moe.config, None, hidden)
    else:
        output, _ = moe(hidden)
    cotangent = torch.randn(output.shape, generator=torch.Generator().manual_seed(99))
    output.backward(cotangent)
    return output.detach()


@pytest.mark.parametrize("rng_tracker", sorted(_RNG_TRACKERS))
@pytest.mark.parametrize("recompute", ["moe", "full"])
def test_recompute_is_bitwise_the_run_without_it(pg_collection, request, recompute, rng_tracker):
    """Same draws, with and without recompute: output, gradients and token counts are bitwise equal."""
    tracker = request.getfixturevalue(_RNG_TRACKERS[rng_tracker])
    start = _copy_states(tracker.get_states())
    results = {}
    for replayed in (False, True):
        tracker.set_states(_copy_states(start))
        overrides = (
            {} if not replayed else (_MOE_RECOMPUTE if recompute == "moe" else _FULL_RECOMPUTE)
        )
        moe = _moe(_config(ernie_router_force_balance=True, **overrides), pg_collection, seed=33)
        calls = []

        def observe(module, args, output):
            calls.append((torch.is_grad_enabled(), output[1].detach().clone()))

        moe.router.register_forward_hook(observe)
        hidden = _hidden(50)
        output = _forward_backward(moe, hidden, full_recompute=replayed and recompute == "full")
        assert [grad for grad, _ in calls] == ([False, True] if replayed else [True])
        if replayed:
            assert torch.equal(calls[0][1], calls[1][1])
        results[replayed] = (
            output,
            hidden.grad,
            {name: param.grad.clone() for name, param in moe.named_parameters()},
            moe.router.local_tokens_per_expert,
            calls[0][1],
        )
    torch.testing.assert_close(results[False], results[True], rtol=0, atol=0)


def test_flag_must_be_a_bool():
    value = 1
    with pytest.raises(ValueError, match="ernie_router_force_balance must be a bool"):
        _config(ernie_router_force_balance=value)
    # The router's own check, for configs that never ran Ernie55TransformerConfig.finalize.
    with pytest.raises(
        ValueError, match=r"^ERNIE 5\.5 MoE: ernie_router_force_balance must be a bool"
    ):
        validate_ernie55_moe_config(_with_fields(ernie_router_force_balance=value))


def test_megatron_core_force_load_balancing_stays_rejected_and_points_at_the_flag():
    with pytest.raises(
        ValueError, match=r"moe_router_force_load_balancing .*ernie_router_force_balance=True"
    ):
        _config(moe_router_force_load_balancing=True)


def _with_fields(**fields):
    """A finalized config with fields changed afterwards (Megatron-Core's own FP8 checks need Transformer Engine)."""
    config = _config()
    for name, value in fields.items():
        assert hasattr(config, name), name
        setattr(config, name, value)
    return config


@pytest.mark.parametrize(
    "recompute,tracker,precision",
    [
        (_MOE_RECOMPUTE, dict(use_te_rng_tracker=True), dict(fp8="hybrid")),
        (_FULL_RECOMPUTE, dict(cuda_graph_impl="local"), dict(fp4="nvfp4")),
    ],
)
def test_replay_through_transformer_engines_checkpoint_is_rejected(recompute, tracker, precision):
    config = _with_fields(ernie_router_force_balance=True, **recompute, **tracker, **precision)
    with pytest.raises(ValueError, match=r"^ERNIE 5\.5 MoE: .*needs BF16"):
        validate_ernie55_moe_config(config)


def test_replay_needs_a_megatron_core_that_rewinds_graph_safe_states(monkeypatch):
    config = _with_fields(
        ernie_router_force_balance=True, **_MOE_RECOMPUTE, use_te_rng_tracker=True
    )
    assert (
        ernie_moe._checkpoint_rewinds_graph_safe_rng()
    ), "this Megatron-Core (dev 2f2f8ebae or later) rewinds"
    validate_ernie55_moe_config(config)

    def main_set_all_rng_states(cpu_rng_state, cuda_rng_state, cuda_rng_state_tracker):
        """The signature of Megatron-Core main's, which snapshots generator handles."""

    monkeypatch.setattr(tp_random, "_set_all_rng_states", main_set_all_rng_states)
    with pytest.raises(ValueError, match=r"^ERNIE 5\.5 MoE: .*2f2f8ebae \(#5841\)"):
        validate_ernie55_moe_config(config)


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param(dict(fp8="hybrid", use_te_rng_tracker=True), id="fp8-without-recompute"),
        pytest.param(dict(fp8="hybrid", **_MOE_RECOMPUTE), id="fp8-recompute-plain-tracker"),
        pytest.param(
            dict(
                recompute_granularity="selective",
                recompute_modules=["moe_act"],
                fp8="hybrid",
                use_te_rng_tracker=True,
            ),
            id="moe-act-recompute-keeps-the-router",
        ),
    ],
)
def test_configurations_without_an_unsafe_replay_are_accepted(fields):
    validate_ernie55_moe_config(_with_fields(ernie_router_force_balance=True, **fields))


def test_every_rank_warns_once(pg_collection, monkeypatch, caplog):
    monkeypatch.setattr(fused_dispatch, "_STATE", fused_dispatch._DispatchState())
    with caplog.at_level(logging.WARNING, logger=fused_dispatch.__name__):
        _router(_config(), pg_collection)
        assert not any(
            "ernie_router_force_balance" in record.getMessage() for record in caplog.records
        )
        for _ in range(2):
            _router(_config(ernie_router_force_balance=True), pg_collection)
    warnings = [
        record for record in caplog.records if "ernie_router_force_balance" in record.getMessage()
    ]
    assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING
