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

# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_expert_load_gpu.py
# Source license: Apache-2.0.

"""Check that EP4 expert load diagnostics report the dispatch without perturbing it.

Run all four ranks with CUBLAS_WORKSPACE_CONFIG=:4096:8.
"""

from __future__ import annotations

import itertools
import json
import os

import pytest
import torch

from tests.unit_tests.bridge.ernie.ernie55_test_utils import assert_all_ranks
from tests.unit_tests.bridge.ernie.test_ernie55_moe_gpu import (  # noqa: F401 - pytest fixtures
    EP,
    HIDDEN,
    SEED,
    TOKENS,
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
        reason="the ERNIE 5.5 expert-load GPU test needs CUDA devices",
    ),
]

HYBRIDEP = dict(moe_token_dispatcher_type="flex", moe_flex_dispatcher_backend="hybridep")
CASES = {
    "alltoall": {},
    "hybridep": HYBRIDEP,
    "hybridep_recompute": dict(
        HYBRIDEP, recompute_granularity="selective", recompute_modules=["moe"]
    ),
}
HOT_RANK = 2
HOT_BIAS = 0.2
STEPS, MICROBATCHES = 2, 2
PLAIN_PASSES = 4


def _hybridep_available() -> bool:
    try:
        from megatron.core.transformer.moe import fused_a2a
    except Exception:  # noqa: BLE001 - any import failure means no HybridEP
        return False
    return bool(getattr(fused_a2a, "HAVE_HYBRIDEP", False))


@pytest.fixture
def deterministic_algorithms():
    """Save the deterministic mode while keeping training's uninitialized-memory policy."""
    previous = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.utils.deterministic.fill_uninitialized_memory,
    )
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    yield
    torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
    torch.utils.deterministic.fill_uninitialized_memory = previous[2]


def _watch(moe) -> list[tuple[str, torch.Tensor | None]]:
    """Capture the router and dispatcher outputs before the diagnostic sees them."""
    seen: list[tuple[str, torch.Tensor | None]] = []

    def keep(name: str, value) -> None:
        seen.append((name, None if value is None else torch.as_tensor(value).detach().clone()))

    def router_outputs(module, args, output) -> None:
        keep("router probs", output[0])
        keep("router routing map", output[1])

    def expert_inputs(module, args) -> None:
        for name, value in zip(
            ("dispatched tokens", "tokens per expert", "dispatched probs"), args
        ):
            keep(name, value)

    moe.router.register_forward_hook(router_outputs)
    moe.experts.register_forward_pre_hook(expert_inputs)
    return seen


def _pass(moe, seen, seed, device):
    import torch.distributed as dist

    first = len(seen)
    generator = torch.Generator().manual_seed(SEED + 1000 * seed + 17 * dist.get_rank())
    hidden = torch.randn(TOKENS, 1, HIDDEN, generator=generator, dtype=torch.float64)
    hidden = hidden.to(device=device, dtype=moe.config.params_dtype).requires_grad_(True)
    output, _ = moe(hidden)
    cotangent = torch.randn(output.shape, generator=generator, dtype=torch.float64)
    output.backward(cotangent.to(device=device, dtype=output.dtype))
    return output.detach().clone(), hidden.grad.detach().clone(), seen[first:]


def _bitwise(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None:
        return a is b
    return a.dtype == b.dtype and a.shape == b.shape and a.device == b.device and torch.equal(a, b)


def _max_difference(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.double() - b.double()).abs().max().item()


def _probe_failures(plain, probed):
    """Dispatcher copies must match exactly. Only reductions may vary with arrival order."""
    failures = []
    reference = plain[-1][2]
    names = [name for name, _ in reference]
    if "router routing map" not in names or "tokens per expert" not in names:
        failures.append("missing router or expert calls")
    for i, (_, _, watched) in enumerate([*plain, probed]):
        if [name for name, _ in watched] != names:
            failures.append(f"pass {i}: unexpected router or expert calls")
            continue
        for (name, value), (_, expected) in zip(watched, reference):
            if not _bitwise(value, expected):
                failures.append(f"pass {i}: {name} changed")
    for index, name in enumerate(("output", "d input")):
        values = [result[index] for result in plain]
        if all(_bitwise(values[0], v) for v in values[1:]):
            if not _bitwise(values[-1], probed[index]):
                failures.append(f"{name} changed despite bitwise-repeatable plain passes")
        else:
            spread = max(_max_difference(a, b) for a, b in itertools.combinations(values, 2))
            difference = _max_difference(values[-1], probed[index])
            if not difference <= 2 * spread:
                failures.append(f"{name} changed by {difference} (plain spread {spread})")
    return failures


def _require_dispatcher(options):
    if options.get("moe_flex_dispatcher_backend") == "hybridep" and not _hybridep_available():
        reason = "HybridEP (DeepEP's hybrid_ep) is not installed"
        if os.environ.get("ERNIE55_GPU_STRICT") == "1":
            pytest.fail(
                f"{reason} (ERNIE55_GPU_STRICT=1 turns this skip into a failure)", pytrace=False
            )
        pytest.skip(reason)


@pytest.mark.parametrize("case", sorted(CASES))
def test_expert_load_records_match_the_dispatch(ep4, case, tmp_path, deterministic_algorithms):
    import torch.distributed as dist

    from megatron.bridge.models.ernie.modeling_ernie55.expert_load import ExpertLoadRecorder

    _require_dispatcher(CASES[case])
    device = torch.cuda.current_device()
    moe = build_moe(make_config(**CASES[case]), ep4, device=device)
    assert moe.moe_layer_recompute is ("recompute" in case)
    ep_group, ep_rank, local = ep4.ep, ep4.ep.rank(), moe.num_local_experts
    with torch.no_grad():
        moe.router.expert_bias[HOT_RANK * local : (HOT_RANK + 1) * local] += HOT_BIAS
    failures: list[str] = []
    seen = _watch(moe)

    # The same tokens (seed 0) without the probe, then with it as the first probed micro-batch.
    plain = [_pass(moe, seen, seed=0, device=device) for _ in range(PLAIN_PASSES)]
    recorder = ExpertLoadRecorder(str(tmp_path), window=(0, STEPS))
    recorder.attach(moe)
    results = []
    for step in range(STEPS):
        for microbatch in range(MICROBATCHES):
            recorder.begin_microbatch(step)
            results.append(_pass(moe, seen, seed=step * MICROBATCHES + microbatch, device=device))
    labels = [(record[0], record[1]) for record in recorder._records]
    if labels != [
        (step, microbatch) for step in range(STEPS) for microbatch in range(MICROBATCHES)
    ]:
        failures.append(f"records {labels}")
    if not all(
        isinstance(record[4], torch.Tensor) and record[4].is_cuda for record in recorder._records
    ):
        failures.append("routed counts left the GPU inside the window")
    # Check record counts on every rank before the per-record collectives.
    assert_all_ranks(failures, case)
    # Every rank takes part in every collective, whatever its own checks found.
    records = recorder.records()
    for record in records:
        routed = torch.tensor(record["routed"], dtype=torch.int64, device=device)
        dist.all_reduce(routed, group=ep_group)
        expected = routed[ep_rank * local : (ep_rank + 1) * local].tolist()
        if record["received"] != expected:
            failures.append(
                f"step {record['step']} mb {record['microbatch']}: received {record['received']}, {expected}"
            )
    received = torch.tensor(
        [sum(sum(record["received"]) for record in records)], dtype=torch.int64, device=device
    )
    gathered = [torch.zeros_like(received) for _ in range(EP)]
    dist.all_gather(gathered, received, group=ep_group)
    loads = [int(load.item()) for load in gathered]
    if loads.index(max(loads)) != HOT_RANK:
        failures.append(
            f"received per EP rank {loads}: the raised expert bias did not make rank {HOT_RANK} the busiest"
        )

    recorder.begin_microbatch(STEPS)
    payload = json.loads(open(recorder.dumped_path).read())
    if (
        payload["records"] != records
        or payload["ep_rank"] != ep_rank
        or payload["num_local_experts"] != local
    ):
        failures.append("the file does not hold the records")

    failures.extend(_probe_failures(plain, results[0]))
    assert_all_ranks(failures, case)
