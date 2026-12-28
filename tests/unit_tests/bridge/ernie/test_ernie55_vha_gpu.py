# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_vha_gpu.py
# Source license: Apache-2.0.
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

"""Check batched VHA against matmul for contiguous H and head-major D outputs.

Use fp64 accumulation to catch premature bf16 rounding, profile activation
copies, replay on fresh rows and time eager and captured training steps."""

import logging
import math
import os
import statistics

import pytest
import torch

from tests.unit_tests.bridge.ernie import ernie55_vha_utils as bench
from tests.unit_tests.bridge.ernie.ernie55_test_utils import skip_unavailable_gpu

logger = logging.getLogger(__name__)

pytestmark = [pytest.mark.unit, pytest.mark.run_only_on("GPU")]


# (case, rows, batch): the SFT recipe's cases, one token, an odd token count and a batch of 3 sequences.
_SHAPES = [("h", 4096, 1), ("d", 4096, 1), ("h", 1, 1), ("h", 37, 1), ("d", 5, 3)]
_MAX_FACTOR_REL_ERR = 1e-2
_MIN_FACTOR_COSINE = 0.99999
_MAX_TIME_RATIO = 0.75
_MAX_SUM_REL_ERR = 2**-14
_MIN_CORRECTLY_ROUNDED = 0.99


@pytest.fixture(autouse=True)
def device():
    if not torch.cuda.is_available():
        skip_unavailable_gpu("needs a CUDA device")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    yield torch.device("cuda", torch.cuda.current_device())


def _inputs(case: str, rows: int, batch: int, device: torch.device, seed: int):
    """Benchmark inputs, with ``batch`` sequences of ``rows`` rows (``[rows, batch, H, D]``) when ``batch > 1``."""
    out, u, v, grad = bench.make_inputs(case, device=device, rows=rows * batch, seed=seed)
    if batch == 1:
        return out, u, v, grad
    heads, dim = bench.CASES[case]
    # The same layout family as the single-sequence case: [rows, batch] over the one token axis.
    out = (
        out.detach().reshape(rows, batch, heads, dim)
        if out.is_contiguous()
        else _head_major(out, rows, batch)
    )
    return out.requires_grad_(True), u, v, grad.reshape(rows, batch, heads, dim)


def _head_major(out: torch.Tensor, rows: int, batch: int) -> torch.Tensor:
    """``[rows * batch, 1, H, D]`` head-major -> ``[rows, batch, H, D]`` with the heads still outermost in memory."""
    heads, dim = out.shape[-2:]
    storage = out.detach().permute(2, 0, 1, 3).contiguous()  # [H, rows * batch, 1, D]
    return storage.view(heads, rows, batch, dim).permute(1, 2, 0, 3)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    return (a @ b / (a.norm() * b.norm()).clamp_min(1e-300)).item()


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (
        (actual.double() - expected.double()).abs().max()
        / expected.double().abs().max().clamp_min(1e-300)
    ).item()


def _assert_factor_gradients(matmul, batched):
    for name, expected, actual in zip(("d_u", "d_v"), matmul[2:], batched[2:]):
        rel_err, cosine = _rel_err(actual, expected), _cosine(actual, expected)
        assert rel_err <= _MAX_FACTOR_REL_ERR and cosine >= _MIN_FACTOR_COSINE, (
            name,
            rel_err,
            cosine,
        )


@pytest.mark.parametrize(("case", "rows", "batch"), _SHAPES)
def test_mix_output_and_gradients(device, case, rows, batch):
    """Check the output and input gradient exactly and compare dM to a single fp64 sum."""
    from megatron.bridge.models.ernie.modeling_ernie55 import ops

    out, u, v, grad = _inputs(case, rows, batch, device, seed=12)
    if case == "d":
        assert not out.is_contiguous(), "keep the D layer's head-major V-up layout"
    matmul = bench.vha_step(out, u, v, grad, batched_mix=False)
    batched = bench.vha_step(out, u, v, grad, batched_mix=True)
    for name, expected, actual in zip(("output", "d_out"), matmul[:2], batched[:2]):
        assert actual.dtype == expected.dtype == torch.bfloat16, name
        assert torch.equal(actual, expected), name
    _assert_factor_gradients(matmul, batched)
    mix = bench.mix_gradients(out, u=u, v=v, grad=grad)
    scale_rel_err = _rel_err(mix["batched"], mix["matmul"])
    # The dM contract itself: one fp32 sum of the token products, rounded to bf16 once.
    heads, dim = out.shape[-2:]
    rows_3d, grad_3d = out.detach().reshape(-1, heads, dim), grad.reshape(-1, heads, dim)
    exact = torch.einsum("nkd,nhd->kh", grad_3d.double(), rows_3d.double())
    with torch.no_grad():  # as in the backward: bmm with out_dtype=float32 on CUDA
        summed = ops._sum_of_token_products(grad_3d, rows_3d)
    sum_rel_err = _rel_err(summed, exact)
    rounded_once = exact.to(torch.bfloat16)
    correctly_rounded = (mix["batched"] == rounded_once).double().mean().item()
    assert mix["batched"].dtype == mix["matmul"].dtype == torch.bfloat16
    assert (
        scale_rel_err <= 2**-8
    ), f"dM differs from torch.matmul's by {scale_rel_err:.3g} of its scale"
    assert summed.dtype == torch.float32, f"the token products are summed in {summed.dtype}"
    assert (
        sum_rel_err <= _MAX_SUM_REL_ERR
    ), f"the fp32 token sum is {sum_rel_err:.3g} of its scale off the fp64 sum"
    assert correctly_rounded >= _MIN_CORRECTLY_ROUNDED, correctly_rounded


def test_no_activation_copies(device):
    """The activation reaches the H core as a view of ``[t, 1, H * D]``."""
    heads, dim = bench.CASES["h"]
    out, u, v, grad = bench.make_inputs("h", device=device, seed=13)
    flat = out.detach().reshape(bench.ROWS, 1, heads * dim).requires_grad_(True)
    numel = flat.numel()

    def step(batched_mix: bool):
        from megatron.bridge.models.ernie.modeling_ernie55 import ops

        mixed = ops.vha_postmix(
            flat.view(bench.ROWS, 1, heads, dim), u=u, v=v, bf16_mix=True, batched_mix=batched_mix
        )
        mixed = mixed.reshape(flat.shape)
        return torch.autograd.grad(mixed, (flat, u, v), grad.reshape(flat.shape))

    # aten::copy_ is a host event even for CUDA tensors. CPU profiling leaves CUPTI free for nsys.
    copies = {}
    activities = [torch.profiler.ProfilerActivity.CPU]
    for name, batched_mix in (("matmul", False), ("batched", True)):
        step(batched_mix)  # warm up cuBLAS
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
            step(batched_mix)
            torch.cuda.synchronize()
        copies[name] = [
            event.input_shapes
            for event in prof.events()
            if event.name == "aten::copy_"
            and any(math.prod(shape) >= numel for shape in event.input_shapes if shape)
        ]
    assert (
        len(copies["matmul"]) >= 3
    ), f"the probe found too few torch.matmul copies: {copies['matmul']}"
    assert copies["batched"] == [], f"the batched mix copied the activation: {copies['batched']}"


@pytest.mark.parametrize("case", ["h", "d"])
def test_graph_replay_is_bitwise_eager(device, case):
    inputs = bench.make_inputs(case, device=device, seed=14)
    graph, static = bench.capture_graph(lambda: bench.vha_step(*inputs, batched_mix=True))
    fresh = bench.make_inputs(case, device=device, seed=15)
    with torch.no_grad():
        for target, source in zip(inputs, fresh):
            target.copy_(source)
    graph.replay()
    replayed = [tensor.detach().clone() for tensor in static]
    eager = bench.vha_step(*inputs, batched_mix=True)
    for name, expected, actual in zip(("output", "d_out", "d_u", "d_v"), eager, replayed):
        assert torch.equal(
            actual, expected
        ), f"{name}: graph replay differs from eager by {_rel_err(actual, expected):.3g}"


def test_batched_mix_is_faster(device):
    """Time 20 iterations after 5 warmup runs in matmul-batched-batched-matmul order."""
    results = bench.benchmark(["h", "d"], device=device, iters=20, warmup=5)
    logger.info("VHA median times and speedups %s", results)
    ratio = results["h"]["batched"]["eager_ms_median"] / results["h"]["matmul"]["eager_ms_median"]
    assert (
        ratio <= _MAX_TIME_RATIO
    ), f"batched / matmul eager time at the H shape is {ratio:.2f} > {_MAX_TIME_RATIO}"
    assert statistics.median([results["h"]["graph_speedup"], results["d"]["graph_speedup"]]) > 1.0


def test_more_tokens_than_a_grid_dimension(device):
    generator = torch.Generator(device=device).manual_seed(16)
    tokens, heads, dim = 2**16 + 3, 64, 8
    out = (
        torch.randn(tokens, 1, heads, dim, device=device, generator=generator)
        .bfloat16()
        .requires_grad_(True)
    )
    u = (
        0.3 * torch.randn(heads, bench.VHA_RANK, device=device, generator=generator)
    ).requires_grad_(True)
    v = (
        0.3 * torch.randn(heads, bench.VHA_RANK, device=device, generator=generator)
    ).requires_grad_(True)
    grad = torch.randn(tokens, 1, heads, dim, device=device, generator=generator).bfloat16()
    matmul = bench.vha_step(out, u, v, grad, batched_mix=False)
    batched = bench.vha_step(out, u, v, grad, batched_mix=True)
    for name, expected, actual in zip(("output", "d_out"), matmul[:2], batched[:2]):
        rel_err = _rel_err(actual, expected)
        assert rel_err <= 2**-7, (name, rel_err)
    _assert_factor_gradients(matmul, batched)
