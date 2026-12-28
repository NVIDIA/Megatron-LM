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

# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_batched_muon_gpu.py
# Source license: Apache-2.0.

"""Full-size BF16 Muon updates, momentum and checkpoint compatibility on CUDA."""

import inspect
import os

import pytest
import torch

from megatron.bridge.models.ernie.modeling_ernie55.muon import (
    Ernie55BatchedMuon,
    _normalized_bf16_stack,
)
from megatron.core.optimizer import emerging_optimizers
from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon

pytestmark = [pytest.mark.unit, pytest.mark.run_only_on("GPU")]

_STRICT = os.environ.get("ERNIE55_GPU_STRICT") == "1"
STEPS = 3
# (name, rows, cols, blocks or None for a whole matrix, copies)
SHAPES = [
    ("expert.fc1", 4096, 2048, [2048, 2048], 16),
    ("expert.fc2", 2048, 2048, None, 16),
    ("d.k_b_proj", 16 * 512, 448, [512] * 16, 2),
    ("d.q_up", 16 * 512, 1024, [448, 64] * 16, 2),
    ("h.q_up", 64 * 512, 1024, [512] * 64, 1),
    ("dense.fc1", 2 * 14336, 4096, [14336, 14336], 1),
    ("shared.fc2", 4096, 2048, None, 1),
]
MUON = dict(
    lr=3e-4,
    momentum=0.95,
    nesterov=True,
    weight_decay=0.1,
    use_decoupled_weight_decay=True,
    split_qkv=True,
    split_qkv_per_head=False,
    is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
    qkv_split_shapes=None,
    fp32_matmul_prec="medium",
    coefficient_type="quintic",
    num_ns_steps=5,
    scale_mode="spectral",
    extra_scale_factor=0.2,
    pg_collection=None,
    tp_mode="blockwise",
)


def _skip(reason: str) -> None:
    if _STRICT:
        pytest.fail(
            f"{reason} (ERNIE55_GPU_STRICT=1 turns this skip into a failure)", pytrace=False
        )
    pytest.skip(reason)


@pytest.fixture(autouse=True)
def _device():
    if not torch.cuda.is_available():
        _skip("needs a CUDA device")
    if not emerging_optimizers.HAVE_EMERGING_OPTIMIZERS:
        _skip("needs the emerging-optimizers package")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    yield


def _params() -> list[tuple[str, torch.nn.Parameter, list[int] | None]]:
    generator = torch.Generator(device="cuda").manual_seed(0)
    params = []
    for name, rows, cols, blocks, copies in SHAPES:
        for index in range(copies):
            param = torch.nn.Parameter(
                torch.randn(rows, cols, device="cuda", generator=generator) * cols**-0.5,
                requires_grad=True,
            )
            if blocks is not None:
                param.is_qkv = True
                param.qkv_split_shapes = blocks
                param.qkv_split_shapes_global = blocks
                param.qkv_split_groups_are_complete = True
            params.append((f"{name}.{index}", param, blocks))
    return params


def _twin(params):
    twins = []
    for name, param, blocks in params:
        twin = torch.nn.Parameter(param.detach().clone(), requires_grad=True)
        twin.__dict__.update({k: v for k, v in param.__dict__.items() if not k.startswith("_")})
        twins.append((name, twin, blocks))
    return twins


def _grads(step: int, params) -> list[torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(1000 + step)
    return [torch.randn(param.shape, device="cuda", generator=generator) for _, param, _ in params]


def _check_update(name, step, blocks, ref_update, bat_update):
    relative = ((bat_update - ref_update).norm() / ref_update.norm()).item()
    assert relative <= 1e-3, f"{step=} {name}: relative update difference {relative:.3e}"
    sizes = blocks or [ref_update.shape[0]]
    for index, (ref, actual) in enumerate(zip(ref_update.split(sizes), bat_update.split(sizes))):
        cosine = torch.nn.functional.cosine_similarity(
            ref.flatten(), actual.flatten(), dim=0
        ).item()
        assert cosine >= 0.999, f"{step=} {name} block {index}: cosine {cosine:.6f}"


@pytest.mark.parametrize("ns_batch_size,chunks_of_one", [(32, True), (1, False), (32, False)])
@torch.no_grad()
def test_batched_updates_match_the_reference(ns_batch_size, chunks_of_one):
    params = _params()
    twins = _twin(params)
    reference = TensorParallelMuon([p for _, p, _ in params], **MUON)
    batched = Ernie55BatchedMuon([p for _, p, _ in twins], ns_batch_size=ns_batch_size, **MUON)
    exact = chunks_of_one or ns_batch_size == 1
    for step in range(STEPS):
        grads = _grads(step, params)
        if not exact:
            before = [(p.clone(), t.clone()) for (_, p, _), (_, t, _) in zip(params, twins)]
        for grad, (_, p, _), (_, t, _) in zip(grads, params, twins):
            p.grad, t.grad = grad.clone(), grad
        reference.step()
        if chunks_of_one:
            batched._batched_step(1)
        else:
            batched.step()
        for index, ((name, p, blocks), (_, t, _)) in enumerate(zip(params, twins)):
            if exact:
                assert torch.equal(p, t), name
            else:
                ref_start, bat_start = before[index]
                _check_update(name, step, blocks, ref_start - p, bat_start - t)
            assert torch.equal(
                reference.state[p]["momentum_buffer"], batched.state[t]["momentum_buffer"]
            ), name

    if exact:
        return
    # Reuse the same three-step run for the checkpoint format comparison.
    ref_state, bat_state = reference.state_dict(), batched.state_dict()
    assert ref_state["state"].keys() == bat_state["state"].keys()
    for key, state in ref_state["state"].items():
        assert state.keys() == bat_state["state"][key].keys()
        for name, value in state.items():
            other = bat_state["state"][key][name]
            assert (value.shape, value.dtype) == (other.shape, other.dtype), (key, name)
    ref_groups = [
        {k: v for k, v in group.items() if k != "params"} for group in ref_state["param_groups"]
    ]
    bat_groups = [
        {k: v for k, v in group.items() if k != "params"} for group in bat_state["param_groups"]
    ]
    assert ref_groups == bat_groups


def test_expert_stack_matches_scalar_bf16_inputs():
    """Reproduce the first FC1 chunk, before GEMM kernel choices can affect the comparison."""
    from emerging_optimizers.orthogonalized_optimizers import muon_utils

    generator = torch.Generator(device="cuda").manual_seed(1000)
    pieces = []
    for _ in range(16):
        grad = torch.randn((4096, 2048), device="cuda", generator=generator)
        momentum = torch.zeros_like(grad).lerp_(grad, 1 - MUON["momentum"])
        pieces.extend(grad.lerp(momentum, MUON["momentum"]).chunk(2))
    eps = inspect.signature(muon_utils.newton_schulz).parameters["eps"].default
    expected = torch.stack(
        [
            torch.nn.functional.normalize(block, p=2, dim=(-2, -1), eps=eps).bfloat16()
            for block in pieces
        ]
    )
    actual = _normalized_bf16_stack(pieces, eps)
    assert torch.equal(actual, expected)
