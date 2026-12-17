# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the fused Muon elementwise passes (``MCORE_MUON_FUSED_ELEMENTWISE``)."""

import pytest
import torch

from megatron.core.optimizer import emerging_optimizers as eo_mod
from megatron.core.optimizer import muon_fused
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not muon_fused.HAVE_TRITON
    or not eo_mod.HAVE_EMERGING_OPTIMIZERS,
    reason="requires CUDA, Triton and emerging_optimizers",
)


@pytest.mark.parametrize(
    "shape",
    [(4608, 5120), (5120, 2304), (64, 512, 160)],
    ids=["expert-fc1", "expert-fc2-transposed", "batched-heads"],
)
def test_fused_muon_step_replays(shape, monkeypatch):
    """Two consecutive fused steps (momentum, prenormalization, BF16 Newton-Schulz, the absmax
    pass whose hundreds of programs combine by atomic maximum, squares, PyTorch's norm and mean
    reductions, the transposing update) replayed under side-stream contention must match bit
    for bit, in the parameter and the momentum."""
    monkeypatch.setattr(muon_fused, "MUON_FUSED_ELEMENTWISE", True)
    seeded()
    param = torch.randn(shape, device="cuda")
    grads = [torch.randn(shape, device="cuda") * scale for scale in (1.0, 1e-3)]
    calls = []
    original = muon_fused.newton_schulz_rms_update

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(muon_fused, "newton_schulz_rms_update", spy)

    def step(param, *grads):
        param = torch.nn.Parameter(param)
        optimizer = eo_mod.TensorParallelMuon(
            [param],
            lr=2e-4,
            momentum=0.95,
            nesterov=True,
            weight_decay=0.1,
            fp32_matmul_prec="medium",
            coefficient_type="deepseekv4",
            num_ns_steps=10,
            scale_mode="rms",
            extra_scale_factor=0.18,
        )
        for grad in grads:
            param.grad = grad
            optimizer.step()
        return param.detach(), optimizer.state[param]["momentum_buffer"]

    outputs, _ = assert_replays_bit_exact(
        step,
        (param, *grads),
        replays=3,
        backward=False,
        contention=True,
        what=f"fused Muon step {shape}",
    )
    assert len(calls) == 3 * len(grads), "the steps did not take the fused kernels"
    assert not torch.equal(outputs["out[0]"], param)


def test_absmax_atomics_replay():
    """The absmax pass alone, on a matrix whose maximum sits in many programs' chunks at once
    (ties) and one NaN-free and one NaN-carrying batch: the integer atomic maximum is exact."""
    seeded()
    x = torch.randn(4, 2048, 4096, device="cuda").to(torch.bfloat16)
    x[1].view(-1)[::1000] = 7.0
    x[1].view(-1)[5] = -7.0
    x[3].view(-1)[12345] = float("nan")

    def run(x):
        bits = torch.zeros(4, dtype=torch.int32, device="cuda")
        muon_fused.absmax(x, bits)
        return bits

    outputs, _ = assert_replays_bit_exact(
        run, (x,), replays=4, backward=False, contention=True, what="Muon absmax"
    )
    values = outputs["out"].view(torch.float32)
    expected = x.float().abs().amax(dim=(-2, -1))
    assert torch.equal(values[:3], expected[:3])
    assert values[1] == 7.0 and torch.isnan(values[3])
