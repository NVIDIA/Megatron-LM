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


@pytest.mark.parametrize("norm", [37.0, 0.25], ids=["clip-active", "clip-clamped-to-1"])
def test_fused_muon_step_with_folded_clip_replays(norm, monkeypatch):
    """``MCORE_MUON_CLIP_FOLD`` with ``MCORE_MUON_STEP_REORDER``: the clip's multiply in the
    momentum pass (inline ``mul.rn.ftz.f32``), for two matrices in the reordered sequence (the
    heavier first), replayed under side-stream contention bit for bit, and equal to TE's clip
    followed by the plain step."""
    from megatron.core.optimizer import clip_grads, muon_clip_fold, muon_step_order
    from megatron.core.optimizer.optimizer import FP32Optimizer
    from megatron.core.optimizer.optimizer_config import OptimizerConfig

    if clip_grads.multi_tensor_scale_tensor_impl is None:
        pytest.skip("needs TE's multi_tensor_scale_tensor")
    monkeypatch.setattr(muon_fused, "MUON_FUSED_ELEMENTWISE", True)
    monkeypatch.setattr(muon_step_order, "MUON_STEP_REORDER", True)
    seeded()
    shapes = [(1024, 512), (4608, 5120)]
    params = [torch.randn(s, device="cuda") for s in shapes]
    grads = [torch.randn(s, device="cuda") * 1e-3 for s in shapes]
    for grad in grads:
        grad.view(-1)[::101] = 1e-40  # subnormals: flushed by the multiply, also at 1
    total_norm = torch.tensor([norm], device="cuda")
    folded = []
    original = muon_fused.momentum_update

    def spy(grad, momentum_buffer, momentum, nesterov, grad_scale=None):
        folded.append(grad_scale is not None)
        return original(grad, momentum_buffer, momentum, nesterov, grad_scale=grad_scale)

    monkeypatch.setattr(muon_fused, "momentum_update", spy)

    def step(fold, *tensors):
        monkeypatch.setattr(muon_clip_fold, "MUON_CLIP_FOLD", fold)
        weights = [torch.nn.Parameter(p.clone()) for p in tensors[: len(shapes)]]
        optimizer = eo_mod.TensorParallelMuon(
            weights,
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
        owner = FP32Optimizer(optimizer, OptimizerConfig(clip_grad=1.0), lambda opt: None)
        for _ in range(2):
            for weight, grad in zip(weights, tensors[len(shapes) :]):
                weight.grad = grad.clone()
            muon_clip_fold.clip_grad_by_total_norm_fp32(owner, weights, 1.0, total_norm)
            optimizer.step()
        momenta = [optimizer.state[w]["momentum_buffer"] for w in weights]
        return [w.detach() for w in weights] + momenta

    outputs, _ = assert_replays_bit_exact(
        lambda *t: step(True, *t),
        (*params, *grads),
        replays=3,
        backward=False,
        contention=True,
        what=f"fused Muon step with the folded clip (norm {norm})",
    )
    assert folded and all(folded), "the momentum passes did not take the clip coefficient"
    folded.clear()
    reference = step(False, *params, *grads)
    assert folded and not any(folded)
    for i, expected in enumerate(reference):
        assert torch.equal(outputs[f"out[{i}]"].view(torch.int32), expected.view(torch.int32)), i
