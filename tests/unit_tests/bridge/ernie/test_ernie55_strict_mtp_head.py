# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_strict_mtp_head.py
# Source license: Apache-2.0.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.bridge.models.ernie.modeling_ernie55.chunked_head import chunked_training_loss
from megatron.bridge.models.ernie.modeling_ernie55.strict_mtp_head import _corrected_logits_gradient
from megatron.core.ops.loss.cross_entropy import VocabParallelCrossEntropy


@torch.no_grad()
def _tp1_ce_gradient(corrected, labels, upstream):
    """Use the native full-vocabulary CE stages, with no TP reductions or chunking."""
    ce = VocabParallelCrossEntropy
    # CE overwrites its FP32 logits. The BF16 multimax output must stay intact for autograd.
    logits, maximum = ce.calculate_logits_max(corrected)
    mask, targets, predicted, denominator, exponents = ce.calculate_predicted_logits(
        logits, labels, maximum, 0, logits.shape[-1]
    )
    probabilities, _ = ce.calculate_cross_entropy_loss(exponents, predicted, denominator)
    grad, rows, update, buffer = ce.prepare_gradient_calculation_operands(probabilities, mask)
    return ce.calculate_gradients(grad, rows, targets, update, buffer, upstream)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 CUDA training head")
@pytest.mark.parametrize("save_projection", [True, False])
@pytest.mark.parametrize("kind", ["main", "mtp"])
def test_strict_head_matches_dense_vjp(save_projection, kind):
    pytest.importorskip("fused_weight_gradient_mlp_cuda")
    torch.manual_seed(717)
    device = torch.device("cuda")
    rows, width, vocab = 1057, 128, 256
    x = torch.randn(rows, width, device=device, dtype=torch.bfloat16, requires_grad=True)
    weight = (torch.randn(vocab, width, device=device) / width**0.5).bfloat16().requires_grad_()
    weight.main_grad = torch.full_like(weight, 0.25, dtype=torch.float32)
    ranges = torch.tensor([-1.0, 0.75, -1.5, 1.5], device=device, requires_grad=True)
    scales = torch.tensor([0.2, -0.1, 0.03, -0.02], device=device, requires_grad=True)
    labels = torch.randint(vocab, (rows,), device=device)
    labels[::7] = -100
    upstream = torch.randn(rows, device=device).masked_fill(labels < 0, 0)

    cfg = SimpleNamespace(
        ernie_chunked_head_backend="triton",
        ernie_chunked_head_rows=768,
        ernie_head_save_projection=save_projection,
        ernie_main_strict_head_backward=kind == "main",
        ernie_mtp_strict_head_backward=kind == "mtp",
    )
    layer = SimpleNamespace(
        training=True,
        config=cfg,
        weight=weight,
        output_dtype=None,
        sequence_parallel=False,
        multimax_ranges=ranges,
        multimax_ts=scales,
    )
    loss, prediction = chunked_training_loss(
        layer, x.unsqueeze(1), labels[None], None, return_argmax=True, head_kind=kind
    )
    loss, prediction = loss.flatten(), prediction.flatten()
    actual = torch.autograd.grad(loss, (x, ranges, scales), upstream)

    # Project at the forward's original chunk geometry and mirror the native BF16
    # boundary between CE and multimax with an independent eager PyTorch expression.
    projection_rows = rows if save_projection else 768
    raw = (
        torch.cat([part @ weight.T for part in x.split(projection_rows)]).detach().requires_grad_()
    )
    z = raw.float()
    a, b, c, d = ranges.unbind()
    p, q, r, t = scales.unbind()
    corrected = (
        z
        + p * (a - z).relu()
        + q * (z - b).relu()
        + r * (c - z).relu().square()
        + t * (z - d).relu().square()
    ).bfloat16()
    ce_input = corrected.float()
    expected_loss = F.cross_entropy(ce_input, labels, reduction="none")
    draw, dranges, dscales, dce = torch.autograd.grad(
        expected_loss, (raw, ranges, scales, ce_input), upstream, retain_graph=True
    )
    valid = labels >= 0
    torch.testing.assert_close(loss[valid], expected_loss[valid], rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(prediction, corrected.argmax(-1))
    expected = (draw @ weight, dranges, dscales)
    for observed, reference in zip(actual, expected):
        assert torch.isfinite(observed).all()
        relative = (observed.float() - reference.float()).norm() / reference.float().norm()
        assert relative < 0.01
    assert torch.count_nonzero(actual[0][~valid]) == 0
    # F.cross_entropy differentiates log-softmax. The native TP1 CE normalizes the
    # exponentials directly. A tiny FP32 difference can straddle a BF16 rounding
    # midpoint before the multimax VJP and shift a whole row of the weight gradient.
    # Check both FP32 derivatives first, then feed the reference TP1 cotangent
    # through the independent dense multimax expression at the actual BF16 boundary.
    native_dce = _tp1_ce_gradient(corrected, labels, upstream)
    torch.testing.assert_close(native_dce, dce, rtol=2e-6, atol=2e-6)
    (native_draw,) = torch.autograd.grad(corrected, raw, native_dce.bfloat16())
    reference_wgrad = 0.25 + native_draw.float().T @ x.float()
    assert torch.isfinite(weight.main_grad).all()
    torch.testing.assert_close(weight.main_grad, reference_wgrad, atol=3e-4, rtol=3e-4)
