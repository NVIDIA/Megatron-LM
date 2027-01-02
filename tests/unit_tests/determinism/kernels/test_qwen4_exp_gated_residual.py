# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay both fused BF16 gates and compare outputs and gradients with eager execution."""

import pytest
import torch

from megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual import (
    GatedResidualHyperConnection,
    mix_residual_streams,
)
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("write", [False, True], ids=["mix", "inject"])
def test_gated_residual_replay(write):
    from megatron.bridge.models.qwen.qwen4_exp.modeling.fused_gated_residual import (
        InjectStreams,
        MixStreams,
    )

    seeded()

    def tensor(width):
        return torch.randn(
            CONTENTION_TOKENS, 1, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )

    if write:
        inputs = (tensor(8192), tensor(4), tensor(2048))
        kernel = InjectStreams.apply
        ref = GatedResidualHyperConnection._inject(*inputs, None, 4)
    else:
        inputs = (tensor(8192), tensor(8192))
        kernel = MixStreams.apply
        ref = mix_residual_streams(*inputs, 4)
    output = kernel(*inputs)
    grad = torch.randn_like(output)
    expected = (ref, *torch.autograd.grad(ref, inputs, grad))
    actual = (output, *torch.autograd.grad(output, inputs, grad))
    # Sigmoid and reductions can round differently at BF16 boundaries.
    for x, y in zip(actual, expected):
        assert (x.float() - y.float()).norm() <= 0.005 * y.float().norm()
    assert_replays_bit_exact(kernel, inputs, contention=True)


def _make_layer():
    from types import SimpleNamespace

    config = SimpleNamespace(
        tensor_model_parallel_size=1,
        mhc_num_residual_streams=4,
        hidden_size=2048,
        mhc_gated_residual_rank=256,
        layernorm_epsilon=1e-6,
        params_dtype=torch.bfloat16,
        perform_initialization=True,
        init_method_std=0.02,
        sequence_parallel=False,
    )
    return GatedResidualHyperConnection(config).cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_residual_projections():
    """Compare both gates, all projected weight gradients and the input gradient."""
    seeded()
    layer = _make_layer()
    hidden = torch.randn(64, 1, 8192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    inputs = (hidden, *layer.parameters())
    reference = layer._mix(hidden)
    layer.config.fused_gated_residual = True
    actual = layer._mix(hidden)
    grads = tuple(torch.randn_like(t) for t in reference)
    expected_grads = torch.autograd.grad(reference, inputs, grads)
    actual_grads = torch.autograd.grad(actual, inputs, grads)
    for a, b in zip((*actual, *actual_grads), (*reference, *expected_grads)):
        assert (a.float() - b.float()).norm() <= 0.01 * b.float().norm()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="requires CUDA"
)
def test_recomputed_residual_gates():
    """Dropping the full-width projections preserves outputs and all gradient bit patterns."""
    seeded()
    layer = _make_layer()
    layer.config.fused_gated_residual = True
    with torch.no_grad():
        layer.hc_norm.weight.normal_(0.0, 0.13)
    x = torch.randn(
        CONTENTION_TOKENS, 1, 8192, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    weights = dict(layer.named_parameters())
    ref = layer._mix(x)
    grad = tuple(torch.randn_like(t) for t in ref)
    expected = torch.autograd.grad(ref, (x, *weights.values()), grad)

    def read(hidden, params):
        mixed, _, inject = torch.func.functional_call(layer, params, (hidden,))
        return mixed, inject

    layer.config.qwen4_recompute_residual_gates = True
    outputs, grads = assert_replays_bit_exact(
        read,
        {"hidden": x, "params": weights},
        grad_outputs={"out[0]": grad[0], "out[1]": grad[1]},
        contention=True,
        what="Qwen4 residual read with recomputation",
    )
    assert bytes_equal(outputs["out[0]"], ref[0])
    assert bytes_equal(outputs["out[1]"], ref[1])
    assert bytes_equal(grads["in.hidden"], expected[0])
    for name, target in zip(weights, expected[1:]):
        assert bytes_equal(grads[f"in.params.{name}"], target), name

    # Verify the only full-width activation retained for backward is the residual.
    retained = []

    def observe(tensor):
        if tensor.numel() == x.numel():
            retained.append(tensor.data_ptr())
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(observe, lambda value: value):
        layer._mix(x)
    assert retained == [x.data_ptr()]
    with torch.no_grad():
        for a, b in zip(layer._mix(x), ref):
            assert bytes_equal(a, b)

    # A functional projection bypasses the Linear pre-hook. An unpublished weight
    # would propagate NaNs into either the read branch or the write coefficient.
    from megatron.core.utils import PARAM_READY_CALLBACK_ATTR

    for parameter in weights.values():
        target = parameter.detach()
        published = target.clone()
        target.fill_(float("nan"))
        setattr(parameter, PARAM_READY_CALLBACK_ATTR, lambda t=target, p=published: t.copy_(p))
    for a, b in zip(layer._mix(x), ref):
        assert bytes_equal(a, b)
