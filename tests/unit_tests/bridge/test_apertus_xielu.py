# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Real CUDA xIELU coverage, including the clamp boundary and state reloads."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.bridge.models.apertus.modeling.xielu import (
    XIELU,
    _cuda_kernel_available,
    _FusedXIELU,
    xielu,
)


def _module(dtype):
    return XIELU(
        config=SimpleNamespace(
            init_model_with_meta_device=False,
            use_cpu_initialization=True,
            params_dtype=dtype,
            deterministic_mode=False,
        )
    ).cuda()


@pytest.fixture
def cuda_extension():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    pytest.importorskip("xielu.ops")
    # Missing/incompatible APIs are failures when the optional extension is installed.
    assert callable(torch.ops.xielu.forward_impl)
    assert callable(torch.ops.xielu.backward_impl)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(8,), (17, 64), (19, 3, 256)])
def test_fused_xielu_numerics(cuda_extension, dtype, shape):
    torch.manual_seed(91)
    module = _module(dtype)
    # Exercise non-default persisted buffers, also covering exact eps and zero.
    module.load_state_dict(
        {**module.state_dict(), "beta": torch.tensor(0.25), "eps": torch.tensor(-0.01)}
    )
    reference = deepcopy(module)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    x.flatten()[:5] = x.new_tensor([-4, module.eps.item(), -0.005, 0, 3])
    x.requires_grad_()
    y = x.detach().clone().requires_grad_()
    grad = torch.randn_like(x)
    with patch.object(_FusedXIELU, "apply", wraps=_FusedXIELU.apply) as fused:
        actual = module(x)
        assert fused.call_count == 1
        actual.backward(grad)
    expected = xielu(y, reference.alpha_p, reference.alpha_n, reference.beta, reference.eps)
    expected.backward(grad)
    rtol, atol = (0.02, 0.02) if dtype == torch.bfloat16 else (2e-5, 2e-5)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(x.grad, y.grad, rtol=rtol, atol=atol)
    for a, b in zip(module.parameters(), reference.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=rtol, atol=atol)
        assert a.sum_gradients_across_tp_domain


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_xielu_reload_noncontiguous_and_recompute(cuda_extension, dtype):
    module = _module(dtype)
    x = torch.randn(3, 64, 8, device="cuda", dtype=dtype).transpose(1, 2).requires_grad_()
    module(x)  # Populate scalar cache before loading new buffers.
    state = {
        **module.state_dict(),
        "beta": module.beta.new_tensor(0.125),
        "eps": module.eps.new_tensor(-0.1),
    }
    module.load_state_dict(state)
    with patch.object(_FusedXIELU, "apply", wraps=_FusedXIELU.apply) as fused:
        direct = module(x)
        direct.sum().backward()
        gradients = [x.grad.clone()] + [p.grad.clone() for p in module.parameters()]
        module.zero_grad()
        x.grad = None
        recomputed = checkpoint(module, x, use_reentrant=False)
        recomputed.sum().backward()
        assert fused.call_count >= 3
    torch.testing.assert_close(direct, recomputed, rtol=0, atol=0)
    for actual, expected in zip([x.grad] + [p.grad for p in module.parameters()], gradients):
        torch.testing.assert_close(actual, expected)
    with torch.no_grad():
        module.beta.fill_(0.3)
    actual = module(x)
    expected = xielu(x, module.alpha_p, module.alpha_n, module.beta, module.eps)
    torch.testing.assert_close(
        actual,
        expected,
        rtol=0.02 if dtype == torch.bfloat16 else 2e-5,
        atol=0.02 if dtype == torch.bfloat16 else 2e-5,
    )


@pytest.mark.parametrize("case", ["width", "float64", "mixed", "deterministic", "empty"])
def test_xielu_unsupported_inputs_use_eager(cuda_extension, case):
    module = _module(torch.float32)
    x = torch.randn(2, 16, device="cuda")
    if case == "width":
        x = x[:, :13]
    elif case == "float64":
        module.double()
        x = x.double()
    elif case == "mixed":
        x = x.bfloat16()
    elif case == "deterministic":
        module._deterministic = True
    elif case == "empty":
        x = x[:0]
    with patch.object(_FusedXIELU, "apply", side_effect=AssertionError("unexpected CUDA dispatch")):
        torch.testing.assert_close(
            module(x),
            xielu(x, module.alpha_p, module.alpha_n, module.beta, module.eps),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_xielu_scalar_cache_replacement_and_dtype(cuda_extension, dtype):
    module = _module(dtype)
    x = torch.randn(2, 64, device="cuda", dtype=dtype)
    module(x)
    state = {k: v.clone() for k, v in module.state_dict().items()}
    state["beta"].fill_(0.2)
    state["eps"].fill_(-0.125)
    module.load_state_dict(state, assign=True)
    assert all(p.sum_gradients_across_tp_domain for p in module.parameters())
    module.double().to(dtype=dtype)
    with patch.object(_FusedXIELU, "apply", wraps=_FusedXIELU.apply) as fused:
        actual = module(x)
        assert fused.call_count == 1
    expected = xielu(x, module.alpha_p, module.alpha_n, module.beta, module.eps)
    tolerance = 0.02 if dtype == torch.bfloat16 else 2e-5
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_xielu_missing_extension_warns_and_uses_eager():
    module = _module(torch.float32)
    x = torch.randn(2, 64, device="cuda", requires_grad=True)
    _cuda_kernel_available.cache_clear()
    try:
        with (
            patch(
                "megatron.bridge.models.apertus.modeling.xielu.importlib.import_module",
                side_effect=ImportError("extension absent"),
            ),
            pytest.warns(UserWarning, match="Fused CUDA xIELU is unavailable"),
        ):
            actual = module(x)
        expected = xielu(x, module.alpha_p, module.alpha_n, module.beta, module.eps)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(
                actual.sum(), (x, module.alpha_p, module.alpha_n), retain_graph=True
            ),
            torch.autograd.grad(expected.sum(), (x, module.alpha_p, module.alpha_n)),
            rtol=0,
            atol=0,
        )
    finally:
        _cuda_kernel_available.cache_clear()
