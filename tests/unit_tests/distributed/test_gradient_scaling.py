# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed import param_and_grad_buffer as buffers
from megatron.core.distributed.param_and_grad_buffer import (
    _ParamAndGradBucketGroup,
    _ParamAndGradBuffer,
)
from megatron.core.rerun_state_machine import RerunStateMachine


@pytest.mark.parametrize('check_invalid', [False, True])
@pytest.mark.parametrize(
    'invalid,label', [(None, None), (float('nan'), 'NaN'), (float('inf'), 'Inf')]
)
def test_bucket_gradient_validation_preserves_policy(monkeypatch, check_invalid, invalid, label):
    """Shared validation still rejects nonfinite flat-buffer norms without mutating gradients."""
    machine = RerunStateMachine()
    monkeypatch.setattr(buffers, 'get_rerun_state_machine', lambda: machine)
    grad = torch.tensor([3.0, 4.0], device='cuda')
    if invalid is not None:
        grad[0] = invalid
    original = grad.clone()
    group = SimpleNamespace(buckets=[SimpleNamespace(grad_data=grad)])
    context = (
        pytest.raises(RuntimeError, match=f'{label}.*bucket #0')
        if check_invalid and invalid is not None
        else nullcontext()
    )
    with context:
        _ParamAndGradBucketGroup.check_grads(group, check_invalid, False)
    torch.testing.assert_close(grad, original, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_tokens", [10, 2**25, 2**26, 3 * 2**25, 3 * 2**25 - 13])
@pytest.mark.parametrize("use_graph", [False, True])
def test_scale_gradients_preserves_factor_precision(dtype, num_tokens, use_graph):
    """Token scaling matches FP32 multiplication followed by one destination cast."""
    original = torch.tensor(
        [-32768, -130, -1, -(2**-10), 0, 2**-10, 1, 130, 32768], device="cuda", dtype=dtype
    )
    original_extra = [original.float(), torch.tensor(0.125, device="cuda")]
    buffer = SimpleNamespace(
        grad_data=original.clone(), extra_main_grads=[grad.clone() for grad in original_extra]
    )
    pointers = [grad.data_ptr() for grad in [buffer.grad_data, *buffer.extra_main_grads]]
    scale = torch.tensor(1.0 / num_tokens, device="cuda", dtype=torch.float32)
    graph = None
    if use_graph:
        _ParamAndGradBuffer.scale_gradients(buffer, scale)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _ParamAndGradBuffer.scale_gradients(buffer, scale)

    # Replay identical inputs, then change the factor to check that it remains dynamic.
    for denominator in (num_tokens, num_tokens, num_tokens + 1, num_tokens + 1):
        scale.fill_(1.0 / denominator)
        buffer.grad_data.copy_(original)
        for grad, initial in zip(buffer.extra_main_grads, original_extra):
            grad.copy_(initial)
        if graph is None:
            _ParamAndGradBuffer.scale_gradients(buffer, scale)
        else:
            graph.replay()

        expected = (original.float() * scale).to(dtype)
        torch.testing.assert_close(buffer.grad_data, expected, rtol=0, atol=0)
        for grad, initial in zip(buffer.extra_main_grads, original_extra):
            torch.testing.assert_close(grad, initial * scale, rtol=0, atol=0)
        assert scale.ndim == 0
        assert pointers == [
            grad.data_ptr() for grad in [buffer.grad_data, *buffer.extra_main_grads]
        ]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("factor_kind", ["cpu_scalar", "cuda_vector"])
def test_scale_gradients_other_tensor_factors(dtype, factor_kind):
    """CPU-scalar and dimensioned CUDA tensor factors remain supported."""
    if factor_kind == "cpu_scalar":
        factor = torch.tensor(0.1, dtype=torch.float32)
    else:
        factor = torch.tensor([0.1], device="cuda", dtype=torch.float32)
    original = torch.tensor([-130, 0, 130], device="cuda", dtype=dtype)
    buffer = SimpleNamespace(grad_data=original.clone(), extra_main_grads=[original.float()])
    expected = original * factor
    expected_extra = original.float() * factor
    _ParamAndGradBuffer.scale_gradients(buffer, factor)
    torch.testing.assert_close(buffer.grad_data, expected.to(dtype), rtol=0, atol=0)
    torch.testing.assert_close(buffer.extra_main_grads[0], expected_extra, rtol=0, atol=0)
