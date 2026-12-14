# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Apertus selects eager reductions when deterministic execution is requested."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.bridge.models.apertus.modeling.xielu import XIELU, _FusedXIELU
from tests.unit_tests.determinism.kernels.harness import (
    assert_module_replays_bit_exact,
    bytes_equal,
    count_differing_replays,
    deterministic_algorithms,
    seeded,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_xielu_deterministic_forward_backward(dtype):
    seeded()
    module = XIELU(
        config=SimpleNamespace(
            init_model_with_meta_device=False,
            use_cpu_initialization=True,
            params_dtype=dtype,
            deterministic_mode=False,
        )
    ).cuda()
    x = torch.randn(19, 3, 256, device="cuda", dtype=dtype, requires_grad=True)
    with (
        deterministic_algorithms(True),
        patch.object(_FusedXIELU, "apply", side_effect=AssertionError("atomic CUDA path selected")),
    ):
        assert_module_replays_bit_exact(module, (x,), contention=True, what="Apertus xIELU")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_xielu_atomic_gradient_negative_control():
    pytest.importorskip("xielu.ops")
    seeded()
    x = torch.randn(128, 8, 1024, device="cuda", requires_grad=True)
    p = torch.tensor([0.2], device="cuda", requires_grad=True)
    n = torch.tensor([-1.05], device="cuda", requires_grad=True)
    with deterministic_algorithms(False):
        assert (
            count_differing_replays(
                lambda x, p, n: _FusedXIELU.apply(x, p, n, 0.5, -1e-6), (x, p, n), replays=12
            )
            > 0
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_xielu_warm_cache_graph_replays_loaded_buffers(dtype):
    from megatron.bridge.models.apertus.modeling.xielu import xielu

    pytest.importorskip("xielu.ops")
    seeded()
    module = XIELU(
        config=SimpleNamespace(
            init_model_with_meta_device=False,
            use_cpu_initialization=True,
            params_dtype=dtype,
            deterministic_mode=False,
        )
    ).cuda()
    x = torch.linspace(-2, 2, 64, device="cuda", dtype=dtype).reshape(1, 1, 64).requires_grad_()
    inputs = (x, module.alpha_p, module.alpha_n)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with deterministic_algorithms(False):
        with torch.cuda.stream(stream):
            for _ in range(3):
                torch.autograd.grad(module(x).sum(), inputs)
        torch.cuda.current_stream().wait_stream(stream)
        assert module._scalar_cache is not None
        graph = torch.cuda.CUDAGraph()
        with patch.object(_FusedXIELU, "apply", side_effect=AssertionError("scalar capture")):
            with torch.cuda.graph(graph):
                output = module(x)
                gradients = torch.autograd.grad(output.sum(), inputs)
        graph.replay()
        before = output.clone()
        module.load_state_dict(
            {
                **module.state_dict(),
                "beta": module.beta.new_tensor(0.125),
                "eps": module.eps.new_tensor(-0.1),
            }
        )
        expected = xielu(x, module.alpha_p, module.alpha_n, module.beta, module.eps)
        expected_gradients = torch.autograd.grad(expected.sum(), inputs)
        replay = None
        for _ in range(3):
            graph.replay()
            assert not torch.equal(output, before)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            torch.testing.assert_close(gradients, expected_gradients, rtol=0, atol=0)
            current = (output, *gradients)
            if replay is not None:
                assert all(bytes_equal(a, b) for a, b in zip(current, replay))
            replay = tuple(value.clone() for value in current)
