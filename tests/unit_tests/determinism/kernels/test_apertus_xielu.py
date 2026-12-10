# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Apertus selects eager reductions when deterministic execution is requested."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.bridge.models.apertus.modeling.xielu import XIELU, _FusedXIELU
from tests.unit_tests.determinism.kernels.harness import (
    assert_module_replays_bit_exact,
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
