# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Check optional Transformer Engine APIs without requiring a specific TE version."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from megatron.core.extensions.te_compat import get_te_dtype
from megatron.core.transformer.moe.virtual_expert_load_balancer import _VirtualExperts


@pytest.mark.parametrize("python_enum", [False, True])
def test_te_dtype_precedence(monkeypatch, python_enum):
    pytorch = ModuleType("transformer_engine.pytorch")
    extension = ModuleType("transformer_engine_torch")
    extension.DType = object()
    if python_enum:
        pytorch.DType = object()
    monkeypatch.setitem(sys.modules, pytorch.__name__, pytorch)
    monkeypatch.setitem(sys.modules, extension.__name__, extension)
    assert get_te_dtype() is (pytorch.DType if python_enum else extension.DType)


@pytest.mark.parametrize("has_helper", [False, True])
def test_virtual_expert_gradient_handoff(monkeypatch, has_helper):
    module = ModuleType("transformer_engine.pytorch.module")
    module.base = SimpleNamespace()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    marker = torch.full((3, 4), 17.0)
    if has_helper:

        def legacy_buffer(shape, dtype, zero):
            return torch.zeros(shape, dtype=dtype) if zero else marker

        module.base.get_dummy_wgrad = legacy_buffer

    params = [torch.nn.Parameter(torch.zeros_like(marker)) for _ in range(2)]
    params[1].zero_out_wgrad = True
    for p in params:
        p.main_grad = torch.ones_like(p)
    experts = SimpleNamespace(gtp_leaders=[None], parameters=[params])
    regular, zero = _VirtualExperts.hand_off_wgrads(experts, 0)
    assert regular.shape == marker.shape and regular.dtype == marker.dtype
    assert regular.device == params[0].device
    if has_helper:
        assert regular is marker
    torch.testing.assert_close(zero, torch.zeros_like(params[1]))
    for p in params:
        assert p.grad_added_to_main_grad
        torch.testing.assert_close(p.main_grad, torch.ones_like(p))
