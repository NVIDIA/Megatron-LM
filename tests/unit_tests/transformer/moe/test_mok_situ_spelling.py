# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SiTU-GLU equivalence and MoK backend selection with CPU expert weights."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from megatron.core.activations import situ_glu, situlu
from megatron.core.transformer.moe.megakernel.mok import backend as mok_backend
from megatron.core.transformer.moe.megakernel.mok import package
from tests.unit_tests.transformer.moe.test_mok_weights import _mok_transformer_config


@pytest.mark.parametrize("betas", [(4.0, 25.0), (2.0, 8.0)])
def test_tanh_clamped_silu_glu_is_situlu(betas):
    """Compare both FP32 spellings and input gradients from small to saturated inputs."""
    generator = torch.Generator().manual_seed(1234)
    sample = torch.randn(257, 2 * 96, generator=generator)
    x = torch.cat([sample, sample * 8, sample * 64]).requires_grad_()
    y = x.detach().clone().requires_grad_()
    upstream = torch.randn(257, 96, generator=generator).repeat(3, 1)
    tanh_spelling = situ_glu(x, *betas, 0.0)
    situ_spelling = situlu(y, *betas)
    torch.testing.assert_close(tanh_spelling, situ_spelling, rtol=0, atol=0)
    tanh_spelling.backward(upstream)
    situ_spelling.backward(upstream)
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)


def _backend(
    monkeypatch, backend, replicas, options, activation=F.silu, *, descriptors=True, available=True
):
    """Validate a real config and construct the adapter with only the optional libraries stubbed."""
    functional = ModuleType("mok.functional")
    functional.MoKConfig = SimpleNamespace
    if descriptors:
        functional.make_split_routed_weight = Mock()
        functional.split_grouped_routed_weight = Mock()
    mok = ModuleType("mok")
    mok.functional = functional
    mok.ops = SimpleNamespace(make_routed_d_weight_storage_table=Mock())
    monkeypatch.setitem(sys.modules, "mok", mok)
    monkeypatch.setitem(sys.modules, "mok.functional", functional)
    monkeypatch.setattr(package, "cutemok_available", lambda: available)
    api = SimpleNamespace(
        CuteMoKConfig=lambda: SimpleNamespace(),
        CuteMoKSplitWeight=SimpleNamespace(from_experts=Mock()),
    )
    monkeypatch.setattr(mok_backend, "cutemok_api", lambda: api)

    config = _mok_transformer_config(
        hidden_size=256,
        params_dtype=torch.bfloat16,
        moe_shared_expert_intermediate_size=None,
        moe_router_dtype="fp32",
        moe_latent_size=128,
        activation_func=activation,
        activation_func_tanh_clamp_scale=4.0 if activation is F.silu else None,
        activation_func_tanh_clamp_scale_linear=25.0 if activation is F.silu else None,
        situ_glu_beta1=2.0,
        situ_glu_beta2=8.0,
        moe_megakernel_backend=backend,
        moe_megakernel_backend_config={"shared_expert_mode": "native", **options},
        moe_virtual_expert_load_balance=replicas,
    )

    def linear(rows, cols):
        return torch.nn.ParameterDict(
            {f"weight{i}": torch.empty(rows, cols, dtype=torch.bfloat16) for i in range(2)}
        )

    experts = SimpleNamespace(linear_fc1=linear(512, 128), linear_fc2=linear(128, 256))
    return mok_backend.MoKMegakernel(config, object(), experts, None, 2)


@pytest.mark.parametrize(
    "backend, replicas, options, activation, expect_cutemok",
    [
        ("mok", False, {}, F.silu, True),
        ("mok", True, {}, situlu, False),
        ("mok", True, {"max_local_tokens": 1024}, F.silu, False),
        ("cutemok", True, {}, F.silu, True),
    ],
)
def test_mok_selects_backend_for_requested_options(
    monkeypatch, backend, replicas, options, activation, expect_cutemok
):
    module = _backend(monkeypatch, backend, replicas, options, activation)
    assert module.cutemok is (mok_backend.cutemok_api() if expect_cutemok else None)
    assert (module.virtual_layout is not None) == replicas
    assert module.situ_beta == ((4.0, 25.0) if activation is F.silu else (2.0, 8.0))
    if options.get("max_local_tokens") is not None:
        assert module.mok_config.max_local_tokens == options["max_local_tokens"]


@pytest.mark.parametrize("backend", ["mok", "cutemok"])
def test_replica_gradient_dtype_checked_before_planning_and_table_creation(monkeypatch, backend):
    """An FP32 FC1 does not guarantee matching FC2 storage, even after a valid forward."""
    from megatron.core.transformer.moe.megakernel.mok.runtime import _MoKAutograd

    module = _backend(monkeypatch, backend, True, {})
    layout = module.virtual_layout
    for param in module.autograd_routed_parameters:
        param.main_grad = torch.zeros_like(param, dtype=torch.float32)
    last = module.routed_fc2_parameters[-1]
    last.main_grad = torch.zeros_like(last, dtype=torch.bfloat16)
    layout.transport.plan = Mock()
    layout._make_grad_table = Mock()
    with pytest.raises(ValueError, match="FP32 main gradients"):
        _MoKAutograd.forward(
            SimpleNamespace(),
            module,
            None,
            None,
            None,
            None,
            *module.autograd_routed_parameters,
            None,
            None,
        )
    layout.transport.plan.assert_not_called()
    with pytest.raises(ValueError, match="FP32 main gradients"):
        layout.main_grad_arguments(module)
    layout._make_grad_table.assert_not_called()


@pytest.mark.parametrize("capacity", [None, 1024])
def test_owner_only_capacity_does_not_override_backend_resolution(monkeypatch, capacity):
    """Forward options unchanged to the resolved backend, including unsupported options."""
    options = {"max_local_tokens": capacity}
    # The CuTe config stub only accepts its defaults. A stripped option would pass here.
    with pytest.raises(ValueError, match="Invalid MOK option.*max_local_tokens"):
        _backend(monkeypatch, "mok", False, options, situlu)
    fallback = _backend(monkeypatch, "mok", False, options, situlu, available=False)
    assert fallback.cutemok is None and vars(fallback.mok_config) == options


def test_mok_virtual_experts_require_package_descriptors(monkeypatch):
    with pytest.raises(
        ImportError, match="MoK virtual experts require mok.functional.make_split_routed_weight"
    ):
        _backend(monkeypatch, "mok", True, {}, descriptors=False)


def test_explicit_cutemok_rejects_standalone_capacity(monkeypatch):
    with pytest.raises(ValueError, match="max_local_tokens requires the standalone 'mok' backend"):
        _backend(monkeypatch, "cutemok", True, {"max_local_tokens": 1024})
