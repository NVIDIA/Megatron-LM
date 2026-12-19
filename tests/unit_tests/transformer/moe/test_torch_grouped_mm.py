# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unit tests for the ``torch._grouped_mm`` expert path in ``TEGroupedMLP``."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.moe import experts as experts_module
from megatron.core.transformer.moe import torch_grouped_mm as tgm
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.torch_grouped_mm import (
    _TorchGroupedLinearFn,
    has_grouped_mm_aligned_shapes,
    is_torch_grouped_mm_available,
    is_torch_grouped_mm_supported,
    tokens_per_expert_to_offsets,
)

requires_cuda_grouped_mm = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_torch_grouped_mm_available()),
    reason="Requires CUDA and PyTorch native torch._grouped_mm",
)


def test_tokens_per_expert_to_offsets():
    splits = [0, 3, 0, 5, 2]
    offs_list = tokens_per_expert_to_offsets(splits, torch.device("cpu"))
    assert offs_list.dtype == torch.int32
    assert torch.equal(offs_list, torch.tensor([0, 3, 3, 8, 10], dtype=torch.int32))

    offs_tensor = tokens_per_expert_to_offsets(
        torch.tensor(splits, dtype=torch.int64), torch.device("cpu")
    )
    assert offs_tensor.dtype == torch.int32
    assert torch.equal(offs_tensor, offs_list)


def test_aligned_shapes_checks_every_projection():
    # hidden=64, gated moe_ffn_hidden=36: FC1 [72, 64] is aligned, FC2 [64, 36] is not.
    fc1_w, fc2_w = torch.empty(72, 64), torch.empty(64, 36)
    assert has_grouped_mm_aligned_shapes(fc1_w)
    assert not has_grouped_mm_aligned_shapes(fc1_w, fc2_w)
    assert has_grouped_mm_aligned_shapes(fc1_w, torch.empty(64, 40))


def test_supported_rejects_cpu_and_non_bf16():
    assert not is_torch_grouped_mm_supported(torch.empty(4, 8, dtype=torch.bfloat16), num_groups=2)
    if torch.cuda.is_available():
        assert not is_torch_grouped_mm_supported(
            torch.empty(4, 8, device="cuda", dtype=torch.bfloat16), num_groups=0
        )
        assert not is_torch_grouped_mm_supported(
            torch.empty(4, 8, device="cuda", dtype=torch.float16), num_groups=2
        )
        assert not is_torch_grouped_mm_supported(
            torch.empty(4, 8, device="cuda", dtype=torch.float32), num_groups=2
        )


@requires_cuda_grouped_mm
def test_supported_probe_is_cached_and_skipped_without_probe(monkeypatch):
    monkeypatch.setattr(tgm, "_NATIVE_SUPPORT_CACHE", {})
    x = torch.empty(4, 8, device="cuda", dtype=torch.bfloat16)
    # Unprobed (e.g. during CUDA graph capture): report unsupported, do not probe.
    assert not is_torch_grouped_mm_supported(x, num_groups=4, allow_probe=False)
    assert tgm._NATIVE_SUPPORT_CACHE == {}

    previous = torch.cuda.get_sync_debug_mode()
    result = is_torch_grouped_mm_supported(x, num_groups=4)
    assert torch.cuda.get_sync_debug_mode() == previous
    assert tgm._NATIVE_SUPPORT_CACHE == {(x.device.index, torch.bfloat16, 4): result}
    assert is_torch_grouped_mm_supported(x, num_groups=4, allow_probe=False) == result
    # Different local expert count is tracked independently (e.g. CUTLASS group-count caps).
    assert not is_torch_grouped_mm_supported(x, num_groups=8, allow_probe=False)


@requires_cuda_grouped_mm
@pytest.mark.parametrize("splits", [[16, 16, 16, 16], [0, 1, 7, 0, 15, 0, 33, 0], [0, 0, 0, 0]])
def test_torch_grouped_linear_fn_parity_cuda(splits):
    dev = torch.device("cuda")
    e_cnt, h_in, h_out = len(splits), 64, 128
    if not is_torch_grouped_mm_supported(torch.empty(1, device=dev, dtype=torch.bfloat16), e_cnt):
        pytest.skip("torch._grouped_mm has no native BF16 kernel on this GPU")
    m_tot = sum(splits)
    torch.manual_seed(42)

    x_ref = torch.randn(m_tot, h_in, device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_new = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(m_tot, h_out, device=dev, dtype=torch.bfloat16)
    w_ref = [
        torch.nn.Parameter(torch.randn(h_out, h_in, device=dev, dtype=torch.bfloat16))
        for _ in range(e_cnt)
    ]
    w_new = [torch.nn.Parameter(w.detach().clone()) for w in w_ref]

    # Reference per-expert matmul; experts without tokens get zero weight gradients.
    chunks = torch.split(x_ref, splits, dim=0)
    y_ref = torch.cat([c @ w.t() for c, w in zip(chunks, w_ref)], dim=0)
    y_ref.backward(dy)

    offs = tokens_per_expert_to_offsets(torch.tensor(splits, device=dev, dtype=torch.int64), dev)
    y_new = _TorchGroupedLinearFn.apply(x_new, offs, *w_new)
    y_new.backward(dy)

    assert y_new.shape == (m_tot, h_out)
    torch.testing.assert_close(y_new, y_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_new.grad, x_ref.grad, rtol=1e-2, atol=1e-2)
    for wn, wr in zip(w_new, w_ref):
        assert wn.grad is not None and wr.grad is not None
        assert wn.grad.dtype == wn.dtype
        torch.testing.assert_close(wn.grad, wr.grad, rtol=1e-2, atol=1e-2)


@requires_cuda_grouped_mm
def test_torch_grouped_linear_fn_skips_wgrad_when_weights_frozen(monkeypatch):
    dev = torch.device("cuda")
    splits = [8, 16, 0, 8]
    e_cnt, h_in, h_out = len(splits), 32, 64
    if not is_torch_grouped_mm_supported(torch.empty(1, device=dev, dtype=torch.bfloat16), e_cnt):
        pytest.skip("torch._grouped_mm has no native BF16 kernel on this GPU")
    torch.manual_seed(7)
    x_ref = torch.randn(sum(splits), h_in, device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_new = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(sum(splits), h_out, device=dev, dtype=torch.bfloat16)
    weights = [
        torch.nn.Parameter(
            torch.randn(h_out, h_in, device=dev, dtype=torch.bfloat16), requires_grad=False
        )
        for _ in range(e_cnt)
    ]

    chunks = torch.split(x_ref, splits, dim=0)
    y_ref = torch.cat([c @ w.t() for c, w in zip(chunks, weights)], dim=0)
    y_ref.backward(dy)

    real_gmm = tgm._get_grouped_mm_fn()
    calls = []

    def counting_gmm(*args, **kwargs):
        calls.append(args[0].shape)
        return real_gmm(*args, **kwargs)

    monkeypatch.setattr(tgm, "_get_grouped_mm_fn", lambda: counting_gmm)
    offs = tokens_per_expert_to_offsets(torch.tensor(splits, device=dev, dtype=torch.int64), dev)
    y_new = _TorchGroupedLinearFn.apply(x_new, offs, *weights)
    assert len(calls) == 1
    y_new.backward(dy)
    # Only dgrad runs in backward; the wgrad GEMM is skipped when all weights are frozen.
    assert len(calls) == 2
    torch.testing.assert_close(x_new.grad, x_ref.grad, rtol=1e-2, atol=1e-2)
    assert all(w.grad is None for w in weights)


class _ExpertLinear(torch.nn.Module):
    def __init__(self, num_experts, out_features, in_features):
        super().__init__()
        for i in range(num_experts):
            self.register_parameter(
                f"weight{i}", torch.nn.Parameter(torch.zeros(out_features, in_features))
            )


class _WrappedLinear(torch.nn.Module):
    """Mimics an adapter that keeps the original linear (and weight0) under ``to_wrap``."""

    def __init__(self, inner):
        super().__init__()
        self.to_wrap = inner


def _build_module(num_experts=2, **config_overrides):
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    config = dict(moe_pad_expert_input_to_capacity=False)
    config.update(config_overrides)
    module.config = SimpleNamespace(**config)
    module.num_local_experts = num_experts
    module._use_torch_grouped_mm = True
    module.linear_fc1 = _ExpertLinear(num_experts, 32, 16)
    module.linear_fc2 = _ExpertLinear(num_experts, 16, 16)
    return module


@pytest.fixture
def grouped_mm_supported(monkeypatch):
    monkeypatch.setattr(
        experts_module, "is_torch_grouped_mm_supported", lambda x, num_groups, **_: True
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


def test_offsets_built_when_supported(grouped_mm_supported):
    module = _build_module()
    x = torch.zeros(5, 16)
    offs = module._torch_grouped_mm_offsets(x, torch.tensor([2, 3]))
    assert torch.equal(offs, torch.tensor([2, 5], dtype=torch.int32))


def test_offsets_none_when_disabled_at_init(grouped_mm_supported):
    module = _build_module()
    module._use_torch_grouped_mm = False
    assert module._torch_grouped_mm_offsets(torch.zeros(5, 16), torch.tensor([2, 3])) is None


def test_wrapped_linears_fall_back_to_te(grouped_mm_supported):
    module = _build_module()
    module.linear_fc1 = _WrappedLinear(module.linear_fc1)
    assert module._torch_grouped_mm_offsets(torch.zeros(5, 16), torch.tensor([2, 3])) is None


def test_per_layer_quant_recipe_falls_back_to_te(grouped_mm_supported, monkeypatch):
    module = _build_module()
    module.linear_fc2.te_quant_params = object()
    monkeypatch.setattr(
        experts_module,
        "_get_fp8_autocast_recipe_for_quant_params",
        lambda params, training: None if params is None else "mxfp8",
    )
    assert module._torch_grouped_mm_offsets(torch.zeros(5, 16), torch.tensor([2, 3])) is None


def test_pad_to_capacity_builds_uniform_offsets_on_device(grouped_mm_supported):
    module = _build_module(num_experts=4, moe_pad_expert_input_to_capacity=True)
    offs = module._torch_grouped_mm_offsets(torch.zeros(12, 16), torch.full((4,), 3))
    assert torch.equal(offs, torch.tensor([3, 6, 9, 12], dtype=torch.int32))
    empty_offs = module._torch_grouped_mm_offsets(torch.empty(0, 16), torch.zeros(4))
    assert torch.equal(empty_offs, torch.tensor([0, 0, 0, 0], dtype=torch.int32))


def test_capture_rejects_host_counts(monkeypatch):
    monkeypatch.setattr(
        experts_module, "is_torch_grouped_mm_supported", lambda x, num_groups, **_: True
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    module = _build_module()
    x = torch.zeros(5, 16)
    # Host counts would need a host-to-device copy, which capture forbids.
    assert module._torch_grouped_mm_offsets(x, [2, 3]) is None


def test_linear_pre_forward_hooks_run_and_reject_input_changes():
    module = _build_module()
    calls = []
    module.linear_fc1.register_forward_pre_hook(lambda mod, args: calls.append(("fc1", args)))
    module.linear_fc2.register_forward_pre_hook(
        lambda mod, args, kwargs: calls.append(("fc2", args, kwargs)), with_kwargs=True
    )
    module._run_linear_pre_forward_hooks()
    assert calls == [("fc1", ()), ("fc2", (), {})]

    module.linear_fc2.register_forward_pre_hook(lambda mod, args: (torch.zeros(1),))
    with pytest.raises(RuntimeError, match="modifies the input tensor"):
        module._run_linear_pre_forward_hooks()
