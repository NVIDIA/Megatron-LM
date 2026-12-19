# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import math

import torch

import megatron.core.optimizer.clip_grads as cg


def test_get_grad_norm_fp32_splits_mixed_dtypes(monkeypatch):
    """multi_tensor_applier must receive homogeneous dtypes per launch."""
    calls = []

    orig_zeros = torch.zeros

    def _fake_zeros(*size, **kwargs):
        kw = dict(kwargs)
        kw["device"] = "cpu"
        return orig_zeros(*size, **kw)

    def _fake_applier(op, overflow_buf, tensor_lists, *args):
        dtypes = {t.dtype for t in tensor_lists[0]}
        assert len(dtypes) == 1, f"mixed dtypes in single launch: {dtypes}"
        calls.append((next(iter(dtypes)), len(tensor_lists[0])))
        sq = sum(t.float().pow(2).sum() for t in tensor_lists[0])
        return sq.sqrt().unsqueeze(0), None

    monkeypatch.setattr(torch, "zeros", _fake_zeros)
    monkeypatch.setattr(cg, "multi_tensor_applier", _fake_applier)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)

    g_bf16 = torch.tensor([3.0, 0.0], dtype=torch.bfloat16)
    g_fp32 = torch.tensor([4.0], dtype=torch.float32)

    norm = cg.get_grad_norm_fp32([g_bf16, g_fp32], norm_type=2.0)

    assert calls == [(torch.bfloat16, 1), (torch.float32, 1)]
    assert math.isclose(float(norm), 5.0, rel_tol=1e-4)


def test_clip_grad_by_total_norm_fp32_splits_mixed_dtypes(monkeypatch):
    """clip_grad_by_total_norm_fp32 must launch multi_tensor_applier once per dtype."""
    calls = []

    orig_zeros = torch.zeros

    def _fake_zeros(*size, **kwargs):
        kw = dict(kwargs)
        kw["device"] = "cpu"
        return orig_zeros(*size, **kw)

    def _fake_applier(op, overflow_buf, tensor_lists, scale):
        dtypes = {t.dtype for t in tensor_lists[0]}
        assert len(dtypes) == 1, f"mixed dtypes in single launch: {dtypes}"
        calls.append((next(iter(dtypes)), len(tensor_lists[0])))
        s = float(scale.item()) if isinstance(scale, torch.Tensor) else float(scale)
        for t in tensor_lists[0]:
            t.mul_(s)

    monkeypatch.setattr(torch, "zeros", _fake_zeros)
    monkeypatch.setattr(cg, "multi_tensor_applier", _fake_applier)
    monkeypatch.setattr(cg, "multi_tensor_scale_tensor_impl", object())
    monkeypatch.setattr(cg, "multi_tensor_scale_impl", object())

    p_bf16 = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    p_fp32 = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    p_bf16.grad = torch.tensor([3.0, 0.0], dtype=torch.bfloat16)
    p_fp32.grad = torch.tensor([4.0], dtype=torch.float32)

    cg.clip_grad_by_total_norm_fp32([p_bf16, p_fp32], max_norm=2.5, total_norm=5.0)
    assert calls == [(torch.bfloat16, 1), (torch.float32, 1)]
    assert math.isclose(p_fp32.grad.item(), 2.0, rel_tol=1e-4)

    calls.clear()
    cg.clip_grad_by_total_norm_fp32(
        [p_bf16, p_fp32], max_norm=1.0, total_norm=torch.tensor(2.0, dtype=torch.float64)
    )
    assert calls == [(torch.bfloat16, 1), (torch.float32, 1)]
