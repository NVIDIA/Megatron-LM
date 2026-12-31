# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Replay and independent torch comparison for xiaomi-mimo's TE attention combination."""

import pytest
import torch

from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    deterministic_algorithms,
    seeded,
)

DotProductAttention = pytest.importorskip("transformer_engine.pytorch").DotProductAttention

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="xiaomi-mimo asymmetric QK/V requires cuDNN fused attention on SM90 or newer",
)


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_asymmetric_attention_replay_and_torch_reference(sink, packed, monkeypatch):
    seeded()
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    # TE's sink backend currently requires this setting. Replay checks below
    # still measure repeatability; they do not promise deterministic-mode support.
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
    attention = DotProductAttention(
        num_attention_heads=64,
        num_gqa_groups=8 if sink else 4,
        kv_channels=(192, 128),
        qkv_format="thd" if packed else "bshd",
        attn_mask_type="padding_causal" if packed else "causal",
        attention_dropout=0,
        window_size=(127, 0) if sink else (-1, -1),
        softmax_type="learnable" if sink else "vanilla",
    ).cuda()
    if sink:
        attention.softmax_offset.requires_grad_(False)
        attention.softmax_offset.data.copy_(torch.linspace(-1, 1, 64, device="cuda"))
    groups = 8 if sink else 4
    q = torch.randn(1, 256, 64, 192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 256, groups, 192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 256, groups, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn(1, 256, 64 * 128, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 96, 256], device="cuda", dtype=torch.int32)

    def forward(q, k, v):
        if not packed:
            return attention(q, k, v)
        return attention(
            q.squeeze(0),
            k.squeeze(0),
            v.squeeze(0),
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            max_seqlen_q=160,
            max_seqlen_kv=160,
        ).unsqueeze(0)

    with deterministic_algorithms(False):
        assert_replays_bit_exact(
            forward,
            (q, k, v),
            grad_outputs={"out": upstream},
            contention=True,
            what=f"xiaomi-mimo attention sink={sink}",
        )
        actual = forward(q, k, v)
        actual_grads = torch.autograd.grad(actual, (q, k, v), upstream)
        scores = q.transpose(1, 2) @ k.repeat_interleave(64 // groups, dim=2).transpose(
            1, 2
        ).transpose(-1, -2)
        scores = scores / 192**0.5
        index = torch.arange(256, device="cuda")
        distance = index[:, None] - index[None, :]
        allowed = distance >= 0
        if packed:
            segment = index >= 96
            allowed &= segment[:, None] == segment[None, :]
        if sink:
            allowed &= distance < 128
        scores = scores.masked_fill(~allowed, -torch.inf)
        if sink:
            offset = (
                attention.softmax_offset.to(scores.dtype).view(1, 64, 1, 1).expand(1, 64, 256, 1)
            )
            scores = torch.cat((scores, offset), dim=-1)
        probability = scores.float().softmax(dim=-1).to(q.dtype)[..., :256]
        expected = (
            (probability @ v.repeat_interleave(64 // groups, dim=2).transpose(1, 2))
            .transpose(1, 2)
            .reshape_as(actual)
        )
        expected_grads = torch.autograd.grad(expected, (q, k, v), upstream)
        for result, reference in zip((actual, *actual_grads), (expected, *expected_grads)):
            relative = (result.float() - reference.float()).norm() / reference.float().norm()
            assert relative < 0.025, relative


@pytest.mark.parametrize("length", [2, 16])
def test_sink_mass_on_short_sequences(length, monkeypatch):
    """Zero Q/K makes the denominator analytically known, including the first token."""
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
    attention = DotProductAttention(
        num_attention_heads=64,
        num_gqa_groups=8,
        kv_channels=(192, 128),
        qkv_format="bshd",
        attn_mask_type="causal",
        attention_dropout=0,
        window_size=(127, 0),
        softmax_type="learnable",
    ).cuda()
    offsets = torch.linspace(-6, 6, 64, device="cuda")
    attention.softmax_offset.data.copy_(offsets)
    q = torch.zeros(1, length, 64, 192, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(1, length, 8, 192, device="cuda", dtype=torch.bfloat16)
    v = torch.ones(1, length, 8, 128, device="cuda", dtype=torch.bfloat16)
    with deterministic_algorithms(False):
        actual = attention(q, k, v).view(1, length, 64, 128)
    counts = torch.arange(1, length + 1, device="cuda").view(1, length, 1, 1)
    expected = counts / (counts + offsets.exp().view(1, 1, 64, 1))
    torch.testing.assert_close(actual.float(), expected.expand_as(actual), rtol=0.01, atol=0.004)
