# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Aux-loss dispatch across legacy and deterministic TE APIs."""

import pytest
import torch

from megatron.core.transformer.moe import moe_utils


@pytest.fixture(autouse=True)
def restore_torch_determinism():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    torch.utils.deterministic.fill_uninitialized_memory = fill


def _loss(total_num_tokens=2, **kwargs):
    return moe_utils.switch_load_balancing_loss_func(
        probs=torch.tensor([[0.25, 0.75], [0.5, 0.5]]),
        tokens_per_expert=torch.tensor([1, 1]),
        total_num_tokens=total_num_tokens,
        topk=1,
        num_experts=2,
        moe_aux_loss_coeff=0.01,
        **kwargs,
    )


@pytest.mark.internal
@pytest.mark.parametrize("supports_deterministic", [False, True])
@pytest.mark.parametrize(
    "requested,torch_enabled", [(False, False), (True, False), (False, True), (True, True)]
)
def test_aux_loss_dispatch(monkeypatch, supports_deterministic, requested, torch_enabled):
    """Only the explicit request selects deterministic TE dispatch."""
    calls = []
    result = torch.tensor(0.01)

    def legacy(probs, tokens_per_expert, total_num_tokens, topk, num_experts, coeff):
        calls.append(None)
        return result

    def supported(
        probs, tokens_per_expert, total_num_tokens, topk, num_experts, coeff, deterministic=False
    ):
        calls.append(deterministic)
        return result

    monkeypatch.setattr(moe_utils, "HAVE_TE", True)
    monkeypatch.setattr(
        moe_utils, "fused_moe_aux_loss", supported if supports_deterministic else legacy
    )
    monkeypatch.setattr(
        moe_utils, "te_supports_deterministic_moe_aux_loss", lambda: supports_deterministic
    )
    torch.use_deterministic_algorithms(torch_enabled)

    if requested and not supports_deterministic:
        with pytest.raises(ValueError, match="deterministic"):
            _loss(fused=True, deterministic=requested)
        assert not calls
    else:
        assert _loss(fused=True, deterministic=requested) is result
        assert calls == [requested if supports_deterministic else None]


@pytest.mark.internal
def test_unfused_aux_loss_does_not_require_te(monkeypatch):
    monkeypatch.setattr(moe_utils, "HAVE_TE", False)
    monkeypatch.setattr(moe_utils, "fused_moe_aux_loss", None)
    torch.use_deterministic_algorithms(True)
    torch.testing.assert_close(_loss(fused=False, deterministic=True), torch.tensor(0.01))
    with pytest.raises(ValueError, match="not available"):
        _loss(fused=True, deterministic=True)


@pytest.mark.internal
@pytest.mark.parametrize("supports_tensor_count", [False, True])
def test_fused_aux_loss_tensor_token_count_dispatch(monkeypatch, supports_tensor_count):
    """TE gets a tensor token count when it takes one, else T = 1 and a device-side 1 / T^2."""
    calls = []

    def fused(probs, tokens_per_expert, total_num_tokens, topk, num_experts, coeff):
        calls.append(total_num_tokens)
        return torch.tensor(0.5)

    monkeypatch.setattr(moe_utils, "HAVE_TE", True)
    monkeypatch.setattr(moe_utils, "fused_moe_aux_loss", fused)
    monkeypatch.setattr(moe_utils, "te_supports_deterministic_moe_aux_loss", lambda: False)
    monkeypatch.setattr(
        moe_utils, "te_supports_tensor_moe_aux_loss_token_count", lambda: supports_tensor_count
    )

    loss = _loss(fused=True, total_num_tokens=torch.tensor(2))

    assert len(calls) == 1
    if supports_tensor_count:
        assert isinstance(calls[0], torch.Tensor) and calls[0].item() == 2
        torch.testing.assert_close(loss, torch.tensor(0.5))
    else:
        assert calls == [1]
        torch.testing.assert_close(loss, torch.tensor(0.125))
