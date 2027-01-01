# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.rl.rl_utils import calculate_grpo_loss


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "current, old, advantage, expected_loss",
    [
        pytest.param(-0.51171875, -0.5, -1.0, 0.99, id="lower"),
        pytest.param(-0.1142578125, -0.125, 1.0, -1.01, id="upper"),
    ],
)
def test_bf16_grpo_clipping_preserves_zero_gradient(
    device, packed, current, old, advantage, expected_loss
):
    """Rounding a ratio onto the clip boundary must not reactivate its gradient."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    current_logprobs = torch.tensor(
        [[current]], dtype=torch.bfloat16, device=device, requires_grad=True
    )
    old_logprobs = torch.full_like(current_logprobs, old)
    loss, *_ = calculate_grpo_loss(
        current_logprobs=current_logprobs,
        old_logprobs=old_logprobs,
        ref_logprobs=current_logprobs.detach(),
        advantages=torch.tensor([advantage], dtype=torch.bfloat16, device=device),
        clamp_eps_lower=0.01,
        clamp_eps_upper=0.01,
        kl_beta=0.0,
        entropy_weight=0.0,
        seq_starts=[0] if packed else None,
        seq_lengths=[2] if packed else None,
    )
    loss.sum().backward()

    torch.testing.assert_close(
        current_logprobs.grad, torch.zeros_like(current_logprobs), rtol=0, atol=0
    )
    torch.testing.assert_close(loss, torch.full_like(loss, expected_loss), rtol=1e-6, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("packed", [False, True])
def test_fp16_grpo_clipped_ratio_does_not_overflow_gradient(device, packed):
    """A finite clipped loss must also produce a finite, zero policy gradient."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    current_logprobs = torch.tensor(
        [[-2.0]], dtype=torch.float16, device=device, requires_grad=True
    )
    loss, *_ = calculate_grpo_loss(
        current_logprobs=current_logprobs,
        old_logprobs=torch.full_like(current_logprobs, -15.0),
        ref_logprobs=current_logprobs.detach(),
        advantages=torch.ones(1, dtype=torch.float16, device=device),
        clamp_eps_lower=0.2,
        clamp_eps_upper=0.2,
        kl_beta=0.0,
        entropy_weight=0.0,
        seq_starts=[0] if packed else None,
        seq_lengths=[2] if packed else None,
    )
    loss.sum().backward()

    torch.testing.assert_close(
        current_logprobs.grad, torch.zeros_like(current_logprobs), rtol=0, atol=0
    )
    torch.testing.assert_close(loss, torch.full_like(loss, -1.2), rtol=1e-6, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_grpo_kl_matches_fp32(device, dtype):
    """Compute the exponential and cancellation in the KL estimator in FP32."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    current_value, ref_value = (-15.0, -2.0) if dtype == torch.float16 else (-0.5, -0.4921875)
    current_logprobs = torch.tensor(
        [[current_value]], dtype=dtype, device=device, requires_grad=True
    )
    kwargs = dict(
        old_logprobs=current_logprobs.detach(),
        ref_logprobs=torch.full_like(current_logprobs, ref_value),
        advantages=torch.zeros(1, dtype=dtype, device=device),
        clamp_eps_lower=0.01,
        clamp_eps_upper=0.01,
        kl_beta=0.001,
        entropy_weight=0.0,
    )
    loss, kl_term, *_ = calculate_grpo_loss(current_logprobs=current_logprobs, **kwargs)
    expected_current = current_logprobs.detach().float().requires_grad_(True)
    expected_loss, expected_kl, *_ = calculate_grpo_loss(
        current_logprobs=expected_current,
        **{
            key: value.float() if torch.is_tensor(value) else value for key, value in kwargs.items()
        },
    )
    loss.sum().backward()
    expected_loss.sum().backward()

    torch.testing.assert_close(loss.float(), expected_loss, rtol=1e-6, atol=0)
    torch.testing.assert_close(kl_term.float(), expected_kl, rtol=1e-6, atol=0)
    torch.testing.assert_close(current_logprobs.grad, expected_current.grad.to(dtype))


@pytest.mark.parametrize(
    "device, dtype, packed, correction",
    [
        pytest.param("cpu", torch.float32, False, None, id="fp32"),
        pytest.param("cpu", torch.float64, True, "capped", id="fp64"),
        pytest.param("cuda", torch.bfloat16, False, None, id="bf16-active-gradient"),
        pytest.param("cuda", torch.bfloat16, True, None, id="bf16-packed-advantages"),
        pytest.param("cuda", torch.float16, False, "uncapped", id="fp16-is"),
        pytest.param("cuda", torch.float16, True, "capped", id="fp16-truncated-is"),
        pytest.param("cuda", torch.bfloat16, False, "uncapped", id="bf16-is"),
        pytest.param("cuda", torch.bfloat16, True, "capped", id="bf16-truncated-is"),
    ],
)
def test_grpo_loss_precision_matches_double(device, dtype, packed, correction):
    """Keep active policy gradients, entropy and optional IS correction consistent."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    current_logprobs = torch.tensor(
        [[-1.0, -1.5, -1.75]], dtype=dtype, device=device, requires_grad=True
    )
    kwargs = dict(
        old_logprobs=torch.tensor([[-1.125, -1.375, -1.875]], dtype=dtype, device=device),
        ref_logprobs=torch.tensor([[-1.25, -1.25, -1.5]], dtype=dtype, device=device),
        advantages=torch.tensor([0.75, -0.5] if packed else [0.75], dtype=dtype, device=device),
        clamp_eps_lower=0.2,
        clamp_eps_upper=0.2,
        kl_beta=0.001,
        entropy_weight=0.01,
        inference_logprobs=(
            torch.tensor([[-1.25, -1.5, -2.0]], dtype=dtype, device=device)
            if correction is not None
            else None
        ),
        is_truncation_coef=1.1 if correction == "capped" else None,
        seq_starts=[0, 2] if packed else None,
        seq_lengths=[2, 2] if packed else None,
    )
    outputs = calculate_grpo_loss(current_logprobs=current_logprobs, **kwargs)
    expected_current = current_logprobs.detach().double().requires_grad_(True)
    expected = calculate_grpo_loss(
        current_logprobs=expected_current,
        **{
            key: value.double() if torch.is_tensor(value) else value
            for key, value in kwargs.items()
        },
    )
    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    for actual, reference in zip(outputs, expected):
        if actual.dtype == torch.bool:
            torch.testing.assert_close(actual, reference)
        else:
            assert actual.dtype == expected_dtype
            torch.testing.assert_close(actual, reference.to(expected_dtype), rtol=1e-6, atol=1e-7)
    outputs[0].sum().backward()
    expected[0].sum().backward()
    torch.testing.assert_close(current_logprobs.grad, expected_current.grad.to(dtype))


def test_grpo_loss_preserves_mixed_fp64_logprobs():
    """Promoting the policy must not downcast higher-precision old/reference logprobs."""
    current = torch.tensor([[-0.7]], dtype=torch.float32, requires_grad=True)
    kwargs = dict(
        old_logprobs=torch.tensor([[-0.9]], dtype=torch.float64),
        ref_logprobs=torch.tensor([[-0.8]], dtype=torch.float64),
        advantages=torch.tensor([0.75], dtype=torch.float32),
        clamp_eps_lower=0.3,
        clamp_eps_upper=0.3,
        kl_beta=0.001,
        entropy_weight=0.01,
        inference_logprobs=torch.tensor([[-1.0]], dtype=torch.float64),
    )
    loss, kl, ratios, *_ = calculate_grpo_loss(current_logprobs=current, **kwargs)
    expected_current = current.detach().double().requires_grad_(True)
    expected_loss, expected_kl, expected_ratios, *_ = calculate_grpo_loss(
        current_logprobs=expected_current,
        **{
            key: value.double() if torch.is_tensor(value) else value
            for key, value in kwargs.items()
        },
    )
    for actual, reference in ((loss, expected_loss), (kl, expected_kl), (ratios, expected_ratios)):
        assert actual.dtype == torch.float64
        torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-7)
    loss.sum().backward()
    expected_loss.sum().backward()
    torch.testing.assert_close(current.grad, expected_current.grad.float())
