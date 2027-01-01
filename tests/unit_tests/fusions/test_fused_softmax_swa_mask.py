# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import importlib.util

import pytest
import torch

from megatron.core.fusions.fused_softmax import FusedScaleMaskSoftmax
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.utils import get_default_causal_mask, get_sliding_window_causal_mask

HAVE_SCALED_SOFTMAX_EXT = importlib.util.find_spec("scaled_masked_softmax_cuda") is not None and (
    importlib.util.find_spec("scaled_upper_triang_masked_softmax_cuda") is not None
)


def _mask_func(attention_scores, attention_mask):
    return attention_scores.masked_fill(attention_mask, -10000.0)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="sliding-window mask builder allocates on CUDA"
)
def test_sliding_window_softmax_respects_caller_mask():
    """A caller-provided padding mask must compose with the sliding-window mask
    instead of being silently discarded (previously pad keys received attention)."""
    softmax = FusedScaleMaskSoftmax(
        input_in_fp16=False,
        input_in_bf16=False,
        attn_mask_type=AttnMaskType.causal,
        scaled_masked_softmax_fusion=False,
        mask_func=_mask_func,
        softmax_in_fp32=True,
        scale=None,
        window_size=(4, 0),
    )
    b, np_, sq, sk = 2, 1, 8, 8
    scores = torch.zeros(b, np_, sq, sk, device="cuda")
    pad_mask = torch.zeros(b, 1, sq, sk, dtype=torch.bool, device="cuda")
    pad_mask[1, :, :, -3:] = True  # sample 1: last three keys are padding

    probs = softmax(scores, pad_mask)

    # padding keys must receive (numerically) zero attention on the SWA path
    assert probs[1, :, :, -3:].max().item() < 1e-6
    # rows keep valid in-window keys, so nothing degenerates to NaN
    assert torch.isfinite(probs).all()
    # the un-padded sample still follows the sliding-window causal pattern
    assert probs[0, 0, 5, 5].item() > 0.0
    assert probs[0, 0, 5, 0].item() < 1e-6


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="sliding-window mask builder allocates on CUDA"
)
@pytest.mark.skipif(not HAVE_SCALED_SOFTMAX_EXT, reason="apex fused softmax extensions missing")
def test_windowed_config_never_selects_fused_kernel():
    """A windowed config must not route to the apex fused kernels.

    The fused kernels have no window parameter, so selecting them for a
    windowed config silently computes full-causal attention (issue #7847:
    out-of-window prob 0.03125 instead of ~0 on the T4 repro below).
    """
    softmax = FusedScaleMaskSoftmax(
        input_in_fp16=False,
        input_in_bf16=True,
        attn_mask_type=AttnMaskType.causal,
        scaled_masked_softmax_fusion=True,
        mask_func=_mask_func,
        softmax_in_fp32=True,
        scale=None,
        window_size=(4, 0),
    )
    b, np_, sq, sk = 8, 1, 32, 32
    scores = torch.zeros(b, np_, sq, sk, device="cuda", dtype=torch.bfloat16)

    # Windowed configs are ineligible for the fused kernel even when every
    # shape/dtype gate would otherwise pass (b*np % batch_per_block == 0).
    assert not softmax.is_kernel_available(None, b, np_, sq, sk)

    # ... and fall through to the torch path, which applies the window.
    probs = softmax(scores, None)
    assert probs[0, 0, 31, 0].item() < 1e-6  # out of window: ~0
    assert probs[0, 0, 31, 31].item() > 0.0  # in window: receives mass


def test_default_causal_mask_cpu():
    """The default causal mask must be constructible on CPU."""
    mask = get_default_causal_mask(4, device="cpu")
    assert mask.device.type == "cpu"
    assert mask.shape == (4, 4)
    assert mask.dtype == torch.bool
    expected = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    assert torch.equal(mask, expected)


def test_sliding_window_causal_mask_cpu():
    """The sliding-window mask must be constructible on CPU with the right values."""
    sq, skv, window_size = 6, 6, (2, 0)
    mask = get_sliding_window_causal_mask(sq, skv, window_size, device="cpu")
    assert mask.device.type == "cpu"
    assert mask.shape == (sq, skv)
    assert mask.dtype == torch.bool

    # Row 5 keeps keys 3..5 and masks keys 0..2 plus future keys.
    assert mask[5, 0] and mask[5, 1] and mask[5, 2]
    assert not mask[5, 3] and not mask[5, 4] and not mask[5, 5]

    # Row 0 keeps only its own key.
    assert not mask[0, 0]
    assert mask[0, 1:].all()


def test_torch_softmax_cpu_causal():
    """The PyTorch softmax fallback must run on CPU with the generated causal mask."""
    softmax = FusedScaleMaskSoftmax(
        input_in_fp16=False,
        input_in_bf16=False,
        attn_mask_type=AttnMaskType.causal,
        scaled_masked_softmax_fusion=False,
        mask_func=_mask_func,
        softmax_in_fp32=True,
        scale=None,
    )
    x = torch.zeros(2, 1, 4, 4)
    probs = softmax(x, None, None)
    assert probs.device.type == "cpu"
    assert probs.shape == x.shape
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(probs.sum(dim=-1)))
    assert probs[0, 0, 0, 1:].max().item() < 1e-6


def test_torch_softmax_cpu_sliding_window():
    """The PyTorch softmax fallback must run on CPU with the generated window mask."""
    softmax = FusedScaleMaskSoftmax(
        input_in_fp16=False,
        input_in_bf16=False,
        attn_mask_type=AttnMaskType.causal,
        scaled_masked_softmax_fusion=False,
        mask_func=_mask_func,
        softmax_in_fp32=True,
        scale=None,
        window_size=(2, 0),
    )
    x = torch.zeros(2, 1, 6, 6)
    probs = softmax(x, None, None)
    assert probs.device.type == "cpu"
    assert probs[0, 0, 5, 2].item() < 1e-6  # outside the window: masked
    assert probs[0, 0, 5, 3].item() > 0.0  # inside the window: receives mass
    assert probs[0, 0, 5, 5].item() > 0.0  # own key: receives mass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mask_builders_default_to_cuda():
    """Callers that omit the device keep the existing CUDA default."""
    assert get_default_causal_mask(4).device.type == "cuda"
    assert get_sliding_window_causal_mask(4, 4, (2, 0)).device.type == "cuda"
