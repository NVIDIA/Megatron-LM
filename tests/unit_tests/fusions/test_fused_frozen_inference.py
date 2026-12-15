# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check single-pass frozen-encoder kernels against their unfused references."""

import pytest
import torch
import torch.nn.functional as F

from megatron.core.fusions import fused_frozen_inference as fusion
from megatron.core.models.common.embeddings.rope_utils import _apply_rotary_pos_emb_bshd

requires_fusion = pytest.mark.skipif(
    not (torch.cuda.is_available() and fusion.HAVE_TRITON), reason='requires CUDA and Triton'
)


def _reference_swiglu(x):
    gate, linear = torch.chunk(x, 2, dim=-1)
    return F.silu(gate) * (linear + 0.0)


def test_fused_paths_decline_on_cpu_and_with_grad():
    x = torch.randn(4, 8)
    with torch.no_grad():
        assert fusion.fused_swiglu(x) is None
        assert fusion.fused_rope_interleaved(x, x, x) is None
    t = torch.randn(5, 1, 2, 8)
    freqs = torch.randn(5, 1, 1, 8)
    with torch.no_grad():
        expected = _apply_rotary_pos_emb_bshd(t, freqs, rotary_interleaved=True)
        actual = _apply_rotary_pos_emb_bshd(
            t, freqs, rotary_interleaved=True, frozen_inference_fusion=True
        )
    assert torch.equal(expected, actual)


@requires_fusion
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('tokens', [1, 37, 4099])
def test_rope_matches_reference(dtype, tokens):
    torch.manual_seed(tokens)
    heads, dim = 16, 128
    # Query and key are slices of one projection output, so rows are strided.
    mixed = torch.randn(tokens, 3 * heads * dim, device='cuda', dtype=dtype) * 4
    freqs = torch.randn(tokens, 1, 1, dim, device='cuda') * 50
    grouped = mixed.view(tokens, 1, heads, 3 * dim)
    layouts = [
        mixed[:, part * heads * dim : (part + 1) * heads * dim].view(tokens, 1, heads, dim)
        for part in range(2)
    ]
    # The attention split returns query and key strided per head.
    layouts += [grouped[..., part * dim : (part + 1) * dim] for part in range(2)]
    for t in layouts:
        before = fusion.fused_frozen_inference_statistics()['rope']
        with torch.no_grad():
            expected = _apply_rotary_pos_emb_bshd(t, freqs, rotary_interleaved=True)
            actual = _apply_rotary_pos_emb_bshd(
                t, freqs, rotary_interleaved=True, frozen_inference_fusion=True
            )
        assert fusion.fused_frozen_inference_statistics()['rope'] == before + 1
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        if dtype == torch.bfloat16:
            assert torch.equal(actual, expected)
        else:
            assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-5)


@requires_fusion
def test_rope_keeps_reference_with_autograd():
    t = torch.randn(9, 1, 4, 8, device='cuda', requires_grad=True)
    freqs = torch.randn(9, 1, 1, 8, device='cuda')
    before = fusion.fused_frozen_inference_statistics()['rope']
    out = _apply_rotary_pos_emb_bshd(
        t, freqs, rotary_interleaved=True, frozen_inference_fusion=True
    )
    assert out.requires_grad
    assert fusion.fused_frozen_inference_statistics()['rope'] == before


@requires_fusion
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('shape', [(1, 1, 2), (1, 211, 12288), (3, 5, 64)])
def test_swiglu_matches_reference(dtype, shape):
    torch.manual_seed(shape[1])
    x = torch.randn(*shape, device='cuda', dtype=dtype) * 6
    with torch.no_grad():
        actual = fusion.fused_swiglu(x)
        expected = _reference_swiglu(x)
    assert actual is not None
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if dtype == torch.bfloat16:
        assert torch.equal(actual, expected)
    else:
        assert torch.allclose(actual, expected, rtol=1e-4, atol=1e-5)


@requires_fusion
def test_swiglu_reads_strided_rows():
    wide = torch.randn(50, 3 * 64, device='cuda', dtype=torch.bfloat16)
    x = wide[:, 64:192]
    with torch.no_grad():
        assert torch.equal(fusion.fused_swiglu(x), _reference_swiglu(x))


@requires_fusion
def test_kernels_follow_the_current_stream():
    stream = torch.cuda.Stream()
    x = torch.randn(1000, 256, device='cuda', dtype=torch.bfloat16)
    with torch.no_grad(), torch.cuda.stream(stream):
        actual = fusion.fused_swiglu(x)
        done = torch.cuda.Event()
        done.record(stream)
    done.synchronize()
    with torch.no_grad():
        assert torch.equal(actual, _reference_swiglu(x))
