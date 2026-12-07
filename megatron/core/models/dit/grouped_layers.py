# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Differentiable modality-specific projections, norms and coordinate embeddings.

Independent implementation of the arithmetic specified by SandAI MAGI-2:
https://github.com/SandAI-org/MAGI-2-preview/blob/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61/inference/model/magi2_preview.py
No inference-only kernels or runtime globals are imported.
"""

import weakref

import torch
from torch import nn
from torch.nn import functional as F

from megatron.core.transformer.module import mark_keep_in_fp32


class GroupedLinear(nn.Module):
    """Project each row with its modality's matrix, retaining flattened checkpoint weights."""

    def __init__(self, in_features, out_features, num_groups=1, bias=False, dtype=None):
        super().__init__()
        self.in_features, self.out_features, self.num_groups = (
            in_features,
            out_features,
            num_groups,
        )
        self.weight = nn.Parameter(torch.empty(num_groups * out_features, in_features, dtype=dtype))
        self.bias = (
            nn.Parameter(torch.empty(num_groups * out_features, dtype=dtype)) if bias else None
        )
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize all modality matrices independently."""
        nn.init.normal_(self.weight, std=0.02)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, hidden, token_tags=None):
        """Return projected rows in their original order and input dtype."""
        weights = self.weight.view(self.num_groups, self.out_features, self.in_features)
        biases = (
            self.bias.view(self.num_groups, self.out_features) if self.bias is not None else None
        )
        if self.num_groups == 1:
            return F.linear(
                hidden.to(self.weight.dtype), weights[0], None if biases is None else biases[0]
            ).to(hidden.dtype)
        if token_tags is None or token_tags.shape != (hidden.shape[0],):
            raise ValueError("Grouped projections require one modality tag per row")
        rows_by_group = _resolve_modality_rows(token_tags, self.num_groups)
        output = hidden.new_zeros((hidden.shape[0], self.out_features))
        for group, rows in enumerate(rows_by_group):
            projected = F.linear(
                hidden.index_select(0, rows).to(self.weight.dtype),
                weights[group],
                None if biases is None else biases[group],
            )
            output = output.index_copy(0, rows, projected.to(hidden.dtype))
        return output


_TOKEN_TAG_ROWS_CACHE = {}


def _resolve_modality_rows(token_tags, num_groups):
    """Cache per-modality row index vectors across layers for the lifetime of token_tags."""
    if torch.compiler.is_compiling():
        return tuple((token_tags == g).nonzero().flatten() for g in range(num_groups))
    key = id(token_tags)
    meta = (token_tags._version, token_tags.device, token_tags.shape, num_groups)
    entry = _TOKEN_TAG_ROWS_CACHE.get(key)
    if entry is not None:
        ref, cached_meta, cached_rows = entry
        if ref() is token_tags and cached_meta == meta:
            return cached_rows
    rows = tuple((token_tags == g).nonzero().flatten() for g in range(num_groups))
    try:
        ref = weakref.ref(token_tags, lambda _r, k=key: _TOKEN_TAG_ROWS_CACHE.pop(k, None))
        _TOKEN_TAG_ROWS_CACHE[key] = (ref, meta, rows)
    except TypeError:
        pass
    return rows


class GroupedRMSNorm(nn.Module):
    """FP32 zero-centered RMSNorm weights, optionally distinct per modality/pattern."""

    def __init__(self, dim, num_groups=1, num_patterns=1, eps=1e-6, out_dtype=None):
        super().__init__()
        self.dim, self.num_groups, self.num_patterns = dim, num_groups, num_patterns
        self.eps, self.out_dtype = eps, out_dtype
        self.weight = nn.Parameter(
            torch.zeros(num_groups * num_patterns * dim, dtype=torch.float32)
        )
        mark_keep_in_fp32(self.weight)

    def reset_parameters(self):
        """Reset zero-centered scales after meta materialization."""
        nn.init.zeros_(self.weight)
        mark_keep_in_fp32(self.weight)

    def forward(self, hidden, token_tags=None):
        """Normalize in FP32, fusing CUDA pointwise work and saved intermediates."""
        if self.num_groups != 1 and (token_tags is None or token_tags.shape != (hidden.shape[0],)):
            raise ValueError("Grouped normalization requires one modality tag per row")
        weight = self.weight.float().view(self.num_groups, self.num_patterns, self.dim)
        operation = _grouped_rms_norm
        if hidden.is_cuda and hidden.shape[0] > 1:
            # Flat feature norms and attention-head norms have different broadcast
            # layouts; shared and modality-specific scales also have different graphs.
            # Keep their compiler caches separate while row counts remain dynamic.
            entry = _GROUPED_RMS_NORM_ENTRIES[(hidden.ndim == 2, self.num_groups == 1)]
            if entry not in _COMPILED_GROUPED_RMS_NORM:
                _COMPILED_GROUPED_RMS_NORM[entry] = torch.compile(
                    entry, dynamic=True, fullgraph=True
                )
            operation = _COMPILED_GROUPED_RMS_NORM[entry]
        return operation(hidden, weight, token_tags, self.eps, self.out_dtype or hidden.dtype)


def _grouped_rms_norm(hidden, weight, token_tags, eps, out_dtype):
    """Pure tensor arithmetic shared by eager and compiled normalization."""
    value = hidden.float()
    value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps)
    scale = weight[0] + 1 if weight.shape[0] == 1 else weight.index_select(0, token_tags) + 1
    if hidden.ndim == 2:
        scale = scale.reshape(-1, weight.shape[1] * weight.shape[2])
    return (value * scale).to(out_dtype)


# torch.compile caches specializations per Python code object. Explicit structural
# entry points avoid mixing row/head ranks and shared/gathered scales in one cache.
# Each entry inlines the same arithmetic, preserving all casts and reductions.
def _rms_norm_rows(hidden, weight, token_tags, eps, out_dtype):
    return _grouped_rms_norm(hidden, weight, token_tags, eps, out_dtype)


def _grouped_rms_norm_rows(hidden, weight, token_tags, eps, out_dtype):
    return _grouped_rms_norm(hidden, weight, token_tags, eps, out_dtype)


def _rms_norm_heads(hidden, weight, token_tags, eps, out_dtype):
    return _grouped_rms_norm(hidden, weight, token_tags, eps, out_dtype)


def _grouped_rms_norm_heads(hidden, weight, token_tags, eps, out_dtype):
    return _grouped_rms_norm(hidden, weight, token_tags, eps, out_dtype)


_GROUPED_RMS_NORM_ENTRIES = {
    (True, True): _rms_norm_rows,
    (True, False): _grouped_rms_norm_rows,
    (False, True): _rms_norm_heads,
    (False, False): _grouped_rms_norm_heads,
}
_COMPILED_GROUPED_RMS_NORM = {}


def _swiglu7(hidden):
    """Interleaved gated activation with the released asymmetric clamping."""
    value = hidden.float()
    gate = value[..., 0::2].clamp(max=7.0)
    up = value[..., 1::2].clamp(min=-7.0, max=7.0)
    return (gate * torch.sigmoid(1.702 * gate) * (up + 1)).to(hidden.dtype)


_COMPILED_SWIGLU7 = None


def swiglu7(hidden):
    """Fuse clipped pointwise forward/backward on CUDA, retaining FP32 arithmetic."""
    if not hidden.is_cuda:
        return _swiglu7(hidden)
    global _COMPILED_SWIGLU7
    if _COMPILED_SWIGLU7 is None:
        # AOT autograd recomputes cheap pointwise intermediates from the input
        # instead of retaining several full-width FP32 activation tensors.
        _COMPILED_SWIGLU7 = torch.compile(_swiglu7, dynamic=True, fullgraph=True)
    return _COMPILED_SWIGLU7(hidden)


class CoordinateFourierEmbedding(nn.Module):
    """Three-axis Fourier coordinates with a fixed, unregistered real-CPU frequency tensor."""

    def __init__(self, head_dim, temperature=10000.0):
        super().__init__()
        if head_dim < 8:
            raise ValueError("Coordinate Fourier embedding requires head_dim >= 8")
        count = head_dim // 8
        self.bands = 1.0 / (temperature ** (torch.arange(count, device="cpu").float() / count))

    def forward(self, coords):
        """Return sine/cosine half-widths for [t,h,w,T,H,W,refT,refH,refW]."""
        if coords.ndim != 2 or coords.shape[-1] != 9:
            raise ValueError("Coordinate Fourier embedding requires [tokens, 9] coordinates")
        coords = coords.float()
        sizes, references = coords[:, 3:6], coords[:, 6:9]
        singular = (sizes == 1) & (references == 1)
        denominator = torch.where(singular, torch.ones_like(sizes), sizes - 1)
        scales = torch.where(singular, torch.ones_like(sizes), (references - 1) / denominator)
        torch._assert_async(torch.isfinite(scales).all(), "Invalid coordinate interpolation scales")
        center = (sizes - 1) / 2
        center = torch.cat((torch.zeros_like(center[:, :1]), center[:, 1:]), dim=-1)
        phase = (coords[:, :3] - center).unsqueeze(-1) * scales.unsqueeze(-1)
        phase = phase * self.bands.to(device=coords.device, dtype=torch.float32)
        return phase.sin().flatten(1), phase.cos().flatten(1)


def _apply_coordinate_rotary(hidden, sine, cosine):
    """Rotate leading channels in FP32 using axis-concatenated rotate-half ordering."""
    width = 2 * cosine.shape[-1]
    if width > hidden.shape[-1]:
        raise ValueError("Coordinate rotary width exceeds the attention head")
    value, tail = hidden[..., :width], hidden[..., width:]
    first, second = value.chunk(2, dim=-1)
    sine = torch.cat((sine, sine), dim=-1).unsqueeze(-2)
    cosine = torch.cat((cosine, cosine), dim=-1).unsqueeze(-2)
    return torch.cat((value * cosine + torch.cat((-second, first), dim=-1) * sine, tail), dim=-1)


_COMPILED_COORDINATE_ROTARY = None


def apply_coordinate_rotary(hidden, sine, cosine):
    """Fuse coordinate rotation while retaining eager empty-row/CPU semantics."""
    if not hidden.is_cuda or hidden.shape[0] <= 1:
        return _apply_coordinate_rotary(hidden, sine, cosine)
    global _COMPILED_COORDINATE_ROTARY
    if _COMPILED_COORDINATE_ROTARY is None:
        _COMPILED_COORDINATE_ROTARY = torch.compile(
            _apply_coordinate_rotary, dynamic=True, fullgraph=True
        )
    return _COMPILED_COORDINATE_ROTARY(hidden, sine, cosine)
