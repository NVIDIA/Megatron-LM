# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DiT spec composition against independent closed-form diagonal operators."""

import unittest

import torch
from torch import nn

from megatron.core.models.dit.transformer_layer import (
    DiTTransformerLayer,
    DiTTransformerLayerSubmodules,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig


class _Scale(nn.Module):
    """A non-H3 normalization substitute with a known multiplier."""

    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, hidden):
        return hidden * self.factor


class _DiagonalBranch(nn.Module):
    """Use a diagonal operator for either replaceable residual branch."""

    def __init__(self, config, factor, pg_collection=None, layer_number=1):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(1, config.hidden_size + 1) * factor)

    def forward(self, hidden, *attention_metadata):
        return hidden * self.weight


class _Conditioning(nn.Module):
    """Independent conditioning rows, with a replaceable attention gate scale."""

    def __init__(self, config, gate_scale, pg_collection=None):
        super().__init__()
        self.weight = nn.Parameter(torch.full((config.hidden_size,), 0.6))
        self.gate_scale = gate_scale

    def forward(self, conditioning):
        zeros = torch.zeros_like(conditioning)
        ones = torch.ones_like(conditioning)
        gate = (self.weight * self.gate_scale).expand_as(conditioning)
        return conditioning, zeros, gate, zeros, conditioning, ones


def build_diagonal_layer(modulation=None):
    """Build an actual generic layer with no H3 components or configuration."""
    spec = ModuleSpec(
        module=DiTTransformerLayer,
        submodules=DiTTransformerLayerSubmodules(
            norm1=ModuleSpec(_Scale, params={"factor": 2}),
            attention=ModuleSpec(_DiagonalBranch, params={"factor": 0.1}),
            norm2=ModuleSpec(_Scale, params={"factor": 3}),
            mlp=ModuleSpec(_DiagonalBranch, params={"factor": -0.05}),
            modulation=modulation,
        ),
    )
    config = TransformerConfig(
        num_layers=1, hidden_size=4, num_attention_heads=1, use_cpu_initialization=True
    )
    return build_module(spec, config=config)


def _check_output_and_gradients(actual, expected, pairs):
    """Compare a scalar projection's gradients through every independent input."""
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    upstream = torch.arange(1, actual.numel() + 1).view_as(actual) / actual.numel()
    (actual * upstream).sum().backward()
    (expected * upstream).sum().backward()
    for left, right in pairs:
        assert left.grad is not None
        assert right.grad is not None
        torch.testing.assert_close(left.grad, right.grad, atol=1e-6, rtol=1e-5)


class TestDiTTransformerLayer(unittest.TestCase):
    """Exercise replacement specs numerically, independent of the H3 factory."""

    def test_unmodulated_layer_matches_closed_form_and_gradients(self):
        layer = build_diagonal_layer()
        hidden = (torch.arange(12).view(3, 4) / 10).requires_grad_()
        reference = hidden.detach().clone().requires_grad_()
        weights = [p.detach().clone().requires_grad_() for p in layer.parameters()]
        attention, mlp = weights
        expected = reference * (1 + 2 * attention) * (1 + 3 * mlp)
        actual = layer(hidden, torch.tensor([0, 3], dtype=torch.int32), 3)
        _check_output_and_gradients(
            actual, expected, [(hidden, reference), *zip(layer.parameters(), weights)]
        )

    def test_replacing_modulation_changes_outputs_and_preserves_gradient_oracle(self):
        results = []
        for gate_scale in (0.0, 0.75):
            with self.subTest(gate_scale=gate_scale):
                layer = build_diagonal_layer(
                    ModuleSpec(_Conditioning, params={"gate_scale": gate_scale})
                )
                hidden = (torch.arange(12).view(3, 4) / 10).requires_grad_()
                conditioning = (torch.arange(12).view(3, 4) / 20 - 0.2).requires_grad_()
                reference = hidden.detach().clone().requires_grad_()
                reference_condition = conditioning.detach().clone().requires_grad_()
                weights = [p.detach().clone().requires_grad_() for p in layer.parameters()]
                attention, mlp, gate = weights
                indices = torch.tensor([2, 0, 2])
                selected = reference_condition[indices]
                # Closed form for these diagonal operators; no production helper calls.
                expected = (
                    reference + gate_scale * gate * attention * (2 * reference + selected)
                ) * (1 + 3 * mlp * (1 + selected))
                actual = layer(
                    hidden,
                    torch.tensor([0, 3], dtype=torch.int32),
                    3,
                    conditioning=conditioning,
                    condition_indices=indices,
                )
                _check_output_and_gradients(
                    actual,
                    expected,
                    [
                        (hidden, reference),
                        (conditioning, reference_condition),
                        *zip(layer.parameters(), weights),
                    ],
                )
                results.append(actual.detach())
        self.assertFalse(torch.allclose(*results))
