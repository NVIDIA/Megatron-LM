# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DiT stack registration and construction against an ordinary ModuleList."""

import unittest

import torch
from torch import nn

from megatron.core.models.dit.transformer_block import DiTTransformerBlock
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig


class _AffineLayer(nn.Module):
    """A small non-H3 layer with ordinary parameter initialization."""

    def __init__(self, config, pg_collection=None, layer_number=1) -> None:
        super().__init__()
        self.projection = nn.Linear(config.hidden_size, config.hidden_size)
        self.layer_number = layer_number

    def forward(self, hidden):
        return self.projection(hidden).tanh()


class TestDiTTransformerBlock(unittest.TestCase):
    """Protect checkpoint names and initialization order across stack extraction."""

    def test_stack_matches_module_list_names_rng_and_execution_order(self):
        config = TransformerConfig(
            num_layers=2, hidden_size=4, num_attention_heads=1, use_cpu_initialization=True
        )
        torch.manual_seed(314)
        reference = nn.ModuleList(
            [_AffineLayer(config, layer_number=index + 1) for index in range(2)]
        )
        expected_rng = torch.get_rng_state().clone()
        torch.manual_seed(314)
        block = DiTTransformerBlock(config, 2, ModuleSpec(_AffineLayer))

        torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
        self.assertEqual(
            list(block.state_dict()),
            [
                "0.projection.weight",
                "0.projection.bias",
                "1.projection.weight",
                "1.projection.bias",
            ],
        )
        for name, value in block.state_dict().items():
            torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)
        self.assertEqual([layer.layer_number for layer in block], [1, 2])
        self.assertIs(block[-1], block[1])
        self.assertIs(block[:1][0], block[0])

        hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10
        expected = reference[1](reference[0](hidden))
        torch.testing.assert_close(block(hidden), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
