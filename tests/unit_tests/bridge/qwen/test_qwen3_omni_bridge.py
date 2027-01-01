# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test Thinker layer numbering, expert indices and scope without model weights."""

import unittest
from types import SimpleNamespace

from megatron.bridge.models.qwen.qwen3_omni.qwen3_omni_bridge import thinker_registry
from megatron.bridge.models.qwen.qwen3_omni.qwen3_omni_config import Qwen3OmniConfig


class TestThinkerBridge(unittest.TestCase):
    def setUp(self):
        self.registry = thinker_registry(3)

    def check_mapping(self, source, expected):
        entry = self.registry.hf_to_megatron_lookup(source)
        self.assertIsNotNone(entry, source)
        self.assertEqual(entry.megatron_param, expected)
        inverse = self.registry.megatron_to_hf_lookup(expected).hf_param
        if isinstance(inverse, dict):
            self.assertIn(source, inverse.values())
        else:
            self.assertEqual(source, inverse)

    def test_vision_inherits_attention_backend(self):
        from megatron.bridge.models.qwen.qwen3_omni.modeling.model import _vision_config
        from megatron.core.transformer.enums import AttnBackend
        from megatron.core.transformer.transformer_config import TransformerConfig

        decoder = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            attention_backend=AttnBackend.flash,
            flash_attention_version=2,
        )
        hf = SimpleNamespace(
            depth=1,
            hidden_size=32,
            num_heads=2,
            intermediate_size=64,
            patch_size=16,
            temporal_patch_size=2,
            in_channels=3,
            spatial_merge_size=2,
            num_position_embeddings=64,
            out_hidden_size=64,
        )
        vision = _vision_config(hf, decoder)
        self.assertEqual(vision.attention_backend, AttnBackend.flash)
        self.assertEqual(vision.flash_attention_version, 2)
        self.assertEqual(vision.hidden_size, 32)
        self.assertEqual(decoder.hidden_size, 64)

    def test_alternating_blocks(self):
        for block in range(3):
            source = f"thinker.model.layers.{block}."
            attention = f"decoder.layers.{2 * block}."
            experts = f"decoder.layers.{2 * block + 1}."
            for projection in "qkv":
                self.check_mapping(
                    source + f"self_attn.{projection}_proj.weight",
                    attention + "self_attention.linear_qkv.weight",
                )
            self.check_mapping(source + "mlp.gate.weight", experts + "mlp.router.weight")
            self.assertIsNone(self.registry.megatron_to_hf_lookup(attention + "mlp.router.weight"))
            self.assertIsNone(
                self.registry.megatron_to_hf_lookup(experts + "self_attention.linear_qkv.weight")
            )

    def test_expert_projection_pair(self):
        for expert in (0, 17, 127):
            for projection in ("gate", "up"):
                self.check_mapping(
                    f"thinker.model.layers.2.mlp.experts.{expert}.{projection}_proj.weight",
                    f"decoder.layers.5.mlp.experts.linear_fc1.weight{expert}",
                )

    def test_excludes_generation_and_unmapped_layers(self):
        for name in ("talker.model.norm.weight", "code2wav.decoder.weight"):
            self.assertIsNone(self.registry.hf_to_megatron_lookup(name))
        self.assertIsNone(
            self.registry.megatron_to_hf_lookup("decoder.layers.6.self_attention.linear_qkv.weight")
        )
        with self.assertRaises(ValueError):
            thinker_registry(0)

    def test_unsupported_sparse_layout(self):
        for sparse_step, dense, normalize in ((2, [], True), (1, [0], True), (1, [], False)):
            text = SimpleNamespace(
                decoder_sparse_step=sparse_step, mlp_only_layers=dense, norm_topk_prob=normalize
            )
            with self.assertRaises(ValueError):
                Qwen3OmniConfig.from_thinker(SimpleNamespace(text_config=text))
