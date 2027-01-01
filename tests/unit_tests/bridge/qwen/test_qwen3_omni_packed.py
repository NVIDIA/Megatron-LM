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

"""Unit tests for sparse visual features and packed context parallelism."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from megatron.bridge.models.qwen.qwen3_omni.modeling import packed
from megatron.core.packed_seq_params import PackedSeqParams


class TestPackedInputs(unittest.TestCase):
    def setUp(self):
        self.group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
        self.tokens = torch.arange(8).view(1, 8)
        self.positions = torch.arange(24).view(3, 1, 8)
        self.inputs = torch.arange(16.0).view(1, 8, 2).requires_grad_()
        self.visual = torch.tensor([[0, 1, 0, 1, 0, 0, 1, 0]], dtype=torch.bool)
        self.features = torch.arange(6.0).view(3, 2).requires_grad_()
        cu = torch.tensor([0, 4, 8], dtype=torch.int32)
        self.meta = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)

    def shard(self, mask, features):
        return packed.partition(
            self.tokens, self.positions, self.inputs, mask, features, self.meta, self.group
        )

    def test_text_or_audio_only(self):
        stream = self.shard(None, None)
        self.assertIsNone(stream.visual_mask)
        self.assertIsNone(stream.features)
        torch.testing.assert_close(stream.inputs, self.inputs)

    def test_sparse_permutation_and_gradients(self):
        ids = torch.tensor([6, 7, 0, 1])
        with patch.object(packed, "get_packed_seq_cp_partition_indices", return_value=ids):
            stream = self.shard(self.visual, (self.features,))
        torch.testing.assert_close(stream.positions, self.positions[:, :, ids])
        torch.testing.assert_close(stream.tokens, self.tokens[:, ids])
        torch.testing.assert_close(stream.visual_mask, self.visual[:, ids])
        torch.testing.assert_close(stream.features[0], self.features[[2, 0]])
        (stream.inputs.sum() + stream.features[0].sum()).backward()
        torch.testing.assert_close(
            self.features.grad, torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
        )
        expected = torch.zeros_like(self.inputs)
        expected[:, ids] = 1
        torch.testing.assert_close(self.inputs.grad, expected)

    def test_no_visual_token_on_local_rank(self):
        ids = torch.tensor([0, 2, 4, 7])
        with patch.object(packed, "get_packed_seq_cp_partition_indices", return_value=ids):
            stream = self.shard(self.visual, (self.features,))
        self.assertEqual(stream.features[0].shape, (0, 2))
        stream.features[0].sum().backward()
        torch.testing.assert_close(self.features.grad, torch.zeros_like(self.features))

    def test_reject_misaligned_global_rows(self):
        for mask, rows in (
            (self.visual, None),
            (None, (self.features,)),
            (self.visual.int(), (self.features,)),
            (self.visual, (self.features[:2],)),
            (self.visual, (self.features[:, :1],)),
        ):
            with self.assertRaises(ValueError):
                self.shard(mask, rows)
