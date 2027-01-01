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

"""CPU regression tests for the Thinker output processor contract."""

"""Sequence-parallel input contract before dispatch to the language stack."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from megatron.bridge.models.qwen.qwen3_omni.modeling.thinker import _VISUAL, ThinkerLanguageModel
from megatron.core import tensor_parallel
from megatron.core.models.hybrid.hybrid_model import HybridModel


class TestSequenceParallel(unittest.TestCase):
    def setUp(self):
        self.model = ThinkerLanguageModel.__new__(ThinkerLanguageModel)
        torch.nn.Module.__init__(self.model)
        self.model.config = SimpleNamespace(
            num_layers=6,
            hidden_size=4,
            context_parallel_size=1,
            sequence_parallel=True,
            recompute_granularity=None,
        )
        self.group = Mock()
        self.group.size.return_value = 2
        self.model.pg_collection = SimpleNamespace(tp=self.group)
        self.ids = torch.zeros((2, 6), dtype=torch.long)
        self.pos = torch.zeros((3, 2, 6), dtype=torch.long)
        self.inputs = torch.arange(48.0).view(6, 2, 4)

    def test_no_double_scatter(self):
        with self.assertRaisesRegex(ValueError, "CP-local"):
            self.model(self.ids, self.pos, decoder_input=self.inputs[:3])

    def test_sequence_divisibility(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            self.model(self.ids[:, :-1], self.pos[:, :, :-1], decoder_input=self.inputs[:-1])

    def test_batch_major_rows_and_empty_shard(self):
        def scatter(value, group):
            return value.chunk(group.size(), dim=0)[group.rank()]

        def capture(*args, **kwargs):
            indices, features = _VISUAL.get()
            return kwargs["decoder_input"], indices, features[0]

        with (
            patch.object(HybridModel, "forward", capture),
            patch.object(tensor_parallel, "scatter_to_sequence_parallel_region", scatter),
            patch.object(
                tensor_parallel, "copy_to_tensor_model_parallel_region", lambda x, group: x
            ),
        ):
            for cols in ([0, 2, 4, 6, 9, 10], [0, 1, 8]):
                mask = torch.zeros_like(self.ids, dtype=torch.bool)
                mask.flatten()[cols] = True
                dense = self.inputs.transpose(0, 1)
                rows = dense[mask].requires_grad_()
                for rank in range(2):
                    self.group.rank.return_value = rank
                    x, indices, features = self.model(
                        self.ids,
                        self.pos,
                        decoder_input=self.inputs,
                        visual_pos_masks=mask,
                        deepstack_visual_embeds=(rows,),
                    )
                    local = mask.chunk(2, dim=1)[rank]
                    torch.testing.assert_close(x, self.inputs.chunk(2)[rank])
                    torch.testing.assert_close(indices, local.flatten().nonzero(as_tuple=True)[0])
                    torch.testing.assert_close(features, dense.chunk(2, dim=1)[rank][local])
                    features.sum().backward()
                torch.testing.assert_close(rows.grad, torch.ones_like(rows))
