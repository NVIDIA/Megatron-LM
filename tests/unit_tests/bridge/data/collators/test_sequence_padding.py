# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

import torch

from megatron.bridge.data.collators.sequence import prepare_sequence_batch


def test_padded_causal_mask_blocks_new_keys_for_original_queries():
    mask = torch.ones(1, 1, 2, 2, dtype=torch.bool).triu(1)
    batch = {"tokens": torch.tensor([[1, 2]]), "attention_mask": mask}

    prepare_sequence_batch(batch, sequence_length=4, pad_to_max_length=True)

    padded = batch["attention_mask"]
    assert padded.shape == (1, 1, 4, 4)
    assert torch.equal(padded[..., :2, :2], mask)
    assert padded[..., :2, 2:].all()


def test_padded_2d_mask_marks_new_tokens_invalid():
    batch = {"tokens": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.bool)}

    prepare_sequence_batch(batch, sequence_length=4, pad_to_max_length=True)

    assert batch["attention_mask"].tolist() == [[True, True, False, False]]
