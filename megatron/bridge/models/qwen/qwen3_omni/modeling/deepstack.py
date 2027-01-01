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

"""Sparse DeepStack injection into sequence-major hidden states."""

import torch


def add_deepstack_rows(
    hidden_states: torch.Tensor, indices: torch.Tensor, features: torch.Tensor
) -> torch.Tensor:
    """Add features at unique batch-major positions, including empty sequence shards."""
    batch_first = hidden_states.transpose(0, 1)
    flat = batch_first.flatten(0, 1)
    updated = flat.index_add(0, indices, features.to(dtype=hidden_states.dtype))
    return updated.view_as(batch_first).transpose(0, 1).contiguous()
