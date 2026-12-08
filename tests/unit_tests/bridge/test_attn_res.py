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

"""Block bookkeeping for Block Attention Residuals."""

import pytest

from megatron.bridge.utils.attn_res import bank_num_rows, num_attn_res_blocks_before


def test_bank_num_rows_counts_the_snapshots_before_a_layer():
    assert [bank_num_rows(layer_idx, 12) for layer_idx in (1, 12, 13, 24, 25)] == [1, 1, 2, 2, 3]


def test_bank_num_rows_rejects_a_layer_before_the_first_snapshot():
    with pytest.raises(ValueError, match="positive"):
        bank_num_rows(0, 12)


def test_num_attn_res_blocks_before_starts_at_zero():
    counts = [num_attn_res_blocks_before(block_index, 2) for block_index in range(6)]
    assert counts == [0, 1, 1, 2, 2, 3]
