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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/kimi/kimi_k3_pipeline.py
# (bank_num_rows) and https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/inkling/modeling_inkling2/layers.py
# (num_attn_res_blocks_before).
# Source license: Apache-2.0.

"""Block bookkeeping for Block Attention Residuals (AttnRes), shared by the models that use them."""


def bank_num_rows(layer_idx: int, block_size: int) -> int:
    """Return the number of AttnRes snapshots present before ``layer_idx``."""
    if layer_idx <= 0:
        raise ValueError("layer_idx must be positive")
    return (layer_idx + block_size - 1) // block_size


def num_attn_res_blocks_before(block_index: int, block_size: int) -> int:
    """Return the number of completed AttnRes blocks that decoder block ``block_index`` reads."""
    return 0 if block_index == 0 else bank_num_rows(block_index, block_size)
