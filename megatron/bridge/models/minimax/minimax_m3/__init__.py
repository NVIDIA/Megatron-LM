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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/minimax_m3/__init__.py
# Source license: Apache-2.0.

from megatron.bridge.models.minimax.minimax_m3.minimax_m3_bridge import MiniMaxM3Bridge
from megatron.bridge.models.minimax.minimax_m3.minimax_m3_builder import (
    MiniMaxM3ModelBuilder,
    MiniMaxM3VLModelBuilder,
)
from megatron.bridge.models.minimax.minimax_m3.minimax_m3_config import (
    MiniMaxM3ModelConfig,
    MiniMaxM3VLModelConfig,
    MiniMaxM3VLTransformerConfig,
)
from megatron.bridge.models.minimax.minimax_m3.modeling import MiniMaxM3VLModel

__all__ = [
    "MiniMaxM3Bridge",
    "MiniMaxM3ModelBuilder",
    "MiniMaxM3ModelConfig",
    "MiniMaxM3VLModel",
    "MiniMaxM3VLModelBuilder",
    "MiniMaxM3VLModelConfig",
    "MiniMaxM3VLTransformerConfig",
]
