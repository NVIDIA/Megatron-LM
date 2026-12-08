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

"""MiniMax-M3 modeling: the vision-language model, its vision tower and the decoder block spec.

The public names of Megatron Bridge's ``modeling_minimax_m3_vl`` module stay importable from this
package.
"""

from megatron.bridge.models.minimax_m3.modeling_minimax_m3_vl.model import (
    MiniMaxM3LightningIndexerState,
    MiniMaxM3VisionModel,
    MiniMaxM3VLModel,
)

__all__ = ["MiniMaxM3LightningIndexerState", "MiniMaxM3VLModel", "MiniMaxM3VisionModel"]
