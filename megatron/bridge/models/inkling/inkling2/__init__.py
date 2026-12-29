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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/inkling/__init__.py
# Source license: Apache-2.0.

from transformers.utils.versions import require_version

require_version(
    "transformers>=5.23",
    "Inkling2 requires Transformers >=5.23 for its native configuration classes.",
)

from transformers.models.inkling2.configuration_inkling2 import Inkling2Config, Inkling2TextConfig

from megatron.bridge.models.inkling.inkling2.inkling2_bridge import (
    Inkling2Bridge,
    Inkling2LoopBridge,
)
from megatron.bridge.models.inkling.inkling2.inkling2_builder import Inkling2ModelBuilder
from megatron.bridge.models.inkling.inkling2.inkling2_config import (
    Inkling2ModelConfig,
    Inkling2TransformerConfig,
)
from megatron.bridge.models.inkling.inkling2.modeling.model import Inkling2Model

__all__ = [
    "Inkling2Bridge",
    "Inkling2LoopBridge",
    "Inkling2Config",
    "Inkling2Model",
    "Inkling2ModelBuilder",
    "Inkling2ModelConfig",
    "Inkling2TextConfig",
    "Inkling2TransformerConfig",
]
