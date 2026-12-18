# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/cce825743d2c6f0ae46ea9cf3dce1811d90e4d6d/src/megatron/bridge/models/ernie/__init__.py
# Source license: Apache-2.0.

"""ERNIE 5.5 model conversion."""

from megatron.bridge.models.ernie.ernie55_bridge import Ernie55Bridge
from megatron.bridge.models.ernie.ernie55_builder import Ernie55ModelBuilder
from megatron.bridge.models.ernie.ernie55_config import Ernie55ModelConfig, Ernie55TransformerConfig
from megatron.bridge.models.ernie.modeling_ernie55.configuration_ernie55 import Ernie55Config

__all__ = [
    "Ernie55Bridge",
    "Ernie55Config",
    "Ernie55ModelBuilder",
    "Ernie55ModelConfig",
    "Ernie55TransformerConfig",
]
