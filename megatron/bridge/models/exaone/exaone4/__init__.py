# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/exaone/exaone4/__init__.py
# Source license: Apache-2.0.

"""The EXAONE 4.0 Post-LayerNorm layer spec, which EXAONE 4.5's language model uses."""

from megatron.bridge.models.exaone.exaone4.exaone4_layer_spec import exaone4_layer_spec

__all__ = ["exaone4_layer_spec"]
