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

"""Amazon Ergo 1.0 (``ErgoForCausalLM``) on a Megatron-Core HybridModel."""

from megatron.bridge.models.ergo.ergo_builder import ErgoModelBuilder
from megatron.bridge.models.ergo.ergo_config import ErgoModelConfig, ErgoTransformerConfig


def __getattr__(name: str) -> type:
    # The bridge needs transformers' Ergo; the config, builder and modules do not.
    if name == "ErgoBridge":
        from megatron.bridge.models.ergo.ergo_bridge import ErgoBridge

        return ErgoBridge
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ErgoBridge stays out of __all__ so that a star import works below the transformers gate.
__all__ = ["ErgoModelBuilder", "ErgoModelConfig", "ErgoTransformerConfig"]
