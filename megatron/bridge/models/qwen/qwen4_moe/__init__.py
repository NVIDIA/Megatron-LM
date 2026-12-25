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

"""Qwen4-MoE (Qwen4-35B-A3B) conversion, built on the Qwen4-Exp models."""

from megatron.bridge.models.qwen.qwen4_moe.qwen4_moe_bridge import (
    Qwen4MoeBridge,
    Qwen4MoeTextBridge,
)

__all__ = ["Qwen4MoeBridge", "Qwen4MoeTextBridge"]
