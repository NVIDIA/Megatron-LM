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

"""Experimental Megatron-FSDP implementation."""

from .checkpoint import load_checkpoint, save_checkpoint
from .context import FsdpContext, GradientFinalizationMode
from .dbuffer import DBuffer
from .fully_shard import Placements, fully_shard, fully_shard_context
from .optimizer import fully_shard_optimizer, init_optimizer_state
from .placement import ShardLayout
from .runtime_policy import PrefetchOrder, RuntimePolicy
from .schedule_policy import PartialGradPrefetch, SchedulePolicy
from .uneven_dtensor import uneven_dtensor_to_full_tensor

__all__ = [
    "DBuffer",
    "FsdpContext",
    "GradientFinalizationMode",
    "PartialGradPrefetch",
    "Placements",
    "PrefetchOrder",
    "RuntimePolicy",
    "SchedulePolicy",
    "ShardLayout",
    "fully_shard",
    "fully_shard_context",
    "fully_shard_optimizer",
    "init_optimizer_state",
    "load_checkpoint",
    "save_checkpoint",
    "uneven_dtensor_to_full_tensor",
]
