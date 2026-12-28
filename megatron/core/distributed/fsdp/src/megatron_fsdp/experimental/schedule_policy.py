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

"""Scheduling configuration for the minimal Megatron-FSDP path."""

import enum
from dataclasses import dataclass


class PartialGradPrefetch(enum.Enum):
    """Which reduce-scatter inputs are allocated ahead of the reduction that needs them."""

    FUSED_ONLY = enum.auto()
    ALL = enum.auto()


@dataclass(frozen=True)
class SchedulePolicy:
    """Control prefetching and execution scheduling for one FSDP module.

    Attributes:
        forward_prefetch_size: Forward prefetch budget in parameter elements.
            None prefetches one successor; 0 disables prefetching.
        backward_prefetch_size: Backward prefetch budget in parameter elements.
            None prefetches one successor; 0 disables prefetching.
        register_hooks: Register automatic forward/backward execution hooks.
            Disable when an external scheduler drives the FSDP lifecycle explicitly.
            The state-dict safety hook remains registered independently.
        unshard_all_planes_in_backward: Whether backward unshards and prefetches of this
            module gather MXFP8 rowwise planes along with columnwise ones. Enable it when
            activations recomputed in backward use this module's MXFP8 weights without
            re-entering this module's forward hooks, e.g. a checkpointed submodule.
            Otherwise, backward unshards gather only columnwise planes, and the
            recomputation fails in Transformer Engine.
        prefetch_partial_grads: Which of this module's reduce-scatter inputs the previous
            reduction allocates before queuing its own, so this module doesn't wait for that
            reduce-scatter. Fused weight-gradient inputs always are, because backward writes
            into them; a module whose inputs weren't allocated by then allocates them before
            backward. With ALL, the non-fused inputs are too, which costs their memory from
            the previous reduction until this module's. With FUSED_ONLY, they are allocated
            when packing.
        partial_grad_prefetch_window: Number of upcoming reductions whose reduce-scatter inputs
            are allocated before queuing this module's reduction. Defaults to 1. Larger values
            overlap more in-flight reduce-scatters at the cost of holding more input buffers.
    """

    forward_prefetch_size: int | None = None
    backward_prefetch_size: int | None = None
    register_hooks: bool = True
    unshard_all_planes_in_backward: bool = False
    prefetch_partial_grads: PartialGradPrefetch = PartialGradPrefetch.FUSED_ONLY
    partial_grad_prefetch_window: int = 1

    def __post_init__(self) -> None:
        """Validate prefetch settings."""
        if self.forward_prefetch_size is not None and self.forward_prefetch_size < 0:
            raise ValueError(
                "forward_prefetch_size must be non-negative, " f"got {self.forward_prefetch_size}."
            )
        if self.backward_prefetch_size is not None and self.backward_prefetch_size < 0:
            raise ValueError(
                "backward_prefetch_size must be non-negative, "
                f"got {self.backward_prefetch_size}."
            )
        if self.partial_grad_prefetch_window < 1:
            raise ValueError(
                "partial_grad_prefetch_window must be at least 1, "
                f"got {self.partial_grad_prefetch_window}."
            )
