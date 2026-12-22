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

"""Shared runtime configuration for Megatron-FSDP contexts."""

import enum
from dataclasses import dataclass


class PrefetchOrder(enum.Enum):
    """How to choose the module order used for prefetching."""

    REGISTRATION = enum.auto()
    RECORDED = enum.auto()


@dataclass(frozen=True)
class RuntimePolicy:
    """Configure communication allocation, streams, and prefetch for an FSDP context."""

    use_symmetric_memory: bool = False
    """Allocate communication staging buffers from PyTorch's NCCL symmetric-memory pool."""

    overlap_allgather_reduction: bool = True
    """Use separate all-gather and reduction streams.

    Disable to reduce peak transient memory. See
    https://github.com/NVIDIA/Megatron-LM/issues/6471.
    """

    overlap_outer_communication: bool = False
    """Run DP-outer reduction on a separate stream, independently of all-gather overlap."""

    prefetch_order: PrefetchOrder = PrefetchOrder.RECORDED
    """Record execution until context.post_backward() and replay it, or use registration order.

    Schedules call post_backward() once after all microbatch backwards. The first,
    recorded iteration must be a training forward/backward pass. Later ones replay its
    hooks on every data-parallel rank, and may stop early or wrap past the end, as with
    a varying number of non-pipelined microbatches. Evaluation does not replay the trace.
    Discard the context if recording fails.

    The registration order assumes two things, and a model that breaks either must use
    RECORDED:

    - Forward calls modules in registration order. This model registers ``a`` before
      ``b`` but calls ``b`` first::

          def forward(self, x):
              return self.a(self.b(x))

    - A module's own parameters get their gradients after its children's. This model
      adds its bias after calling ``inner``, so backward reaches the bias first::

          def forward(self, x):
              return self.inner(x) + self.bias
    """

    autograd_completes_execution: bool = True
    """Complete the execution order after each autograd backward.

    Pipeline schedulers disable this and call context.post_backward()
    explicitly after the complete schedule. Deferred cleanup still runs per backward.
    """
