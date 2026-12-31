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

"""Ergo rotary embedding with interleaved FP64 angles."""

import torch
from torch import Tensor

from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding


class ErgoRotaryEmbedding(RotaryEmbedding):
    """Interleaved FP64-angle ``RotaryEmbedding``, as in transformers' ``ErgoRotaryEmbedding``.

    ``inv_freq`` is always built on the CPU, as transformers builds it, then moved: a CUDA-built
    ``inv_freq`` can differ in the last bit. Transformer Engine's fused RoPE casts the angles to
    FP32, so Ergo refuses ``apply_rope_fusion``.
    """

    def __init__(
        self,
        kv_channels: int,
        rotary_percent: float = 1.0,
        rotary_interleaved: bool = True,
        seq_len_interpolation_factor: float | None = None,
        rotary_base: int | float = 10000,
        rope_scaling: bool = False,
        rope_scaling_factor: float = 8.0,
        use_cpu_initialization: bool = False,
        cp_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        super().__init__(
            kv_channels=kv_channels,
            rotary_percent=rotary_percent,
            rotary_interleaved=rotary_interleaved,
            seq_len_interpolation_factor=seq_len_interpolation_factor,
            rotary_base=rotary_base,
            rope_scaling=rope_scaling,
            rope_scaling_factor=rope_scaling_factor,
            use_cpu_initialization=True,
            cp_group=cp_group,
        )
        if not use_cpu_initialization:
            self.inv_freq = self.inv_freq.to(torch.cuda.current_device())

    def get_freqs_non_repeated(self, max_seq_len: int, offset: int = 0) -> Tensor:
        """FP64 angles ``[max_seq_len, dim / 2]`` for positions starting at ``offset``."""
        seq = torch.arange(max_seq_len, device=self.inv_freq.device, dtype=torch.float64) + offset
        if self.seq_len_interpolation_factor is not None:
            seq *= 1 / self.seq_len_interpolation_factor
        return torch.outer(seq, self.inv_freq.to(torch.float64))
