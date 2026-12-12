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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/common/te_layers.py
# Source license: Apache-2.0.
# LinearForLastLayer ported from:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/ae0a1b026f52517c55cf19416510f7f895a24c0c/src/megatron/bridge/models/common/heads.py
# Source license: Apache-2.0; Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Shared projection heads and Transformer Engine layer extensions."""

from collections.abc import Callable

import torch
from torch import nn

from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import TENorm, TERowParallelLinear
from megatron.core.transformer import TransformerConfig


class TERowParallelLinearLayerNorm(TERowParallelLinear):
    """Row-parallel linear with an additional Post-LayerNorm on the output.

    Used by models that attach a Post-LN module to row-parallel projection
    outputs, such as Gemma3 and EXAONE 4.0.
    """

    def __init__(self, input_size: int, output_size: int, *, config: TransformerConfig, **kwargs):
        super().__init__(input_size, output_size, config=config, **kwargs)
        self.post_layernorm = TENorm(config, output_size, eps=config.layernorm_epsilon)

    def forward(self, x):
        """Forward with additional Post-LN on output."""
        output, bias = super().forward(x)
        if bias is not None:
            raise ValueError(
                "TERowParallelLinearLayerNorm assumes add_bias_linear=False. "
                "Post-LN before deferred bias addition is incorrect when bias is present."
            )
        return self.post_layernorm(output), bias


class LinearForLastLayer(nn.Linear):
    """Replicated projection head compatible with Megatron output-layer calls."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        sequence_parallel: bool,
        bias: bool = False,
        dropout: float = 0.0,
        *,
        output_in_fp32: bool = True,
        tp_group: torch.distributed.ProcessGroup | None = None,
        init_method: Callable[[torch.Tensor], torch.Tensor | None] | None = None,
        perform_initialization: bool = True,
    ) -> None:
        """Initialize a replicated final projection.

        Args:
            input_size: Hidden dimension of the transformer output.
            output_size: Output dimension of the projection head.
            sequence_parallel: Whether to gather sequence-parallel activations.
            bias: Whether to add a trainable bias.
            dropout: Dropout probability applied before the projection.
            output_in_fp32: Whether to cast the projection output to FP32.
            tp_group: Tensor-parallel process group used for sequence gathering.
            init_method: Optional weight initializer for fresh-model construction.
            perform_initialization: Whether to initialize the head parameters.
        """
        self._init_method = init_method
        self.perform_initialization = perform_initialization
        self.sequence_parallel = sequence_parallel
        super().__init__(in_features=input_size, out_features=output_size, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.output_in_fp32 = output_in_fp32
        self.tp_group = tp_group
        self.gather_output = True

    def _set_sequence_parallel_attributes(self) -> None:
        if self.sequence_parallel:
            setattr(self.weight, "sequence_parallel", True)
            if self.bias is not None:
                setattr(self.bias, "sequence_parallel", True)

    def _apply(self, fn, recurse=True):
        # Meta materialization replaces Parameters, including when loading weights
        # without resetting them. Keep the gradient reduction flags on replacements.
        result = super()._apply(fn, recurse=recurse)
        self._set_sequence_parallel_attributes()
        return result

    def reset_parameters(self) -> None:
        """Apply the configured initializer, including after meta-device materialization."""
        self._set_sequence_parallel_attributes()
        if not getattr(self, "perform_initialization", True):
            return
        init_method = getattr(self, "_init_method", None)
        if init_method is None:
            super().reset_parameters()
        else:
            init_method(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    def forward(
        self,
        input_: torch.Tensor,
        weight: torch.Tensor | None = None,
        runtime_gather_output: bool | None = None,
        output_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, None]:
        """Return Megatron-style ``(output, bias)`` with an optional output cast.

        An explicit output_dtype overrides output_in_fp32. The projection itself
        uses the parameter dtype; this head does not implement mixed-dtype GEMM.
        """
        del weight, runtime_gather_output
        logits = super().forward(self.dropout(input_))
        if output_dtype is not None:
            logits = logits.to(output_dtype)
        elif self.output_in_fp32:
            logits = logits.float()
        if self.sequence_parallel:
            logits = tensor_parallel.gather_from_sequence_parallel_region(
                logits, tensor_parallel_output_grad=False, group=self.tp_group
            )
        return logits, None
