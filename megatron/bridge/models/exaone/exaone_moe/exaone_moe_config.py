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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/exaone/exaone_moe/exaone_moe_config.py
# Source license: Apache-2.0.

"""Builder-backed model config for K-EXAONE MoE models.

The per-layer attention, SwiGLU limit and MTP fields live on the nested
transformer config because ``ExaoneMoeDecoderLayer`` reads them from the
``TransformerConfig`` it is built with. Megatron-LM's GPT builder constructs
the model.
"""

from dataclasses import dataclass
from typing import ClassVar

from megatron.bridge.models.gpt.model_config import BridgeGPTModelConfig
from megatron.bridge.models.transformer_config import TransformerConfig

# The context-parallel communication types under which Transformer Engine runs sliding-window
# attention. It rejects the others, including ``p2p`` (Megatron Core's default) and ``a2a+p2p``.
SLIDING_WINDOW_CP_COMM_TYPES = ("all_gather", "a2a")


@dataclass
class ExaoneMoeTransformerConfig(TransformerConfig):
    """K-EXAONE decoder fields not represented by MCore's base config."""

    layer_types: list[str] | None = None
    sliding_windows: list[int] | None = None
    mtp_layer_types: list[str] | None = None
    mtp_sliding_windows: list[int] | None = None
    swiglu_limits: list[float] | None = None


def _sliding_window_layer_numbers(config: ExaoneMoeTransformerConfig) -> list[int]:
    """One-based attention layer numbers of the sliding-window decoder and MTP layers.

    MTP layers number their attention from one, independently of the decoder.
    """
    decoder = [index + 1 for index, window in enumerate(config.sliding_windows or []) if window]
    mtp = [index + 1 for index, window in enumerate(config.mtp_sliding_windows or []) if window]
    return decoder + mtp


@dataclass(kw_only=True)
class ExaoneMoeModelConfig(BridgeGPTModelConfig):
    """Builder config for K-EXAONE MoE models (236B-A23B, 2.0 750B-A37B)."""

    transformer_config_class: ClassVar[type[TransformerConfig]] = ExaoneMoeTransformerConfig

    def finalize(self) -> None:
        """Check context parallelism against the sliding-window layers, then finalize.

        Transformer Engine runs sliding-window attention under context parallelism only with the
        ``all_gather`` and ``a2a`` communication types. With any other, including ``p2p`` (Megatron
        Core's default), a sliding-window layer's first forward raises.

        Raises:
            ValueError: If a sliding-window layer would run with dynamic context parallelism, or
                with context parallelism over another communication type.
        """
        transformer = self.transformer
        sliding_layer_numbers = _sliding_window_layer_numbers(transformer)
        if sliding_layer_numbers and transformer.dynamic_context_parallel:
            raise ValueError(
                "K-EXAONE's sliding-window layers do not support dynamic context parallelism."
            )
        if sliding_layer_numbers and transformer.context_parallel_size > 1:
            cp_comm_type = transformer.cp_comm_type
            if isinstance(cp_comm_type, list):
                # Megatron Core reads a layer's entry by its attention layer number; it checks the
                # list's length itself.
                comm_types = {
                    cp_comm_type[number - 1]
                    for number in sliding_layer_numbers
                    if number <= len(cp_comm_type)
                }
            else:
                comm_types = {cp_comm_type}
            unsupported = comm_types - set(SLIDING_WINDOW_CP_COMM_TYPES)
            if unsupported:
                found = sorted("None (p2p)" if comm is None else comm for comm in unsupported)
                raise ValueError(
                    "Context parallelism keeps K-EXAONE's sliding windows only with cp_comm_type "
                    f"{' or '.join(SLIDING_WINDOW_CP_COMM_TYPES)} on every sliding-window layer, "
                    f"found {found}."
                )
        super().finalize()


__all__ = ["SLIDING_WINDOW_CP_COMM_TYPES", "ExaoneMoeModelConfig", "ExaoneMoeTransformerConfig"]
