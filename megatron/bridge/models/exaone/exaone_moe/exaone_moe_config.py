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

from megatron.bridge.models.common.gpt.model_config import BridgeGPTModelConfig
from megatron.bridge.models.common.transformer_config import TransformerConfig

# The context-parallel communication types under which Transformer Engine runs sliding-window
# attention. It rejects the others, including ``p2p`` (Megatron Core's default) and ``a2a+p2p``.
SLIDING_WINDOW_CP_COMM_TYPES = ("all_gather", "a2a")


@dataclass
class ExaoneMoeTransformerConfig(TransformerConfig):
    """K-EXAONE decoder fields not represented by MCore's base config."""

    layer_types: list[str] | None = None
    """Attention type of each decoder layer of the whole model, in order: `"sliding_attention"` or
    `"full_attention"`. Sliding-window layers apply RoPE; full-attention layers use no position
    embedding."""

    sliding_windows: list[int] | None = None
    """Attention window, in tokens, of each decoder layer of the whole model, in order. A window
    `w > 0` lets each token attend to itself and the `w - 1` tokens before it; `0` means full
    attention."""

    mtp_layer_types: list[str] | None = None
    """Attention type of each physical MTP layer, as in `layer_types`. Entry `i` describes MTP
    layer `i`; MTP layers are numbered from zero, separately from the decoder layers. Conversion
    supports at most one physical MTP layer, which `mtp_use_repeated_layer` repeats over the
    `mtp_num_layers` speculative steps."""

    mtp_sliding_windows: list[int] | None = None
    """Attention window of each physical MTP layer, as in `sliding_windows`; `0` means full
    attention."""

    swiglu_limits: list[float] | None = None
    """SwiGLU clamp of each decoder layer of the whole model, in order. A limit `L > 0` clamps the
    gate projection to at most `L` and the up projection to `[-L, L]` before computing
    `silu(gate) * up`; `0` means no clamp. MTP layers are not clamped."""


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
        """Check the per-layer settings against parallelism and the activation, then finalize.

        Transformer Engine runs sliding-window attention under context parallelism only with the
        ``all_gather`` and ``a2a`` communication types. With any other, including ``p2p`` (Megatron
        Core's default), a sliding-window layer's first forward raises. Its activation modules
        cannot clamp. Megatron Core rejects ``use_te_activation_func`` with a model-wide SwiGLU
        clamp, but K-EXAONE's clamps are set per layer, after that check.

        Raises:
            ValueError: If a sliding-window layer would run with dynamic context parallelism or
                with context parallelism over another communication type, or if a layer with a
                SwiGLU clamp would use Transformer Engine's activation.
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
        if transformer.use_te_activation_func and any(
            limit > 0.0 for limit in transformer.swiglu_limits or []
        ):
            raise ValueError(
                "K-EXAONE's SwiGLU clamps need use_te_activation_func=False: Transformer Engine's "
                "activation modules cannot clamp."
            )
        super().finalize()


__all__ = ["SLIDING_WINDOW_CP_COMM_TYPES", "ExaoneMoeModelConfig", "ExaoneMoeTransformerConfig"]
