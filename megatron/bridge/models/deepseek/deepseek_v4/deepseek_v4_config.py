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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/deepseek/deepseek_v4_config.py
# and https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/deepseek/deepseek_v4_hybrid_provider.py
# Source license: Apache-2.0.

"""Builder-backed model config for DeepSeek-V4 expressed as a Megatron-Core ``HybridModel``."""

from dataclasses import dataclass
from typing import Any

from megatron.bridge.models.common.hybrid.model_config import BridgeHybridMLAModelConfig
from megatron.core.models.hybrid.hybrid_layer_allocation import HybridLayerPattern, Symbols
from megatron.core.transformer.enums import LayerType
from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout


def validate_deepseek_v4_pipeline_segments(config: Any) -> None:
    """Require one ``|`` segment per PP/VP stage, matching any explicit layout.

    MCore picks segment ``vp_stage * PP + pp_rank`` and only checks that the segment count is
    divisible by PP, so segments left over from an earlier topology can build only part of the
    decoder without an error: a PP4 pattern used at PP1 builds only its first segment. A pattern
    without ``|`` keeps MCore's even split by PP. When VP is unset, an explicit layout supplies it,
    as MCore's finalization infers it from the layout. The check does not change ``config``.

    Args:
        config: DeepSeek-V4 model config.

    Raises:
        ValueError: If the segments do not match PP x VP, or the layout places a different number of
            decoder layers on a stage than the matching segment holds.
    """
    main_pattern = (config.hybrid_layer_pattern or "").partition(Symbols.MTP_SEPARATOR)[0]
    segments = main_pattern.split(Symbols.PIPE)
    if len(segments) == 1:
        return

    pp_size = config.pipeline_model_parallel_size or 1
    # Before finalization the layout is still the string or list that MCore parses.
    layout = config.pipeline_model_parallel_layout
    if isinstance(layout, str):
        layout = PipelineParallelLayerLayout.from_str(
            layout=layout, pipeline_model_parallel_size=pp_size
        )
    elif layout is not None and not isinstance(layout, PipelineParallelLayerLayout):
        layout = PipelineParallelLayerLayout(layout=layout, pipeline_model_parallel_size=pp_size)

    vp_size = config.virtual_pipeline_model_parallel_size
    if vp_size is None:
        vp_size = layout.virtual_pipeline_model_parallel_size if layout is not None else 1
    if len(segments) != pp_size * vp_size:
        raise ValueError(
            f"DSv4 hybrid_layer_pattern has {len(segments)} pipeline segments, but "
            f"pipeline_model_parallel_size={pp_size} and virtual_pipeline_model_parallel_size="
            f"{vp_size} need {pp_size * vp_size}. Call "
            "set_deepseek_v4_pipeline_model_parallel_layout() after changing PP or VP, or supply "
            "a hybrid_layer_pattern with one '|' segment per stage."
        )

    if layout is None:
        return
    decoder_counts = [
        layout.layout[pp_rank][vp_rank].count(LayerType.decoder)
        for vp_rank in range(layout.virtual_pipeline_model_parallel_size)
        for pp_rank in range(layout.pipeline_model_parallel_size)
    ]
    segment_lengths = [HybridLayerPattern.parse(segment).num_layers() for segment in segments]
    if decoder_counts != segment_lengths:
        raise ValueError(
            f"pipeline_model_parallel_layout places {decoder_counts} decoder layers per stage, but the "
            f"DSv4 hybrid_layer_pattern segments hold {segment_lengths} layers. Supply both from "
            "set_deepseek_v4_pipeline_model_parallel_layout()."
        )


@dataclass(kw_only=True)
class DeepSeekV4ModelConfig(BridgeHybridMLAModelConfig):
    """DeepSeek-V4 config built as a Megatron Core ``HybridModel``.

    Each logical DeepSeek-V4 block is an attention-only Hybrid layer (``W``, ``C`` or ``H``)
    followed by a MoE-only layer (``E``), and each MTP depth appends ``WE``. It uses Hybrid
    construction and finalization with an MLA transformer config, and rejects native pipeline
    segments that do not match the topology.
    """

    def validate(self) -> None:
        """Check the Hybrid settings and that the native pipeline segments match PP x VPP."""
        super().validate()
        validate_deepseek_v4_pipeline_segments(self)


__all__ = ["DeepSeekV4ModelConfig", "validate_deepseek_v4_pipeline_segments"]
