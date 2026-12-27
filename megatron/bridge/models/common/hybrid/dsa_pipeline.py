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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/hybrid_mla_provider.py
# (the DSA pipeline-separator helpers).
# Source license: Apache-2.0.

"""Place DSA-safe pipeline separators in Hybrid MLA layer patterns."""

from typing import Any

from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.transformer.experimental_attention_variant.dsa import (
    is_dsa_skip_topk_layer,
    source_dsa_compute_layer,
)


def _validate_dsa_pipeline_segments(
    main_pattern: str, *, topk_freq: int, skip_topk_offset: int
) -> None:
    """Ensure shared DSA indexers never reference a previous pipeline stage."""
    layer_offset = 0
    for segment_idx, segment in enumerate(main_pattern.split(Symbols.PIPE)):
        if segment_idx > 0 and (not segment or segment[0] != Symbols.DS_ATTENTION):
            raise ValueError(
                "Hybrid MLA pipeline separators must be placed before DSA layers "
                "so attention and FFN physical layers stay together."
            )
        for local_idx, layer_type in enumerate(segment):
            layer_number = layer_offset + local_idx + 1
            if layer_type != Symbols.DS_ATTENTION or not is_dsa_skip_topk_layer(
                layer_number, skip_topk_offset, topk_freq
            ):
                continue
            source_layer = source_dsa_compute_layer(layer_number, skip_topk_offset, topk_freq)
            if source_layer <= layer_offset:
                raise ValueError(
                    "Hybrid MLA pipeline segments cannot split DSA IndexShare groups: "
                    f"layer {layer_number} reuses indexer output from layer {source_layer}, "
                    "which is on a previous pipeline stage."
                )
        layer_offset += len(segment)


def _add_dsa_pipeline_separators(
    pattern: str, *, num_pipeline_segments: int, topk_freq: int, skip_topk_offset: int
) -> str:
    """Add balanced pipeline separators before full-indexer DSA layers.

    ``num_pipeline_segments`` counts every model chunk: pipeline stages times
    virtual stages. Megatron-Core assigns segment ``vp_stage * pp_size + pp_rank``
    to each chunk.
    """
    main_pattern, separator, mtp_pattern = pattern.partition(Symbols.MTP_SEPARATOR)
    if Symbols.DS_ATTENTION not in main_pattern or num_pipeline_segments <= 1:
        return pattern

    if Symbols.PIPE in main_pattern:
        num_segments = main_pattern.count(Symbols.PIPE) + 1
        if num_segments != num_pipeline_segments:
            raise ValueError(
                f"hybrid_layer_pattern defines {num_segments} pipeline segments, but the pipeline "
                f"needs {num_pipeline_segments} (pipeline stages x virtual pipeline stages)."
            )
        _validate_dsa_pipeline_segments(
            main_pattern, topk_freq=topk_freq, skip_topk_offset=skip_topk_offset
        )
        return pattern

    candidate_boundaries = [
        layer_idx
        for layer_idx, layer_type in enumerate(main_pattern)
        if layer_idx > 0
        and layer_type == Symbols.DS_ATTENTION
        and not is_dsa_skip_topk_layer(layer_idx + 1, skip_topk_offset, topk_freq)
    ]
    required_boundaries = num_pipeline_segments - 1
    if len(candidate_boundaries) < required_boundaries:
        raise ValueError(
            "Cannot split Hybrid MLA layers into pipeline segments without crossing a DSA "
            f"IndexShare group: found {len(candidate_boundaries)} valid boundaries for "
            f"{num_pipeline_segments} segments."
        )

    selected_boundaries = []
    candidate_start = 0
    for segment_idx in range(1, num_pipeline_segments):
        remaining_boundaries = num_pipeline_segments - segment_idx - 1
        choices = candidate_boundaries[
            candidate_start : len(candidate_boundaries) - remaining_boundaries
        ]
        target = len(main_pattern) * segment_idx / num_pipeline_segments
        boundary = min(choices, key=lambda candidate: (abs(candidate - target), candidate))
        selected_boundaries.append(boundary)
        candidate_start = candidate_boundaries.index(boundary, candidate_start) + 1

    boundaries = set(selected_boundaries)
    segmented_pattern = "".join(
        (Symbols.PIPE if layer_idx in boundaries else "") + layer_type
        for layer_idx, layer_type in enumerate(main_pattern)
    )
    _validate_dsa_pipeline_segments(
        segmented_pattern, topk_freq=topk_freq, skip_topk_offset=skip_topk_offset
    )
    return segmented_pattern + (separator + mtp_pattern if separator else "")


def apply_dsa_pipeline_separators(config: Any) -> None:
    """Place DSA-safe pipeline separators in a Hybrid MLA layer pattern.

    Works on a ``HybridMLAModelProvider`` or a builder-backed Hybrid model config, which
    exposes the nested transformer settings as flat attributes. Run it before the Hybrid
    finalization, which appends the MTP pattern and derives ``num_layers``.

    Args:
        config: Provider or model config with a Hybrid layer pattern and DSA settings.

    Raises:
        ValueError: If explicit first/last stage layer counts are set, or the pattern cannot
            be split into one segment per model chunk without crossing a DSA IndexShare group.
    """
    pattern_attr = "hybrid_layer_pattern"
    pattern = config.hybrid_layer_pattern
    if pattern is None and config.hybrid_override_pattern is not None:
        pattern_attr = "hybrid_override_pattern"
        pattern = config.hybrid_override_pattern

    main_pattern = pattern.split(Symbols.MTP_SEPARATOR)[0] if pattern is not None else ""
    num_pipeline_segments = config.pipeline_model_parallel_size * (
        config.virtual_pipeline_model_parallel_size or 1
    )
    if Symbols.DS_ATTENTION not in main_pattern or num_pipeline_segments <= 1:
        return
    if (
        config.num_layers_in_first_pipeline_stage is not None
        or config.num_layers_in_last_pipeline_stage is not None
    ):
        raise ValueError(
            "Hybrid MLA derives pipeline stages from hybrid_layer_pattern; "
            "num_layers_in_first_pipeline_stage and num_layers_in_last_pipeline_stage are unsupported."
        )
    pattern = _add_dsa_pipeline_separators(
        pattern,
        num_pipeline_segments=num_pipeline_segments,
        topk_freq=config.dsa_indexer_topk_freq or 1,
        skip_topk_offset=config.dsa_indexer_skip_topk_offset or 0,
    )
    setattr(config, pattern_attr, pattern)


__all__ = ["apply_dsa_pipeline_separators"]
