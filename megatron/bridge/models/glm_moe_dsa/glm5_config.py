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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/glm_moe_dsa/glm5_config.py
# and the GLM layer-pattern helpers of
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/glm_moe_dsa/glm5_provider.py
# Source license: Apache-2.0.

"""Builder-backed model config for the GLM-5 DSA family."""

from dataclasses import dataclass
from typing import Any, ClassVar

from megatron.bridge.models.glm_moe_dsa.modeling_glm5.hybrid_stack import glm_hybrid_stack_spec
from megatron.bridge.models.hybrid.hybrid_builder import BridgeHybridModelBuilder
from megatron.bridge.models.hybrid.model_config import BridgeHybridMLAModelConfig
from megatron.core.transformer.experimental_attention_variant.dsa import is_dsa_skip_topk_layer
from megatron.core.transformer.spec_utils import ModuleSpec


def glm_hybrid_pattern(*, num_layers: int, first_k_dense_replace: int) -> str:
    """Build an architecture-preserving pattern from HF block counts."""
    if num_layers < 1 or not 0 <= first_k_dense_replace <= num_layers:
        raise ValueError("GLM requires positive block count and a valid dense prefix.")
    return "D-" * first_k_dense_replace + "DE" * (num_layers - first_k_dense_replace)


def split_glm_pattern(pattern: str, block_counts: list[int]) -> str:
    """Place PP boundaries without splitting attention/MLP pairs."""
    main = pattern.split("/")[0].replace("|", "")
    if any(n < 1 for n in block_counts) or 2 * sum(block_counts) != len(main):
        raise ValueError("GLM pipeline block counts must cover the complete main pattern.")
    parts = []
    offset = 0
    for count in block_counts:
        parts.append(main[offset : offset + 2 * count])
        offset += 2 * count
    return "|".join(parts)


def _partition_layer_groups(group_sizes: list[int], num_stages: int) -> list[int]:
    """Split ordered layer groups into contiguous stages that minimize the largest stage.

    Args:
        group_sizes: Number of layers in each group, in layer order.
        num_stages: Number of stages; must not exceed the number of groups.

    Returns:
        Number of layers in each stage. Every stage receives at least one whole group.
    """

    def stages_needed(capacity: int) -> int:
        count, load = 1, 0
        for size in group_sizes:
            if load + size > capacity:
                count, load = count + 1, 0
            load += size
        return count

    capacity = max(group_sizes)
    while stages_needed(capacity) > num_stages:
        capacity += 1

    stage_sizes: list[int] = []
    start = 0
    for stage_index in range(num_stages):
        # Fill each stage up to the minimal capacity while leaving one group for every later stage.
        last_start = len(group_sizes) - (num_stages - stage_index - 1)
        end, load = start + 1, group_sizes[start]
        while end < last_start and load + group_sizes[end] <= capacity:
            load += group_sizes[end]
            end += 1
        stage_sizes.append(load)
        start = end
    return stage_sizes


def _dsa_aligned_hybrid_pattern(config: Any) -> str:
    """Return the main layer pattern with the pipeline boundaries that ``finalize_glm_hybrid_pattern()`` sets.

    A pattern without ``|`` is split into ``pipeline_model_parallel_size`` stages, each starting on a layer
    that computes its own DSA top-k indices. A pattern with ``|`` is returned as given. The config is not changed.

    Raises:
        ValueError: If PP exceeds the number of DSA top-k sharing groups.
    """
    main = config.hybrid_layer_pattern.split("/")[0]
    if "|" in main or config.pipeline_model_parallel_size <= 1:
        return main
    blocks = len(main) // 2
    # Balance complete DSA sharing groups, including the short dense prefix.
    # This also makes ordinary conversion --pp overrides safe for GLM-5.2.
    boundaries = [
        i
        for i in range(blocks)
        if not is_dsa_skip_topk_layer(
            i + 1, config.dsa_indexer_skip_topk_offset or 0, config.dsa_indexer_topk_freq or 1
        )
    ] + [blocks]
    stages = config.pipeline_model_parallel_size
    if len(boundaries) - 1 < stages:
        raise ValueError(
            f"PP={stages} exceeds the {len(boundaries) - 1} DSA top-k sharing groups in {blocks} decoder layers; "
            "each pipeline stage must start on a layer that computes its own top-k indices."
        )
    group_sizes = [end - start for start, end in zip(boundaries, boundaries[1:])]
    return split_glm_pattern(main, _partition_layer_groups(group_sizes, stages))


def validate_glm_hybrid_pattern(config: Any) -> None:
    """Check GLM's physical layout and training settings without changing the config.

    ``GLM5ModelConfig.validate()`` runs this, and ``GLM5ModelConfig.finalize()`` runs it before
    ``finalize_glm_hybrid_pattern()``. The pipeline checks apply to the pattern as finalization sets it,
    so a pattern without ``|`` is valid for PP > 1: finalization places DSA-aligned boundaries.

    Args:
        config: GLM-5 model config to check.

    Raises:
        ValueError: If the pattern, pipeline topology or training settings are unsupported.
    """
    if not config.hybrid_layer_pattern:
        raise ValueError("GLM requires an explicit hybrid_layer_pattern.")
    compact = config.hybrid_layer_pattern.split("/")[0].replace("|", "")
    if len(compact) % 2 or any(
        compact[i : i + 2] not in ("D-", "DE") for i in range(0, len(compact), 2)
    ):
        raise ValueError("GLM requires alternating DSA and dense/MoE layers.")
    if config.virtual_pipeline_model_parallel_size is not None:
        raise ValueError("GLM Hybrid recipes currently support non-VPP execution only.")
    if config.pipeline_model_parallel_layout is not None:
        raise ValueError(
            "Use hybrid_layer_pattern pipe separators instead of a GPT pipeline layout."
        )
    segments = _dsa_aligned_hybrid_pattern(config).split("|")
    if len(segments) != config.pipeline_model_parallel_size:
        raise ValueError("GLM requires exactly one nonempty pattern segment per pipeline rank.")
    offset = 0
    for segment in segments:
        if not segment or len(segment) % 2:
            raise ValueError("GLM pipeline boundaries must preserve complete attention/MLP pairs.")
        if is_dsa_skip_topk_layer(
            offset + 1, config.dsa_indexer_skip_topk_offset or 0, config.dsa_indexer_topk_freq or 1
        ):
            raise ValueError(
                "GLM pipeline stage starts on a DSA reuse layer; move the boundary to a compute layer."
            )
        offset += len(segment) // 2
    if config.recompute_granularity == "selective" and "core_attn" in (
        config.recompute_modules or []
    ):
        raise ValueError(
            "GLM Hybrid selective core_attn recompute cannot preserve forward-local DSA state. "
            "Use full-stage recompute or selective modules outside core_attn."
        )
    if config.fp8 or config.fp4:
        raise ValueError(
            "GLM Hybrid training currently requires BF16/FP32; FP8 checkpoint import remains supported."
        )


def finalize_glm_hybrid_pattern(config: Any) -> None:
    """Keep each DSA sharing group within one pipeline stage and derive GLM's layer settings.

    ``GLM5ModelConfig.finalize()`` runs this after ``validate_glm_hybrid_pattern()`` and before the
    Hybrid finalization. It places DSA-aligned pipeline boundaries, enables sequence parallelism for
    TP > 1, and derives ``num_layers``, the MTP pattern and the MoE layer schedule from ``hybrid_layer_pattern``.

    Args:
        config: GLM-5 model config to update in place.
    """
    main = _dsa_aligned_hybrid_pattern(config)
    compact = main.replace("|", "")
    # The Hybrid DSA layer uses AbsorbedMLA, which asserts sequence parallelism whenever TP > 1.
    if config.tensor_model_parallel_size > 1:
        config.sequence_parallel = True
    config.num_layers = len(compact)
    config.hybrid_layer_pattern = main
    config.mtp_hybrid_override_pattern = "DE" if config.mtp_num_layers else None
    # Hybrid symbols own MLP selection; keep the schedule dimensionally consistent.
    config.moe_layer_freq = [int(symbol == "E") for symbol in compact]


@dataclass(kw_only=True)
class GLM5ModelConfig(BridgeHybridMLAModelConfig):
    """GLM-5 as DSA, dense and MoE Hybrid layers with MLA.

    ``validate()`` checks GLM's physical layout and training settings without changing the config.
    ``finalize()`` then places DSA-aligned pipeline boundaries in ``hybrid_layer_pattern`` and derives the
    MTP pattern and MoE layer schedule before the Hybrid finalization.
    """

    # Checkpoints record this path; it matches Megatron Bridge's, so their run configs load here.
    builder: ClassVar[str] = "megatron.bridge.models.glm_moe_dsa.glm5_config.GLM5ModelBuilder"

    def validate(self) -> None:
        """Check the Hybrid settings and GLM's physical layout without changing the config."""
        super().validate()
        validate_glm_hybrid_pattern(self)

    def finalize(self) -> None:
        """Validate, then preserve DSA sharing within each pipeline stage and derive GLM's layer settings."""
        self.validate()
        finalize_glm_hybrid_pattern(self)
        super().finalize()


class GLM5ModelBuilder(BridgeHybridModelBuilder):
    """Build GLM-5 stages from GLM's Hybrid stack spec.

    The spec isolates DSA index-sharing state per forward and replays a whole stage on
    recomputation. The builder uses it regardless of ``hybrid_stack_spec``.
    """

    def _resolve_hybrid_stack_spec(self) -> ModuleSpec:
        """Return GLM's Hybrid stack spec."""
        return glm_hybrid_stack_spec(self._model_config)


__all__ = [
    "GLM5ModelBuilder",
    "GLM5ModelConfig",
    "finalize_glm_hybrid_pattern",
    "glm_hybrid_pattern",
    "split_glm_pattern",
    "validate_glm_hybrid_pattern",
]
