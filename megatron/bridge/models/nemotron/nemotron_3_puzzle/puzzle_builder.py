# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Construct Puzzle through the standard HybridModel builder."""

from megatron.bridge.models.common.hybrid import BridgeHybridModelBuilder
from megatron.bridge.models.nemotron.nemotron_3_puzzle.modeling.modeling_puzzle import (
    build_puzzle_layer_config_list,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection


class Nemotron3PuzzleModelBuilder(BridgeHybridModelBuilder):
    """Materialize layer configs after the recipe and runtime have applied their overrides."""

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> HybridModel:
        """Build the requested stage and retain the layer list for checkpoint metadata."""
        config = self._model_config
        config.hybrid_layer_config_list = build_puzzle_layer_config_list(config)
        return super().build_model(pg_collection, pre_process, post_process, vp_stage)


__all__ = ["Nemotron3PuzzleModelBuilder"]
