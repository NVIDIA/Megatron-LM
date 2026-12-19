# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Builder-backed configuration for Nemotron Labs 3 Puzzle."""

from dataclasses import dataclass
from typing import ClassVar

from megatron.bridge.models.common.hybrid import BridgeHybridModelConfig


@dataclass(kw_only=True)
class Nemotron3PuzzleModelConfig(BridgeHybridModelConfig):
    """Keep block descriptors until runtime settings are finalized.

    Edit ``block_configs`` and ``mtp_block_configs`` to change the architecture.
    The builder regenerates ``hybrid_layer_config_list`` from them on every build.
    """

    builder: ClassVar[str] = (
        "megatron.bridge.models.nemotron.nemotron_3_puzzle.puzzle_builder.Nemotron3PuzzleModelBuilder"
    )
    block_configs: list[dict]
    mtp_block_configs: list[dict]

    def validate(self) -> None:
        """Reject ambiguous architectures and incomplete per-expert settings."""
        super().validate()
        if (
            self.hybrid_layer_pattern is not None
            or self.hybrid_override_pattern is not None
            or self.transformer.mtp_hybrid_override_pattern is not None
        ):
            raise ValueError("Puzzle uses block configs and cannot also use a hybrid pattern.")
        if not self.block_configs or len(self.block_configs) != self.num_layers:
            raise ValueError("Puzzle requires one block config per decoder layer.")
        if [block.get("block_type") for block in self.mtp_block_configs] != ["attention", "moe"]:
            raise ValueError("Puzzle requires one attention/MoE MTP head.")
        if self.mtp_num_layers not in (None, 1) or self.mtp_use_repeated_layer:
            raise ValueError("Puzzle supports a single MTP prediction depth.")
        for index, block in enumerate(self.block_configs + self.mtp_block_configs):
            kind = block.get("block_type")
            if kind not in ("mamba", "attention", "moe"):
                raise ValueError(f"Unknown Puzzle block type {kind!r} at index {index}.")
            if kind == "moe":
                width = block.get("moe_intermediate_size")
                topk = block.get("num_experts_per_tok")
                if (
                    not isinstance(width, int)
                    or width < 1
                    or not isinstance(topk, int)
                    or not 1 <= topk <= (self.num_moe_experts or 0)
                ):
                    raise ValueError(f"Invalid Puzzle expert width or top-k at block {index}.")


__all__ = ["Nemotron3PuzzleModelConfig"]
