# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Bridge for Nemotron Labs 3 Puzzle's heterogeneous decoder and MTP head."""

from dataclasses import asdict, is_dataclass

from transformers import PretrainedConfig

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import AutoMapping
from megatron.bridge.models.nemotron.nemotron_3.nemotron_3_bridge import Nemotron3Bridge
from megatron.bridge.models.nemotron.nemotron_3_puzzle.puzzle_config import (
    Nemotron3PuzzleModelConfig,
)
from megatron.bridge.models.nemotron.nemotron_3_puzzle.puzzle_hf_pretrained import (
    NemotronHPuzzleConfig,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel


def _blocks(entries) -> list[dict]:
    """Accept both JSON dictionaries and the release's typed block descriptors."""
    return [asdict(entry) if is_dataclass(entry) else dict(entry) for entry in entries]


def _norm_mappings(blocks, megatron_prefix, hf_prefix):
    """Resolve each HF norm to its block's module, including separate layer norm aliases."""
    suffixes = {
        "mamba": ("mixer.in_proj.layer_norm_weight", "norm.weight"),
        "attention": ("self_attention.linear_qkv.layer_norm_weight", "input_layernorm.weight"),
        "moe": ("pre_mlp_layernorm.weight",),
    }
    for index, block in enumerate(blocks):
        for suffix in suffixes[block["block_type"]]:
            yield AutoMapping(
                f"{megatron_prefix}.{index}.{suffix}", f"{hf_prefix}.{index}.norm.weight"
            )


@MegatronModelBridge.register_bridge(
    source="NemotronHPuzzleForCausalLM",
    target=HybridModel,
    model_type=NemotronHPuzzleConfig.model_type,
)
class Nemotron3PuzzleBridge(Nemotron3Bridge):
    """Reuse Nemotron-H conversions while retaining each block's expert dimensions."""

    MODEL_CONFIG_CLASS = Nemotron3PuzzleModelConfig

    @classmethod
    def _hf_hybrid_pattern(cls, hf_config):
        # A symbol string cannot represent per-layer expert widths and routing.
        return None

    @classmethod
    def _hf_mtp_settings(cls, hf_config):
        # Core infers depth from MTPSplit. The checkpoint stores two inner layers.
        if getattr(hf_config, "num_nextn_predict_layers", 1) != 1:
            raise ValueError("Puzzle requires one MTP prediction depth.")
        return {"mtp_num_layers": None, "mtp_loss_scaling_factor": 0.3}

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict:
        """Retain the ordered decoder and MTP blocks for the Puzzle builder."""
        kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        decoder = _blocks(hf_config.block_configs)
        mtp = _blocks(hf_config.mtp_block_configs)
        if [block.get("block_type") for block in mtp] != ["attention", "moe"]:
            raise ValueError("Puzzle requires one attention/MoE MTP head.")
        kwargs.update(
            block_configs=decoder,
            mtp_block_configs=mtp,
            num_layers=len(decoder),
            # Core validates the shared transformer before building individual layers.
            moe_ffn_hidden_size=mtp[-1]["moe_intermediate_size"],
            moe_router_topk=mtp[-1]["num_experts_per_tok"],
            moe_shared_expert_overlap=False,
            moe_use_norm_before_up_proj=False,
            apply_rope_fusion=False,
        )
        return kwargs

    @classmethod
    def megatron_to_hf_config(cls, provider: Nemotron3PuzzleModelConfig) -> dict:
        """Restore Puzzle's blockwise metadata instead of exporting uniform MoE settings."""
        config = super().megatron_to_hf_config(provider)
        for key in ("moe_intermediate_size", "num_experts_per_tok", "mtp_num_hidden_layers"):
            config.pop(key, None)
        config.update(
            block_configs=provider.block_configs,
            mtp_block_configs=provider.mtp_block_configs,
            layers_block_type=[block["block_type"] for block in provider.block_configs],
            mtp_layers_block_type=[block["block_type"] for block in provider.mtp_block_configs],
            num_nextn_predict_layers=1,
            moe_latent_size=provider.moe_latent_size,
            auto_map={
                "AutoConfig": "configuration_nemotron_h_puzzle.NemotronHPuzzleConfig",
                "AutoModelForCausalLM": "modeling_nemotron_h_puzzle.NemotronHPuzzleForCausalLM",
            },
        )
        return config

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Puzzle uses model.* for the decoder and the standard names for MTP and lm_head."""
        decoder = _blocks(self.hf_config.block_configs)
        mtp = _blocks(self.hf_config.mtp_block_configs)
        mappings = []
        for mapping in self._parameter_mappings(len(mtp)):
            if isinstance(mapping.hf_param, str):
                # The generic norm patterns overlap in reverse. Use the actual block
                # type below, and place the single head's final norm on its last layer.
                if mapping.hf_param in (
                    "backbone.layers.*.norm.weight",
                    "mtp.layers.*.norm.weight",
                    "mtp.layers.*.final_layernorm.weight",
                ):
                    continue
                mapping.hf_param = mapping.hf_param.replace("backbone.", "model.", 1)
            else:
                mapping.hf_param = {
                    key: name.replace("backbone.", "model.", 1)
                    for key, name in mapping.hf_param.items()
                }
            mappings.append(mapping)
        return MegatronMappingRegistry(
            *mappings,
            *_norm_mappings(decoder, "decoder.layers", "model.layers"),
            *_norm_mappings(mtp, "mtp.layers.0.mtp_model_layer.layers", "mtp.layers"),
            AutoMapping(
                "mtp.layers.0.final_layernorm.weight", "mtp.layers.1.final_layernorm.weight"
            ),
        )
