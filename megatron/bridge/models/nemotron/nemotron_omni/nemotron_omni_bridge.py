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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/src/megatron/bridge/models/nemotron_omni/nemotron_omni_bridge.py
# and https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/src/megatron/bridge/models/nemotron_vl/nemotron_vl_bridge.py
# Source license: Apache-2.0.

"""Nemotron Omni conversion bridges.

Bridges for the Nemotron-3 Nano and Super Omni checkpoints (HF architectures
``NemotronH_Nano_Omni_Reasoning_V3`` and ``NemotronH_Super_Omni_Reasoning_V3``) and for MoE
Nano Omni checkpoints that carry the historical ``NemotronH_Nano_VL_V2`` label. The
language, vision and video mappings are the Nemotron 3.5 Super VL ones; these bridges add:

- the config fields of the optional Parakeet sound encoder and its projection;
- the sound projection and sound encoder parameters (the latter via a single ``**``
  wildcard, since the Megatron sound encoder is HF transformers' ``ParakeetEncoder`` and
  the parameter names line up 1:1 with ``sound_encoder.encoder.*``);
- the sound feature-extractor buffers, which export copies from the source checkpoint;
- the transitive configuration imports that local remote-code reloads of an export need.
"""

import copy
from pathlib import Path
from typing import Any

from transformers import PretrainedConfig

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import AutoMapping, ReplicatedMapping
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.modeling.modeling_super_vl import (
    Nemotron35SuperVLModel,
)
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_bridge import (
    _SuperVLMappingBase,
)
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_config import (
    NemotronOmniModelConfig,
)


def load_omni_config(path: str | Path, **kwargs: Any) -> PretrainedConfig | None:
    """Translate released Omni metadata to the native Transformers config."""
    data, unused = PretrainedConfig.get_config_dict(path, **kwargs)
    model_type = data.get("model_type")
    architectures = data.get("architectures")
    if architectures == ["NemotronH_Nano_VL_V2"]:
        if model_type not in ("NemotronH_Nano_VL_V2", "nemotron_vl"):
            return None
        # Native Nemotron-H defaults to eight experts even if the release is dense.
        if not data.get("llm_config", {}).get("n_routed_experts"):
            raise ValueError("Dense Nemotron Nano v2 VL checkpoints are not supported.")
    elif model_type not in (
        "NemotronH_Nano_Omni_Reasoning_V3",
        "NemotronH_Super_Omni_Reasoning_V3",
    ) or architectures != [model_type]:
        return None

    from transformers.models.nemotron_h_omni.configuration_nemotron_h_omni import (
        NemotronH_Omni_Reasoning_V3_Config,
    )

    # Native Omni translates the legacy field names. Let it select Nemotron-H,
    # RADIO and ParakeetEncoder since 5.25.1 cannot resolve the label "parakeet".
    vision = data.setdefault("vision_config", {})
    vision.setdefault("video_temporal_patch_size", 2)
    for section in (data, data.get("llm_config"), vision, data.get("sound_config")):
        if isinstance(section, dict):
            section.pop("model_type", None)
            section.pop("auto_map", None)
            # The checkpoint cannot grant trust or redirect config attributes.
            for key in ("trust_remote_code", "attribute_map", "__dict__", "_auto_class"):
                section.pop(key, None)
    unused["name_or_path"] = str(path)
    return NemotronH_Omni_Reasoning_V3_Config.from_dict(data, **unused)


def _is_legacy_v2_omni_config(hf_config) -> bool:
    """Identify Nano Omni checkpoints serialized with the historical V2 label."""

    architectures = getattr(hf_config, "architectures", None) or []
    llm_config = NemotronOmniBridge._hf_language_config(hf_config)
    return (
        "NemotronH_Nano_VL_V2" in architectures
        and llm_config is not None
        and getattr(llm_config, "n_routed_experts", None) is not None
    )


@MegatronModelBridge.register_bridge(
    source="NemotronH_Nano_Omni_Reasoning_V3",
    target=Nemotron35SuperVLModel,
    model_type="NemotronH_Nano_Omni_Reasoning_V3",
)
class NemotronOmniBridge(_SuperVLMappingBase):
    """Bridge for the expanded-sequence Nemotron-3 Nano Omni model.

    The Super Omni and V2-labeled bridges below reuse it under their own HF names.
    """

    MODEL_CONFIG_CLASS = NemotronOmniModelConfig

    _HF_PASSTHROUGH_KEYS = (
        "sound_encoder.encoder.feature_extractor.featurizer.fb",
        "sound_encoder.encoder.feature_extractor.featurizer.window",
        *_SuperVLMappingBase._HF_PASSTHROUGH_KEYS,
    )

    @property
    def ADDITIONAL_FILE_PATTERNS(self) -> list[str]:
        """Only include checkpoint Python in explicitly trusted exports."""
        return super().ADDITIONAL_FILE_PATTERNS if self.trust_remote_code else []

    def postprocess_hf_export_artifacts(self, path: Path) -> None:
        """Make transitive Omni configuration modules discoverable on local reload.

        The pinned Nemotron Omni Hugging Face repositories expose ``modeling.py``
        as their ``auto_map`` entrypoint. Fail explicitly if that required export
        artifact is absent so an incomplete checkpoint is never reported as saved.
        """
        if not self.trust_remote_code:
            return

        modeling_path = path / "modeling.py"
        if not modeling_path.is_file():
            raise FileNotFoundError(
                f"Nemotron Omni export is missing required artifact: {modeling_path}"
            )

        modeling_source = modeling_path.read_text()
        if self._HF_DYNAMIC_MODULE_IMPORTS.strip() not in modeling_source:
            modeling_path.write_text(
                modeling_source.rstrip() + self._HF_DYNAMIC_MODULE_IMPORTS + "\n"
            )

        # A standalone HF reload cannot rely on Bridge's process-local compatibility
        # handling. Update only the deprecated import in the exported Nano module.
        language_path = path / "modeling_nemotron_h.py"
        if self.MODEL_TYPE == "NemotronH_Nano_Omni_Reasoning_V3" and language_path.is_file():
            source = language_path.read_text()
            updated = source.replace(
                "\n    use_kernel_func_from_hub,\n",
                "\n    use_kernel_forward_from_hub as use_kernel_func_from_hub,\n",
            )
            if updated != source:
                language_path.write_text(updated)

    # ------------------------------------------------------------------
    # Model config translation
    # ------------------------------------------------------------------

    @staticmethod
    def _hf_language_config(hf_config):
        return getattr(hf_config, "text_config", None) or getattr(hf_config, "llm_config", None)

    @staticmethod
    def _native_video_patch_size(config) -> int | None:
        """Use native Omni video metadata only when the legacy flag is absent."""
        if getattr(config, "model_type", None) != "nemotron_h_omni":
            return None
        vision = getattr(config, "vision_config", None)
        if hasattr(vision, "separate_video_embedder") or (
            isinstance(vision, dict) and "separate_video_embedder" in vision
        ):
            return None
        return getattr(config, "video_temporal_patch_size", None)

    @classmethod
    def _hf_requires_video_embedder(cls, config) -> bool:
        size = cls._native_video_patch_size(config)
        if size is not None:
            return size > 1
        return super()._hf_requires_video_embedder(config)

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Convert a Hugging Face Omni config to builder config kwargs.

        The language and vision fields are mapped as for Nemotron 3.5 Super VL. The
        native config calls the optional sound encoder ``audio_config``.
        """
        # The shared Super VL mapping rejects audio, so map everything else from a
        # sound-free view of the config, then add the sound encoder settings.
        media_config = copy.copy(hf_config)
        media_config.sound_config = None
        config_kwargs = super().hf_config_to_model_config_kwargs(media_config)

        size = self._native_video_patch_size(hf_config)
        if size is not None and size > 1:
            # Native RADIO has a trained video projection. Never initialize it from image weights.
            config_kwargs["separate_video_embedder"] = True
            config_kwargs["temporal_patch_dim"] = size
            config_kwargs["temporal_ckpt_compat"] = False

        if getattr(hf_config, "image_token_id", None) is not None:
            config_kwargs["image_token_index"] = hf_config.image_token_id
        sc = getattr(hf_config, "audio_config", None) or getattr(hf_config, "sound_config", None)
        config_kwargs["has_sound"] = sc is not None
        if sc is not None:
            config_kwargs["sound_model_type"] = "parakeet"
            config_kwargs["sound_hidden_size"] = sc.hidden_size
            config_kwargs["sound_projection_hidden_size"] = sc.projection_hidden_size
            config_kwargs["sound_context_token_id"] = getattr(
                hf_config, "audio_token_id", getattr(hf_config, "sound_context_token_id", None)
            )
            config_kwargs["sound_config"] = sc.to_dict() if hasattr(sc, "to_dict") else dict(sc)
            config_kwargs["sound_config"]["model_type"] = "parakeet"
        return config_kwargs

    @classmethod
    def megatron_to_hf_config(cls, model_config) -> dict:
        """Export sound capability consistently with model construction."""
        hf_config = super().megatron_to_hf_config(model_config)
        if model_config.has_sound:
            hf_config["sound_config"] = model_config.sound_config
            hf_config["sound_context_token_id"] = model_config.sound_context_token_id
        # Config synthesis retains only the keys in the reference schema.
        hf_config["audio_config"] = (
            {**model_config.sound_config, "model_type": "parakeet_encoder"}
            if model_config.has_sound
            else None
        )
        hf_config["audio_token_id"] = hf_config["sound_context_token_id"]
        return hf_config

    # ------------------------------------------------------------------
    # Parameter mapping
    # ------------------------------------------------------------------

    def _llava_mapping_registry(self) -> MegatronMappingRegistry:
        """Add the sound projection and the sound encoder to the shared media mappings."""
        mapping_list = list(super()._llava_mapping_registry().mappings)

        # Sound projection (same MultimodalProjector structure as vision projection).
        for megatron_param, hf_param in {
            "llava_model.sound_projection.encoder.linear_fc1.layer_norm_weight": "sound_projection.norm.weight",
            "llava_model.sound_projection.encoder.linear_fc1.weight": "sound_projection.linear1.weight",
            "llava_model.sound_projection.encoder.linear_fc2.weight": "sound_projection.linear2.weight",
        }.items():
            mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

        # Sound encoder: the Megatron sound encoder is HF transformers'
        # ``ParakeetEncoder``, so its parameter names line up 1:1 with the
        # ``sound_encoder.encoder.*`` keys in the Nemotron-Omni HF
        # checkpoint. A single wildcard mapping handles the whole subtree
        # (conformer layers, subsampling convs, subsampling linear).
        # Feature extractor buffers (``feature_extractor.featurizer.fb``,
        # ``.window``) live outside the encoder and are intentionally
        # unmapped. They are preserved directly from the source checkpoint
        # during export.
        mapping_list.append(
            ReplicatedMapping(
                megatron_param="llava_model.sound_model.encoder.**",
                hf_param="sound_encoder.encoder.**",
            )
        )

        return MegatronMappingRegistry(*mapping_list)


@MegatronModelBridge.register_bridge(
    source="NemotronH_Super_Omni_Reasoning_V3",
    target=Nemotron35SuperVLModel,
    model_type="NemotronH_Super_Omni_Reasoning_V3",
)
class NemotronSuperOmniBridge(NemotronOmniBridge):
    """Bridge for the Nemotron-3 Super Omni model.

    The mappings are the Nano Omni ones. A registration records the HF architecture and
    model type that config export writes, so each architecture needs its own class.
    """


@MegatronModelBridge.register_bridge(
    source="NemotronH_Nano_VL_V2", target=Nemotron35SuperVLModel, model_type="nemotron_vl"
)
class _LegacyNemotronOmniBridge(NemotronOmniBridge):
    """Load MoE Nano Omni checkpoints carrying the historical V2 label; dense V2 configs are rejected."""

    @staticmethod
    def _require_omni_language_model(hf_config) -> None:
        """Reject retired dense Nemotron Nano v2 VL configs.

        Some Nano Omni checkpoints were exported before the dedicated architecture name
        existed. Only those MoE-shaped V2 configs map to the Nemotron Omni model.

        Raises:
            ValueError: If the config is a dense Nemotron Nano v2 VL config.
        """
        if not _is_legacy_v2_omni_config(hf_config):
            raise ValueError(
                "Dense Nemotron Nano v2 VL checkpoints are not supported; Megatron Bridge 0.6.x "
                "converts them. Only Nemotron Omni MoE checkpoints retain compatibility with the "
                "legacy V2 architecture label."
            )

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Map a MoE config with the V2 label like the Nemotron Omni bridge."""
        self._require_omni_language_model(hf_config)
        return super().hf_config_to_model_config_kwargs(hf_config)

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Return the Nemotron Omni mappings for a MoE config with the V2 label."""
        self._require_omni_language_model(getattr(self, "hf_config", None))
        return super().mapping_registry()


__all__ = ["NemotronOmniBridge", "NemotronSuperOmniBridge"]
