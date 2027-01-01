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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/gemma_vl/gemma4_vl_bridge.py
# Source license: Apache-2.0.

"""Megatron Bridge for Gemma 4 Vision-Language (ConditionalGeneration).

Text conversion logic is inherited from
:class:`~megatron.bridge.models.gemma.gemma4_bridge.Gemma4Bridge`.

Usage::

  AutoBridge.from_hf_pretrained("google/gemma-4-E4B-it")
    └─ Gemma4VLBridge (registered for Gemma4ForConditionalGeneration)
         ├─ get_model_config()  Dense: text mode → Gemma4DenseModelConfig (pretraining)
         │                             auto/vl   → Gemma4DenseVLModelConfig (full VL)
         │                      MoE:   text mode → Gemma4ModelConfig (text-only training)
         │                             auto/vl   → Gemma4VLModelConfig (full VL)
         └─ mapping_registry()  Dense: text → _dense_mapping_registry("")
                                        vl   → _dense_vl_mapping_registry()
                                 MoE:   text → _moe_mapping_registry()
                                        vl   → _moe_vl_mapping_registry()

  AutoBridge.from_hf_pretrained("google/gemma-4-E4B-it", text_only=True)
    └─ Gemma4Bridge, over a ``Gemma4ForCausalLM`` view of the checkpoint's language model
"""

import copy
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    FusedExpertMapping,
    FusedGatedExpertMapping,
    GatedMLPMapping,
    ReplicatedMapping,
)
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource, StateDict
from megatron.bridge.models.gemma.gemma4_bridge import Gemma4Bridge, _Gemma4QKVMapping
from megatron.bridge.models.gemma.gemma4_config import Gemma4DenseModelConfig, Gemma4ModelConfig
from megatron.bridge.models.gemma.gemma_vl.gemma4_vl_config import (
    Gemma4DenseVLModelConfig,
    Gemma4VLModelConfig,
)
from megatron.bridge.models.gemma.gemma_vl.modeling_gemma4_vl.model import Gemma4VLModel

# Where a Gemma4ForConditionalGeneration checkpoint stores its language model.
_LANGUAGE_MODEL_PREFIX = "model.language_model."


class _Gemma4TextStateSource(SafeTensorsStateSource):
    """The language model of a Gemma 4 vision-language checkpoint under ``Gemma4ForCausalLM`` names.

    ``model.language_model.*`` reads as ``model.*``. Keys are selected from the index first, so
    no vision or audio tensor is read, also when shards mix modalities.
    """

    def __init__(self, path: str | Path, *, revision: str | None, hub_kwargs: dict) -> None:
        super().__init__(path, revision=revision, hub_kwargs=hub_kwargs)
        self._language_model = SafeTensorsStateSource(
            path, revision=revision, key_prefix=_LANGUAGE_MODEL_PREFIX, hub_kwargs=hub_kwargs
        )

    @property
    def key_to_filename_map(self) -> dict[str, str]:
        """Keep the source shard of each language tensor, under its text name."""
        if self._key_to_filename_map_cache is None:
            self._key_to_filename_map_cache = {
                "model." + key: filename
                for key, filename in self._language_model.key_to_filename_map.items()
            }
        return self._key_to_filename_map_cache

    def load_tensors(self, keys_to_load: list[str]) -> dict[str, torch.Tensor]:
        """Read only the requested language tensors."""
        missing = set(keys_to_load) - self.key_to_filename_map.keys()
        if missing:
            raise KeyError(f"Not a Gemma 4 language model tensor: {sorted(missing)}")
        keys = [key.removeprefix("model.") for key in keys_to_load]
        return {
            "model." + key: value for key, value in self._language_model.load_tensors(keys).items()
        }


# ---------------------------------------------------------------------------
# Gemma4VLBridge — VL ConditionalGeneration bridge, inherits Gemma4Bridge
# ---------------------------------------------------------------------------


@MegatronModelBridge.register_bridge(
    source="Gemma4ForConditionalGeneration", target=Gemma4VLModel, model_type="gemma4_vl"
)
class Gemma4VLBridge(Gemma4Bridge):
    """Megatron Bridge for Gemma 4 Vision-Language models.

    Inherits all Dense/MoE logic from Gemma4Bridge and adds VL-specific:
    - vision_tower and embed_vision weight mappings
    - Dense and MoE vision-language builder configs
    - ``GEMMA4_CONVERSION_MODE`` dispatch (text / auto / vl)
    - ``text_only=True``: a ``Gemma4ForCausalLM`` view of the language model

    In text mode, ``get_model_config()`` returns the Gemma 4 text builder config.
    """

    MODEL_CONFIG_CLASS = Gemma4VLModelConfig

    def text_only_pretrained(self, hf_pretrained: PreTrainedCausalLM) -> PreTrainedCausalLM:
        """Project the checkpoint to its standalone text architecture, ``Gemma4ForCausalLM``.

        The view's config is the checkpoint's text config, and its weights are the language model's
        under ``Gemma4ForCausalLM`` names. ``Gemma4Bridge`` therefore builds the same model config,
        and loads and exports the same language weights, as ``GEMMA4_CONVERSION_MODE=text``.
        """
        if self._hf_layer_prefix() != _LANGUAGE_MODEL_PREFIX:
            # Subclasses that keep their weights elsewhere (DiffusionGemma) have no such view.
            return MegatronModelBridge.text_only_pretrained(self, hf_pretrained)
        config = copy.deepcopy(hf_pretrained.config.text_config)
        config.architectures = ["Gemma4ForCausalLM"]
        if hasattr(config, "auto_map"):
            del config.auto_map
        kwargs = dict(hf_pretrained.init_kwargs)
        if kwargs.get("subfolder"):
            raise ValueError(
                "text_only=True requires a local model directory or a checkpoint without subfolder."
            )
        revision = getattr(hf_pretrained.config, "_commit_hash", None) or kwargs.get("revision")
        if revision is not None:
            kwargs["revision"] = revision
        text = PreTrainedCausalLM(
            hf_pretrained.model_name_or_path,
            device=hf_pretrained.device,
            torch_dtype=hf_pretrained.torch_dtype,
            trust_remote_code=hf_pretrained.trust_remote_code,
            **kwargs,
        )
        text.config = config
        text._text_only = True
        text._state_dict_accessor = StateDict(
            _Gemma4TextStateSource(
                hf_pretrained.model_name_or_path,
                revision=revision,
                hub_kwargs={
                    key: kwargs[key]
                    for key in ("token", "cache_dir", "local_files_only", "force_download")
                    if key in kwargs
                },
            )
        )
        for attr in ("_tokenizer", "_generation_config"):
            if hasattr(hf_pretrained, attr):
                setattr(text, attr, getattr(hf_pretrained, attr))
        text._processor = None
        text._image_processor = None
        text.custom_file_patterns = []
        return text

    def hf_config_to_model_config(
        self, hf_config: Any
    ) -> (
        Gemma4VLModelConfig | Gemma4DenseVLModelConfig | Gemma4ModelConfig | Gemma4DenseModelConfig
    ):
        """Build the Gemma 4 vision-language builder config, or the text one in ``GEMMA4_CONVERSION_MODE=text``."""
        if self._conversion_mode() == "text":
            return super().hf_config_to_model_config(hf_config.text_config)
        config_class = (
            Gemma4VLModelConfig
            if getattr(hf_config.text_config, "enable_moe_block", False)
            else Gemma4DenseVLModelConfig
        )
        return self._build_model_config(
            config_class, self.hf_config_to_model_config_kwargs(hf_config)
        )

    def hf_config_to_model_config_kwargs(self, hf_config: Any) -> dict[str, Any]:
        """Convert a Hugging Face Gemma 4 vision-language config to builder config kwargs.

        The language-model fields are the Gemma 4 text bridge's, read from ``text_config``, with the
        values Megatron Bridge's vision-language providers use where they differ.
        """
        text_config = hf_config.text_config
        config_kwargs = self._text_model_config_kwargs(text_config)
        if not getattr(text_config, "enable_moe_block", False):
            # The dense language model never reads this flag; Megatron Bridge's dense vision-language
            # provider carries the text provider's value.
            config_kwargs["scatter_embedding_sequence_parallel"] = True
        else:
            # Megatron Bridge's MoE vision-language provider keeps the checkpoint's dtype, which the
            # text model pins to bf16, and leaves sequence-parallel scattering of the embeddings to
            # Gemma4VLModel.
            text_kwargs = self._hf_config_to_megatron_kwargs(text_config)
            config_kwargs.update(
                bf16=text_kwargs["bf16"],
                params_dtype=text_kwargs["params_dtype"],
                scatter_embedding_sequence_parallel=False,
            )
        config_kwargs.update(
            vision_config=hf_config.vision_config,
            text_config=text_config,
            audio_config=getattr(hf_config, "audio_config", None),
            vision_soft_tokens_per_image=getattr(hf_config, "vision_soft_tokens_per_image", 280),
            bos_token_id=getattr(hf_config, "bos_token_id", 2),
            eos_token_id=getattr(hf_config, "eos_token_id", 1),
            image_token_id=getattr(hf_config, "image_token_id", 258_880),
            video_token_id=getattr(hf_config, "video_token_id", 258_884),
            audio_token_id=getattr(hf_config, "audio_token_id", 258_881),
        )
        return config_kwargs

    @classmethod
    def megatron_to_hf_config(
        cls,
        provider: (
            Gemma4VLModelConfig
            | Gemma4DenseVLModelConfig
            | Gemma4ModelConfig
            | Gemma4DenseModelConfig
        ),
    ) -> dict:
        """Convert a Gemma 4 VL builder config back to Hugging Face config."""
        text_config = super().megatron_to_hf_config(provider)
        text_config.pop("architectures", None)
        text_config["model_type"] = "gemma4_text"

        vl_configs = (Gemma4VLModelConfig, Gemma4DenseVLModelConfig)
        if not isinstance(provider, vl_configs):
            text_config["architectures"] = ["Gemma4ForCausalLM"]
            return text_config

        def config_to_dict(config) -> dict | None:
            if config is None:
                return None
            if isinstance(config, dict):
                return dict(config)
            if hasattr(config, "to_dict"):
                return config.to_dict()
            if is_dataclass(config):
                return asdict(config)
            return {name: value for name, value in vars(config).items() if not name.startswith("_")}

        return {
            "architectures": ["Gemma4ForConditionalGeneration"],
            "audio_config": config_to_dict(provider.audio_config),
            "audio_token_id": provider.audio_token_id,
            "bos_token_id": provider.bos_token_id,
            "dtype": text_config["dtype"],
            "eos_token_id": provider.eos_token_id,
            "image_token_id": provider.image_token_id,
            "model_type": "gemma4",
            "text_config": text_config,
            "tie_word_embeddings": provider.share_embeddings_and_output_weights,
            "video_token_id": provider.video_token_id,
            "vision_config": config_to_dict(provider.vision_config),
            "vision_soft_tokens_per_image": provider.vision_soft_tokens_per_image,
        }

    def _conversion_mode(self) -> str:
        mode = getattr(self, "gemma4_conversion_mode", None) or os.environ.get(
            "GEMMA4_CONVERSION_MODE", "auto"
        )
        mode = mode.lower()
        if mode not in {"auto", "text", "vl", "audio"}:
            raise ValueError(
                f"Invalid GEMMA4_CONVERSION_MODE={mode!r}; expected auto, text, vl, or audio."
            )
        # "audio" is treated as full VL+audio conversion (same as "vl"/"auto")
        return mode

    def _text_config(self):
        hf_config = getattr(self, "hf_config", None)
        return getattr(hf_config, "text_config", None)

    def _hf_layer_prefix(self) -> str:
        """VLM text weights live under ``model.language_model.*``."""
        return "model.language_model."

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Dispatch to Dense or MoE VLM mappings."""
        if self._is_dense_config():
            if self._conversion_mode() == "text":
                return self._dense_mapping_registry(megatron_prefix="")
            return self._dense_vl_mapping_registry()
        if self._conversion_mode() == "text":
            return self._moe_mapping_registry()
        return self._moe_vl_mapping_registry()

    def _dense_vl_mapping_registry(self) -> MegatronMappingRegistry:
        """Dense E4B VL: language mappings + vision tower + audio tower."""
        registry = self._dense_mapping_registry(megatron_prefix="language_model.")
        mapping_list = list(registry.mappings)
        mapping_list.extend(
            [
                ReplicatedMapping(
                    megatron_param="vision_tower.**", hf_param="model.vision_tower.**"
                ),
                ReplicatedMapping(
                    megatron_param="embed_vision.**", hf_param="model.embed_vision.**"
                ),
                ReplicatedMapping(megatron_param="audio_tower.**", hf_param="model.audio_tower.**"),
                ReplicatedMapping(megatron_param="embed_audio.**", hf_param="model.embed_audio.**"),
            ]
        )
        return MegatronMappingRegistry(*mapping_list)

    def _moe_vl_mapping_registry(self) -> MegatronMappingRegistry:
        """MoE VL parameter mappings."""
        param_mappings = {
            "language_model.embedding.word_embeddings.weight": "model.language_model.embed_tokens.weight",
            "language_model.decoder.final_layernorm.weight": "model.language_model.norm.weight",
            "language_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": (
                "model.language_model.layers.*.input_layernorm.weight"
            ),
            "language_model.decoder.layers.*.self_attention.q_layernorm.weight": (
                "model.language_model.layers.*.self_attn.q_norm.weight"
            ),
            "language_model.decoder.layers.*.self_attention.k_layernorm.weight": (
                "model.language_model.layers.*.self_attn.k_norm.weight"
            ),
            "language_model.decoder.layers.*.self_attention.linear_proj.weight": (
                "model.language_model.layers.*.self_attn.o_proj.weight"
            ),
            "language_model.decoder.layers.*.self_attention.linear_proj.post_layernorm.weight": (
                "model.language_model.layers.*.post_attention_layernorm.weight"
            ),
            "language_model.decoder.layers.*.post_ffn_layernorm.weight": (
                "model.language_model.layers.*.post_feedforward_layernorm.weight"
            ),
            "language_model.decoder.layers.*.pre_mlp_layernorm.weight": (
                "model.language_model.layers.*.pre_feedforward_layernorm_2.weight"
            ),
            "language_model.decoder.layers.*.mlp.shared_experts.linear_fc2.weight": (
                "model.language_model.layers.*.mlp.down_proj.weight"
            ),
            "language_model.decoder.layers.*.mlp.post_shared_expert_layernorm.weight": (
                "model.language_model.layers.*.post_feedforward_layernorm_1.weight"
            ),
            "language_model.decoder.layers.*.mlp.router.weight": "model.language_model.layers.*.router.proj.weight",
        }

        mapping_list = [
            AutoMapping(megatron_param=m, hf_param=h) for m, h in param_mappings.items()
        ]
        mapping_list.append(
            _Gemma4QKVMapping(
                megatron_param="language_model.decoder.layers.*.self_attention.linear_qkv.weight",
                q="model.language_model.layers.*.self_attn.q_proj.weight",
                k="model.language_model.layers.*.self_attn.k_proj.weight",
                v="model.language_model.layers.*.self_attn.v_proj.weight",
            )
        )
        mapping_list.extend(
            [
                GatedMLPMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.shared_experts.linear_fc1.weight",
                    gate="model.language_model.layers.*.mlp.gate_proj.weight",
                    up="model.language_model.layers.*.mlp.up_proj.weight",
                ),
                FusedGatedExpertMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.experts.linear_fc1.weight*",
                    hf_param="model.language_model.layers.*.experts.gate_up_proj",
                ),
                FusedExpertMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.experts.linear_fc2.weight*",
                    hf_param="model.language_model.layers.*.experts.down_proj",
                ),
                ReplicatedMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.router.per_expert_scale",
                    hf_param="model.language_model.layers.*.router.per_expert_scale",
                ),
                ReplicatedMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.router.scale",
                    hf_param="model.language_model.layers.*.router.scale",
                ),
                ReplicatedMapping(
                    megatron_param="language_model.decoder.layers.*.pre_shared_expert_layernorm.weight",
                    hf_param="model.language_model.layers.*.pre_feedforward_layernorm.weight",
                ),
                ReplicatedMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.post_moe_layernorm.weight",
                    hf_param="model.language_model.layers.*.post_feedforward_layernorm_2.weight",
                ),
                ReplicatedMapping(
                    megatron_param="vision_tower.**", hf_param="model.vision_tower.**"
                ),
                ReplicatedMapping(
                    megatron_param="embed_vision.**", hf_param="model.embed_vision.**"
                ),
                ReplicatedMapping(megatron_param="audio_tower.**", hf_param="model.audio_tower.**"),
                ReplicatedMapping(megatron_param="embed_audio.**", hf_param="model.embed_audio.**"),
                ReplicatedMapping(
                    megatron_param="language_model.decoder.layers.*.layer_scalar",
                    hf_param="model.language_model.layers.*.layer_scalar",
                ),
            ]
        )
        return MegatronMappingRegistry(*mapping_list)
