# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Explicit text-only projection of Apertus 1.5 composite checkpoints."""

from copy import deepcopy

from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource, StateDict
from megatron.bridge.models.apertus.apertus_bridge import ApertusBridge
from megatron.bridge.models.apertus.model_config import ApertusModelConfig
from megatron.core.models.hybrid.hybrid_model import HybridModel


@MegatronModelBridge.register_bridge(
    source="Apertus1p5TextForCausalLM", target=HybridModel, model_type="apertus1p5_text"
)
class Apertus1p5TextBridge(ApertusBridge):
    """Convert the native Apertus 1.5 text model, retaining its full input vocabulary."""

    def text_only_pretrained(self, hf_pretrained: PreTrainedCausalLM) -> PreTrainedCausalLM:
        """Keep an already-native text checkpoint's config and weights unchanged."""
        hf_pretrained._text_only = True
        return hf_pretrained

    @classmethod
    def megatron_to_hf_config(cls, model_config: ApertusModelConfig) -> dict:
        """Export the independently sized text output head."""
        result = super().megatron_to_hf_config(model_config)
        result["output_vocab_size"] = (
            model_config.output_vocab_size
            if model_config.output_vocab_size != model_config.vocab_size
            else None
        )
        return result


@MegatronModelBridge.register_bridge(
    source="Apertus1p5ForConditionalGeneration", target=HybridModel, model_type="apertus1p5"
)
class Apertus1p5Bridge(Apertus1p5TextBridge):
    """Route explicit text-only imports to the native text bridge."""

    def hf_config_to_model_config_kwargs(self, hf_config):
        """Require an explicit language-model selection before model construction."""
        raise ValueError("Apertus 1.5 requires AutoBridge.from_hf_pretrained(..., text_only=True).")

    def text_only_pretrained(self, hf_pretrained: PreTrainedCausalLM) -> PreTrainedCausalLM:
        """Project config and lazy state together, then let AutoBridge redispatch."""
        config = deepcopy(hf_pretrained.config.text_config)
        config.architectures = ["Apertus1p5TextForCausalLM"]
        config.tie_word_embeddings = hf_pretrained.config.tie_word_embeddings
        if config.dtype is None:
            config.dtype = hf_pretrained.config.dtype
        if hasattr(config, "auto_map"):
            del config.auto_map
        kwargs = dict(hf_pretrained.init_kwargs)
        if kwargs.get("subfolder"):
            raise ValueError("Use a local checkpoint directory for text-only subfolder imports.")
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
            SafeTensorsStateSource(
                hf_pretrained.model_name_or_path,
                revision=revision,
                key_prefix_map={"model.language_model.": "model.", "lm_head.": "lm_head."},
                hub_kwargs={
                    name: kwargs[name]
                    for name in ("token", "cache_dir", "local_files_only", "force_download")
                    if name in kwargs
                },
            )
        )
        text._processor = None
        text._image_processor = None
        text.custom_file_patterns = []
        return text
