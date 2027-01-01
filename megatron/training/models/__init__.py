# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from megatron.training.models.base import ModelBuilder, ModelConfig, Serializable, compose_hooks
from megatron.training.models.bert import BertModelConfig
from megatron.training.models.dist_utils import (
    build_virtual_pipeline_stages,
    unimodal_build_distributed_models,
)
from megatron.training.models.distillation import DistillationConfig
from megatron.training.models.gpt import GPTModelBuilder, GPTModelConfig
from megatron.training.models.hybrid import HybridModelBuilder, HybridModelConfig
from megatron.training.models.llava import LLaVAModelConfig
from megatron.training.models.mimo import MimoBuildConfig
from megatron.training.models.t5 import T5ModelConfig
from megatron.training.models.transforms import ModelTransformConfig

MambaModelConfig = HybridModelConfig
MambaModelBuilder = HybridModelBuilder

_MULTIMODAL_MODEL_ATTRS = ("freeze_vision_model", "vision_config", "vision", "image_token_index")


def is_text_model_config(model_config: object) -> bool:
    """Return whether ``model_config`` is a text-only GPT or Hybrid model config.

    Accepts stock ``GPTModelConfig`` / ``HybridModelConfig`` and text Bridge subclasses
    (e.g. ``BridgeGPTModelConfig``, ``BridgeHybridModelConfig``,
    ``Qwen35HybridModelConfig``) while rejecting multimodal / VLM subclasses that declare
    vision fields on the model or transformer config.
    """
    if not isinstance(model_config, (GPTModelConfig, HybridModelConfig)):
        return False
    transformer = getattr(model_config, "transformer", None)
    return not any(
        hasattr(owner, attr)
        for owner in (model_config, transformer)
        if owner is not None
        for attr in _MULTIMODAL_MODEL_ATTRS
    )


__all__ = [
    "DistillationConfig",
    "ModelTransformConfig",
    "ModelBuilder",
    "ModelConfig",
    "BertModelConfig",
    "T5ModelConfig",
    "LLaVAModelConfig",
    "MimoBuildConfig",
    "Serializable",
    "compose_hooks",
    "build_virtual_pipeline_stages",
    "unimodal_build_distributed_models",
    "HybridModelConfig",
    "HybridModelBuilder",
    "MambaModelConfig",
    "MambaModelBuilder",
    "GPTModelConfig",
    "GPTModelBuilder",
    "is_text_model_config",
]
