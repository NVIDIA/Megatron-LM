# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/collators/registry.py
# Source license: Apache-2.0.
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

"""Lazy resolution of model-owned VLM collators by HF processor type."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from typing import Any


@dataclass(frozen=True)
class _ModelCollateSpec:
    module_name: str
    symbol_name: str
    always_use_model_collate: bool = False


# Model-owned registrations are added alongside their recipe/model ports.
_MODEL_COLLATE_SPECS: dict[str, _ModelCollateSpec] = {
    "Exaone4_5_Processor": _ModelCollateSpec(
        "megatron.bridge.models.exaone.exaone45.exaone45_collate", "exaone45_collate_fn"
    ),
    "Gemma4Processor": _ModelCollateSpec(
        "megatron.bridge.models.gemma.gemma_vl.gemma4_vl_collate", "gemma4_vl_collate_fn"
    ),
    # Inkling2's processor renders the reference framing token by token instead of a chat template.
    "Inkling2Processor": _ModelCollateSpec(
        "megatron.bridge.models.inkling.inkling2.inkling2_collate",
        "inkling2_collate_fn",
        always_use_model_collate=True,
    ),
    "MuseGlimmerProcessor": _ModelCollateSpec(
        "megatron.bridge.models.muse.muse_glimmer.muse_glimmer_collate", "muse_glimmer_collate_fn"
    ),
    # Muse Spark Open shares Muse Glimmer's chat markers and THW-grid image inputs.
    "MuseSparkProcessor": _ModelCollateSpec(
        "megatron.bridge.models.muse.muse_glimmer.muse_glimmer_collate", "muse_glimmer_collate_fn"
    ),
    # Nemotron-3 Nano Omni checkpoints ship this processor as remote code.
    "NemotronH_Nano_Omni_Reasoning_V3Processor": _ModelCollateSpec(
        "megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_collate",
        "nemotron_omni_vlm_collate_fn",
        always_use_model_collate=True,
    ),
    # Qwen3.5-VL checkpoints ship the Qwen3-VL processor.
    "Qwen3VLProcessor": _ModelCollateSpec(
        "megatron.bridge.models.qwen.qwen35.qwen35_vl_collate", "qwen2_5_collate_fn"
    ),
}


def always_use_model_collate(processor_type: str) -> bool:
    """Return whether a processor must always use its model-owned collator."""
    spec = _MODEL_COLLATE_SPECS.get(processor_type)
    return spec is not None and spec.always_use_model_collate


@lru_cache(maxsize=None)
def resolve_model_collate(processor_type: str) -> Callable[..., dict[str, Any]]:
    """Resolve a model-owned collator without importing unrelated model modules."""
    try:
        spec = _MODEL_COLLATE_SPECS[processor_type]
    except KeyError as error:
        raise ValueError(
            f"No VLM collate function is registered for processor type '{processor_type}'. "
            "Register a model-owned collator or pass a collate function explicitly."
        ) from error
    collate = getattr(import_module(spec.module_name), spec.symbol_name)
    if not callable(collate):
        raise TypeError(
            f"Registered collator {spec.module_name}.{spec.symbol_name} is not callable."
        )
    return collate
