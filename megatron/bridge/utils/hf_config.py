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

# Adapted from _ConfigContainerBase in
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/training/utils/config_utils.py
# Source license: Apache-2.0.

"""Serialize Hugging Face configs that builder configs hold, such as vision sub-configs."""

from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from typing import Any

from transformers import PretrainedConfig

from megatron.training.config.utils import serialize_value


def serialize_hf_config(value: Any) -> Any:
    """Serialize a config field that may hold a Hugging Face config.

    A Hugging Face config becomes a mapping with its class as ``_target_``, which
    ``ModelConfig.from_dict()`` rebuilds. Any other value goes through
    ``serialize_value()``.
    """
    if isinstance(value, PretrainedConfig):
        return _hf_config_to_dict(value, include_target=True)
    return serialize_value(value)


def _hf_config_to_dict(value: PretrainedConfig, *, include_target: bool) -> dict[str, Any]:
    """Convert a Hugging Face config, reading raw field values rather than properties.

    Some configs (for example ``Gemma4TextConfig``) raise when a per-layer field is read for
    the whole model, so the top-level config is read from its stored values.
    """
    result: dict[str, Any] = {}
    if include_target:
        result["_target_"] = f"{value.__class__.__module__}.{value.__class__.__qualname__}"

    if include_target and is_dataclass(value):
        field_names = {
            field.name for field in dataclass_fields(value) if not field.name.startswith("_")
        }
        raw_values = vars(value)
        config_items = [
            (
                field.name,
                (
                    raw_values[field.name]
                    if field.name in raw_values
                    else object.__getattribute__(value, field.name)
                ),
            )
            for field in dataclass_fields(value)
            if not field.name.startswith("_")
        ]
        # Runtime normalization may add self-aliases that are not constructor state.
        config_items.extend(
            (key, item)
            for key, item in vars(value).items()
            if not key.startswith("_") and key not in field_names and item is not value
        )
    else:
        config_items = (
            (key, item) for key, item in value.to_dict().items() if not key.startswith("_")
        )

    for key, item in config_items:
        result[key] = _hf_config_value_to_dict(item)
    return result


def _hf_config_value_to_dict(value: Any) -> Any:
    if isinstance(value, PretrainedConfig):
        return _hf_config_to_dict(value, include_target=False)
    if isinstance(value, (list, tuple)):
        return [_hf_config_value_to_dict(item) for item in value]
    if isinstance(value, dict):
        return {key: _hf_config_value_to_dict(item) for key, item in value.items()}
    return serialize_hf_config(value)
