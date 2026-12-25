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

# The type names and indexer/vision defaults below follow the Qwen4-MoE configs of
# https://github.com/huggingface/transformers/blob/7244d1e8328506e650b7d40a28312dcf29d77594/src/transformers/models/qwen4_moe/modular_qwen4_moe.py
# so that a config resolves identically with and without native support.
# Source license: Apache-2.0.

"""Hugging Face config types for Qwen4-MoE on Transformers releases that predate it.

Transformers 5.26 introduced ``qwen4_moe`` (Qwen4-35B-A3B) as thin subclasses of
``qwen4_exp``: the model computation is shared; the type names and a few config
defaults differ. Earlier releases cannot parse a ``qwen4_moe`` ``config.json``.

Importing this module registers equivalent config types with ``AutoConfig`` when the
installed Transformers lacks them, which is all the Bridge needs to read the config and
convert weights. Loading the Hugging Face *model* still requires Transformers >= 5.26.

The checkpoint's multi-token-prediction head is not bridged. Its settings stay as the
raw ``mtp`` and ``mtp_num_hidden_layers`` attributes here; Transformers >= 5.26 also
normalizes them into ``num_mtp_layers`` and ``mtp_layer_types`` and accepts both forms.
"""

from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

QWEN4_MOE_MODEL_TYPE = "qwen4_moe"
QWEN4_MOE_TEXT_MODEL_TYPE = "qwen4_moe_text"
QWEN4_MOE_VISION_MODEL_TYPE = "qwen4_moe_vision"

# Whether this module, rather than Transformers, supplies the Qwen4-MoE config types.
USES_COMPAT_CONFIGS = False

if QWEN4_MOE_MODEL_TYPE not in CONFIG_MAPPING:
    try:
        from huggingface_hub.dataclasses import strict
        from transformers.models.qwen4_exp.configuration_qwen4_exp import (
            Qwen4ExpConfig,
            Qwen4ExpTextConfig,
            Qwen4ExpVisionConfig,
        )
    except ImportError:
        # Without Qwen4-Exp there is nothing to derive from; AutoConfig then reports the
        # unknown model type itself.
        pass
    else:

        @strict
        class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
            """Language config of Qwen4-MoE; sparse attention is on unless configured off."""

            model_type = QWEN4_MOE_TEXT_MODEL_TYPE

            indexer_n_heads: int = 4
            indexer_kv_heads: int = 1
            indexer_head_dim: int = 256
            indexer_budget: int = 2048
            indexer_compress_ratio: int = 4

        @strict
        class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
            """Vision config of Qwen4-MoE."""

            model_type = QWEN4_MOE_VISION_MODEL_TYPE

            out_hidden_size: int = 2048

        @strict
        class Qwen4MoeConfig(Qwen4ExpConfig):
            """Vision-language config of Qwen4-MoE."""

            model_type = QWEN4_MOE_MODEL_TYPE
            sub_configs_defaults = {
                "vision_config": Qwen4MoeVisionConfig,
                "text_config": Qwen4MoeTextConfig,
            }

        AutoConfig.register(QWEN4_MOE_TEXT_MODEL_TYPE, Qwen4MoeTextConfig)
        AutoConfig.register(QWEN4_MOE_VISION_MODEL_TYPE, Qwen4MoeVisionConfig)
        AutoConfig.register(QWEN4_MOE_MODEL_TYPE, Qwen4MoeConfig)
        USES_COMPAT_CONFIGS = True
