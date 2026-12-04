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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/glm_moe_dsa/glm5_config.py
# (``GLM5ModelBuilder``).
# Source license: Apache-2.0.

"""Model builder for the GLM-5 DSA family."""

from megatron.bridge.models.glm_moe_dsa.modeling_glm5.hybrid_stack import glm_hybrid_stack_spec
from megatron.bridge.models.hybrid.hybrid_builder import BridgeHybridModelBuilder
from megatron.core.transformer.spec_utils import ModuleSpec


class GLM5ModelBuilder(BridgeHybridModelBuilder):
    """Build GLM-5 stages from GLM's Hybrid stack spec.

    The spec isolates DSA index-sharing state per forward and replays a whole stage on
    recomputation. The builder uses it regardless of ``hybrid_stack_spec``.
    """

    def _resolve_hybrid_stack_spec(self) -> ModuleSpec:
        """Return GLM's Hybrid stack spec."""
        return glm_hybrid_stack_spec(self._model_config)


__all__ = ["GLM5ModelBuilder"]
