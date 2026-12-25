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

"""Megatron Bridge for Qwen4-MoE (Qwen4-35B-A3B).

Qwen4-MoE is the Qwen4-Exp architecture released under its own Hugging Face type names
(``qwen4_moe``, ``Qwen4MoeForConditionalGeneration``). Transformers implements it as
subclasses of Qwen4-Exp that change no computation, and the checkpoint uses the same
tensor names. These bridges therefore reuse the Qwen4-Exp config conversion, weight
mappings and Megatron models. Qwen4-MoE selects cuDNN indexed QSA for sparse attention.

Qwen4-35B-A3B is 10 x (3 x Gated DeltaNet + 1 x Qwen Sparse Attention) decoder layers of
width 2048, each followed by a 256-expert MoE (8 routed plus a gated shared expert), on 4
gated residual streams of rank 256. A hashed n-gram embedding of 160,003,584 x 128
weights, stored as 128 shards, feeds decoder layer 2. The conditional-generation
checkpoint adds a 27-layer vision tower.

Both input modes are bridged:

* image + text: the full checkpoint builds ``Qwen4ExpVLModel``;
* text only: ``text_only=True`` selects a standalone language checkpoint view and builds
  ``Qwen4ExpHybridModel`` without the vision tower.

For a right-padded text batch, pass a boolean ``padding_mask[B, S]`` (True for padding)
and exclude shifted padding targets from the loss. With zigzag CP, the physical row
width must be divisible by twice the CP size. MCore's default flex dispatcher with
NCCL EP keeps padding out of expert GEMMs. Explicitly selecting ``alltoall`` routes
padded rows, so their values can affect BF16 rounding for valid tokens.

The checkpoint's one-layer MTP head (``mtp.*``) is not bridged, as for Qwen4-Exp.

The release's own tokenizer is repository code built on ``tiktoken``. Transformers < 5.26
loads it only with ``trust_remote_code``, so importing takes the conventional tokenizer the
release ships in ``tokenizer-compat/`` instead, and exports keep that directory. A Hugging
Face export still saves the release tokenizer, so there it needs ``--trust-remote-code``
and the packages that code imports (``tiktoken``, ``xgrammar``).
"""

from transformers import PretrainedConfig

import megatron.bridge.models.qwen.qwen4_moe.hf_config  # noqa: F401  (registers the configs)
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpHybridModel
from megatron.bridge.models.qwen.qwen4_exp.modeling.vl_model import Qwen4ExpVLModel
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import Qwen4ExpBridge
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import Qwen4ExpModelConfig


@MegatronModelBridge.register_bridge(
    source="Qwen4MoeForConditionalGeneration", target=Qwen4ExpVLModel, model_type="qwen4_moe"
)
class Qwen4MoeBridge(Qwen4ExpBridge):
    """Bridge for the Qwen4-MoE vision-language model (Qwen4-35B-A3B).

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("Qwen/Qwen4-35B-A3B")
        >>> config = bridge.get_model_config()
    """

    TEXT_ONLY_ARCHITECTURE = "Qwen4MoeForCausalLM"
    QSA_SPARSE_BACKEND = "cudnn"
    # Exports stay importable: they keep the tokenizer get_hf_tokenizer_kwargs() selects.
    ADDITIONAL_FILE_PATTERNS = ["tokenizer-compat/*"]

    def hf_config_to_model_config(self, hf_config: PretrainedConfig) -> Qwen4ExpModelConfig:
        """Leave dispatch selection to MCore and recipe overrides for both MoE entry points."""
        config = super().hf_config_to_model_config(hf_config)
        # Qwen4-Exp pins alltoall. Clear that override before MCore finalizes the MoE config.
        config.transformer.moe_token_dispatcher_type = None
        return config

    @classmethod
    def get_hf_tokenizer_kwargs(cls) -> dict:
        """Select the release's conventional tokenizer for the Megatron checkpoint.

        It has the BPE vocabulary of the release tokenizer and needs no repository code, so
        the tokenizer saved with an imported checkpoint loads in any training environment.
        """
        return {"subfolder": "tokenizer-compat"}


@MegatronModelBridge.register_bridge(
    source="Qwen4MoeForCausalLM", target=Qwen4ExpHybridModel, model_type="qwen4_moe_text"
)
class Qwen4MoeTextBridge(Qwen4MoeBridge):
    """Bridge for text-only Qwen4-MoE checkpoints (``Qwen4MoeForCausalLM``, ``model.`` prefix)."""

    MODEL_CONFIG_CLASS = Qwen4ExpModelConfig

    def text_only_pretrained(self, hf_pretrained: PreTrainedCausalLM) -> PreTrainedCausalLM:
        """A standalone text checkpoint already contains only language weights."""
        return hf_pretrained


__all__ = ["Qwen4MoeBridge", "Qwen4MoeTextBridge"]
