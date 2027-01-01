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

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0. Source:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b690617f90af2419fcaf372dd31dda4a5712ce90/src/megatron/bridge/models/inkling/data/tokenizer.py

"""Megatron-Core tokenizer for Inkling2 text pretraining.

The ``thinkingmachines/Inkling-2-Small`` tokenizer configuration names the chat template's
end-of-turn token, ``<|content_model_end_sampling|>``, as EOS and assigns no BOS. Pretraining
datasets end every document with the tokenizer's EOS, so ``Inkling2MegatronTokenizer`` loads the
release's Hugging Face tokenizer with ``<|begin_of_text|>`` as BOS and ``<|endoftext|>`` as EOS,
the roles Megatron Bridge's Inkling2 tokenizer assigns. Recipes select it through Megatron-Core's
tokenizer metadata: ``cfg.tokenizer.metadata_path = inkling2_tokenizer_metadata()``.
"""

from typing import Any

from megatron.core.tokenizers.text.libraries.abstract_tokenizer import MegatronTokenizerTextAbstract
from megatron.core.tokenizers.text.text_tokenizer import MegatronTokenizerText

# Both tokens are in the release's vocabulary; its configuration assigns neither role.
INKLING2_BOS_TOKEN = "<|begin_of_text|>"
INKLING2_EOS_TOKEN = "<|endoftext|>"


class Inkling2MegatronTokenizer(MegatronTokenizerText):
    """Inkling2's Hugging Face tokenizer with <|begin_of_text|> as BOS and <|endoftext|> as EOS."""

    def _restore_model(self, **kwargs: Any) -> MegatronTokenizerTextAbstract:
        """Load the Hugging Face tokenizer with the BOS and EOS roles.

        Raises:
            ValueError: If the tokenizer is not a Hugging Face one, or if its vocabulary lacks the
                role tokens, so that assigning the roles added tokens.
        """
        if self.library != "huggingface":
            raise ValueError(
                "Inkling2MegatronTokenizer loads a Hugging Face tokenizer, "
                f"not a {self.library!r} one."
            )
        tokenizer = super()._restore_model(
            **{**kwargs, "bos_token": INKLING2_BOS_TOKEN, "eos_token": INKLING2_EOS_TOKEN}
        )
        if tokenizer.vocab_size != tokenizer.original_vocab_size:
            added = tokenizer.vocab_size - tokenizer.original_vocab_size
            raise ValueError(
                f"{INKLING2_BOS_TOKEN} and {INKLING2_EOS_TOKEN} must already be in the tokenizer's "
                f"vocabulary; assigning their roles added {added} tokens."
            )
        return tokenizer


def inkling2_tokenizer_metadata() -> dict[str, str]:
    """Return tokenizer metadata that loads a Hugging Face tokenizer as Inkling2MegatronTokenizer.

    ``TokenizerConfig.metadata_path`` takes this metadata in place of a path to a metadata file.
    """
    return {
        "library": "huggingface",
        "class_path": __name__,
        "class_name": Inkling2MegatronTokenizer.__name__,
    }


__all__ = [
    "INKLING2_BOS_TOKEN",
    "INKLING2_EOS_TOKEN",
    "Inkling2MegatronTokenizer",
    "inkling2_tokenizer_metadata",
]
