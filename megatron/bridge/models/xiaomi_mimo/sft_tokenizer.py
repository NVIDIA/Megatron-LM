# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""xiaomi-mimo chat rendering with assistant-only SFT targets, including tool calls."""

import numpy as np

from megatron.core.tokenizers.text import MegatronTokenizerText
from megatron.core.tokenizers.text.libraries.sft_tokenizer import IGNORE_INDEX, SFTTokenizer


class XiaomiMiMoMaskedTokenizer(SFTTokenizer):
    """Annotate the native assistant macro without changing its rendered text."""

    def __init__(self, tokenizer_path, prompt_format="default", use_gigatoken=False):
        if prompt_format != "default" or use_gigatoken:
            raise ValueError("xiaomi-mimo SFT uses its native HF template and tokenizer")
        super().__init__(tokenizer_path, prompt_format, use_gigatoken=False)
        self.native_template = self._hf_tokenizer.chat_template
        marker = "{%- macro render_assistant_message(message) -%}"
        if self.native_template.count(marker) != 1:
            raise ValueError("Expected the xiaomi-mimo render_assistant_message template macro")
        start = self.native_template.index(marker) + len(marker)
        end = self.native_template.index("{%- endmacro -%}", start)
        self.mask_template = (
            self.native_template[:start]
            + "{% generation %}"
            + self.native_template[start:end]
            + "{% endgeneration %}"
            + self.native_template[end:]
        )

    def tokenize_conversation(self, conversation, return_target, add_generation_prompt):
        kwargs = dict(add_generation_prompt=add_generation_prompt)
        native = self._hf_tokenizer.apply_chat_template(
            conversation, chat_template=self.native_template, tokenize=False, **kwargs
        )
        rendered = self._hf_tokenizer.apply_chat_template(
            conversation, chat_template=self.mask_template, tokenize=False, **kwargs
        )
        if native != rendered:
            raise ValueError("Assistant-mask annotations changed native chat rendering")
        encoded = self._hf_tokenizer.apply_chat_template(
            conversation,
            chat_template=self.mask_template,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
            **kwargs,
        )
        tokens = np.asarray(encoded["input_ids"], dtype=np.int64)
        assistant = np.asarray(encoded["assistant_masks"], dtype=bool)
        if tokens.ndim != 1 or tokens.shape != assistant.shape:
            raise ValueError("Expected one token-aligned assistant mask")
        if not return_target:
            return tokens
        if not assistant.any():
            raise ValueError("Conversation contains no supervised assistant tokens")
        target = np.where(assistant, tokens, IGNORE_INDEX)
        return tokens, target


class XiaomiMiMoSFTTokenizer(MegatronTokenizerText):
    """Select the model-owned tokenizer through native tokenizer metadata."""

    def _restore_model(self, **kwargs):
        return XiaomiMiMoMaskedTokenizer(self.path, **kwargs)
