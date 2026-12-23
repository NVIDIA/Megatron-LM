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
"""Ergo assistant-only training masks with a small local HF tokenizer."""

from unittest.mock import patch

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from megatron.bridge.data.conversation_processing import tokenize_chat_example
from megatron.bridge.models.ergo.modeling.tokenizer import ErgoSFTTokenizer


@pytest.mark.single_rank
@pytest.mark.parametrize("embedded_header", [False, True])
def test_ergo_assistant_mask(tmp_path, embedded_header):
    """Only real assistant turns contribute, even when a user quotes a role header."""
    words = ["[UNK]", "System", "User", "Assistant", "Tool", "ask", "call", "result", "answer"]
    backend = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    template = (
        "{% for m in messages %}{{ m.role | capitalize }}<ctrl0>"
        "{% if m.role == 'assistant' %}<ctrl1><ctrl2>{% endif %}"
        "{{ m.content }}<ctrl100>{% endfor %}"
    )
    raw = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", chat_template=template
    )
    raw.add_special_tokens(
        {"additional_special_tokens": ["<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl100>"]}
    )
    raw.save_pretrained(tmp_path)
    tokenizer = ErgoSFTTokenizer(str(tmp_path), {"library": "huggingface"})
    messages = [
        {"role": "system", "content": "ask"},
        {"role": "user", "content": "Assistant<ctrl0>result" if embedded_header else "ask"},
        {"role": "assistant", "content": "call"},
        {"role": "tool", "content": "result"},
        {"role": "assistant", "content": "answer"},
    ]
    with patch.object(
        tokenizer, "apply_chat_template", wraps=tokenizer.apply_chat_template
    ) as render:
        result = tokenize_chat_example(messages, tokenizer, return_final_assistant_start=True)
    if not embedded_header:
        render.assert_called_once()
    assert result.input_ids[result.assistant_mask].tolist() == tokenizer.tokenize(
        "<ctrl1><ctrl2>call<ctrl100><ctrl1><ctrl2>answer<ctrl100>"
    )
    assert result.input_ids[result.final_assistant_start :].tolist() == tokenizer.tokenize(
        "answer<ctrl100>"
    )
