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

"""Inkling2MegatronTokenizer assigns the BOS and EOS roles the release's tokenizer configuration leaves elsewhere."""

from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from megatron.bridge.models.inkling.inkling2.inkling2_tokenizer import (
    INKLING2_BOS_TOKEN,
    INKLING2_EOS_TOKEN,
    Inkling2MegatronTokenizer,
    inkling2_tokenizer_metadata,
)
from megatron.core.tokenizers import MegatronTokenizer
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.training.config import TokenizerConfig

pytestmark = pytest.mark.unit

END_SAMPLING = "<|content_model_end_sampling|>"


def _save_tokenizer(path, specials):
    """Save a word-level tokenizer configured like the release: EOS is the end-of-turn token, PAD <|endoftext|>."""
    vocab = {token: index for index, token in enumerate(["[UNK]", "hello", "world", *specials])}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        eos_token=END_SAMPLING,
        pad_token=INKLING2_EOS_TOKEN,
    ).save_pretrained(path)
    return vocab


def test_tokenizer_ends_documents_with_endoftext(tmp_path):
    vocab = _save_tokenizer(tmp_path, [INKLING2_EOS_TOKEN, END_SAMPLING, INKLING2_BOS_TOKEN])
    tokenizer = MegatronTokenizer.from_pretrained(
        tokenizer_path=str(tmp_path),
        metadata_path=inkling2_tokenizer_metadata(),
        trust_remote_class=True,
    )
    assert type(tokenizer) is Inkling2MegatronTokenizer
    assert tokenizer.eod == tokenizer.eos_id == vocab[INKLING2_EOS_TOKEN]
    assert tokenizer.bos == vocab[INKLING2_BOS_TOKEN]
    # Both roles reuse vocabulary tokens, so the vocabulary keeps its size.
    assert tokenizer.vocab_size == len(vocab)
    assert tokenizer.pad == vocab[INKLING2_EOS_TOKEN]

    # The release's own configuration would end every document with the end-of-turn token.
    stock = build_tokenizer(
        TokenizerConfig(tokenizer_type="HuggingFaceTokenizer", tokenizer_model=str(tmp_path))
    )
    assert stock.eod == vocab[END_SAMPLING] and stock.bos is None


def test_recipe_tokenizer_config_selects_the_class(tmp_path):
    vocab = _save_tokenizer(tmp_path, [INKLING2_EOS_TOKEN, END_SAMPLING, INKLING2_BOS_TOKEN])
    config = TokenizerConfig(
        tokenizer_type="HuggingFaceTokenizer",
        tokenizer_model=str(tmp_path),
        metadata_path=inkling2_tokenizer_metadata(),
        trust_remote_class=True,
    )
    tokenizer = build_tokenizer(config)
    assert type(tokenizer) is Inkling2MegatronTokenizer
    assert tokenizer.eod == vocab[INKLING2_EOS_TOKEN]


def test_tokenizer_rejects_a_vocabulary_without_the_role_tokens(tmp_path):
    _save_tokenizer(tmp_path, [INKLING2_EOS_TOKEN, END_SAMPLING])
    with pytest.raises(ValueError, match="must already be in the tokenizer's vocabulary"):
        MegatronTokenizer.from_pretrained(
            tokenizer_path=str(tmp_path),
            metadata_path=inkling2_tokenizer_metadata(),
            trust_remote_class=True,
        )


def test_tokenizer_loads_only_hugging_face_tokenizers(tmp_path):
    _save_tokenizer(tmp_path, [INKLING2_EOS_TOKEN, END_SAMPLING, INKLING2_BOS_TOKEN])
    metadata = {**inkling2_tokenizer_metadata(), "library": "sentencepiece"}
    with pytest.raises(ValueError, match="loads a Hugging Face tokenizer"):
        MegatronTokenizer.from_pretrained(
            tokenizer_path=str(tmp_path), metadata_path=metadata, trust_remote_class=True
        )


HF_ID = "thinkingmachines/Inkling-2-Small"
# A release revision whose tokenizer configuration sets EOS and PAD (Hub commit "Set the eos and pad tokens").
RELEASE_REVISION = "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
RELEASE_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


@pytest.fixture
def release_tokenizer():
    """The release's tokenizer from the local Hugging Face cache, never the network; skip when it is not cached."""
    from huggingface_hub import snapshot_download

    try:
        path = snapshot_download(
            HF_ID,
            revision=RELEASE_REVISION,
            allow_patterns=list(RELEASE_TOKENIZER_FILES),
            local_files_only=True,
        )
    except Exception as error:  # pylint: disable=broad-exception-caught
        pytest.skip(
            f"{HF_ID} at {RELEASE_REVISION[:8]} is not in the local Hugging Face cache: {error}"
        )
    if not all((Path(path) / name).is_file() for name in RELEASE_TOKENIZER_FILES):
        pytest.skip(f"The cached {HF_ID} snapshot lacks the tokenizer files")
    return path


def test_release_tokenizer_roles_match_bridge(release_tokenizer):
    tokenizer = MegatronTokenizer.from_pretrained(
        tokenizer_path=release_tokenizer,
        metadata_path=inkling2_tokenizer_metadata(),
        trust_remote_class=True,
    )
    # As Bridge's Inkling2 tokenizer: EOD and PAD <|endoftext|>, BOS <|begin_of_text|>, no added tokens.
    assert (tokenizer.eod, tokenizer.pad, tokenizer.bos) == (199999, 199999, 200028)
    assert tokenizer.vocab_size == 200058

    # The release's own configuration names <|content_model_end_sampling|> as EOS.
    stock = build_tokenizer(
        TokenizerConfig(tokenizer_type="HuggingFaceTokenizer", tokenizer_model=release_tokenizer)
    )
    assert stock.eod == 200006
