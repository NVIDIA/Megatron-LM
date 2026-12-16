# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import base64
import json
from types import SimpleNamespace

from megatron.core.tokenizers.text.libraries import tiktoken_tokenizer
from megatron.core.tokenizers.text.libraries.tiktoken_tokenizer import TikTokenTokenizer


class _FakeEncoding:
    def __init__(self, name, pat_str, mergeable_ranks, special_tokens):
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = special_tokens
        self._id_to_bytes = {idx: token for token, idx in mergeable_ranks.items()}

    def encode_single_token(self, token):
        token_bytes = token.encode("utf-8")
        if token_bytes in self.mergeable_ranks:
            return self.mergeable_ranks[token_bytes]
        return self.special_tokens[token]

    def decode_single_token_bytes(self, token_id):
        return self._id_to_bytes[token_id]


def test_tiktoken_ids_are_not_shifted_twice(tmp_path, monkeypatch):
    vocab = [
        {
            "rank": i,
            "token_bytes": base64.b64encode(bytes([i])).decode("ascii"),
            "token_str": chr(i),
        }
        for i in range(4)
    ]
    vocab_path = tmp_path / "tokenizer.json"
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
    monkeypatch.setattr(
        tiktoken_tokenizer, "tiktoken", SimpleNamespace(Encoding=_FakeEncoding), raising=False
    )

    tokenizer = TikTokenTokenizer(str(vocab_path), num_special_tokens=7, vocab_size=11)

    assert set(tokenizer.decoder) == set(range(11))
    assert tokenizer.decoder[7] == bytes([0])
    assert set(tokenizer.inv_vocab) == set(range(11))
    assert tokenizer.token_to_id(chr(0)) == 7
