# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Engram map utility can also be used by converters without tokenizer packages."""

import runpy
import sys
from typing import get_type_hints

import pytest


def test_annotations_and_multipliers_without_tokenizer_packages(monkeypatch):
    name = "tools.engram.generate_tokenizer_map"
    monkeypatch.delitem(sys.modules, name, raising=False)
    for package in ("tokenizers", "transformers"):
        monkeypatch.setitem(sys.modules, package, None)
    tool = runpy.run_module(name)
    assert callable(get_type_hints(tool["build_normalizer"])["return"].normalize_str)
    assert callable(get_type_hints(tool["build_remap"])["tokenizer"].decode)
    assert len(tool["build_layer_multipliers"](32, [1], 3, 0)["1"]) == 3


def test_official_tokenizer_compression_uses_first_normalized_occurrence():
    pytest.importorskip("tokenizers")
    from tools.engram.generate_tokenizer_map import build_remap

    class Tokenizer:
        tokens = ["É", "é", " \t\n", " ", "", "�"]

        def __len__(self):
            return len(self.tokens)

        def decode(self, token_ids, *, skip_special_tokens):
            assert not skip_special_tokens
            (token_id,) = token_ids
            return self.tokens[token_id]

        def convert_ids_to_tokens(self, token_id):
            assert token_id == 5
            return "raw-invalid"

    assert build_remap(Tokenizer()) == ([0, 0, 1, 1, 2, 3], 4)
