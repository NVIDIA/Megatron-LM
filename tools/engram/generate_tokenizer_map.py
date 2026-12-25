# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Parts of this file are adapted from DeepSeek Engram (engram_demo_v1.py),
# https://github.com/deepseek-ai/Engram at revision fb7f84a21f91223715394a33a1dc24bbfb7f788e,
# licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

"""Generate a deterministic offline tokenizer compression artifact for Engram."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Protocol

import numpy as np

# Keep the utility runnable in a tokenizer-only environment. Model code validates these stable
# wire-format constants independently and does not need to be imported here.
TOKENIZER_MAP_FORMAT = "megatron-engram-token-map"
TOKENIZER_MAP_VERSION = 1


class _Normalizer(Protocol):
    """Only text normalization is needed to build the map."""

    def normalize_str(self, text: str, /) -> str: ...


class _Tokenizer(Protocol):
    """Token access used by the offline map builder."""

    def __len__(self) -> int: ...

    def decode(self, token_ids: list[int], /, *, skip_special_tokens: bool) -> str: ...

    def convert_ids_to_tokens(self, token_id: int, /) -> str | None: ...


def build_normalizer() -> _Normalizer:
    """Build the exact official Engram compressed-token normalizer."""
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    return normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )


def build_remap(tokenizer: _Tokenizer) -> tuple[list[int], int]:
    """Build the official first-occurrence canonical-ID projection."""
    normalizer = build_normalizer()
    key_to_new: dict[str | None, int] = {}
    remap = []
    for token_id in range(len(tokenizer)):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if "�" in text:
            key = tokenizer.convert_ids_to_tokens(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        if key not in key_to_new:
            key_to_new[key] = len(key_to_new)
        remap.append(key_to_new[key])
    return remap, len(key_to_new)


def build_layer_multipliers(
    compressed_vocab_size: int, layer_ids: list[int], max_ngram_order: int, hash_seed: int
) -> dict[str, list[int]]:
    """Generate the official NumPy-PCG64 odd multipliers."""
    max_long = np.iinfo(np.int64).max
    half_bound = max(1, int(max_long // compressed_vocab_size) // 2)
    result = {}
    for layer_id in layer_ids:
        generator = np.random.default_rng(int(hash_seed + 10007 * layer_id))
        values = generator.integers(low=0, high=half_bound, size=(max_ngram_order,), dtype=np.int64)
        result[str(layer_id)] = [int(value) for value in values * 2 + 1]
    return result


def parse_args() -> argparse.Namespace:
    """Parse tokenizer-map generation arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, help="Hugging Face tokenizer name or path")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--layer-ids", required=True, type=int, nargs="+")
    parser.add_argument("--max-ngram-order", type=int, default=3)
    parser.add_argument("--hash-seed", type=int, default=0)
    parser.add_argument("--pad-token-id", type=int, required=True)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help=(
            "Allow custom code from the Hugging Face tokenizer repository. Pass it only when "
            "the training run that reads the artifact loads its tokenizer the same way."
        ),
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Hugging Face Hub revision of the tokenizer, for example a commit SHA.",
    )
    parser.add_argument(
        "--padded-vocab-size",
        type=int,
        default=None,
        help=(
            "Optional Megatron padded vocabulary size. Added dummy IDs map to the compressed "
            "pad ID and therefore do not change the official hash multipliers."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Generate the artifact without importing tokenizer code in model execution."""
    args = parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=args.trust_remote_code, revision=args.revision
    )
    remap, compressed_vocab_size = build_remap(tokenizer)
    if not 0 <= args.pad_token_id < len(remap):
        raise ValueError(f"pad-token-id must be in [0, {len(remap)}), got {args.pad_token_id}.")
    tokenizer_vocab_size = len(remap)
    padded_vocab_size = args.padded_vocab_size or tokenizer_vocab_size
    if padded_vocab_size < tokenizer_vocab_size:
        raise ValueError(
            "padded-vocab-size cannot be smaller than the tokenizer vocabulary; "
            f"got {padded_vocab_size} and {tokenizer_vocab_size}."
        )
    remap.extend([remap[args.pad_token_id]] * (padded_vocab_size - tokenizer_vocab_size))
    artifact = {
        "format": TOKENIZER_MAP_FORMAT,
        "version": TOKENIZER_MAP_VERSION,
        "tokenizer_name_or_path": args.tokenizer,
        "source_vocab_size": padded_vocab_size,
        "tokenizer_vocab_size": tokenizer_vocab_size,
        "compressed_vocab_size": compressed_vocab_size,
        "normalization": "NFKC+NFD+StripAccents+Lowercase+WhitespaceCollapse",
        "pad_token_id": args.pad_token_id,
        "compressed_pad_token_id": remap[args.pad_token_id],
        "max_ngram_order": args.max_ngram_order,
        "hash_seed": args.hash_seed,
        "layer_ids": args.layer_ids,
        "layer_multipliers": build_layer_multipliers(
            compressed_vocab_size, args.layer_ids, args.max_ngram_order, args.hash_seed
        ),
        "remap": remap,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as output_file:
        json.dump(artifact, output_file, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        output_file.write("\n")


if __name__ == "__main__":
    main()
