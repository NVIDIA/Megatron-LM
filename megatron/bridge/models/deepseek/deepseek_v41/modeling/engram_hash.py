# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# The table layout, hash multipliers and token normalization follow DeepSeek's reference
# implementation, since they decide which row of a released table every n-gram reads:
# https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py
# Source license: MIT (Copyright (c) 2023 DeepSeek); see LICENSE.deepseek in this directory.

"""Constants of the DeepSeek-V4.1 Engram n-gram hash: table sizes, multipliers and token map.

All of them derive from the model config and the tokenizer, so none is a checkpoint tensor.
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch

_MILLER_RABIN_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
"""Witnesses that make Miller-Rabin exact for every integer below 3.3e24."""


def is_prime(value: int) -> bool:
    """Exact primality test for 64-bit integers."""
    if value < 2:
        return False
    for base in _MILLER_RABIN_BASES:
        if value % base == 0:
            return value == base
    odd, twos = value - 1, 0
    while odd % 2 == 0:
        odd //= 2
        twos += 1
    for base in _MILLER_RABIN_BASES:
        witness = pow(base, odd, value)
        if witness in (1, value - 1):
            continue
        for _ in range(twos - 1):
            witness = witness * witness % value
            if witness == value - 1:
                break
        else:
            return False
    return True


def engram_table_sizes(
    num_engram_layers: int, max_ngram_size: int, n_heads: int, vocab_size: int
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Prime row counts of every hash table, indexed ``[engram layer][n-gram order][head]``.

    Each (n-gram order, head) pair of each layer owns one table. The primes are the smallest
    ones from ``vocab_size`` upward that no earlier table of any layer uses, restarting at
    ``vocab_size`` for every n-gram order.

    Args:
        num_engram_layers: Number of layers that carry an Engram.
        max_ngram_size: Longest n-gram; orders 2 to ``max_ngram_size`` are hashed.
        n_heads: Hash heads per n-gram order.
        vocab_size: Lower bound of every table size.
    """
    used: set[int] = set()
    layers = []
    for _ in range(num_engram_layers):
        orders = []
        for _ in range(max_ngram_size - 1):
            sizes, candidate = [], vocab_size - 1
            for _ in range(n_heads):
                candidate += 1
                while candidate in used or not is_prime(candidate):
                    candidate += 1
                used.add(candidate)
                sizes.append(candidate)
            orders.append(tuple(sizes))
        layers.append(tuple(orders))
    return tuple(layers)


def engram_hash_multipliers(
    layer_id: int, max_ngram_size: int, compressed_vocab_size: int
) -> tuple[int, ...]:
    """Odd multipliers of one Engram layer, one per lookback distance.

    They are drawn from a generator seeded by the released (logical) layer ID, and bounded so
    that a compressed token ID times a multiplier stays inside int64.

    Args:
        layer_id: Zero-based logical block that hosts the Engram.
        max_ngram_size: Longest n-gram, which is also the number of multipliers.
        compressed_vocab_size: Size of the compressed token ID space.
    """
    bound = max(1, (np.iinfo(np.int64).max // compressed_vocab_size) // 2)
    generator = np.random.default_rng(10007 * layer_id)
    values = generator.integers(low=0, high=bound, size=(max_ngram_size,), dtype=np.int64)
    return tuple(int(value) for value in values * 2 + 1)


def build_compressed_token_map(tokenizer: Any) -> tuple[list[int], int]:
    """Map every token ID onto a smaller ID space in which tokens that normalize alike coincide.

    N-grams are hashed over these compressed IDs, so " The", "the" and "THE" hash the same way.

    Args:
        tokenizer: A Hugging Face fast tokenizer (it must expose ``backend_tokenizer``).

    Returns:
        The lookup, indexed by token ID, and the size of the compressed ID space. The hash
        multipliers derive from that size.
    """
    from tokenizers import Regex, normalizers

    # A private-use character keeps a token that is exactly one space from being stripped to
    # the empty string, where it would merge with unrelated tokens.
    sentinel = ""
    normalizer = normalizers.Sequence(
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

    backend = tokenizer.backend_tokenizer
    key_to_compressed: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "�" in text:
            # A partial UTF-8 byte token has nothing to normalize; key it by its raw form.
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        lookup[token_id] = key_to_compressed.setdefault(key, len(key_to_compressed))
    return lookup, len(key_to_compressed)


def load_token_map(path: str | Path) -> torch.Tensor:
    """Read a compressed token map saved as a one-dimensional integer tensor.

    Args:
        path: A ``.pt`` file written with ``torch.save``.

    Returns:
        The map as an int64 tensor on the CPU.

    Raises:
        ValueError: If the file does not hold a non-empty, non-negative 1-D integer tensor.
    """
    token_map = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(token_map, torch.Tensor)
        or token_map.ndim != 1
        or token_map.numel() == 0
        or token_map.dtype not in (torch.int32, torch.int64)
        or int(token_map.min()) < 0
    ):
        raise ValueError(f"{path} must hold a non-empty 1-D tensor of non-negative token IDs.")
    return token_map.long()
