# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Packed and unpacked chunking layout for MemT-1.0-Pro forward/commit separation."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

_ACTIVE_MEMT_LAYOUT: ContextVar[MemTLayout | None] = ContextVar("memt_active_layout", default=None)


@dataclass(frozen=True)
class MemTLayout:
    """Chunk and sample boundary metadata for one MemT microbatch.

    Under forward/commit separation, every token inside chunk ``c`` (defined by
    ``[turn_offsets[c], turn_offsets[c + 1])``) reads the memory state frozen at the
    start of chunk ``c``. If ``commit_mask[c]`` is ``True``, the chunk's tokens advance
    the sample's recurrent memory state after the chunk completes.
    """

    sample_offsets: Tensor
    turn_offsets: Tensor
    commit_mask: Tensor
    total_tokens: int
    max_turn_tokens: int
    role: Literal["student", "teacher"] = "student"
    memory_enabled: bool = True
    cp_size: int = 1
    cp_rank: int = 0
    padded_tokens: int | None = None

    def __post_init__(self) -> None:
        """Validate boundary invariants."""
        if self.role not in ("student", "teacher"):
            raise ValueError(f"MemTLayout.role must be 'student' or 'teacher', got {self.role!r}.")
        if self.sample_offsets.ndim != 1 or self.sample_offsets.numel() < 2:
            raise ValueError("sample_offsets must be a 1-D tensor with at least 2 elements.")
        if self.turn_offsets.ndim != 1 or self.turn_offsets.numel() < 2:
            raise ValueError("turn_offsets must be a 1-D tensor with at least 2 elements.")
        if self.commit_mask.ndim != 1 or self.commit_mask.numel() != self.turn_offsets.numel() - 1:
            raise ValueError("commit_mask length must equal len(turn_offsets) - 1.")
        if self.total_tokens <= 0:
            raise ValueError(f"total_tokens must be positive, got {self.total_tokens}.")
        if self.cp_size <= 0 or not 0 <= self.cp_rank < self.cp_size:
            raise ValueError(
                f"Invalid CP coordinates: cp_rank={self.cp_rank}, cp_size={self.cp_size}."
            )
        if self.padded_tokens is not None and (
            self.padded_tokens < self.total_tokens or self.padded_tokens % self.cp_size != 0
        ):
            raise ValueError(
                f"padded_tokens ({self.padded_tokens}) must be >= total_tokens "
                f"({self.total_tokens}) and divisible by cp_size ({self.cp_size})."
            )

    @property
    def effective_padded_tokens(self) -> int:
        """Return ``padded_tokens`` when set, otherwise ``total_tokens``."""
        return self.total_tokens if self.padded_tokens is None else self.padded_tokens

    def to(self, device: torch.device | str) -> MemTLayout:
        """Return a copy of this layout with all boundary tensors moved to ``device``."""
        return MemTLayout(
            sample_offsets=self.sample_offsets.to(device=device),
            turn_offsets=self.turn_offsets.to(device=device),
            commit_mask=self.commit_mask.to(device=device),
            total_tokens=self.total_tokens,
            max_turn_tokens=self.max_turn_tokens,
            role=self.role,
            memory_enabled=self.memory_enabled,
            cp_size=self.cp_size,
            cp_rank=self.cp_rank,
            padded_tokens=self.padded_tokens,
        )


def get_active_memt_layout() -> MemTLayout | None:
    """Return the microbatch :class:`MemTLayout` bound by :func:`memt_layout_scope`, if any."""
    return _ACTIVE_MEMT_LAYOUT.get()


@contextmanager
def memt_layout_scope(layout: MemTLayout | None) -> Iterator[MemTLayout | None]:
    """Bind a per-microbatch :class:`MemTLayout` for ``MemTSelfAttention`` without modifying Core.

    Keeping layout metadata in a scoped ``ContextVar`` avoids mutating ``PackedSeqParams``
    or Transformer Engine argument filters while remaining safe across activation recomputation
    and nested student/teacher calls.
    """
    token = _ACTIVE_MEMT_LAYOUT.set(layout)
    try:
        yield layout
    finally:
        _ACTIVE_MEMT_LAYOUT.reset(token)


def build_fixed_token_layout(
    sample_offsets: Tensor | Sequence[int],
    *,
    chunk_tokens: int = 2048,
    tail_policy: Literal["commit", "drop"] = "commit",
    role: Literal["student", "teacher"] = "student",
    memory_enabled: bool = True,
    cp_size: int = 1,
    cp_rank: int = 0,
    padded_tokens: int | None = None,
    device: torch.device | str | None = None,
) -> MemTLayout:
    """Build a ``fixed_tokens_v1`` MemT chunking layout from cumulative sample offsets."""
    if isinstance(chunk_tokens, bool) or not isinstance(chunk_tokens, int) or chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be a positive int, got {chunk_tokens!r}.")
    if tail_policy not in ("commit", "drop"):
        raise ValueError(f"tail_policy must be 'commit' or 'drop', got {tail_policy!r}.")

    if isinstance(sample_offsets, Tensor):
        if device is None:
            device = sample_offsets.device
        sample_list = [int(v) for v in sample_offsets.detach().cpu().tolist()]
    else:
        if device is None:
            device = torch.device("cpu")
        sample_list = [int(v) for v in sample_offsets]

    if len(sample_list) < 2 or sample_list[0] != 0:
        raise ValueError(
            f"sample_offsets must start at 0 with at least 2 entries, got {sample_list}."
        )
    for left, right in zip(sample_list[:-1], sample_list[1:]):
        if right <= left:
            raise ValueError(f"sample_offsets must be strictly increasing, got {sample_list}.")

    turn_list: list[int] = [0]
    commit_list: list[bool] = []
    max_turn = 0
    for start, end in zip(sample_list[:-1], sample_list[1:]):
        pos = start
        while pos < end:
            nxt = min(pos + chunk_tokens, end)
            length = nxt - pos
            turn_list.append(nxt)
            is_partial_tail = nxt == end and length < chunk_tokens
            commit_list.append(False if (tail_policy == "drop" and is_partial_tail) else True)
            if length > max_turn:
                max_turn = length
            pos = nxt

    return MemTLayout(
        sample_offsets=torch.tensor(sample_list, dtype=torch.int32, device=device),
        turn_offsets=torch.tensor(turn_list, dtype=torch.int32, device=device),
        commit_mask=torch.tensor(commit_list, dtype=torch.bool, device=device),
        total_tokens=sample_list[-1],
        max_turn_tokens=max_turn,
        role=role,
        memory_enabled=memory_enabled,
        cp_size=cp_size,
        cp_rank=cp_rank,
        padded_tokens=padded_tokens,
    )


def build_sbhd_layout(
    seq_len: int,
    batch_size: int,
    *,
    chunk_tokens: int = 2048,
    tail_policy: Literal["commit", "drop"] = "commit",
    role: Literal["student", "teacher"] = "student",
    memory_enabled: bool = True,
    device: torch.device | str = "cpu",
) -> MemTLayout:
    """Build a fixed-token :class:`MemTLayout` for unpacked ``[S, B, H]`` sequences."""
    if seq_len <= 0 or batch_size <= 0:
        raise ValueError(
            f"seq_len and batch_size must be positive, got seq_len={seq_len}, "
            f"batch_size={batch_size}."
        )
    sample_offsets = [i * seq_len for i in range(batch_size + 1)]
    return build_fixed_token_layout(
        sample_offsets,
        chunk_tokens=chunk_tokens,
        tail_policy=tail_policy,
        role=role,
        memory_enabled=memory_enabled,
        device=device,
    )
