# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The plan of a shared-prefix packed batch, derived from the ``seq_prefix`` fields of
``PackedSeqParams``. What a producer sets is stated in docs/developer/shared_prefix.md."""

from dataclasses import dataclass

import torch
from torch import Tensor

from megatron.core.packed_seq_params import PackedSeqParams


@dataclass(frozen=True)
class SharedPrefixPlan:
    """Geometry of the gathered attention call, unsharded, padded token order."""

    q_index: Tensor
    kv_index: Tensor
    cu_seqlens_q: Tensor
    cu_seqlens_kv: Tensor
    max_seqlen_q: int
    max_seqlen_kv: int
    # Rows the padded layout spans; every index above is below it.
    num_rows: int
    # Rotary positions the segments reach, the pad rows of their slots included.
    num_positions: int
    start_positions: Tensor
    forks: tuple[tuple[int, int, Tensor], ...]

    @property
    def num_real_tokens(self) -> int:
        """Number of rows attention computes an output for."""
        return int(self.q_index.numel())


def capturing_cuda_graph() -> bool:
    """Whether a CUDA graph is being captured or warmed up. A graph would replay the plan of the
    batch it was captured with."""
    from megatron.core.transformer.cuda_graphs import is_graph_capturing, is_graph_warmup

    return (
        is_graph_capturing()
        or is_graph_warmup()
        # A capture of the whole iteration sets neither flag.
        or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    )


def check_hidden_dropout(packed_seq_params: PackedSeqParams | None, stack: torch.nn.Module) -> None:
    """Refuse a shared-prefix batch when a layer of `stack` has hidden dropout: one draw on a
    reused row would serve every sequence that reads it."""
    if packed_seq_params is None or packed_seq_params.seq_prefix is None:
        return
    if any(getattr(module, "hidden_dropout", 0) > 0 for module in stack.modules()):
        raise NotImplementedError("shared-prefix batches do not support hidden dropout")


def get_shared_prefix_plan(
    packed_seq_params: PackedSeqParams, device: torch.device | str | None = None
) -> SharedPrefixPlan:
    """Derive and validate the plan on the host."""
    if packed_seq_params.seq_prefix is None:
        raise ValueError("packed_seq_params has no seq_prefix")
    halo = packed_seq_params.seq_prefix_halo
    if (
        packed_seq_params.qkv_format != "thd"
        or packed_seq_params.cu_seqlens_q is None
        or packed_seq_params.seq_prefix_len is None
        or not isinstance(halo, int)
        or halo < 1
    ):
        raise ValueError(
            "seq_prefix needs qkv_format 'thd', cu_seqlens_q, seq_prefix_len and an integer "
            f"seq_prefix_halo >= 1 (got {halo!r})"
        )
    device = torch.device(device if device is not None else packed_seq_params.cu_seqlens_q.device)
    cache = packed_seq_params.seq_prefix_cache
    if isinstance(cache, SharedPrefixPlan) and cache.q_index.device == device:
        return cache

    real = packed_seq_params.cu_seqlens_q.tolist()
    padded = packed_seq_params.cu_seqlens_q_padded
    padded = real if padded is None else padded.tolist()
    prefix = packed_seq_params.seq_prefix.tolist()
    prefix_len = packed_seq_params.seq_prefix_len.tolist()
    n = len(real) - 1
    if len(padded) != n + 1 or len(prefix) != n or len(prefix_len) != n:
        raise ValueError("seq_prefix and seq_prefix_len need one entry per cu_seqlens_q segment")
    total = packed_seq_params.total_tokens
    if total is not None and padded[-1] > total:
        raise ValueError(
            f"padded layout ends at {padded[-1]} but the batch has {total} tokens; total_tokens "
            "counts the tokens of all context-parallel ranks"
        )
    lengths = [real[s + 1] - real[s] for s in range(n)]
    for s in range(n):
        p, slot = prefix[s], padded[s + 1] - padded[s]
        if not 0 <= lengths[s] <= slot:
            raise ValueError(f"segment {s} has {lengths[s]} tokens in a slot of {slot}")
        if p == -1:
            if prefix_len[s] != 0:
                raise ValueError(f"independent segment {s} has seq_prefix_len {prefix_len[s]}")
        elif not (0 <= p < n and prefix[p] == -1):
            raise ValueError(f"segment {s} must continue an independent segment, not {p}")
        elif not 1 <= prefix_len[s] <= lengths[p] - halo:
            raise ValueError(
                f"segment {s} continues {prefix_len[s]} of segment {p}'s {lengths[p]} tokens: the "
                f"head must be non-empty and leave {halo} halo tokens after it"
            )
        elif lengths[s] < halo:
            raise ValueError(f"segment {s} has {lengths[s]} tokens, fewer than the halo of {halo}")

    q_rows, kv_rows, cu_q, cu_kv, forks = [], [], [0], [0], {}
    for s in range(n):
        if lengths[s] == 0:
            continue
        p = prefix[s]
        head = range(padded[p], padded[p] + prefix_len[s]) if p >= 0 else ()
        own = range(padded[s], padded[s] + lengths[s])
        q_rows.extend(own)
        kv_rows.extend(head)
        kv_rows.extend(own)
        cu_q.append(cu_q[-1] + len(own))
        cu_kv.append(cu_kv[-1] + len(head) + len(own))
        if p >= 0:
            forks.setdefault((padded[p], prefix_len[s]), []).append(list(own))
    plan = SharedPrefixPlan(
        q_index=torch.tensor(q_rows, dtype=torch.int64, device=device),
        kv_index=torch.tensor(kv_rows, dtype=torch.int64, device=device),
        cu_seqlens_q=torch.tensor(cu_q, dtype=torch.int32, device=device),
        cu_seqlens_kv=torch.tensor(cu_kv, dtype=torch.int32, device=device),
        max_seqlen_q=max(lengths, default=0),
        max_seqlen_kv=max((prefix_len[s] + lengths[s] for s in range(n)), default=0),
        num_rows=padded[-1],
        num_positions=max((prefix_len[s] + padded[s + 1] - padded[s] for s in range(n)), default=0),
        start_positions=torch.tensor(prefix_len, dtype=torch.int32, device=device),
        forks=tuple(
            (
                start,
                length,
                torch.tensor(
                    [own + [-1] * (max(map(len, rows)) - len(own)) for own in rows],
                    dtype=torch.int64,
                    device=device,
                ),
            )
            for (start, length), rows in forks.items()
        ),
    )
    packed_seq_params.seq_prefix_cache = plan
    return plan


def find_shared_prefixes(
    tokens: Tensor, prefix_lengths: Tensor, halo: int
) -> tuple[list[int], list[int]]:
    """Per row: the first row with its prefix, and the tokens it may leave to a row holding it."""
    columns = torch.arange(tokens.shape[1], device=tokens.device)
    prefixes = tokens.masked_fill(columns >= prefix_lengths[:, None], -1)
    groups = torch.unique(prefixes, dim=0, return_inverse=True)[1].tolist()
    first = {}
    return (
        [first.setdefault(group, row) for row, group in enumerate(groups)],
        [max(length - halo, 0) for length in prefix_lengths.tolist()],
    )
