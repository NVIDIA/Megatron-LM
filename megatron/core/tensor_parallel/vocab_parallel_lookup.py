# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""One-launch embedding lookup of a vocab-parallel shard, for inference.

`VocabParallelEmbedding` under tensor parallelism masks the token ids outside this rank's vocab
range, looks the rest up and zeroes the masked rows: seven elementwise kernels, a gather and a
masked fill per forward. The kernel here produces the same output (each row a copy of its weight
row, or zeros) in one launch.
"""

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    from unittest.mock import MagicMock

    from megatron.core.utils import null_decorator

    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()
    HAVE_TRITON = False


@triton.jit
def _vocab_parallel_lookup_kernel(
    IDS_PTR,
    WEIGHT_PTR,
    OUT_PTR,
    weight_stride,
    vocab_start,
    vocab_end,
    hidden_size,
    BLOCK_H: tl.constexpr,
):
    """Row `program_id(0)` of the output, columns `program_id(1) * BLOCK_H ...`: the weight row
    of its token id minus `vocab_start` when the id is in [vocab_start, vocab_end), else zeros."""
    token = tl.program_id(0).to(tl.int64)
    token_id = tl.load(IDS_PTR + token).to(tl.int64)
    inside = (token_id >= vocab_start) & (token_id < vocab_end)
    row = tl.where(inside, token_id - vocab_start, 0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_row = cols < hidden_size
    values = tl.load(WEIGHT_PTR + row * weight_stride + cols, mask=in_row & inside, other=0.0)
    tl.store(OUT_PTR + token * hidden_size + cols, values, mask=in_row)


def vocab_parallel_lookup(
    input_ids: torch.Tensor, weight: torch.Tensor, vocab_start: int, vocab_end: int
) -> torch.Tensor:
    """Embedding rows of `input_ids` from the vocab shard `weight` ([vocab_end - vocab_start, H]
    rows of ids vocab_start ..), zeros for ids outside the shard.

    Returns:
        A new contiguous `[*input_ids.shape, H]` tensor of `weight.dtype`.
    """
    hidden_size = weight.shape[1]
    assert weight.stride(1) == 1
    ids = input_ids.contiguous()
    out = torch.empty((*ids.shape, hidden_size), dtype=weight.dtype, device=weight.device)
    num_tokens = ids.numel()
    if num_tokens == 0:
        return out
    block_h = min(triton.next_power_of_2(hidden_size), 2048)
    _vocab_parallel_lookup_kernel[(num_tokens, triton.cdiv(hidden_size, block_h))](
        ids, weight, out, weight.stride(0), vocab_start, vocab_end, hidden_size, BLOCK_H=block_h
    )
    return out
