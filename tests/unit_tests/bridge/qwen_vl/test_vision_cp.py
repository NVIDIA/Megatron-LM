# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3-VL vision token distribution over packed context-parallel sequences."""

import pytest
import torch

from megatron.bridge.models.qwen.qwen3.modeling.model import _get_cp_vision_chunk_counts
from megatron.bridge.models.qwen.qwen3.modeling.utils import (
    AllGatherVisionEmbeddings,
    distribute_vision_embeddings,
    ensure_requires_grad_for_cp_collective,
)
from megatron.core.packed_seq_params import PackedSeqParams
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("pre_sharded", [False, True])
def test_distribute_vision_embeddings_matches_all_gather(pre_sharded: bool) -> None:
    """Rank 0 only sends and rank 3 only receives. Both must participate in backward."""
    if not torch.cuda.is_available() or Utils.world_size % 4:
        pytest.skip("Requires torchrun with a multiple of four GPUs")

    with Utils.interleaved_group(4) as cp_group:
        rank = cp_group.rank()
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=torch.tensor([0, 15, 38], dtype=torch.int32, device="cuda"),
            cu_seqlens_q_padded=torch.tensor([0, 16, 40], dtype=torch.int32, device="cuda"),
        )
        # Label visual tokens in natural order and shard the token stream by segment.
        rows = torch.full((40,), -1, device="cuda")
        rows[5:14] = torch.arange(9, device="cuda")
        rows[19:24] = torch.arange(9, 14, device="cuda")
        rows[26:37] = torch.arange(14, 25, device="cuda")
        local_rows = torch.cat(
            [segment.view(8, -1)[[rank, 7 - rank]].flatten() for segment in rows.split((16, 24))]
        )
        mask = (local_rows if pre_sharded else rows).unsqueeze(0) >= 0
        counts = _get_cp_vision_chunk_counts(
            mask, packed, cp_group=cp_group, pre_sharded=pre_sharded
        )

        assert counts is not None
        seqlens = [torch.tensor(s, dtype=torch.long) for s in ([9], [5], [11], [])]
        size = int(seqlens[rank].sum())
        values = torch.arange(size * 8, dtype=torch.float32, device="cuda").view(size, 8)
        features = (values + 100 * rank, -values - 100 * rank - 1)
        ensure_requires_grad_for_cp_collective(features)
        actual = distribute_vision_embeddings(features, seqlens, counts, cp_group)
        indices = local_rows[local_rows >= 0]
        expected = tuple(
            AllGatherVisionEmbeddings.apply(x, seqlens, cp_group).index_select(0, indices)
            for x in features
        )

        # Vary gradients by destination, feature and row to detect inverse permutation errors.
        grad = torch.arange(indices.numel() * 8, device="cuda").view(-1, 8).float() + 100 * rank
        grads = (grad, -grad - 1)
        actual_grads = torch.autograd.grad(actual, features, grads)
        expected_grads = torch.autograd.grad(expected, features, grads)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)
