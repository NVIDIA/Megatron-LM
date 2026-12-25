# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3-VL vision token distribution over packed context-parallel sequences."""

import pytest
import torch

from megatron.bridge.models.qwen.qwen3.modeling.model import _get_cp_vision_chunk_counts
from megatron.bridge.models.qwen.qwen3.modeling.utils import (
    distribute_vision_embeddings,
    ensure_requires_grad_for_cp_collective,
)
from megatron.core.packed_seq_params import PackedSeqParams
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("pre_sharded", [False, True])
def test_vision_rows_and_gradients_follow_packed_cp_order(pre_sharded: bool) -> None:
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
        # Two mirrored chunks from each padded segment, in decoder order.
        segments = torch.arange(40, device="cuda").split((16, 24))
        local = torch.cat([s.view(8, -1)[[rank, 7 - rank]].flatten() for s in segments])
        mask = torch.zeros(40, dtype=torch.bool, device="cuda")
        mask[5:14] = mask[19:24] = mask[26:37] = True
        visible = mask[local] if pre_sharded else mask
        counts = _get_cp_vision_chunk_counts(
            visible[None], packed, cp_group=cp_group, pre_sharded=pre_sharded
        )
        assert counts is not None

        # Index merger and DeepStack rows by token position, independently of the exchange.
        sizes = (9, 5, 11, 0)
        seqlens = [torch.tensor([n] if n else [], dtype=torch.long) for n in sizes]
        table = torch.arange(40 * 8, device="cuda", dtype=torch.float32).view(-1, 8)
        source = table[mask].split(sizes)[rank]
        target = table[local][mask[local]]
        features = (source, -source)
        ensure_requires_grad_for_cp_collective(features)
        actual = distribute_vision_embeddings(features, seqlens, counts, cp_group)
        torch.testing.assert_close(actual, (target, -target), rtol=0, atol=0)

        # Row-specific gradients must return to the producer in its original order.
        grads = torch.autograd.grad(actual, features, (target, target + 1))
        torch.testing.assert_close(grads, (source, source + 1), rtol=0, atol=0)
