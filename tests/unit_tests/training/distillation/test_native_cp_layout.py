# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Offline target mappings follow the canonical producer for every text entrypoint."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.context_parallel import get_batches_on_this_cp_rank
from megatron.training.distillation.reader import layout_options, map_targets, token_map


@pytest.mark.parametrize(
    "native,hybrid,layout",
    [(False, False, "contiguous"), (True, False, "zigzag"), (False, True, "zigzag")],
)
def test_layout_policy_uses_only_global_boundary(native, hybrid, layout):
    args = SimpleNamespace(
        native=native,
        transformer_config=SimpleNamespace(global_cp_layout=layout),
        tensor_model_parallel_size=4,
        sequence_parallel=True,
    )
    assert layout_options(args, hybrid=hybrid) == {"layout": layout, "tp_alignment": 4}
    args.sequence_parallel = False
    assert layout_options(args, hybrid=hybrid)["tp_alignment"] == 1


class _FakeProcessGroup:
    def __init__(self, size, rank=0):
        self._size, self._rank = size, rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


@pytest.mark.parametrize(
    "cp_size,layout,tp_size,rows",
    [
        pytest.param(1, "zigzag", 2, [[0, 4, 12], [0, 8, 12]], id="cp1-sft-mbs2"),
        pytest.param(2, "zigzag", 2, [[0, 8, 16]], id="cp2-sft-padded-segments"),
        pytest.param(2, "zigzag", 4, [[0, 3, 10], [0, 5, 10]], id="cp2-idm-mbs2-tp-padding"),
        pytest.param(2, "contiguous", 2, [[0, 3, 10], [0, 5, 10]], id="cp2-idm-mbs2-contiguous"),
    ],
)
def test_packed_target_maps_match_actual_core_producer(monkeypatch, cp_size, layout, tp_size, rows):
    width = rows[0][-1]
    boundaries = torch.tensor(
        [0] + [offset + sample * width for sample, row in enumerate(rows) for offset in row[1:]],
        dtype=torch.int32,
    ).unsqueeze(0)
    count = len(rows) * width
    inputs = {
        "sample_offsets": torch.arange(len(rows) + 1) * width,
        "cu_seqlens": [torch.tensor(row, dtype=torch.int32) for row in rows],
    }
    tokens = torch.arange(1, count + 1, dtype=torch.int64).unsqueeze(0)
    for rank in range(cp_size):
        cp_group = _FakeProcessGroup(cp_size, rank)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: group.size())
        monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: group.rank())
        producer = get_batches_on_this_cp_rank(
            {
                "tokens": tokens,
                "cu_seqlens": boundaries,
                "cu_seqlens_padded": boundaries.clone(),
                "max_seqlen": torch.tensor([width], dtype=torch.int32),
            },
            boundary_layout=layout,
            dynamic_cp=False,
            cp_group=cp_group,
            sequence_parallel=True,
            tp_group=_FakeProcessGroup(tp_size),
            tokens_per_sample=width,
        )
        mapping = token_map(inputs, rank, cp_size, layout=layout, tp_alignment=tp_size)
        expected = producer.source_token_indices[layout][rank].reshape(-1, 1)
        torch.testing.assert_close(mapping, expected)
        torch.testing.assert_close(producer.get_batch()["tokens"].T, mapping + 1)
        assert producer.get_packed_seq_params().tokens_per_sample == width
        if tp_size == 4:
            # Per-document CP rounding yields 28 tokens; TP alignment adds four more.
            assert producer.source_token_indices[layout].numel() == 32
            assert (mapping == -1).any()


@pytest.mark.parametrize("layout", ["contiguous", "zigzag"])
def test_dense_mapping_keeps_batch_columns_and_target_rows_aligned(layout):
    width, mbs, cp_size, top_k = 12, 2, 2, 3
    inputs = {"sample_offsets": torch.arange(mbs + 1) * width, "cu_seqlens": None}
    full = torch.arange(width * mbs).reshape(mbs, width).T
    values = torch.arange(width * mbs * top_k).reshape(-1, top_k).float()
    indices = torch.arange(width * mbs * top_k).reshape(-1, top_k)
    tail = torch.arange(width * mbs).float()
    for rank in range(cp_size):
        if layout == "contiguous":
            expected = full[rank * 6 : (rank + 1) * 6]
        else:
            expected = torch.cat(
                (full[rank * 3 : (rank + 1) * 3], full[(3 - rank) * 3 : (4 - rank) * 3])
            )
        mapping = token_map(inputs, rank, cp_size, layout=layout)
        torch.testing.assert_close(mapping, expected)
        actual_values, actual_indices, actual_tail = map_targets(values, indices, tail, mapping)
        torch.testing.assert_close(actual_values, values[expected])
        torch.testing.assert_close(actual_indices, indices[expected])
        torch.testing.assert_close(actual_tail, tail[expected])
