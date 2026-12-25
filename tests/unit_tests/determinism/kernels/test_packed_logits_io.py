# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Detached cached-target IO must replay exactly through producer padding and CP maps."""

import pytest
import torch

from megatron.core.context_parallel.layout import build_packed_cp_source_indices
from megatron.training.distillation.packed import PackedLogitsLayout
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    deterministic_algorithms,
)

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
    pytest.mark.single_rank,
]


def test_packed_logits_select_restore_replays_bit_exact():
    """Cover MBS=2, CP=2, SP=3, original SFT padding and newly inserted -1 rows.

    Teacher top-K IO is detached: this test deliberately has no backward pass.
    Unique source destinations make restore an inverse permutation, not a reduction.
    """
    # Four physical four-token documents. Their three-token logical contents leave
    # one pre-existing SFT padding slot each. SP=3 extends only the final CP chunk.
    logical = torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32, device="cuda")
    physical = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32, device="cuda")
    reference_map = [
        [0, 3, 4, 7, 8, 11, 12, 13, 14, -1, -1, -1],
        [1, 2, 5, 6, 9, 10, 15, -1, -1, -1, -1, -1],
    ]
    assert sorted(index for row in reference_map for index in row if index >= 0) == list(range(16))
    values_cpu = (torch.arange(64, dtype=torch.float32).reshape(8, 2, 4) - 64) / 16
    ids_cpu = torch.arange(64, dtype=torch.int64).reshape(8, 2, 4)

    def reference_shards(tensor, fill):
        # Independent scalar indexing in sample-major storage; no production map,
        # flatten/restore helper, index_select or index_copy builds the reference.
        return torch.stack(
            [
                torch.stack(
                    [
                        (
                            tensor[index % 8, index // 8]
                            if index >= 0
                            else torch.full_like(tensor[0, 0], fill)
                        )
                        for index in row
                    ]
                ).unsqueeze(1)
                for row in reference_map
            ]
        )

    def run(values, token_ids, cu, padded):
        mapping = build_packed_cp_source_indices(cu, padded, cp_size=2, tp_size=3)
        layouts = [
            PackedLogitsLayout(mapping, padded, 8, 2, torch.tensor(row, dtype=torch.int64))
            for row in reference_map
        ]
        value_shards = [layout.select(values, fill_value=-1000.0) for layout in layouts]
        id_shards = [layout.select(token_ids) for layout in layouts]
        return {
            "mapping": mapping,
            "values": torch.stack(value_shards),
            "ids": torch.stack(id_shards),
            "restored_values": layouts[0].restore(value_shards),
            "restored_ids": layouts[0].restore(id_shards),
        }

    with deterministic_algorithms(True):
        outputs, grads = assert_replays_bit_exact(
            run,
            (values_cpu.cuda(), ids_cpu.cuda(), logical, physical),
            backward=False,
            replays=3,
            contention=True,
            what="packed cached-logit select/restore",
        )
    assert grads == {}
    expected = {
        "mapping": torch.tensor(reference_map, dtype=torch.int64),
        "values": reference_shards(values_cpu, -1000.0),
        "ids": reference_shards(ids_cpu, 0),
        "restored_values": values_cpu,
        "restored_ids": ids_cpu,
    }
    for name, reference in expected.items():
        torch.testing.assert_close(outputs[f"out.{name}"].cpu(), reference, rtol=0, atol=0)
