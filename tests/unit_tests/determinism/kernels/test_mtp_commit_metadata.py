# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the fused MTP forward's metadata kernel (`mtp_commit_step_metadata`).

Correctness against a torch reference is covered in
`tests/unit_tests/inference/text_generation_controllers/test_mtp_utils.py`. Here the same inputs
are launched repeatedly into freshly reset outputs, and every output byte must match.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference.text_generation_controllers.mtp_utils_triton import (
    HAVE_TRITON,
    _commit_step_metadata_launch_config,
    mtp_commit_step_metadata,
)
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TRITON), reason="needs a GPU and Triton"
)

SENTINEL = -7
DUMMY_BLOCK = 999


def _sentinel_gpu_view(num_requests, num_slots, num_cols):
    """The `ContextGPUView` buffers the kernel writes, every element set to SENTINEL."""

    def full(*shape, dtype):
        return torch.full(shape, SENTINEL, dtype=dtype, device="cuda")

    num_tokens = num_requests * num_slots
    return SimpleNamespace(
        token_to_block_idx=full(num_tokens, dtype=torch.int64),
        token_to_local_position_within_kv_block=full(num_tokens, dtype=torch.int32),
        token_to_request_idx=full(num_tokens, dtype=torch.int32),
        token_to_position_in_request=full(num_tokens, dtype=torch.int32),
        token_to_pos_ids=full(num_tokens, dtype=torch.int64),
        mha_query_lengths=full(num_requests, dtype=torch.int32),
        mha_cu_query_seq_lengths=full(num_requests + 1, dtype=torch.int32),
        mha_kv_seq_lengths=full(num_requests, dtype=torch.int32),
        mha_cu_kv_seq_lengths=full(num_requests + 1, dtype=torch.int32),
        mha_block_table=full(num_requests, num_cols, dtype=torch.int32),
    )


def test_mtp_commit_step_metadata_replays_bit_exact():
    # Padding past the real requests; more request slots than one scan chunk (so the
    # cumulative lengths cross chunk boundaries) and more block-table columns than one tile.
    active_request_count, padded_count, num_slots, num_cols, block_size = 2400, 2500, 3, 300, 16
    grid, _, _, _, scan_block = _commit_step_metadata_launch_config(
        padded_count, num_cols, num_slots
    )
    assert grid[0] > 1 and grid[1] > 1 and padded_count > scan_block

    seeded()
    # At most num_slots - 1 = num_speculative_tokens accepted drafts.
    accepted = torch.randint(0, num_slots, (padded_count,), dtype=torch.int64, device="cuda")
    # Keeps base - 1 - accepted >= 0 and base + num_slots inside the block table.
    base = torch.randint(
        num_slots + 1,
        num_cols * block_size - num_slots,
        (padded_count,),
        dtype=torch.int64,
        device="cuda",
    )
    block_table = torch.randint(
        0, 1 << 20, (padded_count, num_cols), dtype=torch.int32, device="cuda"
    )

    def launch():
        view = _sentinel_gpu_view(padded_count, num_slots, num_cols)
        mtp_commit_step_metadata(
            gpu_view=view,
            accepted_counts=accepted,
            base_positions=base,
            block_table=block_table,
            active_request_count=active_request_count,
            padded_count=padded_count,
            num_slots=num_slots,
            block_size_tokens=block_size,
            dummy_block_idx=DUMMY_BLOCK,
        )
        return vars(view)

    reference, _ = assert_replays_bit_exact(
        launch, (), replays=10, backward=False, contention=True, what="mtp_commit_step_metadata"
    )
    # Every output was written (no SENTINEL survives), so the comparison covers real values.
    for name, out in reference.items():
        assert not (out == SENTINEL).any(), name
