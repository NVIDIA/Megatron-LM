# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/examples/models/ernie55/test_head_parity_256k.py
# Source license: Apache-2.0.
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pytest
from head_parity_256k import compare
from swift_head_parity_256k import physical_rows


@pytest.mark.parametrize("cp_size", [16, 64])
def test_logits_and_hidden_gradients_can_have_different_physical_owners(tmp_path, cp_size):
    length = cp_size * 16384
    options = {} if cp_size == 16 else {"sequence_length": length, "cp_size": cp_size}
    old, new = tmp_path / "legacy", tmp_path / "contiguous-head"
    old.mkdir()
    new.mkdir()
    for rank in range(64):
        dp, cp = divmod(rank, cp_size)
        pos = np.arange(16384 * cp, 16384 * (cp + 1), dtype=np.int32)
        sample = pos[[15, 1023]]
        row = {
            "dp": dp,
            "bounds": np.array([0, length]),
            "pos": pos,
            "tokens": pos,
            "sample": sample,
        }
        for kind in ("main", "mtp"):
            row[kind + "_labels"] = pos
            row[kind + "_ce"] = np.ones_like(pos, dtype=np.float32)
            row[kind + "_dh"] = sample[:, None].astype(np.float32)
            row[kind + "_logits"] = sample[:, None].astype(np.float32)
        name = f"rank{rank:02}.npz"
        np.savez(old / name, **row)
        # Permute whole rank ownership as well as local row order.
        row["logit_sample"] = np.array([1023, 15]) + (cp_size - 1 - cp) * 16384
        for kind in ("main", "mtp"):
            row[kind + "_logits"] = row["logit_sample"][:, None].astype(np.float32)
        np.savez(new / name, **row)
    result = compare(old, new, **options)
    for stats in result.values():
        assert (
            stats["sample_raw_logit_relative_l2"]
            == stats["sample_head_input_grad_relative_l2"]
            == 0
        )
    path = new / "rank00.npz"
    with np.load(path) as arrays:
        bad = dict(arrays)
    bad["logit_sample"] = bad["logit_sample"] + 1
    np.savez(path, **bad)
    with pytest.raises(ValueError, match="different global sample coordinates"):
        compare(old, new, **options)


def test_swift_cp64_positions_match_both_supported_contiguous_partitions():
    bounds = np.array([0, 128, 1048576])
    cp = 1
    global_rows = np.arange(16384, 32768)
    per_doc = np.r_[2:4, 16510:32892]
    for rows in (global_rows, per_doc):
        positions = rows - bounds[np.searchsorted(bounds[1:], rows, "right")]
        np.testing.assert_array_equal(physical_rows(bounds, positions, cp, 64), rows)
    with pytest.raises(ValueError, match="Local positions"):
        physical_rows(bounds, np.zeros(16383), cp, 64)
