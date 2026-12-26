# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for bit-exact power-of-2 cu_seqlens sentinel bucketing."""

import torch

from megatron.core.ssm.gated_delta_net.kda import bucket_cu_seqlens_pow2


def test_bucket_cu_seqlens_pow2_noop_on_powers_of_two():
    for n in (1, 2, 4, 8, 16):
        cu = torch.arange(0, (n + 1) * 64, 64, dtype=torch.int32)
        out = bucket_cu_seqlens_pow2(cu)
        assert out.data_ptr() == cu.data_ptr()
        assert torch.equal(out, cu)


def test_bucket_cu_seqlens_pow2_pads_zero_length_sentinels():
    cases = [
        ([0, 100, 300, 1024], 4),
        ([0, 10, 20, 30, 40, 512], 8),
        ([0, 1, 2, 3, 4, 5, 6, 7, 8, 256], 16),
    ]
    for raw, expected_n in cases:
        cu = torch.tensor(raw, dtype=torch.int32)
        out = bucket_cu_seqlens_pow2(cu)
        assert out.dtype == torch.int32
        assert out.shape == (expected_n + 1,)
        assert torch.equal(out[: len(raw)], cu)
        assert torch.all(out[len(raw) :] == raw[-1])
        # Every appended sentinel span has length 0
        assert torch.all(out[len(raw) :] - out[len(raw) - 1 : -1] == 0)
