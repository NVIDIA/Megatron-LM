# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Exercise the deprecated SSM kernel entry points with their real implementations."""

import warnings


def test_ssm_kernel_exports_are_callable():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from megatron.core.ssm.ops import causal_conv1d_varlen_fn, mamba_chunk_scan_combined_varlen

    assert callable(mamba_chunk_scan_combined_varlen)
    assert callable(causal_conv1d_varlen_fn)
