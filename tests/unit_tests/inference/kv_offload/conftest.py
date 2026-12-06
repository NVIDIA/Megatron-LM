# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.


def pytest_configure(config):
    """Register the marker of the DSA K/V offload engine tests' full layout matrix."""
    config.addinivalue_line(
        "markers",
        "dsa_kv_offload_matrix: the full layout matrix of the DSA K/V offload engine tests "
        "(run with -m dsa_kv_offload_matrix)",
    )
