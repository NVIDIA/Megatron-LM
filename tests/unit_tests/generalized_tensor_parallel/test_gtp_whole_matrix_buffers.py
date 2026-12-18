# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Buffer placement, stream-local recycling, and teardown for whole-matrix expert collectives."""

from collections import defaultdict
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from megatron.core.tensor_parallel import gtp_symmetric_memory as symmetric
from megatron.core.tensor_parallel import gtp_whole_matrix as whole


def test_whole_matrix_buffer_routing(monkeypatch):
    """AG uses ordinary memory; RS recycles registered buffers per stream and clears on teardown."""
    allocations = []

    @contextmanager
    def pool_context(group):
        allocations.append(group)
        yield

    monkeypatch.setattr(whole, "_STREAM_BUFFERS", defaultdict(list))
    monkeypatch.setattr(symmetric, "uses_gtp_symm_pool", lambda group, collective="rs": True)
    monkeypatch.setattr(symmetric, "gtp_symm_pool_ctx", pool_context)
    group = SimpleNamespace(group_name="whole_matrix_buffer_test")
    device = torch.device("cuda", torch.cuda.current_device())

    ag = whole._buffer((32,), torch.float32, device, group, "ag")
    whole._release(ag)
    assert not allocations

    first = whole._buffer((32,), torch.float32, device, group, "rs")
    first.fill_(7)
    whole._release(first)
    reused = whole._buffer((4, 8), torch.float32, device, group, "rs")
    assert reused.data_ptr() == first.data_ptr()
    torch.testing.assert_close(reused, torch.full_like(reused, 7))
    assert len(allocations) == 1
    whole._release(reused)

    other_stream = torch.cuda.Stream()
    with torch.cuda.stream(other_stream):
        other = whole._buffer((32,), torch.float32, device, group, "rs")
        assert other.data_ptr() != first.data_ptr()
        whole._release(other)
    assert len(allocations) == 2
    other_stream.synchronize()

    # Teardown drops recycled stream-local buffers so rebuilt groups never pop stale storage.
    symmetric.deregister_and_clear_gtp_symm_pools()
    assert not whole._STREAM_BUFFERS
