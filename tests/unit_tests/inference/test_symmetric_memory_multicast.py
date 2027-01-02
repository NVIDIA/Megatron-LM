# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""A symmetric memory buffer that PyTorch created without an NVLS multicast mapping fails
the multimem collectives with an error naming the missing mapping, instead of letting their
kernels address its null multicast pointer; peer-to-peer kernels still use it."""

import types

import pytest
import torch

from megatron.core.inference import symmetric_memory


@pytest.mark.skipif(
    not (symmetric_memory.HAVE_TORCH_SYMM_MEM and symmetric_memory.HAVE_TRITON),
    reason="requires torch.distributed._symmetric_memory and triton",
)
def test_buffer_without_multicast_mapping(monkeypatch):
    handle = types.SimpleNamespace(multicast_ptr=0)
    symm_mem = symmetric_memory.symm_mem
    monkeypatch.setattr(symm_mem, "enable_symm_mem_for_group", lambda group_name: None)
    monkeypatch.setattr(symmetric_memory, "_ensure_signal_pad_size", lambda world_size: None)
    monkeypatch.setattr(
        symm_mem, "empty", lambda numel, dtype, device: torch.empty(numel, dtype=dtype)
    )
    # A rendezvous after PyTorch "gracefully skipped multicast initialization".
    monkeypatch.setattr(symm_mem, "rendezvous", lambda tensor, group: handle)
    group = types.SimpleNamespace(group_name="pair", size=lambda: 2)

    buf = symmetric_memory.SymmetricMemoryBuffer(1, group)
    assert not buf.has_multicast
    with pytest.raises(RuntimeError, match="no NVLS multicast mapping.*multicast objects"):
        buf.maybe_get_tensor([8, 16], torch.bfloat16)
    with pytest.raises(RuntimeError, match="no NVLS multicast mapping"):
        buf.maybe_get_tensors([(16, torch.bfloat16)])
    # Peer-to-peer kernels need only the peers' buffers.
    peer_to_peer = buf.maybe_get_tensor([8, 16], torch.bfloat16, multicast=False)
    assert peer_to_peer["handle"] is handle and peer_to_peer["tensor"].shape == (8, 16)

    handle.multicast_ptr = 1 << 40
    buf = symmetric_memory.SymmetricMemoryBuffer(1, group)
    assert buf.has_multicast and buf.init_failure_reason is None
    assert buf.maybe_get_tensor([8, 16], torch.bfloat16)["handle"] is handle
