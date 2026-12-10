# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch

from megatron.core.dist_checkpointing import exchange_utils


@pytest.mark.parametrize("rank", [0, 1], ids=["sender", "receiver"])
@pytest.mark.parametrize("e8m0", [True, False], ids=["e8m0", "bf16"])
def test_broadcast_preserves_checkpoint_dtype_and_payload(
    rank: int, e8m0: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exchange preserves all scale bytes without changing ordinary BF16 broadcasts."""
    bits = torch.arange(256, dtype=torch.uint8).reshape(32, 8)
    if e8m0:
        dtype = getattr(torch, "float8_e8m0fnu", None)
        if dtype is None:
            pytest.skip("requires the E8M0 dtype")
        expected = bits.view(dtype)
        payload = bits
    else:
        expected = bits.to(torch.bfloat16)
        payload = expected

    shard = ("weight_scale_inv", (0, 0), None)
    distribution = exchange_utils.ShardDistribution({shard: 0}, {shard}, {}, {shard: [0, 1]})
    local = expected if rank == 0 else torch.empty_like(expected)

    def broadcast(
        tensor: torch.Tensor,
        *,
        src: int,
        group: torch.distributed.ProcessGroup | None,
        async_op: bool,
    ) -> None:
        # Mirror NCCL's dtype restriction while exercising the loader on CPU.
        assert tensor.dtype == payload.dtype
        assert tensor.data_ptr() == local.data_ptr()
        assert src == 0
        assert group is None
        assert not async_op
        if rank != src:
            tensor.copy_(payload)

    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor: tensor)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    monkeypatch.setattr(
        exchange_utils, "_get_empty_tensor_for_exchange", lambda *_: (local, local.device)
    )
    loaded = exchange_utils.exchange_loaded_tensors_broadcast(
        {shard: local} if rank == 0 else {}, {}, distribution
    )[shard]

    assert loaded.dtype == expected.dtype
    assert torch.equal(loaded.view(torch.uint8), expected.view(torch.uint8))
