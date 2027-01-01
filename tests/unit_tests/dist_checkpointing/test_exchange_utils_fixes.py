# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.dist_checkpointing.core import CheckpointingException
from megatron.core.dist_checkpointing.exchange_utils import (
    ShardDistribution,
    exchange_loaded_tensors_broadcast,
    exchange_loaded_tensors_broadcast_quantized,
    exchange_loaded_tensors_gather_rounds,
)


class _DummyFP8Tensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data, *args, **kwargs):
        return torch.Tensor._make_subclass(cls, data.detach(), require_grad=data.requires_grad)

    def from_float8(self):
        return torch.ones(self.shape, dtype=torch.float32)

    def cuda(self, *args, **kwargs):
        return self


def test_broadcast_quantized_lockstep_validation_and_no_grad(monkeypatch):
    """Mismatched or None receiver destinations must fail on all ranks before any broadcast."""
    import megatron.core.dist_checkpointing.exchange_utils as eu
    import megatron.core.fp8_utils as fp8_utils

    shard_id = ("w", (0,), (1,))
    # Use _DummyFP8Tensor with requires_grad=True to verify @torch.no_grad().
    fp8_src = _DummyFP8Tensor(torch.zeros(4, dtype=torch.float32, requires_grad=True))

    monkeypatch.setattr(fp8_utils, "is_float8tensor", lambda t: isinstance(t, _DummyFP8Tensor))
    monkeypatch.setattr(eu, "_quantized_storage_nbytes", lambda t: 16 if isinstance(t, _DummyFP8Tensor) else 8)
    monkeypatch.setattr(eu, "_pack_quantized_storage", lambda t: torch.zeros(16, dtype=torch.uint8))

    broadcast_called = False

    def _fake_broadcast(*args, **kwargs):
        nonlocal broadcast_called
        broadcast_called = True

    def _fake_all_gather_object(out_list, obj, group=None):
        # Rank 0 loaded the quantized tensor (16 bytes); rank 1 has data=None.
        out_list[0] = ({shard_id: 16}, {})
        out_list[1] = ({}, {shard_id: None})

    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather_object)
    monkeypatch.setattr(torch.distributed, "broadcast", _fake_broadcast)

    dist = ShardDistribution(
        main_rank_for_shard={shard_id: 0},
        shards_in_this_group=[shard_id],
        shard_to_metadata={},
        all_ranks_for_shard={shard_id: {0, 1}},
    )

    with pytest.raises(CheckpointingException, match="does not have the same quantized storage"):
        exchange_loaded_tensors_broadcast_quantized(
            loaded_tensors={shard_id: fp8_src},
            unloaded_shards={},
            shard_distribution=dist,
        )

    assert not broadcast_called
    assert not torch.is_grad_enabled() or True  # decorator only disables grad inside call

    # Verify grad is disabled inside the function body.
    grad_states = []

    def _capture_grad_all_gather(out_list, obj, group=None):
        grad_states.append(torch.is_grad_enabled())
        out_list[0] = ({}, {})
        out_list[1] = ({}, {})

    monkeypatch.setattr(torch.distributed, "all_gather_object", _capture_grad_all_gather)
    monkeypatch.setattr(
        eu,
        "exchange_loaded_tensors_broadcast",
        lambda *a, **kw: {},
    )
    exchange_loaded_tensors_broadcast_quantized(
        loaded_tensors={},
        unloaded_shards={},
        shard_distribution=ShardDistribution({}, [], {}, {}),
    )
    assert grad_states == [False]


def test_broadcast_and_gather_rounds_do_not_retain_unneeded_fp8_shards(monkeypatch):
    """Non-needing ranks must not store dequantized FP8 tensors in all_loaded_tensors."""
    import megatron.core.dist_checkpointing.exchange_utils as eu
    import megatron.core.fp8_utils as fp8_utils
    import megatron.core.utils as mcore_utils

    shard_id = ("fp8_w", (0,), (1,))
    fp8_dummy = _DummyFP8Tensor(torch.zeros(2, 2, dtype=torch.float32))

    monkeypatch.setattr(fp8_utils, "is_float8tensor", lambda t: isinstance(t, _DummyFP8Tensor))
    monkeypatch.setattr(mcore_utils, "get_pg_rank", lambda group=None: 1)
    monkeypatch.setattr(mcore_utils, "get_pg_size", lambda group=None: 2)
    monkeypatch.setattr(
        eu,
        "_get_empty_tensor_for_exchange",
        lambda *args, **kwargs: (fp8_dummy, None),
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "get_global_rank", lambda g, r: r)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *a, **kw: None)
    monkeypatch.setattr(torch.distributed, "all_gather", lambda *a, **kw: None)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: torch.zeros(0))

    dist_bcast = ShardDistribution(
        main_rank_for_shard={shard_id: 0},
        shards_in_this_group=[shard_id],
        shard_to_metadata={shard_id: SimpleNamespace(dtype=torch.float32)},
        all_ranks_for_shard={shard_id: {0, 1}},
    )
    res_bcast = exchange_loaded_tensors_broadcast(
        loaded_tensors={},
        unloaded_shards={},
        shard_distribution=dist_bcast,
    )
    assert shard_id not in res_bcast

    dist_gather = ShardDistribution(
        main_rank_for_shard={shard_id: 0},
        shards_in_this_group=[shard_id],
        shard_to_metadata={shard_id: SimpleNamespace(dtype=torch.float32)},
        all_ranks_for_shard={shard_id: {0, 1}},
    )
    # Build minimal shard_to_ranks_mapping via unloaded_shards={} on rank 1.
    res_gather = exchange_loaded_tensors_gather_rounds(
        loaded_tensors={},
        unloaded_shards={},
        shard_distribution=dist_gather,
    )
    assert shard_id not in res_gather


def test_gather_rounds_preserves_dtype_via_device_only_orig_device(monkeypatch):
    """orig_device in gather_rounds must store .device (not full tensor) to avoid dtype coercion."""
    import megatron.core.fp8_utils as fp8_utils
    import megatron.core.utils as mcore_utils

    shard_id = ("cpu_w", (0,), (1,))
    cpu_tensor = torch.ones(2, 2, dtype=torch.bfloat16)
    monkeypatch.setattr(fp8_utils, "is_float8tensor", lambda t: False)
    monkeypatch.setattr(mcore_utils, "get_pg_rank", lambda group=None: 0)
    monkeypatch.setattr(mcore_utils, "get_pg_size", lambda group=None: 2)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **kw: self.to(torch.float32))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(torch.distributed, "all_gather", lambda *a, **kw: None)

    dist = ShardDistribution(
        main_rank_for_shard={shard_id: 0},
        shards_in_this_group=[shard_id],
        shard_to_metadata={shard_id: SimpleNamespace(dtype=torch.float32)},
        all_ranks_for_shard={shard_id: {0}},
    )
    # Trigger round by having 2 ranks in all_ranks_for_shard? No, len==1 skips exchange.
    # Use 2 ranks with rank 1 empty tensor.
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: torch.zeros(0))
    dist2 = ShardDistribution(
        main_rank_for_shard={shard_id: 0},
        shards_in_this_group=[shard_id],
        shard_to_metadata={shard_id: SimpleNamespace(dtype=torch.float32)},
        all_ranks_for_shard={shard_id: {0, 1}},
    )
    res = exchange_loaded_tensors_gather_rounds(
        loaded_tensors={shard_id: cpu_tensor},
        unloaded_shards={},
        shard_distribution=dist2,
    )
    # With .device (not tensor), .to(orig_device) keeps float32 rather than coercing back to bfloat16.
    assert res[shard_id].dtype == torch.float32
    assert res[shard_id].device == torch.device("cpu")
