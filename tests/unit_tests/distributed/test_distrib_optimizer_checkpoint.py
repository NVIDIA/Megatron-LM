# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Focused tests for DistributedOptimizer checkpoint shard coverage."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.optimizer.distrib_optimizer import (
    DistributedOptimizer,
    _is_trailing_padding_only_shard,
)
from megatron.core.optimizer.optimizer import ChainedOptimizer


@pytest.mark.parametrize(
    ('data_parallel_rank', 'local_numel', 'world_numel_unpadded', 'expected'),
    [(0, 1024, 1024, False), (1, 1024, 1024, True), (1, 1024, 1500, False), (3, 1024, 1500, True)],
)
def test_trailing_padding_only_optimizer_shard(
    data_parallel_rank, local_numel, world_numel_unpadded, expected
):
    assert (
        _is_trailing_padding_only_shard(data_parallel_rank, local_numel, world_numel_unpadded)
        is expected
    )


def _make_optimizer_with_empty_local_shard(data_parallel_rank, numel_unpadded):
    dtype = torch.float32
    optimizer = mock.Mock()
    optimizer.data_parallel_group.rank.return_value = data_parallel_rank
    optimizer.data_parallel_group.size.return_value = 4
    optimizer.per_bucket_numel_unpadded = [[numel_unpadded]]
    optimizer.gbuf_ranges = [{dtype: [{"param_map": {}}]}]
    optimizer.buffers = [
        SimpleNamespace(
            buckets=[SimpleNamespace(grad_data=torch.empty(4096), numel_unpadded=numel_unpadded)]
        )
    ]
    state_dict = {"per_bucket_numel_unpadded": [[numel_unpadded]]}
    return optimizer, state_dict


def _make_optimizer_for_empty_shard_save(data_parallel_rank, numel_unpadded):
    optimizer, _ = _make_optimizer_with_empty_local_shard(data_parallel_rank, numel_unpadded)
    optimizer.data_parallel_group_idx = 0
    optimizer.distributed_optimizer_instance_id = 0
    optimizer.get_parameter_state_dp_reshardable.return_value = {
        "per_bucket_numel": [[4096]],
        "per_bucket_numel_unpadded": [[numel_unpadded]],
        0: {torch.float32: [[]]},
    }
    return optimizer


def test_save_skips_trailing_padding_only_shard():
    optimizer = _make_optimizer_for_empty_shard_save(data_parallel_rank=1, numel_unpadded=1024)

    state = DistributedOptimizer.sharded_param_state_dp_reshardable(optimizer, {})

    assert state[0][torch.float32][0] == []


def test_save_rejects_empty_shard_that_intersects_optimizer_state():
    optimizer = _make_optimizer_for_empty_shard_save(data_parallel_rank=1, numel_unpadded=1500)

    with pytest.raises(AssertionError, match="empty bucket intersects unpadded optimizer state"):
        DistributedOptimizer.sharded_param_state_dp_reshardable(optimizer, {})


def test_load_skips_checkpoint_key_for_trailing_padding_only_shard():
    optimizer, state_dict = _make_optimizer_with_empty_local_shard(
        data_parallel_rank=1, numel_unpadded=1024
    )

    DistributedOptimizer.load_parameter_state_from_dp_reshardable(optimizer, state_dict)


def test_load_rejects_empty_shard_that_intersects_optimizer_state():
    optimizer, state_dict = _make_optimizer_with_empty_local_shard(
        data_parallel_rank=1, numel_unpadded=1500
    )

    with pytest.raises(AssertionError, match="empty bucket intersects unpadded optimizer state"):
        DistributedOptimizer.load_parameter_state_from_dp_reshardable(optimizer, state_dict)


class _ExternalDistributedOptimizer(DistributedOptimizer):
    """Exercise the real checkpoint methods without constructing GPU buffers."""

    has_external_parameter_state = True

    def __init__(self) -> None:
        self.optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(4))], lr=2e-4)
        self.is_stub_optimizer = False
        self.grad_scaler = None
        self.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
        self.config = SimpleNamespace(fp16=False)
        self.data_parallel_group_idx = 0
        self.distributed_optimizer_instance_id = 3
        self.data_parallel_group = SimpleNamespace(rank=lambda: 2)


def test_external_optimizer_metadata_only(monkeypatch, tmp_path):
    monkeypatch.setattr("megatron.core.optimizer.distrib_optimizer.HAVE_APEX_OR_TE", False)
    opt = _ExternalDistributedOptimizer()
    metadata = {"distrib_optim_sharding_type": "fully_reshardable", "checkpoint_version": 3.1}
    sharded = opt.sharded_state_dict({}, is_loading=True, metadata=metadata)
    assert set(sharded) == {"optimizer"}
    assert sharded["optimizer"].replica_id == (3, 0, 2)

    opt.optimizer.param_groups[0]["lr"] = 0.5
    opt.load_state_dict({"optimizer": sharded["optimizer"].data})
    assert opt.optimizer.param_groups[0]["lr"] == 2e-4
    assert not opt.optimizer.state

    with pytest.raises(NotImplementedError, match="save hook"):
        opt.save_external_parameter_state(str(tmp_path))

    path = str(tmp_path / "distrib_optim.pt")
    opt.save_parameter_state(path)
    opt.load_parameter_state(path)
    assert not (tmp_path / "distrib_optim.pt").exists()

    opt.ddp_config.use_megatron_fsdp = True
    with pytest.raises(RuntimeError, match="fsdp_dtensor"):
        opt.sharded_state_dict({}, metadata={"distrib_optim_sharding_type": "fsdp_dtensor"})


def test_external_optimizer_mixed_chain(tmp_path):
    external = _ExternalDistributedOptimizer()
    external.optimizer.param_groups[0]["step"] = 11
    external.save_external_parameter_state = mock.Mock()
    external.load_external_parameter_state = mock.Mock(return_value=True)
    internal = SimpleNamespace(
        config=external.config,
        param_groups=[{"params": [torch.ones(1)], "step": 7}],
        data_parallel_group=SimpleNamespace(rank=lambda: 0),
        get_parameter_state_dp_zero=lambda: {"step": 7},
        load_parameter_state_from_dp_zero=mock.Mock(),
        sharded_state_dict=lambda *a, **kw: {},
    )
    chain = ChainedOptimizer([external, internal])
    metadata = {
        "distrib_optim_sharding_type": "fully_reshardable",
        "chained_optim_avoid_prefix": True,
    }
    sharded = chain.sharded_state_dict({}, metadata=metadata)
    assert sharded[0]["optimizer"].key.startswith("chained_0.")
    assert external.optimizer.param_groups[0]["step"] == 11
    path = str(tmp_path / "distrib_optim.pt")
    chain.save_parameter_state(path)
    assert torch.load(path, weights_only=True) == [None, {"step": 7}]
    chain.load_parameter_state(path)
    internal.load_parameter_state_from_dp_zero.assert_called_once_with(
        {"step": 7}, update_legacy_format=False
    )
    chain.save_external_parameter_state(str(tmp_path))
    assert chain.load_external_parameter_state(str(tmp_path))
    external.save_external_parameter_state.assert_called_once_with(str(tmp_path / "optimizer_0"))
    external.load_external_parameter_state.assert_called_once_with(str(tmp_path / "optimizer_0"))
