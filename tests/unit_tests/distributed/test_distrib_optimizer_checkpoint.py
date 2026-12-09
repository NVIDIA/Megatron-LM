# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Focused tests for DistributedOptimizer checkpoint shard coverage."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.dist_checkpointing.mapping import ShardedObject
from megatron.core.optimizer.distrib_optimizer import (
    DistributedOptimizer,
    _is_trailing_padding_only_shard,
)
from megatron.core.optimizer.optimizer import ChainedOptimizer, MegatronOptimizer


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


class _ChunkedFileBackedStore:
    """Minimal file-backed tensor store that evicts local storage and streams in chunks."""

    def __init__(self, tensors: list[torch.Tensor], chunk_bytes: int = 16):
        self.tensors = tensors
        self.chunk_bytes = chunk_bytes
        self.shapes = [tuple(t.shape) for t in tensors]
        self.dtypes = [t.dtype for t in tensors]
        self.nbytes = [t.numel() * t.element_size() for t in tensors]
        self.saved_dirs: list[str] = []
        self.loaded_dirs: list[str] = []

    def evict(self) -> None:
        """Free backing tensor storage after capture."""
        for tensor in self.tensors:
            tensor.untyped_storage().resize_(0)

    def save_to(self, directory: str) -> None:
        """Stream tensor bytes to per-tensor files using a bounded staging buffer."""
        os.makedirs(directory, exist_ok=True)
        self.saved_dirs.append(directory)
        staging = bytearray(self.chunk_bytes)
        for idx, tensor in enumerate(self.tensors):
            raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            path = Path(directory) / f"shard_{idx}.bin"
            with open(path, "wb") as handle:
                for offset in range(0, len(raw), self.chunk_bytes):
                    end = min(offset + self.chunk_bytes, len(raw))
                    staging[: end - offset] = raw[offset:end]
                    handle.write(memoryview(staging)[: end - offset])

    def load_from(self, directory: str) -> bool:
        """Materialize evicted storage and stream tensor bytes back in bounded chunks."""
        self.loaded_dirs.append(directory)
        for idx, tensor in enumerate(self.tensors):
            path = Path(directory) / f"shard_{idx}.bin"
            if not path.exists():
                return False
            expected_bytes = self.nbytes[idx]
            tensor.untyped_storage().resize_(expected_bytes)
            buf = bytearray()
            with open(path, "rb") as handle:
                while True:
                    chunk = handle.read(self.chunk_bytes)
                    if not chunk:
                        break
                    buf.extend(chunk)
            if len(buf) != expected_bytes:
                return False
            restored = (
                torch.frombuffer(buf, dtype=torch.uint8)
                .view(self.dtypes[idx])
                .reshape(self.shapes[idx])
            )
            tensor.copy_(restored)
        return True


class _MinimalMegatronOptimizer(MegatronOptimizer):
    """Concrete MegatronOptimizer stub for testing default external-state contract."""

    def __init__(self, param_groups=None):
        self.optimizer = SimpleNamespace(param_groups=param_groups or [], state={})
        self.config = SimpleNamespace()
        self.init_state_fn = lambda x: None
        self._last_dsa_split_grad_norms = None
        self.is_stub_optimizer = False

    def zero_grad(self, set_to_none: bool = True):
        pass

    def get_loss_scale(self) -> torch.Tensor:
        return torch.tensor([1.0])

    def reload_model_params(self, state_dict=None):
        pass

    def state_dict(self):
        return {"optimizer": {"param_groups": []}}

    def load_state_dict(self, state_dict):
        pass

    def step(self):
        return True, None, None

    def prepare_grads(self) -> bool:
        return False

    def step_with_ready_grads(self) -> bool:
        return True

    def sharded_state_dict(self, model_sharded_state_dict, is_loading=False, metadata=None):
        return {"optimizer": ShardedObject("opt.meta", {"k": 1}, (1,), (0,))}


class _FileBackedMember(_MinimalMegatronOptimizer):
    def __init__(self, tensors: list[torch.Tensor]):
        super().__init__(param_groups=[{"params": []}])
        self.has_external_parameter_state = True
        self.store = _ChunkedFileBackedStore(tensors, chunk_bytes=16)

    def save_external_parameter_state(self, checkpoint_dir: str) -> None:
        self.store.save_to(checkpoint_dir)

    def load_external_parameter_state(self, checkpoint_dir: str) -> bool:
        return self.store.load_from(checkpoint_dir)


def test_megatron_optimizer_external_state_defaults(tmp_path):
    opt = _MinimalMegatronOptimizer()

    assert opt.has_external_parameter_state is False
    assert opt.save_external_parameter_state(str(tmp_path)) is None
    assert opt.load_external_parameter_state(str(tmp_path)) is False


def test_chained_optimizer_external_state_roundtrip_and_isolation(tmp_path):
    src_a = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    src_b = (torch.arange(12, dtype=torch.float32) * -0.5).reshape(3, 4)
    member_0 = _FileBackedMember([src_a.clone()])
    member_1 = _FileBackedMember([src_b.clone()])
    chained = ChainedOptimizer([member_0, member_1])

    assert chained.has_external_parameter_state is True

    ext_dir = tmp_path / "external_optim"
    chained.save_external_parameter_state(str(ext_dir))

    assert member_0.store.saved_dirs == [str(ext_dir / "optimizer_0")]
    assert member_1.store.saved_dirs == [str(ext_dir / "optimizer_1")]

    dst_a = torch.empty_like(src_a)
    dst_b = torch.empty_like(src_b)
    restored_0 = _FileBackedMember([dst_a])
    restored_1 = _FileBackedMember([dst_b])
    restored_0.store.evict()
    restored_1.store.evict()
    assert dst_a.untyped_storage().size() == 0
    assert dst_b.untyped_storage().size() == 0

    chained_restored = ChainedOptimizer([restored_0, restored_1])
    assert chained_restored.load_external_parameter_state(str(ext_dir)) is True
    assert torch.equal(dst_a, src_a)
    assert torch.equal(dst_b, src_b)


def test_chained_optimizer_mixed_internal_and_external_isolation(tmp_path):
    ext_member = _FileBackedMember([torch.ones(4)])
    ext_member.get_parameter_state_dp_zero = mock.Mock(
        side_effect=AssertionError("external member must skip dp_zero gather")
    )
    ext_member.load_parameter_state_from_dp_zero = mock.Mock(
        side_effect=AssertionError("external member must skip dp_zero scatter")
    )

    internal_param = torch.nn.Parameter(torch.zeros(4))
    internal_member = _MinimalMegatronOptimizer(
        param_groups=[{"params": [internal_param], "step": 7}]
    )
    internal_member.data_parallel_group = SimpleNamespace(rank=lambda: 0)
    internal_member.get_parameter_state_dp_zero = mock.Mock(return_value={"ok": 1})
    internal_member.load_parameter_state_from_dp_zero = mock.Mock()

    stub_member = _FileBackedMember([torch.zeros(2)])
    stub_member.is_stub_optimizer = True

    chained = ChainedOptimizer([ext_member, internal_member, stub_member])

    assert chained.has_external_parameter_state is True
    assert chained._synchronize_steps() == 7

    ext_dir = tmp_path / "external_optim"
    chained.save_external_parameter_state(str(ext_dir))
    assert ext_member.store.saved_dirs == [str(ext_dir / "optimizer_0")]
    assert not (ext_dir / "optimizer_1").exists()
    assert not (ext_dir / "optimizer_2").exists()

    sharded = chained.sharded_state_dict(
        {},
        metadata={
            "distrib_optim_sharding_type": "fully_reshardable",
            "chained_optim_avoid_prefix": True,
        },
    )
    assert sharded[0]["optimizer"].key == "chained_0.opt.meta"
    assert sharded[1]["optimizer"].key == "opt.meta"

    dp_zero_path = tmp_path / "distrib_optim.pt"
    chained.save_parameter_state(str(dp_zero_path))
    saved_states = torch.load(dp_zero_path, weights_only=False)
    assert saved_states == [None, {"ok": 1}, None]

    chained.load_parameter_state(str(dp_zero_path))
    internal_member.load_parameter_state_from_dp_zero.assert_called_once_with(
        {"ok": 1}, update_legacy_format=False
    )

    # Missing file on external member returns False cleanly.
    assert chained.load_external_parameter_state(str(tmp_path / "missing")) is False


def test_distrib_optimizer_external_state_skips_tensor_construction_and_allocation(
    monkeypatch, tmp_path
):
    param = torch.nn.Parameter(torch.zeros(4))
    inner = torch.optim.AdamW([{"params": [param], "lr": 2e-4, "max_lr": 2e-4, "min_lr": 1e-5}])

    def _forbidden_gbuf(*args, **kwargs):
        raise AssertionError("gbuf_ranges must not be walked for external parameter state")

    opt = mock.Mock(spec=DistributedOptimizer)
    opt.has_external_parameter_state = True
    opt.is_stub_optimizer = False
    opt.optimizer = inner
    opt.grad_scaler = None
    opt.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
    opt.config = SimpleNamespace(fp16=False)
    opt.data_parallel_group_idx = 0
    opt.distributed_optimizer_instance_id = 3
    opt.data_parallel_group = SimpleNamespace(rank=lambda: 2)
    opt.gbuf_ranges = mock.MagicMock()
    opt.gbuf_ranges.__iter__.side_effect = _forbidden_gbuf
    opt._common_group_step = DistributedOptimizer._common_group_step
    opt.state_dict = lambda: DistributedOptimizer.state_dict(opt)
    opt.load_state_dict = lambda sd: DistributedOptimizer.load_state_dict(opt, sd)
    opt.sharded_param_state_fully_reshardable = mock.Mock(
        side_effect=AssertionError("param_state construction must be skipped")
    )
    opt.get_parameter_state_dp_zero = mock.Mock(
        side_effect=AssertionError("dp_zero gather must be skipped")
    )
    opt.load_parameter_state_from_dp_zero = mock.Mock(
        side_effect=AssertionError("dp_zero scatter must be skipped")
    )

    monkeypatch.setattr("megatron.core.optimizer.distrib_optimizer.HAVE_APEX_OR_TE", False)
    sd = DistributedOptimizer.state_dict(opt)
    assert "optimizer" in sd
    assert len(inner.state) == 0

    sharded = DistributedOptimizer.sharded_state_dict(
        opt, {}, metadata={"distrib_optim_sharding_type": "fully_reshardable"}
    )
    assert set(sharded.keys()) == {"optimizer"}
    assert isinstance(sharded["optimizer"], ShardedObject)
    assert sharded["optimizer"].replica_id == (3, 0, 2)

    # Mutate runtime LR and weight decay, then restore from saved metadata without
    # allocating inner state.
    inner.param_groups[0]["lr"] = 9e-9
    inner.param_groups[0]["weight_decay"] = 99.0
    loaded_payload = {"optimizer": sharded["optimizer"].data, "param_state": {"unexpected": 1}}
    DistributedOptimizer.load_state_dict(opt, loaded_payload)
    assert inner.param_groups[0]["lr"] == 2e-4
    assert inner.param_groups[0]["weight_decay"] == 0.01
    assert len(inner.state) == 0

    # Legacy save/load parameter state hooks are no-ops for external state.
    missing_file = tmp_path / "should_not_exist.pt"
    DistributedOptimizer.save_parameter_state(opt, str(missing_file))
    assert not missing_file.exists()
    DistributedOptimizer.load_parameter_state(opt, str(missing_file))
