# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch
import torch.distributed as dist

from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing.core import CheckpointingException
from megatron.core.dist_checkpointing.mapping import (
    LocalNonpersistentObject,
    ShardedTensor,
    ShardedTensorFactory,
)


@pytest.fixture
def checkpoint_dir(tmp_path, request):
    if dist.is_initialized():
        path = request.getfixturevalue("tmp_path_dist_ckpt") / request.node.name
        path.mkdir(parents=True, exist_ok=True)
        yield path
        return

    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield tmp_path
    finally:
        dist.destroy_process_group()


def _shard(name, value):
    return ShardedTensor.from_rank_offsets(
        name, torch.tensor([value], dtype=torch.float32), replica_id=dist.get_rank()
    )


def _factory(name):
    def build(key, tensor, replica_id, flattened_range):
        return {"left": _shard(key + ".left", 0), "right": _shard(key + ".right", 0)}

    def merge(parts):
        return torch.cat((parts["left"], parts["right"]))

    return ShardedTensorFactory(name, torch.zeros(2), build, merge)


@pytest.mark.parametrize("backend", ["disk", "atomic"])
def test_non_strict_missing_factory_preserves_list_positions(checkpoint_dir, backend):
    saved = {"left": _shard("present.left", 3), "right": _shard("present.right", 5)}
    if backend == "atomic":
        pytest.importorskip("nvidia_resiliency_ext")
        from megatron.core.dist_checkpointing.tensor_aware_state_dict import (
            MCoreTensorAwareStateDict,
        )

        snapshot, _ = MCoreTensorAwareStateDict.from_state_dict(saved, algo="atomic")

        def read(state, strict):
            return snapshot.to_state_dict(
                state, algo="atomic", strict=strict, return_mismatch_keys=True
            )

    else:
        dist_checkpointing.save(saved, str(checkpoint_dir))

        def read(state, strict):
            return dist_checkpointing.load(state, str(checkpoint_dir), strict=strict)

    def request_weights():
        return {
            "layers": [_shard("removed", 0), _factory("absent"), _factory("present")],
            "local": ShardedTensorFactory(
                "local",
                torch.zeros(1),
                lambda *args: {"x": LocalNonpersistentObject(3)},
                lambda values: values["x"] * 2,
            ),
        }

    actual, missing, unexpected = read(request_weights(), "return_all")
    assert not missing
    assert unexpected == {"removed", "absent.left", "absent.right"}
    assert actual["local"] == 6
    assert len(actual["layers"]) == 1
    torch.testing.assert_close(actual["layers"][0], torch.tensor([3.0, 5.0]))
    with pytest.raises(CheckpointingException):
        read(request_weights(), "raise_all")
