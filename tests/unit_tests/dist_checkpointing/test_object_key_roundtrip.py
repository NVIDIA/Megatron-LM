# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest

from megatron.core.dist_checkpointing.mapping import ShardedObject


@pytest.mark.parametrize(
    "key,shape,offset",
    [
        ("optimizer/state/extra_state", (2, 3), (1, 2)),
        ("layer_with_under_score", (2,), (1,)),
        ("global_metadata", (), ()),
        ("path/to/scalar", (), ()),
    ],
)
def test_object_unique_key_roundtrip(key, shape, offset):
    original = ShardedObject(key, {"step": 7}, shape, offset, replica_id=(1, 0))
    restored = ShardedObject.empty_from_unique_key(original.unique_key, replica_id=(1, 0))
    assert restored.key == key
    assert restored.global_shape == shape
    assert restored.global_offset == offset
    assert restored.replica_id == (1, 0)
    assert restored.data is None
    assert restored.unique_key == original.unique_key


def test_legacy_object_key_missing_shape_dimension():
    restored = ShardedObject.empty_from_unique_key("legacy/shard_1.2_4")
    assert restored.key == "legacy"
    assert restored.global_offset == (1, 2)
    assert restored.global_shape == (4, -1)
