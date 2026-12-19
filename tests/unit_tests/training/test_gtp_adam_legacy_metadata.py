# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Legacy GTP Adam names are read narrowly with canonical-key precedence."""

from types import SimpleNamespace
from unittest import mock

import pytest

from megatron.training import checkpointing

_PROJECTION = "decoder.layers.0.inner_layer.self_attention.in_proj.weight"


@pytest.mark.parametrize("pp,vpp", [(1, None), (2, None), (1, 2)])
def test_legacy_gtp_adam_load_keys(pp, vpp):
    args = SimpleNamespace(
        gtp_weight_remat_size=2,
        pipeline_model_parallel_size=pp,
        virtual_pipeline_model_parallel_size=vpp,
        tensor_model_parallel_size=2,
    )
    keys = [f"optimizer.state.{slot}.{_PROJECTION}" for slot in ("param", "exp_avg", "exp_avg_sq")]
    wrapped = [key.replace(".decoder.", ".module.module.decoder.") for key in keys]
    # Wrapped only, both (prefer canonical), and absent.
    metadata = {"distrib_optim_sharding_type": "fully_reshardable"}
    stored = [wrapped[0], wrapped[1], keys[1], "optimizer.state.param.conv1d.weight.q"]
    with mock.patch.object(
        checkpointing.dist_checkpointing, "load_tensors_metadata", return_value=stored
    ):
        aliases = checkpointing._configure_legacy_gtp_adam(None, args, metadata, "ckpt", 2)
    assert metadata["legacy_gtp_adam_projections"] == {_PROJECTION}
    assert aliases == ({keys[0]: wrapped[0]} if pp == 1 and vpp is None else {})


@pytest.mark.parametrize("saved_tp", [None, 2])
def test_legacy_gtp_adam_requires_original_tp_only_for_raw_projections(saved_tp):
    config = {"transformer": {"gtp_weight_remat_size": 2, "tensor_model_parallel_size": saved_tp}}
    metadata = {"distrib_optim_sharding_type": "fully_sharded_model_space"}
    raw = f"chained_0.optimizer.state.fp32_param.{_PROJECTION}"
    with mock.patch.object(checkpointing.dist_checkpointing, "load_tensors_metadata") as read:
        read.return_value = [raw + ".query", "optimizer.state.exp_avg.linear_fc1.weight"]
        assert not checkpointing._configure_legacy_gtp_adam(config, None, metadata, "ckpt", 4)
        assert "legacy_gtp_adam_projections" not in metadata
        read.return_value = [raw]
        with pytest.raises(ValueError, match="saved TP size"):
            checkpointing._configure_legacy_gtp_adam(config, None, metadata, "ckpt", 4)


@pytest.mark.parametrize(
    "gtp,semantic,mode",
    [
        (None, False, "fully_reshardable"),
        (2, True, "fully_reshardable"),
        (2, False, "dp_reshardable"),
    ],
)
def test_current_or_non_gtp_layout_skips_legacy_lookup(gtp, semantic, mode):
    metadata = {"distrib_optim_sharding_type": mode, "gtp_adam_semantic_sections": semantic}
    config = {"transformer": {"gtp_weight_remat_size": gtp}}
    args = SimpleNamespace(gtp_weight_remat_size=2)
    with mock.patch.object(checkpointing.dist_checkpointing, "load_tensors_metadata") as read:
        assert not checkpointing._configure_legacy_gtp_adam(config, args, metadata, "ckpt", 4)
        read.assert_not_called()


def test_local_layout_uses_saved_optimizer_schema():
    saved = {"distrib_optim_sharding_type": "fully_sharded_model_space"}
    layout = checkpointing._load_checkpoint_layout(
        {"content_metadata": saved}, checkpointing.CheckpointType.LOCAL
    )
    assert layout == saved
    layout["dp_cp_group"] = object()
    assert "dp_cp_group" not in saved
    legacy = checkpointing._load_checkpoint_layout({}, checkpointing.CheckpointType.LOCAL)
    assert legacy["distrib_optim_sharding_type"] == "dp_reshardable"
    assert checkpointing._load_checkpoint_layout({}, checkpointing.CheckpointType.GLOBAL) is None
