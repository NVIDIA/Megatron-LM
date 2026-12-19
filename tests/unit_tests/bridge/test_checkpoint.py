# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Exercise the conversion checkpoint envelope using real distributed checkpoint I/O."""

from pathlib import Path

import pytest
import torch

from megatron.bridge.conversion.checkpoint import (
    load_megatron_model,
    load_model_config,
    resolve_checkpoint_path,
    save_megatron_model,
)
from megatron.bridge.models.common.hybrid.model_config import BridgeHybridModelConfig
from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("release", [False, True])
def test_auto_config_uses_tracker_not_newer_unpublished_directory(tmp_path_dist_ckpt, release):
    from megatron.bridge import AutoBridge
    from tests.unit_tests.bridge.qwen_vl.test_qwen35_vl_bridge import _qwen35_vl_config

    Utils.initialize_model_parallel(1, 1)
    try:
        reference = _qwen35_vl_config(moe=False)
        config = AutoBridge.from_hf_config(reference).get_model_config()
        config.vocab_size = 256
        with TempNamedDir(tmp_path_dist_ckpt / "tracked-config") as directory:
            directory = Path(directory)
            save_megatron_model([SmallModel(config)], directory)
            if torch.distributed.get_rank() == 0:
                reference.save_pretrained(directory / "reference")
                (directory / "iter_0000001").mkdir()
                if release:
                    (directory / "iter_0000000").rename(directory / "release")
                    (directory / "latest_checkpointed_iteration.txt").write_text("release")
            torch.distributed.barrier()
            restored = AutoBridge.from_auto_config(str(directory), str(directory / "reference"))
            assert restored.hf_pretrained.text_config.vocab_size == 256
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "case, leaf",
    [
        ("text_tracker", "iter_0000010"),
        ("train_state", "iter_0000020"),
        ("train_state_only", "iter_0000020"),
        ("step_zero", "iter_0000000"),
        ("iteration_dir", "iter_0000005"),
        ("release_dir", "release"),
        ("named_dir", "export"),
    ],
)
def test_conversion_resolves_checkpoints_as_training_does(tmp_path, monkeypatch, case, leaf):
    """Conversion reads a torch_dist directory under any name as given, and resolves a root
    through the training resolver (train-state tracker first, explicit steps). It reads the
    trackers without collectives because it may run on one rank."""
    from megatron.training.state import TrainState
    from megatron.training.utils.checkpoint_utils import get_checkpoint_train_state_filename

    root = tmp_path / "ckpt"
    selected = root / leaf
    selected.mkdir(parents=True)
    (selected / "metadata.json").write_text('{"sharded_backend": "torch_dist"}')
    if case != "train_state_only":
        (root / "latest_checkpointed_iteration.txt").write_text("10")
    if case.startswith("train_state"):
        torch.save(
            TrainState(iteration=20).state_dict(),
            get_checkpoint_train_state_filename(str(root), prefix="latest"),
        )

    def no_collective(*args, **kwargs):
        raise AssertionError("conversion must not enter a collective")

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", no_collective)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", no_collective)
    path = selected if case.endswith("_dir") else root
    ckpt_step = 0 if case == "step_zero" else None
    assert resolve_checkpoint_path(path, ckpt_step=ckpt_step) == selected


def test_conversion_rejects_a_step_for_a_directory_without_an_iteration_name(tmp_path):
    directory = tmp_path / "export"
    directory.mkdir()
    (directory / "metadata.json").write_text('{"sharded_backend": "torch_dist"}')
    with pytest.raises(ValueError, match="iteration is unknown"):
        resolve_checkpoint_path(directory, ckpt_step=5)


def test_conversion_reports_a_missing_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="Not a torch_dist checkpoint directory"):
        resolve_checkpoint_path(tmp_path)


class SmallModel(torch.nn.Module):
    """Keep checkpoint testing independent of the model family's expensive kernels."""

    def __init__(self, config):
        super().__init__()
        self.model_config = config
        self.weight = torch.nn.Parameter(torch.zeros(4, 4, device="cuda"))

    def sharded_state_dict(self, metadata=None):
        return {
            "weight": ShardedTensor.from_rank_offsets(
                "weight", self.weight, replica_id=(0, 0, torch.distributed.get_rank())
            )
        }


class SmallBuilder:
    def get_model(self, config, *, load_weights, wrap_with_ddp):
        assert load_weights is False
        assert wrap_with_ddp is False
        return [SmallModel(config)]


@pytest.mark.parametrize(("saved_pp", "load_pp"), [(1, 1), (2, 2), (2, 1)])
def test_native_weights_and_model_config_round_trip_without_training_args(
    tmp_path_dist_ckpt, saved_pp, load_pp
):
    Utils.initialize_model_parallel(1, 1)
    try:
        config = BridgeHybridModelConfig(
            transformer=TransformerConfig(
                num_layers=2,
                hidden_size=16,
                num_attention_heads=2,
                pipeline_model_parallel_size=saved_pp,
                pipeline_model_parallel_layout=(
                    [["embedding", "decoder"], ["decoder", "loss"]] if saved_pp == 2 else None
                ),
            ),
            hybrid_layer_pattern="*|*" if saved_pp == 2 else "**",
            vocab_size=128,
            seq_length=64,
        )
        model = SmallModel(config)
        with torch.no_grad():
            model.weight.copy_(torch.arange(16, device="cuda").reshape(4, 4))

        with TempNamedDir(tmp_path_dist_ckpt / "bridge-roundtrip") as directory:
            save_megatron_model([model], directory)
            checkpoint = resolve_checkpoint_path(directory)
            restored_config, _ = load_model_config(checkpoint)
            assert type(restored_config) is type(config)
            assert restored_config.vocab_size == 128
            assert restored_config.seq_length == 64
            overrides = {"pipeline_model_parallel_size": load_pp}
            if saved_pp == load_pp == 2:
                # The export launcher supplies both the outer pattern and the nested layout.
                overrides["hybrid_layer_pattern"] = "*|*"
                overrides["pipeline_model_parallel_layout"] = config.pipeline_model_parallel_layout
            [restored] = load_megatron_model(SmallBuilder(), directory, mp_overrides=overrides)
            assert torch.equal(restored.weight, model.weight)
            if load_pp == 1:
                assert restored.model_config.pipeline_model_parallel_layout is None
                assert restored.model_config.hybrid_layer_pattern == "**"
            else:
                assert restored.model_config.hybrid_layer_pattern == "*|*"

            # Publishing into an existing iteration must not replace a prior export.
            with pytest.raises(RuntimeError, match="FileExistsError"):
                save_megatron_model([model], directory)
    finally:
        Utils.destroy_model_parallel()
