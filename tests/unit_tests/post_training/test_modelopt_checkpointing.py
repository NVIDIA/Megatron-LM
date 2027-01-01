# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for megatron/core/dist_checkpointing/strategies/modelopt.py.

Skipped automatically when modelopt is not installed.
"""

import sys
from argparse import Namespace
from unittest import mock

import pytest
import torch

pytest.importorskip("modelopt", reason="modelopt is not installed")

import modelopt.torch.opt as mto
import modelopt.torch.utils.distributed as mdist

from megatron.core import parallel_state
from megatron.core.post_training.modelopt import checkpointing as core_checkpointing
from megatron.core.post_training.modelopt.checkpointing import (
    _load_extra_state_from_sharded_checkpoint,
    forget_modelopt_checkpoint_layout,
    remove_per_module_state,
    restore_sharded_modelopt_state,
    save_modelopt_state,
    save_sharded_modelopt_state,
)


class TestModelOptImports:
    def test_modelopt_imports(self):
        modelopt_keys = [k for k in sys.modules if k == "modelopt" or k.startswith("modelopt.")]
        saved = {k: sys.modules.pop(k) for k in modelopt_keys}
        try:
            import megatron.core  # noqa: F401

            assert "modelopt" not in sys.modules
        finally:
            sys.modules.update(saved)


class TestRemovePerModuleState:
    def test_no_key_is_noop(self):
        state = {"other": 1}
        remove_per_module_state(state)
        assert state == {"other": 1}

    def test_removes_per_module_keys_keeps_others(self):
        state = {
            "modelopt_state_dict": [
                (
                    "mode",
                    {
                        "metadata": {
                            "quantizer_state": "a",
                            "subnet_config": "b",
                            "real_quantizer_state": "c",
                            "q_tensor_state": "d",
                            "keep": True,
                        }
                    },
                )
            ]
        }
        remove_per_module_state(state)
        meta = state["modelopt_state_dict"][0][1]["metadata"]
        assert not any(
            k in meta
            for k in ("quantizer_state", "subnet_config", "real_quantizer_state", "q_tensor_state")
        )
        assert meta["keep"] is True

    def test_missing_metadata_filled_with_empty_dict(self):
        state = {"modelopt_state_dict": [("mode", {})]}
        remove_per_module_state(state)
        assert state["modelopt_state_dict"][0][1]["metadata"] == {}


class TestSaveModeloptState:
    def test_not_converted_is_noop(self):
        state_dict = {}
        with mock.patch.object(mto.ModeloptStateManager, "is_converted", return_value=False):
            save_modelopt_state([mock.MagicMock()], state_dict)
        assert state_dict == {}

    def test_single_model_saved(self):
        fake_state = {"modelopt_state_dict": []}
        state_dict = {}
        with (
            mock.patch.object(mto.ModeloptStateManager, "is_converted", return_value=True),
            mock.patch.object(mto, "modelopt_state", return_value=fake_state),
        ):
            save_modelopt_state([mock.MagicMock()], state_dict)
        assert state_dict["modelopt_state"] is fake_state

    def test_multiple_models_use_indexed_keys(self, monkeypatch):
        # Saving does not set the global virtual pipeline rank.
        monkeypatch.setattr(
            parallel_state, "_VIRTUAL_PIPELINE_MODEL_PARALLEL_RANK", mock.sentinel.vp_rank
        )
        state_dict = {}
        with (
            mock.patch.object(mto.ModeloptStateManager, "is_converted", return_value=True),
            mock.patch.object(mto, "modelopt_state", side_effect=[{"i": i} for i in range(2)]),
        ):
            save_modelopt_state([mock.MagicMock(), mock.MagicMock()], state_dict)
        assert "modelopt_state_0" in state_dict
        assert "modelopt_state_1" in state_dict
        assert parallel_state._VIRTUAL_PIPELINE_MODEL_PARALLEL_RANK is mock.sentinel.vp_rank


class TestSaveShardedModeloptState:
    def test_multiple_models_raises(self):
        with (
            mock.patch.object(mto.ModeloptStateManager, "is_converted", return_value=True),
            mock.patch.object(mdist, "is_master", return_value=True),
            pytest.raises(ValueError, match="virtual pipeline"),
        ):
            save_sharded_modelopt_state([mock.MagicMock(), mock.MagicMock()], "/ckpt")

    def test_single_model_calls_save(self, tmp_path):
        with (
            mock.patch.object(mto.ModeloptStateManager, "is_converted", return_value=True),
            mock.patch.object(mto, "modelopt_state", return_value={"modelopt_state_dict": []}),
            mock.patch.object(mdist, "is_master", return_value=True),
            mock.patch("megatron.core.post_training.modelopt.checkpointing.save") as mock_save,
        ):
            save_sharded_modelopt_state([mock.MagicMock()], str(tmp_path))
        mock_save.assert_called_once()
        assert mock_save.call_args.args[1] == f"{tmp_path}/modelopt_state"


@pytest.fixture
def hooks(monkeypatch):
    """ModelOpt's checkpoint hooks, mocked."""
    hooks = mock.MagicMock()
    monkeypatch.setattr(core_checkpointing, "_modelopt_hooks", lambda: hooks)
    return hooks


@pytest.fixture
def no_hooks(monkeypatch):
    """A ModelOpt version without checkpoint hooks."""
    monkeypatch.setattr(core_checkpointing, "_modelopt_hooks", lambda: None)


class TestModelOptHooks:
    def test_restore_delegates(self, hooks, tmp_path):
        model = [mock.MagicMock()]
        with mock.patch.object(mto, "restore_from_modelopt_state") as mock_restore:
            restore_sharded_modelopt_state(model, tmp_path, prefix="model.")
        hooks.restore_sharded.assert_called_once_with(model, str(tmp_path), prefix="model.")
        mock_restore.assert_not_called()

    def test_save_strips_through_hooks(self, hooks, tmp_path):
        live = {"modelopt_state_dict": [("quantize", {"metadata": {"quantizer_state": {}}})]}

        def strip(state):
            for _, config in state["modelopt_state_dict"]:
                config["metadata"].clear()

        hooks.strip_per_module_state.side_effect = strip
        with (
            mock.patch.object(mto.ModeloptStateManager, "is_converted", return_value=True),
            mock.patch.object(mto, "modelopt_state", return_value=live),
            mock.patch.object(mdist, "is_master", return_value=True),
            mock.patch.object(core_checkpointing, "save") as mock_save,
        ):
            save_sharded_modelopt_state([mock.MagicMock()], str(tmp_path))
        # The stripped copy is saved; the model's own state keeps its metadata.
        assert mock_save.call_args.args[0] == {
            "modelopt_state_dict": [("quantize", {"metadata": {}})]
        }
        assert live["modelopt_state_dict"][0][1]["metadata"] == {"quantizer_state": {}}

    def test_forget_layout(self, hooks, monkeypatch):
        model = [mock.MagicMock()]
        forget_modelopt_checkpoint_layout(model)
        hooks.forget_checkpoint_layout.assert_called_once_with(model)
        monkeypatch.setattr(core_checkpointing, "_modelopt_hooks", lambda: None)
        forget_modelopt_checkpoint_layout(model)  # No-op without the hooks.

    def test_load_checkpoint_forgets_layout_even_on_failure(self, monkeypatch):
        from megatron.training import checkpointing

        forget = mock.Mock()
        monkeypatch.setattr(checkpointing, "has_nvidia_modelopt", True)
        monkeypatch.setattr(checkpointing, "forget_modelopt_checkpoint_layout", forget)
        model = [mock.MagicMock()]

        @checkpointing._forget_modelopt_checkpoint_layout_after
        def load(ddp_model, optimizer):
            raise RuntimeError("load failed")

        with pytest.raises(RuntimeError, match="load failed"):
            load(model, None)
        forget.assert_called_once_with(model)
        assert checkpointing.load_checkpoint.__wrapped__.__name__ == "load_checkpoint"


@pytest.mark.usefixtures("no_hooks")
class TestRestoreShardedModeloptState:
    def test_multiple_models_raises(self):
        with pytest.raises(ValueError, match="virtual pipeline"):
            restore_sharded_modelopt_state([mock.MagicMock(), mock.MagicMock()], "/ckpt")

    def test_missing_checkpoint_returns_early(self, tmp_path):
        with (
            mock.patch.object(mto.ModeloptStateManager, "is_converted", return_value=False),
            mock.patch.object(mto, "restore_from_modelopt_state") as mock_restore,
        ):
            restore_sharded_modelopt_state([mock.MagicMock()], str(tmp_path))
        mock_restore.assert_not_called()

    def test_restores_model(self, tmp_path):
        (tmp_path / "modelopt_state").mkdir()
        with (
            mock.patch.object(mto.ModeloptStateManager, "is_converted", return_value=False),
            mock.patch.object(
                mto, "restore_from_modelopt_state", side_effect=lambda m, _s: m
            ) as mock_restore,
            mock.patch(
                "megatron.core.post_training.modelopt.checkpointing.load_common_state_dict",
                return_value={"modelopt_version": "1.0"},
            ),
            mock.patch(
                "megatron.core.post_training.modelopt.checkpointing._load_extra_state_from_sharded_checkpoint"
            ),
            mock.patch("megatron.core.post_training.modelopt.checkpointing.logger", create=True),
        ):
            restore_sharded_modelopt_state([mock.MagicMock()], str(tmp_path))
        mock_restore.assert_called_once()


class TestLoadExtraStateFromShardedCheckpoint:
    def test_strips_prefix_and_filters_extra_state(self, tmp_path):
        prefix = "model."
        model = mock.MagicMock()
        model.sharded_state_dict.return_value = {
            f"{prefix}layer._extra_state": mock.MagicMock(),
            f"{prefix}layer.weight": mock.MagicMock(),
        }
        loaded = {f"{prefix}layer._extra_state": torch.tensor([1.0])}

        with mock.patch(
            "megatron.core.post_training.modelopt.checkpointing.load", return_value=loaded
        ) as mock_load:
            _load_extra_state_from_sharded_checkpoint(model, str(tmp_path), prefix)

        passed = mock_load.call_args.args[0]
        assert f"{prefix}layer._extra_state" in passed
        assert f"{prefix}layer.weight" not in passed

        loaded_dict = model.load_state_dict.call_args.args[0]
        assert "layer._extra_state" in loaded_dict
        assert f"{prefix}layer._extra_state" not in loaded_dict


class TestModelOptStartupDetection:
    """`should_use_modelopt_config` runs at startup, before any run config is registered, and decides
    which model config class the entry point builds; it inspects the load directory with the
    checkpoint policy built from the arguments. Run-time callers pass the registered section."""

    QUANTIZED = {"modelopt_state_dict": [("quantize", {})]}

    def _detect(self, monkeypatch, args, state, checkpoint=None):
        from megatron.post_training import checkpointing as modelopt_checkpointing
        from megatron.post_training.utils import should_use_modelopt_config
        from megatron.training import global_vars

        monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", None)
        monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
        directory = mock.MagicMock()
        directory.__truediv__.return_value.is_dir.return_value = True
        monkeypatch.setattr(modelopt_checkpointing, "get_load_checkpoint_path", lambda *a: "/ckpt")
        monkeypatch.setattr(modelopt_checkpointing, "Path", lambda path: directory)
        read = mock.Mock(return_value=state)
        monkeypatch.setattr(
            modelopt_checkpointing.dist_checkpointing, "load_common_state_dict", read
        )
        before = vars(args).copy()
        selected = should_use_modelopt_config(args, checkpoint=checkpoint)
        assert vars(args) == before
        return read, selected

    def test_sharded_modelopt_checkpoint_is_detected_before_any_run_config(self, monkeypatch):
        args = Namespace(load="/synthetic/modelopt", ckpt_format="torch_dist")
        read, selected = self._detect(monkeypatch, args, self.QUANTIZED)
        assert read.called and selected is True

    def test_distillation_only_state_is_not_modelopt(self, monkeypatch):
        args = Namespace(load="/synthetic/modelopt", ckpt_format="torch_dist")
        _, selected = self._detect(monkeypatch, args, {"modelopt_state_dict": [("kd_loss", {})]})
        assert selected is False

    def test_legacy_format_is_inspected_with_the_startup_policy(self, monkeypatch):
        from megatron.post_training import checkpointing as modelopt_checkpointing
        from megatron.post_training.utils import should_use_modelopt_config
        from megatron.training import global_vars

        args = Namespace(load="/synthetic/modelopt", ckpt_format="torch")
        monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", None)
        monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
        calls = []

        def base_load(path, run_args, rank0, *, checkpoint, **kwargs):
            calls.append((path, run_args, rank0, checkpoint))
            return {"modelopt_state": self.QUANTIZED}, path, False, None

        monkeypatch.setattr(modelopt_checkpointing, "_load_base_checkpoint", base_load)
        assert should_use_modelopt_config(args) is True
        assert not hasattr(args, "modelopt_enabled")
        ((path, run_args, rank0, checkpoint),) = calls
        assert path == "/synthetic/modelopt" and run_args is args and rank0 is False
        assert checkpoint.ckpt_format == "torch" and checkpoint.load == "/synthetic/modelopt"

    def test_run_time_callers_pass_the_registered_section(self, monkeypatch, run_config):
        run_config.checkpoint.load = "/section/modelopt"
        args = Namespace(load=None, ckpt_format="torch_dist")  # Deliberately stale.
        read, selected = self._detect(
            monkeypatch, args, self.QUANTIZED, checkpoint=run_config.checkpoint
        )
        assert read.called and selected is True


class TestModelOptCheckpointSelection:
    @pytest.mark.parametrize(
        "case, leaf",
        [
            ("text_tracker", "iter_0000010"),
            ("train_state", "iter_0000020"),
            ("train_state_only", "iter_0000020"),
            ("step", "iter_0000007"),
            ("step_without_tracker", "iter_0000007"),
            ("step_zero", "iter_0000000"),
            ("step_over_release", "iter_0000007"),
            ("release", "release"),
            ("train_state_release", "release"),
            ("pretrained_fallback", "iter_0000020"),
            ("iteration_dir", "iter_0000005"),
            ("pretrained_iteration_dir", "iter_0000005"),
        ],
    )
    def test_detection_restoration_and_weights_select_the_same_checkpoint(
        self, monkeypatch, tmp_path, case, leaf
    ):
        from megatron.post_training import checkpointing as modelopt_checkpointing
        from megatron.post_training.utils import should_use_modelopt_config
        from megatron.training import checkpointing
        from megatron.training.config import CheckpointConfig
        from megatron.training.state import TrainState
        from megatron.training.utils.checkpoint_utils import get_checkpoint_train_state_filename

        load_dir = tmp_path / "load"
        load_dir.mkdir()
        root = tmp_path / "pretrained" if case.startswith("pretrained") else load_dir
        root.mkdir(exist_ok=True)
        if case not in ("train_state_only", "step_without_tracker"):
            (root / "latest_checkpointed_iteration.txt").write_text(
                "release" if case in ("release", "step_over_release") else "10"
            )
        if case in (
            "train_state",
            "train_state_only",
            "train_state_release",
            "pretrained_fallback",
        ):
            torch.save(
                TrainState(iteration=20, release=case == "train_state_release").state_dict(),
                get_checkpoint_train_state_filename(str(root), prefix="latest"),
            )
        selected = root / leaf
        (selected / "modelopt_state").mkdir(parents=True)
        load, pretrained = str(load_dir), None
        if case.endswith("iteration_dir"):
            # An iteration directory selects itself; the root's tracker (10) is not consulted.
            (selected / "metadata.json").write_text("{}")
            if case == "iteration_dir":
                load = str(selected)
            else:
                pretrained = str(selected)
        elif case == "pretrained_fallback":
            pretrained = str(root)
        elif case == "train_state_only":
            # The train-state file must count as a checkpoint even without a text tracker.
            pretrained = str(tmp_path / "unused-fallback")
        ckpt_step = {"step_zero": 0}.get(case, 7 if case.startswith("step") else None)
        checkpoint = CheckpointConfig(
            load=load, pretrained_checkpoint=pretrained, ckpt_step=ckpt_step
        )
        original = vars(checkpoint).copy()
        args = Namespace(load="/stale", ckpt_format="torch")
        read_state = mock.Mock(return_value={"modelopt_state_dict": [("quantize", {})]})
        restore = mock.Mock()
        monkeypatch.setattr(
            modelopt_checkpointing.dist_checkpointing, "load_common_state_dict", read_state
        )
        monkeypatch.setattr(modelopt_checkpointing, "restore_sharded_modelopt_state", restore)
        assert should_use_modelopt_config(args, checkpoint=checkpoint) is True
        model = mock.Mock()
        modelopt_checkpointing.load_modelopt_state(model, checkpoint=checkpoint)
        read_state.assert_called_once_with(str(selected / "modelopt_state"))
        restore.assert_called_once_with([model], selected)

        # The actual base loader selects the same directory; stop at the tensor reader.
        reads = []

        def read_weights(directory, run_args, rank0, state_dict, iteration, release, **kwargs):
            reads.append(
                checkpointing.get_checkpoint_name(
                    directory, iteration, release, return_base_dir=True
                )
            )
            return {}, reads[-1], release, checkpointing.CheckpointType.GLOBAL

        monkeypatch.setattr(
            checkpointing, "_get_checkpoint_format", mock.Mock(return_value="torch_dist")
        )
        monkeypatch.setattr(checkpointing, "_load_global_dist_base_checkpoint", read_weights)
        resolved, fallback = checkpointing.resolve_checkpoint_load_dir(checkpoint)
        assert fallback is case.startswith("pretrained")
        checkpointing._load_base_checkpoint(resolved, args, rank0=True, checkpoint=checkpoint)
        assert reads == [str(selected)]
        assert vars(checkpoint) == original and vars(args) == dict(
            load="/stale", ckpt_format="torch"
        )

    def test_ensure_modelopt_transformations_matches_startup_detection(
        self, monkeypatch, run_config
    ):
        from megatron.post_training import utils as modelopt_utils
        from megatron.training.models import ModelTransformConfig

        monkeypatch.setattr(modelopt_utils, "has_modelopt_checkpoint", lambda checkpoint: False)
        assert (
            modelopt_utils.ensure_modelopt_transformations(run_config.model, run_config.checkpoint)
            is False
        )
        assert run_config.model.transformations is None

        monkeypatch.setattr(modelopt_utils, "has_modelopt_checkpoint", lambda checkpoint: True)
        assert (
            modelopt_utils.ensure_modelopt_transformations(run_config.model, run_config.checkpoint)
            is True
        )
        assert run_config.model.transformations == ModelTransformConfig()

        # Already-configured transformations are left intact.
        explicit = ModelTransformConfig(lsq_scale_lr=1e-4)
        run_config.model.transformations = explicit
        assert (
            modelopt_utils.ensure_modelopt_transformations(run_config.model, run_config.checkpoint)
            is False
        )
        assert run_config.model.transformations is explicit

        # restore_modelopt_state=True also enables transformations without touching disk.
        run_config.model.transformations = None
        run_config.model.restore_modelopt_state = True
        monkeypatch.setattr(modelopt_utils, "has_modelopt_checkpoint", lambda checkpoint: False)
        assert (
            modelopt_utils.ensure_modelopt_transformations(run_config.model, run_config.checkpoint)
            is True
        )
        assert run_config.model.transformations == ModelTransformConfig()

        # PP > 1 with VPP is rejected through the shared ModelTransformConfig validator.
        run_config.model.transformer.pipeline_model_parallel_size = 2
        run_config.model.transformer.virtual_pipeline_model_parallel_size = 2
        with pytest.raises(ValueError, match="virtual pipeline parallel"):
            run_config.model.validate()
