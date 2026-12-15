# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import os
from contextlib import nullcontext
from unittest.mock import Mock, patch

import pytest

from megatron.post_training import model_config as mc
from megatron.post_training import model_hooks
from megatron.post_training import utils as modelopt_utils
from megatron.training.argument_utils import (
    pretrain_cfg_container_from_args,
    resolve_tokenizer_vocab_size,
)
from megatron.training.config.instantiate_utils import InstantiationMode
from megatron.training.models.gpt import GPTModelBuilder
from megatron.training.models.hybrid import HybridModelBuilder
from tests.unit_tests.post_training.conftest import make_modelopt_test_args

_NON_MODELOPT_OPTION_OVERRIDES = (
    {"export_te_mcore_model": True},
    {"export_default_te_spec": True},
    {"export_force_local_attention": True},
    {"export_real_quant_cfg": "fp8_real_quant"},
    {"export_kd_teacher_model_config": "/teacher.yaml"},
    {"export_kd_teacher_ckpt_format": "torch_dist"},
    {"export_kd_cfg": "/kd.yaml"},
    {"qad_train_target": "base"},
    {"freeze_base_for_mtp": True},
    {"lsq_scale_lr": 1e-4},
    {"qk_l2_norm": True},
    {"export_offline_model": True},
)


@pytest.mark.parametrize(
    "overrides,load,checkpoint_has_state,expected,assert_args_unchanged",
    [
        ({"modelopt_enabled": True}, None, False, True, True),
        ({"export_kd_teacher_load": "/teacher"}, None, False, True, True),
        ({}, "/modelopt-checkpoint", True, True, False),
        ({}, None, False, False, False),
        *[(option, None, False, False, False) for option in _NON_MODELOPT_OPTION_OVERRIDES],
    ],
)
def test_should_use_modelopt_config(
    overrides, load, checkpoint_has_state, expected, assert_args_unchanged
):
    args = make_modelopt_test_args(**overrides)
    args.load = load
    original_args = vars(args).copy()
    patch_ctx = (
        patch("megatron.post_training.checkpointing.has_modelopt_state", return_value=True)
        if checkpoint_has_state
        else nullcontext()
    )
    with patch_ctx as has_state:
        result = modelopt_utils.should_use_modelopt_config(args)
    assert result is expected
    if checkpoint_has_state:
        has_state.assert_called_once()
        assert has_state.call_args.args == (load,)
        checkpoint = has_state.call_args.kwargs["checkpoint"]
        assert checkpoint.load == load and checkpoint.ckpt_format == args.ckpt_format
    if assert_args_unchanged:
        assert vars(args) == original_args


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("kd", [False, True])
def test_whole_run_yaml_roundtrip(tmp_path, hybrid, training, kd):
    args = make_modelopt_test_args(
        hybrid_layer_pattern="M*" if hybrid else None,
        export_kd_teacher_load=str(tmp_path) if kd else None,
    )
    args.load = "/student"
    # The transform config must preserve every setting needed to rebuild the specs.
    model = mc.modelopt_model_config_from_args(args)
    if training:
        cfg = pretrain_cfg_container_from_args(args, model)
        cfg.distillation = mc.distillation_config_from_args(args, model)
    else:
        cfg = mc.modelopt_inference_config_from_args(args)
    path = tmp_path / "run.yaml"
    cfg.to_yaml(str(path))
    assert "modelopt_gpt_layer_spec" not in path.read_text()
    assert "modelopt_mtp_layer_spec" not in path.read_text()
    restored = type(cfg).from_yaml(str(path), mode=InstantiationMode.STRICT)
    restored.validate()
    assert restored.model.get_builder_cls() is (HybridModelBuilder if hybrid else GPTModelBuilder)
    assert restored.checkpoint.load == "/student"
    assert restored.model.transformations == model.transformations
    assert not hasattr(restored.model.transformations, "load")
    if training and kd:
        assert restored.distillation.teacher_load == str(tmp_path)
        assert (
            restored.distillation.teacher_model.get_builder_cls()
            is restored.model.get_builder_cls()
        )
        assert restored.distillation.loss == cfg.distillation.loss
    elif training:
        assert restored.distillation is None
    else:
        assert "distillation" not in cfg.to_dict()  # inference never distills
    # Changing the only student checkpoint reference must affect transformation restoration.
    restored.checkpoint.load = "/replacement"
    with patch.object(
        model_hooks, "restore_modelopt_state_hook", return_value=lambda x: x
    ) as restore:
        model_hooks.modelopt_setup_hooks(restored.model, restored.checkpoint)
    restore.assert_called_once_with("/replacement", restored.checkpoint)


def _save_checkpoint(root, cfg=None, iteration=1):
    """Write a torch_dist checkpoint's metadata, tracker and, if given, run_config.yaml."""
    from megatron.core.dist_checkpointing.core import CheckpointingConfig, save_config
    from megatron.training.checkpointing import get_checkpoint_name, get_checkpoint_tracker_filename
    from megatron.training.utils.checkpoint_utils import get_checkpoint_run_config_filename

    path = get_checkpoint_name(str(root), iteration, False, return_base_dir=True)
    os.makedirs(path)
    save_config(CheckpointingConfig("torch_dist"), path)
    if cfg is not None:
        cfg.to_yaml(get_checkpoint_run_config_filename(path))
    with open(get_checkpoint_tracker_filename(str(root)), "w") as tracker:
        tracker.write(str(iteration))


def test_saved_model_config_keeps_its_architecture_at_the_launch_layout(tmp_path):
    saved = mc.modelopt_inference_config_from_args(make_modelopt_test_args(hidden_size=256))
    saved.model.transformer.context_parallel_size = 2
    saved.model.transformer.max_seq_length_per_sample = 64
    _save_checkpoint(tmp_path, saved)
    args = make_modelopt_test_args(export_default_te_spec=True)
    args.load = str(tmp_path)

    cfg = mc.modelopt_inference_config_from_args(args)

    transformer = cfg.model.transformer
    assert transformer.hidden_size == 256  # The checkpoint's architecture, not the CLI's.
    assert transformer.context_parallel_size == args.context_parallel_size == 1
    assert transformer.max_seq_length_per_sample == args.seq_length
    assert cfg.model.transformations.default_te_spec


def test_saved_model_config_reshards_pp_and_clears_training_settings(tmp_path):
    import torch

    # Case 1: PP=1 checkpoint with pipeline_dtype=None and cpu_offloading=True launched at PP=2.
    saved_pp1 = mc.modelopt_inference_config_from_args(
        make_modelopt_test_args(num_layers=4, hidden_size=256)
    )
    saved_pp1.model.transformer.bf16 = True
    saved_pp1.model.transformer.params_dtype = torch.bfloat16
    saved_pp1.model.transformer.pipeline_dtype = None
    saved_pp1.model.transformer.cpu_offloading = True
    pp1_dir = tmp_path / "pp1"
    _save_checkpoint(pp1_dir, saved_pp1)

    pp2_args = make_modelopt_test_args(
        num_layers=4, pipeline_model_parallel_size=2, world_size=2
    )
    pp2_args.load = str(pp1_dir)
    cfg_pp2 = mc.modelopt_inference_config_from_args(pp2_args)
    assert cfg_pp2.model.transformer.pipeline_model_parallel_size == 2
    assert cfg_pp2.model.transformer.pipeline_dtype == torch.bfloat16
    assert cfg_pp2.model.transformer.microbatch_group_size_per_vp_stage == 2
    assert cfg_pp2.model.transformer.cpu_offloading is False

    # Case 2: PP=2, TP=2 training checkpoint with training-only/derived settings launched at PP=1, TP=1.
    saved_train = mc.modelopt_inference_config_from_args(
        make_modelopt_test_args(num_layers=4, hidden_size=256)
    )
    saved_train.model.transformer.pipeline_model_parallel_size = 2
    saved_train.model.transformer.tensor_model_parallel_size = 2
    saved_train.model.transformer.defer_embedding_wgrad_compute = True
    saved_train.model.transformer.gradient_accumulation_fusion = True
    saved_train.model.transformer.microbatch_group_size_per_vp_stage = 2
    saved_train.model.transformer.tensor_parallel_num_weight_shards = 4
    saved_train.model.transformer.gtp_weight_remat_size = 2
    saved_train.model.transformer.recompute_granularity = "full"
    saved_train.model.transformer.recompute_method = "uniform"
    saved_train.model.transformer.recompute_num_layers = 1
    saved_train.model.transformer.distribute_saved_activations = True
    pp2_dir = tmp_path / "pp2"
    _save_checkpoint(pp2_dir, saved_train)

    pp1_args = make_modelopt_test_args(
        num_layers=4, pipeline_model_parallel_size=1, tensor_model_parallel_size=1
    )
    pp1_args.load = str(pp2_dir)
    cfg_pp1 = mc.modelopt_inference_config_from_args(pp1_args)
    t = cfg_pp1.model.transformer
    assert t.pipeline_model_parallel_size == 1
    assert t.tensor_model_parallel_size == 1
    assert t.microbatch_group_size_per_vp_stage == 1
    assert t.defer_embedding_wgrad_compute is False
    assert t.gtp_weight_remat_size == 1
    assert t.tensor_parallel_num_weight_shards == 1
    assert t.recompute_granularity is None
    assert t.distribute_saved_activations is False


def test_checkpoints_without_a_saved_model_config_are_built_from_the_cli(tmp_path):
    args = make_modelopt_test_args()
    args.load = str(tmp_path)
    assert mc._saved_model_config(args) is None  # No checkpoint yet.
    _save_checkpoint(tmp_path)
    assert mc._saved_model_config(args) is None  # A checkpoint without run_config.yaml.


def test_saved_model_vocab_size_sets_the_padded_vocabulary():
    args = make_modelopt_test_args()
    model = mc.modelopt_model_config_from_args(make_modelopt_test_args())
    model.vocab_size = 257
    model.should_pad_vocab = True
    model.make_vocab_size_divisible_by = 128

    with patch.object(mc, "_saved_model_config", return_value=model):
        cfg = mc.modelopt_inference_config_from_args(args)

    assert cfg.model is model
    assert cfg.model.vocab_size == 257
    assert cfg.tokenizer.padded_vocab_size == 384


def test_tokenizer_finalizes_same_model_used_for_build():
    cfg = mc.modelopt_inference_config_from_args(make_modelopt_test_args())
    model = cfg.model
    model.vocab_size = None
    cfg.tokenizer.padded_vocab_size = 32768
    resolve_tokenizer_vocab_size(cfg)
    with (
        patch("megatron.core.process_groups_config.ProcessGroupCollection.use_mpu_process_groups"),
        patch.object(GPTModelBuilder, "build_distributed_models") as build,
    ):
        mc.build_inference_models(cfg)
    assert cfg.model is model
    assert model.vocab_size == 32768
    assert model.should_pad_vocab is False
    build.assert_called_once()


@pytest.mark.parametrize(
    "field,value", [("tp_comm_overlap", True), ("cross_entropy_fusion_impl", "te")]
)
def test_direct_config_validates_kd_incompatibilities(tmp_path, field, value):
    args = make_modelopt_test_args(export_kd_teacher_load=str(tmp_path))
    model = mc.modelopt_model_config_from_args(args)
    cfg = pretrain_cfg_container_from_args(args, model)
    cfg.distillation = mc.distillation_config_from_args(args, model)
    setattr(cfg.model.transformer, field, value)
    with pytest.raises(ValueError, match="incompatible"):
        cfg.validate()


def test_container_rejects_unresolved_teacher_before_checking_student(tmp_path):
    args = make_modelopt_test_args(export_kd_teacher_load=str(tmp_path))
    model = mc.modelopt_model_config_from_args(args)
    cfg = pretrain_cfg_container_from_args(args, model)
    cfg.distillation = mc.distillation_config_from_args(args, model)
    cfg.distillation.teacher_model = None
    with pytest.raises(ValueError, match="resolved teacher_model"):
        cfg.validate()


def test_direct_training_config_rejects_manual_gc(tmp_path):
    args = make_modelopt_test_args(export_kd_teacher_load=str(tmp_path))
    model = mc.modelopt_model_config_from_args(args)
    cfg = pretrain_cfg_container_from_args(args, model)
    cfg.distillation = mc.distillation_config_from_args(args, model)
    cfg.train.manual_gc = True
    with pytest.raises(ValueError, match="manual_gc"):
        cfg.validate()


def test_inference_uses_config_without_cli_enable_flag():
    from argparse import Namespace

    from megatron.inference import utils

    args = Namespace(
        load="/configured",
        ckpt_format="torch_dist",
        inference_ckpt_non_strict=False,
        checkpoint_model_prefix="",
        transformer_impl="transformer_engine",
    )
    stage = Mock()
    cfg = Mock(
        model=Mock(transformations=object()),
        checkpoint=Namespace(load="/configured", ckpt_format="torch_dist"),
    )
    loaded = []
    with (
        patch.object(utils, "get_args", return_value=args),
        patch.object(utils, "get_run_config", return_value=cfg),
        patch.object(utils, "build_inference_models", return_value=[stage]) as build,
        patch.object(utils, "get_model_builder") as legacy_builder,
        patch.object(
            utils, "load_checkpoint", side_effect=lambda **kw: loaded.append(kw["ddp_model"])
        ),
    ):
        assert utils.get_model_for_inference() is stage
    legacy_builder.assert_not_called()
    build.assert_called_once_with(cfg)
    assert loaded == [[stage]]


@pytest.mark.parametrize(
    "hybrid,builder_cls", [(False, GPTModelBuilder), (True, HybridModelBuilder)]
)
def test_checkpoint_detected_inference_config_defaults_unregistered_modelopt_options(
    hybrid, builder_cls
):
    """Checkpoint detection works for entry points that did not register ModelOpt CLI flags."""
    from megatron.inference import utils

    args = make_modelopt_test_args(hybrid_layer_pattern="M*" if hybrid else None)
    args.load = "/modelopt-checkpoint"
    modelopt_only_options = (
        "export_offline_model",
        "freeze_base_for_mtp",
        "export_default_te_spec",
        "export_force_local_attention",
        "export_real_quant_cfg",
    )
    for name in modelopt_only_options:
        delattr(args, name)

    with patch.object(utils, "should_use_modelopt_config", return_value=True):
        cfg = utils.inference_config_from_args(args)

    assert cfg.model.get_builder_cls() is builder_cls
    assert cfg.model.transformations == mc.ModelTransformConfig()
    assert all(not hasattr(args, name) for name in modelopt_only_options)


def test_inference_config_without_modelopt_uses_plain_container():
    from megatron.inference import utils

    args = Mock()
    with (
        patch.object(utils, "should_use_modelopt_config", return_value=False),
        patch.object(utils, "inference_cfg_container_from_args") as plain,
        patch.object(utils, "modelopt_inference_config_from_args") as modelopt,
    ):
        assert utils.inference_config_from_args(args) is plain.return_value
    plain.assert_called_once_with(args)
    modelopt.assert_not_called()


def test_inference_rejects_custom_pg_collection_for_modelopt_config():
    from argparse import Namespace

    from megatron.inference import utils

    args = Namespace(load="/modelopt-ckpt", modelopt_enabled=False)
    cfg = Mock(model=Mock(transformations=object()))
    with (
        patch.object(utils, "get_args", return_value=args),
        patch.object(utils, "get_run_config", return_value=cfg),
        pytest.raises(ValueError, match="Custom inference process groups are not supported"),
    ):
        utils.get_model_for_inference(pg_collection=Mock())
