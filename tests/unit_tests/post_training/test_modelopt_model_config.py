# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for building ModelOpt model configs/hooks that use the stock GPT/Hybrid builders."""

import functools
import warnings
from argparse import Namespace
from unittest.mock import Mock, patch

import pytest
import torch
import yaml

from megatron.core.transformer import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.post_training import model_config as mc
from megatron.post_training import model_hooks
from megatron.training.argument_utils import gpt_config_from_args, hybrid_config_from_args
from megatron.training.config import CheckpointConfig
from megatron.training.models.base import ModelConfig, compose_hooks
from megatron.training.models.distillation import DistillationConfig, validate_distillation_student
from megatron.training.models.gpt import GPTModelBuilder, GPTModelConfig, default_layer_spec
from megatron.training.models.hybrid import (
    HybridModelBuilder,
    HybridModelConfig,
    resolve_hybrid_stack_spec,
)
from megatron.training.models.transforms import ModelTransformConfig
from tests.unit_tests.post_training.conftest import make_modelopt_test_args


class TestDistillationConfigFromArgs:
    def test_none_without_teacher(self):
        args = make_modelopt_test_args()
        student = mc.modelopt_model_config_from_args(args)
        assert mc.distillation_config_from_args(args, student) is None

    def test_maps_kd_arguments_and_reads_loss_yaml(self, tmp_path):
        teacher_yaml = tmp_path / "teacher.yaml"
        teacher_yaml.write_text(
            yaml.safe_dump(
                {
                    "num_layers": 4,
                    "untie_embeddings_and_output_weights": True,
                    "rotary_base": 500000,
                }
            )
        )
        kd_yaml = tmp_path / "kd.yaml"
        kd_yaml.write_text(
            yaml.safe_dump(
                {"logit_kl_temperature": 2.0, "intermediate_layer_pairs": [["a", "b", "mse"]]}
            )
        )
        args = make_modelopt_test_args(
            export_kd_teacher_load=str(tmp_path),
            export_kd_teacher_model_config=str(teacher_yaml),
            export_kd_teacher_ckpt_format="torch_dist",
            export_kd_cfg=str(kd_yaml),
        )
        student = mc.modelopt_model_config_from_args(args)

        distillation = mc.distillation_config_from_args(args, student)

        assert distillation.teacher_load == str(tmp_path)
        assert distillation.teacher_ckpt_format == "torch_dist"
        assert distillation.loss == {
            "logit_kl_temperature": 2.0,
            "intermediate_layer_pairs": [["a", "b", "mse"]],
        }
        assert distillation.teacher_model.transformer.num_layers == 4
        assert distillation.teacher_model.share_embeddings_and_output_weights is False
        assert distillation.teacher_model.rotary_base == 500000
        assert student.share_embeddings_and_output_weights is True
        assert distillation.teacher_model.transformations is not student.transformations
        assert distillation.teacher_model.transformations.qad_train_target is None
        assert distillation.teacher_model.transformations.lsq_scale_lr is None
        assert (
            distillation.teacher_model.transformations.real_quant_cfg
            == student.transformations.real_quant_cfg
        )
        assert student.transformer.num_layers == 2  # the student config is untouched

    def test_loss_yaml_is_passed_through_unchanged(self, tmp_path):
        # Fields follow the installed ModelOpt version, so unknown keys are not rejected here.
        kd_yaml = tmp_path / "kd.yaml"
        kd_yaml.write_text(yaml.safe_dump({"kd_loss_alpha": 0.5, "logit_kl_top_p": 0.9}))
        args = make_modelopt_test_args(
            export_kd_teacher_load=str(tmp_path), export_kd_cfg=str(kd_yaml)
        )
        distillation = mc.distillation_config_from_args(
            args, mc.modelopt_model_config_from_args(args)
        )
        assert distillation.loss == {"kd_loss_alpha": 0.5, "logit_kl_top_p": 0.9}


class TestDistillationConfig:
    def test_default_loss_is_empty(self):
        assert DistillationConfig(teacher_load="/t").loss == {}

    def test_loss_is_accepted_by_modelopt(self):
        import modelopt.torch.distill.plugins.megatron as mtd_mcore

        config = DistillationConfig(
            teacher_load="/t", loss={"logit_kl_temperature": 2.0, "logit_kl_topk": 8}
        )
        modelopt_config = mtd_mcore.DistillationConfig(**config.loss)
        assert modelopt_config.logit_kl_topk == 8

    def test_validate_rejects_non_mapping_loss(self):
        config = DistillationConfig(teacher_load="/t", teacher_model=Mock(), loss=["x"])
        with pytest.raises(ValueError, match="mapping"):
            config.validate()

    def test_validate_requires_resolved_teacher(self):
        with pytest.raises(ValueError, match="resolved teacher_model"):
            DistillationConfig(teacher_load="/t").validate()

    def test_validate_validates_teacher_model(self):
        teacher = Mock()
        teacher.validate.side_effect = ValueError("bad teacher")
        with pytest.raises(ValueError, match="bad teacher"):
            DistillationConfig(teacher_load="/t", teacher_model=teacher).validate()

    @staticmethod
    def _student_config(**transformer_overrides):
        transformer = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=1,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            pipeline_dtype=None,
        )
        for name, value in transformer_overrides.items():
            setattr(transformer, name, value)
        return GPTModelConfig(transformer=transformer, vocab_size=32000)

    @staticmethod
    def _distillation_with_teacher(**teacher_overrides):
        teacher = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=1,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            pipeline_dtype=None,
        )
        for name, value in teacher_overrides.items():
            setattr(teacher, name, value)
        return DistillationConfig(
            teacher_load="/ckpt/teacher",
            teacher_model=GPTModelConfig(transformer=teacher, vocab_size=32000),
        )

    @pytest.mark.parametrize(
        "attr", ["tensor_model_parallel_size", "pipeline_model_parallel_size", "pipeline_dtype"]
    )
    def test_validate_student_rejects_mismatched_parallelism_or_dtype(self, attr):
        distillation = self._distillation_with_teacher(**{attr: 2})
        with pytest.raises(ValueError, match=f"same {attr}"):
            validate_distillation_student(distillation, self._student_config())

    def test_dense_teacher_ignores_student_expert_parallelism(self):
        distillation = self._distillation_with_teacher()
        student = self._student_config(num_moe_experts=8, expert_model_parallel_size=2)
        validate_distillation_student(distillation, student)

    def test_moe_teacher_must_match_student_expert_parallelism(self):
        distillation = self._distillation_with_teacher(num_moe_experts=8)
        student = self._student_config(num_moe_experts=8, expert_model_parallel_size=2)
        with pytest.raises(ValueError, match="same expert_model_parallel_size"):
            validate_distillation_student(distillation, student)


class TestModelOptModelConfigFromArgs:
    def test_gpt_uses_stock_builder_and_modelopt_spec(self):
        args = make_modelopt_test_args(
            export_force_local_attention=True, export_real_quant_cfg="None"
        )

        config = mc.modelopt_model_config_from_args(args)

        assert isinstance(config, GPTModelConfig)
        assert config.get_builder_cls() is GPTModelBuilder
        assert config.transformer_layer_spec is None
        assert config.mtp_layer_spec is None
        spec = object()
        with patch(
            "megatron.core.post_training.modelopt.gpt.model_specs.get_gpt_modelopt_spec",
            return_value=spec,
        ) as get_spec:
            assert default_layer_spec(config, vp_stage=None) is spec
        get_spec.assert_called_once_with(
            config=config.transformer,
            local_core_attention=True,
            remap_te_layernorm=True,
            real_quant_cfg="None",
        )

    def test_gpt_default_te_spec_honors_disable_moe_grouped_gemm(self):
        args = make_modelopt_test_args(export_default_te_spec=True)

        config = mc.modelopt_model_config_from_args(args, disable_moe_grouped_gemm=True)

        with patch(
            "megatron.core.post_training.modelopt.gpt.model_specs."
            "get_gpt_layer_with_transformer_engine_spec"
        ) as get_spec:
            default_layer_spec(config, vp_stage=None)
        assert get_spec.call_args.args[1] is False  # moe_grouped_gemm

    def test_hybrid_sets_stack_spec(self):
        args = make_modelopt_test_args(hybrid_layer_pattern="M*-")
        stack_spec = ModuleSpec(module=object)

        config = mc.modelopt_model_config_from_args(args, disable_moe_grouped_gemm=True)
        with patch(
            "megatron.training.models.hybrid.get_hybrid_stack_modelopt_spec",
            return_value=stack_spec,
        ) as get_spec:
            assert resolve_hybrid_stack_spec(config) is stack_spec

        assert isinstance(config, HybridModelConfig)
        assert config.get_builder_cls() is HybridModelBuilder
        assert config.hybrid_stack_spec is None
        get_spec.assert_called_once_with(
            remap_te_layernorm=True, use_default_te_spec=False, moe_grouped_gemm=False
        )

    def test_transformer_config_tweaks(self):
        args = make_modelopt_test_args(export_offline_model=True)

        config = mc.modelopt_model_config_from_args(args)

        assert config.transformer.num_layers == 0
        # GPTModelConfig.finalize() copies it onto the TransformerConfig.
        assert not hasattr(config.transformer, "original_num_layers")
        assert config.transformations.original_num_layers == 2

    @pytest.mark.parametrize("hybrid", [False, True])
    def test_rejects_inference_optimized_impl(self, hybrid):
        args = make_modelopt_test_args(hybrid_layer_pattern="M*" if hybrid else None)
        config = mc.modelopt_model_config_from_args(args)
        config.transformer.transformer_impl = "inference_optimized"
        with pytest.raises(ValueError, match="inference_optimized"):
            config.validate()

    @pytest.mark.parametrize("hybrid", [False, True])
    def test_rejects_unsupported_real_quant_cfg(self, hybrid):
        args = make_modelopt_test_args(hybrid_layer_pattern="M*" if hybrid else None)
        config = mc.modelopt_model_config_from_args(args)
        config.transformations.real_quant_cfg = "unsupported"
        with pytest.raises(ValueError, match="Unsupported real_quant_cfg"):
            config.validate()

    def test_offline_layer_count_survives_serialization(self):
        args = make_modelopt_test_args(export_offline_model=True)
        restored = ModelConfig.from_dict(mc.modelopt_model_config_from_args(args).as_dict())
        assert restored.transformer.num_layers == 0
        assert not hasattr(restored.transformer, "original_num_layers")

        restored.finalize()
        assert restored.transformer.original_num_layers == 2
        with (
            patch("megatron.training.models.gpt.default_layer_spec"),
            patch("megatron.training.models.gpt.mtp_block_spec", return_value=None),
            patch("megatron.training.models.gpt.GPTModel") as gpt_model,
        ):
            GPTModelBuilder(restored).build_model(Mock(), pre_process=True, post_process=True)
        assert gpt_model.call_args.kwargs["config"].original_num_layers == 2

    def test_architecture_options_come_from_core_arguments(self):
        # The --export- spellings are deprecated aliases of the core flags.
        # The helper pins position_embedding_type to rope, so yarn goes through overrides.
        args = make_modelopt_test_args(
            [
                "--export-qk-l2-norm",
                "--rotary-scaling-factor",
                "32.0",
                "--no-yarn-correction-range-round-to-int",
            ],
            position_embedding_type="yarn",
        )

        config = mc.modelopt_model_config_from_args(args)

        assert config.transformer.qk_l2_norm is True
        assert config.position_embedding_type == "yarn"
        assert config.transformer.yarn_rotary_scaling_factor == 32.0
        assert config.transformer.yarn_correction_range_round_to_int is False

    def test_rejects_custom_spec(self):
        args = make_modelopt_test_args()
        args.spec = ["some.module", "some_spec"]
        with pytest.raises(ValueError, match="custom args.spec"):
            mc.modelopt_model_config_from_args(args)

    def test_rejects_freeze_alias_conflict(self):
        args = make_modelopt_test_args(freeze_base_for_mtp=True, qad_train_target="base")
        with pytest.raises(ValueError, match="conflicts with --qad-train-target"):
            mc.modelopt_model_config_from_args(args)

    @pytest.mark.parametrize("builder_cls", [GPTModelBuilder, HybridModelBuilder])
    def test_training_installs_setup_and_kd_hooks_around_config_hooks(
        self, monkeypatch, run_config, builder_cls
    ):
        from megatron.training import training

        events = []
        for name in (
            "restore_modelopt_state_hook",
            "qad_freeze_hook",
            "lsq_hook",
            "te_load_state_dict_hook",
            "kd_convert_hook",
        ):

            def factory(*args, _name=name, **kwargs):
                def hook(models):
                    events.append(_name)
                    return models

                return hook

            monkeypatch.setattr(model_hooks, name, factory)
        args = make_modelopt_test_args(
            freeze_base_for_mtp=True,
            lsq_scale_lr=1e-3,
            export_kd_teacher_load="/ckpt/teacher",
            hybrid_layer_pattern="M*" if builder_cls is HybridModelBuilder else None,
        )
        args.load = "/ckpt/student"
        original = mc.modelopt_model_config_from_args(args)
        distillation = mc.distillation_config_from_args(args, original)
        config = ModelConfig.from_dict(original.as_dict())
        assert config.pre_wrap_hooks == []
        assert config.transformations == original.transformations
        assert config.restore_modelopt_state is False

        def freeze(models):
            events.append("freeze")
            return models

        config.pre_wrap_hooks.append(freeze)
        run_config.model = config
        run_config.distillation = distillation
        run_config.checkpoint = CheckpointConfig(load="/ckpt/student", ckpt_format="torch_dist")

        class ReachedBuilder(Exception):
            pass

        built_configs = []

        def builder_factory(model_config):
            built_configs.append(model_config)
            return Mock(build_distributed_models=Mock(side_effect=ReachedBuilder))

        monkeypatch.setattr(config, "get_builder_cls", lambda: builder_factory)
        training_args = Namespace(
            skip_train=False, freeze_all_layers=False, freeze_base_model_for_mtp=False
        )
        monkeypatch.setattr(training, "get_args", lambda: training_args)
        monkeypatch.setattr(training, "get_timers", Mock())
        monkeypatch.setattr(training, "get_one_logger", lambda: None)
        monkeypatch.setattr(training, "is_gtp_remat_active", lambda _: False)
        monkeypatch.setattr("megatron.training.utils.start_memory_history_recording", Mock())

        for _ in range(2):
            with pytest.raises(ReachedBuilder):
                training.setup_model_and_optimizer(Mock(), cfg_container=run_config)
            compose_hooks(built_configs[-1].pre_wrap_hooks)([Mock()])
        expected = [
            "restore_modelopt_state_hook",
            "qad_freeze_hook",
            "lsq_hook",
            "te_load_state_dict_hook",
            "freeze",
            "kd_convert_hook",
        ]
        assert events == expected * 2
        assert config.pre_wrap_hooks == [freeze]  # hooks go on a copy, not on run_config.model

    def test_no_runtime_hooks_stored_in_config(self):
        config = mc.modelopt_model_config_from_args(make_modelopt_test_args())
        assert config.pre_wrap_hooks == []
        assert config.transformations.qad_train_target is None
        assert config.restore_modelopt_state is False

    def test_teacher_yaml_resolved_before_serialization(self, tmp_path):
        teacher_yaml = tmp_path / "teacher.yaml"
        teacher_yaml.write_text(yaml.safe_dump({"num_layers": 4}))
        args = make_modelopt_test_args(
            export_kd_teacher_load=str(tmp_path), export_kd_teacher_model_config=str(teacher_yaml)
        )
        config = mc.modelopt_model_config_from_args(args)
        distillation = mc.distillation_config_from_args(args, config)
        teacher_yaml.unlink()
        assert distillation.teacher_model.transformer.num_layers == 4
        with patch.object(GPTModelBuilder, "build_model", return_value=Mock()) as build:
            model_hooks._build_teacher(config, distillation, Mock())
        build.assert_called_once()

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_post_training_execution_device_is_explicit(self, device):
        cfg = mc.modelopt_inference_config_from_args(
            make_modelopt_test_args(use_cpu_initialization=True)
        )
        with (
            patch(
                "megatron.core.process_groups_config.ProcessGroupCollection.use_mpu_process_groups"
            ),
            patch.object(GPTModelBuilder, "build_distributed_models") as build,
            patch.object(model_hooks, "modelopt_setup_hooks", return_value=[]) as setup_hooks,
        ):
            mc.build_inference_models(cfg, device=device)
        assert build.call_args.kwargs["device"] == device
        assert build.call_args.kwargs["wrap_with_ddp"] is False
        setup_hooks.assert_called_once_with(cfg.model, cfg.checkpoint)
        assert cfg.model.pre_wrap_hooks == []  # setup hooks go on a copy


class TestModelType:
    @pytest.mark.parametrize(
        "pattern,expected", [(None, GPTModelConfig), ("M*-", HybridModelConfig)]
    )
    def test_layer_pattern_selects_config(self, pattern, expected):
        args = make_modelopt_test_args(hybrid_layer_pattern=pattern)
        assert isinstance(mc.modelopt_model_config_from_args(args), expected)

    @pytest.mark.parametrize(
        "flag,pattern,expected",
        [
            ("GPTModel", None, GPTModelConfig),
            ("HybridModel", "M*-", HybridModelConfig),
            ("MambaModel", None, HybridModelConfig),  # hybrid without a layer pattern
        ],
    )
    def test_deprecated_flag_is_honored(self, flag, pattern, expected):
        args = make_modelopt_test_args(export_model_type=flag, hybrid_layer_pattern=pattern)
        with pytest.warns(FutureWarning, match="--export-model-type is deprecated"):
            assert isinstance(mc.modelopt_model_config_from_args(args), expected)

    def test_deprecated_flag_conflicting_with_config_raises(self):
        args = make_modelopt_test_args(export_model_type="GPTModel")
        config = hybrid_config_from_args(args)
        with pytest.warns(FutureWarning), pytest.raises(ValueError, match="conflicts"):
            mc.apply_modelopt_model_config(config, args)

    @pytest.mark.parametrize("flag", [None, "GPTModel"])
    def test_gpt_config_with_layer_pattern_raises(self, flag):
        args = make_modelopt_test_args(hybrid_layer_pattern="M*-", export_model_type=flag)
        config = gpt_config_from_args(args)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            with pytest.raises(ValueError, match="pretrain_hybrid.py"):
                mc.apply_modelopt_model_config(config, args)

    def test_entry_point_config_is_updated_in_place(self):
        args = make_modelopt_test_args()
        config = hybrid_config_from_args(args)
        assert mc.apply_modelopt_model_config(config, args) is config
        assert config.transformations is not None

    @pytest.mark.parametrize("default_te_spec", [False, True])
    def test_te_load_hook_registered_unless_default_te_spec(self, monkeypatch, default_te_spec):
        te_hook = Mock(return_value=lambda models: models)
        monkeypatch.setattr(model_hooks, "te_load_state_dict_hook", te_hook)
        monkeypatch.setattr(model_hooks, "lsq_hook", lambda *_: lambda models: models)
        config = mc.modelopt_model_config_from_args(
            make_modelopt_test_args(export_default_te_spec=default_te_spec)
        )
        compose_hooks(model_hooks.modelopt_setup_hooks(config))([Mock()])
        assert te_hook.called is not default_te_spec


class TestModelOptCheckpointSelection:
    @pytest.mark.parametrize(
        "load, load_has_checkpoint, expected",
        [(None, False, "/pretrained"), ("/ckpt", False, "/pretrained"), ("/ckpt", True, "/ckpt")],
    )
    def test_hooks_follow_pretrained_checkpoint(
        self, monkeypatch, load, load_has_checkpoint, expected
    ):
        from megatron.training import checkpointing
        from megatron.training.config.training_config import CheckpointConfig

        restore = Mock(return_value=lambda models: models)
        monkeypatch.setattr(model_hooks, "restore_modelopt_state_hook", restore)
        monkeypatch.setattr(model_hooks, "lsq_hook", lambda *_: lambda models: models)
        monkeypatch.setattr(
            checkpointing,
            "checkpoint_exists",
            lambda path: path == "/pretrained" or (load_has_checkpoint and path == load),
        )
        config = mc.modelopt_model_config_from_args(make_modelopt_test_args())
        checkpoint = CheckpointConfig(
            load=load, pretrained_checkpoint="/pretrained", ckpt_format="torch_dist"
        )
        model_hooks.modelopt_setup_hooks(config, checkpoint)
        restore.assert_called_once_with(expected, checkpoint)


class TestLoadTeacherModelConfig:
    def _args(self, **overrides):
        return Namespace(kv_channels=16, num_layers=4, hybrid_override_pattern=None, **overrides)

    def test_overlays_yaml_and_drops_kv_channels(self, tmp_path):
        teacher_yaml = tmp_path / "teacher.yaml"
        teacher_yaml.write_text(yaml.safe_dump({"num_layers": 2, "hybrid_override_pattern": "M*"}))
        raw = mc._load_teacher_model_config(
            self._args(flextron=True), str(tmp_path), str(teacher_yaml)
        )

        assert raw.num_layers == 2
        assert not hasattr(raw, "kv_channels")
        assert raw.flextron is False
        assert raw.hybrid_layer_pattern == "M*"

    def test_defaults_to_student_arch_without_yaml(self, tmp_path):
        raw = mc._load_teacher_model_config(self._args(), str(tmp_path))

        assert raw.num_layers == 4
        assert raw.kv_channels == 16

    def test_missing_explicit_config_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            mc._load_teacher_model_config(
                self._args(), str(tmp_path), str(tmp_path / "missing.yaml")
            )


class TestBuildTeacher:
    def test_uses_student_builder_with_teacher_architecture(self):
        student_spec = functools.partial(lambda model_config: model_config)
        student = GPTModelConfig(
            transformer=TransformerConfig(num_layers=4, hidden_size=128, num_attention_heads=1),
            vocab_size=32000,
            transformer_layer_spec=student_spec,
            pre_wrap_hooks=[Mock()],
        )
        teacher_transformer = TransformerConfig(
            num_layers=2, hidden_size=128, num_attention_heads=1
        )
        teacher_transformations = ModelTransformConfig(force_local_attention=True)
        distillation = DistillationConfig(
            teacher_load="/ckpt/teacher",
            teacher_model=GPTModelConfig(
                transformer=teacher_transformer,
                vocab_size=None,
                transformer_layer_spec=student_spec,
                transformations=teacher_transformations,
            ),
        )
        student_stage = Mock(pre_process=True, post_process=False, vp_stage=None)

        with patch.object(GPTModelBuilder, "build_model", autospec=True) as build_model:
            teacher = model_hooks._build_teacher(student, distillation, student_stage)

        builder = build_model.call_args.args[0]
        assert teacher is build_model.return_value
        teacher_config = builder._model_config
        assert teacher_config.transformer is teacher_transformer
        assert teacher_config.transformer_layer_spec is student_spec
        assert teacher_config.vocab_size == 32000
        assert teacher_config.transformations is teacher_transformations
        assert teacher_config.pre_wrap_hooks == []
        assert build_model.call_args.args[1] is student_stage.pg_collection
        assert build_model.call_args.kwargs == {
            "pre_process": True,
            "post_process": False,
            "vp_stage": None,
        }
        # The student config itself is untouched.
        assert student.transformer.num_layers == 4
        assert len(student.pre_wrap_hooks) == 1


class TestOnModelInitDevice:
    @pytest.mark.parametrize("init_meta", [False, True])
    def test_wraps_hook_for_meta_device(self, init_meta):
        if not init_meta:
            hook = Mock()
            assert model_hooks.on_model_init_device(hook, False) is hook
            return

        created = []

        def hook(models):
            created.append(torch.empty(1))
            return models

        wrapped = model_hooks.on_model_init_device(hook, True)
        assert wrapped(["model"]) == ["model"]
        assert created[0].device.type == "meta"


class TestKdConvertHook:
    def test_rejects_multiple_model_chunks(self):
        student_config = GPTModelConfig(
            transformer=TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=1),
            vocab_size=32000,
        )
        distillation = DistillationConfig(
            teacher_load="/ckpt/teacher",
            teacher_model=GPTModelConfig(transformer=student_config.transformer, vocab_size=32000),
        )
        hook = model_hooks.kd_convert_hook(student_config, distillation, remap_te_layernorm=False)
        with pytest.raises(ValueError, match="virtual pipeline"):
            hook([Mock(), Mock()])


class TestKdConvertHookDoesNotLoadTeacherWeights:
    def test_teacher_checkpoint_is_not_loaded_before_wrapping(self):
        """Teacher weights are loaded after mixed-precision wrapping (load_kd_teacher_checkpoint)."""
        student_config = GPTModelConfig(
            vocab_size=32000,
            transformer=TransformerConfig(
                num_layers=2,
                hidden_size=128,
                num_attention_heads=1,
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                context_parallel_size=1,
                expert_model_parallel_size=1,
                pipeline_dtype=None,
            ),
        )
        distillation = DistillationConfig(
            teacher_load="/ckpt/teacher",
            teacher_model=GPTModelConfig(transformer=student_config.transformer, vocab_size=32000),
        )
        hook = model_hooks.kd_convert_hook(student_config, distillation, remap_te_layernorm=False)
        student_stage = Mock()

        with (
            patch.object(model_hooks, "_build_teacher") as build_teacher,
            patch.object(model_hooks, "mtd") as mtd,
            patch.object(model_hooks, "mtd_mcore"),
            patch("megatron.post_training.checkpointing.load_checkpoint") as load_checkpoint,
            patch(
                "megatron.post_training.checkpointing.load_kd_teacher_checkpoint"
            ) as load_teacher,
        ):
            converted = hook([student_stage])

        build_teacher.assert_called_once()
        assert converted == [mtd.convert.return_value]
        load_checkpoint.assert_not_called()
        load_teacher.assert_not_called()


class TestModelOptMtpSpec:
    @pytest.mark.parametrize("quant_cfg", ["None", "fp8_real_quant", "fp8_blockwise_real_quant"])
    def test_real_quant_decoder_keeps_standard_mtp_spec(self, quant_cfg):
        from megatron.core.transformer.transformer_layer import TransformerLayer
        from megatron.training.models.gpt import mtp_block_spec
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            config = mc.modelopt_model_config_from_args(
                make_modelopt_test_args(mtp_num_layers=1, export_real_quant_cfg=quant_cfg)
            )
            decoder_spec = default_layer_spec(config, vp_stage=None)
            from megatron.core.post_training.modelopt.gpt.model_specs import (
                get_gpt_modelopt_mtp_layer_spec,
            )

            expected = get_gpt_modelopt_mtp_layer_spec(config.transformer)
            with patch(
                "megatron.training.models.gpt.get_gpt_modelopt_mtp_layer_spec",
                return_value=expected,
            ) as select_mtp_spec:
                mtp_spec = mtp_block_spec(config, decoder_spec, pp_rank=0)
            select_mtp_spec.assert_called_once_with(config.transformer)
            layer = mtp_spec.layer_specs[0].submodules.mtp_model_layer
            # dev's get_gpt_mtp_block_spec_for_backend shallow-copies the layer spec and its
            # submodules before wiring hyper connections, so compare the selected spec by value.
            assert layer == expected
            assert layer.module is TransformerLayer
            if quant_cfg != "None":
                assert decoder_spec.layer_specs[0].module is not TransformerLayer
        finally:
            Utils.destroy_model_parallel()


class TestTeacherCheckpointConfig:
    @pytest.fixture(autouse=True)
    def _teacher_checkpoint_exists(self, monkeypatch):
        from megatron.post_training import checkpointing

        monkeypatch.setattr(checkpointing, "checkpoint_exists", lambda path: True)

    def test_missing_teacher_checkpoint_raises(self, monkeypatch):
        from megatron.post_training import checkpointing

        monkeypatch.setattr(checkpointing, "checkpoint_exists", lambda path: False)
        with (
            patch.object(checkpointing, "load_checkpoint") as load_checkpoint,
            pytest.raises(FileNotFoundError, match="/mistyped"),
        ):
            checkpointing.load_kd_teacher_checkpoint(
                [Mock()], DistillationConfig(teacher_load="/mistyped")
            )
        load_checkpoint.assert_not_called()

    @pytest.mark.parametrize("fail", [False, True])
    @pytest.mark.parametrize("non_persistent_ckpt_type", ["global", "local"])
    def test_teacher_load_is_isolated_from_student_policy(self, fail, non_persistent_ckpt_type):
        from megatron.post_training import checkpointing
        from megatron.training.config import CheckpointConfig

        args = Namespace(
            finetune=False, ckpt_format="torch", export_kd_teacher_load="/stale", ckpt_step=5
        )
        checkpoint = CheckpointConfig(
            load="/student",
            ckpt_format="torch",
            ckpt_step=10,
            pretrained_checkpoint="/student-fallback",
            non_persistent_ckpt_type=non_persistent_ckpt_type,
        )
        original = vars(checkpoint).copy()
        teacher = Mock()
        student = Mock(teacher_model=teacher)
        config = DistillationConfig(teacher_load="/configured", teacher_ckpt_format="torch_dist")

        def load(models, optimizer, scheduler, **kwargs):
            assert models == [teacher]
            assert optimizer is None and scheduler is None
            assert kwargs == dict(
                load_dir="/configured",
                finetune=True,
                load_optim=False,
                load_rng=False,
                ckpt_format="torch_dist",
                ckpt_step=None,
                pretrained_checkpoint=None,
                non_persistent_ckpt_type=None,
            )
            assert vars(checkpoint) == original
            assert args.ckpt_step == 5 and args.export_kd_teacher_load == "/stale"
            if fail:
                raise RuntimeError("load failed")

        with (
            patch.object(checkpointing, "get_args", return_value=args),
            patch.object(checkpointing, "unwrap_model", return_value=student),
            patch.object(checkpointing, "load_checkpoint", side_effect=load) as load_checkpoint,
        ):
            if fail:
                with pytest.raises(RuntimeError, match="load failed"):
                    checkpointing.load_kd_teacher_checkpoint(
                        [student], config, student_checkpoint=checkpoint
                    )
            else:
                checkpointing.load_kd_teacher_checkpoint(
                    [student], config, student_checkpoint=checkpoint
                )
        load_checkpoint.assert_called_once()
        assert vars(checkpoint) == original
        assert vars(args) == dict(
            finetune=False, ckpt_format="torch", export_kd_teacher_load="/stale", ckpt_step=5
        )

    @pytest.mark.parametrize("non_persistent_type", ["global", "local"])
    @pytest.mark.parametrize("tracker", ["7", "release"])
    def test_teacher_reads_its_own_tracker(
        self, monkeypatch, tmp_path, run_config, non_persistent_type, tracker
    ):
        """Exercise load_checkpoint and its base reader up to the tensor-storage boundary."""
        from megatron.post_training import checkpointing
        from megatron.training import checkpointing as training_checkpointing

        teacher_dir = tmp_path / "teacher"
        teacher_dir.mkdir()
        (teacher_dir / "latest_checkpointed_iteration.txt").write_text(tracker)
        non_persistent_dir = tmp_path / "student-non-persistent"
        non_persistent_dir.mkdir()
        (non_persistent_dir / "latest_checkpointed_iteration.txt").write_text("1000")
        checkpoint = run_config.checkpoint
        checkpoint.load = "/student"
        checkpoint.ckpt_format = "torch_dist"
        checkpoint.ckpt_step = 50
        checkpoint.pretrained_checkpoint = "/student-fallback"
        checkpoint.non_persistent_ckpt_type = non_persistent_type
        checkpoint.non_persistent_global_ckpt_dir = str(non_persistent_dir)
        original = vars(checkpoint).copy()
        args = Namespace()
        reads = []

        def read(directory, args, rank0, state_dict, iteration, release, **kwargs):
            reads.append((directory, rank0, iteration, release))
            return None, "", False, None

        monkeypatch.setattr(training_checkpointing, "get_args", lambda: args)
        monkeypatch.setattr(training_checkpointing, "unwrap_model", lambda models: models)
        monkeypatch.setattr(
            training_checkpointing, "_get_checkpoint_format", Mock(return_value="torch_dist")
        )
        monkeypatch.setattr(training_checkpointing, "_load_global_dist_base_checkpoint", read)
        teacher = Mock()
        monkeypatch.setattr(checkpointing, "unwrap_model", lambda model: model)
        checkpointing.load_kd_teacher_checkpoint(
            [Mock(teacher_model=teacher)],
            DistillationConfig(teacher_load=str(teacher_dir)),
            student_checkpoint=checkpoint,
        )
        iteration, release = (7, False) if tracker == "7" else (0, True)
        assert reads == [
            (str(teacher_dir), True, iteration, release),
            (str(teacher_dir), False, iteration, release),
        ]
        assert vars(checkpoint) == original and vars(args) == {}

    def test_no_distillation_ignores_legacy_teacher_flag(self):
        from megatron.post_training import checkpointing

        with (
            patch.object(checkpointing, "get_run_config", side_effect=AssertionError("no run")),
            patch.object(checkpointing, "get_args", side_effect=AssertionError("no args")),
            patch.object(checkpointing, "load_checkpoint") as load_checkpoint,
        ):
            checkpointing.load_kd_teacher_checkpoint([Mock()], None)
        load_checkpoint.assert_not_called()

    @pytest.mark.parametrize("registered", [False, True])
    def test_student_checkpoint_format_when_teacher_format_unset(self, registered):
        from megatron.post_training import checkpointing
        from megatron.training.config import CheckpointConfig

        checkpoint = CheckpointConfig(ckpt_format="torch_dist")
        with (
            patch.object(
                checkpointing, "get_run_config", return_value=Namespace(checkpoint=checkpoint)
            ),
            patch.object(checkpointing, "unwrap_model"),
            patch.object(checkpointing, "load_checkpoint") as load,
        ):
            checkpointing.load_kd_teacher_checkpoint(
                [Mock()],
                DistillationConfig(teacher_load="/teacher"),
                student_checkpoint=None if registered else checkpoint,
            )
        assert load.call_args.kwargs["ckpt_format"] == "torch_dist"

    def test_modelopt_state_uses_explicit_checkpoint_policy(self):
        from megatron.post_training import checkpointing
        from megatron.training.config import CheckpointConfig

        args = Namespace(load="/student", ckpt_format="torch_dist")
        checkpoint = CheckpointConfig(load="/configured", ckpt_format="torch", ckpt_step=10)
        with (
            patch.object(checkpointing, "get_args", return_value=args),
            patch.object(checkpointing, "get_run_config", side_effect=AssertionError("no run")),
            patch.object(
                checkpointing, "_load_base_checkpoint", return_value=({}, None, None, None)
            ) as load,
        ):
            checkpointing.load_modelopt_state(Mock(), "/explicit", checkpoint=checkpoint)
        load.assert_called_once_with("/explicit", args, rank0=False, checkpoint=checkpoint)


class TestConfigurationDrivenKDLoss:
    @pytest.mark.parametrize("training", [True, False])
    def test_kd_loss_without_legacy_cli_teacher_flag(self, training):
        from modelopt.torch.distill import DistillationModel

        from megatron.post_training.loss_func import loss_func

        model = Mock(spec=DistillationModel)
        model.training = training
        model.compute_kd_loss.return_value = {
            "kd_loss": torch.tensor(7.0),
            "logits_loss": torch.tensor(3.0),
            "intermediate_loss": torch.tensor(4.0),
        }
        with patch("megatron.post_training.loss_func.unwrap_model", return_value=model):
            loss, tokens, report = loss_func(torch.ones(2), torch.tensor([1.0, 2.0]), model)
        assert loss.item() == (7.0 if training else 3.0)
        assert tokens.item() == 2
        assert report["total loss"][0].item() == 7.0
        model.compute_kd_loss.assert_called_once()


class TestTeacherModelConfigAliases:
    """NOTE(nightly-sync 24_11_2026): dev's teacher loader translated NeMo-format YAML.

    Main #8340's loader reads ``get_args()`` names; both formats must configure the teacher.
    """

    NEMO = {
        "activation": "swiglu",
        "bias": False,
        "encoder_seq_length": 8192,
        "normalization": "layernorm1p",
    }
    CLI = {
        "swiglu": True,
        "disable_bias_linear": True,
        "seq_length": 8192,
        "apply_layernorm_1p": True,
    }

    @staticmethod
    def _student(**overrides):
        fields = dict(
            kv_channels=None,
            swiglu=False,
            disable_bias_linear=False,
            seq_length=4096,
            apply_layernorm_1p=False,
            hybrid_layer_pattern=None,
            hybrid_override_pattern=None,
        )
        fields.update(overrides)
        return Namespace(**fields)

    def _load(self, tmp_path, config, source):
        if source == "file":
            path = tmp_path / "teacher.yaml"
            path.write_text(yaml.safe_dump(config))
            return mc._load_teacher_model_config(self._student(), str(tmp_path), str(path))
        (tmp_path / "model_config.yaml").write_text(yaml.safe_dump(config))
        return mc._load_teacher_model_config(self._student(), str(tmp_path))

    @pytest.mark.parametrize("source", ["file", "checkpoint_dir"])
    @pytest.mark.parametrize("fmt", ["nemo", "cli"])
    def test_teacher_fields_override_opposite_student_defaults(self, tmp_path, source, fmt):
        teacher = self._load(tmp_path, self.NEMO if fmt == "nemo" else self.CLI, source)
        assert teacher.swiglu is True
        assert teacher.disable_bias_linear is True
        assert teacher.seq_length == 8192
        assert teacher.apply_layernorm_1p is True

    def test_explicit_cli_name_takes_precedence_over_nemo_alias(self, tmp_path):
        config = {
            "activation": "swiglu",
            "swiglu": False,
            "bias": False,
            "disable_bias_linear": False,
        }
        teacher = self._load(tmp_path, config, "file")
        assert teacher.swiglu is False
        assert teacher.disable_bias_linear is False

    def test_teacher_without_alias_inherits_student_field(self, tmp_path):
        teacher = mc._load_teacher_model_config(
            self._student(swiglu=True), str(tmp_path), self._write(tmp_path, {"num_layers": 4})
        )
        assert teacher.swiglu is True
        assert teacher.num_layers == 4

    @staticmethod
    def _write(tmp_path, config):
        path = tmp_path / "teacher.yaml"
        path.write_text(yaml.safe_dump(config))
        return str(path)

    def test_missing_checkpoint_config_falls_back_to_student(self, tmp_path):
        teacher = mc._load_teacher_model_config(self._student(swiglu=True), str(tmp_path))
        assert teacher.swiglu is True
        assert teacher.seq_length == 4096

    def test_missing_explicit_config_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            mc._load_teacher_model_config(
                self._student(), str(tmp_path), str(tmp_path / "missing.yaml")
            )


class TestTeacherPositionEmbeddingType:
    """NOTE(nightly-sync 24_11_2026): NeMo teacher YAMLs write
    ``position_embedding_type: null`` for rotary models. Dev's loader restored the legacy
    rotary flags and validate_args converted them to ``position_embedding_type='rope'``;
    main #8340's stock builder reads the canonical field directly and never runs that
    conversion, so the null form is translated to it (review 6073017294, finding
    4707446414).
    """

    def _distillation(self, tmp_path, config, source):
        kwargs = {"export_kd_teacher_load": str(tmp_path)}
        if source == "file":
            path = tmp_path / "teacher.yaml"
            path.write_text(yaml.safe_dump(config))
            kwargs["export_kd_teacher_model_config"] = str(path)
        else:
            (tmp_path / "model_config.yaml").write_text(yaml.safe_dump(config))
        args = make_modelopt_test_args(**kwargs)
        student = mc.modelopt_model_config_from_args(args)
        return mc.distillation_config_from_args(args, student)

    @pytest.mark.parametrize("source", ["file", "checkpoint_dir"])
    def test_nemo_null_position_type_yields_rope_teacher(self, tmp_path, source):
        distillation = self._distillation(
            tmp_path, {"num_layers": 2, "position_embedding_type": None}, source
        )
        assert distillation.teacher_model.position_embedding_type == "rope"

    def test_absent_position_type_inherits_student(self, tmp_path):
        # The student helper pins rope; a YAML without the field leaves the teacher on it.
        distillation = self._distillation(tmp_path, {"num_layers": 2}, "file")
        assert distillation.teacher_model.position_embedding_type == "rope"

    @pytest.mark.parametrize("position_type", ["rope", "none", "learned_absolute"])
    def test_explicit_position_type_is_retained(self, tmp_path, position_type):
        distillation = self._distillation(
            tmp_path, {"num_layers": 2, "position_embedding_type": position_type}, "file"
        )
        assert distillation.teacher_model.position_embedding_type == position_type

    @pytest.mark.parametrize(
        "yaml_value, expect_rotary",
        [(None, True), ("rope", True), ("none", False), ("learned_absolute", False)],
    )
    def test_teacher_position_type_drives_rotary_construction(
        self, tmp_path, monkeypatch, yaml_value, expect_rotary
    ):
        import megatron.core.models.common.language_module.language_module as lm_module
        import megatron.core.models.gpt.gpt_model as gpt_module

        distillation = self._distillation(
            tmp_path, {"num_layers": 2, "position_embedding_type": yaml_value}, "file"
        )
        teacher = distillation.teacher_model

        constructed = []

        class FakeRotary:
            def __init__(self, **kwargs):
                constructed.append(kwargs)

        monkeypatch.setattr(gpt_module, "RotaryEmbedding", FakeRotary)
        monkeypatch.setattr(gpt_module, "TransformerBlock", lambda *a, **k: Mock())
        monkeypatch.setattr(lm_module, "set_attention_backend", lambda config: None)
        model = gpt_module.GPTModel(
            config=teacher.transformer,
            transformer_layer_spec=Mock(),
            vocab_size=32000,
            max_sequence_length=128,
            pre_process=False,
            post_process=False,
            position_embedding_type=teacher.position_embedding_type,
            pg_collection=Mock(tp=Mock(), cp=Mock(), pp=Mock(), embd=Mock()),
        )
        assert len(constructed) == (1 if expect_rotary else 0)
        assert hasattr(model, "rotary_pos_emb") is expect_rotary
