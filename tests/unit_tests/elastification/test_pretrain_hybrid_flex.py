# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tests for optional ModelOpt integration in the Flextron entry point."""

import builtins
import importlib
import sys
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock, patch


def test_missing_modelopt_plugin_uses_stock_hybrid_builder(monkeypatch, request):
    """A dependency-free config adapter must not make ModelOpt appear installed."""
    module_name = "megatron.elastification.pretrain_hybrid_flex"
    original_import = builtins.__import__

    def import_without_modelopt_plugin(name, *args, **kwargs):
        if name == "modelopt.torch.distill.plugins.megatron":
            raise ModuleNotFoundError("No module named 'modelopt'")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_modelopt_plugin)
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    request.addfinalizer(lambda: sys.modules.pop(module_name, None))
    module = importlib.import_module(module_name)
    assert module.has_nvidia_modelopt is False

    args = Namespace(
        use_legacy_models=False,
        spec=["stock.module", "stock_spec"],
        max_position_embeddings=16,
        hybrid_layer_pattern="M*",
        fp16_lm_cross_entropy=False,
        untie_embeddings_and_output_weights=False,
        position_embedding_type="rope",
        rotary_percent=1.0,
        rotary_base=10000,
    )
    model = Mock(decoder=SimpleNamespace(num_layers_per_pipeline_rank=0))
    stock_spec = object()
    pg_collection = object()
    run_config = SimpleNamespace(tokenizer=SimpleNamespace(padded_vocab_size=128))

    with (
        patch.object(module, "get_args", return_value=args),
        patch.object(module, "get_run_config", return_value=run_config),
        patch.object(module, "core_transformer_config_from_args", return_value=object()),
        patch.object(module, "import_module", return_value=stock_spec) as import_spec,
        patch.object(module, "HybridModel", return_value=model) as build_stock,
        patch.object(module, "_build_modelopt_stage") as build_modelopt,
        patch("megatron.elastification.flextron_utils.setup_flextron_model"),
        patch("megatron.elastification.flextron_utils.inject_flextron_forward_logic"),
    ):
        assert module.model_provider(pg_collection=pg_collection) is model

    import_spec.assert_called_once_with(args.spec)
    assert build_stock.call_args.kwargs["hybrid_stack_spec"] is stock_spec
    assert build_stock.call_args.kwargs["vocab_size"] == 128
    assert build_stock.call_args.kwargs["pg_collection"] is pg_collection
    build_modelopt.assert_not_called()


def test_modelopt_stage_binds_the_tokenizer_vocab_size():
    """The stage config is translated after tokenizer init, so it takes the run's vocab size."""
    module = importlib.import_module("megatron.elastification.pretrain_hybrid_flex")
    built = object()
    builder = Mock()
    builder.build_model.return_value = built
    model_config = SimpleNamespace(
        vocab_size=None, pre_wrap_hooks=[], get_builder_cls=lambda: lambda config: builder
    )
    run_config = SimpleNamespace(tokenizer=SimpleNamespace(padded_vocab_size=128), checkpoint=None)

    with (
        patch.object(module, "get_run_config", return_value=run_config),
        patch.object(module, "get_distillation_config", return_value=None),
        patch.object(module, "hybrid_config_from_args"),
        patch.object(module, "apply_modelopt_model_config", return_value=model_config, create=True),
        patch.object(module, "modelopt_setup_hooks", return_value=[], create=True),
        patch.object(module, "distillation_hooks", return_value=[], create=True) as kd_hooks,
    ):
        assert module._build_modelopt_stage(Namespace(), True, True, None, object()) is built

    assert model_config.vocab_size == 128
    kd_hooks.assert_called_once_with(model_config, None)
