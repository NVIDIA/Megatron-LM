# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for optional ModelOpt imports and config selection."""

import ast
from pathlib import Path

ROOT = Path(__file__).parents[3]
ENTRYPOINTS = (ROOT / "pretrain_gpt.py", ROOT / "pretrain_hybrid.py")
MODEL_CONFIG = ROOT / "megatron" / "post_training" / "model_config.py"


def _import_guard(path: Path) -> ast.Try:
    module = ast.parse(path.read_text())
    return next(
        node
        for node in module.body
        if isinstance(node, ast.Try)
        and any(
            isinstance(stmt, ast.ImportFrom) and stmt.module == "megatron.post_training.arguments"
            for stmt in node.body
        )
    )


def test_modelopt_import_guards_only_suppress_missing_modelopt():
    """Internal import failures must not silently disable ModelOpt."""
    for path in ENTRYPOINTS:
        guard = _import_guard(path)
        assert len(guard.handlers) == 1
        handler = guard.handlers[0]
        assert isinstance(handler.type, ast.Name) and handler.type.id == "ImportError"
        assert handler.name == "error"
        assert any(isinstance(node, ast.Raise) for node in ast.walk(handler))


def test_modelopt_builds_use_stock_builder_with_setup_hooks():
    """ModelOpt builds go through the stock builder plus ModelOpt pre-wrap hooks.

    The specialized ModelOpt builder module was removed: configs keep their regular
    builder (``config.get_builder_cls()``) and the ModelOpt state is restored by
    ``modelopt_setup_hooks`` registered as pre-wrap hooks on a config copy.
    """
    module = ast.parse(MODEL_CONFIG.read_text())
    build_fn = next(
        node
        for node in ast.walk(module)
        if isinstance(node, ast.FunctionDef) and node.name == "build_inference_models"
    )
    source = ast.get_source_segment(MODEL_CONFIG.read_text(), build_fn)
    # The model is built by its regular builder, not a ModelOpt-specialized one.
    assert "get_builder_cls()" in source
    # ModelOpt setup hooks are attached ahead of the config's own pre-wrap hooks.
    assert "modelopt_setup_hooks" in source
    # No specialized builder module is referenced anymore.
    assert "model_builder" not in source


def test_entrypoints_select_modelopt_configs():
    """Both entrypoints must apply the ModelOpt config when enabled."""
    for path, config_from_args in (
        (ENTRYPOINTS[0], "gpt_config_from_args"),
        (ENTRYPOINTS[1], "hybrid_config_from_args"),
    ):
        calls = [
            node for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, ast.Call)
        ]
        # The config comes from the standard <arch>_config_from_args helper.
        assert any(
            isinstance(call.func, ast.Name) and call.func.id == config_from_args for call in calls
        )
        # ModelOpt is enabled only when should_use_modelopt_config(args) holds, and is applied
        # by mutating the stock config via apply_modelopt_model_config.
        assert any(
            isinstance(call.func, ast.Name) and call.func.id == "should_use_modelopt_config"
            for call in calls
        )
        assert any(
            isinstance(call.func, ast.Name) and call.func.id == "apply_modelopt_model_config"
            for call in calls
        )
