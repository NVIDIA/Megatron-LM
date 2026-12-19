# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU-only regression tests for megatron.core.datasets.utils.compile_helpers."""

import ast
import importlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def _compile_helpers_fn():
    source = Path(__file__).resolve().parents[3] / "megatron/core/datasets/utils.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    node = next(
        item
        for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == "compile_helpers"
    )
    return source, node


class TestCompileHelpers(unittest.TestCase):
    def test_wheel_reuses_importable_extension_without_makefile(self):
        source, node = _compile_helpers_fn()
        with tempfile.TemporaryDirectory() as directory:
            namespace = {
                "__file__": str(Path(directory) / "utils.py"),
                "__package__": "megatron.core.datasets",
                "logger": mock.Mock(),
                "logging": mock.Mock(),
                "log_single_rank": mock.Mock(),
            }
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
            with (
                mock.patch.object(importlib, "import_module") as import_module,
                mock.patch.object(
                    subprocess, "run", return_value=subprocess.CompletedProcess([], 2)
                ) as run,
            ):
                namespace["compile_helpers"]()
            import_module.assert_called_once_with(".helpers_cpp", "megatron.core.datasets")
            run.assert_not_called()

    def test_source_tree_with_makefile_still_invokes_make(self):
        source, node = _compile_helpers_fn()
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "Makefile").write_text("all:\n\t@true\n", encoding="utf-8")
            namespace = {
                "__file__": str(Path(directory) / "utils.py"),
                "__package__": "megatron.core.datasets",
                "logger": mock.Mock(),
                "logging": mock.Mock(),
                "log_single_rank": mock.Mock(),
            }
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
            with (
                mock.patch.object(importlib, "import_module") as import_module,
                mock.patch.object(
                    subprocess, "run", return_value=subprocess.CompletedProcess([], 0)
                ) as run,
            ):
                namespace["compile_helpers"]()
            run.assert_called_once_with(["make", "-C", os.path.abspath(directory)])
            import_module.assert_not_called()


if __name__ == "__main__":
    unittest.main()
