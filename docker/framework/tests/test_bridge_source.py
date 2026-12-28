# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standard-library guard tests; these do not validate a real package import."""

import importlib.util
import json
import marshal
import os
import py_compile
import struct
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "bridge_source", Path(__file__).resolve().parents[1] / "common/bridge_source.py"
)
SOURCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SOURCE)


class Distribution:
    """Small distribution fixture, never installed into the runtime."""

    def __init__(self, root, name="megatron-core", files=()):
        self.metadata = {"Name": name}
        self.version = "1.0"
        self.files = files
        self.direct = {"url": root.as_uri(), "dir_info": {"editable": True}}

    def read_text(self, _name):
        """Return fixture installation provenance."""
        return json.dumps(self.direct)


class SourceTests(unittest.TestCase):
    """Validate source, metadata and import-origin failure paths in isolation."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "MLM"
        self.root.mkdir()
        self.scripts = Path(self.temp.name) / "Bridge"
        self.scripts.mkdir()
        self.sha = "a" * 40
        bridge = self.root / "megatron/bridge"
        bridge.mkdir(parents=True)
        for name in ("megatron/bridge/__init__.py", "pyproject.toml", "uv.lock", "setup.py"):
            (self.root / name).write_text("")
        native = self.root / "examples/bridge/conversion"
        native.mkdir(parents=True)
        for name in (
            "run_conversion.py",
            "arguments.py",
            "cpu_backend.py",
            "gpu_backend.py",
            "utils.py",
        ):
            (native / name).write_text("")
        self.module = SimpleNamespace(
            __file__=str(bridge / "__init__.py"), __path__=[str(bridge)], AutoBridge=object()
        )
        self.packages = {"megatron.bridge": self.module}
        for name in ("core", "training"):
            package = self.root / "megatron" / name
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("")
            self.packages[f"megatron.{name}"] = SimpleNamespace(
                __file__=str(package / "__init__.py"), __path__=[str(package)]
            )
        self.dist = Distribution(self.root)

    def git(self, _root, *args):
        """Provide a clean full revision for non-Git fixture tests."""
        return self.sha if args == ("rev-parse", "HEAD") else ""

    def verify(self, ref="main"):
        """Run the full verification flow with explicit mocked external reads."""
        with (
            patch.object(SOURCE, "git", side_effect=self.git),
            patch.object(SOURCE.metadata, "distributions", return_value=[self.dist]),
            patch.object(SOURCE.importlib, "import_module", side_effect=self.packages.__getitem__),
            patch.object(SOURCE.inspect, "getfile", return_value=self.module.__file__),
            patch.object(SOURCE.sys, "path", []),
        ):
            return SOURCE.verify(self.root, self.sha, ref, self.scripts, self.sha)

    def test_requested_ref_and_full_revisions_are_recorded(self):
        """Branches, tags and commits retain their exact requested spelling."""
        for ref in ("main", "feature/conversion", "v1.2.3", self.sha):
            with self.subTest(ref=ref):
                report = self.verify(ref)
                self.assertEqual(report["mcore"]["requested_ref"], ref)
                self.assertEqual(report["mcore"]["resolved_sha"], self.sha)
                self.assertEqual(report["bridge"]["repository"], "NVIDIA/Megatron-LM")
                self.assertFalse(report["scripts_checkout"]["installed"])

    def test_missing_requested_ref(self):
        """A report cannot omit the user's source selection."""
        with self.assertRaisesRegex(ValueError, "requested MCore ref"):
            self.verify("")

    def test_full_sha_required(self):
        """Unresolved refs cannot masquerade as immutable revisions."""
        for sha in ("main", "a" * 8, "A" * 40, ""):
            with self.subTest(sha=sha), self.assertRaisesRegex(ValueError, "full resolved SHA"):
                SOURCE.checked_revision(self.root, sha)

    def test_wrong_revision(self):
        """An image label cannot override the checkout's observed revision."""
        with patch.object(SOURCE, "git", return_value="b" * 40):
            with self.assertRaisesRegex(ValueError, "Revision mismatch"):
                SOURCE.checked_revision(self.root, self.sha)

    def test_dirty_sparse_and_untracked_package(self):
        """Reject every supported indication of a changed source tree."""
        for command, result in (
            ("status", " M setup.py"),
            ("ls-files", "S megatron/core/a.py"),
            ("ls-files", "injected.py"),
        ):

            def observed(root, *args):
                if args[0] == command:
                    if (
                        command == "status"
                        or (result.startswith("S ") and "-t" in args)
                        or (result == "injected.py" and "--others" in args)
                    ):
                        return result
                return self.git(root, *args)

            with self.subTest(result=result), patch.object(SOURCE, "git", side_effect=observed):
                with self.assertRaises(ValueError):
                    SOURCE.checked_revision(self.root, self.sha, bridge=True)

    def test_missing_bridge(self):
        """Sparse or incomplete build contexts fail before importing."""
        (self.root / "megatron/bridge/__init__.py").unlink()
        with patch.object(SOURCE, "git", side_effect=self.git):
            with self.assertRaisesRegex(ValueError, "Missing source input"):
                SOURCE.checked_revision(self.root, self.sha, bridge=True)

    def test_missing_native_conversion_helper(self):
        """The package alone is insufficient when the worker imports sibling helpers."""
        (self.root / "examples/bridge/conversion/cpu_backend.py").unlink()
        with patch.object(SOURCE, "git", side_effect=self.git):
            with self.assertRaisesRegex(ValueError, "Missing source input"):
                SOURCE.checked_revision(self.root, self.sha, bridge=True)

    def test_sparse_native_conversion_source(self):
        """A sparse-excluded worker source cannot inherit the checkout's revision."""

        def observed(root, *args):
            if "-t" in args and "examples/bridge/conversion" in args:
                return "S examples/bridge/conversion/gpu_backend.py"
            return self.git(root, *args)

        with patch.object(SOURCE, "git", side_effect=observed):
            with self.assertRaisesRegex(ValueError, "Sparse source exclusions"):
                SOURCE.checked_revision(self.root, self.sha, bridge=True)

    def test_untracked_native_conversion_source(self):
        """Ignored Python files still affect the worker's sibling imports."""
        source = self.root / "examples/bridge/conversion/untracked.py"
        source.write_text("")

        def observed(root, *args):
            if "--error-unmatch" in args and args[-1] == str(source.relative_to(root)):
                raise subprocess.CalledProcessError(1, args)
            return self.git(root, *args)

        with patch.object(SOURCE, "git", side_effect=observed):
            with self.assertRaises(subprocess.CalledProcessError):
                SOURCE.checked_revision(self.root, self.sha, bridge=True)

    def test_distribution_metadata_replacement(self):
        """A later non-editable or wrong-root installation is rejected."""
        for direct in (
            {},
            {"url": self.root.as_uri()},
            {"url": self.scripts.as_uri(), "dir_info": {"editable": True}},
        ):
            self.dist.direct = direct
            with (
                self.subTest(direct=direct),
                patch.object(SOURCE.metadata, "distributions", return_value=[self.dist]),
            ):
                with self.assertRaisesRegex(ValueError, "not editable"):
                    SOURCE.check_distributions(self.root)

    def test_duplicate_and_standalone_providers(self):
        """Inherited standalone packages and duplicate editable providers fail."""
        cases = [
            [],
            [self.dist, self.dist],
            [self.dist, Distribution(self.root, "megatron-bridge")],
            [self.dist, Distribution(self.root, "another", ["megatron/bridge/__init__.py"])],
        ]
        for dists in cases:
            with (
                self.subTest(count=len(dists)),
                patch.object(SOURCE.metadata, "distributions", return_value=dists),
            ):
                with self.assertRaises(ValueError):
                    SOURCE.check_distributions(self.root)

    def test_inherited_standalone_rejected_before_sync(self):
        """Preflight does not silently uninstall a competing provider."""
        with patch.object(
            SOURCE.metadata,
            "distributions",
            return_value=[Distribution(self.root, "megatron_bridge")],
        ):
            with self.assertRaisesRegex(ValueError, "Standalone"):
                SOURCE.reject_standalone()

    def test_import_outside_source(self):
        """Current-directory and environment shadowing cannot pass provenance."""
        self.module.__file__ = str(self.scripts / "conversion.py")
        with self.assertRaisesRegex(ValueError, "escaped"):
            self.verify()

    def test_namespace_overlay(self):
        """A namespace containing both checkouts is not the selected source."""
        self.module.__path__.append(str(self.scripts))
        with self.assertRaisesRegex(ValueError, "namespace"):
            self.verify()

    def test_competing_source_on_pythonpath(self):
        """A second source checkout cannot shadow the selected installed package."""
        competing = self.scripts / "megatron/bridge"
        competing.mkdir(parents=True)
        with (
            patch.object(SOURCE, "git", side_effect=self.git),
            patch.object(SOURCE.metadata, "distributions", return_value=[self.dist]),
            patch.object(SOURCE.sys, "path", [str(self.scripts)]),
        ):
            with self.assertRaisesRegex(ValueError, "Competing Bridge source"):
                SOURCE.verify(self.root, self.sha, "main", self.scripts, self.sha)

    def test_competing_core_only_source_on_pythonpath(self):
        """A tree without Bridge can still replace the Core imported by AutoBridge."""
        competing = self.scripts / "megatron/core"
        competing.mkdir(parents=True)
        with (
            patch.object(SOURCE, "git", side_effect=self.git),
            patch.object(SOURCE.metadata, "distributions", return_value=[self.dist]),
            patch.object(SOURCE.importlib, "import_module", side_effect=self.packages.__getitem__),
            patch.object(SOURCE.inspect, "getfile", return_value=self.module.__file__),
            patch.object(SOURCE.sys, "path", [str(self.scripts)]),
        ):
            with self.assertRaisesRegex(ValueError, "Competing Core source"):
                SOURCE.verify(self.root, self.sha, "main", self.scripts, self.sha)

    def test_competing_training_source_on_pythonpath(self):
        """A training-only checkout must not replace the selected conversion dependencies."""
        competing = self.scripts / "megatron/training"
        competing.mkdir(parents=True)
        with (
            patch.object(SOURCE, "git", side_effect=self.git),
            patch.object(SOURCE.metadata, "distributions", return_value=[self.dist]),
            patch.object(SOURCE.sys, "path", [str(self.scripts)]),
        ):
            with self.assertRaisesRegex(ValueError, "Competing Training source"):
                SOURCE.verify(self.root, self.sha, "main", self.scripts, self.sha)

    def test_imported_core_and_training_outside_source(self):
        """An editable import provider cannot bypass ordinary sys.path checks."""
        for name in ("core", "training"):
            with self.subTest(package=name):
                module = self.packages[f"megatron.{name}"]
                expected = module.__file__
                module.__file__ = str(self.scripts / "__init__.py")
                with self.assertRaisesRegex(ValueError, "escaped"):
                    self.verify()
                module.__file__ = expected

    def test_core_and_training_namespace_overlay(self):
        """The actual Core and training namespaces must each contain only the selected tree."""
        for name in ("core", "training"):
            with self.subTest(package=name):
                paths = self.packages[f"megatron.{name}"].__path__
                paths.append(str(self.scripts))
                with self.assertRaisesRegex(ValueError, "namespace"):
                    self.verify()
                paths.pop()

    def test_ignored_native_conversion_helper(self):
        """Same-name extension modules must not shadow tracked Python helpers."""
        for suffix in (*SOURCE.EXTENSION_SUFFIXES, ".pyc"):
            with self.subTest(suffix=suffix):
                source = self.root / f"examples/bridge/conversion/utils{suffix}"
                source.write_bytes(b"fixture, not a compiled module")

                def observed(root, *args):
                    if "--error-unmatch" in args and args[-1] == str(source.relative_to(root)):
                        raise subprocess.CalledProcessError(1, args)
                    return self.git(root, *args)

                with patch.object(SOURCE, "git", side_effect=observed):
                    with self.assertRaises(subprocess.CalledProcessError):
                        SOURCE.checked_revision(self.root, self.sha, bridge=True)
                source.unlink()

    def test_compiled_core_and_python_caches_remain_supported(self):
        """The sibling-helper guard does not reject legitimate Core builds or caches."""
        native = self.root / "megatron/core/datasets"
        native.mkdir()
        (native / "helpers_cpp.so").write_bytes(b"fixture")
        source = self.root / "examples/bridge/conversion/utils.py"
        py_compile.compile(str(source), doraise=True)
        with patch.object(SOURCE, "git", side_effect=self.git):
            self.assertEqual(SOURCE.checked_revision(self.root, self.sha, bridge=True), self.sha)

    def test_replacement_bytecode_cache_is_rejected(self):
        """A valid replacement code object cannot borrow a tracked helper's name."""
        source = self.root / "examples/bridge/conversion/utils.py"
        source.write_text("marker = 'selected'\n")
        replacement = self.scripts / "replacement.py"
        replacement.write_text("marker = 'replacement'\n")
        cache = Path(SOURCE.importlib.util.cache_from_source(str(source)))
        cache.parent.mkdir()
        py_compile.compile(str(replacement), cfile=str(cache), dfile=str(source), doraise=True)
        timestamp = int(source.stat().st_mtime) & 0xFFFFFFFF
        data = cache.read_bytes()
        cache.write_bytes(
            data[:8] + struct.pack("<II", timestamp, source.stat().st_size) + data[16:]
        )
        spec = SOURCE.importlib.util.spec_from_file_location("fixture_utils", source)
        module = SOURCE.importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.marker, "replacement")
        with patch.object(SOURCE, "git", side_effect=self.git):
            with self.assertRaisesRegex(ValueError, "bytecode does not match source"):
                SOURCE.checked_revision(self.root, self.sha, bridge=True)

    def test_optimized_runtime_bytecode_is_supported(self):
        """Legitimate interpreter-generated optimization caches keep working."""
        source = self.root / "examples/bridge/conversion/utils.py"
        source.write_text("assert True\nmarker = 'selected'\n")
        for level in (1, 2):
            py_compile.compile(str(source), optimize=level, doraise=True)
        with patch.object(SOURCE, "git", side_effect=self.git):
            self.assertEqual(SOURCE.checked_revision(self.root, self.sha, bridge=True), self.sha)

    def test_auto_bridge_implementation_outside_source(self):
        """Checking only the package initializer cannot hide a replaced class."""
        outside = self.scripts / "conversion.py"
        outside.write_text("")
        with (
            patch.object(SOURCE, "git", side_effect=self.git),
            patch.object(SOURCE.metadata, "distributions", return_value=[self.dist]),
            patch.object(SOURCE.importlib, "import_module", side_effect=self.packages.__getitem__),
            patch.object(SOURCE.inspect, "getfile", return_value=str(outside)),
            patch.object(SOURCE.sys, "path", []),
        ):
            with self.assertRaisesRegex(ValueError, "escaped"):
                SOURCE.verify(self.root, self.sha, "main", self.scripts, self.sha)

    def test_ignored_package_shadow_is_rejected_with_real_git_index(self):
        """Ignored package initializers must not override a tracked conversion module."""
        tracked = self.root / "megatron/bridge/models/conversion/model_bridge.py"
        tracked.parent.mkdir(parents=True)
        tracked.write_text("marker = 'selected'\n")
        (self.root / ".gitignore").write_text("__pycache__\n*.so\nlocal/\n")
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        shadow = tracked.with_suffix("") / "__init__.py"
        shadow.parent.mkdir()
        shadow.write_text("marker = 'replacement'\n")
        with (self.root / ".git/info/exclude").open("a") as stream:
            stream.write("megatron/bridge/models/conversion/model_bridge/\n")
        self.assertEqual(
            SOURCE.git(self.root, "ls-files", "--others", "--exclude-standard", "--", "megatron"),
            "",
        )
        selected = SOURCE.importlib.machinery.PathFinder.find_spec(
            "model_bridge", [str(tracked.parent)]
        )
        self.assertEqual(Path(selected.origin), shadow)
        with self.assertRaisesRegex(ValueError, "Untracked import provider"):
            SOURCE.check_import_sources(self.root, "megatron")

    def test_ignored_directory_symlink_is_rejected_with_real_git_index(self):
        """An ignored directory symlink cannot supply an untracked package initializer."""
        tracked = self.root / "megatron/bridge/models/conversion/model_bridge.py"
        tracked.parent.mkdir(parents=True)
        tracked.write_text("marker = 'selected'\n")
        (self.root / ".gitignore").write_text("local/\n")
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        target = self.root / "local/model_bridge"
        target.mkdir(parents=True)
        (target / "__init__.py").write_text("marker = 'replacement'\n")
        shadow = tracked.with_suffix("")
        shadow.symlink_to(target, target_is_directory=True)
        with (self.root / ".git/info/exclude").open("a") as stream:
            stream.write(f"{shadow.relative_to(self.root)}\n")
        self.assertEqual(
            SOURCE.git(self.root, "ls-files", "--others", "--exclude-standard", "--", "megatron"),
            "",
        )
        selected = SOURCE.importlib.machinery.PathFinder.find_spec(
            "model_bridge", [str(tracked.parent)]
        )
        self.assertEqual(Path(selected.origin).resolve(), target / "__init__.py")
        with self.assertRaisesRegex(ValueError, "Untracked import provider"):
            SOURCE.check_import_sources(self.root, "megatron")

    def test_ignored_native_directory_symlink_is_rejected_with_real_git_index(self):
        """Native helper packages obey the same directory-symlink source boundary."""
        (self.root / ".gitignore").write_text("local/\n")
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        target = self.root / "local/utils"
        target.mkdir(parents=True)
        (target / "__init__.py").write_text("marker = 'replacement'\n")
        shadow = self.root / "examples/bridge/conversion/utils"
        shadow.symlink_to(target, target_is_directory=True)
        with (self.root / ".git/info/exclude").open("a") as stream:
            stream.write(f"{shadow.relative_to(self.root)}\n")
        selected = SOURCE.importlib.machinery.PathFinder.find_spec("utils", [str(shadow.parent)])
        self.assertEqual(Path(selected.origin).resolve(), target / "__init__.py")
        real_git = SOURCE.git

        def observed(root, *args):
            if args == ("rev-parse", "HEAD"):
                return self.sha
            if args[0] == "status":
                return ""
            return real_git(root, *args)

        with patch.object(SOURCE, "git", side_effect=observed):
            with self.assertRaises(subprocess.CalledProcessError):
                SOURCE.checked_revision(self.root, self.sha, bridge=True)

    def test_generated_package_outputs_with_real_git_index(self):
        """Only the declared native extension and source-matching caches are allowed."""
        native = self.root / "megatron/core/datasets/helpers.cpp"
        native.parent.mkdir()
        native.write_text("// fixture source\n")
        (self.root / ".gitignore").write_text("__pycache__\n*.so\n")
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        for suffix in SOURCE.EXTENSION_SUFFIXES:
            (native.parent / f"helpers_cpp{suffix}").write_bytes(b"fixture, not a compiled module")
        package = self.root / "megatron/core/__init__.py"
        py_compile.compile(str(package), doraise=True)
        SOURCE.check_import_sources(self.root, "megatron")
        (native.parent / "helpers_cpp.py").write_text("marker = 'replacement'\n")
        with self.assertRaisesRegex(ValueError, "Untracked import provider"):
            SOURCE.check_import_sources(self.root, "megatron")

    def test_ignored_package_extension_replacement_with_real_git_index(self):
        """An ignored native module cannot replace a tracked package initializer."""
        (self.root / ".gitignore").write_text("*.so\n")
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        replacement = self.root / "megatron/core/__init__.so"
        replacement.write_bytes(b"fixture, not a compiled module")
        with self.assertRaisesRegex(ValueError, "Untracked import provider"):
            SOURCE.check_import_sources(self.root, "megatron")

    def test_real_fixture_git_missing_head(self):
        """Exercise real local Git without creating commits or contacting a provider."""
        # An empty fixture repository has no HEAD, and must never produce a report.
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        with self.assertRaises(subprocess.CalledProcessError):
            SOURCE.checked_revision(self.root, self.sha, bridge=True)

    def test_real_local_git_read_propagates_errors(self):
        """Missing Git metadata is an error, not an unknown revision success."""
        with self.assertRaises(subprocess.CalledProcessError):
            SOURCE.git(self.root, "rev-parse", "HEAD")


class BytecodeCacheTests(unittest.TestCase):
    """Keep bytecode identity independent of the producer interpreter state."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / "selected.py"
        self.source.write_text("marker = '?'\ndef nested():\n    return marker\n")
        self.cache = Path(py_compile.compile(str(self.source), doraise=True))
        self.original = self.cache.read_bytes()

    def test_intern_state_differences_are_supported_in_fresh_processes(self):
        """Check before decoding the cache, which can itself change intern state."""
        writer = """
import py_compile, sys
if sys.argv[3] == "yes":
    held = sys.intern(chr(63))
py_compile.compile(sys.argv[1], optimize=int(sys.argv[2]), doraise=True)
"""
        reader = """
import importlib.util, pathlib, sys
spec = importlib.util.spec_from_file_location("guard", sys.argv[1])
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)
if sys.argv[4] == "yes":
    held = sys.intern(chr(63))
level = int(sys.argv[3])
cache = pathlib.Path(importlib.util.cache_from_source(
    sys.argv[2], optimization=str(level) if level else ""))
before = cache.read_bytes()
guard.check_bytecode_cache(cache)
assert cache.read_bytes() == before
"""
        for level in (0, 1, 2):
            for producer, verifier in (("yes", "no"), ("no", "yes")):
                with self.subTest(level=level, producer=producer, verifier=verifier):
                    subprocess.run(
                        [sys.executable, "-c", writer, str(self.source), str(level), producer],
                        check=True,
                    )
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            reader,
                            str(Path(SOURCE.__file__).resolve()),
                            str(self.source),
                            str(level),
                            verifier,
                        ],
                        text=True,
                        capture_output=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_nan_constant_coalescing_is_rejected(self):
        """Equal NaN bits do not make two distinct constants interchangeable."""
        self.source.write_text(
            "values = (1e1000 - 1e1000, 1e1000 - 1e1000)\nresult = len(set(values))\n"
        )
        py_compile.compile(str(self.source), doraise=True)
        data = self.cache.read_bytes()
        code = marshal.loads(data[16:])
        pair = next(value for value in code.co_consts if isinstance(value, tuple))
        self.assertIsNot(pair[0], pair[1])
        changed = code.replace(
            co_consts=tuple(
                (pair[0], pair[0]) if value is pair else value for value in code.co_consts
            )
        )
        original_result, changed_result = {}, {}
        exec(code, original_result)  # pylint: disable=exec-used
        exec(changed, changed_result)  # pylint: disable=exec-used
        self.assertEqual(original_result["result"], 2)
        self.assertEqual(changed_result["result"], 1)
        self.cache.write_bytes(data[:16] + marshal.dumps(changed))
        with self.assertRaisesRegex(ValueError, "bytecode does not match source"):
            SOURCE.check_bytecode_cache(self.cache)

    def test_names_tuple_split_from_constants_is_rejected(self):
        """Keep shared objects between code metadata and executable constants."""
        self.source.write_text(
            "def f():\n"
            "    values = ('f', '__code__', 'co_names')\n"
            "    return values is f.__code__.co_names\n"
        )
        py_compile.compile(str(self.source), doraise=True)
        data = self.cache.read_bytes()
        code = marshal.loads(data[16:])
        nested = next(value for value in code.co_consts if isinstance(value, type(code)))
        names = next(value for value in nested.co_consts if isinstance(value, tuple))
        self.assertIs(names, nested.co_names)
        changed_nested = nested.replace(co_names=tuple(list(nested.co_names)))
        changed = code.replace(
            co_consts=tuple(
                changed_nested if value is nested else value for value in code.co_consts
            )
        )
        original_result, changed_result = {}, {}
        exec(code, original_result)  # pylint: disable=exec-used
        exec(changed, changed_result)  # pylint: disable=exec-used
        self.assertTrue(original_result["f"]())
        self.assertFalse(changed_result["f"]())
        SOURCE.check_bytecode_cache(self.cache)
        self.cache.write_bytes(data[:16] + marshal.dumps(changed))
        with self.assertRaisesRegex(ValueError, "bytecode does not match source"):
            SOURCE.check_bytecode_cache(self.cache)

    def test_table_split_from_constants_is_rejected(self):
        """Reject observable line/exception table alias changes in real caches."""
        for field in ("co_linetable", "co_exceptiontable"):
            for level in (0, 1, 2):
                with self.subTest(field=field, optimization=level):
                    template = (
                        "payload = b''\n"
                        "def f():\n"
                        "    try:\n"
                        f"        return payload is f.__code__.{field}\n"
                        "    except Exception:\n"
                        "        return False\n"
                        "result = f()\n"
                    )
                    preview = compile(template, str(self.source), "exec", optimize=level)
                    nested = next(
                        value for value in preview.co_consts if isinstance(value, type(preview))
                    )
                    value = getattr(nested, field)
                    self.assertTrue(value)
                    self.source.write_text(template.replace("b''", repr(value)))
                    cache = Path(py_compile.compile(str(self.source), optimize=level, doraise=True))
                    data = cache.read_bytes()
                    code = marshal.loads(data[16:])
                    nested = next(
                        value for value in code.co_consts if isinstance(value, type(code))
                    )
                    table = getattr(nested, field)
                    self.assertTrue(any(value is table for value in code.co_consts))
                    changed_nested = nested.replace(**{field: bytes(bytearray(table))})
                    changed = code.replace(
                        co_consts=tuple(
                            changed_nested if value is nested else value for value in code.co_consts
                        )
                    )
                    self.assertEqual(marshal.dumps(code, 2), marshal.dumps(changed, 2))
                    original_result, changed_result = {}, {}
                    exec(code, original_result)  # pylint: disable=exec-used
                    exec(changed, changed_result)  # pylint: disable=exec-used
                    self.assertTrue(original_result["result"])
                    self.assertFalse(changed_result["result"])
                    SOURCE.check_bytecode_cache(cache)
                    cache.write_bytes(data[:16] + marshal.dumps(changed))
                    with self.assertRaisesRegex(ValueError, "bytecode does not match source"):
                        SOURCE.check_bytecode_cache(cache)

    def test_code_metadata_aliases_are_bijective(self):
        """Preserve names and table sharing with constants and sibling code objects."""
        code = compile("marker = 'selected'", "selected.py", "exec")
        for field, value in (
            ("co_names", ("selected",)),
            ("co_linetable", bytes(bytearray(b"selected"))),
            ("co_exceptiontable", bytes(bytearray(b"selected"))),
        ):
            with self.subTest(field=field):
                copied = tuple(list(value)) if isinstance(value, tuple) else bytes(bytearray(value))
                self.assertIsNot(value, copied)
                shared = code.replace(**{field: value}, co_consts=(value,))
                split = shared.replace(**{field: copied})
                self.assertIs(getattr(shared, field), shared.co_consts[0])
                self.assertIsNot(getattr(split, field), split.co_consts[0])
                self.assertTrue(
                    SOURCE.same_constant_graph(shared, marshal.loads(marshal.dumps(shared)))
                )
                self.assertFalse(SOURCE.same_constant_graph(shared, split))
                self.assertFalse(SOURCE.same_constant_graph(split, shared))
                sibling = code.replace(**{field: value})
                changed_sibling = sibling.replace(**{field: copied})
                self.assertFalse(
                    SOURCE.same_constant_graph((shared, sibling), (shared, changed_sibling))
                )

    def test_non_string_aliases_are_bijective(self):
        """Reject merged and split numeric, bytes and container constants."""
        for factory in (
            lambda: float("nan"),
            lambda: bytes(bytearray(b"selected")),
            lambda: tuple([float("nan")]),
        ):
            first, second = factory(), factory()
            with self.subTest(type=type(first)):
                self.assertFalse(SOURCE.same_constant_graph((first, second), (first, first)))
                self.assertFalse(SOURCE.same_constant_graph((first, first), (first, second)))
        self.assertTrue(SOURCE.same_constant_graph(("?", "?"), (chr(63), "?")))

    def test_unordered_constants_preserve_later_alias_constraints(self):
        """Ambiguous equal-bit NaNs need global matching across later constants."""
        first, second = float("nan"), float("nan")
        other_first, other_second = float("nan"), float("nan")
        left_set, right_set = frozenset((first, second)), frozenset((other_first, other_second))
        for anchor in (other_first, other_second):
            with self.subTest(anchor=id(anchor)):
                self.assertTrue(SOURCE.same_constant_graph((left_set, first), (right_set, anchor)))
                self.assertFalse(
                    SOURCE.same_constant_graph(
                        (left_set, first, first), (right_set, other_first, other_second)
                    )
                )
        large = frozenset(range(1500))
        self.assertTrue(SOURCE.same_constant_graph(large, marshal.loads(marshal.dumps(large))))

    def test_balanced_unordered_aliases_require_global_rollback(self):
        """Equal reference counts cannot choose the later ordered anchors."""
        first = frozenset(float("nan") for _ in range(4))
        second = frozenset(float("nan") for _ in range(4))
        expected = (first, tuple(first))
        observed = (second, tuple(reversed(tuple(second))))
        self.assertEqual(marshal.dumps(expected, 2), marshal.dumps(observed, 2))
        self.assertTrue(SOURCE.same_constant_graph(expected, observed))

    def test_balanced_unordered_topology_mismatch_is_rejected(self):
        """Reject equal-valued, equal-degree graphs with different connectivity."""
        left = [float("nan") for _ in range(8)]
        right = [float("nan") for _ in range(8)]
        cycle = frozenset((left[i], left[(i + 1) % 8]) for i in range(8))
        split = frozenset((right[i], right[(i // 4) * 4 + (i + 1) % 4]) for i in range(8))
        self.assertEqual(marshal.dumps(cycle, 2), marshal.dumps(split, 2))
        self.assertFalse(SOURCE.same_constant_graph(cycle, split))

    def test_large_valid_cache_matching_has_bounded_storage(self):
        """Distinct and ambiguous members must not retain quadratic list copies."""
        count = 6000
        for ambiguous in (False, True):
            with self.subTest(ambiguous=ambiguous):
                members = (
                    ["1e1000 - 1e1000"] * count
                    if ambiguous
                    else [repr(f"member_{i}") for i in range(count)]
                )
                self.source.write_text(
                    "def member(x):\n    return x in {" + ",".join(members) + "}\n"
                )
                py_compile.compile(str(self.source), doraise=True)
                tracemalloc.start()
                try:
                    SOURCE.check_bytecode_cache(self.cache)
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                # The old suffix-copy stack exceeds 250 MiB for this fixture.
                self.assertLess(peak, 64 * 1024 * 1024)

    def test_large_ambiguous_compiler_cache_is_supported(self):
        """A thousand equal-bit NaNs must not consume the Python call stack."""
        self.source.write_text(
            "def member(x):\n    return x in {"
            + ",".join("1e1000 - 1e1000" for _ in range(1100))
            + "}\n"
        )
        py_compile.compile(str(self.source), doraise=True)
        SOURCE.check_bytecode_cache(self.cache)

    def test_ambiguous_internal_alias_mutation_is_rejected(self):
        """Prune changed member identities before exploring symmetric permutations."""
        self.source.write_text(
            "def member(x):\n    return x in {"
            + ",".join("(1e1000 - 1e1000,1e1000 - 1e1000)" for _ in range(12))
            + "}\n"
        )
        py_compile.compile(str(self.source), doraise=True)
        data = self.cache.read_bytes()
        code = marshal.loads(data[16:])
        nested = next(value for value in code.co_consts if isinstance(value, type(code)))
        members = next(value for value in nested.co_consts if isinstance(value, frozenset))
        first, *others = members
        changed_members = frozenset([*others, (first[0], first[0])])
        changed_nested = nested.replace(
            co_consts=tuple(
                changed_members if value is members else value for value in nested.co_consts
            )
        )
        changed = code.replace(
            co_consts=tuple(
                changed_nested if value is nested else value for value in code.co_consts
            )
        )
        self.cache.write_bytes(data[:16] + marshal.dumps(changed))
        with self.assertRaisesRegex(ValueError, "bytecode does not match source"):
            SOURCE.check_bytecode_cache(self.cache)

    def test_constant_matching_work_exhaustion_fails_closed(self):
        """A finite comparison budget is never an acceptance path."""
        with patch.object(SOURCE, "MAX_CONSTANT_MATCH_STEPS", 1):
            with self.assertRaisesRegex(ValueError, "Invalid conversion bytecode cache"):
                SOURCE.check_bytecode_cache(self.cache)

    def test_nested_and_unordered_cache_constants_across_processes(self):
        """Real compiler graphs remain valid across optimization and hash seeds."""
        self.source.write_text(
            "value = 3.14\nvalues = {3.14, 2.71, 1.0}\n"
            "nans = {1e1000 - 1e1000, 1e1000 - 1e1000, 1e1000 - 1e1000}\n"
            "def nested():\n    return (b'payload', (3.14, -0.0), frozenset({'a', 'b', 'c'}))\n"
        )
        writer = (
            "import py_compile,sys; "
            "py_compile.compile(sys.argv[1], optimize=int(sys.argv[2]), doraise=True)"
        )
        reader = """
import importlib.util,pathlib,sys
spec=importlib.util.spec_from_file_location('guard',sys.argv[1])
guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
level=int(sys.argv[3])
cache=pathlib.Path(importlib.util.cache_from_source(sys.argv[2], optimization=str(level) if level else ''))
guard.check_bytecode_cache(cache)
"""
        for level in (0, 1, 2):
            for seed in ("1", "2", "random"):
                with self.subTest(level=level, seed=seed):
                    subprocess.run(
                        [sys.executable, "-c", writer, str(self.source), str(level)],
                        env={**os.environ, "PYTHONHASHSEED": "0"},
                        check=True,
                    )
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            reader,
                            str(Path(SOURCE.__file__).resolve()),
                            str(self.source),
                            str(level),
                        ],
                        env={**os.environ, "PYTHONHASHSEED": seed},
                        text=True,
                        capture_output=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_changed_code_fields_are_rejected(self):
        """Include fields such as filenames that bare code equality ignores."""
        code = marshal.loads(self.original[16:])
        constants = list(code.co_consts)
        index = next(i for i, item in enumerate(constants) if isinstance(item, type(code)))
        constants[index] = constants[index].replace(co_filename="foreign.py")
        mutations = {
            "filename": code.replace(co_filename="foreign.py"),
            "nested filename": code.replace(co_consts=tuple(constants)),
            "qualname": code.replace(co_qualname="foreign"),
            "first line": code.replace(co_firstlineno=99),
            "line table": code.replace(co_linetable=b""),
            "exception table": code.replace(co_exceptiontable=b"changed"),
            "flags": code.replace(co_flags=code.co_flags ^ 128),
            "executable code": compile("marker = 'replacement'", str(self.source), "exec"),
        }
        for name, changed in mutations.items():
            with self.subTest(name=name):
                self.cache.write_bytes(self.original[:16] + marshal.dumps(changed))
                with self.assertRaisesRegex(ValueError, "bytecode does not match source"):
                    SOURCE.check_bytecode_cache(self.cache)

    def test_malformed_bytecode_is_rejected(self):
        """Require current magic, one complete code object and no trailing bytes."""
        variants = {
            "magic": b"BAD!" + self.original[4:],
            "trailing bytes": self.original + b"garbage",
            "not code": self.original[:16] + marshal.dumps("selected"),
            "truncated": self.original[:24],
        }
        for name, data in variants.items():
            with self.subTest(name=name):
                self.cache.write_bytes(data)
                with self.assertRaises(ValueError):
                    SOURCE.check_bytecode_cache(self.cache)

    def test_changed_source_is_rejected(self):
        """A valid old cache must not conceal changes in the selected source."""
        self.source.write_text("marker = 'edited'\n")
        with self.assertRaisesRegex(ValueError, "bytecode does not match source"):
            SOURCE.check_bytecode_cache(self.cache)


if __name__ == "__main__":
    unittest.main()
