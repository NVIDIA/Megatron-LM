# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standard-library guard tests; these do not validate a real package import."""

import importlib.util
import json
import subprocess
import tempfile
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
        self.dist = Distribution(self.root)

    def git(self, _root, *args):
        """Provide a clean full revision for non-Git fixture tests."""
        return self.sha if args == ("rev-parse", "HEAD") else ""

    def verify(self, ref="main"):
        """Run the full verification flow with explicit mocked external reads."""
        with (
            patch.object(SOURCE, "git", side_effect=self.git),
            patch.object(SOURCE.metadata, "distributions", return_value=[self.dist]),
            patch.object(SOURCE.importlib, "import_module", return_value=self.module),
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

    def test_auto_bridge_implementation_outside_source(self):
        """Checking only the package initializer cannot hide a replaced class."""
        outside = self.scripts / "conversion.py"
        outside.write_text("")
        with (
            patch.object(SOURCE, "git", side_effect=self.git),
            patch.object(SOURCE.metadata, "distributions", return_value=[self.dist]),
            patch.object(SOURCE.importlib, "import_module", return_value=self.module),
            patch.object(SOURCE.inspect, "getfile", return_value=str(outside)),
            patch.object(SOURCE.sys, "path", []),
        ):
            with self.assertRaisesRegex(ValueError, "escaped"):
                SOURCE.verify(self.root, self.sha, "main", self.scripts, self.sha)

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


if __name__ == "__main__":
    unittest.main()
