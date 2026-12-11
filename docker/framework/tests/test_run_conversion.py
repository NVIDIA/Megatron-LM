# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise image dispatch with a real worker and isolated source verification."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

COMMON = Path(__file__).resolve().parents[1] / "common"
sys.path.insert(0, str(COMMON))
SPEC = importlib.util.spec_from_file_location(
    "framework_run_conversion", COMMON / "run_conversion.py"
)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)
sys.path.pop(0)


class ConversionDispatchTests(unittest.TestCase):
    """Verify dispatch ordering, source ownership and caller state restoration."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.target = self.root / "examples/bridge/conversion/run_conversion.py"
        self.target.parent.mkdir(parents=True)
        self.output = self.root / "worker.json"
        self.target.write_text(
            "import json, pathlib, sys\n"
            "pathlib.Path(sys.argv[1]).write_text(json.dumps([sys.argv, sys.path[0]]))\n"
        )
        self.report = {"source": "selected MLM", "revision": "resolved"}
        self.marker = self.root / "bridge_source.json"
        self.marker.write_text(json.dumps(self.report))
        self.environment = {
            "BRIDGE_SOURCE_MODE": "mcore",
            "MCORE_SHA": "resolved",
            "MCORE_REF": "release",
        }
        self.options = dict(
            root=self.root,
            scripts=self.root / "scripts",
            marker=self.marker,
            environ=self.environment,
        )

    def test_verified_worker_executes_with_native_arguments(self):
        """Execute the real worker between two verification observations."""
        calls = []

        def verify(*_args):
            calls.append(self.output.exists())
            return self.report

        old_argv, old_path = sys.argv, sys.path[:]
        with mock.patch.object(RUNNER.bridge_source, "verify", side_effect=verify):
            RUNNER.run_conversion([str(self.output), "roundtrip"], **self.options)
        arguments, worker_path = json.loads(self.output.read_text())
        self.assertEqual(arguments, [str(self.target), str(self.output), "roundtrip"])
        self.assertEqual(worker_path, str(self.target.parent))
        self.assertEqual(calls, [False, True])
        self.assertIs(sys.argv, old_argv)
        self.assertEqual(sys.path, old_path)

    def test_invalid_source_never_executes_worker(self):
        """Reject both unverifiable source and a source differing from the image."""
        for observed in (ValueError("wrong source"), {"source": "another revision"}):
            with self.subTest(observed=observed):
                with mock.patch.object(RUNNER.bridge_source, "verify", side_effect=[observed]):
                    with self.assertRaises(ValueError):
                        RUNNER.run_conversion([str(self.output)], **self.options)
                self.assertFalse(self.output.exists())

    def test_worker_failure_restores_interpreter(self):
        """Propagate model errors without leaving native arguments or paths behind."""
        self.target.write_text("raise RuntimeError('model failed')\n")
        old_argv, old_path = sys.argv, sys.path[:]
        with mock.patch.object(RUNNER.bridge_source, "verify", return_value=self.report):
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                RUNNER.run_conversion([], **self.options)
        self.assertIs(sys.argv, old_argv)
        self.assertEqual(sys.path, old_path)

    def test_changed_source_after_worker_is_rejected(self):
        """A successful worker cannot conceal changed source provenance."""
        with mock.patch.object(
            RUNNER.bridge_source, "verify", side_effect=[self.report, {"source": "changed"}]
        ):
            with self.assertRaisesRegex(ValueError, "changed"):
                RUNNER.run_conversion([str(self.output)], **self.options)
        self.assertTrue(self.output.exists())

    def test_legacy_mode_and_missing_marker_fail_closed(self):
        """Require explicit image mode and an existing build-time observation."""
        self.environment["BRIDGE_SOURCE_MODE"] = "legacy"
        with self.assertRaises(ValueError):
            RUNNER.run_conversion([], **self.options)
        self.environment["BRIDGE_SOURCE_MODE"] = "mcore"
        self.marker.unlink()
        with self.assertRaises(FileNotFoundError):
            RUNNER.run_conversion([], **self.options)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
