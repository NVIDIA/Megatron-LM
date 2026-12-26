# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Check the GC launch policy without importing Megatron or allocating GPUs."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[2] / "tools/run_with_manual_gc.sh"


class ManualGCLauncherTests(unittest.TestCase):
    def launch(self, *arguments):
        output = subprocess.check_output(
            [
                "bash",
                str(LAUNCHER),
                sys.executable,
                "-c",
                "import json, sys; print(json.dumps(sys.argv[1:]))",
                *arguments,
            ],
            text=True,
        )
        return json.loads(output)

    def test_three_model_batches_and_quoted_paths_are_preserved(self):
        for mbs, gbs in ((6, 384), (6, 768), (3, 1536)):
            with self.subTest(mbs=mbs, gbs=gbs):
                args = [
                    "--micro-batch-size",
                    str(mbs),
                    "--global-batch-size",
                    str(gbs),
                    "--data-path",
                    "/data/a path with spaces",
                ]
                self.assertEqual(
                    self.launch(*args), args + ["--manual-gc", "--manual-gc-interval", "100"]
                )

    def test_explicit_mode_is_not_duplicated(self):
        self.assertEqual(self.launch("--manual-gc"), ["--manual-gc", "--manual-gc-interval", "100"])

    def test_explicit_intervals_remain_authoritative(self):
        for interval in ("0", "10", "250"):
            for args in (["--manual-gc-interval", interval], ["--manual-gc-interval=" + interval]):
                with self.subTest(args=args):
                    self.assertEqual(self.launch(*args), args + ["--manual-gc"])

    def test_disabled_gc_remains_disabled(self):
        args = self.launch("--no-manual-gc")
        self.assertNotIn("--manual-gc", args)
        self.assertIn("--no-manual-gc", args)

    def test_command_exit_status_is_preserved(self):
        result = subprocess.run(
            ["bash", str(LAUNCHER), sys.executable, "-c", "raise SystemExit(7)"]
        )
        self.assertEqual(result.returncode, 7)

    def test_missing_command_is_rejected(self):
        result = subprocess.run(["bash", str(LAUNCHER)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Usage:", result.stderr)


if __name__ == "__main__":
    unittest.main()
