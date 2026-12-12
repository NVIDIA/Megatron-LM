# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-only loader setup must not escape its child command or hide failures."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HELPER = Path(__file__).resolve().parents[1] / "common/with_driverless_cuda.sh"


class DriverlessCudaTests(unittest.TestCase):
    """Exercise the real shell wrapper without substituting Python providers."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.toolkit = self.root / "cuda"
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        self.output = self.root / "observed.json"

    def run_check(self, relative="lib64/stubs", architecture="x86_64", status=0, library_path=None):
        """Observe the exact child environment and the wrapper's cleanup."""
        stub = self.toolkit / relative / "libcuda.so"
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_bytes(b"toolkit fixture; loading is checked separately")
        binaries = self.root / "bin"
        binaries.mkdir(exist_ok=True)
        uname = binaries / "uname"
        uname.write_text(f"#!/bin/sh\nprintf '%s\\n' '{architecture}'\n")
        uname.chmod(0o755)
        env = {
            **os.environ,
            "CUDA_HOME": str(self.toolkit),
            "TMPDIR": str(self.scratch),
            "PATH": f"{binaries}:{os.environ['PATH']}",
            "PYTHONPATH": str(self.root / "selected-source"),
        }
        env.pop("LD_LIBRARY_PATH", None)
        if library_path is not None:
            env["LD_LIBRARY_PATH"] = library_path
        before = env.copy()
        script = (
            "import json,os,pathlib,sys; "
            "loader=os.environ['LD_LIBRARY_PATH']; "
            "link=pathlib.Path(loader.split(':')[0])/'libcuda.so.1'; "
            "pathlib.Path(sys.argv[1]).write_text(json.dumps({"
            "'loader':loader,'target':str(link.resolve()),'symlink':link.is_symlink(),"
            "'cwd':os.getcwd(),'argv':sys.argv[2:],'python':sys.executable,"
            "'pythonpath':os.environ['PYTHONPATH']})); "
            f"sys.exit({status})"
        )
        result = subprocess.run(
            [
                "bash",
                str(HELPER),
                sys.executable,
                "-c",
                script,
                str(self.output),
                "a b",
                "$(false)",
            ],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, status, result.stderr)
        observed = json.loads(self.output.read_text())
        self.assertEqual(observed["target"], str(stub.resolve()))
        self.assertTrue(observed["symlink"])
        self.assertEqual(observed["cwd"], str(self.root))
        self.assertEqual(observed["argv"], ["a b", "$(false)"])
        self.assertEqual(observed["python"], sys.executable)
        self.assertEqual(observed["pythonpath"], env["PYTHONPATH"])
        self.assertFalse(Path(observed["loader"].split(":")[0]).exists())
        self.assertEqual(observed["loader"].split(":")[1:], [library_path] if library_path else [])
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual(env, before)
        later = subprocess.check_output(
            [sys.executable, "-c", "import os; print(os.environ.get('LD_LIBRARY_PATH', ''))"],
            env=env,
            text=True,
        ).strip()
        self.assertEqual(later, library_path or "")

    def test_command_environment_and_cleanup(self):
        """Both successful and failing commands retain their exact result."""
        for status in (0, 42):
            for library_path in (None, "/existing/libraries"):
                with self.subTest(status=status, library_path=library_path):
                    self.run_check(status=status, library_path=library_path)

    def test_native_target_layouts(self):
        """Native target fallback must never choose a different architecture."""
        for architecture, target in (
            ("x86_64", "x86_64-linux"),
            ("aarch64", "aarch64-linux"),
            ("arm64", "sbsa-linux"),
        ):
            with self.subTest(architecture=architecture, target=target):
                self.run_check(f"targets/{target}/lib/stubs", architecture)
                # Keep later subtests independent of previously created toolkits.
                for path in sorted(self.toolkit.rglob("*"), reverse=True):
                    path.unlink() if path.is_file() else path.rmdir()

    def test_missing_toolkit_fails_before_running_command(self):
        """An invalid explicit toolkit must not fall back to a system toolkit."""
        result = subprocess.run(
            ["bash", str(HELPER), "touch", str(self.output)],
            env={**os.environ, "CUDA_HOME": str(self.toolkit), "TMPDIR": str(self.scratch)},
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("CUDA toolkit driver stub not found", result.stderr)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_requires_command(self):
        """Empty argv is a usage error, not a successful verification."""
        result = subprocess.run(["bash", str(HELPER)], capture_output=True, check=False)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
