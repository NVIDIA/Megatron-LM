# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU command-shim checks, not package installation or GPU conversion verdicts."""

import ast
import datetime
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
FRAMEWORK = ROOT / "docker/framework"
INSTALLER = FRAMEWORK / "common/install_cublas.sh"
REQUESTED_VERSION = "13.1.1.0-1"
SHIM = r'''import json
import os
import sys
from pathlib import Path

command = Path(sys.argv[0]).name
arguments = sys.argv[1:]
with open(os.environ["COMMAND_LOG"], "a", encoding="utf-8") as stream:
    stream.write(json.dumps([command, *arguments]) + "\n")
operation = " ".join([command, *arguments[:1]])
if operation == os.environ.get("FAIL_OPERATION"):
    sys.exit(42)
if command == "nvcc":
    print("Cuda compilation tools, release 13.1, V13.1.80")
elif command == "uname":
    print("x86_64")
elif command == "apt" and os.environ["HAS_CUBLAS"] == "1":
    print("libcublas-13-1/noble,now 13.1.1.0-1 amd64 [installed]")
elif command == "apt-get" and arguments[0] == "remove":
    if "libcublaslt*" in arguments:
        print("E: Unable to locate package libcublaslt*", file=sys.stderr)
        sys.exit(100)
    if arguments[-1:] != ["libcublas*"]:
        print("Expected one literal cuBLAS package selector", file=sys.stderr)
        sys.exit(100)
'''


class InstallerTests(unittest.TestCase):
    """Execute the full installer with network and package mutations replaced."""

    def run_installer(self, *, installed=True, failure="", glob_trap=False, source=None):
        """Return installer output and every intercepted external command."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = root / "bin"
            binary.mkdir()
            for name in ("nvcc", "uname", "curl", "dpkg", "rm", "apt", "apt-get"):
                path = binary / name
                path.write_text(f"#!{sys.executable}\n" + SHIM)
                path.chmod(0o755)
            if glob_trap:
                (root / "libcublas-shell-glob-trap").touch()
            script = INSTALLER
            if source is not None:
                script = root / "install_cublas.sh"
                script.write_text(source)
            log = root / "commands.jsonl"
            environment = dict(
                os.environ,
                PATH=str(binary) + os.pathsep + os.environ["PATH"],
                COMMAND_LOG=str(log),
                HAS_CUBLAS=str(int(installed)),
                FAIL_OPERATION=failure,
            )
            result = subprocess.run(
                ["bash", str(script), f"--CUBLAS_VER={REQUESTED_VERSION}"],
                cwd=root,
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            commands = [json.loads(line) for line in log.read_text().splitlines()]
            return result, commands

    def test_reinstall_reaches_requested_install_with_literal_selector(self):
        """The installed-package branch must remove the literal family before installation."""
        result, commands = self.run_installer(glob_trap=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        removal = next(command for command in commands if command[:2] == ["apt-get", "remove"])
        self.assertEqual(
            removal,
            ["apt-get", "remove", "--purge", "-y", "--allow-change-held-packages", "libcublas*"],
        )
        self.assert_requested_install(commands)
        self.assertLess(commands.index(removal), self.install_index(commands))

    def test_no_installed_package_still_installs_requested_version(self):
        """A missing existing package must not prevent installation of the requested version."""
        result, commands = self.run_installer(installed=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(command[:2] == ["apt-get", "remove"] for command in commands))
        self.assert_requested_install(commands)

    def test_package_errors_propagate(self):
        """Every package-manager failure must stop the installer before later operations."""
        for operation in ("apt-get update", "apt-get remove", "apt-get install"):
            with self.subTest(operation=operation):
                result, commands = self.run_installer(failure=operation)
                self.assertEqual(result.returncode, 42, result.stderr)
                self.assertEqual(" ".join(commands[-1][:2]), operation)
                self.assertNotIn(["apt-get", "clean"], commands)
                if operation != "apt-get install":
                    self.assertFalse(
                        any(command[:2] == ["apt-get", "install"] for command in commands)
                    )

    def test_reproduces_previous_nonexistent_package_failure(self):
        """The previous two-selector command stops before the requested installation."""
        source = INSTALLER.read_text()
        fixed = "--allow-change-held-packages 'libcublas*'"
        self.assertEqual(source.count(fixed), 1)
        previous = source.replace(fixed, "--allow-change-held-packages libcublas* libcublaslt*")
        result, commands = self.run_installer(source=previous)
        self.assertEqual(result.returncode, 100, result.stderr)
        self.assertIn("Unable to locate package libcublaslt*", result.stderr)
        self.assertFalse(any(command[:2] == ["apt-get", "install"] for command in commands))

    def assert_requested_install(self, commands):
        """Check that the requested version reaches the native apt install call."""
        self.assertEqual(
            commands[self.install_index(commands)],
            [
                "apt-get",
                "install",
                "-y",
                "--no-install-recommends",
                f"libcublas-dev-13-1={REQUESTED_VERSION}",
            ],
        )

    @staticmethod
    def install_index(commands):
        """Find the intercepted native package installation command."""
        return next(
            index for index, command in enumerate(commands) if command[:2] == ["apt-get", "install"]
        )


class ConversionDocumentationTests(unittest.TestCase):
    """Check the executable example and the native launch-environment contract."""

    def test_gpu_example_uses_one_worker_distributed_launcher(self):
        """The documented worker must receive the single-process distributed environment."""
        blocks = re.findall(r"```bash\n(.*?)```", (FRAMEWORK / "README.mdx").read_text(), re.DOTALL)
        examples = [block for block in blocks if "run_conversion.py roundtrip" in block]
        self.assertEqual(len(examples), 1)
        command = shlex.split(examples[0].replace("\\\n", " "))
        self.assertEqual(
            command[:7],
            [
                "BRIDGE_SOURCE_MODE=mcore",
                "/opt/venv/bin/python",
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=1",
                "/opt/Megatron-LM/docker/framework/common/run_conversion.py",
            ],
        )
        self.assertEqual(command[7:10], ["roundtrip", "--device", "gpu"])

    def test_native_initialization_requires_distributed_environment(self):
        """The real native initialization body rejects a missing launcher environment."""
        backend = ROOT / "examples/bridge/conversion/gpu_backend.py"
        tree = ast.parse(backend.read_text(), filename=str(backend))
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_ensure_distributed_initialized"
        )
        calls = []
        distributed = SimpleNamespace(
            is_initialized=lambda: False, init_process_group=lambda **kwargs: calls.append(kwargs)
        )
        environment = {}
        namespace = {
            "os": SimpleNamespace(environ=environment),
            "torch": SimpleNamespace(distributed=distributed),
            "datetime": datetime,
            "_configure_distributed_env": lambda: None,
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(backend), "exec"), namespace)
        initialize = namespace["_ensure_distributed_initialized"]
        with self.assertRaisesRegex(RuntimeError, "Distributed conversion must be launched"):
            initialize(None, use_cpu=True)
        self.assertEqual(calls, [])
        environment["WORLD_SIZE"] = "1"
        initialize(None, use_cpu=True)
        self.assertEqual(calls, [{"backend": "gloo"}])


if __name__ == "__main__":
    unittest.main()
