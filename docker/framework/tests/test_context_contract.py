# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU context/interface checks, not Docker build or runtime validation."""

import re
import shlex
import subprocess
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FRAMEWORK = ROOT / "docker/framework"
REVISION = "88c69034ade976b6fa21e9851c4d56b1274cb2ee"


def instructions(path):
    """Join Docker continuation lines without interpreting stage references."""
    lines = []
    pending = ""
    for raw in path.read_text().splitlines():
        if raw.lstrip().startswith("#"):
            continue
        continuation = raw.endswith("\\")
        pending += raw[:-1] + " " if continuation else raw
        if not continuation:
            if pending.strip():
                lines.append(pending.strip())
            pending = ""
    if pending:
        raise ValueError(f"Unterminated Docker continuation in {path}")
    return lines


class ContextTests(unittest.TestCase):
    """Check the relocated files have a complete local build-input closure."""

    def test_run_shell_syntax(self):
        """Check joined shell RUN commands without executing installation steps."""
        for dockerfile in FRAMEWORK.glob("Dockerfile.*"):
            for line in instructions(dockerfile):
                if line.startswith("RUN "):
                    command = line[4:]
                    while command.startswith("--mount="):
                        command = command.split(None, 1)[1]
                    with self.subTest(file=dockerfile.name, command=command[:60]):
                        subprocess.run(["bash", "-n", "-c", command], check=True)

    def test_copy_and_bind_sources_exist(self):
        """Ignore stage mounts; require every source from the local context."""
        for dockerfile in FRAMEWORK.glob("Dockerfile.*"):
            for line in instructions(dockerfile):
                if line.startswith("COPY "):
                    fields = shlex.split(line)[1:]
                    if any(field.startswith("--from=") for field in fields):
                        continue
                    sources = [field for field in fields[:-1] if not field.startswith("--")]
                    for source in sources:
                        with self.subTest(file=dockerfile.name, source=source):
                            self.assertTrue((ROOT / source).exists())
                for mount in re.findall(r"--mount=([^\s]+)", line):
                    options = dict(item.split("=", 1) for item in mount.split(",") if "=" in item)
                    if options.get("type") == "bind" and "from" not in options:
                        source = options.get("source", ".")
                        with self.subTest(file=dockerfile.name, source=source):
                            self.assertTrue((ROOT / source).exists())

    def test_relocation_does_not_use_legacy_context_paths(self):
        """Source URL comments may name old paths; executable lines must not."""
        for dockerfile in FRAMEWORK.glob("Dockerfile.*"):
            for line in instructions(dockerfile):
                if not line.startswith("#"):
                    self.assertNotIn("docker/common/", line)
                    self.assertNotIn("docker/patches/", line)
                    self.assertNotIn("prepare_mcore", line)
                    self.assertNotIn("3rdparty/Megatron-LM", line)

    def test_sync_and_provenance_contract(self):
        """The conversion layer retains the selected full revision and import source."""
        bridge = (FRAMEWORK / "Dockerfile.bridge").read_text()
        for argument in ("MCORE_SHA", "MCORE_REF", "MBRIDGE_SHA"):
            self.assertIn(f"ARG {argument}", bridge)
        self.assertIn(
            "uv sync --locked --no-default-groups --extra bridge "
            "--extra bridge-training --extra dev --extra inference --extra training "
            "--extra te --group test --inexact --no-install-package nvidia-nvshmem-cu13",
            " ".join(" ".join(instructions(FRAMEWORK / "Dockerfile.bridge")).split()),
        )
        sync = next(
            line
            for line in instructions(FRAMEWORK / "Dockerfile.bridge")
            if "uv sync --locked" in line
        )
        self.assertIn('"${CUDA_HOME:-/usr/local/cuda}"/bin/nvcc --version', sync)
        self.assertLess(sync.index('test -n "$TMS_CUDA_MAJOR"'), sync.index("uv sync --locked"))
        self.assertLess(sync.index("export TMS_CUDA_MAJOR"), sync.index("uv sync --locked"))
        self.assertIn('if [ "${MBRIDGE_PRESERVE_BASE_RUNTIME:-False}" = "True" ]; then', sync)
        self.assertIn("BASE_RUNTIME_UV_ARGS=()", sync)
        self.assertIn(
            "--no-install-package nvidia-cudnn-frontend "
            "--no-install-package transformer-engine --no-install-package transformer-engine-torch",
            " ".join(sync.split()),
        )
        self.assertIn(
            '--group test --inexact --no-install-package nvidia-nvshmem-cu13 '
            '"${BASE_RUNTIME_UV_ARGS[@]}"',
            sync,
        )
        self.assertIn(
            "FA4_BASE_PYTHON=$(python -c 'import sys; print(sys._base_executable)')", sync
        )
        cleanup = (
            'uv --no-config pip uninstall --python "${FA4_BASE_PYTHON}" '
            "--break-system-packages flash-attn-4"
        )
        self.assertLess(sync.index("uv sync --locked"), sync.index(cleanup))
        self.assertLess(
            sync.index(cleanup), sync.index("python /opt/preserve_base_runtime.py check")
        )
        self.assertNotIn("--recursive", bridge)
        self.assertNotIn("PYTHONPATH=", bridge)
        self.assertIn("com.nvidia.mcore.revision", bridge)
        self.assertIn('com.nvidia.bridge.source="NVIDIA/Megatron-LM"', bridge)
        self.assertIn("cd /opt/Megatron-Bridge &&", bridge)

    def test_driverless_checks_are_run_local(self):
        """Every provenance import uses the build-only helper without persisting it."""
        wrapper = "bash /tmp/with_driverless_cuda.sh "
        source = "source=docker/framework/common/with_driverless_cuda.sh"
        for name in ("Dockerfile.bridge", "Dockerfile.fw_final"):
            dockerfile = FRAMEWORK / name
            commands = [line for line in instructions(dockerfile) if line.startswith("RUN ")]
            for command in commands:
                if "python /opt/NeMo-FW/bridge_source.py" not in command:
                    continue
                with self.subTest(file=name, command=command[:100]):
                    self.assertIn(source, command)
                    self.assertNotIn("&& python /opt/NeMo-FW/bridge_source.py", command)
                    self.assertEqual(
                        command.count("python /opt/NeMo-FW/bridge_source.py"),
                        command.count(wrapper + "python /opt/NeMo-FW/bridge_source.py"),
                    )
                    if "./print_sha.sh" in command:
                        self.assertIn(wrapper + "./print_sha.sh", command)
                    if "python /opt/check_flash_attn_4.py" in command:
                        self.assertIn(wrapper + "python /opt/check_flash_attn_4.py", command)
            text = dockerfile.read_text()
            for line in instructions(dockerfile):
                if line.startswith("ENV ") and "LD_LIBRARY_PATH=" in line:
                    with self.subTest(file=name, environment=line):
                        self.assertNotIn("stubs", line)
                        self.assertNotIn("framework-cuda", line)
            self.assertNotIn("COPY docker/framework/common/with_driverless_cuda.sh", text)
        subprocess.run(
            ["bash", "-n", str(FRAMEWORK / "common/with_driverless_cuda.sh")], check=True
        )

    def test_final_assembly_has_only_shipped_framework_sources(self):
        """Removed evaluation projects cannot enter clone, sync or revision reporting."""
        final = (FRAMEWORK / "Dockerfile.fw_final").read_text()
        report = (FRAMEWORK / "common/print_sha.sh").read_text()
        for removed in ("Export-Deploy", "Evaluator"):
            with self.subTest(repository=removed):
                self.assertNotIn(removed, final)
                self.assertNotIn(removed, report)
        for argument in ("NEMO_EXPORT_DEPLOY_COMMIT", "NEMO_EVALUATOR_COMMIT"):
            self.assertNotIn(argument, final)
        for repository in ("NeMo", "Run"):
            self.assertIn(f"https://github.com/NVIDIA-NeMo/{repository}", final)
            self.assertIn(f"{repository},/opt/{repository}", report)
        self.assertIn('git -C /opt/NeMo fetch origin "$NEMO_COMMIT"', final)
        self.assertIn("git fetch origin $NEMO_RUN_COMMIT", final)
        self.assertIn(
            "--no-install-package megatron-core --no-install-package megatron-bridge", final
        )
        self.assertIn('com.nvidia.bridge.source="NVIDIA/Megatron-LM"', final)
        # NeMo-Run creates /nemo_run before invoking the training command.
        users = [
            line
            for line in instructions(FRAMEWORK / "Dockerfile.fw_final")
            if line.startswith("USER ")
        ]
        self.assertEqual(users[-1], "USER root")
        self.assertIn("chown -R 1000:1000 /opt/NeMo-FW /opt/venv", final)

    def test_final_assembly_preserves_runtime_wandb_and_security_steps(self):
        """The inherited wandb keeps its patched build without a new virtualenv copy."""
        final = (FRAMEWORK / "Dockerfile.fw_final").read_text()
        self.assertIn('WANDB_VERSION=$(/usr/bin/python3 -c "import wandb;', final)
        self.assertNotIn("WANDB_CORE_BIN=/opt/venv/", final)
        for pin in (
            "CRYPTO_VERSION=0.58.0",
            "NET_VERSION=0.62.0",
            "GRPC_VERSION=1.84.0",
            "GO_VERSION=1.27.4",
        ):
            self.assertEqual(final.count(pin), 1, pin)
        self.assertEqual(final.count("golang.org/x/net@v${NET_VERSION}"), 1)
        self.assertIn("opencv-python-headless nvidia-dali-cuda130 pynvvideocodec", final)
        self.assertNotIn("pynvvideocodec==", final)
        self.assertIn('"fsspec[http]>=2026.6.0"', final)
        self.assertIn("rm -f /opt/venv/lib/python3.12/site-packages/ray/jars/ray_dist.jar", final)
        self.assertIn("uv cache clean", final)
        for unneeded in ("xgrammar", "prometheus-fastapi-instrumentator", "python-multipart"):
            self.assertNotIn(unneeded, final)

    def test_numba_preparation_preserves_the_selected_numpy(self):
        """Repair inherited Numba after locked sync without resolving other packages."""
        bridge = (FRAMEWORK / "Dockerfile.bridge").read_text()
        sync = bridge.index("uv sync --locked")
        install = bridge.rindex(
            "uv pip install --python /opt/venv/bin/python --no-deps", 0, bridge.index("numba==")
        )
        check = bridge.index("python -c 'import numba; import llvmlite'")
        provenance = bridge.index("bash /tmp/with_driverless_cuda.sh python")
        self.assertLess(sync, install)
        self.assertLess(install, check)
        self.assertLess(check, provenance)
        self.assertIn('"numba==0.68.1" "llvmlite==0.50.0"', bridge)
        self.assertNotIn("--no-install-package numpy", bridge)
        self.assertNotIn("pip install numpy", bridge)

    def test_target_architecture_is_declared_before_use(self):
        """Automatic platform arguments need stage-local declarations before RUN."""
        declared = False
        for line in instructions(FRAMEWORK / "Dockerfile.fw_final"):
            if line.startswith("FROM "):
                declared = False
            elif line == "ARG TARGETARCH" or line.startswith("ARG TARGETARCH="):
                declared = True
            elif "${TARGETARCH}" in line:
                self.assertTrue(declared, line)

    def test_base_stage_interface_is_preserved(self):
        """Existing stage selection remains compatible with the migrated base."""
        base = (FRAMEWORK / "Dockerfile.fw_base").read_text()
        for stage in (
            "base",
            "vllm_wheel_build",
            "vllm_wheel_none",
            "vllm_wheel",
            "fw_dep_builder",
            "fw_toolkit_builder",
            "nemo_fw_base_final",
        ):
            self.assertIn(f" AS {stage}\n", base)

    def test_attribution_paths_are_real_source_paths(self):
        """Every copied input names its original public source revision and license."""
        for path in FRAMEWORK.rglob("*"):
            if not path.is_file() or path.suffix == ".pyc":
                continue
            text = path.read_text()
            if "Adapted from https://" in text:
                if path.name == "deepep-nvshmem.patch":
                    self.assertIn("f43826c55a1314637f455665e387e3ceed1da5d6", text)
                else:
                    self.assertIn(REVISION, text)
                self.assertIn("Apache-2.0", text)
                self.assertNotIn(f"/{REVISION}/docker/framework/", text)

    def test_root_project_and_existing_docker_inputs_are_unchanged(self):
        """Only the dedicated Bridge runtime extra may extend root packaging."""
        base = subprocess.check_output(
            ["git", "-C", str(ROOT), "merge-base", "HEAD", "origin/main"], text=True
        ).strip()
        changed = subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "diff",
                "--name-only",
                base,
                "--",
                "pyproject.toml",
                "uv.lock",
                "docker",
            ],
            text=True,
        ).splitlines()
        self.assertTrue(
            all(
                path in ("pyproject.toml", "uv.lock") or path.startswith("docker/framework/")
                for path in changed
            ),
            changed,
        )
        root_project = tomllib.loads((ROOT / "pyproject.toml").read_text())
        baseline = tomllib.loads(
            subprocess.check_output(
                ["git", "-C", str(ROOT), "show", f"{base}:pyproject.toml"], text=True
            )
        )
        runtime = root_project["project"]["optional-dependencies"].pop("bridge-training")
        conflicts = [[{"extra": "ssm"}, {"extra": "bridge-training"}]]
        self.assertEqual(root_project["tool"]["uv"].pop("conflicts"), conflicts)
        self.assertEqual(
            set(runtime),
            {
                "comet-ml>=3.50.0",
                "diffusers>=0.36.0",
                "flash-linear-attention==0.6.0",
                "flashinfer-cubin==0.7.7; sys_platform == 'linux'",
                "hydra-core>=1.3.4,<1.4",
                "librosa",
                "mistral-common>=1.10.0",
                "mlflow>=3.16.0",
                "open-clip-torch>=3.2.0",
                "opencv-python-headless>=4.7.0.72",
                "peft>=0.20.0,<=0.21.0",
                "qwen-vl-utils",
                "timm",
            },
        )
        self.assertEqual(
            root_project["tool"]["uv"]["sources"].pop("flashinfer-cubin"), {"index": "flashinfer"}
        )
        flashinfer_index = {
            "name": "flashinfer",
            "url": "https://flashinfer.ai/whl/",
            "explicit": True,
        }
        self.assertIn(flashinfer_index, root_project["tool"]["uv"]["index"])
        root_project["tool"]["uv"]["index"].remove(flashinfer_index)
        # The comparison base can already contain this extra after the PR merges.
        baseline_conflicts = baseline["tool"]["uv"].pop("conflicts", None)
        if baseline_conflicts is not None:
            self.assertEqual(baseline_conflicts, conflicts)
        baseline_runtime = baseline["project"]["optional-dependencies"].pop("bridge-training", None)
        if baseline_runtime is not None:
            self.assertEqual(
                [
                    (
                        "flashinfer-cubin==0.7.7; sys_platform == 'linux'"
                        if requirement == "flashinfer-cubin==0.7.6; sys_platform == 'linux'"
                        else requirement
                    )
                    for requirement in baseline_runtime
                ],
                runtime,
            )
        baseline_source = baseline["tool"]["uv"]["sources"].pop("flashinfer-cubin", None)
        if baseline_source is not None:
            self.assertEqual(baseline_source, {"index": "flashinfer"})
        if flashinfer_index in baseline["tool"]["uv"]["index"]:
            baseline["tool"]["uv"]["index"].remove(flashinfer_index)
        locked_metadata = [
            {
                "name": "mamba-ssm",
                "version": "2.3.2.post1",
                "requires-dist": [
                    "apache-tvm-ffi",
                    "einops",
                    "ninja",
                    "packaging",
                    "quack-kernels",
                    "setuptools",
                    "tilelang",
                    "torch; sys_platform == 'never'",
                    "transformers",
                    "triton; sys_platform == 'never'",
                ],
            },
            {"name": "torch-memory-saver", "version": "0.0.10b1", "requires-dist": []},
        ]
        for metadata in locked_metadata:
            self.assertIn(metadata, root_project["tool"]["uv"]["dependency-metadata"])
            root_project["tool"]["uv"]["dependency-metadata"].remove(metadata)
            if metadata in baseline["tool"]["uv"]["dependency-metadata"]:
                baseline["tool"]["uv"]["dependency-metadata"].remove(metadata)
        self.assertEqual(root_project, baseline)
        lock = tomllib.loads((ROOT / "uv.lock").read_text())
        for metadata in locked_metadata:
            package = next(p for p in lock["package"] if p["name"] == metadata["name"])
            self.assertEqual(metadata["version"], package["version"])
            self.assertEqual(
                metadata["requires-dist"],
                [
                    dependency["name"]
                    + (f"; {dependency['marker']}" if "marker" in dependency else "")
                    for dependency in package.get("dependencies", [])
                ],
            )
        locked_root = next(
            package for package in lock["package"] if package["name"] == "megatron-core"
        )
        self.assertEqual(
            {
                dependency["name"]
                for dependency in locked_root["optional-dependencies"]["bridge-training"]
            },
            {re.split(r"[<>=;]", requirement)[0] for requirement in runtime},
        )
        self.assertIn(
            "megatron.bridge", root_project["tool"]["setuptools"]["packages"]["find"]["include"]
        )


if __name__ == "__main__":
    unittest.main()
