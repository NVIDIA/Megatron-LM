# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of the final Framework manifest, without installing packages."""

import re
import tomllib
import unittest
from pathlib import Path

FRAMEWORK = Path(__file__).resolve().parents[1]
REMOVED_PACKAGES = {"nemo-export-deploy", "nemo-evaluator", "nvidia-lm-eval", "nvidia-pytriton"}


def dependency_name(requirement):
    """Extract a normalized distribution name from a manifest requirement."""
    name = re.split(r"[\[<>=!~;@\s]", requirement, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


class FrameworkDependencyTests(unittest.TestCase):
    """Protect package removal and the installed local MLM Bridge provider."""

    def setUp(self):
        with (FRAMEWORK / "common/fw_pyproject.toml").open("rb") as stream:
            self.manifest = tomllib.load(stream)
        self.project = self.manifest["project"]
        self.uv = self.manifest["tool"]["uv"]
        self.dependencies = self.project["dependencies"]
        self.overrides = self.uv["override-dependencies"]
        self.sources = self.uv["sources"]

    def test_removed_package_closure(self):
        """Removed products cannot return through dependencies, groups or overrides."""
        sections = {
            "project": self.dependencies,
            "constraints": self.uv["constraint-dependencies"],
            "overrides": self.overrides,
            **self.project.get("optional-dependencies", {}),
            **self.manifest.get("dependency-groups", {}),
        }
        for section, requirements in sections.items():
            with self.subTest(section=section):
                names = {dependency_name(item) for item in requirements if isinstance(item, str)}
                self.assertFalse(names & REMOVED_PACKAGES)
        self.assertFalse(set(self.sources) & REMOVED_PACKAGES)

    def test_removed_sources_have_no_local_paths(self):
        """Resolution must not depend on absent Export-Deploy or Evaluator checkouts."""
        for name, source in self.sources.items():
            with self.subTest(package=name):
                self.assertNotIn("/opt/Export-Deploy", str(source))
                self.assertNotIn("/opt/Evaluator", str(source))
        for requirement in self.overrides:
            with self.subTest(requirement=requirement):
                self.assertNotIn("/opt/Export-Deploy", requirement)
                self.assertNotIn("/opt/Evaluator", requirement)

    def test_local_mlm_bridge_remains_required(self):
        """Final assembly resolves Bridge extras from the selected editable MLM tree."""
        self.assertEqual(
            [item for item in self.dependencies if dependency_name(item) == "megatron-core"],
            ["megatron-core[bridge]"],
        )
        self.assertEqual(
            self.sources["megatron-core"], {"path": "/opt/Megatron-LM", "editable": True}
        )
        self.assertFalse(any(dependency_name(item) == "megatron-core" for item in self.overrides))

    def test_standalone_bridge_stays_disabled(self):
        """The scripts checkout must never become a competing installed provider."""
        self.assertNotIn("megatron-bridge", {dependency_name(item) for item in self.dependencies})
        self.assertNotIn("megatron-bridge", self.sources)
        self.assertEqual(
            [item for item in self.overrides if dependency_name(item) == "megatron-bridge"],
            ["megatron-bridge; sys_platform == 'never'"],
        )

    def test_local_run_remains_installable(self):
        """Removing the products must not disable the surviving local Run dependency."""
        self.assertIn("nemo-run", self.dependencies)
        self.assertEqual(self.sources["nemo-run"], {"path": "/opt/Run", "editable": True})
        self.assertEqual(
            [item for item in self.overrides if dependency_name(item) == "nemo-run"],
            ["nemo-run @ /opt/Run"],
        )

    def test_selected_runtime_versions_are_not_replaced(self):
        """Keep MLM's protobuf, tokenizer, logging and configuration versions together."""
        for name in ("protobuf", "sentencepiece", "wandb", "omegaconf"):
            with self.subTest(package=name):
                self.assertEqual(
                    [item for item in self.overrides if dependency_name(item) == name],
                    [f"{name}; sys_platform == 'never'"],
                )
                self.assertNotIn(name, {dependency_name(item) for item in self.dependencies})

    def test_final_sync_preserves_the_validated_numba_runtime(self):
        """Final assembly cannot separate the selected NumPy from its Numba pair."""
        for name in ("numpy", "numba", "llvmlite"):
            with self.subTest(package=name):
                self.assertEqual(
                    [item for item in self.overrides if dependency_name(item) == name],
                    [f"{name}; sys_platform == 'never'"],
                )

    def test_validated_runtime_deferrals_survive(self):
        """Final sync must leave the validated GPU and telemetry runtime untouched."""
        protected = {
            "transformer-engine",
            "transformers",
            "levenshtein",
            "pytest-coverage",
            "future",
            "opentelemetry-api",
            "opentelemetry-exporter-otlp-proto-common",
            "opentelemetry-proto",
            "opentelemetry-sdk",
            "opentelemetry-semantic-conventions",
            "torch",
            "torchvision",
            "triton",
            "lightning",
            "pytorch-lightning",
            "nvidia-cublas-cu12",
            "nvidia-cuda-cupti-cu12",
            "nvidia-cuda-nvrtc-cu12",
            "nvidia-cuda-runtime-cu12",
            "nvidia-cudnn-cu12",
            "nvidia-cufft-cu12",
            "nvidia-cufile-cu12",
            "nvidia-curand-cu12",
            "nvidia-cusolver-cu12",
            "nvidia-cusparse-cu12",
            "nvidia-cusparselt-cu12",
            "nvidia-nccl-cu12",
            "tensorrt-llm",
            "tensorrt",
            "tensorrt-cu12-libs",
            "vllm",
            "bitsandbytes",
            "nvidia-resiliency-ext",
            "nvidia-modelopt",
            "opencv-python",
            "decord",
            "av",
            "opencv-python-headless",
        }
        for name in protected:
            with self.subTest(package=name):
                self.assertEqual(
                    [item for item in self.overrides if dependency_name(item) == name],
                    [f"{name}; sys_platform == 'never'"],
                )
        self.assertIn("nvidia-cutlass-dsl[cu13]; sys_platform == 'never'", self.overrides)
        self.assertEqual(self.sources["lightning"], {"path": "stubs/lightning"})

    def test_surviving_compatibility_and_security_bounds(self):
        """Unrelated compatibility pins and the upstream filelock fix remain effective."""
        for requirement in (
            "leptonai==0.27.3",
            "anyio>=4.14.2",
            "datasets==4.8.5",
            "pyarrow>=21.0.0,<26",
            "fsspec[http]>=2026.6.0",
            "filelock>=4.2.1",
            "flashinfer-python==0.7.6",
            "nvidia-cudnn-frontend==1.33.0",
            "apache-tvm-ffi==0.1.11",
        ):
            with self.subTest(requirement=requirement):
                self.assertIn(requirement, self.overrides)
        self.assertIn("langchain>=1.3.7,<2", self.dependencies)
        self.assertIn("langchain-core>=1.4.7,<2", self.dependencies)
        self.assertEqual(self.uv["prerelease"], "allow")
        self.assertEqual(self.manifest["dependency-groups"]["test"], ["coverage>=7.8.1"])


if __name__ == "__main__":
    unittest.main()
