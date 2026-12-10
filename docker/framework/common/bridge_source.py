# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the installed conversion package belongs to the selected MLM checkout."""

import argparse
import importlib
import importlib.metadata as metadata
import importlib.util
import inspect
import io
import json
import logging
import marshal
import os
import re
import subprocess
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from types import CodeType
from urllib.parse import unquote, urlsplit

LOGGER = logging.getLogger(__name__)
PROVIDER = "NVIDIA/Megatron-LM"


def git(root: Path, *args: str) -> str:
    """Read local repository state, propagating every Git error."""
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE
    ).strip()


def check_bytecode_cache(cache: Path) -> None:
    """Require a runtime cache to contain exactly its tracked Python source code."""
    try:
        source = Path(importlib.util.source_from_cache(str(cache)))
        data = cache.read_bytes()
        optimization = re.search(r"\.opt-([012])\.pyc$", cache.name)
        level = int(optimization.group(1)) if optimization else 0
        expected = compile(
            source.read_bytes(), str(source), "exec", dont_inherit=True, optimize=level
        )
        if data[:4] == importlib.util.MAGIC_NUMBER:
            stream = io.BytesIO(data[16:])
            observed = marshal.load(stream)
            # Marshal v2 preserves all code fields without interpreter-local
            # string interning and reference-sharing flags from newer formats.
            if (
                isinstance(observed, CodeType)
                and not stream.read(1)
                and marshal.dumps(observed, 2) == marshal.dumps(expected, 2)
            ):
                return
    except (OSError, EOFError, ValueError, TypeError) as error:
        raise ValueError(f"Invalid conversion bytecode cache: {cache}") from error
    raise ValueError(f"Conversion bytecode does not match source: {cache}")


def check_import_sources(root: Path, relative: str) -> None:
    """Reject ignored import providers, allowing only verified generated outputs."""
    tracked = set(git(root, "ls-files", "-z", "--", relative).split("\0"))
    untracked = git(root, "ls-files", "--others", "-z", "--", relative).split("\0")
    for name in filter(None, untracked):
        source = root / name
        if source.is_symlink() and source.is_dir():
            raise ValueError(f"Untracked import provider: {source}")
        if not source.name.endswith((".py", ".pyc", *EXTENSION_SUFFIXES)):
            continue
        if source.suffix == ".pyc" and "__pycache__" in source.parts:
            original = Path(importlib.util.source_from_cache(str(source)))
            if str(original.relative_to(root)) in tracked:
                check_bytecode_cache(source)
                continue
        # setup.py and datasets/Makefile build this extension in the source tree.
        if (
            name in {f"megatron/core/datasets/helpers_cpp{suffix}" for suffix in EXTENSION_SUFFIXES}
            and "megatron/core/datasets/helpers.cpp" in tracked
        ):
            continue
        raise ValueError(f"Untracked import provider: {source}")


def checked_revision(root: Path, expected: str, *, bridge: bool = False) -> str:
    """Reject an incorrect, dirty or sparse source tree before importing it."""
    if not re.fullmatch(r"[0-9a-f]{40}", expected):
        raise ValueError(f"A full resolved SHA is required for {root}: {expected!r}")
    observed = git(root, "rev-parse", "HEAD")
    if observed != expected:
        raise ValueError(f"Revision mismatch for {root}: expected={expected}, observed={observed}")
    if git(root, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"Tracked source is dirty: {root}")
    if bridge:
        inputs = (
            "megatron/bridge/__init__.py",
            "pyproject.toml",
            "uv.lock",
            "setup.py",
            "examples/bridge/conversion/run_conversion.py",
            "examples/bridge/conversion/arguments.py",
            "examples/bridge/conversion/cpu_backend.py",
            "examples/bridge/conversion/gpu_backend.py",
            "examples/bridge/conversion/utils.py",
        )
        for name in inputs:
            if not (root / name).is_file():
                raise ValueError(f"Missing source input: {root / name}")
            git(root, "ls-files", "--error-unmatch", "--", name)
        paths = ("megatron", "setup.py", "pyproject.toml", "uv.lock", "examples/bridge/conversion")
        if any(
            line.startswith("S ") for line in git(root, "ls-files", "-t", "--", *paths).splitlines()
        ):
            raise ValueError(f"Sparse source exclusions are not supported: {root}")
        if git(root, "ls-files", "--others", "--exclude-standard", "--", "megatron"):
            raise ValueError(f"Untracked package source: {root}")
        check_import_sources(root, "megatron")
        # Ignored Python and extension modules also participate in sibling imports.
        for source in (root / "examples/bridge/conversion").rglob("*"):
            if source.is_symlink() and source.is_dir():
                git(root, "ls-files", "--error-unmatch", "--", str(source.relative_to(root)))
            if not source.is_file():
                continue
            if source.suffix == ".pyc" and "__pycache__" in source.relative_to(root).parts:
                original = Path(importlib.util.source_from_cache(str(source)))
                git(root, "ls-files", "--error-unmatch", "--", str(original.relative_to(root)))
                check_bytecode_cache(source)
                continue
            if source.name.endswith((".py", ".pyc", *EXTENSION_SUFFIXES)):
                name = str(source.relative_to(root))
                git(root, "ls-files", "--error-unmatch", "--", name)
    return observed


def normalized(name: str) -> str:
    """Normalize a distribution name using Python packaging conventions."""
    return re.sub(r"[-_.]+", "-", name).lower()


def reject_standalone() -> None:
    """Reject inherited standalone package metadata before any dependency sync."""
    for dist in metadata.distributions():
        if normalized(dist.metadata.get("Name", "")) == "megatron-bridge":
            raise ValueError("Standalone megatron-bridge distribution is installed")


def check_distributions(root: Path) -> dict:
    """Require one editable megatron-core distribution and no other Bridge provider."""
    core = []
    for dist in metadata.distributions():
        name = normalized(dist.metadata.get("Name", ""))
        if name == "megatron-bridge":
            raise ValueError("Standalone megatron-bridge distribution is installed")
        if name == "megatron-core":
            core.append(dist)
        elif any(
            str(path).replace("\\", "/").startswith("megatron/bridge/") for path in dist.files or ()
        ):
            raise ValueError(f"Competing Bridge distribution: {name}")
    if len(core) != 1:
        raise ValueError(f"Expected one megatron-core distribution, found {len(core)}")
    direct = json.loads(core[0].read_text("direct_url.json") or "{}")
    url = urlsplit(direct.get("url", ""))
    if (
        url.scheme != "file"
        or url.netloc not in ("", "localhost")
        or Path(unquote(url.path)).resolve() != root
        or direct.get("dir_info", {}).get("editable") is not True
    ):
        raise ValueError(f"megatron-core is not editable from {root}: {direct}")
    return {"name": "megatron-core", "version": core[0].version, "direct_url": direct}


def require_origin(path: str, expected: Path) -> str:
    """Reject a module imported outside the selected source subtree."""
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(expected) or not resolved.is_file():
        raise ValueError(f"Package import escaped {expected}: {resolved}")
    return str(resolved)


def verify(root: Path, mcore_sha: str, requested_ref: str, scripts: Path, mbridge_sha: str) -> dict:
    """Observe revision, distribution and real import provenance in this interpreter."""
    root, scripts = root.resolve(), scripts.resolve()
    if not requested_ref:
        raise ValueError("The requested MCore ref must be recorded")
    observed = checked_revision(root, mcore_sha, bridge=True)
    scripts_revision = checked_revision(scripts, mbridge_sha)
    distribution = check_distributions(root)
    package_paths = {
        "bridge": root / "megatron/bridge",
        "core": root / "megatron/core",
        "training": root / "megatron/training",
    }
    # Bridge imports Core and training as well. Reject their ordinary shadowing
    # paths before imports, then check actual providers including editable ones.
    for entry in sys.path:
        for name, expected in package_paths.items():
            candidate = (Path(entry or os.getcwd()) / "megatron" / name).resolve()
            if candidate.is_dir() and candidate != expected:
                raise ValueError(f"Competing {name.title()} source on sys.path: {candidate}")
    module = importlib.import_module("megatron.bridge")
    package_files = {}
    for name, expected in package_paths.items():
        package = module if name == "bridge" else importlib.import_module(f"megatron.{name}")
        namespace_paths = {Path(path).resolve() for path in package.__path__}
        if namespace_paths != {expected}:
            raise ValueError(f"Competing {name.title()} namespace paths: {namespace_paths}")
        package_files[name] = require_origin(package.__file__, expected)
        git(
            root,
            "ls-files",
            "--error-unmatch",
            "--",
            str(Path(package_files[name]).relative_to(root)),
        )
    bridge_root = package_paths["bridge"]
    module_file = package_files["bridge"]
    auto_bridge_file = require_origin(inspect.getfile(module.AutoBridge), bridge_root)
    git(root, "ls-files", "--error-unmatch", "--", str(Path(auto_bridge_file).relative_to(root)))
    # Imports may execute arbitrary initialization; verify the source again.
    checked_revision(root, mcore_sha, bridge=True)
    return {
        "schema_version": 1,
        "mcore": {
            "requested_ref": requested_ref,
            "resolved_sha": mcore_sha,
            "observed_sha": observed,
            "path": str(root),
            "package_files": package_files,
        },
        "bridge": {
            "repository": PROVIDER,
            "path": str(bridge_root),
            "module_file": module_file,
            "auto_bridge_file": auto_bridge_file,
            "distribution": distribution,
        },
        "scripts_checkout": {
            "repository": "NVIDIA-NeMo/Megatron-Bridge",
            "resolved_sha": scripts_revision,
            "path": str(scripts),
            "installed": False,
        },
        "python": sys.executable,
    }


def main() -> None:
    """Write a fresh observed report; never reuse an image's report as run evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcore-root", type=Path, default=Path("/opt/Megatron-LM"))
    parser.add_argument("--mcore-sha", default=os.environ.get("MCORE_SHA", ""))
    parser.add_argument("--mcore-ref", default=os.environ.get("MCORE_REF", ""))
    parser.add_argument("--scripts-root", type=Path, default=Path("/opt/Megatron-Bridge"))
    parser.add_argument("--mbridge-sha", default=os.environ.get("MBRIDGE_SHA", ""))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify(
        args.mcore_root, args.mcore_sha, args.mcore_ref, args.scripts_root, args.mbridge_sha
    )
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        main()
    except (ValueError, OSError, ImportError, subprocess.CalledProcessError) as error:
        LOGGER.error("Bridge source verification failed: %s", error)
        sys.exit(1)
