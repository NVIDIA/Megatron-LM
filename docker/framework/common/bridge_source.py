# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the installed conversion package belongs to the selected MLM checkout."""

import argparse
import importlib
import importlib.metadata as metadata
import inspect
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

LOGGER = logging.getLogger(__name__)
PROVIDER = "NVIDIA/Megatron-LM"


def git(root: Path, *args: str) -> str:
    """Read local repository state, propagating every Git error."""
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE
    ).strip()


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
        # The worker imports sibling Python modules from this directory. Check
        # ignored files too, since an ignored helper still participates in imports.
        for source in (root / "examples/bridge/conversion").rglob("*.py"):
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
        raise ValueError(f"Bridge import escaped {expected}: {resolved}")
    return str(resolved)


def verify(root: Path, mcore_sha: str, requested_ref: str, scripts: Path, mbridge_sha: str) -> dict:
    """Observe revision, distribution and real import provenance in this interpreter."""
    root, scripts = root.resolve(), scripts.resolve()
    if not requested_ref:
        raise ValueError("The requested MCore ref must be recorded")
    observed = checked_revision(root, mcore_sha, bridge=True)
    scripts_revision = checked_revision(scripts, mbridge_sha)
    distribution = check_distributions(root)
    bridge_root = root / "megatron/bridge"
    # Check ordinary paths before importing. Editable providers are also checked
    # through distribution records and the namespace paths after import.
    for entry in sys.path:
        candidate = (Path(entry or os.getcwd()) / "megatron/bridge").resolve()
        if candidate.is_dir() and candidate != bridge_root:
            raise ValueError(f"Competing Bridge source on sys.path: {candidate}")
    module = importlib.import_module("megatron.bridge")
    namespace_paths = {Path(path).resolve() for path in module.__path__}
    if namespace_paths != {bridge_root}:
        raise ValueError(f"Competing Bridge namespace paths: {namespace_paths}")
    module_file = require_origin(module.__file__, bridge_root)
    git(root, "ls-files", "--error-unmatch", "--", str(Path(module_file).relative_to(root)))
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
