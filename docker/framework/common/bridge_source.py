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
from collections import Counter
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


MAX_CONSTANT_MATCH_STEPS = 1_000_000
# Retained reference fields and the cached public bytecode bytes. Local-name tuples
# and co_lnotab are derived views, not independent serialized reference edges.
CODE_REFERENCE_FIELDS = ("co_consts", "co_names", "co_code", "co_linetable", "co_exceptiontable")


def same_constant_graph(expected: CodeType, observed: CodeType) -> bool:
    """Compare code values and non-string sharing with bounded, iterative search."""
    if marshal.dumps(expected, 2) != marshal.dumps(observed, 2):
        return False
    unordered = object()
    keys = {}
    allowed = (
        CodeType,
        tuple,
        frozenset,
        bytes,
        int,
        float,
        complex,
        bool,
        type(None),
        type(Ellipsis),
    )

    def value_key(value):
        identity = id(value)
        if identity not in keys:
            keys[identity] = (type(value), marshal.dumps(value, 2))
        return keys[identity]

    def references(root):
        counts, values, pending = Counter(), {}, [root]
        while pending:
            value = pending.pop()
            if isinstance(value, str):
                continue
            if type(value) not in allowed:
                raise ValueError("Unsupported conversion bytecode constant")
            identity = id(value)
            counts[identity] += 1
            if identity in values:
                continue
            values[identity] = value
            if isinstance(value, CodeType):
                pending.extend(getattr(value, field) for field in CODE_REFERENCE_FIELDS)
            elif isinstance(value, (tuple, frozenset)):
                pending.extend(value)
        profile = Counter((value_key(value), counts[key]) for key, value in values.items())
        return counts, profile

    expected_counts, expected_profile = references(expected)
    observed_counts, observed_profile = references(observed)
    if expected_profile != observed_profile:
        return False
    forward, reverse, trail, branches = {}, {}, [], []
    pending = ((expected, observed), None)
    steps = 0

    def spend_step():
        nonlocal steps
        steps += 1
        if steps > MAX_CONSTANT_MATCH_STEPS:
            raise ValueError("Conversion bytecode constant matching exceeded its work limit")

    def compatible(first, second):
        spend_step()
        if type(first) is not type(second) or value_key(first) != value_key(second):
            return False
        if isinstance(first, str):
            return True
        first_id, second_id = id(first), id(second)
        return (
            expected_counts[first_id] == observed_counts[second_id]
            and forward.get(first_id, second_id) == second_id
            and reverse.get(second_id, first_id) == first_id
        )

    def rollback(checkpoint):
        while len(trail) > checkpoint:
            candidates, index, value = trail.pop()
            if candidates is None:
                del forward[index], reverse[value]
            elif index == len(candidates):
                candidates.append(value)
            else:
                candidates.append(candidates[index])
                candidates[index] = value

    def backtrack():
        nonlocal pending
        while branches:
            continuation, members, offset, candidates, choices, checkpoint = branches[-1]
            rollback(checkpoint)
            first = members[offset]
            for index in choices:
                second = candidates[index]
                if compatible(first, second):
                    # Swap removal and its inverse keep every branch's storage constant.
                    candidates[index] = candidates[-1]
                    candidates.pop()
                    trail.append((candidates, index, second))
                    pending = (
                        (first, second),
                        ((unordered, members, offset + 1, candidates), continuation),
                    )
                    return True
            branches.pop()
        return False

    def member_groups(values, counts):
        groups = {}
        for value in values:
            key = (value_key(value), counts[id(value)])
            groups.setdefault(key, []).append(value)
        return groups

    while pending:
        task, pending = pending
        spend_step()
        if task[0] is unordered:
            _, members, offset, candidates = task
            if len(candidates) == 1:
                pending = ((members[offset], candidates[0]), pending)
            elif candidates:
                # Members and candidates are shared; rollback restores the candidate pool.
                branches.append(
                    (pending, members, offset, candidates, iter(range(len(candidates))), len(trail))
                )
                if not backtrack():
                    return False
            continue
        first, second = task
        if not compatible(first, second):
            if not backtrack():
                return False
            continue
        if isinstance(first, str) or id(first) in forward:
            continue
        first_id, second_id = id(first), id(second)
        forward[first_id], reverse[second_id] = second_id, first_id
        trail.append((None, first_id, second_id))
        if isinstance(first, CodeType):
            for field in reversed(CODE_REFERENCE_FIELDS):
                pending = ((getattr(first, field), getattr(second, field)), pending)
        elif isinstance(first, tuple):
            for pair in reversed(list(zip(first, second))):
                pending = (pair, pending)
        elif isinstance(first, frozenset):
            expected_groups = member_groups(first, expected_counts)
            observed_groups = member_groups(second, observed_counts)
            if expected_groups.keys() != observed_groups.keys() or any(
                len(members) != len(observed_groups[key])
                for key, members in expected_groups.items()
            ):
                if not backtrack():
                    return False
                continue
            for key, members in expected_groups.items():
                pending = ((unordered, members, 0, observed_groups[key]), pending)
    return True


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
            # Compare every code field while ignoring string interning only.
            # Non-string sharing can affect execution, notably NaN set membership.
            if (
                isinstance(observed, CodeType)
                and not stream.read(1)
                and same_constant_graph(expected, observed)
            ):
                return
    except (OSError, EOFError, ValueError, TypeError, RecursionError) as error:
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
