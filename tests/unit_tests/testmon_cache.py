# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Versioned, read-only validation of trusted unit Testmon baseline generations."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path

SCHEMA = 1
TESTMON_VERSION = "2.2.0"
PHASES = ("prod", "experimental")
UNIT_TEST_ROOTS = ("tests/unit_tests", "examples/multimodal_dev/tests")
PLATFORMS = {
    "dgx_h100": {"cloud": "aws-h100", "recipe": "tests/test_utils/recipes/h100/unit-tests.yaml"},
    "dgx_gb200": {"cloud": "gb-gpu", "recipe": "tests/test_utils/recipes/gb200/unit-tests.yaml"},
}
# PR target branch -> how its trusted producer publishes baselines. PR pushes can
# read Actions caches only from their own branch and the default branch, so main
# saves caches while dev's producer runs (at most one push a day) upload artifacts.
BASELINE_BRANCHES = {"main": "cache", "dev": "artifact"}
TRACKED_ENVIRONMENT_PACKAGES = frozenset(
    {"numpy", "pytest", "torch", "transformer-engine", "triton"}
)
TRACKED_ENVIRONMENT_PACKAGE_PREFIXES = ("transformer-engine-",)
COMPATIBILITY_FILES: set[str] = {"tests/test_utils/python_scripts/download_unit_tests_dataset.py"}
SHARD_COMPATIBILITY_FILES: set[str] = {"tests/unit_tests/shard_selection.py"}
COMPATIBILITY_GLOBS: tuple[str, ...] = ()
DATABASE_TABLES = {
    "metadata",
    "environment",
    "test_execution",
    "file_fp",
    "test_execution_file_fp",
    "suite_execution_file_fsha",
}


def _normalized_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def is_tracked_package(name: str) -> bool:
    """Return whether Testmon tracks this distribution as an environment dependency."""
    name = _normalized_name(name)
    return name in TRACKED_ENVIRONMENT_PACKAGES or name.startswith(
        TRACKED_ENVIRONMENT_PACKAGE_PREFIXES
    )


def runtime_identity() -> dict:
    """Describe the exact interpreter and tracked packages inside the test container."""
    packages = sorted(
        [_normalized_name(name), distribution.version]
        for distribution in distributions()
        if (name := distribution.metadata["Name"]) and is_tracked_package(name)
    )
    try:
        testmon_version = version("pytest-testmon")
    except PackageNotFoundError as error:
        raise ValueError("pytest-testmon is not installed") from error
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "testmon": testmon_version,
        "packages": packages,
    }


def _read_json(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return data


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bucket_conftests(root: Path, bucket: str) -> set[Path]:
    """Select ancestor conftests and descendants of a bucket's collection directory."""
    bucket_path = Path(bucket)
    directory = root / bucket_path
    recursive = directory.is_dir()
    for index, part in enumerate(bucket_path.parts):
        if any(character in part for character in "*?["):
            # Conservatively include descendants below the glob's literal prefix,
            # even when marker or ignore filters exclude tests during collection.
            directory = root.joinpath(*bucket_path.parts[:index])
            recursive = True
            break
    else:
        if not recursive:
            directory = directory.parent

    return {
        path
        for test_root in UNIT_TEST_ROOTS
        for path in (root / test_root).rglob("conftest.py")
        if path.is_file()
        and (
            directory.is_relative_to(path.parent) or (recursive and path.is_relative_to(directory))
        )
    }


def cache_identity(
    root: Path,
    bucket: str,
    recipe_platform: str,
    image_id: str = "unknown",
    target_branch: str = "main",
    shard: str = "",
) -> dict:
    """Separate cache lookup from compatibility checks and diagnostic image identity.

    A bucket shard ("<k>/<N>", from a recipe bucket with ``shards: N``) records and selects only
    its own tests, so each shard has its own cache key and compatibility contract, which also
    covers shard_selection.py: a change to the shard assignment invalidates the shard's
    baseline. The key hashes the bucket and shard joined by a newline, which no bucket
    contains, so it never matches an unsharded bucket's key; unsharded buckets keep their
    existing keys and contracts.

    Args:
        root: Repository root of the checkout under test.
        bucket: Recipe bucket (``test_case``), a path under tests/unit_tests/.
        recipe_platform: Recipe platform, a key of PLATFORMS (e.g. ``dgx_h100``).
        image_id: Container image id, recorded for diagnostics only.
        shard: Bucket shard ``"<k>/<N>"``, or an empty string for an unsharded bucket.

    Returns:
        ``{"compatibility": contract, "image_id": image_id, "cache_prefix": prefix}``, where
        the contract must match a restored baseline's manifest and the prefix keys its cache.

    Raises:
        ValueError: If the platform, bucket or shard is invalid.
    """
    if recipe_platform not in PLATFORMS:
        raise ValueError(f"unsupported Testmon platform: {recipe_platform}")
    if target_branch not in BASELINE_BRANCHES:
        raise ValueError(f"unsupported Testmon baseline branch: {target_branch!r}")
    if (
        not any(bucket.startswith(test_root + "/") for test_root in UNIT_TEST_ROOTS)
        or ".." in Path(bucket).parts
        or any(character in bucket for character in "\n\r")
    ):
        raise ValueError("invalid unit-test bucket")
    match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", shard)
    if shard and (match is None or int(match[1]) > int(match[2])):
        raise ValueError(f"invalid unit-test bucket shard: {shard}")
    paths = {root / path for path in COMPATIBILITY_FILES}
    if bucket == "tests/unit_tests/inference/**/*.py":
        # This bucket depends on the runner's profiles and the selector's
        # accumulation of those profiles into a complete baseline.
        paths.update(
            root / path
            for path in ("tests/unit_tests/run_ci_test.sh", "tests/unit_tests/testmon_selector.py")
        )
    paths.update(
        path for pattern in COMPATIBILITY_GLOBS for path in root.glob(pattern) if path.is_file()
    )
    paths.update(_bucket_conftests(root, bucket))
    if shard:
        paths.update(root / path for path in SHARD_COMPATIBILITY_FILES)
    inputs = {str(path.relative_to(root)): _digest(path) for path in sorted(paths)}
    contract = {
        "schema": SCHEMA,
        "testmon": TESTMON_VERSION,
        "platform": recipe_platform,
        "bucket": bucket,
        "environment": "dev",
        "tag": "latest",
        "inputs": inputs,
    }
    if shard:
        contract["shard"] = shard
    cache_name = f"{bucket}\n{shard}" if shard else bucket
    bucket_hash = hashlib.sha256(cache_name.encode()).hexdigest()[:16]
    # The branch-specific prefix and manifest source keep each branch's
    # generations apart even when their compatibility contracts match.
    return {
        "compatibility": contract,
        "image_id": image_id,
        "target_branch": target_branch,
        "cache_prefix": f"unit-testmon-v{SCHEMA}-{target_branch}-{recipe_platform}-{bucket_hash}-",
    }


def _source_ref(identity: dict) -> str:
    target_branch = identity.get("target_branch")
    if target_branch not in BASELINE_BRANCHES:
        raise ValueError(f"unsupported Testmon baseline branch: {target_branch!r}")
    return f"refs/heads/{target_branch}"


def _database(cache_dir: Path, phase: str) -> Path:
    if phase not in PHASES:
        raise ValueError(f"unsupported Testmon phase: {phase}")
    return cache_dir / phase / ".testmondata"


def _validate_database(database: Path) -> None:
    # Immutable read-only connections cannot create journals or repair a restored database.
    wal = database.with_name(database.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"uncheckpointed Testmon database: {database}")
    try:
        with closing(
            sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as connection:
            if connection.execute("PRAGMA user_version").fetchone() != (14,):
                raise ValueError(f"unsupported Testmon database schema: {database}")
            if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError(f"corrupt Testmon database: {database}")
            tables = {
                row[0]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if not DATABASE_TABLES <= tables:
                raise ValueError(f"incomplete Testmon database schema: {database}")
    except sqlite3.Error as error:
        raise ValueError(f"invalid Testmon database {database}: {error}") from error


def record_phase(cache_dir: Path, phase: str) -> None:
    """Checkpoint and mark a successfully completed rank-zero baseline phase."""
    database = _database(cache_dir, phase)
    if not database.is_file():
        raise ValueError(f"missing Testmon database: {database}")
    try:
        with closing(sqlite3.connect(database)) as connection:
            if connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] != 0:
                raise ValueError(f"unable to checkpoint Testmon database: {database}")
    except sqlite3.Error as error:
        raise ValueError(f"unable to checkpoint Testmon database {database}: {error}") from error
    _validate_database(database)
    identity = runtime_identity()
    if identity["testmon"] != TESTMON_VERSION:
        raise ValueError("unexpected pytest-testmon version")
    _write_json(
        database.parent / "metadata.json",
        {
            "schema": SCHEMA,
            "phase": phase,
            "complete": True,
            "runtime": identity,
            "database_sha256": _digest(database),
        },
    )


def validate_phase(cache_dir: Path, phase: str, *, check_runtime: bool = True) -> None:
    """Validate a restored phase without changing its database or metadata."""
    database = _database(cache_dir, phase)
    metadata = _read_json(database.parent / "metadata.json")
    if (
        metadata.get("schema") != SCHEMA
        or metadata.get("phase") != phase
        or metadata.get("complete") is not True
    ):
        raise ValueError(f"incomplete Testmon phase: {phase}")
    runtime = metadata.get("runtime")
    if not isinstance(runtime, dict) or runtime.get("testmon") != TESTMON_VERSION:
        raise ValueError(f"invalid Testmon runtime metadata: {phase}")
    if check_runtime and runtime != runtime_identity():
        raise ValueError(f"Testmon runtime environment changed: {phase}")
    _validate_database(database)
    if metadata.get("database_sha256") != _digest(database):
        raise ValueError(f"Testmon database checksum changed: {phase}")


def finalize(cache_dir: Path, identity: dict, source_sha: str, generation: str) -> dict:
    """Write the generation manifest only after both baseline phases succeeded."""
    if not re.fullmatch(r"[0-9a-f]{40}", source_sha) or not re.fullmatch(
        r"[0-9]+-[0-9]+", generation
    ):
        raise ValueError("invalid baseline source or generation")
    source_ref = _source_ref(identity)
    for phase in PHASES:
        validate_phase(cache_dir, phase, check_runtime=False)
    manifest = {
        "schema": SCHEMA,
        "source_ref": source_ref,
        "source_sha": source_sha,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "generation": generation,
        "identity": identity["compatibility"],
        "image_id": identity["image_id"],
    }
    _write_json(cache_dir / "manifest.json", manifest)
    return manifest


def validate_cache(
    cache_dir: Path, identity: dict, matched_key: str, source_sha: str | None = None
) -> dict:
    """Require a compatible completed generation of the identity's branch and lookup key.

    Artifact consumers also pass the producer run's commit as ``source_sha``.
    """
    source_ref = _source_ref(identity)
    manifest = _read_json(cache_dir / "manifest.json")
    generation = manifest.get("generation", "")
    if not isinstance(generation, str) or not re.fullmatch(r"[0-9]+-[0-9]+", generation):
        raise ValueError("invalid Testmon cache generation")
    if matched_key != identity["cache_prefix"] + generation:
        raise ValueError("restored Testmon key does not match its generation")
    if manifest.get("schema") != SCHEMA or manifest.get("identity") != identity["compatibility"]:
        raise ValueError("Testmon cache compatibility changed")
    if manifest.get("source_ref") != source_ref or not re.fullmatch(
        r"[0-9a-f]{40}", str(manifest.get("source_sha", ""))
    ):
        raise ValueError("invalid Testmon baseline source")
    if source_sha is not None and manifest["source_sha"] != source_sha:
        raise ValueError("Testmon baseline does not come from the expected producer commit")
    if not isinstance(manifest.get("created_at"), str):
        raise ValueError("missing Testmon baseline creation time")
    created_at = datetime.fromisoformat(manifest["created_at"])
    if created_at.tzinfo is None:
        raise ValueError("Testmon baseline creation time must include a timezone")
    for phase in PHASES:
        validate_phase(cache_dir, phase, check_runtime=False)
    return manifest


def main(argv: list[str] | None = None) -> int:
    """Expose cache identity and validation to the host without Python dependencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("platforms", help="Print the Testmon platform definitions as JSON")
    identity_parser = subparsers.add_parser("identity")
    identity_parser.add_argument("--root", type=Path, default=Path("."))
    identity_parser.add_argument("--bucket", required=True)
    identity_parser.add_argument("--shard", default="", help="Bucket shard <k>/<N>, if any")
    identity_parser.add_argument("--platform", required=True)
    identity_parser.add_argument("--image-id", default="unknown")
    identity_parser.add_argument("--target-branch", default="main")
    identity_parser.add_argument("--output", type=Path, required=True)
    for command in ("validate", "finalize"):
        child = subparsers.add_parser(command)
        child.add_argument("--cache-dir", type=Path, required=True)
        child.add_argument("--identity", type=Path, required=True)
        if command == "validate":
            child.add_argument("--matched-key", required=True)
            child.add_argument("--source-sha")
        else:
            child.add_argument("--source-sha", required=True)
            child.add_argument("--generation", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "platforms":
            print(json.dumps(PLATFORMS))
        elif args.command == "identity":
            identity = cache_identity(
                args.root,
                args.bucket,
                args.platform,
                args.image_id,
                args.target_branch,
                shard=args.shard,
            )
            _write_json(args.output, identity)
            print(f"cache_prefix={identity['cache_prefix']}")
            print(f"baseline_transport={BASELINE_BRANCHES[args.target_branch]}")
        elif args.command == "finalize":
            finalize(args.cache_dir, _read_json(args.identity), args.source_sha, args.generation)
        else:
            identity = _read_json(args.identity)
            manifest = validate_cache(args.cache_dir, identity, args.matched_key, args.source_sha)
            created_at = datetime.fromisoformat(manifest["created_at"])
            age_hours = (datetime.now(timezone.utc) - created_at).total_seconds() / 3600
            print(
                f"Baseline source: {manifest['source_sha']} on {manifest['source_ref']} "
                f"(created {manifest['created_at']}; age {age_hours:.1f} hours)"
            )
            print(
                f"Baseline image: {manifest.get('image_id', 'unknown')}; "
                f"current image: {identity['image_id']}"
            )
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"Testmon cache: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
