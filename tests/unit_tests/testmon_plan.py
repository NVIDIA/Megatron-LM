# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Select unit tests on CPU without importing or collecting the test suite."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from testmon_cache import PHASES, PLATFORMS, cache_identity, validate_cache


def _changed_files(directory: Path, source_sha: str) -> list[str]:
    # Configure validates API limits and paths before publishing this artifact.
    metadata = json.loads((directory / "metadata.json").read_text())
    paths = (directory / "changed-files").read_text().splitlines()
    if metadata["tested_sha"] != source_sha or metadata["changed_paths"] != len(paths):
        raise ValueError("PR changed-file artifact is incomplete or belongs to another commit")
    return paths


def _bucket_files(
    root: Path, bucket: str, recipe_platform: str, changed: list[str]
) -> tuple[set[str], list[str]]:
    import yaml
    from find_test_cases import (
        PLATFORM_EXCLUSIONS,
        PLATFORM_MARKERS,
        expand_pattern,
        file_has_marker,
        is_child_of_bucket,
    )
    from testmon_mandatory import load_mappings, mandatory_files, triggered_patterns

    recipe_path = Path(PLATFORMS[recipe_platform]["recipe"])
    try:
        recipe = yaml.safe_load((root / recipe_path).read_text())
        mappings = load_mappings(root / "tests/unit_tests/testmon_mandatory_tests.yaml")
    except yaml.YAMLError as error:
        raise ValueError(f"invalid mandatory-test configuration: {error}") from error
    all_buckets = [case for product in recipe["products"] for case in product["test_case"]]
    # Resolve each explicit file against the checkout, including for mandatory tests.
    rooted_bucket = ",".join(str(root / path) for path in bucket.split(","))
    bucket_files = set(expand_pattern(rooted_bucket))
    ignored = {str(root / path) for path in PLATFORM_EXCLUSIONS.get(recipe_path.parent.name, ())}
    for test_case in all_buckets:
        if test_case != bucket and is_child_of_bucket(test_case, bucket):
            ignored.update(expand_pattern(str(root / test_case)))
    marker = PLATFORM_MARKERS.get(recipe_path.parent.name)
    if marker:
        ignored.update(
            path
            for path in bucket_files
            if Path(path).name.startswith("test_") and not file_has_marker(path, marker)
        )
    _, patterns = triggered_patterns(mappings, changed, recipe_platform)
    tests = {
        str(Path(path).relative_to(root))
        for path in bucket_files - ignored
        if Path(path).name.startswith("test_")
    }
    mandatory = [
        str(Path(path).relative_to(root))
        for path in mandatory_files(
            [str(root / pattern) for pattern in patterns], rooted_bucket, ignored
        )
    ]
    return tests, mandatory


def _select_phase(root: Path, database: Path, test_files: set[str]) -> set[str]:
    from testmon.db import DEPS_ARRAY_TYPE, blob_ints
    from testmon.process_code import blob_to_checksums
    from testmon.testmon_core import SourceTree

    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as connection:
        fingerprints = connection.execute(
            "SELECT fp.id, f.path, f.fsha, fp.checksums, fp.stale "
            "FROM fp JOIN file f ON f.id = fp.file_id"
        ).fetchall()
        tests = connection.execute(
            "SELECT f.path, f.fsha, t.duration, t.failed, t.deps "
            "FROM test t JOIN file f ON f.id = t.file_id"
        ).fetchall()

    # Schema 17 stores each fingerprint once. Its stale flag applies only to the recorded SHA.
    source_tree = SourceTree(str(root))
    valid_fingerprints = set()
    checksums = {}
    for fp_id, filename, recorded_sha, fingerprint, stale in fingerprints:
        module = source_tree.get_file(filename)
        if module is None:
            continue
        if recorded_sha != module.fs_fsha:
            if filename not in checksums:
                checksums[filename] = set(module.method_checksums)
            stale = not checksums[filename] or not checksums[filename].issuperset(
                blob_to_checksums(fingerprint)
            )
        if not stale:
            valid_fingerprints.add(fp_id)

    # Placeholders make a file known, but only executed tests have dependencies to check.
    selected = test_files - {row[0] for row in tests}
    for test_file, recorded_sha, duration, failed, deps in tests:
        if duration is None:
            continue
        module = source_tree.get_file(test_file)
        if (
            failed
            or not deps
            or module is None
            or recorded_sha != module.fs_fsha
            or not valid_fingerprints.issuperset(blob_ints(deps, DEPS_ARRAY_TYPE))
        ):
            selected.add(test_file)
    return selected & test_files


def select(
    root: Path,
    cache_dir: Path,
    bucket: str,
    recipe_platform: str,
    source_sha: str,
    matched_key: str,
    pr_files_dir: Path,
    shard: str = "",
    runner: str = "",
) -> dict:
    """Decide on CPU whether to execute selected files or the full bucket.

    A bucket shard ("<k>/<N>") selects files from its own baseline. Its job runs only the
    shard's tests of those files (shard_selection.py), so the plan names the shard it is for.

    Args:
        root: Repository root of the checkout under test.
        cache_dir: Restored Testmon cache of the bucket (or bucket shard).
        bucket: Recipe bucket (``test_case``).
        recipe_platform: Recipe platform, e.g. ``dgx_h100``.
        source_sha: Commit the plan is for.
        matched_key: Cache key the restore matched, or an empty string on a miss.
        pr_files_dir: Directory with the PR's changed-files list and its metadata.
        shard: Bucket shard ``"<k>/<N>"``, or an empty string for an unsharded bucket.
        runner: ``"cpu"`` for a one-rank CPU bucket, empty for the platform's GPU runner.

    Returns:
        The plan: ``mode`` ``"selected"`` with the selected files per phase, or ``"full"``
        with the reason selection was not possible; it names ``shard`` when one is set.
    """
    plan = {
        "schema": 1,
        "source_sha": source_sha,
        "bucket": bucket,
        "platform": recipe_platform,
        "mode": "full",
        "reason": "",
        "phases": {},
    }
    if shard:
        plan["shard"] = shard
    if runner:
        plan["runner"] = runner
    try:
        identity = cache_identity(root, bucket, recipe_platform, shard=shard, runner=runner)
        validate_cache(cache_dir, identity, matched_key)
        changed_files = _changed_files(pr_files_dir, source_sha)
        test_files, mandatory = _bucket_files(root, bucket, recipe_platform, changed_files)
        # Recollect affected files in both modes: production dependencies can change
        # parameter IDs or experimental markers without changing the test source.
        affected_files = set(mandatory) | (test_files & set(changed_files))
        for phase in PHASES:
            affected_files.update(
                _select_phase(root, cache_dir / phase / ".testmondata", test_files)
            )
        phases = {phase: sorted(affected_files) for phase in PHASES}
        plan.update(
            mode="selected",
            reason="selected on CPU from the compatible main baseline",
            phases=phases,
            mandatory_files=mandatory,
        )
    except (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        sqlite3.Error,
    ) as error:
        plan["reason"] = str(error)
    return plan


def prepare(
    plan: dict,
    cache_dir: Path,
    bucket: str,
    recipe_platform: str,
    source_sha: str,
    shard: str = "",
    runner: str = "",
) -> None:
    """Validate the plan identity and write the distributed runner's selection files.

    Args:
        plan: A plan from :func:`select`.
        cache_dir: Testmon cache directory whose ``.testmon-work`` receives the selections.
        bucket: Recipe bucket the job runs.
        recipe_platform: Recipe platform of the job.
        source_sha: Commit the job tests.
        shard: Bucket shard the job runs, or an empty string for an unsharded bucket.
        runner: ``"cpu"`` for a one-rank CPU bucket, empty for the platform's GPU runner.

    Raises:
        ValueError: If the plan is not a selection for this commit, bucket, shard, runner
            and platform.
    """
    if plan["schema"] != 1 or plan["mode"] != "selected":
        raise ValueError("no valid CPU-selected Testmon plan")
    if (
        plan["source_sha"] != source_sha
        or plan["bucket"] != bucket
        or plan.get("shard", "") != shard
        or plan.get("runner", "") != runner
        or plan["platform"] != recipe_platform
    ):
        raise ValueError("Testmon plan does not match this checkout and bucket")
    for phase in PHASES:
        output = cache_dir / ".testmon-work" / phase / "selected-tests"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("".join(f"{nodeid}\n" for nodeid in plan["phases"][phase]))
        output.with_name("mandatory-tests").write_text(
            "".join(f"{filename}\n" for filename in plan["mandatory_files"])
        )
