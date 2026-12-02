# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Select all unit-test buckets on one CPU runner and publish the GPU matrix."""

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def _actions(operation: str, *args: str) -> None:
    # The workflow supplies the small adapter for GitHub's Node-only SDKs.
    subprocess.run(
        [os.environ["TESTMON_NODE"], "-e", os.environ["TESTMON_ACTIONS"], operation, *args],
        check=True,
    )


def _python(script: str, args: list[str]) -> dict[str, str]:
    output = subprocess.check_output(
        [sys.executable, f"tests/unit_tests/{script}", *args], text=True
    )
    logger.info(output.strip())
    return dict(line.split("=", 1) for line in output.strip().splitlines())


def _disabled_buckets(recipe: Path) -> set[str]:
    return {
        bucket
        for product in yaml.safe_load(recipe.read_text())["products"]
        if product.get("testmon") is False
        for bucket in product["test_case"]
    }


def _pr_disabled_buckets(staged: Path, checkout: Path) -> set[str]:
    if staged.is_file():
        return _disabled_buckets(staged)
    # PR workflows that predate the recipe staging step still run this planner from main.
    if checkout.is_file():
        logger.warning("%s was not staged; reading Testmon opt-outs from %s", staged, checkout)
        return _disabled_buckets(checkout)
    logger.warning(
        "No unit-test recipe at %s or %s; no bucket opts out of Testmon", staged, checkout
    )
    return set()


def main() -> None:
    """Restore each baseline, run the existing selector, and upload its plan."""
    if os.environ["TARGET_BRANCH"] != "main":
        raise ValueError("Testmon selection requires main")
    platform = os.environ["RECIPE_PLATFORM"]
    generation = f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    baseline_generation = os.environ.get("TESTMON_GENERATION", "")
    temporary = Path(os.environ["RUNNER_TEMP"])
    recipe = Path("tests/test_utils/recipes") / platform.removeprefix("dgx_") / "unit-tests.yaml"
    testmon_disabled_buckets = _pr_disabled_buckets(temporary / "unit-tests.yaml", recipe)
    if baseline_generation:
        # Either checkout can opt out, including when the baseline predates the recipe flag.
        testmon_disabled_buckets.update(_disabled_buckets(recipe))
    cache_dir = Path("assets_dir/testmon")
    plan = "assets_dir/testmon-plan/plan.json"
    matrix = []
    summary = [
        "### Unit tests selection",
        "",
        "| Bucket | Mode | GPU required |",
        "| --- | --- | --- |",
    ]

    # Restore sequentially: the path is part of the existing cache version.
    for entry in json.loads(os.environ["BUCKETS"]):
        if "bucket" not in entry:
            # Older cicd-main workflows build BUCKETS with yq, which emits this entry alone
            # when the recipe has no opt-outs. It names no tests, so nothing is lost.
            if entry == {"mode": "testmon-disabled"}:
                logger.warning("Skipping unit-test entry without a bucket: %s", entry)
                continue
            raise ValueError(f"Unit-test entry has no bucket: {entry}")
        bucket = entry["bucket"]
        if bucket in testmon_disabled_buckets:
            matrix.append({**entry, "mode": "testmon-disabled"})
            summary.append(f"| `{bucket}` | full (Testmon disabled in recipe) | true |")
            continue
        logger.info("Selecting %s", bucket)
        identity = _python(
            "testmon_cache.py",
            [
                "identity",
                "--bucket",
                bucket,
                "--platform",
                platform,
                "--output",
                str(temporary / "unit-testmon-identity.json"),
            ],
        )
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        matched_key = ""
        key_file = temporary / "unit-testmon-matched-key"
        prefix = identity["cache_prefix"]
        requested_key = prefix + (baseline_generation or f"lookup-{generation}")
        try:
            _actions(
                "restore",
                str(cache_dir),
                requested_key,
                "" if baseline_generation else prefix,
                str(key_file),
            )
            matched_key = key_file.read_text()
            if baseline_generation and matched_key:
                manifest = json.loads((cache_dir / "manifest.json").read_text())
                if (
                    matched_key != requested_key
                    or not isinstance(manifest, dict)
                    or manifest.get("source_sha") != os.environ.get("TESTMON_BASE_SHA")
                ):
                    raise ValueError("cache does not match the pinned baseline")
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            logger.warning("Testmon cache restore failed for %s: %s", bucket, error)
            matched_key = ""
        result = _python(
            "testmon_selector.py",
            [
                "select",
                "--cache-dir",
                str(cache_dir),
                "--bucket",
                bucket,
                "--platform",
                platform,
                "--source-sha",
                os.environ["SOURCE_SHA"],
                "--matched-key",
                matched_key,
                "--pr-files-dir",
                os.environ["PR_FILES_DIR"],
                "--output",
                plan,
            ],
        )
        mode, has_tests = result["mode"], result["has_tests"]
        if (
            mode not in {"selected", "full"}
            or has_tests not in {"true", "false"}
            or (mode == "full" and has_tests != "true")
        ):
            raise ValueError(f"Invalid Testmon selection result for {bucket}")
        artifact = ""
        if mode == "selected":
            bucket_hash = hashlib.sha256(bucket.encode()).hexdigest()[:16]
            artifact = f"unit-test-plan-{platform}-{bucket_hash}-{generation}"
            # Upload empty plans too: the coverage gate uses them as skip evidence.
            _actions("upload", artifact, plan, "assets_dir/testmon-plan")
        if has_tests == "true":
            matrix.append(
                {
                    **entry,
                    "mode": "preselected" if mode == "selected" else "full",
                    "plan_artifact": artifact,
                }
            )
        summary.append(f"| `{bucket}` | {mode} | {has_tests} |")

    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as stream:
        stream.write("\n".join(summary) + "\n")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
        stream.write(f"matrix={json.dumps(matrix, separators=(',', ':'))}\n")
        stream.write(f"has_tests={str(bool(matrix)).lower()}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
