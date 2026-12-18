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


def _label(entry: dict) -> str:
    """Name a matrix entry in logs and the summary.

    Args:
        entry: A matrix entry with ``bucket`` and an optional ``shard``.

    Returns:
        The bucket in backticks, followed by ``[<k>/<N>]`` for a bucket shard.
    """
    shard = entry.get("shard", "")
    return f"`{entry['bucket']}` [{shard}]" if shard else f"`{entry['bucket']}`"


def _has_tests(plan: dict) -> bool:
    """Tell whether a plan's GPU job runs, as testmon_selector.py reports it.

    Args:
        plan: A CPU plan.

    Returns:
        True for a full plan, or for a selection with files in any phase.
    """
    return plan["mode"] != "selected" or any(plan["phases"].values())


def _full_plan(plan: dict, reason: str) -> dict:
    """Turn a shard's selection into a full plan, so that its GPU job is not skipped.

    Args:
        plan: The shard's selected plan.
        reason: Why the bucket's shards cannot rely on their combined selections.

    Returns:
        ``plan`` with mode ``full``, no phases, no mandatory files and ``reason``.
    """
    return {
        **{key: value for key, value in plan.items() if key != "mandatory_files"},
        "mode": "full",
        "reason": reason,
        "phases": {},
    }


def _combine_bucket_shards(plan: dict, shards: list[tuple[dict, str]]) -> dict:
    """Decide one shard's plan with what every shard of its bucket knows.

    Args:
        plan: The shard's own plan.
        shards: ``(plan, restored generation)`` of every shard of the bucket, ``plan`` included.

    Returns:
        ``plan`` when it is full itself; a full plan when another shard is full or the shards
        restored different generations; otherwise ``plan`` with the union of all shards' files
        in each phase and of their mandatory files.
    """
    if plan["mode"] != "selected":
        return plan
    full = [other for other, _ in shards if other["mode"] != "selected"]
    if full:
        reasons = "; ".join(f"{other['shard']}: {other['reason']}" for other in full)
        return _full_plan(
            plan,
            "another shard of the bucket has no usable baseline, so dependency knowledge "
            f"is incomplete ({reasons})",
        )
    if len({restored for _, restored in shards}) > 1:
        generations = "; ".join(f"{other['shard']}: {restored}" for other, restored in shards)
        return _full_plan(
            plan,
            "shards restored baselines from different main generations, so their dependency "
            f"knowledge does not combine ({generations})",
        )
    plans = [other for other, _ in shards]
    phases = dict.fromkeys(phase for other in plans for phase in other["phases"])
    return {
        **plan,
        "reason": f"{plan['reason']}; files combined across the bucket's {len(plans)} shards",
        "phases": {
            phase: sorted({path for other in plans for path in other["phases"].get(phase, [])})
            for phase in phases
        },
        "mandatory_files": sorted({path for other in plans for path in other["mandatory_files"]}),
    }


def combine_shard_plans(selections: list[tuple[dict | None, str]]) -> list[dict | None]:
    """Combine the CPU plans of each sharded bucket before any shard's job is skipped.

    A shard's baseline records the dependencies of its own tests only, so a change can add a
    test to one shard that only another shard's baseline links to the change, such as an
    imported helper adding a parameter case. Each shard therefore plans with what all shards of
    its bucket know, which they share only when every shard restored the same main generation.
    When they did and every shard selected, each selects the union of their files. When any
    shard has no usable baseline, or the shards restored different generations, every shard of
    the bucket gets a full plan.

    The plans decide only which GPU jobs run, and give the coverage gate its evidence: no shard
    of the bucket is skipped unless the combined selection is empty. Each GPU job then selects
    again from its own baseline over the whole bucket, where Testmon runs a case its baseline
    lacks as new, and runs the bucket shard in full without a usable baseline.

    Args:
        selections: ``(plan, restored generation)`` per matrix entry: the selector's plan, or
            None for an entry without one, and the main generation of the baseline the entry
            restored, or an empty string.

    Returns:
        The plans in the same order; unsharded plans and None are returned as they are.
    """
    buckets: dict[tuple[str, str], list[tuple[dict, str]]] = {}
    for plan, restored in selections:
        if plan and plan.get("shard"):
            buckets.setdefault((plan["platform"], plan["bucket"]), []).append((plan, restored))
    return [
        (
            _combine_bucket_shards(plan, buckets[plan["platform"], plan["bucket"]])
            if plan and plan.get("shard")
            else plan
        )
        for plan, _ in selections
    ]


def _publish(
    selections: list[tuple[dict, dict | None, str]], platform: str, generation: str, plan_path: str
) -> tuple[list[dict], list[str]]:
    """Combine the shard plans, upload the selected plans and build the GPU matrix from them.

    Every selected plan is uploaded, an empty one too: the coverage gate takes it as evidence
    that a skipped job had nothing to run. A full plan is not uploaded.

    Args:
        selections: ``(entry, plan, restored generation)`` per matrix entry, in order; ``plan``
            is None for a bucket with Testmon disabled.
        platform: Recipe platform of this selection.
        generation: Workflow run id and attempt, which name the plan artifacts.
        plan_path: File the selector wrote each plan to, uploaded from its directory.

    Returns:
        The GPU matrix and the summary table rows.
    """
    matrix, rows = [], []
    plans = combine_shard_plans([(plan, restored) for _, plan, restored in selections])
    for (entry, _, _), plan in zip(selections, plans):
        label = _label(entry)
        if plan is None:
            matrix.append({**entry, "mode": "testmon-disabled"})
            rows.append(f"| {label} | full (Testmon disabled in recipe) | true |")
            continue
        if entry.get("shard"):
            logger.info("Combined plan for %s: %s (%s)", label, plan["mode"], plan["reason"])
        artifact = ""
        if plan["mode"] == "selected":
            shard = entry.get("shard", "")
            plan_name = f"{entry['bucket']}\n{shard}" if shard else entry["bucket"]
            bucket_hash = hashlib.sha256(plan_name.encode()).hexdigest()[:16]
            artifact = f"unit-test-plan-{platform}-{bucket_hash}-{generation}"
            Path(plan_path).write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")
            _actions("upload", artifact, plan_path, str(Path(plan_path).parent))
        has_tests = _has_tests(plan)
        if has_tests:
            matrix.append(
                {
                    **entry,
                    "mode": "preselected" if plan["mode"] == "selected" else "full",
                    "plan_artifact": artifact,
                }
            )
        rows.append(f"| {label} | {plan['mode']} | {str(has_tests).lower()} |")
    return matrix, rows


def main() -> None:
    """Restore each baseline, run the existing selector, and upload the combined plans.

    Each shard of a sharded bucket (an entry with ``shard``) has its own baseline, plan and
    GPU job; :func:`combine_shard_plans` decides the shards of a bucket together before any
    is skipped. Unsharded buckets call the helpers without ``--shard``: a prepared checkout can
    restore a Testmon baseline tree whose helpers predate the option.
    """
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
    selections = []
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
        shard = entry.get("shard", "")
        label = _label(entry)
        shard_args = ["--shard", shard] if shard else []
        if bucket in testmon_disabled_buckets:
            selections.append((entry, None, ""))
            continue
        logger.info("Selecting %s", label)
        identity = _python(
            "testmon_cache.py",
            [
                "identity",
                "--bucket",
                bucket,
                *shard_args,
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
            logger.warning("Testmon cache restore failed for %s: %s", label, error)
            matched_key = ""
        result = _python(
            "testmon_selector.py",
            [
                "select",
                "--cache-dir",
                str(cache_dir),
                "--bucket",
                bucket,
                *shard_args,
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
        selection = json.loads(Path(plan).read_text())
        if (
            mode not in {"selected", "full"}
            or has_tests not in {"true", "false"}
            or (mode == "full" and has_tests != "true")
            or selection["mode"] != mode
            or str(_has_tests(selection)).lower() != has_tests
        ):
            raise ValueError(f"Invalid Testmon selection result for {label}")
        selections.append((entry, selection, matched_key.removeprefix(prefix)))

    matrix, rows = _publish(selections, platform, generation, plan)
    summary.extend(rows)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as stream:
        stream.write("\n".join(summary) + "\n")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
        stream.write(f"matrix={json.dumps(matrix, separators=(',', ':'))}\n")
        stream.write(f"has_tests={str(bool(matrix)).lower()}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
