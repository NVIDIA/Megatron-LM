# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Dedicated unit-test buckets must own their test files exactly once."""

import sys
from pathlib import Path

import pytest
import yaml

from tests.unit_tests import find_test_cases

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_BUCKET = "tests/unit_tests/context_parallel/runtime/**/*.py"


@pytest.mark.parametrize("platform,gpus", [("h100", 8), ("gb200", 4)])
def test_runtime_cp_bucket_has_exclusive_ownership(monkeypatch, capsys, platform, gpus):
    """Exercise real bucket expansion, child exclusions, and GB200 marker filtering.

    Each runtime-CP file runs in exactly one runtime-CP bucket; a platform may run a file in
    its own, narrower bucket (GB200 runs test_gdn_parallel.py apart).
    """
    monkeypatch.chdir(REPO_ROOT)
    recipe_path = Path(f"tests/test_utils/recipes/{platform}/unit-tests.yaml")
    recipe = yaml.safe_load(recipe_path.read_text())
    buckets = [name for product in recipe["products"] for name in product["test_case"]]
    assert buckets.count(RUNTIME_BUCKET) == 1
    assert recipe["spec"]["gpus"] == gpus
    runtime = next(p for p in recipe["products"] if p["test_case"] == [RUNTIME_BUCKET])
    assert any(
        "dev" in p["environment"] and "latest" in p["tag"] and "unit-tests" in p["scope"]
        for p in runtime["products"]
    )
    # Keep the selector's actual recipe data while avoiding a yq binary dependency
    # for this CPU infrastructure test. CI's yq expression reads this same list.
    monkeypatch.setattr(find_test_cases, "get_test_cases", lambda path: buckets)
    expected = {
        str(path) for path in Path("tests/unit_tests/context_parallel/runtime").glob("test_*.py")
    }
    assert expected
    owners = {path: [] for path in expected}
    for bucket in buckets:
        monkeypatch.setattr(sys, "argv", ["find_test_cases.py", bucket, platform])
        find_test_cases.main()
        ignored = {
            line.removeprefix("--ignore=")
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("--ignore=")
        }
        selected = set(find_test_cases.expand_pattern(bucket)) - ignored
        for path in expected & selected:
            owners[path].append(bucket)
    assert all(
        len(value) == 1 and value[0].startswith("tests/unit_tests/context_parallel/runtime/")
        for value in owners.values()
    ), owners


def test_cpu_preprocessing_suites_are_excluded_from_parent(monkeypatch, capsys):
    """The CPU cases run in their own buckets and never again in data or the catch-all."""
    monkeypatch.chdir(REPO_ROOT)
    products = yaml.safe_load(Path("tests/test_utils/recipes/h100/unit-tests.yaml").read_text())[
        "products"
    ]
    buckets = [name for product in products for name in product["test_case"]]
    cpu_files = {
        "tests/unit_tests/data/test_preprocess_parallelism.py",
        "tests/unit_tests/data/test_preprocess_multiprocessing.py",
    }
    assert all(buckets.count(name) == 1 for name in cpu_files)
    monkeypatch.setattr(find_test_cases, "get_test_cases", lambda path: buckets)
    for parent in ("tests/unit_tests/**/*.py", "tests/unit_tests/data/**/*.py"):
        monkeypatch.setattr(sys, "argv", ["find_test_cases.py", parent, "h100"])
        find_test_cases.main()
        ignored = {line.removeprefix("--ignore=") for line in capsys.readouterr().out.splitlines()}
        assert cpu_files <= ignored
