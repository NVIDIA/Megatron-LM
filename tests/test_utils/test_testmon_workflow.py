# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).parents[2]


def _bucket_entries(products: list[dict]) -> list[dict]:
    """Expand recipe products as .github/scripts/unit_test_buckets.jq does.

    Args:
        products: Recipe products, each with ``test_case`` and an optional ``shards``.

    Returns:
        One ``{"bucket"}`` per test case, or one ``{"bucket", "shard": "K/N"}`` per shard.
    """
    return [
        {"bucket": case, **({"shard": f"{number}/{count}"} if count > 1 else {})}
        for product in products
        for count in (product.get("shards", 1),)
        for case in product["test_case"]
        for number in range(1, count + 1)
    ]


def _step(workflow: str, job: str, step_id: str) -> dict:
    document = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())
    return next(step for step in document["jobs"][job]["steps"] if step.get("id") == step_id)


def _run(
    script: str, directory: Path, environment: dict[str, str]
) -> tuple[subprocess.CompletedProcess, dict]:
    output = directory / "outputs"
    output.unlink(missing_ok=True)
    result = subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail"],
        input=script,
        cwd=directory,
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(directory / "summary"),
            **environment,
        },
        text=True,
        capture_output=True,
    )
    values = (
        dict(line.split("=", 1) for line in output.read_text().splitlines())
        if output.exists()
        else {}
    )
    return result, values


@pytest.fixture
def shell_environment(tmp_path: Path) -> dict[str, str]:
    if shutil.which("jq") is None:
        pytest.skip("Workflow shell validation requires jq")
    binaries = tmp_path / "bin"
    binaries.mkdir()
    # CI provides yq. Use PyYAML for that extraction locally and execute the
    # actual producer/build shell and jq programs unchanged. Given an empty stream, yq still
    # emits an object of the constant fields, so workflows build objects in jq.
    yq = binaries / "yq"
    yq.write_text(
        f"#!{sys.executable}\n"
        "import json, sys, yaml\n"
        "assert sys.argv[1:3] == ['-o', 'json']\n"
        "assert '{' not in sys.argv[3], 'build objects in jq, not yq'\n"
        "with open(sys.argv[4]) if len(sys.argv) == 5 else sys.stdin as stream:\n"
        "    recipe = yaml.safe_load(stream)\n"
        "query = sys.argv[3]\n"
        "if query == '.':\n"
        "    print(json.dumps(recipe))\n"
        "else:\n"
        "    assert len(sys.argv) == 5\n"
        "    assert query in (\n"
        "        '[.products[].test_case[]]',\n"
        "        '[.products[] | select(.testmon != false) | .test_case[]]',\n"
        "        '[.products[] | select(.testmon != false)]',\n"
        "    )\n"
        "    products = [\n"
        "        product\n"
        "        for product in recipe['products']\n"
        "        if not query.startswith('[.products[] | select')\n"
        "        or product.get('testmon') is not False\n"
        "    ]\n"
        "    if query.endswith('.test_case[]]'):\n"
        "        print(json.dumps([case for product in products for case in product['test_case']]))\n"
        "    else:\n"
        "        print(json.dumps(products))\n"
    )
    yq.chmod(0o755)
    for relative in (
        Path("tests/test_utils/recipes/h100/unit-tests.yaml"),
        Path("tests/test_utils/recipes/gb200/unit-tests.yaml"),
        Path(".github/scripts/unit_test_buckets.jq"),
    ):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(ROOT / relative)
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    shutil.copyfile(
        ROOT / ".github/scripts/unit_test_buckets.jq", runner_temp / "unit_test_buckets.jq"
    )
    return {"PATH": f"{binaries}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(runner_temp)}


@pytest.mark.parametrize(
    ("maintainer", "gb_enabled", "expected_platforms"),
    [
        ("true", "false", {"dgx_h100"}),
        ("false", "true", {"dgx_h100"}),
        ("true", "true", {"dgx_h100", "dgx_gb200"}),
    ],
)
def test_producer_consumes_the_actual_build_matrix(
    tmp_path: Path,
    shell_environment: dict[str, str],
    maintainer: str,
    gb_enabled: str,
    expected_platforms: set[str],
) -> None:
    build_step = _step("_build_ci_container.yml", "cicd-compute-build-matrix", "compute")
    build, build_outputs = _run(
        build_step["run"],
        tmp_path,
        {
            "IS_MAINTAINER": maintainer,
            "ENABLE_GB_TESTING": gb_enabled,
            "REGISTRY_AWS": "h100.example.test/team",
            "REGISTRY_GCP_H100": "gcp.example.test/team",
            "REGISTRY_GB_GPU": "gb200.example.test/team",
            "SELECTED_RUNNER": "h100-runner",
            "SELECTED_RUNNER_GCP_H100": "gcp-build-runner",
            "SELECTED_RUNNER_GB_GPU": "gb200-runner",
            "USE_GCP_H100": "false",
            "INCLUDE_GCP_H100": "false",
        },
    )
    assert build.returncode == 0, build.stderr
    sha = "1234567890abcdef" * 2 + "12345678"
    producer_step = _step("populate-build-cache.yml", "parse-unit-tests", "matrix")
    producer, outputs = _run(
        producer_step["run"],
        tmp_path,
        {**shell_environment, "BUILDS": build_outputs["matrix"], "SOURCE_SHA": sha},
    )
    assert producer.returncode == 0, producer.stderr
    matrix = json.loads(outputs["matrix"])
    assert {entry["platform"] for entry in matrix} == expected_platforms
    for platform, cloud, registry, runner in (
        ("dgx_h100", "aws-h100", "h100.example.test/team", "h100-runner"),
        ("dgx_gb200", "gb-gpu", "gb200.example.test/team", "gb200-runner"),
    ):
        entries = [entry for entry in matrix if entry["platform"] == platform]
        if platform not in expected_platforms:
            assert entries == []
            continue
        recipe = yaml.safe_load(
            (
                ROOT
                / "tests/test_utils/recipes"
                / platform.removeprefix("dgx_")
                / "unit-tests.yaml"
            ).read_text()
        )
        buckets = _bucket_entries(
            [product for product in recipe["products"] if product.get("testmon") is not False]
        )
        assert [
            {key: entry[key] for key in ("bucket", "shard") if key in entry} for entry in entries
        ] == buckets
        assert all(
            entry["runner"] == runner and entry["image"] == f"{registry}/megatron-lm:{sha}-{cloud}"
            for entry in entries
        )


def test_producer_filters_recipe_opt_out(tmp_path, shell_environment):
    recipe = tmp_path / "tests/test_utils/recipes/h100/unit-tests.yaml"
    # The fixture symlinks the recipes; substitute a real file before writing so
    # the opt-out loop below never mutates the tracked recipe.
    recipe.unlink()
    recipe.write_text('{"products": []}')
    producer = _step("populate-build-cache.yml", "parse-unit-tests", "matrix")
    environment = {
        **shell_environment,
        "BUILDS": json.dumps(
            {"include": [{"cloud": "aws-h100", "registry": "test", "runner": "h100"}]}
        ),
        "SOURCE_SHA": "a" * 40,
    }
    products = [
        {"test_case": ["default.py"]},
        {"test_case": ["enabled.py"], "testmon": True},
        {"test_case": ["disabled.py"], "testmon": False},
    ]
    for expected_buckets in (["default.py", "enabled.py"], []):
        recipe.write_text(json.dumps({"products": products}))
        result, outputs = _run(producer["run"], tmp_path, environment)
        assert result.returncode == 0, result.stderr
        assert [entry["bucket"] for entry in json.loads(outputs["matrix"])] == expected_buckets
        for product in products:
            product["testmon"] = False


def _render(template: str, **context) -> str:
    """Render the GitHub expressions of a workflow string, e.g. a job name.

    Args:
        template: Text with ``${{ expression }}`` parts that use ``&&``, ``||`` and ``format``.
        **context: The expression contexts, e.g. ``matrix``.

    Returns:
        The rendered text.
    """
    names = {"format": lambda pattern, *values: pattern.format(*values), **context}

    def evaluate(expression: str) -> str:
        """Evaluate one GitHub expression with Python's boolean operators."""
        expression = expression.replace("&&", " and ").replace("||", " or ")
        return str(eval(expression, {"__builtins__": {}}, names))

    return re.sub(r"\$\{\{(.*?)\}\}", lambda match: evaluate(match[1]), template)


def _matrix(entry: dict) -> SimpleNamespace:
    """Expose a matrix entry like GitHub does, where a missing field is null.

    Args:
        entry: One matrix entry.

    Returns:
        A namespace with ``bucket``, ``shard`` and ``platform``.
    """
    return SimpleNamespace(**{"shard": None, "platform": None, **entry})


def test_sharded_products_run_as_one_uniquely_named_job_per_shard(tmp_path, shell_environment):
    """The workflow jq expands ``shards: N`` into N named jobs and N Testmon baselines."""
    recipe = tmp_path / "tests/test_utils/recipes/h100/unit-tests.yaml"
    # The fixture symlinks the recipes; substitute a real file before writing so
    # this test never mutates the tracked recipe.
    recipe.unlink()
    recipe.write_text(
        json.dumps(
            {
                "products": [
                    {"test_case": ["a.py"]},
                    {"test_case": ["b.py"], "shards": 2},
                    {"test_case": ["c.py"], "shards": 1},
                    {"test_case": ["d.py"], "shards": 3, "testmon": False},
                ]
            }
        )
    )
    parser = _step("cicd-main.yml", "cicd-parse-unit-tests", "parse-unit-tests")
    result, outputs = _run(parser["run"], tmp_path, shell_environment)
    assert result.returncode == 0, result.stderr
    entries = json.loads(outputs["unit-tests"])
    assert entries == [
        {"bucket": "a.py"},
        {"bucket": "b.py", "shard": "1/2"},
        {"bucket": "b.py", "shard": "2/2"},
        {"bucket": "c.py"},
        # The parse step keeps recipe opt-outs; select_unit_tests.py disables Testmon for them.
        {"bucket": "d.py", "shard": "1/3"},
        {"bucket": "d.py", "shard": "2/3"},
        {"bucket": "d.py", "shard": "3/3"},
    ]
    workflow = yaml.safe_load((ROOT / ".github/workflows/_unit-tests.yml").read_text())
    names = [_render(workflow["jobs"]["run"]["name"], matrix=_matrix(e)) for e in entries]
    assert names == [
        "a.py",
        "b.py [1/2]",
        "b.py [2/2]",
        "c.py",
        "d.py [1/3]",
        "d.py [2/3]",
        "d.py [3/3]",
    ]
    run = workflow["jobs"]["run"]["steps"][-1]["with"]
    assert run["test_case"] == "${{ matrix.bucket }}"
    assert run["unit_test_shard"] == "${{ matrix.shard || '' }}"

    producer = _step("populate-build-cache.yml", "parse-unit-tests", "matrix")
    result, outputs = _run(
        producer["run"],
        tmp_path,
        {
            **shell_environment,
            "BUILDS": json.dumps(
                {"include": [{"cloud": "aws-h100", "registry": "r", "runner": "h"}]}
            ),
            "SOURCE_SHA": "a" * 40,
        },
    )
    assert result.returncode == 0, result.stderr
    baselines = json.loads(outputs["matrix"])
    assert [(entry["bucket"], entry.get("shard")) for entry in baselines] == [
        ("a.py", None),
        ("b.py", "1/2"),
        ("b.py", "2/2"),
        ("c.py", None),
    ]
    populate = yaml.safe_load((ROOT / ".github/workflows/populate-build-cache.yml").read_text())
    job = populate["jobs"]["populate-testmon-cache"]
    assert [_render(job["name"], matrix=_matrix(entry)) for entry in baselines] == [
        "Testmon dgx_h100 / a.py",
        "Testmon dgx_h100 / b.py [1/2]",
        "Testmon dgx_h100 / b.py [2/2]",
        "Testmon dgx_h100 / c.py",
    ]
    assert job["steps"][-1]["with"]["unit_test_shard"] == "${{ matrix.shard || '' }}"

    for invalid in (0, 1.5, "2"):
        recipe.write_text(json.dumps({"products": [{"test_case": ["x.py"], "shards": invalid}]}))
        result, outputs = _run(parser["run"], tmp_path, shell_environment)
        assert result.returncode != 0
        assert "shards must be a positive integer" in result.stderr


@pytest.mark.parametrize(
    ("platform", "sharded"),
    [("h100", {"tests/unit_tests/a2a_overlap/test_schedule_chunk_1f1b.py": 2}), ("gb200", {})],
)
def test_recipe_job_names_are_unique(tmp_path, shell_environment, platform, sharded):
    """The real recipes render unique job names, with the expected sharded buckets."""
    suffix = "" if platform == "h100" else "-gb200"
    parser = _step("cicd-main.yml", f"cicd-parse-unit-tests{suffix}", "parse-unit-tests")
    result, outputs = _run(parser["run"], tmp_path, shell_environment)
    assert result.returncode == 0, result.stderr
    entries = json.loads(outputs[f"unit-tests{suffix}"])
    workflow = yaml.safe_load((ROOT / ".github/workflows/_unit-tests.yml").read_text())
    names = [_render(workflow["jobs"]["run"]["name"], matrix=_matrix(e)) for e in entries]
    assert len(names) == len(set(names))
    shards = {}
    for entry in entries:
        if "shard" in entry:
            shards.setdefault(entry["bucket"], []).append(entry["shard"])
    assert shards == {
        bucket: [f"{number}/{count}" for number in range(1, count + 1)]
        for bucket, count in sharded.items()
    }


def test_action_hands_the_bucket_shard_to_the_container(tmp_path):
    """The action writes the shard for run_ci_test.sh and keys Testmon by it."""
    action = yaml.safe_load((ROOT / ".github/actions/action.yml").read_text())
    assert action["inputs"]["unit_test_shard"]["default"] == ""
    steps = {step["name"]: step for step in action["runs"]["steps"]}
    write = steps["Select unit-test bucket shard"]
    names = list(steps)
    assert names.index("Select unit-test bucket shard") < names.index("Run main script")
    shard_file = tmp_path / "assets_dir/unit-test-shard"
    for shard, expected in (("2/2", "2/2\n"), ("", None)):
        result, _ = _run(write["run"], tmp_path, {"BUCKET_SHARD": shard})
        assert result.returncode == 0, result.stderr
        assert (shard_file.read_text() if shard_file.exists() else None) == expected
    identity = steps["Compute unit Testmon cache identity"]
    assert identity["env"]["BUCKET_SHARD"] == "${{ inputs.unit_test_shard }}"
    assert '${BUCKET_SHARD:+--shard "$BUCKET_SHARD"}' in identity["run"]
    plan = steps["Validate CPU unit Testmon plan"]
    assert plan["env"]["BUCKET_SHARD"] == "${{ inputs.unit_test_shard }}"
    assert '${BUCKET_SHARD:+--shard "$BUCKET_SHARD"}' in plan["run"]
    label = steps["Check result"]["env"]["TEST_LABEL"]
    inputs = SimpleNamespace(test_case="tests/unit_tests/x.py", unit_test_shard="1/2")
    assert _render(label, inputs=inputs) == "tests/unit_tests/x.py [1/2]"
    inputs.unit_test_shard = ""
    assert _render(label, inputs=inputs) == "tests/unit_tests/x.py"


def test_empty_selection_evidence_is_required_for_every_shard(tmp_path):
    """Skipping coverage needs an empty CPU plan from every shard of a bucket."""
    coverage = _step("cicd-main.yml", "Coverage", "coverage")
    bucket = "tests/unit_tests/test_example.py"
    buckets = [{"bucket": bucket, "shard": "1/2"}, {"bucket": bucket, "shard": "2/2"}]
    for shard in ("1/2", "2/2"):
        directory = tmp_path / f"unit-test-plan-{shard.replace('/', '-')}"
        directory.mkdir()
        (directory / "plan.json").write_text(
            json.dumps(
                {
                    "schema": 1,
                    "source_sha": "a" * 40,
                    "bucket": bucket,
                    "shard": shard,
                    "platform": "dgx_h100",
                    "mode": "selected",
                    "phases": {"prod": [], "experimental": []},
                }
            )
        )
        environment = {
            "SELECTIVE": "true",
            "H100_BUCKETS": json.dumps(buckets),
            "GB200_BUCKETS": "[]",
            "SOURCE_SHA": "a" * 40,
        }
        result, outputs = _run(coverage["run"], tmp_path, environment)
        if shard == "1/2":
            assert result.returncode != 0
            assert "Missing CPU selection evidence" in result.stderr
        else:
            assert result.returncode == 0, result.stdout + result.stderr
            assert outputs == {"has_coverage": "false"}


PRE_SHARD_BUCKETS = ("tests/unit_tests/a/**/*.py", "tests/unit_tests/test_b.py")
PRE_SHARD_CLI = {
    "testmon_cache.py": (
        '    identity_parser.add_argument("--shard", default="", help="Bucket shard <k>/<N>, if any")\n',
        "                shard=args.shard,\n",
    ),
    "testmon_selector.py": (
        '        child.add_argument("--shard", default="", help="Bucket shard <k>/<N>, if any")\n',
        "                shard=args.shard,\n",
        "        shard=args.shard,\n",
    ),
}


def _pre_shard_tree(root: Path) -> Path:
    """Build a checkout like a Testmon baseline tree from before bucket shards.

    A prepared PR checkout (testmon-checkout) restores the PR's changes on the latest Testmon
    baseline, whose helpers can predate this workflow. The helpers here are the current ones
    without their ``--shard`` options, so, like the pre-shard CLI, they reject ``--shard``;
    the tree also has no .github/scripts/unit_test_buckets.jq.

    Args:
        root: Directory to build the tree in.

    Returns:
        The tree's root.
    """
    unit_tests = root / "tests/unit_tests"
    unit_tests.mkdir(parents=True)
    for script in (
        "testmon_cache.py",
        "testmon_selector.py",
        "testmon_plan.py",
        "testmon_mandatory.py",
        "find_test_cases.py",
    ):
        source = (ROOT / "tests/unit_tests" / script).read_text()
        for line in PRE_SHARD_CLI.get(script, ()):
            assert source.count(line) == 1, (script, line)
            source = source.replace(line, "\n" if line.startswith(",") else "")
        (unit_tests / script).write_text(source)
    (unit_tests / "testmon_mandatory_tests.yaml").write_text("mappings: []\n")
    dataset = root / "tests/test_utils/python_scripts/download_unit_tests_dataset.py"
    dataset.parent.mkdir(parents=True)
    dataset.write_text("")
    for platform in ("h100", "gb200"):
        recipe = root / f"tests/test_utils/recipes/{platform}/unit-tests.yaml"
        recipe.parent.mkdir(parents=True)
        recipe.write_text(
            json.dumps({"products": [{"test_case": [case]} for case in PRE_SHARD_BUCKETS]})
        )
    return root


def test_pre_shard_tree_rejects_the_shard_option(tmp_path):
    """Control: the fixture's helpers reject --shard, as the helpers before bucket shards did."""
    tree = _pre_shard_tree(tmp_path / "old")
    base = [sys.executable, "tests/unit_tests/testmon_cache.py", "identity"]
    base += ["--bucket", "tests/unit_tests/a/**/*.py", "--platform", "dgx_h100"]
    base += ["--output", str(tmp_path / "identity.json")]
    assert subprocess.run(base, cwd=tree, capture_output=True).returncode == 0
    rejected = subprocess.run([*base, "--shard", "1/2"], cwd=tree, capture_output=True, text=True)
    assert rejected.returncode == 2
    assert "unrecognized arguments: --shard" in rejected.stderr


def test_new_planner_plans_unsharded_buckets_on_a_pre_shard_tree(tmp_path, monkeypatch):
    """The CPU planner saved from the PR runs the restored baseline tree's helpers."""
    old = _pre_shard_tree(tmp_path / "old")
    new = tmp_path / "new"
    planner = Path(".github/scripts/select_unit_tests.py")
    for relative in (planner, Path("tests/test_utils/recipes/h100/unit-tests.yaml")):
        (new / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, new / relative)
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    pr_files = tmp_path / "pr-files"
    pr_files.mkdir()
    (pr_files / "changed-files").write_text("")
    (pr_files / "metadata.json").write_text(
        json.dumps({"tested_sha": "a" * 40, "changed_paths": 0})
    )
    buckets = [{"bucket": case} for case in PRE_SHARD_BUCKETS]
    environment = {
        "BUCKETS": json.dumps(buckets),
        "RECIPE_PLATFORM": "dgx_h100",
        "SOURCE_SHA": "a" * 40,
        "TARGET_BRANCH": "main",
        "TESTMON_GENERATION": "",
        "TESTMON_BASE_SHA": "",
        "GITHUB_REPOSITORY": "NVIDIA/Megatron-LM",
        "PR_FILES_DIR": str(pr_files),
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }
    workflow = yaml.safe_load((ROOT / ".github/workflows/_unit-tests.yml").read_text())
    save = next(
        step for step in workflow["jobs"]["select"]["steps"] if step["name"] == "Save CPU planner"
    )
    subprocess.run(
        ["bash", "-eu", "-c", save["run"]], cwd=new, env={**os.environ, **environment}, check=True
    )
    spec = importlib.util.spec_from_file_location("pre_shard_planner", runner_temp / planner.name)
    selector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selector)
    monkeypatch.chdir(old)
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    restored = []

    def actions(operation, *args):
        """Miss every cache restore, as for a bucket without a published baseline."""
        assert operation == "restore", "a full plan uploads nothing"
        restored.append(args[1])
        Path(args[3]).write_text("")

    monkeypatch.setattr(selector, "_actions", actions)
    selector.main()
    outputs = dict(line.split("=", 1) for line in (tmp_path / "outputs").read_text().splitlines())
    assert json.loads(outputs["matrix"]) == [
        {**entry, "mode": "full", "plan_artifact": ""} for entry in buckets
    ]
    assert outputs["has_tests"] == "true"
    assert len(restored) == len(buckets)


def _canned_plan(bucket: str, shard: str, mode: str, files: list[str]) -> dict:
    """Build the plan testmon_selector.py writes for one matrix entry.

    Args:
        bucket: The recipe bucket.
        shard: The bucket shard ``"<k>/<N>"``, or an empty string.
        mode: ``selected`` or ``full``.
        files: Files a selection selects, the same in every phase as select() plans them.

    Returns:
        The plan.
    """
    plan = {
        "schema": 1,
        "source_sha": "a" * 40,
        "bucket": bucket,
        "platform": "dgx_h100",
        "mode": mode,
        "reason": "no valid compatible main baseline",
        "phases": {},
    }
    if shard:
        plan["shard"] = shard
    if mode == "selected":
        plan.update(
            reason="selected", phases={"prod": files, "experimental": files}, mandatory_files=[]
        )
    return plan


def _plan_canned_selections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plans: list[dict],
    disabled: str,
    generations: dict[tuple[str, str], str],
) -> tuple[list[dict], dict[str, dict]]:
    """Run the CPU planner, answering each selector call with its canned plan.

    Args:
        tmp_path: Working directory of the planner.
        monkeypatch: Patches the environment and the planner's helpers.
        plans: One plan per selected matrix entry, in matrix order.
        disabled: A bucket the recipe opts out of Testmon, added last to the matrix input.
        generations: The main generation each ``(bucket, shard)`` restores; others restore
            ``200-1``.

    Returns:
        The GPU matrix, and each uploaded plan by artifact name.
    """
    by_entry = {(plan["bucket"], plan.get("shard", "")): plan for plan in plans}
    buckets = [
        *({"bucket": bucket, **({"shard": shard} if shard else {})} for bucket, shard in by_entry),
        {"bucket": disabled},
    ]
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    (runner_temp / "unit-tests.yaml").write_text(
        json.dumps({"products": [{"test_case": [disabled], "testmon": False}]})
    )
    environment = {
        "BUCKETS": json.dumps(buckets),
        "RECIPE_PLATFORM": "dgx_h100",
        "SOURCE_SHA": "a" * 40,
        "TARGET_BRANCH": "main",
        "TESTMON_GENERATION": "",
        "GITHUB_REPOSITORY": "NVIDIA/Megatron-LM",
        "PR_FILES_DIR": str(tmp_path / "pr-files"),
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location(
        "select_unit_tests", ROOT / ".github/scripts/select_unit_tests.py"
    )
    selector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selector)
    uploads, prefixes = {}, {}

    def python(script, args):
        """Return the entry's cache identity, or write the selector's canned plan for it."""
        options = dict(zip(args[1::2], args[2::2]))
        entry = (options["--bucket"], options.get("--shard", ""))
        if script == "testmon_cache.py":
            prefix = f"prefix-{len(prefixes)}-"
            prefixes[prefix] = entry
            return {"cache_prefix": prefix}
        plan = by_entry[entry]
        output = Path(options["--output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")
        has_tests = plan["mode"] == "full" or any(plan["phases"].values())
        return {"mode": plan["mode"], "has_tests": str(has_tests).lower()}

    def actions(operation, *args):
        """Restore the entry's generation by prefix and record each uploaded plan."""
        if operation == "restore":
            _, _, prefix, key_file = args
            Path(key_file).write_text(prefix + generations.get(prefixes[prefix], "200-1"))
        else:
            name, plan, _ = args
            uploads[name] = json.loads(Path(plan).read_text())

    monkeypatch.setattr(selector, "_python", python)
    monkeypatch.setattr(selector, "_actions", actions)
    selector.main()
    outputs = dict(line.split("=", 1) for line in (tmp_path / "outputs").read_text().splitlines())
    assert outputs["has_tests"] == str(bool(json.loads(outputs["matrix"]))).lower()
    return json.loads(outputs["matrix"]), uploads


@pytest.mark.parametrize("other_shard", ["empty", "full", "older-generation"])
def test_planner_decides_the_shards_of_a_bucket_together(
    tmp_path, monkeypatch, caplog, other_shard
):
    """No shard job is skipped while another shard of its bucket selects files or runs full.

    Shard 1's baseline selects a file. Shard 2's selects nothing, has no usable baseline, or
    selects nothing from an older main generation. Unsharded buckets keep the selector's plans,
    uploads and matrix entries as they are, whatever generation they restored.
    """
    sharded = "tests/unit_tests/a2a_overlap/test_schedule_chunk_1f1b.py"
    disabled = "tests/unit_tests/test_opt_out.py"
    selected = "tests/unit_tests/test_selected.py"
    unsharded = [
        _canned_plan(selected, "", "selected", [selected]),
        _canned_plan("tests/unit_tests/test_empty.py", "", "selected", []),
        _canned_plan("tests/unit_tests/test_full.py", "", "full", []),
    ]
    shards = [
        _canned_plan(sharded, "1/2", "selected", [sharded]),
        _canned_plan(sharded, "2/2", "full" if other_shard == "full" else "selected", []),
    ]
    generations = {("tests/unit_tests/test_empty.py", ""): "100-1"}
    if other_shard == "older-generation":
        generations[sharded, "2/2"] = "100-1"
    with caplog.at_level("INFO"):
        matrix, uploads = _plan_canned_selections(
            tmp_path, monkeypatch, [*unsharded, *shards], disabled, generations
        )

    shard_full = other_shard != "empty"
    shard_mode = "full" if shard_full else "preselected"
    assert [(entry["bucket"], entry.get("shard", ""), entry["mode"]) for entry in matrix] == [
        (selected, "", "preselected"),
        ("tests/unit_tests/test_full.py", "", "full"),
        (sharded, "1/2", shard_mode),
        (sharded, "2/2", shard_mode),
        (disabled, "", "testmon-disabled"),
    ]
    uploaded = {(plan["bucket"], plan.get("shard", "")): plan for plan in uploads.values()}
    for plan in unsharded:
        expected = plan if plan["mode"] == "selected" else None
        assert uploaded.get((plan["bucket"], "")) == expected
    artifacts = {
        (entry["bucket"], entry.get("shard", "")): entry.get("plan_artifact") for entry in matrix
    }
    for shard in ("1/2", "2/2"):
        if shard_full:
            assert (sharded, shard) not in uploaded
            assert artifacts[sharded, shard] == ""
        else:
            assert uploaded[sharded, shard]["phases"] == {
                "prod": [sharded],
                "experimental": [sharded],
            }
            assert uploads[artifacts[sharded, shard]] is uploaded[sharded, shard]
    assert ("no usable baseline" in caplog.text) == (other_shard == "full")
    assert ("different main generations" in caplog.text) == (other_shard == "older-generation")
    summary = (tmp_path / "summary").read_text()
    # The shard's summary row shows the combined decision and a GPU job for it.
    row = next(line for line in summary.splitlines() if line.startswith(f"| `{sharded}` [2/2] |"))
    summary_decision = "| full bucket: " if shard_full else "| 1 affected file(s), 0 mandatory |"
    assert summary_decision in row
    assert row.endswith("| Testmon reselects |")


def _parse_step(job: str) -> dict:
    """Return the steps of a unit-test parse job, by name.

    Args:
        job: ``cicd-parse-unit-tests`` or ``cicd-parse-unit-tests-gb200``.

    Returns:
        The job's steps keyed by name.
    """
    document = yaml.safe_load((ROOT / ".github/workflows/cicd-main.yml").read_text())
    return {step["name"]: step for step in document["jobs"][job]["steps"]}


@pytest.mark.parametrize(
    ("job", "output"),
    [("cicd-parse-unit-tests", "unit-tests"), ("cicd-parse-unit-tests-gb200", "unit-tests-gb200")],
)
def test_parse_step_keeps_its_matrix_definition_across_the_checkout_restore(
    tmp_path, shell_environment, job, output
):
    """The parse step expands the restored tree's recipe with the PR's saved jq definition."""
    if shutil.which("jq") is None:
        pytest.skip("Workflow shell validation requires jq")
    steps = _parse_step(job)
    names = list(steps)
    assert (
        names.index("Checkout")
        < names.index("Save unit-test matrix definition")
        < names.index("Restore prepared unit-test checkout")
        < names.index("Parse unit tests")
    )
    old = _pre_shard_tree(tmp_path / "old")
    runner_temp = tmp_path / "empty-runner-temp"
    runner_temp.mkdir()
    environment = {**shell_environment, "RUNNER_TEMP": str(runner_temp)}
    result, _ = _run(steps["Parse unit tests"]["run"], old, environment)
    assert result.returncode != 0, "without the saved definition the restored tree cannot parse"
    result, _ = _run(steps["Save unit-test matrix definition"]["run"], tmp_path, environment)
    assert result.returncode == 0, result.stderr
    result, outputs = _run(steps["Parse unit tests"]["run"], old, environment)
    assert result.returncode == 0, result.stderr
    assert json.loads(outputs[output]) == [{"bucket": case} for case in PRE_SHARD_BUCKETS]


def _render_expression(text: str, **context) -> str:
    """Render a workflow string or a bare expression, such as a step's ``if``.

    Args:
        text: Text with ``${{ expression }}`` parts, or one expression without them.
        **context: The expression contexts; ``steps`` maps a step id to its outputs.

    Returns:
        The rendered text; a condition renders as ``True`` or ``False``.
    """
    text = re.sub(r"steps\.([\w-]+)\.outputs\.([\w-]+)", r'steps["\1"]["\2"]', text)
    return _render(text if "${{" in text else "${{ " + text + " }}", **context)


@pytest.mark.parametrize(
    ("caller", "action_checks_out", "action_restores"),
    [
        ("current", False, False),
        ("before-workflow-restore", True, True),
        ("no-prepared-checkout", True, False),
    ],
)
def test_prepared_checkout_is_restored_by_the_workflow_or_else_by_the_action(
    caller, action_checks_out, action_restores
):
    """The GPU job pairs a workflow and an action from different commits.

    The workflow is the PR branch's, and the action is read from the checkout. So a PR branch
    from before the workflow restored the prepared checkout calls the current action, and the
    current workflow calls the action of a Testmon baseline from before that change.
    """
    original, generation = "a" * 40, "123-1"
    identity = {"sha": "b" * 40, "baseline_sha": "c" * 40, "generation": generation}
    skipped = dict.fromkeys(identity, "")
    workflow = yaml.safe_load((ROOT / ".github/workflows/_unit-tests.yml").read_text())
    job = {step["name"]: step for step in workflow["jobs"]["run"]["steps"]}
    names = list(job)
    restore, run = "Restore prepared unit-test checkout", "Run unit-test bucket"
    # The runner reads ./.github/actions when that step starts and again in post-job cleanup.
    assert names.index("Checkout") < names.index(restore) < names.index(run)
    artifact = "" if caller == "no-prepared-checkout" else "42"
    inputs = SimpleNamespace(sha=original, unit_testmon_checkout_artifact_id=artifact)
    passed = ["sha", "unit_testmon_checkout_artifact_id"]
    if caller == "before-workflow-restore":
        # That workflow had no restore step and passed only the two inputs above.
        workflow_restores = False
    else:
        workflow_restores = _render_expression(job[restore]["if"], inputs=inputs) == "True"
        passed += [
            f"unit_testmon_{name}" for name in ("prepared_sha", "baseline_sha", "generation")
        ]
    assert workflow_restores == (caller == "current")
    steps = {"testmon-checkout": identity if workflow_restores else skipped}
    call = {
        name: _render_expression(job[run]["with"][name], inputs=inputs, steps=steps)
        for name in passed
    }
    # An action from before unit_testmon_prepared_sha ignores the new inputs. It checks out
    # sha, which must exist on the remote, and restores the artifact again itself.
    assert call["sha"] == original
    assert call["unit_testmon_checkout_artifact_id"] == artifact

    action = yaml.safe_load((ROOT / ".github/actions/action.yml").read_text())
    action_steps = {step["name"]: step for step in action["runs"]["steps"]}
    context = {
        "inputs": SimpleNamespace(
            **{name: spec.get("default", "") for name, spec in action["inputs"].items()}
            | {"is_unit_test": "true", **call}
        ),
        "steps": {"testmon-checkout": skipped, "unit-testmon-identity": {"cache_prefix": "key-"}},
        "github": SimpleNamespace(sha=original, run_id="7", run_attempt="1"),
    }
    assert (
        _render_expression(action_steps["Checkout repository"]["if"], **context) == "True"
    ) == action_checks_out
    assert (_render_expression(action_steps[restore]["if"], **context) == "True") == action_restores
    # Exactly one of the two restores a prepared checkout.
    assert [workflow_restores, action_restores].count(True) == (1 if artifact else 0)
    if action_restores:
        context["steps"]["testmon-checkout"] = identity
    environment = action_steps["Resolve unit Testmon mode"]["env"]
    cache = action_steps["Restore unit Testmon baseline"]["with"]
    resolved = {
        "sha": _render_expression(environment["TESTED_SHA"], **context),
        "baseline_sha": _render_expression(environment["TESTMON_BASE_SHA"], **context),
        "generation": _render_expression(environment["TESTMON_GENERATION"], **context),
    }
    if artifact:
        assert resolved == identity
        assert _render_expression(cache["key"], **context) == f"key-{generation}"
        assert _render_expression(cache["restore-keys"], **context) == ""
    else:
        assert resolved == {**skipped, "sha": original}
        assert _render_expression(cache["key"], **context) == "key-lookup-7-1"
        assert _render_expression(cache["restore-keys"], **context) == "key-"


@pytest.mark.parametrize("tree", ["pre-shard", "current"])
def test_action_helpers_get_the_shard_option_only_for_a_sharded_bucket(tmp_path, tree):
    """The identity and plan steps run the restored tree's helpers, which may predate shards."""
    action = yaml.safe_load((ROOT / ".github/actions/action.yml").read_text())
    steps = {step["name"]: step for step in action["runs"]["steps"]}
    if tree == "pre-shard":
        root = _pre_shard_tree(tmp_path / "tree")
        shard = ""
    else:
        root = tmp_path / "tree"
        for relative in (
            "tests/unit_tests/testmon_cache.py",
            "tests/unit_tests/testmon_selector.py",
            "tests/unit_tests/testmon_plan.py",
            "tests/unit_tests/shard_selection.py",
            "tests/test_utils/python_scripts/download_unit_tests_dataset.py",
        ):
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, root / relative)
        shard = "2/2"
    bucket = "tests/unit_tests/a/**/*.py"
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    plan = root / "assets_dir/testmon/plan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text(
        json.dumps(
            {
                "schema": 1,
                "source_sha": "a" * 40,
                "bucket": bucket,
                "platform": "dgx_h100",
                **({"shard": shard} if shard else {}),
                "mode": "selected",
                "phases": {"prod": [], "experimental": []},
                "mandatory_files": [],
            }
        )
    )
    stubs = "\n".join(
        (
            'docker() { [[ "$1 $2" == "image inspect" ]]; return 1; }',
            'sudo() { [[ "$*" == "rm -rf -- assets_dir/testmon" ]]; }',
            'python() { "$TEST_PYTHON" "$@"; }',
            "git() { echo " + "a" * 40 + "; }",
        )
    )
    environment = {
        **os.environ,
        "TEST_PYTHON": sys.executable,
        "BUCKET": bucket,
        "BUCKET_SHARD": shard,
        "RECIPE_PLATFORM": "dgx_h100",
        "TARGET_BRANCH": "main",
        "SUITE_TAG": "latest",
        "CONTAINER_IMAGE": "image:latest",
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
    }
    for name in ("Compute unit Testmon cache identity", "Validate CPU unit Testmon plan"):
        result = subprocess.run(
            ["bash", "-e", "-u", "-o", "pipefail"],
            input=stubs + "\n" + steps[name]["run"],
            cwd=root,
            env=environment,
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, name + ": " + result.stdout + result.stderr
    identity = json.loads((runner_temp / "unit-testmon-identity.json").read_text())
    assert identity["compatibility"].get("shard", "") == shard
    selected = root / "assets_dir/testmon/.testmon-work/prod/selected-tests"
    assert selected.read_text() == ""


@pytest.mark.parametrize("tree", ["pre-shard", "current"])
def test_publisher_recomputes_the_key_with_the_landed_commits_helpers(tmp_path, tree):
    """Republishing a commit from before bucket shards must not pass it --shard."""
    if shutil.which("jq") is None:
        pytest.skip("Workflow shell validation requires jq")
    if tree == "pre-shard":
        root = _pre_shard_tree(tmp_path / "tree")
        shard = ""
    else:
        root = tmp_path / "tree"
        for relative in (
            "tests/unit_tests/testmon_cache.py",
            "tests/unit_tests/shard_selection.py",
            "tests/test_utils/python_scripts/download_unit_tests_dataset.py",
        ):
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, root / relative)
        shard = "1/2"
    spec = importlib.util.spec_from_file_location(
        f"landed_testmon_cache_{tree}", root / "tests/unit_tests/testmon_cache.py"
    )
    landed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(landed)
    bucket = "tests/unit_tests/a/**/*.py"
    arguments = {"shard": shard} if shard else {}
    identity = landed.cache_identity(root, bucket, "dgx_h100", **arguments)
    manifest = root / "assets_dir/testmon/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "source_ref": "refs/heads/main",
                "source_sha": "b" * 40,
                "generation": "123-1",
                "identity": identity["compatibility"],
            }
        )
    )
    document = yaml.safe_load((ROOT / ".github/workflows/publish-testmon-cache.yml").read_text())
    step = next(s for s in document["jobs"]["publish"]["steps"] if s.get("id") == "validate")
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    script = "\n".join(
        ('python3() { [[ "$2" == identity ]] || return 0; "$TEST_PYTHON" "$@"; }', step["run"])
    )
    result, outputs = _run(
        script,
        root,
        {
            "TEST_PYTHON": sys.executable,
            "ARTIFACT": identity["cache_prefix"] + "1",
            "SOURCE_SHA": "b" * 40,
            "GENERATION": "123-1",
            "RUNNER_TEMP": str(runner_temp),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert outputs["key"] == identity["cache_prefix"] + "123-1"


def test_producer_rejects_an_unsupported_built_platform(
    tmp_path: Path, shell_environment: dict[str, str]
) -> None:
    step = _step("populate-build-cache.yml", "parse-unit-tests", "matrix")
    result, outputs = _run(
        step["run"],
        tmp_path,
        {
            **shell_environment,
            "BUILDS": json.dumps({"include": [{"cloud": "unsupported"}]}),
            "SOURCE_SHA": "a" * 40,
        },
    )
    assert result.returncode != 0
    assert "matrix" not in outputs


def test_producer_publishes_one_h100_testmon_baseline_for_aws_and_gcp_builds(
    tmp_path: Path, shell_environment: dict[str, str]
) -> None:
    build_step = _step("_build_ci_container.yml", "cicd-compute-build-matrix", "compute")
    build, build_outputs = _run(
        build_step["run"],
        tmp_path,
        {
            "IS_MAINTAINER": "true",
            "ENABLE_GB_TESTING": "true",
            "REGISTRY_AWS": "h100.example.test/team",
            "REGISTRY_GCP_H100": "gcp.example.test/team",
            "REGISTRY_GB_GPU": "gb200.example.test/team",
            "SELECTED_RUNNER": "h100-runner",
            "SELECTED_RUNNER_GCP_H100": "gcp-build-runner",
            "SELECTED_RUNNER_GB_GPU": "gb200-runner",
            "USE_GCP_H100": "false",
            "INCLUDE_GCP_H100": "true",
        },
    )
    assert build.returncode == 0, build.stderr
    builds = json.loads(build_outputs["matrix"])["include"]
    assert {entry["cloud"] for entry in builds} == {"aws-h100", "gcp-h100", "gb-gpu"}

    source_sha = "1234567890abcdef" * 2 + "12345678"
    producer_step = _step("populate-build-cache.yml", "parse-unit-tests", "matrix")
    producer, outputs = _run(
        producer_step["run"],
        tmp_path,
        {**shell_environment, "BUILDS": build_outputs["matrix"], "SOURCE_SHA": source_sha},
    )
    assert producer.returncode == 0, producer.stderr
    matrix = json.loads(outputs["matrix"])
    assert {entry["platform"] for entry in matrix} == {"dgx_h100", "dgx_gb200"}

    for platform, bucket_file, cloud, registry, runner in (
        ("dgx_h100", "h100", "aws-h100", "h100.example.test/team", "h100-runner"),
        ("dgx_gb200", "gb200", "gb-gpu", "gb200.example.test/team", "gb200-runner"),
    ):
        recipe = yaml.safe_load(
            (ROOT / "tests/test_utils/recipes" / bucket_file / "unit-tests.yaml").read_text()
        )
        expected_buckets = _bucket_entries(
            [product for product in recipe["products"] if product.get("testmon") is not False]
        )
        entries = [entry for entry in matrix if entry["platform"] == platform]
        assert [
            {key: entry[key] for key in ("bucket", "shard") if key in entry} for entry in entries
        ] == expected_buckets
        assert all(
            entry["runner"] == runner
            and entry["image"] == f"{registry}/megatron-lm:{source_sha}-{cloud}"
            for entry in entries
        )


@pytest.mark.parametrize(
    "source_ref",
    [
        "refs/heads/main",
        "refs/heads/dev",
        "refs/heads/pull-request/6934",
        "refs/heads/dev-feature",
        "refs/tags/main",
        "refs/tags/dev",
    ],
)
def test_producer_requires_a_baseline_branch(tmp_path: Path, source_ref: str) -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/populate-build-cache.yml").read_text())
    guard = workflow["jobs"]["validate-source"]["steps"][0]["run"]
    result, _ = _run(guard, tmp_path, {"SOURCE_REF": source_ref})
    assert (result.returncode == 0) == (source_ref in {"refs/heads/main", "refs/heads/dev"})


def _expression(value: str) -> str:
    """Translate a GitHub expression with dotted contexts into Python syntax."""
    expression = value.strip().removeprefix("${{").removesuffix("}}").strip()
    expression = re.sub(
        r"\b(steps|inputs|github|needs|matrix|vars)((?:\.[A-Za-z0-9_-]+)+)",
        lambda match: f"context[{match.group(0)!r}]",
        expression,
    )
    expression = expression.replace("!cancelled()", "True")
    expression = re.sub(r"!(?!=)", " not ", expression)
    return expression.replace("&&", " and ").replace("||", " or ")


def _evaluate(value: str, context: dict[str, str]):
    return eval(_expression(value), {"__builtins__": {}}, {"context": context})


@pytest.mark.parametrize(
    ("event", "ref", "enabled", "record"),
    [
        # None: a dev push asks the daily lookup, stubbed to report a recent baseline.
        ("push", "refs/heads/dev", "true", None),
        ("push", "refs/heads/dev", "false", "false"),
        ("push", "refs/heads/dev", "", "false"),
        ("workflow_dispatch", "refs/heads/dev", "false", "true"),
        ("schedule", "refs/heads/main", "false", "true"),
        ("workflow_dispatch", "refs/heads/main", "true", "true"),
        ("push", "refs/heads/main", "true", "false"),
    ],
)
def test_dev_producer_records_at_most_once_a_day(
    tmp_path: Path, event: str, ref: str, enabled: str, record: str | None
) -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/populate-build-cache.yml").read_text())
    triggers = workflow[True]
    # Scheduled workflows run only from main; dev checks every push without path filters.
    assert triggers["push"] == {"branches": ["dev"]}
    assert "schedule" not in triggers and "workflow_dispatch" in triggers
    # Serialized runs let each decision see the previous producer run's result.
    assert workflow["concurrency"] == {
        "group": "populate-ci-caches-${{ github.ref_name }}",
        "cancel-in-progress": False,
    }
    decide = workflow["jobs"]["decide-unit-testmon"]
    assert decide["permissions"] == {"actions": "read", "contents": "read"}
    assert decide["outputs"] == {"record": "${{ steps.decide.outputs.record }}"}
    parse = workflow["jobs"]["parse-unit-tests"]
    assert parse["needs"] == ["populate-build-cache", "decide-unit-testmon"]
    for value in ("true", "false"):
        context = {"needs.decide-unit-testmon.outputs.record": value}
        assert _evaluate(parse["if"], context) is (value == "true")
    step = next(step for step in decide["steps"] if step.get("id") == "decide")
    assert step["env"]["GH_TOKEN"] == "${{ github.token }}"
    binaries = tmp_path / "bin"
    binaries.mkdir()
    lookup = binaries / "python3"
    lookup.write_text(
        '#!/bin/sh\necho "$*" >> "$LOOKUP_LOG"\necho "record=false" >> "$GITHUB_OUTPUT"\n'
    )
    lookup.chmod(0o755)
    log = tmp_path / "lookup.log"
    result, values = _run(
        step["run"],
        tmp_path,
        {
            "PATH": f"{binaries}{os.pathsep}{os.environ['PATH']}",
            "LOOKUP_LOG": str(log),
            "EVENT_NAME": event,
            "SOURCE_REF": ref,
            "SELECTIVE_UNIT_TESTS": enabled,
        },
    )
    assert result.returncode == 0, result.stderr
    if record is None:
        assert log.read_text() == (
            ".github/scripts/testmon_checkout.py due --target-branch dev --max-age-hours 24\n"
        )
        assert values == {"record": "false"}
    else:
        # Dispatches, main's schedule and disabled or non-dev pushes need no lookup.
        assert not log.exists()
        assert values == {"record": record}
    producer = workflow["jobs"]["populate-testmon-cache"]["steps"][-1]["with"]
    assert producer["unit_testmon_mode"] == "baseline"
    assert producer["unit_testmon_target_branch"] == "${{ github.ref_name }}"
    assert producer["sha"] == "${{ github.sha }}"


def test_publisher_retries_the_saved_cache_verification_once() -> None:
    """A lagging first lookup retries the same key; only the final lookup fails the job."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/publish-testmon-cache.yml").read_text())
    save, verify, wait, retry = workflow["jobs"]["publish"]["steps"][-4:]
    assert save["uses"].startswith("actions/cache/save@")
    assert verify["uses"] == retry["uses"] == save["uses"].replace("/save@", "/restore@")
    assert verify["env"] == retry["env"] == save["env"]
    assert verify["with"] == retry["with"]
    assert verify["with"] == {**save["with"], "lookup-only": True, "fail-on-cache-miss": True}
    assert verify["continue-on-error"] is True
    assert "continue-on-error" not in retry
    assert wait["if"] == retry["if"] == f"steps.{verify['id']}.outcome == 'failure'"
    assert re.fullmatch(r"sleep [1-9][0-9]*", wait["run"])


@pytest.fixture
def pr_files_environment(tmp_path: Path, shell_environment: dict[str, str]) -> dict[str, str]:
    gh = tmp_path / "bin/gh"
    gh.write_text(
        '#!/bin/sh\n[ "$1" = "api" ] || exit 2\n'
        'if [ "$2" = "--paginate" ]; then\n'
        '  [ "$#" -eq 3 ] && '
        '[ "$3" = "repos/NVIDIA/Megatron-LM/pulls/7824/files?per_page=100" ] || exit 2\n'
        '  echo files >> "$GH_LOG"\n'
        '  cat "$TEST_PR_RESPONSE"\n'
        '  exit "$TEST_API_EXIT"\n'
        'fi\n'
        '[ "$#" -eq 4 ] && [ "$2" = "repos/NVIDIA/Megatron-LM/pulls/7824" ] && '
        '[ "$3" = "--jq" ] && [ "$4" = ".merge_commit_sha" ] || exit 2\n'
        'echo sha >> "$GH_LOG"\n'
        'printf "%s\\n" "$TEST_CURRENT_PR_SHA"\n'
        'exit "$TEST_SHA_EXIT"\n'
    )
    gh.chmod(0o755)
    response = tmp_path / "api-response"
    response.write_text(
        json.dumps(
            [
                {"status": "modified", "filename": "megatron/core/z.py"},
                {"status": "added", "filename": "tests/unit_tests/test_a.py"},
            ]
        )
        + "\n"
        + json.dumps([{"status": "removed", "filename": "megatron/core/removed.py"}])
        + "\n"
    )
    return {
        **shell_environment,
        "GH_LOG": str(tmp_path / "gh-calls"),
        "TEST_PR_RESPONSE": str(response),
        "TEST_API_EXIT": "0",
        "TEST_SHA_EXIT": "0",
        "TEST_CURRENT_PR_SHA": "c" * 40,
        "RUNNER_TEMP": str(tmp_path / "runner"),
        "GITHUB_REPOSITORY": "NVIDIA/Megatron-LM",
        "PR_NUMBER": "7824",
        "PR_CHANGED_FILES": "3",
        "PR_MERGE_SHA": "c" * 40,
        "TESTED_SHA": "c" * 40,
    }


def _assert_pr_files_artifact(tmp_path, outputs, record_count, paths):
    assert outputs == {"ready": "true"}
    artifact = tmp_path / "runner/unit-test-pr-files"
    assert {path.name for path in artifact.iterdir()} == {"changed-files", "metadata.json"}
    expected_paths = sorted(set(paths))
    assert (artifact / "changed-files").read_text().splitlines() == expected_paths
    assert json.loads((artifact / "metadata.json").read_text()) == {
        "tested_sha": "c" * 40,
        "changed_files": record_count,
        "changed_paths": len(expected_paths),
    }


@pytest.mark.parametrize(
    "scenario",
    [
        "multi-page",
        "empty",
        "api-error",
        "recheck-error",
        "wrong-count",
        "too-many-files",
        "initial-sha-mismatch",
        "current-sha-mismatch",
        "invalid-pr-number",
        "invalid-tested-sha",
        "invalid-file-count",
        "invalid-json",
        "invalid-page",
        "missing-filename",
        "missing-rename-source",
        "newline-path",
    ],
)
def test_pr_files_producer_requires_complete_data_for_the_tested_commit(
    tmp_path: Path, pr_files_environment: dict[str, str], scenario: str
) -> None:
    environment = pr_files_environment
    response = Path(environment["TEST_PR_RESPONSE"])
    overrides = {
        "empty": {"PR_CHANGED_FILES": "0"},
        "api-error": {"TEST_API_EXIT": "1"},
        "recheck-error": {"TEST_SHA_EXIT": "1"},
        "wrong-count": {"PR_CHANGED_FILES": "4"},
        "too-many-files": {"PR_CHANGED_FILES": "3001"},
        "initial-sha-mismatch": {"PR_MERGE_SHA": "d" * 40},
        "current-sha-mismatch": {"TEST_CURRENT_PR_SHA": "d" * 40},
        "invalid-pr-number": {"PR_NUMBER": "invalid"},
        "invalid-tested-sha": {"TESTED_SHA": "invalid"},
        "invalid-file-count": {"PR_CHANGED_FILES": "invalid"},
    }
    environment.update(overrides.get(scenario, {}))
    if scenario == "empty":
        response.write_text("[]\n")
    elif scenario == "invalid-json":
        response.write_text("[")
    elif scenario == "invalid-page":
        response.write_text("{}")
    elif scenario in {"missing-filename", "missing-rename-source", "newline-path"}:
        record = {
            "missing-filename": {"status": "modified"},
            "missing-rename-source": {"status": "renamed", "filename": "new.py"},
            "newline-path": {"status": "modified", "filename": "split\npath.py"},
        }[scenario]
        response.write_text(json.dumps([record]))
        environment["PR_CHANGED_FILES"] = "1"
    step = _step("cicd-main.yml", "configure", "unit-test-pr-files")
    result, outputs = _run(step["run"], tmp_path, environment)
    assert result.returncode == 0, result.stderr
    if scenario in {"multi-page", "empty"}:
        paths = (
            []
            if scenario == "empty"
            else ["megatron/core/z.py", "tests/unit_tests/test_a.py", "megatron/core/removed.py"]
        )
        _assert_pr_files_artifact(tmp_path, outputs, len(paths), paths)
    else:
        assert "ready" not in outputs
        assert "::notice::" in result.stdout
        assert not (tmp_path / "runner/unit-test-pr-files/metadata.json").exists()
    no_api = {
        "too-many-files",
        "initial-sha-mismatch",
        "invalid-pr-number",
        "invalid-tested-sha",
        "invalid-file-count",
    }
    expected_calls = [] if scenario in no_api else ["files"]
    if scenario in {"multi-page", "empty", "recheck-error", "current-sha-mismatch"}:
        expected_calls.append("sha")
    calls = Path(environment["GH_LOG"])
    assert (calls.read_text().splitlines() if calls.exists() else []) == expected_calls


@pytest.mark.parametrize("direction", ["into", "out", "within"])
def test_pr_rename_endpoints_trigger_mandatory_selection(
    tmp_path: Path, pr_files_environment: dict[str, str], direction: str
) -> None:
    source = "megatron/core/distributed/fsdp/src/megatron_fsdp/experimental"
    old = "outside/old.py" if direction == "into" else f"{source}/old.py"
    new = "outside/new.py" if direction == "out" else f"{source}/new.py"
    records = [{"status": "renamed", "filename": new, "previous_filename": old}]
    if direction == "within":
        # One rename's old path is another's new path: publish each path only once.
        records.append(
            {"status": "renamed", "filename": f"{source}/other.py", "previous_filename": new}
        )
    Path(pr_files_environment["TEST_PR_RESPONSE"]).write_text(json.dumps(records))
    pr_files_environment["PR_CHANGED_FILES"] = str(len(records))
    step = _step("cicd-main.yml", "configure", "unit-test-pr-files")
    result, outputs = _run(step["run"], tmp_path, pr_files_environment)
    assert result.returncode == 0, result.stderr
    paths = [
        path for record in records for path in (record["filename"], record["previous_filename"])
    ]
    _assert_pr_files_artifact(tmp_path, outputs, len(records), paths)

    test_file = "tests/unit_tests/required/test_case.py"
    (tmp_path / test_file).parent.mkdir(parents=True)
    (tmp_path / test_file).write_text("def test_case(): pass\n")
    config = tmp_path / "mandatory.yaml"
    config.write_text(
        yaml.safe_dump(
            {"mappings": [{"source_dirs": [source], "test_buckets": {"dgx_h100": [test_file]}}]}
        )
    )
    selection = tmp_path / "selected-tests"
    selection.write_text(f"{test_file}::test_case\n")
    selected = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests/unit_tests/testmon_mandatory.py"),
            "--config",
            str(config),
            "--changed-files",
            str(tmp_path / "runner/unit-test-pr-files/changed-files"),
            "--bucket",
            "tests/unit_tests/**/*.py",
            "--platform",
            "dgx_h100",
            "--selection",
            str(selection),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert selected.returncode == 0, selected.stderr
    assert selection.read_text().splitlines() == [test_file]
    assert (tmp_path / "mandatory-tests").read_text().splitlines() == [test_file]


def test_pr_files_producer_accepts_3000_renames_with_6000_paths(
    tmp_path: Path, pr_files_environment: dict[str, str]
) -> None:
    records = [
        {"status": "renamed", "filename": f"new/{i:04}.py", "previous_filename": f"old/{i:04}.py"}
        for i in range(3000)
    ]
    Path(pr_files_environment["TEST_PR_RESPONSE"]).write_text(
        "\n".join(json.dumps(records[start : start + 100]) for start in range(0, 3000, 100))
    )
    pr_files_environment["PR_CHANGED_FILES"] = "3000"
    step = _step("cicd-main.yml", "configure", "unit-test-pr-files")
    result, outputs = _run(step["run"], tmp_path, pr_files_environment)
    assert result.returncode == 0, result.stderr
    paths = [
        path for record in records for path in (record["filename"], record["previous_filename"])
    ]
    _assert_pr_files_artifact(tmp_path, outputs, 3000, paths)


@pytest.fixture
def configure_environment(
    tmp_path: Path, shell_environment: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> dict[str, str]:
    monkeypatch.delenv("ENABLE_SELECTIVE_UNIT_TESTS", raising=False)
    gh = tmp_path / "bin/gh"
    gh.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$TEST_PR_LABELS"\n' 'exit "$TEST_PR_LABEL_LOOKUP_EXIT"\n'
    )
    gh.chmod(0o755)
    return {
        **shell_environment,
        "IS_CI_WORKLOAD": "false",
        "IS_MERGE_GROUP": "false",
        "EVENT_NAME": "push",
        "REF": "refs/heads/pull-request/6934",
        "TARGET_BRANCH": "main",
        "FORCE_RUN_ALL": "false",
        "TEST_PR_LABEL_LOOKUP_EXIT": "0",
        "H100_TRAFFIC_MODE": "aws",
        "PREFLIGHT_IS_MEMBER": "true",
        "IS_MAINTAINER": "true",
        "EPHEMERAL_RUNNER": "nvidia-ci-aws-gpu-x8-ephemeral",
        "RUN_ATTEMPT": "1",
        "REGISTRY_AWS": "h100.example.test/team",
        "REGISTRY_GCP_H100": "gcp.example.test/team",
    }


def _run_configure(
    tmp_path: Path, environment: dict[str, str], labels: list[str], random_seed: int | None = None
) -> tuple[subprocess.CompletedProcess, dict]:
    script = _step("cicd-main.yml", "configure", "configure")["run"]
    script = script.replace(
        "${{ fromJSON(steps.get-pr-info.outputs.pr-info || '{}').number }}", "6934"
    )
    script = script.replace("${{ github.repository }}", "NVIDIA/Megatron-LM")
    effective_environment = {
        **environment,
        "IS_PR": str(
            environment["EVENT_NAME"] == "push"
            and environment["REF"].startswith("refs/heads/pull-request/")
        ).lower(),
    }
    if random_seed is not None:
        # Seed Bash's RANDOM before the actual workflow script for repeatable
        # coverage of each 50-50 routing outcome.
        script = f"RANDOM={random_seed}\n{script}"
    return _run(script, tmp_path, {**effective_environment, "TEST_PR_LABELS": json.dumps(labels)})


@pytest.mark.parametrize(
    ("labels", "overrides", "repeat", "lightweight", "functional", "cadence_bypass"),
    [
        pytest.param([], {}, "2", "false", "false", "false", id="default"),
        pytest.param(["Run tests"], {}, "1", "true", "true", "true", id="lightweight"),
        pytest.param(
            ["Run tests", "Run functional tests"],
            {},
            "1",
            "true",
            "true",
            "true",
            id="existing-lightweight-precedence",
        ),
        pytest.param(["Run functional tests"], {}, "5", "false", "true", "true", id="five-runs"),
        pytest.param(
            ["Run Merge-Queue jobs"], {}, "1", "false", "true", "false", id="merge-queue-label"
        ),
        pytest.param(
            [],
            {"IS_MERGE_GROUP": "true", "EVENT_NAME": "merge_group"},
            "1",
            "false",
            "true",
            "false",
            id="merge-group",
        ),
        pytest.param(
            [],
            {"IS_CI_WORKLOAD": "true", "EVENT_NAME": "schedule"},
            "5",
            "false",
            "true",
            "false",
            id="schedule",
        ),
        pytest.param(
            [], {"EVENT_NAME": "workflow_dispatch"}, "5", "false", "true", "false", id="dispatch"
        ),
    ],
)
def test_functional_scope_and_repetitions(
    tmp_path: Path,
    configure_environment: dict[str, str],
    labels: list[str],
    overrides: dict[str, str],
    repeat: str,
    lightweight: str,
    functional: str,
    cadence_bypass: str,
) -> None:
    """Exercise the actual configure shell across labels and non-PR triggers."""
    result, outputs = _run_configure(tmp_path, {**configure_environment, **overrides}, labels)
    assert result.returncode == 0, result.stderr
    assert outputs["scope"] == ("L1" if functional == "true" else "L0")
    assert outputs["n_repeat"] == repeat
    assert outputs["lightweight"] == lightweight
    assert outputs["run_functional"] == functional
    assert outputs["run_h100_functional"] == "true"
    assert outputs["cadence_bypass"] == cadence_bypass
    assert outputs["lts"] == str("container::lts" in labels).lower()
    if cadence_bypass == "true":
        assert outputs["cadence"] == ""


@pytest.mark.parametrize("traffic_mode", ["aws", "gcp", "50-50"])
@pytest.mark.parametrize(
    "other_labels",
    [
        [],
        ["Run tests"],
        ["Run functional tests"],
        ["container::lts"],
        ["Run NeMoRL tests"],
        [
            "Run tests",
            "Run functional tests",
            "container::lts",
            "Run NeMoRL tests",
            "Run selective unit tests",
        ],
    ],
)
def test_merge_queue_label_matches_merge_group_configuration(
    tmp_path: Path,
    configure_environment: dict[str, str],
    traffic_mode: str,
    other_labels: list[str],
) -> None:
    """Compare every output from labeled PR and actual merge-group configuration."""
    environment = {
        **configure_environment,
        "H100_TRAFFIC_MODE": traffic_mode,
        "ENABLE_SELECTIVE_UNIT_TESTS": "true",
    }
    result, baseline = _run_configure(
        tmp_path,
        {
            **environment,
            "IS_MERGE_GROUP": "true",
            "EVENT_NAME": "merge_group",
            "REF": "refs/heads/gh-readonly-queue/main/pr-6934-abc",
        },
        [],
    )
    assert result.returncode == 0, result.stderr
    result, outputs = _run_configure(tmp_path, environment, ["Run Merge-Queue jobs", *other_labels])
    assert result.returncode == 0, result.stderr
    assert outputs == baseline
    for name, expected in {
        "merge_queue_jobs": "true",
        "scope": "L1",
        "n_repeat": "1",
        "lightweight": "false",
        "lts": "false",
        "dev": "true",
        "run_functional": "true",
        "run_h100_functional": "true",
        "cadence": "mergegroup",
        "cadence_bypass": "false",
        "unit_testmon_eligible": "false",
        "run_nemo_rl": "false",
        "h100_cloud": "aws-h100",
        "h100_build_runner": "nvidia-ci-aws-cpu",
        "h100_use_gcp": "false",
    }.items():
        assert outputs[name] == expected


@pytest.mark.parametrize("is_member", ["false", "true"])
@pytest.mark.parametrize("is_maintainer", ["false", "true"])
def test_merge_queue_label_preserves_ephemeral_runner_boundaries(
    tmp_path: Path, configure_environment: dict[str, str], is_member: str, is_maintainer: str
) -> None:
    """Keep untrusted PRs on ephemeral runners despite selecting the queue profile."""
    runner = "ephe-v2-example-a2"
    result, outputs = _run_configure(
        tmp_path,
        {
            **configure_environment,
            "PREFLIGHT_IS_MEMBER": is_member,
            "IS_MAINTAINER": is_maintainer,
            "EPHEMERAL_RUNNER": "ephe-v2-example",
            "RUN_ATTEMPT": "2",
            "H100_TRAFFIC_MODE": "gcp",
        },
        ["Run Merge-Queue jobs"],
    )
    assert result.returncode == 0, result.stderr
    if is_member == "false" or is_maintainer == "false":
        assert outputs["h100_build_runner"] == runner
        assert json.loads(outputs["h100_gpu_runs_on"]) == runner
    else:
        assert outputs["h100_build_runner"] == "nvidia-ci-aws-cpu"
    assert outputs["h100_cloud"] == "aws-h100"
    assert outputs["h100_use_gcp"] == "false"


@pytest.mark.parametrize(
    ("overrides", "random_seed", "cloud", "build_runner", "gpu_runner", "registry", "use_gcp"),
    [
        pytest.param(
            {},
            None,
            "aws-h100",
            "nvidia-ci-aws-cpu",
            {"group": "nemo-ci-gpu-x8", "labels": "nvidia-ci-aws-gpu-x8"},
            "h100.example.test/team",
            "false",
            id="member-pr-aws",
        ),
        pytest.param(
            {"H100_TRAFFIC_MODE": "gcp"},
            None,
            "gcp-h100",
            "nvidia-ci-gcp-cpu-h100",
            {"group": "nemo-ci-gpu-x8", "labels": "nvidia-ci-gcp-h100-x8"},
            "gcp.example.test/team",
            "true",
            id="member-pr-gcp",
        ),
        pytest.param(
            {"H100_TRAFFIC_MODE": "50-50"},
            3,
            "gcp-h100",
            "nvidia-ci-gcp-cpu-h100",
            {"group": "nemo-ci-gpu-x8", "labels": "nvidia-ci-gcp-h100-x8"},
            "gcp.example.test/team",
            "true",
            id="member-pr-50-50-gcp",
        ),
        pytest.param(
            {"H100_TRAFFIC_MODE": "50-50"},
            2,
            "aws-h100",
            "nvidia-ci-aws-cpu",
            {"group": "nemo-ci-gpu-x8", "labels": "nvidia-ci-aws-gpu-x8"},
            "h100.example.test/team",
            "false",
            id="member-pr-50-50-aws",
        ),
        pytest.param(
            {
                "PREFLIGHT_IS_MEMBER": "false",
                "IS_MAINTAINER": "false",
                "H100_TRAFFIC_MODE": "gcp",
                "EPHEMERAL_RUNNER": "ephe-v2-example",
                "RUN_ATTEMPT": "2",
            },
            None,
            "aws-h100",
            "ephe-v2-example-a2",
            "ephe-v2-example-a2",
            "h100.example.test/team",
            "false",
            id="external-pr-ephemeral-aws",
        ),
        pytest.param(
            {
                "EVENT_NAME": "merge_group",
                "REF": "refs/heads/gh-readonly-queue/main/pr-6934-abc",
                "H100_TRAFFIC_MODE": "gcp",
            },
            None,
            "aws-h100",
            "nvidia-ci-aws-cpu",
            {"group": "nemo-ci-gpu-x8", "labels": "nvidia-ci-aws-gpu-x8"},
            "h100.example.test/team",
            "false",
            id="merge-queue-stays-aws",
        ),
        pytest.param(
            {
                "EVENT_NAME": "workflow_dispatch",
                "REF": "refs/heads/main",
                "H100_TRAFFIC_MODE": "gcp",
            },
            None,
            "aws-h100",
            "nvidia-ci-aws-cpu",
            {"group": "nemo-ci-gpu-x8", "labels": "nvidia-ci-aws-gpu-x8"},
            "h100.example.test/team",
            "false",
            id="dispatch-stays-aws",
        ),
    ],
)
def test_h100_runner_traffic_routing(
    tmp_path: Path,
    configure_environment: dict[str, str],
    overrides: dict[str, str],
    random_seed: int | None,
    cloud: str,
    build_runner: str,
    gpu_runner: dict[str, str] | str,
    registry: str,
    use_gcp: str,
) -> None:
    result, outputs = _run_configure(
        tmp_path, {**configure_environment, **overrides}, [], random_seed=random_seed
    )
    assert result.returncode == 0, result.stderr
    assert outputs["h100_cloud"] == cloud
    assert outputs["h100_build_runner"] == build_runner
    assert json.loads(outputs["h100_gpu_runs_on"]) == gpu_runner
    assert outputs["h100_registry"] == registry
    assert outputs["h100_use_gcp"] == use_gcp


def test_nemo_cicd_validator_declares_every_needs_reference_directly() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/cicd-main.yml").read_text())
    job = workflow["jobs"]["Nemo_CICD_Test"]
    direct_dependencies = set(job["needs"])
    referenced_dependencies = set(re.findall(r"needs\.([A-Za-z0-9_-]+)", yaml.safe_dump(job)))
    assert "configure" in direct_dependencies
    assert (
        job["steps"][-1]["env"]["RUN_H100_FUNCTIONAL"]
        == "${{ needs.configure.outputs.run_h100_functional }}"
    )
    assert referenced_dependencies <= direct_dependencies


@pytest.mark.parametrize(
    ("run_h100_functional", "h100_result", "expected_success"),
    [("true", "skipped", False), ("false", "skipped", True), ("true", "success", True)],
)
def test_nemo_cicd_validator_checks_h100_functional_result(
    tmp_path: Path, run_h100_functional: str, h100_result: str, expected_success: bool
) -> None:
    gh = tmp_path / "bin/gh"
    gh.parent.mkdir(parents=True)
    gh.write_text("#!/bin/sh\nprintf '0\\n'\n")
    gh.chmod(0o755)
    step = _step("cicd-main.yml", "Nemo_CICD_Test", "result")
    result, _ = _run(
        step["run"],
        tmp_path,
        {
            "PATH": f"{gh.parent}{os.pathsep}{os.environ['PATH']}",
            "GH_TOKEN": "test-token",
            "GITHUB_RUN_ID": "1",
            "DOCS_ONLY": "false",
            "IS_DEPLOYMENT": "false",
            "IS_MAINTAINER": "true",
            "IS_CI_WORKLOAD": "false",
            "FORCE_RUN_ALL": "false",
            "RUN_H100_FUNCTIONAL": run_h100_functional,
            "GB200_SHOULD_RUN": "false",
            "ENABLE_GB200_TESTING": "false",
            "UNIT_RESULT": "success",
            "UNIT_GB200_RESULT": "skipped",
            "H100_RESULT": h100_result,
            "GB200_RESULT": "skipped",
        },
    )
    assert (result.returncode == 0) == expected_success, result.stdout + result.stderr


def test_selective_default_uses_the_repository_variable() -> None:
    step = _step("cicd-main.yml", "configure", "configure")
    assert step["env"]["ENABLE_SELECTIVE_UNIT_TESTS"] == "${{ vars.ENABLE_SELECTIVE_UNIT_TESTS }}"


@pytest.mark.parametrize(
    ("default_value", "labels", "expected_default", "expected_requested"),
    [
        pytest.param(None, [], False, False, id="unset"),
        pytest.param("", [], False, False, id="empty"),
        pytest.param("false", [], False, False, id="disabled"),
        pytest.param("true", [], True, True, id="enabled"),
        pytest.param("TRUE", [], False, False, id="uppercase-is-not-enabled"),
        pytest.param("true ", [], False, False, id="whitespace-is-not-enabled"),
        pytest.param("1", [], False, False, id="numeric-is-not-enabled"),
        pytest.param(None, ["Run selective unit tests"], False, True, id="label-without-default"),
        pytest.param("false", ["Run selective unit tests"], False, True, id="label-enables"),
        pytest.param("invalid", ["Run selective unit tests"], False, True, id="label-with-invalid"),
        pytest.param("true", ["Run selective unit tests"], True, True, id="both-enable"),
        pytest.param("true", ["Disable selective unit tests"], True, False, id="label-disables"),
        pytest.param(
            "false", ["Disable selective unit tests"], False, False, id="already-disabled"
        ),
        pytest.param(
            "true",
            ["Run selective unit tests", "Disable selective unit tests"],
            True,
            False,
            id="disable-wins-over-default-and-enable-label",
        ),
        pytest.param(
            None,
            ["Run selective unit tests", "Disable selective unit tests"],
            False,
            False,
            id="disable-wins-over-enable-label",
        ),
    ],
)
def test_selective_variable_and_label_precedence(
    tmp_path: Path,
    configure_environment: dict[str, str],
    default_value: str | None,
    labels: list[str],
    expected_default: bool,
    expected_requested: bool,
) -> None:
    if default_value is not None:
        configure_environment["ENABLE_SELECTIVE_UNIT_TESTS"] = default_value
    result, outputs = _run_configure(tmp_path, configure_environment, labels)
    assert result.returncode == 0, result.stderr
    assert outputs["unit_testmon_eligible"] == str(expected_requested).lower()
    summary = (tmp_path / "summary").read_text()
    for name, expected in {
        "unit_testmon_default_enabled": expected_default,
        "unit_testmon_enable_label": "Run selective unit tests" in labels,
        "unit_testmon_disable_label": "Disable selective unit tests" in labels,
        "unit_testmon_requested": expected_requested,
        "unit_testmon_eligible": expected_requested,
    }.items():
        assert f"| `{name}` | `{str(expected).lower()}` |" in summary
    assert "| `unit_testmon_target_branch` | `main` |" in summary
    assert "| `unit_testmon_baseline` | `main-actions-cache` |" in summary


@pytest.mark.parametrize("request_source", ["default", "label"])
@pytest.mark.parametrize(
    ("labels", "environment"),
    [
        pytest.param(["Run tests"], {}, id="run-tests-label"),
        pytest.param(["Run functional tests"], {}, id="run-functional-tests-label"),
        pytest.param(["Run Merge-Queue jobs"], {}, id="run-merge-queue-jobs-label"),
        pytest.param(["force-run-all"], {}, id="force-run-all-label"),
        pytest.param(["container::lts"], {}, id="lts-label"),
        pytest.param([], {"FORCE_RUN_ALL": "true"}, id="preflight-forces-full"),
        pytest.param([], {"TEST_PR_LABEL_LOOKUP_EXIT": "1"}, id="label-lookup-fails"),
        pytest.param([], {"REF": "refs/heads/main"}, id="main-push"),
        pytest.param([], {"REF": "refs/heads/pull-request/not-a-number"}, id="non-pr-branch"),
        pytest.param([], {"REF": "refs/heads/deploy-release/1.0"}, id="release-push"),
        pytest.param([], {"EVENT_NAME": "workflow_dispatch"}, id="manual-dispatch"),
        pytest.param([], {"EVENT_NAME": "schedule", "IS_CI_WORKLOAD": "true"}, id="schedule"),
        pytest.param([], {"IS_MERGE_GROUP": "true"}, id="preflight-merge-group"),
        pytest.param(
            [],
            {
                "EVENT_NAME": "merge_group",
                "IS_MERGE_GROUP": "true",
                "REF": "refs/heads/gh-readonly-queue/main/pr-6934-abc",
            },
            id="merge-queue",
        ),
    ],
)
def test_full_test_guards_override_selective_requests(
    tmp_path: Path,
    configure_environment: dict[str, str],
    request_source: str,
    labels: list[str],
    environment: dict[str, str],
) -> None:
    if request_source == "default":
        configure_environment["ENABLE_SELECTIVE_UNIT_TESTS"] = "true"
    else:
        labels = [*labels, "Run selective unit tests"]
    result, outputs = _run_configure(tmp_path, {**configure_environment, **environment}, labels)
    assert result.returncode == 0, result.stderr
    assert outputs["unit_testmon_eligible"] == "false"
    # Eligibility guards must not obscure a requested selection in the summary.
    # If label lookup failed, only the repository default can establish a request.
    requested = request_source == "default" or environment.get("TEST_PR_LABEL_LOOKUP_EXIT") != "1"
    summary = (tmp_path / "summary").read_text()
    assert f"| `unit_testmon_requested` | `{str(requested).lower()}` |" in summary
    assert "| `unit_testmon_eligible` | `false` |" in summary


@pytest.mark.parametrize(
    ("target_branch", "baseline", "eligible"),
    [
        ("main", "main-actions-cache", True),
        ("dev", "dev-producer-artifacts", True),
        ("core_r0.16.0", "none", False),
        ("devel", "none", False),
        ("", "none", False),
    ],
)
def test_selective_requests_need_a_trusted_baseline_branch(
    tmp_path: Path,
    configure_environment: dict[str, str],
    target_branch: str,
    baseline: str,
    eligible: bool,
) -> None:
    step = _step("cicd-main.yml", "configure", "configure")
    assert step["env"]["TARGET_BRANCH"] == (
        "${{ fromJSON(steps.get-pr-info.outputs.pr-info || '{}').base.ref }}"
    )
    configure_environment.update(ENABLE_SELECTIVE_UNIT_TESTS="true", TARGET_BRANCH=target_branch)
    result, outputs = _run_configure(tmp_path, configure_environment, [])
    assert result.returncode == 0, result.stderr
    assert outputs["unit_testmon_eligible"] == str(eligible).lower()
    summary = (tmp_path / "summary").read_text()
    assert "| `unit_testmon_requested` | `true` |" in summary
    assert f"| `unit_testmon_target_branch` | `{target_branch or 'none'}` |" in summary
    assert f"| `unit_testmon_baseline` | `{baseline}` |" in summary
    assert "requests CPU Testmon planning only" in summary


@pytest.mark.parametrize("has_tests", [False, True], ids=["empty", "selected"])
def test_cpu_selection_controls_gpu_execution_and_coverage(tmp_path, shell_environment, has_tests):
    # Hosted runners provide zstd, but the existing GPU baselines use gzip.
    zstd = tmp_path / "zstd"
    zstd.write_text("#!/bin/sh\nprintf '1.5.7\\n'\n")
    zstd.chmod(0o755)
    environment = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    result, compression = _run(
        _step("_unit-tests.yml", "select", "cache-compression")["run"],
        tmp_path,
        {**environment, "RUNNER_TEMP": str(tmp_path)},
    )
    assert result.returncode == 0, result.stderr
    restore = _step("_unit-tests.yml", "select", "plan")
    assert restore["env"]["PATH"] == "${{ steps.cache-compression.outputs.path }}"
    workflow = yaml.safe_load((ROOT / ".github/workflows/_unit-tests.yml").read_text())
    assert all(
        "PATH" not in step.get("env", {})
        for step in workflow["jobs"]["select"]["steps"]
        if step.get("id") != "plan"
    )
    probe = subprocess.run(
        ["zstd", "--quiet", "--version"],
        env={**environment, "PATH": compression["path"]},
        text=True,
        capture_output=True,
    )
    # The pinned cache action uses gzip when the version probe emits no output.
    assert probe.stdout == probe.stderr == ""
    assert probe.returncode != 0
    assert (
        subprocess.check_output(["zstd", "--quiet", "--version"], env=environment, text=True)
        == "1.5.7\n"
    )

    bucket = "tests/unit_tests/test_example.py"
    outputs = {"has_tests": str(has_tests).lower()}
    assert workflow["jobs"]["select"]["runs-on"] == "ubuntu-latest"
    assert workflow["jobs"]["select"]["name"] == "unit tests selection"
    supported = (
        "(inputs.unit_testmon_target_branch == 'main' || "
        "inputs.unit_testmon_target_branch == 'dev')"
    )
    assert workflow["jobs"]["select"]["if"] == (
        f"inputs.unit_testmon_mode == 'enforce' && {supported}"
    )
    for target, selects in (("main", True), ("dev", True), ("core_r0.16.0", False), ("", False)):
        context = {
            "inputs.unit_testmon_mode": "enforce",
            "inputs.unit_testmon_target_branch": target,
        }
        assert _evaluate(workflow["jobs"]["select"]["if"], context) is selects
    for step in workflow["jobs"]["select"]["steps"]:
        assert "unit_testmon_mode" not in step.get("if", "")
    # Dev baselines are artifacts of other workflow runs.
    assert workflow["permissions"]["actions"] == "read"
    assert workflow["jobs"]["select"]["permissions"] == {"actions": "read", "contents": "read"}
    assert restore["env"]["GH_TOKEN"] == "${{ github.token }}"
    for platform, parser_job, output in (
        ("h100", "cicd-parse-unit-tests", "unit-tests"),
        ("gb200", "cicd-parse-unit-tests-gb200", "unit-tests-gb200"),
    ):
        parser = _step("cicd-main.yml", parser_job, "parse-unit-tests")
        result, parsed = _run(parser["run"], tmp_path, shell_environment)
        assert result.returncode == 0, result.stderr
        recipe = yaml.safe_load(
            (ROOT / "tests/test_utils/recipes" / platform / "unit-tests.yaml").read_text()
        )
        assert json.loads(parsed[output]) == _bucket_entries(recipe["products"])
    assert restore["env"]["BUCKETS"] == "${{ inputs.buckets }}"
    assert workflow[True]["workflow_call"]["inputs"]["buckets"]["required"] is True
    assert workflow[True]["workflow_call"]["inputs"]["buckets"]["type"] == "string"
    assert workflow["jobs"]["run"]["needs"] == "select"
    expression = workflow["jobs"]["run"]["if"].removeprefix("${{").removesuffix("}}")
    expression = expression.replace("!cancelled()", "True").replace("&&", "and").replace("||", "or")
    needs = SimpleNamespace(
        select=SimpleNamespace(result="success", outputs=SimpleNamespace(**outputs))
    )
    inputs = SimpleNamespace(unit_testmon_mode="enforce", unit_testmon_target_branch="main")
    context = {"needs": needs, "inputs": inputs}
    for target in ("main", "dev"):
        inputs.unit_testmon_target_branch = target
        assert eval(expression, {"__builtins__": {}}, context) == has_tests
    assert workflow["jobs"]["run"]["strategy"]["matrix"]["include"] == (
        "${{ fromJSON(needs.select.outputs.matrix || inputs.buckets) }}"
    )
    run_inputs = workflow["jobs"]["run"]["steps"][-1]["with"]
    assert run_inputs["unit_testmon_mode"] == (
        "${{ matrix.mode != 'testmon-disabled' && inputs.unit_testmon_mode == 'enforce' && "
        + supported
        + " && 'enforce' || 'full' }}"
    )
    assert "unit_testmon_plan_artifact" not in run_inputs
    for name in ("run_id", "artifact_id", "key", "source_sha"):
        assert run_inputs[f"unit_testmon_baseline_{name}"] == f"${{{{ matrix.baseline_{name} }}}}"

    # CPU failures stop GPU scheduling; full-suite requests bypass selection.
    needs.select.result = "failure"
    assert not eval(expression, {"__builtins__": {}}, context)
    needs.select.result = "skipped"
    assert not eval(expression, {"__builtins__": {}}, context)
    # Targets without a trusted baseline skip selection and run every bucket in full.
    inputs.unit_testmon_target_branch = "core_r0.16.0"
    assert eval(expression, {"__builtins__": {}}, context)
    inputs.unit_testmon_target_branch = "dev"
    inputs.unit_testmon_mode = "full"
    assert eval(expression, {"__builtins__": {}}, context)
    callers = yaml.safe_load((ROOT / ".github/workflows/cicd-main.yml").read_text())["jobs"]
    for caller, parser, output in (
        ("cicd-unit-tests-latest", "cicd-parse-unit-tests", "unit-tests"),
        ("cicd-unit-tests-latest-gb200", "cicd-parse-unit-tests-gb200", "unit-tests-gb200"),
    ):
        assert "strategy" not in callers[caller]
        # A called workflow cannot elevate the caller's token permissions.
        assert callers[caller]["permissions"] == {
            "actions": "read",
            "contents": "read",
            "id-token": "write",
        }
        assert parser in callers[caller]["needs"]
        assert callers[caller]["with"]["buckets"] == (
            "${{ needs." + parser + ".outputs." + output + " }}"
        )
    coverage = _step("cicd-main.yml", "Coverage", "coverage")
    for variable, job, output in (
        ("H100_BUCKETS", "cicd-parse-unit-tests", "unit-tests"),
        ("GB200_BUCKETS", "cicd-parse-unit-tests-gb200", "unit-tests-gb200"),
    ):
        assert job in callers["Coverage"]["needs"]
        assert coverage["env"][variable] == (
            "${{ needs." + job + ".outputs." + output + " || '[]' }}"
        )

    for platform in ("dgx_h100", "dgx_gb200"):
        directory = tmp_path / f"unit-test-plan-{platform}"
        directory.mkdir()
        (directory / "plan.json").write_text(
            json.dumps(
                {
                    "schema": 1,
                    "source_sha": "a" * 40,
                    "bucket": bucket,
                    "platform": platform,
                    "mode": "selected",
                    "phases": {"prod": [bucket] if has_tests else [], "experimental": []},
                }
            )
        )
    result, outputs = _run(
        coverage["run"],
        tmp_path,
        {
            "SELECTIVE": "true",
            "H100_BUCKETS": json.dumps([{"bucket": bucket}]),
            "GB200_BUCKETS": json.dumps([{"bucket": bucket}]),
            "SOURCE_SHA": "a" * 40,
        },
    )
    # Missing coverage is valid only when every bucket selected no tests.
    assert (result.returncode == 0) == (not has_tests), result.stdout + result.stderr
    assert outputs == ({} if has_tests else {"has_coverage": "false"})


@pytest.mark.parametrize(
    ("requested_mode", "target_branch", "cpu_mode", "expected_mode"),
    [
        pytest.param("enforce", "main", "preselected", "enforce", id="main-cpu-selected"),
        pytest.param("enforce", "main", "full", "enforce", id="main-cpu-fallback"),
        pytest.param("enforce", "dev", "preselected", "enforce", id="dev-cpu-selected"),
        pytest.param("enforce", "dev", "full", "enforce", id="dev-cpu-fallback"),
        pytest.param("full", "main", "", "full", id="explicit-full"),
        pytest.param("full", "dev", "", "full", id="dev-explicit-full"),
        pytest.param("full", "", "", "full", id="merge-group-full"),
        pytest.param("enforce", "core_r0.16.0", "", "full", id="unsupported-target"),
        pytest.param("enforce", "main", "testmon-disabled", "full", id="main-testmon-disabled"),
        pytest.param("enforce", "dev", "testmon-disabled", "full", id="dev-testmon-disabled"),
    ],
)
def test_gpu_reselection_respects_full_run_guards(
    requested_mode, target_branch, cpu_mode, expected_mode
):
    workflow = yaml.safe_load((ROOT / ".github/workflows/_unit-tests.yml").read_text())
    mode = workflow["jobs"]["run"]["steps"][-1]["with"]["unit_testmon_mode"]
    context = {
        "inputs.unit_testmon_mode": requested_mode,
        "inputs.unit_testmon_target_branch": target_branch,
        "matrix.mode": cpu_mode,
    }
    # Every dispatched bucket reselects natively, including CPU full fallbacks.
    assert _evaluate(mode, context) == expected_mode


@pytest.mark.parametrize(
    "scenario",
    [
        "mixed",
        "empty",
        "cache-error",
        "selector-error",
        "upload-error",
        "pinned",
        "pinned-miss",
        "pinned-other-generation",
        "pinned-source-mismatch",
        "recipe-opt-out",
    ],
)
def test_grouped_cpu_selection(
    tmp_path: Path, scenario: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("testmon")
    buckets = [
        {"bucket": f"tests/unit_tests/{name}/**/*.py", "timeout": 40}
        for name in (["empty"] if scenario == "empty" else ["selected", "empty", "full"])
    ]
    unit_tests = tmp_path / "tests/unit_tests"
    unit_tests.mkdir(parents=True)
    for script in (
        "testmon_cache.py",
        "testmon_selector.py",
        "testmon_plan.py",
        "testmon_mandatory.py",
        "find_test_cases.py",
    ):
        (unit_tests / script).symlink_to(ROOT / "tests/unit_tests" / script)
    (unit_tests / "testmon_mandatory_tests.yaml").write_text("mappings: []\n")
    dataset = tmp_path / "tests/test_utils/python_scripts/download_unit_tests_dataset.py"
    dataset.parent.mkdir(parents=True)
    dataset.write_text("")
    disabled = (
        [{"bucket": "tests/unit_tests/disabled/**/*.py", "timeout": 40}]
        if scenario == "recipe-opt-out"
        else []
    )
    buckets = buckets + disabled
    recipe = tmp_path / "tests/test_utils/recipes/h100/unit-tests.yaml"
    recipe.parent.mkdir(parents=True)
    recipe.write_text(
        json.dumps(
            {
                "products": [
                    {"test_case": [entry["bucket"] for entry in buckets if entry not in disabled]},
                    {"test_case": [entry["bucket"] for entry in disabled], "testmon": False},
                ]
            }
        )
    )
    # The saved PR recipe snapshot the CPU planner reads for the opt-out flags.
    (tmp_path / "unit-tests.yaml").write_text(recipe.read_text())
    selected = unit_tests / "selected/test_case.py"
    selected.parent.mkdir()
    selected.write_text("def test_case(): pass\n")
    pr_files = tmp_path / "pr-files"
    pr_files.mkdir()
    (pr_files / "changed-files").write_text("")
    (pr_files / "metadata.json").write_text(
        json.dumps({"tested_sha": "a" * 40, "changed_paths": 0})
    )
    environment = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(unit_tests),
        "BUCKETS": json.dumps(buckets),
        "RECIPE_PLATFORM": "dgx_h100",
        "SOURCE_SHA": "a" * 40,
        "TARGET_BRANCH": "main",
        "TESTMON_GENERATION": "111-1" if scenario.startswith("pinned") else "",
        "TESTMON_BASE_SHA": "b" * 40 if scenario.startswith("pinned") else "",
        "GITHUB_REPOSITORY": "NVIDIA/Megatron-LM",
        "PR_FILES_DIR": str(pr_files),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }
    # Empty recorded databases are sufficient: a new file is selected, and a
    # bucket without files is skipped. Use real cache validation and selection.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json, os
from pathlib import Path
from testmon.db import DB
from testmon_cache import PHASES, cache_identity, record_phase, finalize
for index, entry in enumerate(json.loads(os.environ['BUCKETS'])):
    if '/full/' in entry['bucket']:
        continue
    directory = Path('saved') / str(index)
    for phase in PHASES:
        database = directory / phase / '.testmondata'
        database.parent.mkdir(parents=True)
        DB(str(database)).con.close()
        record_phase(directory, phase)
    identity = cache_identity(Path.cwd(), entry['bucket'], 'dgx_h100')
    finalize(directory, identity, 'b' * 40, '111-1')
""",
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    spec = importlib.util.spec_from_file_location(
        "select_unit_tests", ROOT / ".github/scripts/select_unit_tests.py"
    )
    assert spec is not None and spec.loader is not None
    selector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selector)
    monkeypatch.chdir(tmp_path)
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    uploads = []
    restores = 0

    def actions(operation, *args):
        nonlocal restores
        if operation == "restore":
            path, key, prefix, key_file = args
            assert path == "assets_dir/testmon"
            cache_prefix = json.loads((tmp_path / "unit-testmon-identity.json").read_text())[
                "cache_prefix"
            ]
            if scenario.startswith("pinned"):
                assert key == f"{cache_prefix}111-1"
                assert prefix == "", "a pinned baseline must not use any restore-key fallback"
            else:
                assert prefix == cache_prefix
                assert key == f"{prefix}lookup-123-2"
            assert not Path(path).exists(), "previous bucket cache was not cleared"
            index = restores
            restores += 1
            if scenario == "selector-error" and index == 1:
                (unit_tests / "testmon_selector.py").unlink()
            if scenario == "cache-error" and index == 0:
                raise subprocess.CalledProcessError(1, [operation])
            saved = tmp_path / "saved" / str(index)
            if scenario == "pinned-miss" and index == 0:
                Path(key_file).write_text("")
                return
            if saved.exists():
                shutil.copytree(saved, path)
            matched_generation = "111-1"
            if scenario == "pinned-other-generation" and index == 0:
                # Even a complete compatible generation must not substitute for
                # the baseline used to construct the tested checkout.
                matched_generation = "222-1"
                manifest_path = Path(path) / "manifest.json"
                manifest = json.loads(manifest_path.read_text())
                manifest["generation"] = matched_generation
                manifest_path.write_text(json.dumps(manifest))
            if index == 0 and scenario == "pinned-source-mismatch":
                manifest_path = Path(path) / "manifest.json"
                manifest = json.loads(manifest_path.read_text())
                manifest["source_sha"] = "c" * 40
                manifest_path.write_text(json.dumps(manifest))
            Path(key_file).write_text(
                f"{cache_prefix}{matched_generation}" if saved.exists() else ""
            )
        else:
            assert operation == "upload"
            if scenario == "upload-error":
                raise subprocess.CalledProcessError(1, [operation])
            name, plan, root = args
            assert root == "assets_dir/testmon-plan"
            assert plan == f"{root}/plan.json"
            uploads.append({"name": name, "plan": json.loads(Path(plan).read_text())})

    monkeypatch.setattr(selector, "_actions", actions)
    if scenario in {"selector-error", "upload-error"}:
        with pytest.raises(subprocess.CalledProcessError):
            selector.main()
        assert not (tmp_path / "outputs").exists()
        assert restores == (2 if scenario == "selector-error" else len(buckets))
        assert uploads == []
        return
    selector.main()
    assert restores == len(buckets) - len(disabled)
    outputs = dict(line.split("=", 1) for line in (tmp_path / "outputs").read_text().splitlines())
    matrix = json.loads(outputs["matrix"])
    assert outputs["has_tests"] == str(scenario != "empty").lower()
    # A recipe-disabled bucket bypasses selection and runs in full.
    for entry in disabled:
        row = next(row for row in matrix if row["bucket"] == entry["bucket"])
        assert row == {**entry, "mode": "testmon-disabled"}
        assert all(upload["plan"]["bucket"] != entry["bucket"] for upload in uploads)
        matrix.remove(row)
    assert [entry["bucket"] for entry in matrix] == [
        entry["bucket"]
        for entry in buckets
        if entry["bucket"] != "tests/unit_tests/empty/**/*.py" and entry not in disabled
    ]
    fallback = scenario in {
        "cache-error",
        "pinned-miss",
        "pinned-other-generation",
        "pinned-source-mismatch",
    }
    assert [entry["mode"] for entry in matrix] == (
        [] if scenario == "empty" else [("full" if fallback else "preselected"), "full"]
    )
    assert all(entry["timeout"] == 40 for entry in matrix)
    assert bool(caplog.records) == (fallback and scenario != "pinned-miss")
    for upload in uploads:
        plan = upload["plan"]
        assert re.fullmatch(r"unit-test-plan-dgx_h100-[0-9a-f]{16}-123-2", upload["name"])
        expected = (
            ["tests/unit_tests/selected/test_case.py"] if "/selected/" in plan["bucket"] else []
        )
        assert plan["phases"] == {"prod": expected, "experimental": expected}
        assert plan["source_sha"] == "a" * 40
        matches = [entry for entry in matrix if entry["bucket"] == plan["bucket"]]
        assert bool(matches) == bool(expected)
        if matches:
            assert matches[0]["plan_artifact"] == upload["name"]
    assert any("/empty/" in upload["plan"]["bucket"] for upload in uploads)
    assert all(entry["plan_artifact"] == "" for entry in matrix if entry["mode"] == "full")


def test_baseline_branch_lists_agree_with_the_cache_helper() -> None:
    spec = importlib.util.spec_from_file_location(
        "branch_testmon_cache", ROOT / "tests/unit_tests/testmon_cache.py"
    )
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    branches = set(helper.BASELINE_BRANCHES)
    assert branches == {"main", "dev"}
    unit = yaml.safe_load((ROOT / ".github/workflows/_unit-tests.yml").read_text())["jobs"]
    for expression in (
        unit["select"]["if"],
        unit["run"]["if"],
        unit["run"]["steps"][-1]["with"]["unit_testmon_mode"],
    ):
        assert set(re.findall(r"unit_testmon_target_branch [!=]= '([^']*)'", expression)) == (
            branches
        )
    configure = _step("cicd-main.yml", "configure", "configure")["run"]
    assert set(re.findall(r"^\s+([a-z]+)\) UNIT_TESTMON_BASELINE=", configure, re.M)) == branches
    action = yaml.safe_load((ROOT / ".github/actions/action.yml").read_text())
    guard = next(
        step["run"]
        for step in action["runs"]["steps"]
        if step["name"] == "Validate unit Testmon baseline producer"
    )
    assert set(re.findall(r'"\$TARGET_BRANCH" == "([^"]+)"', guard)) == branches
    producer = yaml.safe_load((ROOT / ".github/workflows/populate-build-cache.yml").read_text())
    source_guard = producer["jobs"]["validate-source"]["steps"][0]["run"]
    assert set(re.findall(r'"refs/heads/([^"]+)"', source_guard)) == branches


@pytest.mark.parametrize("transport", ["cache", "artifact", ""])
def test_action_restores_and_publishes_each_transport_once(transport: str) -> None:
    action = yaml.safe_load((ROOT / ".github/actions/action.yml").read_text())
    steps = {step.get("id") or step["name"]: step for step in action["runs"]["steps"]}
    branch = "dev" if transport == "artifact" else "main"
    context = {
        "inputs.is_unit_test": "true",
        "inputs.unit_testmon_mode": "enforce",
        "inputs.unit_testmon_target_branch": branch,
        "inputs.test_case": "tests/unit_tests/models/**/*.py",
        "inputs.unit_testmon_baseline_artifact_id": "13",
        "inputs.unit_testmon_baseline_run_id": "250",
        "steps.unit-testmon-identity.outcome": "success",
        "steps.unit-testmon-identity.outputs.baseline_transport": transport,
    }

    def evaluate(expression: str, overrides: dict[str, str] | None = None) -> bool:
        functions = {
            "startsWith(": "_starts(",
            "contains(": "_has(",
            "format('refs/heads/{0}', ": "_ref(",
        }
        for name, replacement in functions.items():
            expression = expression.replace(name, replacement)
        return eval(
            _expression(expression),
            {
                "__builtins__": {},
                "_starts": lambda value, prefix: value.startswith(prefix),
                "_has": lambda value, part: part in value,
                "_ref": lambda value: f"refs/heads/{value}",
            },
            {"context": {**context, **(overrides or {})}},
        )

    # Consumers: main restores Actions caches; dev downloads the CPU-resolved artifact.
    # Helpers that predate dev baselines print no transport; they only knew main's cache.
    assert evaluate(steps["restore-unit-testmon"]["if"]) is (transport != "artifact")
    assert evaluate(steps["download-unit-testmon-baseline"]["if"]) is (transport == "artifact")
    assert not evaluate(
        steps["download-unit-testmon-baseline"]["if"],
        {"inputs.unit_testmon_baseline_artifact_id": ""},
    )
    download = steps["download-unit-testmon-baseline"]
    assert download["continue-on-error"] is True
    assert download["with"] == {
        "artifact-ids": "${{ inputs.unit_testmon_baseline_artifact_id }}",
        "run-id": "${{ inputs.unit_testmon_baseline_run_id }}",
        "github-token": "${{ github.token }}",
        "path": "assets_dir/testmon",
        "merge-multiple": True,
    }
    resolve = steps["unit-testmon"]["env"]
    assert resolve["MATCHED_KEY"] == "${{ steps.unit-testmon-baseline.outputs.matched_key }}"
    assert resolve["BASELINE_SOURCE_SHA"] == "${{ inputs.unit_testmon_baseline_source_sha }}"

    # Producers: main saves caches; dev uploads the validated generation under its key.
    context.update(
        {
            "steps.unit-testmon.outputs.mode": "baseline",
            "steps.prepare-unit-testmon-cache.outcome": "success",
            "steps.validate-unit-testmon-artifact.outcome": "success",
            "github.repository": "NVIDIA/Megatron-LM",
            "github.event_name": "push" if transport == "artifact" else "schedule",
            "github.ref": f"refs/heads/{branch}",
        }
    )
    for step, cache_only in (
        ("Save unit Testmon baseline", True),
        ("verify-unit-testmon-cache", True),
        ("confirm-unit-testmon-cache", True),
        ("validate-unit-testmon-artifact", False),
        ("upload-unit-testmon-artifact", False),
    ):
        assert evaluate(steps[step]["if"]) is ((transport != "artifact") == cache_only), step
    key = (
        "${{ steps.unit-testmon-identity.outputs.cache_prefix }}"
        "${{ github.run_id }}-${{ github.run_attempt }}"
    )
    assert steps["upload-unit-testmon-artifact"]["with"] == {
        "name": key,
        "path": "assets_dir/testmon",
        "include-hidden-files": True,
        "if-no-files-found": "error",
        "retention-days": 30,
    }
    assert steps["validate-unit-testmon-artifact"]["env"] == {
        "EXPECTED_KEY": key,
        "SOURCE_SHA": "${{ github.sha }}",
    }
    assert steps["confirm-unit-testmon-artifact"]["env"]["ARTIFACT_NAME"] == key
    if transport == "artifact":
        for untrusted in (
            {"github.ref": "refs/heads/pull-request/6934"},
            {"github.ref": "refs/heads/main"},
            {"github.repository": "fork/Megatron-LM"},
            {"github.event_name": "pull_request"},
            {"github.event_name": "merge_group"},
            {"steps.validate-unit-testmon-artifact.outcome": "failure"},
        ):
            assert not evaluate(steps["upload-unit-testmon-artifact"]["if"], untrusted), untrusted
    assert steps["check"]["env"]["CACHE_PUBLICATION"] == (
        "${{ steps.unit-testmon-identity.outputs.baseline_transport == 'artifact' && "
        "steps.confirm-unit-testmon-artifact.outcome || steps.confirm-unit-testmon-cache.outcome }}"
    )


@pytest.mark.parametrize(
    "scenario",
    [
        "trusted",
        "throttled",
        "listing-error",
        "download-error",
        "pinned",
        "pinned-untrusted",
        "pinned-source-mismatch",
    ],
)
def test_grouped_cpu_selection_reads_only_trusted_dev_artifacts(
    tmp_path: Path, scenario: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Dev buckets select from dev producer artifacts; anything untrusted runs in full."""
    pytest.importorskip("testmon")
    names = ["selected", "empty", "missing", "main-only", "wrong-commit"]
    buckets = [{"bucket": f"tests/unit_tests/{name}/**/*.py"} for name in names]
    unit_tests = tmp_path / "tests/unit_tests"
    unit_tests.mkdir(parents=True)
    for script in (
        "testmon_cache.py",
        "testmon_selector.py",
        "testmon_plan.py",
        "testmon_mandatory.py",
        "find_test_cases.py",
    ):
        (unit_tests / script).symlink_to(ROOT / "tests/unit_tests" / script)
    (unit_tests / "testmon_mandatory_tests.yaml").write_text("mappings: []\n")
    dataset = tmp_path / "tests/test_utils/python_scripts/download_unit_tests_dataset.py"
    dataset.parent.mkdir(parents=True)
    dataset.write_text("")
    recipe = tmp_path / "tests/test_utils/recipes/h100/unit-tests.yaml"
    recipe.parent.mkdir(parents=True)
    recipe.write_text(
        json.dumps({"products": [{"test_case": [entry["bucket"] for entry in buckets]}]})
    )
    for name in names:
        if name != "empty":
            test_file = unit_tests / name / "test_case.py"
            test_file.parent.mkdir()
            test_file.write_text("def test_case(): pass\n")
    pr_files = tmp_path / "pr-files"
    pr_files.mkdir()
    (pr_files / "changed-files").write_text("")
    (pr_files / "metadata.json").write_text(
        json.dumps({"tested_sha": "a" * 40, "changed_paths": 0})
    )
    tip, older, newer, outside = "e" * 40, "1" * 40, "2" * 40, "3" * 40
    environment = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(unit_tests),
        "BUCKETS": json.dumps(buckets),
        "RECIPE_PLATFORM": "dgx_h100",
        "SOURCE_SHA": "a" * 40,
        "TARGET_BRANCH": "dev",
        "GITHUB_REPOSITORY": "NVIDIA/Megatron-LM",
        "PR_FILES_DIR": str(pr_files),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_RUN_ID": "900",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        # A prepared checkout pins the generation of one producer run.
        "TESTMON_GENERATION": {"pinned-untrusted": "310-1"}.get(
            scenario, "250-1" if scenario.startswith("pinned") else ""
        ),
        "TESTMON_BASE_SHA": {"pinned-source-mismatch": newer}.get(
            scenario, older if scenario.startswith("pinned") else ""
        ),
    }
    # Record real generations exactly as the dev producer does. "main-only" has
    # only a main-namespace artifact; "wrong-commit" claims a different source.
    producer = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json, os, sys
from pathlib import Path
from testmon.db import DB
from testmon_cache import PHASES, cache_identity, record_phase, finalize
keys = {}
for name, branch, sha, generation in json.loads(sys.argv[1]):
    bucket = f'tests/unit_tests/{name}/**/*.py'
    identity = cache_identity(Path.cwd(), bucket, 'dgx_h100', target_branch=branch)
    key = identity['cache_prefix'] + generation
    directory = Path('saved') / key
    for phase in PHASES:
        database = directory / phase / '.testmondata'
        database.parent.mkdir(parents=True)
        DB(str(database)).con.close()
        record_phase(directory, phase)
    finalize(directory, identity, sha, generation)
    keys[f'{name}/{branch}/{generation}'] = key
print(json.dumps(keys))
""",
            json.dumps(
                [
                    ["selected", "dev", older, "250-1"],
                    ["selected", "dev", older, "250-2"],
                    ["selected", "dev", outside, "270-1"],
                    ["empty", "dev", newer, "260-1"],
                    ["empty", "dev", older, "250-1"],
                    ["main-only", "main", older, "250-1"],
                    ["wrong-commit", "dev", "f" * 40, "250-1"],
                ]
            ),
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    keys = json.loads(producer.stdout)

    def run(run_id, sha, **overrides):
        return {
            "id": run_id,
            "event": "push",
            "head_branch": "dev",
            "head_sha": sha,
            "path": ".github/workflows/populate-build-cache.yml",
            "repository": {"full_name": "NVIDIA/Megatron-LM"},
            "head_repository": {"full_name": "NVIDIA/Megatron-LM"},
            **overrides,
        }

    def artifact(artifact_id, key, run_id, sha, **overrides):
        return {
            "id": artifact_id,
            "name": key,
            "expired": False,
            "digest": f"sha256:{artifact_id:064x}",
            "workflow_run": {"id": run_id, "head_sha": sha},
            **overrides,
        }

    selected = keys["selected/dev/250-2"]
    runs = [
        # Untrusted or unrelated runs, newest first, even with plausible artifacts.
        run(310, newer, event="pull_request"),
        run(300, newer, head_repository={"full_name": "fork/Megatron-LM"}),
        run(290, newer, head_branch="dev-feature"),
        run(280, newer, path=".github/workflows/other.yml"),
        run(270, outside),
        run(260, newer),
        run(250, older, event="workflow_dispatch"),
        run(240, older, id="240"),
    ]
    # Newer trusted pushes that skipped the daily recording publish nothing.
    skipped = set(range(261, 266)) if scenario == "throttled" else set()
    runs += [run(run_id, newer) for run_id in sorted(skipped, reverse=True)]
    artifacts = {
        **{run_id: [] for run_id in skipped},
        270: [artifact(27, keys["selected/dev/270-1"], 270, outside)],
        260: [
            artifact(26, keys["empty/dev/260-1"], 260, newer),
            artifact(31, selected.replace("-250-2", "-260-1"), 250, older),
        ],
        250: [
            artifact(21, keys["selected/dev/250-1"], 250, older),
            artifact(22, selected, 250, older),
            artifact(23, selected.replace("-250-2", "-250-3"), 250, older, expired=True),
            artifact(24, keys["empty/dev/250-1"], 250, older),
            artifact(25, keys["main-only/main/250-1"], 250, older),
            artifact(28, keys["wrong-commit/dev/250-1"], 250, older),
            artifact(29, "logs-tests-unit_tests-selected-250", 250, older),
        ],
    }
    compare = {newer: "ahead", older: "ahead", outside: "diverged"}
    downloads = []

    def gh(*args):
        if args[0] == "api":
            if scenario == "listing-error":
                raise subprocess.CalledProcessError(1, ["gh", *args])
            endpoint = next(arg for arg in args[1:] if arg != "--paginate")
            query = args[-1]
            if endpoint == "repos/NVIDIA/Megatron-LM/git/ref/heads/dev":
                assert query == ".object.sha"
                return tip + "\n"
            if endpoint.startswith(
                "repos/NVIDIA/Megatron-LM/actions/workflows/populate-build-cache.yml/runs?"
                "branch=dev&"
            ):
                assert not scenario.startswith("pinned"), "a pinned run needs no discovery"
                assert query == ".workflow_runs[] | @json" and "--paginate" not in args
                return "".join(json.dumps(entry) + "\n" for entry in runs)
            if endpoint.startswith("repos/NVIDIA/Megatron-LM/compare/"):
                base, head = endpoint.split("/compare/")[1].split("?")[0].split("...")
                assert head == tip and query == ".status"
                return compare[base] + "\n"
            if re.fullmatch(r"repos/NVIDIA/Megatron-LM/actions/runs/[0-9]+", endpoint):
                # A pinned generation names one run; it gets the same trust checks.
                assert scenario.startswith("pinned") and query == ". | @json"
                pinned = next(
                    entry for entry in runs if str(entry["id"]) == endpoint.split("/")[-1]
                )
                return json.dumps(pinned) + "\n"
            run_id = int(endpoint.split("/actions/runs/")[1].split("/")[0])
            assert query == ".artifacts[] | @json" and "--paginate" in args
            assert run_id in {270, 260, 250} | skipped, f"untrusted run {run_id} was inspected"
            return "".join(json.dumps(entry) + "\n" for entry in artifacts[run_id])
        raise AssertionError(f"unexpected gh command: {args}")

    spec = importlib.util.spec_from_file_location(
        "select_dev_unit_tests", ROOT / ".github/scripts/select_unit_tests.py"
    )
    assert spec is not None and spec.loader is not None
    selector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selector)
    monkeypatch.chdir(tmp_path)
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    uploads = []
    artifact_names = {
        entry["id"]: entry["name"]
        for run_artifacts in artifacts.values()
        for entry in run_artifacts
    }

    def actions(operation, *args):
        # Dev baselines never use the Actions cache.
        assert operation in {"upload", "download"}, args
        if operation == "upload":
            uploads.append(json.loads(Path(args[1]).read_text()))
            return
        artifact_id, directory, run_id, repository, digest = args
        assert directory == "assets_dir/testmon" and repository == "NVIDIA/Megatron-LM"
        assert digest == f"sha256:{int(artifact_id):064x}"
        assert not Path(directory).exists(), "previous bucket baseline was not cleared"
        name = artifact_names[int(artifact_id)]
        downloads.append((run_id, name))
        if scenario == "download-error" and name == selected:
            raise subprocess.CalledProcessError(1, ["node", operation, *args])
        shutil.copytree(tmp_path / "saved" / name, directory)

    monkeypatch.setattr(selector, "_actions", actions)
    monkeypatch.setattr(selector, "_gh", gh)
    selector.main()

    outputs = dict(line.split("=", 1) for line in (tmp_path / "outputs").read_text().splitlines())
    matrix = {entry["bucket"].split("/")[2]: entry for entry in json.loads(outputs["matrix"])}
    plans = {plan["bucket"].split("/")[2]: plan for plan in uploads}
    summary = (tmp_path / "summary").read_text()
    assert outputs["has_tests"] == "true"
    assert "Target branch: `dev`" in summary
    if scenario == "listing-error":
        # Without a verified baseline even an apparently empty bucket runs in full.
        assert downloads == [] and plans == {}
        assert set(matrix) == set(names)
        assert all(
            entry["mode"] == "full" and "baseline_key" not in entry for entry in matrix.values()
        )
        assert "Unable to list trusted dev baselines" in caplog.text
        assert summary.count("no trusted `dev` artifact") == len(names)
        return
    if scenario in {"pinned-untrusted", "pinned-source-mismatch"}:
        # An untrusted pinned run, or a source that differs from the prepared
        # checkout's baseline, yields no baseline: every bucket runs in full.
        assert downloads == [] and plans == {}
        assert set(matrix) == set(names)
        assert all(
            entry["mode"] == "full" and "baseline_key" not in entry for entry in matrix.values()
        )
        return
    if scenario == "pinned":
        # Only the pinned run and generation count, even when a newer run exists.
        assert downloads == [
            ("250", keys["selected/dev/250-1"]),
            ("250", keys["empty/dev/250-1"]),
            ("250", keys["wrong-commit/dev/250-1"]),
        ]
        assert matrix["selected"]["baseline_key"] == keys["selected/dev/250-1"]
        assert matrix["selected"]["mode"] == "preselected"
        assert plans["empty"]["phases"] == {"prod": [], "experimental": []}
        assert matrix["wrong-commit"]["mode"] == "full"
        assert "expected producer commit" in summary
        return
    # The newest trusted run wins per bucket, then the newest attempt in that run.
    assert downloads == [
        ("250", selected),
        ("260", keys["empty/dev/260-1"]),
        ("250", keys["wrong-commit/dev/250-1"]),
    ]
    assert set(matrix) == {"selected", "missing", "main-only", "wrong-commit"}
    baseline = {
        "baseline_run_id": "250",
        "baseline_artifact_id": "22",
        "baseline_key": selected,
        "baseline_source_sha": older,
    }
    assert {key: matrix["selected"][key] for key in baseline} == baseline
    if scenario in {"trusted", "throttled"}:
        assert matrix["selected"]["mode"] == "preselected"
        assert plans["selected"]["phases"] == {
            "prod": ["tests/unit_tests/selected/test_case.py"],
            "experimental": ["tests/unit_tests/selected/test_case.py"],
        }
        assert plans["selected"]["baseline_source_sha"] == older
        assert "| 1 affected file(s), 0 mandatory | Testmon reselects |" in summary
    else:
        assert matrix["selected"]["mode"] == "full"
        assert "download failed | full bucket: no baseline | Testmon reselects |" in summary
    # A dev baseline with no affected tests skips the GPU entirely.
    assert plans["empty"]["phases"] == {"prod": [], "experimental": []}
    assert (
        f"| `{keys['empty/dev/260-1']}` (`{newer[:12]}`) | no affected tests | not allocated |"
        in summary
    )
    # Missing, main-only, and unverifiable artifacts run full; never silently skip.
    for name in ("missing", "main-only"):
        assert matrix[name]["mode"] == "full" and "baseline_key" not in matrix[name]
    assert matrix["wrong-commit"]["mode"] == "full"
    assert matrix["wrong-commit"]["baseline_key"] == keys["wrong-commit/dev/250-1"]
    assert "expected producer commit" in summary
    assert summary.count("no trusted `dev` artifact") == 2


def test_grouped_cpu_selection_rejects_targets_without_a_trusted_producer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unit_tests = tmp_path / "tests/unit_tests"
    unit_tests.mkdir(parents=True)
    (unit_tests / "testmon_cache.py").symlink_to(ROOT / "tests/unit_tests/testmon_cache.py")
    spec = importlib.util.spec_from_file_location(
        "select_release_unit_tests", ROOT / ".github/scripts/select_unit_tests.py"
    )
    assert spec is not None and spec.loader is not None
    selector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selector)
    monkeypatch.chdir(tmp_path)
    for key, value in {
        "BUCKETS": json.dumps([{"bucket": "tests/unit_tests/example/**/*.py"}]),
        "RECIPE_PLATFORM": "dgx_h100",
        "TARGET_BRANCH": "core_r0.16.0",
        "GITHUB_REPOSITORY": "NVIDIA/Megatron-LM",
        "GITHUB_RUN_ID": "1",
        "GITHUB_RUN_ATTEMPT": "1",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }.items():
        monkeypatch.setenv(key, value)

    def unexpected(*args):
        raise AssertionError(f"unexpected baseline access: {args}")

    monkeypatch.setattr(selector, "_actions", unexpected)
    monkeypatch.setattr(selector, "_gh", unexpected)
    with pytest.raises(subprocess.CalledProcessError):
        selector.main()
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("mismatch", [False, True], ids=["verified", "digest-mismatch"])
def test_selection_sdk_adapter_downloads_artifacts_from_other_runs(
    tmp_path: Path, mismatch: bool
) -> None:
    node = shutil.which("node") or ""
    if not node:
        pytest.skip("Adapter validation requires Node.js")
    script = _step("_unit-tests.yml", "select", "plan")["with"]["script"]
    client = script.split("const client = `", 1)[1].split("`;", 1)[0]
    modules = tmp_path / "testmon/node_modules/@actions"
    calls = tmp_path / "calls.jsonl"
    for package, body in (
        (
            "artifact",
            "class DefaultArtifactClient {\n"
            "  async downloadArtifact(id, options) {\n"
            "    record(['download', id, options]);\n"
            "    return {digestMismatch: process.env.TEST_MISMATCH === 'true'};\n"
            "  }\n"
            "  async uploadArtifact(...args) { record(['upload', ...args]); }\n"
            "}\n"
            "module.exports = {DefaultArtifactClient};\n",
        ),
        (
            "cache",
            "module.exports = {restoreCache: async (...args) => {\n"
            "  record(['restore', ...args]); return args[1] + '-matched';\n"
            "}};\n",
        ),
    ):
        (modules / package).mkdir(parents=True)
        (modules / package / "index.js").write_text(
            "const record = entry => require('node:fs').appendFileSync(\n"
            "  process.env.TEST_CALLS, JSON.stringify(entry) + '\\n');\n" + body
        )
    environment = {
        **os.environ,
        "RUNNER_TEMP": str(tmp_path),
        "GH_TOKEN": "token-value",
        "TEST_CALLS": str(calls),
        "TEST_MISMATCH": str(mismatch).lower(),
    }

    def adapter(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [node, "-e", client, *args],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
        )

    download = adapter("download", "13", "assets_dir/testmon", "250", "NVIDIA/Megatron-LM", "")
    assert (download.returncode != 0) is mismatch, download.stderr
    assert ("Artifact 13 digest mismatch" in download.stderr) is mismatch
    restored = adapter("restore", "assets_dir/testmon", "prefix-lookup-1-1", "prefix-", "key")
    assert restored.returncode == 0, restored.stderr
    assert (tmp_path / "key").read_text() == "prefix-lookup-1-1-matched"
    uploaded = adapter("upload", "plan-artifact", "plan.json", "plan-root")
    assert uploaded.returncode == 0, uploaded.stderr
    assert [json.loads(line) for line in calls.read_text().splitlines()] == [
        [
            "download",
            13,
            {
                "path": "assets_dir/testmon",
                "findBy": {
                    "token": "token-value",
                    "workflowRunId": 250,
                    "repositoryOwner": "NVIDIA",
                    "repositoryName": "Megatron-LM",
                },
            },
        ],
        ["restore", ["assets_dir/testmon"], "prefix-lookup-1-1", ["prefix-"]],
        ["upload", "plan-artifact", ["plan.json"], "plan-root"],
    ]


@pytest.mark.parametrize(
    ("base_ref", "ready", "use_cache_base", "prepares"),
    [
        ("main", "true", "", True),
        ("dev", "true", "", True),
        ("dev", "true", "false", False),
        ("main", "true", "false", False),
        ("dev", "", "", False),
        ("core_r0.16.0", "true", "", False),
    ],
)
def test_configure_prepares_baseline_checkouts_for_trusted_targets(
    base_ref: str, ready: str, use_cache_base: str, prepares: bool
) -> None:
    steps = yaml.safe_load((ROOT / ".github/workflows/cicd-main.yml").read_text())["jobs"][
        "configure"
    ]["steps"]
    checkout = next(
        step for step in steps if step.get("name") == "Checkout PR for Testmon baseline preparation"
    )
    prepare = next(step for step in steps if step.get("id") == "prepare-testmon-checkout")
    assert checkout["if"] == prepare["if"]
    base = "fromJSON(steps.get-pr-info.outputs.pr-info || '{}').base.ref"
    context = {
        "steps.unit-test-pr-files.outputs.ready": ready,
        "vars.UNIT_TESTMON_USE_CACHE_BASE": use_cache_base,
        "base": base_ref,
    }
    assert _evaluate(prepare["if"].replace(base, "context['base']"), context) is prepares
    # The producer lookup follows the PR target: dev pins a trusted dev producer run.
    assert prepare["env"]["TARGET_BRANCH"] == "${{ " + base + " }}"
    assert '--target-branch "$TARGET_BRANCH"' in prepare["run"]
