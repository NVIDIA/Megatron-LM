# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bucket shards (recipe ``shards: N``) run each of a bucket's tests in exactly one CI job."""

import ast
import copy
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
UNIT_TESTS = ROOT / "tests/unit_tests"


def _load(name: str, path: Path):
    """Import a tests/unit_tests helper by path, without the GPU test package.

    Args:
        name: Module name to register, as the helpers' flat imports expect.
        path: Source file.

    Returns:
        The imported module.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


shard_selection = _load("shard_selection", UNIT_TESTS / "shard_selection.py")
testmon_cache = _load("testmon_cache", UNIT_TESTS / "testmon_cache.py")
select_unit_tests = _load("select_unit_tests", ROOT / ".github/scripts/select_unit_tests.py")

SYNTHETIC_TESTS = {
    "tests/test_alpha.py": (
        "import pytest\n\n"
        "@pytest.mark.parametrize('value', range(40))\n"
        "def test_param(value):\n    pass\n\n"
        "def test_plain():\n    pass\n\n"
        "@pytest.mark.experimental\n"
        "@pytest.mark.parametrize('value', range(7))\n"
        "def test_experimental(value):\n    pass\n"
    ),
    "tests/test_beta.py": (
        "import pytest\n\n"
        "class TestBeta:\n"
        "    @pytest.mark.parametrize('size,dtype', [(s, d) for s in (1, 2, 4, 8) for d in 'ab'])\n"
        "    def test_matrix(self, size, dtype):\n        pass\n\n"
        "    def test_single(self):\n        pass\n\n"
        "def test_module_level():\n    pass\n"
    ),
}


def _assert_partition(universe, shards) -> None:
    """Require that the shards together hold every test of the universe exactly once.

    Args:
        universe: Every node id the shards must cover.
        shards: One collection of node ids per shard.

    Raises:
        AssertionError: Naming the overlapping or missing node ids.
    """
    owners = {}
    for index, shard in enumerate(shards):
        for nodeid in shard:
            owners.setdefault(nodeid, []).append(index)
    overlap = sorted(nodeid for nodeid, indices in owners.items() if len(indices) > 1)
    gap = sorted(set(universe) - set(owners))
    extra = sorted(set(owners) - set(universe))
    assert not overlap, f"tests in more than one shard: {overlap}"
    assert not gap, f"tests in no shard: {gap}"
    assert not extra, f"tests outside the bucket: {extra}"


def _items(nodeids):
    """Wrap node ids as the minimal collected items shard_selection reads.

    Args:
        nodeids: Node ids in collection order.

    Returns:
        Objects with a ``nodeid`` attribute.
    """
    return [SimpleNamespace(nodeid=nodeid) for nodeid in nodeids]


def _nodeids(items):
    """Return the node ids of items.

    Args:
        items: Objects with a ``nodeid`` attribute.

    Returns:
        Their node ids, in order.
    """
    return [item.nodeid for item in items]


def _synthetic_nodeids():
    """Node ids shaped like the sharded buckets': files, classes and parametrizations.

    Returns:
        A list of distinct node ids.
    """
    return [
        f"tests/unit_tests/ssm/test_{name}.py::{family}[{value}-{flag}]"
        for name in ("fusion", "delta")
        for family in ("test_layout", "TestModule::test_parity")
        for value in range(37)
        for flag in ("True", "False")
    ]


@pytest.mark.parametrize("count", [1, 2, 3, 5])
def test_bucket_shards_partition_the_bucket(count):
    """Every node id of a bucket lands in exactly one of N shards, in collection order."""
    nodeids = _synthetic_nodeids()
    shards = [
        _nodeids(shard_selection.select_bucket_shard(_items(nodeids), f"{number}/{count}"))
        for number in range(1, count + 1)
    ]
    _assert_partition(nodeids, shards)
    assert all(shards), "every shard of this bucket holds tests"
    for shard in shards:
        assert shard == [nodeid for nodeid in nodeids if nodeid in set(shard)], "order kept"


def test_one_shard_equals_no_sharding():
    """``shards: 1`` and no shard keep the whole bucket."""
    items = _items(_synthetic_nodeids())
    assert shard_selection.select_bucket_shard(items, "1/1") == items
    assert shard_selection.select_bucket_shard(items, "") == items
    assert shard_selection.parse_bucket_shard("") is None


@pytest.mark.parametrize("value", ["0/2", "3/2", "1/0", "1", "a/b", "01/2", "1/2/3", " 1/2"])
def test_invalid_bucket_shards_are_rejected(value):
    """Malformed or out-of-range shards fail instead of running a wrong subset."""
    with pytest.raises(ValueError, match="invalid bucket shard"):
        shard_selection.parse_bucket_shard(value)


def test_a_shard_of_selected_tests_is_the_selection_within_that_shard():
    """Testmon runs selected node ids; each must stay in the shard that owns it in the bucket."""
    nodeids = _synthetic_nodeids()
    selected = nodeids[5::7]
    for number in (1, 2):
        whole = _nodeids(shard_selection.select_bucket_shard(_items(nodeids), f"{number}/2"))
        subset = _nodeids(shard_selection.select_bucket_shard(_items(selected), f"{number}/2"))
        assert subset == [nodeid for nodeid in selected if nodeid in set(whole)]


def _hash_split(collection, number):
    """Shard ``number`` of 2 by node-id hash (shard_selection.py).

    Args:
        collection: Collected node ids.
        number: Shard number, 1 or 2.

    Returns:
        The node ids the shard keeps.
    """
    return _nodeids(shard_selection.select_bucket_shard(_items(collection), f"{number}/2"))


def _positional_split(collection, number):
    """Shard ``number`` of 2 by collection position: the naive alternative to hashing.

    Args:
        collection: Collected node ids.
        number: Shard number, 1 or 2.

    Returns:
        Every second node id, starting at position ``number - 1``.
    """
    return [nodeid for index, nodeid in enumerate(collection) if index % 2 == number - 1]


def _selective_runs(split, nodeids, affected):
    """Simulate a selective run of a two-shard bucket.

    Each job's baseline holds the tests its shard owns, Testmon selects the affected ones
    among them, and the job's launch over those node ids applies the shard split again.

    Args:
        split: The shard split, ``split(collection, number) -> kept node ids``.
        nodeids: The whole bucket.
        affected: The tests a change affects.

    Returns:
        The node ids each job runs.
    """
    owned = [set(split(nodeids, number)) for number in (1, 2)]
    return [
        split([nodeid for nodeid in affected if nodeid in owned[number - 1]], number)
        for number in (1, 2)
    ]


def test_partition_check_catches_overlap_gap_and_positional_drift():
    """Control: the partition check fails on overlapping, missing and positional splits.

    A positional split partitions one fixed collection, but a launch over Testmon's selected
    node ids collects fewer tests, so positions shift and the launch drops tests it owns.
    """
    nodeids = _synthetic_nodeids()
    half = len(nodeids) // 2
    with pytest.raises(AssertionError, match="more than one shard"):
        _assert_partition(nodeids, [nodeids[: half + 1], nodeids[half:]])
    with pytest.raises(AssertionError, match="in no shard"):
        _assert_partition(nodeids, [nodeids[:half], nodeids[half + 1 :]])

    affected = nodeids[1::3]
    with pytest.raises(AssertionError, match="in no shard"):
        _assert_partition(affected, _selective_runs(_positional_split, nodeids, affected))
    _assert_partition(affected, _selective_runs(_hash_split, nodeids, affected))


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A pytest project whose conftest runs the real unit-test collection hook.

    The hook is copied verbatim from tests/unit_tests/conftest.py, which imports the GPU stack
    and cannot load here.
    """
    source = (UNIT_TESTS / "conftest.py").read_text()
    hook = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "pytest_collection_modifyitems"
    )
    lines = source.splitlines()[hook.decorator_list[0].lineno - 1 : hook.end_lineno]
    (tmp_path / "conftest.py").write_text(
        "import os\n\nimport pytest\nfrom shard_selection import keep_shards, record_kept_tests\n\n\n"
        + "\n".join(lines)
        + "\n"
    )
    shutil.copyfile(UNIT_TESTS / "shard_selection.py", tmp_path / "shard_selection.py")
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    experimental: test marker\n")
    for relative, content in SYNTHETIC_TESTS.items():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(content)
    return tmp_path


def _collect(project: Path, *args: str, rank: int = 0, **environment: str) -> list[str]:
    """Collect the synthetic tests as one rank of a launch does, and return the kept node ids.

    Args:
        project: The synthetic project.
        *args: pytest arguments (targets, markers).
        rank: The simulated torchrun rank.
        **environment: Shard variables (UNIT_TEST_BUCKET_SHARD, UNIT_TEST_SHARD).

    Returns:
        The node ids pytest kept, in collection order.
    """
    base = {
        key: value
        for key, value in os.environ.items()
        if key not in ("UNIT_TEST_BUCKET_SHARD", "UNIT_TEST_SHARD", "PYTEST_ADDOPTS")
    }
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--collect-only", "-p", "no:cacheprovider"]
        + ["-c", "pytest.ini", *args],
        cwd=project,
        env={
            **base,
            "PYTHONPATH": str(project),
            "PYTHONHASHSEED": str(1000 + rank),
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": "4",
            **environment,
        },
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode in (0, 5), result.stdout + result.stderr
    return [line for line in result.stdout.splitlines() if "::" in line]


def test_pytest_keeps_the_same_shard_on_every_rank(project):
    """Ranks with different RANK and hash seeds keep identical tests, in the same order."""
    for number in (1, 2):
        per_rank = [
            _collect(project, "tests", rank=rank, UNIT_TEST_BUCKET_SHARD=f"{number}/2")
            for rank in range(4)
        ]
        assert per_rank[0], "shard is empty"
        assert all(nodeids == per_rank[0] for nodeids in per_rank), "ranks disagree"


def test_pytest_one_shard_collects_the_whole_bucket(project):
    """Under pytest, shard 1/1 collects exactly what an unsharded launch collects."""
    assert _collect(project, "tests", UNIT_TEST_BUCKET_SHARD="1/1") == _collect(project, "tests")


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize(
    "marker", ["not experimental", "experimental"], ids=["prod-phase", "experimental-phase"]
)
def test_pytest_shards_partition_each_phase_with_packing(project, count, marker):
    """The prod and experimental phases, each also split into two packed launches."""
    bucket = _collect(project, "tests", "-m", marker)
    assert bucket
    shards = [
        _collect(
            project,
            "tests",
            "-m",
            marker,
            UNIT_TEST_BUCKET_SHARD=f"{number}/{count}",
            UNIT_TEST_SHARD=f"{packed}/2",
        )
        for number in range(1, count + 1)
        for packed in range(2)
    ]
    _assert_partition(bucket, shards)


def test_pytest_shard_of_testmon_selected_node_ids(project):
    """Testmon's selected and mandatory targets keep the bucket shard's tests among them."""
    bucket = _collect(project, "tests")
    selected = [nodeid for nodeid in bucket[3::5] if nodeid.startswith("tests/test_alpha.py")]
    mandatory = "tests/test_beta.py"
    expected = selected + [nodeid for nodeid in bucket if nodeid.startswith(mandatory)]
    shards = []
    for number in (1, 2):
        owned = set(_collect(project, "tests", UNIT_TEST_BUCKET_SHARD=f"{number}/2"))
        kept = _collect(project, *selected, mandatory, UNIT_TEST_BUCKET_SHARD=f"{number}/2")
        assert set(kept) <= owned
        shards.append(kept)
    _assert_partition(expected, shards)


def _resolve_bucket_shard(tmp_path: Path, flag: str = "", file_content=None):
    """Run run_ci_test.sh's resolve_bucket_shard and report the exported shard.

    Args:
        tmp_path: Working directory, where the shard file lives.
        flag: A value given by --bucket-shard (UNIT_TEST_BUCKET_SHARD before resolution).
        file_content: Content of the shard file the CI action writes, or None for no file.

    Returns:
        The completed process; stdout ends with the shard a pytest child process sees.
    """
    source = (UNIT_TESTS / "run_ci_test.sh").read_text()
    function = "resolve_bucket_shard() {" + source.split("resolve_bucket_shard() {", 1)[1]
    function = function.split("\n}\n", 1)[0] + "\n}"
    shard_file = tmp_path / "assets_dir/unit-test-shard"
    if file_content is not None:
        shard_file.parent.mkdir(parents=True, exist_ok=True)
        shard_file.write_text(file_content)
    script = "\n".join(
        (
            "set -euo pipefail",
            "usage() { echo usage; exit 1; }",
            "BUCKET=tests/unit_tests/ssm/test_example.py",
            f"UNIT_TEST_BUCKET_SHARD='{flag}'",
            "UNIT_TEST_BUCKET_SHARD_FILE=assets_dir/unit-test-shard",
            function,
            "resolve_bucket_shard",
            "bash -c 'echo \"child=${UNIT_TEST_BUCKET_SHARD}\"'",
        )
    )
    return subprocess.run(
        ["bash"], input=script, cwd=tmp_path, text=True, capture_output=True, timeout=10
    )


@pytest.mark.parametrize(
    ("flag", "file_content", "expected"),
    [
        ("", None, ""),
        ("", "2/2\n", "2/2"),
        ("1/2", "2/2\n", "1/2"),
        ("", "", ""),
        ("1/1", None, "1/1"),
    ],
    ids=["unsharded", "from-ci-file", "flag-wins", "empty-file", "single-shard"],
)
def test_run_ci_test_exports_the_bucket_shard(tmp_path, flag, file_content, expected):
    """run_ci_test.sh takes the shard from --bucket-shard or the CI file and exports it."""
    result = _resolve_bucket_shard(tmp_path, flag, file_content)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1] == f"child={expected}"


@pytest.mark.parametrize("value", ["0/2", "3/2", "2", "1/2 "])
def test_run_ci_test_rejects_invalid_bucket_shards(tmp_path, value):
    """run_ci_test.sh stops on a malformed shard from the CI file."""
    result = _resolve_bucket_shard(tmp_path, file_content=value)
    assert result.returncode != 0
    assert "invalid bucket shard" in result.stdout


def test_testmon_baselines_are_per_shard():
    """Each shard has its own Testmon key; unsharded buckets keep their existing key."""
    bucket = "tests/unit_tests/ssm/test_example.py"
    unsharded = testmon_cache.cache_identity(ROOT, bucket, "dgx_h100")
    legacy_hash = hashlib.sha256(bucket.encode()).hexdigest()[:16]
    assert unsharded["cache_prefix"] == f"unit-testmon-v1-main-dgx_h100-{legacy_hash}-"
    assert "shard" not in unsharded["compatibility"]
    shards = [
        testmon_cache.cache_identity(ROOT, bucket, "dgx_h100", shard=f"{number}/2")
        for number in (1, 2)
    ]
    prefixes = [identity["cache_prefix"] for identity in [unsharded, *shards]]
    assert len(set(prefixes)) == 3
    assert not any(a != b and b.startswith(a) for a in prefixes for b in prefixes)
    assert [identity["compatibility"]["shard"] for identity in shards] == ["1/2", "2/2"]
    for value in ("0/2", "3/2", "x"):
        with pytest.raises(ValueError, match="bucket shard"):
            testmon_cache.cache_identity(ROOT, bucket, "dgx_h100", shard=value)


def test_a_shard_assignment_change_invalidates_only_shard_baselines(tmp_path):
    """shard_selection.py is in a shard's compatibility contract, not an unsharded bucket's."""
    for relative in (*testmon_cache.COMPATIBILITY_FILES, *testmon_cache.SHARD_COMPATIBILITY_FILES):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, tmp_path / relative)
    bucket = "tests/unit_tests/ssm/test_example.py"

    def identities():
        """Return the unsharded and shard 1/2 identities of the bucket in the tree."""
        return [
            testmon_cache.cache_identity(tmp_path, bucket, "dgx_h100", shard=shard)
            for shard in ("", "1/2")
        ]

    unsharded, sharded = identities()
    assert "tests/unit_tests/shard_selection.py" not in unsharded["compatibility"]["inputs"]
    assert "tests/unit_tests/shard_selection.py" in sharded["compatibility"]["inputs"]
    shard_selection_copy = tmp_path / "tests/unit_tests/shard_selection.py"
    shard_selection_copy.write_text(shard_selection_copy.read_text() + "\n")
    unchanged, changed = identities()
    assert unchanged == unsharded
    assert changed["cache_prefix"] == sharded["cache_prefix"]
    assert changed["compatibility"] != sharded["compatibility"]


def test_cpu_plans_are_bound_to_their_shard(tmp_path):
    """A CPU-selected plan only prepares the GPU run of the shard it was selected for."""
    testmon_plan = _load("testmon_plan", UNIT_TESTS / "testmon_plan.py")
    bucket = "tests/unit_tests/ssm/test_example.py"
    plan = {
        "schema": 1,
        "source_sha": "a" * 40,
        "bucket": bucket,
        "platform": "dgx_h100",
        "shard": "1/2",
        "mode": "selected",
        "phases": {"prod": [bucket], "experimental": []},
        "mandatory_files": [],
    }
    testmon_plan.prepare(plan, tmp_path, bucket, "dgx_h100", "a" * 40, shard="1/2")
    selected = (tmp_path / ".testmon-work/prod/selected-tests").read_text().splitlines()
    assert selected == [bucket]
    for shard in ("2/2", ""):
        with pytest.raises(ValueError, match="does not match"):
            testmon_plan.prepare(plan, tmp_path, bucket, "dgx_h100", "a" * 40, shard=shard)
    unsharded = {key: value for key, value in plan.items() if key != "shard"}
    with pytest.raises(ValueError, match="does not match"):
        testmon_plan.prepare(unsharded, tmp_path, bucket, "dgx_h100", "a" * 40, shard="1/2")
    testmon_plan.prepare(unsharded, tmp_path, bucket, "dgx_h100", "a" * 40)


def _cpu_plan(
    bucket: str,
    shard: str = "",
    mode: str = "selected",
    files=(),
    mandatory=(),
    platform: str = "dgx_h100",
) -> dict:
    """Build a CPU plan as testmon_plan.select returns it.

    Args:
        bucket: The recipe bucket.
        shard: The bucket shard ``"<k>/<N>"``, or an empty string for an unsharded bucket.
        mode: ``selected`` or ``full``.
        files: Files the baseline selects, the same in every phase as select() plans them.
        mandatory: Mandatory files of the selection.
        platform: The recipe platform.

    Returns:
        The plan; a full plan has no phases, no mandatory files and a cache-miss reason.
    """
    plan = {
        "schema": 1,
        "source_sha": "a" * 40,
        "bucket": bucket,
        "platform": platform,
        "mode": mode,
        "reason": "no valid compatible main baseline",
        "phases": {},
    }
    if shard:
        plan["shard"] = shard
    if mode == "selected":
        plan.update(
            reason="selected on CPU from the compatible main baseline",
            phases={"prod": list(files), "experimental": list(files)},
            mandatory_files=list(mandatory),
        )
    return plan


def _restored(plans, generation: str = "100-1") -> list:
    """Pair each plan with the main generation of the baseline its entry restored.

    Args:
        plans: CPU plans, or None for an entry without one.
        generation: The restored generation of every entry.

    Returns:
        ``(plan, generation)`` per plan, as select_unit_tests.combine_shard_plans takes them.
    """
    return [(plan, generation) for plan in plans]


PLAN_IDENTITY = ("schema", "source_sha", "bucket", "platform", "shard")


def test_shards_of_a_bucket_select_the_union_of_their_files():
    """A shard whose own baseline selects nothing is not skipped when another shard selects."""
    bucket = "tests/unit_tests/a2a_overlap/test_schedule_chunk_1f1b.py"
    helper_test = "tests/unit_tests/test_f.py"
    plans = [
        _cpu_plan(bucket, "1/2", files=[helper_test], mandatory=[bucket]),
        _cpu_plan(bucket, "2/2"),
    ]
    originals = copy.deepcopy(plans)
    assert not select_unit_tests._has_tests(plans[1])

    combined = select_unit_tests.combine_shard_plans(_restored(plans))

    assert plans == originals, "combining must not change the selector's plans"
    for plan, original in zip(combined, originals):
        assert plan == {
            **original,
            "reason": f"{original['reason']}; files combined across the bucket's 2 shards",
            "phases": {"prod": [helper_test], "experimental": [helper_test]},
            "mandatory_files": [bucket],
        }
        assert select_unit_tests._has_tests(plan)
    nothing = select_unit_tests.combine_shard_plans(
        _restored([_cpu_plan(bucket, f"{number}/2") for number in (1, 2)])
    )
    assert not any(select_unit_tests._has_tests(plan) for plan in nothing)


def test_shard_plans_combine_every_phase_that_any_shard_selected_in():
    """Each phase holds the sorted union of the files the shards selected in it."""
    bucket = "tests/unit_tests/a2a_overlap/test_schedule_chunk_1f1b.py"
    plans = [
        {**_cpu_plan(bucket, "1/2"), "phases": {"prod": ["tests/c.py", "tests/a.py"]}},
        {
            **_cpu_plan(bucket, "2/2"),
            "phases": {"prod": ["tests/b.py", "tests/a.py"], "experimental": ["tests/d.py"]},
        },
    ]
    combined = select_unit_tests.combine_shard_plans(_restored(plans))
    expected = {"prod": ["tests/a.py", "tests/b.py", "tests/c.py"], "experimental": ["tests/d.py"]}
    assert [plan["phases"] for plan in combined] == [expected, expected]


@pytest.mark.parametrize("missing_generation", ["", "100-1"], ids=["cache-miss", "unusable"])
def test_a_full_shard_makes_every_shard_of_its_bucket_full(missing_generation):
    """Without one shard's baseline, the other shards' dependency knowledge is incomplete."""
    bucket = "tests/unit_tests/a2a_overlap/test_schedule_chunk_1f1b.py"
    missing = _cpu_plan(bucket, "2/3", mode="full")
    plans = [
        _cpu_plan(bucket, "1/3", files=[bucket], mandatory=[bucket]),
        missing,
        _cpu_plan(bucket, "3/3"),
    ]
    combined = select_unit_tests.combine_shard_plans(
        [(plans[0], "100-1"), (missing, missing_generation), (plans[2], "100-1")]
    )
    assert combined[1] is missing
    for plan, original in zip(combined[::2], plans[::2]):
        assert plan == {
            **{key: original[key] for key in PLAN_IDENTITY},
            "mode": "full",
            "reason": (
                "another shard of the bucket has no usable baseline, so dependency knowledge is "
                "incomplete (2/3: no valid compatible main baseline)"
            ),
            "phases": {},
        }
        assert select_unit_tests._has_tests(plan)


def test_shards_that_restored_different_generations_are_all_full():
    """Shard baselines of different main commits do not add up to the bucket's dependencies."""
    bucket = "tests/unit_tests/a2a_overlap/test_schedule_chunk_1f1b.py"
    plans = [_cpu_plan(bucket, "1/2", files=[bucket], mandatory=[bucket]), _cpu_plan(bucket, "2/2")]
    combined = select_unit_tests.combine_shard_plans([(plans[0], "200-1"), (plans[1], "100-1")])
    for plan, original in zip(combined, plans):
        assert plan == {
            **{key: original[key] for key in PLAN_IDENTITY},
            "mode": "full",
            "reason": (
                "shards restored baselines from different main generations, so their dependency "
                "knowledge does not combine (1/2: 200-1; 2/2: 100-1)"
            ),
            "phases": {},
        }
    same = select_unit_tests.combine_shard_plans(_restored(plans, "200-1"))
    assert [plan["mode"] for plan in same] == ["selected", "selected"]


def test_unsharded_plans_and_other_buckets_pass_through_unchanged():
    """Only the shards of one bucket on one platform are combined with each other."""
    sharded = "tests/unit_tests/a2a_overlap/test_schedule_chunk_1f1b.py"
    other = "tests/unit_tests/ssm/test_example.py"
    unsharded = [
        _cpu_plan("tests/unit_tests/test_selected.py", files=["tests/unit_tests/test_selected.py"]),
        _cpu_plan("tests/unit_tests/test_empty.py"),
        _cpu_plan("tests/unit_tests/test_full.py", mode="full"),
        None,
    ]
    plans = [
        *unsharded,
        _cpu_plan(sharded, "1/2", files=[sharded]),
        _cpu_plan(sharded, "2/2"),
        _cpu_plan(other, "1/2"),
        _cpu_plan(other, "2/2", platform="dgx_gb200", files=[other]),
        _cpu_plan(other, "2/2"),
    ]
    combined = select_unit_tests.combine_shard_plans(_restored(plans))
    assert all(after is before for after, before in zip(combined, unsharded))
    assert [plan["phases"]["prod"] for plan in combined[4:6]] == [[sharded], [sharded]]
    assert [plan["phases"]["prod"] for plan in combined[6:]] == [[], [other], []]
    assert select_unit_tests.combine_shard_plans([]) == []


def _testmon(project: Path, cache: Path, mode: str, shard: str) -> subprocess.CompletedProcess:
    """Run the CI Testmon wrapper as rank 0 of a one-rank launch of one bucket shard.

    Args:
        project: The synthetic project.
        cache: The shard's Testmon cache directory.
        mode: ``baseline`` or ``select``.
        shard: The bucket shard, ``"<k>/<N>"``.

    Returns:
        The completed wrapper process.
    """
    return subprocess.run(
        [sys.executable, str(UNIT_TESTS / "testmon_selector.py"), "--mode", mode]
        + ["--cache-dir", str(cache), "--phase", "prod", "--", "-q", "-c", "pytest.ini", "tests"],
        cwd=project,
        env={
            **os.environ,
            "RANK": "0",
            "WORLD_SIZE": "1",
            "PYTHONPATH": str(project),
            "PYTHONDONTWRITEBYTECODE": "1",
            "UNIT_TEST_BUCKET_SHARD": shard,
        },
        text=True,
        capture_output=True,
        timeout=120,
    )


def test_testmon_baselines_and_selections_stay_within_their_shard(project, tmp_path):
    """Each shard records its own tests, then selects affected and new tests it owns."""
    pytest.importorskip("testmon")
    (project / "app.py").write_text("def scale(value):\n    return value * 2\n")
    (project / "tests/test_app.py").write_text(
        "import pytest\nfrom app import scale\n\n"
        "@pytest.mark.parametrize('value', range(12))\n"
        "def test_scale(value):\n    assert scale(value) == 2 * value\n"
    )
    caches = {number: tmp_path / f"cache-{number}" for number in (1, 2)}
    for number, cache in caches.items():
        result = _testmon(project, cache, "baseline", f"{number}/2")
        assert result.returncode == 0, result.stdout + result.stderr

    (project / "app.py").write_text("def scale(value):\n    return 2 * value\n")
    (project / "tests/test_new.py").write_text(
        "import pytest\n\n@pytest.mark.parametrize('value', range(6))\n"
        "def test_new(value):\n    pass\n"
    )
    selections = []
    for number, cache in caches.items():
        result = _testmon(project, cache, "select", f"{number}/2")
        assert result.returncode == 0, result.stdout + result.stderr
        selected = (cache / ".testmon-work/prod/rank-0/selected-tests").read_text().splitlines()
        owned = _collect(project, "tests", UNIT_TEST_BUCKET_SHARD=f"{number}/2")
        assert set(selected) <= set(owned), "a shard selected another shard's test"
        selections.append(selected)
    affected = [
        nodeid
        for nodeid in _collect(project, "tests")
        if nodeid.startswith(("tests/test_app.py", "tests/test_new.py"))
    ]
    assert len(affected) == 18
    _assert_partition(affected, selections)


def test_a_helper_added_case_runs_in_the_shard_whose_baseline_misses_the_helper(project, tmp_path):
    """An imported helper adds a parameter case to a shard whose baseline does not link it.

    Only the other shard runs a test that calls the helper, so only its baseline selects the
    test file, and its job deselects the new case. Alone, the owning shard plans nothing and
    is skipped; combined, it plans the file and its Testmon run selects the case as new.
    """
    pytest.importorskip("testmon")
    testmon_plan = _load("testmon_plan", UNIT_TESTS / "testmon_plan.py")
    new_case = "tests/test_param.py::test_case[4]"
    owner = shard_selection.bucket_shard_of(new_case, 2)
    knower = 3 - owner
    helper_test = next(
        f"test_values_{index}"
        for index in range(100)
        if shard_selection.bucket_shard_of(f"tests/test_param.py::test_values_{index}", 2) == knower
    )
    values = [value for value in range(22) if value != 4]
    (project / "cases.py").write_text(f"def values():\n    return {values!r}\n")
    (project / "tests/test_param.py").write_text(
        "import pytest\nfrom cases import values\n\n"
        "@pytest.mark.parametrize('value', values())\n"
        "def test_case(value):\n    assert value != 4\n\n"
        f"def {helper_test}():\n    assert len(set(values())) == len(values())\n"
    )
    caches = {number: tmp_path / f"cache-{number}" for number in (1, 2)}
    for number, cache in caches.items():
        result = _testmon(project, cache, "baseline", f"{number}/2")
        assert result.returncode == 0, result.stdout + result.stderr

    (project / "cases.py").write_text(f"def values():\n    return {sorted([*values, 4])!r}\n")
    test_files = {str(path.relative_to(project)) for path in project.glob("tests/test_*.py")}
    plans = [
        _cpu_plan(
            "tests/**/*.py",
            f"{number}/2",
            files=sorted(
                testmon_plan._select_phase(project, cache / "prod/.testmondata", test_files)
            ),
        )
        for number, cache in caches.items()
    ]
    assert plans[knower - 1]["phases"]["prod"] == ["tests/test_param.py"]
    assert not select_unit_tests._has_tests(plans[owner - 1]), "control: the owner plans nothing"

    combined = select_unit_tests.combine_shard_plans(_restored(plans))
    assert [plan["phases"]["prod"] for plan in combined] == [["tests/test_param.py"]] * 2
    assert all(select_unit_tests._has_tests(plan) for plan in combined)
    gpu_selections = {}
    for number, cache in caches.items():
        result = _testmon(project, cache, "select", f"{number}/2")
        assert result.returncode == 0, result.stdout + result.stderr
        selection = cache / ".testmon-work/prod/rank-0/selected-tests"
        gpu_selections[number] = selection.read_text().splitlines()
    assert gpu_selections[owner] == [new_case]
    assert gpu_selections[knower] == [f"tests/test_param.py::{helper_test}"]


def _owned_test_names(prefix: str, number: int, count: int) -> list[str]:
    """Name tests of tests/test_f.py that bucket shard ``number`` of 2 owns.

    Args:
        prefix: Prefix of the test function names.
        number: The owning shard.
        count: How many names to return.

    Returns:
        ``count`` names ``<prefix>_<index>`` whose node ids hash to the shard.
    """
    names = (f"{prefix}_{index}" for index in range(10000))
    return [
        name
        for name in names
        if shard_selection.bucket_shard_of(f"tests/test_f.py::{name}", 2) == number
    ][:count]


def test_shard_baselines_of_different_main_generations_skip_no_shard(project, tmp_path):
    """Shards whose baselines come from different main commits get full plans.

    Shard 2's baseline predates a test it owns, which calls a helper the PR changes, so it
    holds only shard 1's placeholders for the file; shard 1's newer baseline holds the new test
    as a placeholder. Both plan nothing, though one baseline of the newer commit selects the
    file. Their different generations make both plans full, and shard 2's Testmon run selects
    the test as new.
    """
    pytest.importorskip("testmon")
    testmon_plan = _load("testmon_plan", UNIT_TESTS / "testmon_plan.py")
    old_tests = _owned_test_names("test_old", 1, 3)
    new_test = _owned_test_names("test_new", 2, 1)[0]
    (project / "helper.py").write_text("def helper():\n    return 1\n")
    older = "".join(f"def {name}():\n    pass\n\n" for name in old_tests)
    (project / "tests/test_f.py").write_text(older)
    caches = {
        shard: tmp_path / f"cache-{shard.replace('/', '-') or 'unsharded'}"
        for shard in ("1/2", "2/2", "")
    }
    assert _testmon(project, caches["2/2"], "baseline", "2/2").returncode == 0
    (project / "tests/test_f.py").write_text(
        older + f"def {new_test}():\n    from helper import helper\n    assert helper() == 1\n"
    )
    for shard in ("1/2", ""):
        result = _testmon(project, caches[shard], "baseline", shard)
        assert result.returncode == 0, result.stdout + result.stderr

    (project / "helper.py").write_text("def helper():\n    return 2\n")
    test_files = {str(path.relative_to(project)) for path in project.glob("tests/test_*.py")}

    def selected(shard):
        """Return the files the shard's baseline selects, as the CPU planner does."""
        database = caches[shard] / "prod/.testmondata"
        return sorted(testmon_plan._select_phase(project, database, test_files))

    assert selected("") == ["tests/test_f.py"], "control: one baseline of the newer commit"
    plans = [_cpu_plan("tests/**/*.py", shard, files=selected(shard)) for shard in ("1/2", "2/2")]
    same = select_unit_tests.combine_shard_plans(_restored(plans))
    assert not any(select_unit_tests._has_tests(plan) for plan in same), "control: both skipped"

    combined = select_unit_tests.combine_shard_plans([(plans[0], "200-1"), (plans[1], "100-1")])
    assert [plan["mode"] for plan in combined] == ["full", "full"]
    assert all(select_unit_tests._has_tests(plan) for plan in combined)
    result = _testmon(project, caches["2/2"], "select", "2/2")
    assert result.returncode == 0, result.stdout + result.stderr
    selection = caches["2/2"] / ".testmon-work/prod/rank-0/selected-tests"
    assert selection.read_text().splitlines() == [f"tests/test_f.py::{new_test}"]


def _bucket_shard_run(project: Path, function: str, bucket: str, shard: str):
    """Run run_ci_test.sh's full or baseline function on the synthetic project.

    The real function, start_bucket_shard_records and check_bucket_shard_ran run; the launches
    are stubbed by a pytest collection of the targets, which runs the real collection hook.

    Args:
        project: The synthetic project.
        function: ``run_full_tests`` or ``run_baseline_tests``.
        bucket: The bucket, as a pytest target.
        shard: The bucket shard, or an empty string.

    Returns:
        The completed bash process.
    """
    source = (UNIT_TESTS / "run_ci_test.sh").read_text()

    def extract(name):
        """Return the source of one run_ci_test.sh function."""
        body = source.split(f"\n{name}() {{", 1)[1].split("\n}\n", 1)[0]
        return f"{name}() {{{body}\n}}"

    collect = (
        '"$TEST_PYTHON" -m pytest -q --collect-only -p no:cacheprovider -c pytest.ini "$@" '
        "|| [[ $? -eq 5 ]]"
    )
    script = "\n".join(
        (
            "set -euo pipefail",
            f"collect() {{ {collect}; }}",
            'run_bucket() { collect "${UNIT_TARGETS[@]}"; }',
            'run_testmon_phase() { collect "${@: -1}"; }',
            "coverage() { :; }",
            "write_testmon_summary() { echo \"summary: $1\"; }",
            "TAG=latest UNIT_TEST_REPEAT=1 MARKER_ARG='not flaky' IGNORE_ARGS=() COVERAGE_FILE=.coverage",
            f"BUCKET='{bucket}' UNIT_TESTMON_CACHE_DIR=cache",
            f"export UNIT_TEST_BUCKET_SHARD='{shard}'",
            *(
                extract(name)
                for name in (
                    "start_bucket_shard_records",
                    "check_bucket_shard_ran",
                    "run_full_tests",
                    "run_baseline_tests",
                )
            ),
            function,
            "echo completed",
        )
    )
    return subprocess.run(
        ["bash"],
        input=script,
        cwd=project,
        env={**os.environ, "TEST_PYTHON": sys.executable, "PYTHONPATH": str(project)},
        text=True,
        capture_output=True,
        timeout=60,
    )


@pytest.mark.parametrize("function", ["run_full_tests", "run_baseline_tests"])
def test_a_full_or_baseline_run_of_an_empty_bucket_shard_fails(project, function):
    """A shard whose bucket has fewer tests than shards fails instead of passing silently."""
    bucket = "tests/test_alpha.py::test_plain"
    owner = shard_selection.bucket_shard_of(bucket, 2)
    empty = 3 - owner
    result = _bucket_shard_run(project, function, bucket, f"{empty}/2")
    assert result.returncode != 0
    assert f"shard {empty}/2 of {bucket} ran no tests" in result.stderr
    assert "completed" not in result.stdout
    for shard in (f"{owner}/2", ""):
        result = _bucket_shard_run(project, function, bucket, shard)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.rstrip().endswith("completed")


def test_selective_runs_keep_empty_selections_legitimate():
    """Only full and baseline runs check for an empty shard; Testmon selections may be empty."""
    source = (UNIT_TESTS / "run_ci_test.sh").read_text()

    def body(name):
        """Return the body of one run_ci_test.sh function."""
        return source.split(f"\n{name}() {{", 1)[1].split("\n}\n", 1)[0]

    for name in ("run_full_tests", "run_baseline_tests"):
        assert "start_bucket_shard_records" in body(name)
        assert "check_bucket_shard_ran" in body(name)
    for name in ("run_enforced_tests", "run_selected_phase", "run_bucket", "run_testmon_phase"):
        assert "check_bucket_shard_ran" not in body(name)
        assert "start_bucket_shard_records" not in body(name)
    assert "UNIT_TEST_BUCKET_SHARD_RECORDS=" not in source.split("\nrun_full_tests() {", 1)[1]


@pytest.mark.parametrize("records", ["unset", "empty"])
def test_empty_shard_check_fails_loudly_without_its_records_directory(tmp_path, records):
    """A sharded run without a records directory fails instead of checking files under /."""
    source = (UNIT_TESTS / "run_ci_test.sh").read_text()
    body = source.split("\ncheck_bucket_shard_ran() {", 1)[1].split("\n}\n", 1)[0]
    script = "\n".join(
        (
            "set -euo pipefail",
            "BUCKET=tests/unit_tests/ssm/test_example.py",
            "UNIT_TEST_BUCKET_SHARD=1/2",
            "UNIT_TEST_BUCKET_SHARD_RECORDS=" if records == "empty" else "",
            "check_bucket_shard_ran() {" + body + "\n}",
            "check_bucket_shard_ran || echo 'check returned failure'",
            "echo completed",
        )
    )
    result = subprocess.run(
        ["bash"], input=script, cwd=tmp_path, text=True, capture_output=True, timeout=10
    )
    assert result.returncode != 0
    assert "UNIT_TEST_BUCKET_SHARD_RECORDS" in result.stderr
    assert "completed" not in result.stdout
