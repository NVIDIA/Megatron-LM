# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""How ``tests/unit_tests/run_ci_test.sh`` selects the unit tests marked ``large``.

Every launch in the default ``unit-tests`` scope deselects them. The ``unit-tests-large`` scope
(``--scope``, from the recipe) runs only them, each case in its own process on the ranks its
marker asks for, from the buckets of ``tests/test_utils/recipes/h100/unit-tests-large.yaml``.
These checks run on the CPU.
"""

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from _pytest.mark.expression import Expression

from tests.unit_tests import conftest

ROOT = Path(__file__).resolve().parents[2]
RUNNER = (ROOT / "tests/unit_tests/run_ci_test.sh").read_text()


def _runner_functions(*names):
    """The runner's definitions of these shell functions."""
    found = []
    for name in names:
        start = RUNNER.index(f"\n{name}() {{\n")
        found.append(RUNNER[start : RUNNER.index("\n}\n", start) + 3])
    return "".join(found)


def _run_bash(script, **env):
    return subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail"],
        input=script,
        env={"PATH": os.environ["PATH"], **env},
        text=True,
        capture_output=True,
        timeout=60,
    )


def _marker_terms(tag, environment, platform, scope):
    """The marker terms (``MARKER_ARG``) that the runner builds for one launch."""
    block = RUNNER[RUNNER.index("\nMARKER=()\n") : RUNNER.index("\nexport BUCKET\n")]
    result = _run_bash(
        'usage() { echo usage; exit 1; }\n' + block + '\nprintf "%s\\n" "$MARKER_ARG"\n',
        TAG=tag,
        ENVIRONMENT=environment,
        PLATFORM=platform,
        SCOPE=scope,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout.strip()


def _selects(expression, *marks):
    """Whether pytest's ``-m`` evaluation selects a test with exactly these marks."""
    return Expression.compile(expression).evaluate(lambda name, **kwargs: name in marks)


@pytest.mark.parametrize(
    ("tag", "environment", "platform"), [("latest", "dev", "h100"), ("legacy", "lts", "gb200")]
)
def test_default_launches_deselect_large_tests(tag, environment, platform):
    """Both phases of every default launch (full, baseline, select and selected) put
    ``not experimental`` or ``experimental`` before the runner's terms."""
    terms = _marker_terms(tag, environment, platform, "unit-tests")
    gb200 = ("launch_on_gb200",) if platform == "gb200" else ()
    for phase, marks in (("not experimental", gb200), ("experimental", ("experimental", *gb200))):
        expression = f"{phase} and {terms}"
        assert _selects(expression, *marks), expression
        assert not _selects(expression, "large", *marks), expression


@pytest.mark.parametrize("platform", ["h100", "gb200"])
def test_large_launches_select_only_large_tests(platform):
    """The unit-tests-large scope uses the terms alone, and a large test that needs GB200
    memory (``launch_on_gb200``) runs only on GB200."""
    expression = _marker_terms("latest", "dev", platform, "unit-tests-large")
    gb200 = ("launch_on_gb200",) if platform == "gb200" else ()
    assert _selects(expression, "large", *gb200)
    assert not _selects(expression, *gb200)
    assert not _selects(expression, "large", "experimental", *gb200)
    assert not _selects(expression, "large", "flaky_in_dev", *gb200)
    assert _selects(expression, "large", "launch_on_gb200") == (platform == "gb200")


def test_unknown_scope_prints_usage():
    block = RUNNER[RUNNER.index("\nMARKER=()\n") : RUNNER.index("\nexport BUCKET\n")]
    result = _run_bash(
        'usage() { echo usage; exit 1; }\n' + block,
        TAG="latest",
        ENVIRONMENT="dev",
        PLATFORM="h100",
        SCOPE="unit-test-large",
    )
    assert result.returncode == 1
    assert result.stdout.splitlines() == ["Unknown scope: unit-test-large", "usage"]


def test_every_large_test_file_is_in_a_large_bucket():
    """The large scope searches only the recipe's buckets: a file outside them would never run."""
    recipe = yaml.safe_load(
        (ROOT / "tests/test_utils/recipes/h100/unit-tests-large.yaml").read_text()
    )
    targets = [
        case.removesuffix("/**/*.py")
        for product in recipe["products"]
        for case in product["test_case"]
    ]
    unowned = []
    for path in sorted((ROOT / "tests/unit_tests").rglob("test_*.py")):
        relative = path.relative_to(ROOT).as_posix()
        if re.search(r"mark\.large\b", path.read_text(errors="replace")) and not any(
            relative == target or relative.startswith(target + "/") for target in targets
        ):
            unowned.append(relative)
    assert not unowned, f"Add a bucket to unit-tests-large.yaml for {unowned}"


def test_large_launch_passes_a_bucket_without_large_tests(tmp_path):
    """A bucket with no file marked large has nothing to run, which is not a failure."""
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    (bucket / "test_small.py").write_text("def test_small():\n    pass\n")
    result = _run_bash(
        _runner_functions("uses_mark", "run_large_tests") + "\nrun_large_tests\n",
        BUCKET=f"{bucket}/**/*.py",
        LOG_DIR=str(tmp_path / "logs"),
        MARKER_ARG="large",
    )
    assert result.returncode == 0, result.stderr
    assert "nothing to run" in result.stdout


# A stand-in for "uv run --no-sync python ...": pytest's collection writes the plan, as the
# Testmon selector's output plugin does; a case's torchrun records its GPUs and writes one report
# per rank; and the result check runs in this interpreter.
FAKE_UV = r'''
uv() {
    shift 3
    if [[ "$1 $2" == "-m pytest" ]]; then
        # With no case, the plugin writes an empty plan and pytest exits 0 (conftest.py).
        : > "$UNIT_TEST_LARGE_PLAN"
        (( ${#CASES[@]} == 0 )) || printf '%s\n' "${CASES[@]}" > "$UNIT_TEST_LARGE_PLAN"
    elif [[ "$1 $2" == "-m torch.distributed.run" ]]; then
        local ranks case_id="${!#}" rank
        ranks=$(printf '%s\n' "$@" | sed -n 's/^--nproc-per-node=//p')
        sleep 0.3
        echo "$case_id devices=$CUDA_VISIBLE_DEVICES" >> "$LOG_DIR/launches.txt"
        for ((rank = 0; rank < ranks; rank++)); do
            echo "<testsuite><testcase name='$case_id'/></testsuite>" \
                > "$UNIT_TEST_JUNIT_DIR/rank-$rank.xml"
        done
        [[ "$case_id" != *fails* ]]
    else
        "$PYTHON" "$@"
    fi
}
timeout() { shift 2; "$@"; }
'''

# Bash's "wait -n -p pid" can fail without naming the case that finished: it returns 127 and
# leaves pid unset (#10598).
WAIT_N_FAILS = r'''
wait() {
    if [[ "${1-} ${2-}" == "-n -p" ]]; then
        unset "$3"
        return 127
    fi
    builtin wait "$@"
}
'''


@pytest.mark.parametrize("wait_n_fails", [False, True], ids=["wait-n", "wait-n-fails"])
@pytest.mark.parametrize("failing", [False, True], ids=["pass", "fail"])
def test_large_cases_share_the_gpus_one_process_each(tmp_path, failing, wait_n_fails):
    """Each case runs in its own launch on as many GPUs as its marker's ranks, concurrently
    with the others, and the job fails if a case does, even when wait -n fails."""
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    # Spelled out at run time: this file applies no large mark of its own, which the bucket
    # check above reads from its source.
    mark = "large"
    (bucket / "test_big.py").write_text(f"import pytest\n\npytestmark = pytest.mark.{mark}\n")
    (tmp_path / "logs").mkdir()
    cases = [
        "t.py::a ranks=1",
        "t.py::b single_rank ranks=1",
        "t.py::pair ranks=2",
        "t.py::c" + ("fails" if failing else "") + " ranks=1",
    ]
    result = _run_bash(
        FAKE_UV
        + (WAIT_N_FAILS if wait_n_fails else "")
        + "CASES=("
        + " ".join(f"'{case}'" for case in cases)
        + ")\nNODE_DEVICES=(0 1 2) NODE_GPUS=3 UNIT_TEST_REPEAT=1\n"
        + _runner_functions("uses_mark", "validate_profile_results", "run_large_tests")
        + "\nrun_large_tests\n",
        BUCKET=f"{bucket}/**/*.py",
        LOG_DIR=str(tmp_path / "logs"),
        MARKER_ARG="large",
        PYTHON=sys.executable,
    )
    assert (result.returncode == 0) == (not failing), result.stdout + result.stderr
    launches = dict(
        line.split(" devices=")
        for line in (tmp_path / "logs/launches.txt").read_text().splitlines()
    )
    assert sorted(launches) == sorted(case.split(" ")[0] for case in cases)
    # a and b start at once on GPUs of their own. The pair, next in order, waits for one of
    # them to free a second GPU, and the last case for the other.
    assert (launches["t.py::a"], launches["t.py::b"]) == ("0", "1")
    pair = launches.pop("t.py::pair").split(",")
    assert sorted(pair) in (["0", "2"], ["1", "2"])
    last = launches[cases[-1].split(" ")[0]]
    assert last in ("0", "1") and last not in pair


def test_large_launch_fails_when_no_marked_case_matches(tmp_path):
    """A bucket with a file marked large, but no case that the scope's -m selects, fails: a
    full run in which nothing ran is not a pass."""
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    mark = "large"
    (bucket / "test_big.py").write_text(f"import pytest\n\npytestmark = pytest.mark.{mark}\n")
    (tmp_path / "logs").mkdir()
    result = _run_bash(
        FAKE_UV
        + "CASES=()\nNODE_DEVICES=(0 1 2) NODE_GPUS=3 UNIT_TEST_REPEAT=1\n"
        + _runner_functions("uses_mark", "validate_profile_results", "run_large_tests")
        + "\nrun_large_tests\n",
        BUCKET=f"{bucket}/**/*.py",
        LOG_DIR=str(tmp_path / "logs"),
        MARKER_ARG="large",
        PYTHON=sys.executable,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "No case marked large under" in result.stderr
    assert not (tmp_path / "logs/launches.txt").exists()


@pytest.mark.parametrize(
    ("ranks", "reports", "passes"),
    [
        (1, ["<testcase name='a'/>"], True),
        (2, ["<testcase name='a'/>", "<testcase name='a'/>"], True),
        (1, ["<testcase name='a'><skipped/></testcase>"], False),
        (1, ["<testcase name='a'><failure/></testcase>"], False),
        (1, [""], False),
        (2, ["<testcase name='a'/>"], False),
    ],
    ids=["ran", "two-ranks", "skipped", "failed", "no-test", "missing-rank"],
)
def test_large_case_must_run_on_every_rank_without_a_skip(tmp_path, ranks, reports, passes):
    """A large case passes only if each of its ranks reports a test and none was skipped, as
    validate_profile_results checks every launch of a group."""
    launch = tmp_path / f"large-{ranks}" / "prod-0-1"
    launch.mkdir(parents=True)
    for rank, cases in enumerate(reports):
        (launch / f"rank-{rank}.xml").write_text(
            f"<testsuites><testsuite>{cases}</testsuite></testsuites>"
        )
    result = _run_bash(
        # The runner calls "uv run --no-sync python"; call this interpreter instead.
        'uv() { shift 3; "$PYTHON" "$@"; }\n'
        + _runner_functions("validate_profile_results")
        + f'\nvalidate_profile_results "large-{ranks}:{ranks}:false"\n',
        PYTHON=sys.executable,
        UNIT_RESULTS_DIR=str(tmp_path),
        UNIT_RESULTS_MODE="full",
    )
    assert (result.returncode == 0) == passes, result.stderr


def test_conftest_writes_each_case_ranks_from_its_marker(tmp_path, monkeypatch):
    """For the large scope's collection the conftest adds the Testmon selector's output plugin,
    which gives each case its large marker's ranks, one by default."""

    def item(nodeid, *marks, **kwargs):
        markers = {mark: SimpleNamespace(kwargs=kwargs) for mark in marks}
        return SimpleNamespace(nodeid=nodeid, get_closest_marker=markers.get)

    plan = tmp_path / "plan.txt"
    monkeypatch.setenv("UNIT_TEST_LARGE_PLAN", str(plan))
    plugins = []
    conftest.pytest_configure(
        SimpleNamespace(pluginmanager=SimpleNamespace(register=plugins.append))
    )
    (plugin,) = plugins
    plugin.pytest_collection_finish(
        SimpleNamespace(
            items=[
                item("t.py::one", "large"),
                item("t.py::pair", "large", ranks=2),
                item("t.py::alone", "large", "single_rank"),
            ]
        )
    )
    assert plan.read_text().splitlines() == [
        "t.py::one ranks=1",
        "t.py::pair ranks=2",
        "t.py::alone single_rank ranks=1",
    ]
