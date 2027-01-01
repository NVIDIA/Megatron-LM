# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parents[2]
WRAPPER_PATH = ROOT / "tests/unit_tests/testmon_selector.py"
for name, filename in (
    ("testmon_cache", "testmon_cache.py"),
    ("unit_testmon_wrapper", "testmon_selector.py"),
):
    spec = importlib.util.spec_from_file_location(name, WRAPPER_PATH.with_name(filename))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
wrapper = sys.modules["unit_testmon_wrapper"]


def _source(relative: str) -> str:
    return (ROOT / relative).read_text()


def _function(source: str, name: str) -> str:
    return source.split(f"{name}() {{", 1)[1].split("\n}\n", 1)[0]


# The runner functions that launch the tests Testmon selected, and the state the runner sets
# up for them in a bucket without profiles or packing.
SELECTED_RUN_FUNCTIONS = (
    "uses_mark",
    "main_uses_mark",
    "run_test_cmd",
    "run_prod_tests",
    "run_bucket",
)
SELECTED_RUN_STATE = (
    "UNIT_PROFILES=() MAIN_ARGS=() ISOLATED_DIR=tests/unit_tests/inference/isolated "
    "PACK_SHARDS=1 PACK_SINGLE_RANK=false"
)


def _functions(source: str, *names: str) -> str:
    return "\n".join(name + "() {" + _function(source, name) + "\n}" for name in names)


def _invoke(project, cache, mode, phase="prod", rank=0, pytest_args=(), wrapper_args=()):
    return subprocess.run(
        [
            sys.executable,
            str(WRAPPER_PATH),
            *wrapper_args,
            "--mode",
            mode,
            "--cache-dir",
            str(cache),
            "--phase",
            phase,
            "--",
            "-q",
            "-c",
            str(project / "pytest.ini"),
            *pytest_args,
            "tests",
        ],
        cwd=project,
        env={
            **os.environ,
            "RANK": str(rank),
            "WORLD_SIZE": "4",
            "PYTHONPATH": str(project),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        text=True,
        capture_output=True,
        timeout=30,
    )


@pytest.fixture
def project(tmp_path):
    pytest.importorskip("testmon")
    project = tmp_path / "project"
    (project / "tests").mkdir(parents=True)
    (project / "pytest.ini").write_text("[pytest]\n")
    (project / "app.py").write_text(
        "def active(value):\n    return value + 1\n\n" "def unused(value):\n    return value - 1\n"
    )
    (project / "tests/test_app.py").write_text(
        "from app import active\n\ndef test_active():\n    assert active(1) == 2\n"
    )
    (project / "tests/test_other.py").write_text(
        "import unittest\n\n"
        "class TestOther(unittest.TestCase):\n"
        "    def test_other(self):\n"
        "        self.assertEqual(1 + 1, 2)\n"
    )
    return project


@pytest.fixture
def cache(project, tmp_path):
    cache = tmp_path / "cache"
    result = _invoke(project, cache, "baseline")
    assert result.returncode == 0, result.stdout + result.stderr
    return cache


def _snapshot(directory):
    return {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in directory.iterdir()
        if path.is_file()
    }


def test_dependency_override_tracks_only_selected_packages(monkeypatch):
    monkeypatch.setattr(
        wrapper,
        "distributions",
        lambda: (
            SimpleNamespace(metadata={"Name": name})
            for name in (
                "numpy",
                "pytest",
                "torch",
                "Transformer_Engine",
                "Transformer_Engine_Torch",
                "transformers",
                "triton",
                "megatron-core",
                "pytest-testmon",
            )
        ),
    )
    assert (
        wrapper._testmon_dependency_override()
        == "testmon_ignore_dependencies=megatron-core pytest-testmon transformers"
    )


def test_successful_baseline_records_each_phase(project, cache):
    result = _invoke(project, cache, "baseline", "experimental")
    assert result.returncode == 0, result.stdout + result.stderr
    for phase in ("prod", "experimental"):
        assert (cache / phase / ".testmondata").is_file()
        assert (cache / phase / "metadata.json").is_file()


def test_failed_baseline_cannot_reuse_old_metadata(project, cache):
    (project / "tests/test_app.py").write_text("def test_failure():\n    assert False\n")
    result = _invoke(project, cache, "baseline")
    assert result.returncode == 1
    assert not (cache / "prod/metadata.json").exists()


def test_empty_baseline_phase_is_recorded(project, tmp_path):
    for test_file in (project / "tests").iterdir():
        test_file.unlink()
    cache = tmp_path / "empty-cache"
    result = _invoke(project, cache, "baseline")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (cache / "prod/metadata.json").is_file()
    selected = _invoke(project, cache, "select")
    assert selected.returncode == 0, selected.stdout + selected.stderr
    assert (cache / ".testmon-work/prod/rank-0/selected-tests").read_text() == ""


def test_nonzero_baseline_rank_runs_without_recording(project, tmp_path):
    cache = tmp_path / "rank-three-cache"
    result = _invoke(project, cache, "baseline", rank=3)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not cache.exists()


def test_appended_baseline_keeps_earlier_launch_coverage(project, tmp_path):
    pytest.importorskip("pytest_cov")
    coverage = pytest.importorskip("coverage")
    cache = tmp_path / "appended-cache"

    def active_return_covered():
        data = coverage.CoverageData(str(project / ".coverage.unit_tests.rank0"))
        data.read()
        return 2 in (data.lines(str((project / "app.py").resolve())) or ())

    # The first launch runs active(); the appended launch runs only test_other. As in CI, the
    # source is a directory (Testmon hands pytest-cov the lines of files under it) and the
    # config is explicit (otherwise an outer `coverage run` passes its own via COVERAGE_RCFILE).
    config = project / ".coveragerc"
    config.write_text("[run]\n")
    for wrapper_args, test in (((), "test_active"), (("--append",), "test_other")):
        result = _invoke(
            project,
            cache,
            "baseline",
            pytest_args=(f"--cov={project}", f"--cov-config={config}", "--cov-report=", "-k", test),
            wrapper_args=wrapper_args,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert active_return_covered()


def test_appended_profile_environment_keeps_the_default_environment(project, tmp_path):
    cache = tmp_path / "environments-cache"
    profile = ("--testmon-env=profile",)
    for wrapper_args, pytest_args in (((), ()), (("--append",), profile)):
        result = _invoke(
            project, cache, "baseline", pytest_args=pytest_args, wrapper_args=wrapper_args
        )
        assert result.returncode == 0, result.stdout + result.stderr
    # Ranks other than 0 run without Testmon, so they drop the profile's environment option.
    for rank_args in (profile, ("--testmon-env", "profile")):
        result = _invoke(
            project, tmp_path / "rank-three", "baseline", rank=3, pytest_args=rank_args
        )
        assert result.returncode == 0, result.stdout + result.stderr

    def selected(environment):
        result = _invoke(project, cache, "select", pytest_args=environment)
        assert result.returncode == 0, result.stdout + result.stderr
        return (cache / ".testmon-work/prod/rank-0/selected-tests").read_text().splitlines()

    # Both environments know every test, so nothing is new to either.
    assert selected(()) == selected(profile) == []
    (project / "app.py").write_text("def active(value):\n    return value + 2\n")
    assert selected(()) == selected(profile) == ["tests/test_app.py::test_active"]


@pytest.mark.parametrize("rank", (0, 3))
def test_baseline_can_start_spawned_checkpoint_workers(project, tmp_path, rank):
    (project / "tests/test_app.py").write_text(textwrap.dedent(f"""\
            import multiprocessing
            import sys
            from pathlib import Path

            def test_spawned_checkpoint_worker():
                script_dir = Path({str(WRAPPER_PATH.parent)!r}).resolve()
                assert all(Path(entry or '.').resolve() != script_dir for entry in sys.path)
                assert 'tests.unit_tests' not in sys.modules
                with multiprocessing.get_context('spawn').Manager() as manager:
                    queue = manager.Queue()
                    queue.put('checkpoint-worker-ready')
                    assert queue.get(timeout=5) == 'checkpoint-worker-ready'
            """))
    result = _invoke(project, tmp_path / "spawn-cache", "baseline", rank=rank)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout


@pytest.mark.parametrize("rank", (0, 3))
def test_zero_selection_uses_private_copy_and_keeps_cache_readonly(project, cache, rank):
    phase = cache / "prod"
    before = _snapshot(phase)
    for path in phase.iterdir():
        path.chmod(0o444)
    phase.chmod(0o555)
    try:
        result = _invoke(project, cache, "select", rank=rank)
        assert result.returncode == 0, result.stdout + result.stderr
        private = cache / f".testmon-work/prod/rank-{rank}"
        assert (private / ".testmondata").is_file()
        assert (private / "selected-tests").read_text() == ""
        assert _snapshot(phase) == before
    finally:
        phase.chmod(0o755)


def test_changed_dependency_is_selected_without_learning_or_execution(project, cache):
    before = _snapshot(cache / "prod")
    # Executing this test would fail; selection must only collect it.
    (project / "app.py").write_text("def active(value):\n    return value + 2\n")
    for _ in range(2):
        result = _invoke(project, cache, "select")
        assert result.returncode == 0, result.stdout + result.stderr
        selected = cache / ".testmon-work/prod/rank-0/selected-tests"
        assert selected.read_text().splitlines() == ["tests/test_app.py::test_active"]
        assert _snapshot(cache / "prod") == before


def test_new_test_file_is_discovered_from_old_baseline(project, cache):
    (project / "tests/test_new.py").write_text(
        "def test_new():\n    raise AssertionError('selection must not execute tests')\n"
    )
    result = _invoke(project, cache, "select")
    assert result.returncode == 0, result.stdout + result.stderr
    selected = cache / ".testmon-work/prod/rank-0/selected-tests"
    assert selected.read_text().splitlines() == ["tests/test_new.py::test_new"]


def test_changed_function_selects_and_runs_only_affected_cases_in_same_file(project, tmp_path):
    parameter_ids = ["space value", 'quote " and $value', "alpha value"]
    (project / "tests/test_app.py").write_text(
        "import pytest\nfrom app import active, unused\n\n"
        "class TestApp:\n"
        f"    @pytest.mark.parametrize('value', [1, 2, 3], ids={parameter_ids!r})\n"
        "    def test_active(self, value):\n"
        "        assert active(value) == value + 1\n\n"
        "    def test_unused(self):\n"
        "        assert unused(1) == 0\n"
    )
    cache = tmp_path / "cache"
    baseline = _invoke(project, cache, "baseline")
    assert baseline.returncode == 0, baseline.stdout + baseline.stderr
    before = _snapshot(cache / "prod")
    (project / "app.py").write_text(
        "def active(value):\n    return 1 + value\n\n" "def unused(value):\n    return value - 1\n"
    )

    result = _invoke(project, cache, "select")
    assert result.returncode == 0, result.stdout + result.stderr
    expected = [
        f"tests/test_app.py::TestApp::test_active[{parameter_id}]" for parameter_id in parameter_ids
    ]
    phase = cache / ".testmon-work/prod"
    rank_zero = phase / "rank-0/selected-tests"
    assert rank_zero.read_text().splitlines() == expected
    assert _snapshot(cache / "prod") == before

    # Merge overlapping rank results: keep rank-0 order and append rank-1-only items in order.
    rank_zero.write_text("\n".join(expected[:2]) + "\n")
    (phase / "rank-1").mkdir()
    (phase / "rank-1/selected-tests").write_text("\n".join(expected[1:]) + "\n")
    runner = _source("tests/unit_tests/run_ci_test.sh")
    result = subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail"],
        input="\n".join(
            (
                "NUM_NODES=1",
                "GPUS_PER_NODE=2",
                "PLATFORM=h100",
                "DISTRIBUTED_ARGS=()",
                "IGNORE_ARGS=()",
                "MARKER_ARG='not flaky'",
                SELECTED_RUN_STATE,
                # Replace only uv/torchrun; run the actual coverage/pytest command locally.
                "uv() {",
                '    [[ "$1 $2 $3 $4 $5" == "run --no-sync python -m torch.distributed.run" ]]',
                "    shift 5",
                '    "$TEST_PYTHON" "$@"',
                "}",
                _functions(runner, "merge_rank_selections", "run_selected_phase"),
                _functions(runner, *SELECTED_RUN_FUNCTIONS),
                "merge_rank_selections prod",
                "run_selected_phase prod",
            )
        ),
        cwd=project,
        env={
            **os.environ,
            "TEST_PYTHON": sys.executable,
            "PYTHONPATH": str(project),
            "PYTHONDONTWRITEBYTECODE": "1",
            "UNIT_TESTMON_CACHE_DIR": str(cache),
        },
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (phase / "selected-tests").read_text().splitlines() == expected
    assert "collected 3 items" in result.stdout
    assert "3 passed" in result.stdout
    assert _snapshot(cache / "prod") == before


def test_selection_preserves_collection_order_across_functions_classes_and_ranks(project, tmp_path):
    (project / "tests/test_app.py").write_text(textwrap.dedent("""\
            import time
            import pytest
            from app import active


            def test_z(request):
                time.sleep(0.02)
                assert active(1) == 2
                print(f"\\nran {request.node.nodeid}")


            class TestSecond:
                @pytest.mark.parametrize("param", ["z_param", "a_param"])
                def test_beta(self, request, param):
                    assert active(1) == 2
                    print(f"\\nran {request.node.nodeid}")

                def test_alpha(self, request):
                    assert active(1) == 2
                    print(f"\\nran {request.node.nodeid}")


            class TestFirst:
                def test_m(self, request):
                    assert active(1) == 2
                    print(f"\\nran {request.node.nodeid}")


            def test_a(request):
                assert active(1) == 2
                print(f"\\nran {request.node.nodeid}")
            """))
    cache = tmp_path / "cache"
    baseline = _invoke(project, cache, "baseline")
    assert baseline.returncode == 0, baseline.stdout + baseline.stderr
    (project / "app.py").write_text(
        "def active(value):\n    return 1 + value\n\n" "def unused(value):\n    return value - 1\n"
    )

    selection = _invoke(project, cache, "select")
    assert selection.returncode == 0, selection.stdout + selection.stderr
    expected = [
        "tests/test_app.py::test_z",
        "tests/test_app.py::TestSecond::test_beta[z_param]",
        "tests/test_app.py::TestSecond::test_beta[a_param]",
        "tests/test_app.py::TestSecond::test_alpha",
        "tests/test_app.py::TestFirst::test_m",
        "tests/test_app.py::test_a",
    ]
    phase = cache / ".testmon-work/prod"
    assert (phase / "rank-0/selected-tests").read_text().splitlines() == expected

    # Merge 11 ranks to verify numeric rank order (rank-2 before rank-10) and deduplication.
    rank_contents = {
        0: expected[:3],
        1: [expected[1]],
        2: expected[3:5],
        10: [expected[0], expected[5]],
    }
    for rank in range(11):
        rank_dir = phase / f"rank-{rank}"
        rank_dir.mkdir(exist_ok=True)
        lines = rank_contents.get(rank, [])
        (rank_dir / "selected-tests").write_text("".join(f"{line}\n" for line in lines))

    runner = _source("tests/unit_tests/run_ci_test.sh")
    result = subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail"],
        input="\n".join(
            (
                "NUM_NODES=1",
                "GPUS_PER_NODE=11",
                "PLATFORM=h100",
                "DISTRIBUTED_ARGS=()",
                "IGNORE_ARGS=()",
                "MARKER_ARG='not flaky'",
                SELECTED_RUN_STATE,
                "uv() {",
                '    [[ "$1 $2 $3 $4 $5" == "run --no-sync python -m torch.distributed.run" ]]',
                "    shift 5",
                '    "$TEST_PYTHON" "$@"',
                "}",
                _functions(runner, "merge_rank_selections", "run_selected_phase"),
                _functions(runner, *SELECTED_RUN_FUNCTIONS),
                "merge_rank_selections prod",
                "run_selected_phase prod",
            )
        ),
        cwd=project,
        env={
            **os.environ,
            "TEST_PYTHON": sys.executable,
            "PYTHONPATH": str(project),
            "PYTHONDONTWRITEBYTECODE": "1",
            "UNIT_TESTMON_CACHE_DIR": str(cache),
        },
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (phase / "selected-tests").read_text().splitlines() == expected
    executed = [
        line.removeprefix("ran ") for line in result.stdout.splitlines() if line.startswith("ran ")
    ]
    assert executed == expected

    # Missing a rank file or zero expected ranks still fails closed.
    (phase / "rank-9/selected-tests").unlink()
    missing = subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail"],
        input="\n".join(
            (
                "NUM_NODES=1",
                "GPUS_PER_NODE=11",
                _functions(runner, "merge_rank_selections"),
                "merge_rank_selections prod",
            )
        ),
        cwd=project,
        env={**os.environ, "UNIT_TESTMON_CACHE_DIR": str(cache)},
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert missing.returncode == 1
    assert "Expected 11 Testmon selections for prod, found 10." in missing.stdout

    zero_ranks = subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail"],
        input="\n".join(
            (
                "NUM_NODES=1",
                "GPUS_PER_NODE=0",
                _functions(runner, "merge_rank_selections"),
                "merge_rank_selections prod",
            )
        ),
        cwd=project,
        env={**os.environ, "UNIT_TESTMON_CACHE_DIR": str(cache)},
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert zero_ranks.returncode == 1
    assert "Expected 0 Testmon selections for prod, found 0." in zero_ranks.stdout


def test_profiled_select_preserves_main_then_profile_order(tmp_path):
    phase = tmp_path / ".testmon-work/prod"
    for rank in range(3):
        (phase / f"rank-{rank}").mkdir(parents=True)
    (phase / "rank-0/selected-tests.main").write_text(
        "tests/test_z.py::test_last\ntests/test_a.py::test_first\n"
    )
    (phase / "rank-1/selected-tests.main").write_text("tests/test_z.py::test_last\n")
    (phase / "rank-2/selected-tests.main").write_text("")

    runner = _source("tests/unit_tests/run_ci_test.sh")
    stub_launch = (
        "launch_profile() {",
        '    local phase="$1" profile="$3"',
        '    local base="$UNIT_TESTMON_CACHE_DIR/.testmon-work/$phase"',
        '    case "$profile" in',
        "    delayed)",
        '        printf "%s\\n" "isolated/test_fp8.py::test_z" "isolated/test_fp8.py::test_a"'
        ' > "$base/rank-0/selected-tests.delayed"',
        "        ;;",
        "    blockwise)",
        '        printf "%s\\n" "isolated/test_fp8.py::test_a" "isolated/test_fp8.py::test_m"'
        ' > "$base/rank-0/selected-tests.blockwise"',
        "        ;;",
        "    pairs)",
        '        printf "%s\\n" "isolated/two_rank/test_p.py::test_2" "isolated/two_rank/test_p.py::test_1"'
        ' > "$base/rank-0/selected-tests.pairs"',
        '        printf "%s\\n" "isolated/two_rank/test_p.py::test_2" "isolated/two_rank/test_p.py::test_1"'
        ' > "$base/rank-1/selected-tests.pairs"',
        "        ;;",
        "    esac",
        "}",
    )
    result = _run_runner_functions(
        runner,
        tmp_path,
        f'UNIT_TESTMON_CACHE_DIR="{tmp_path}"',
        "UNIT_TEST_PACK=0 NUM_NODES=1 UNIT_LAUNCH=0",
        "NODE_DEVICES=(0 1 2) NODE_GPUS=3",
        "UNIT_PROFILES=(delayed blockwise pairs)",
        *stub_launch,
        _functions(runner, "profile_spec", "run_profiled_command"),
        "run_profiled_command prod select false tests/unit_tests/testmon_selector.py",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (phase / "rank-0/selected-tests").read_text().splitlines() == [
        "tests/test_z.py::test_last",
        "tests/test_a.py::test_first",
        "isolated/test_fp8.py::test_z",
        "isolated/test_fp8.py::test_a",
        "isolated/test_fp8.py::test_m",
        "isolated/two_rank/test_p.py::test_2",
        "isolated/two_rank/test_p.py::test_1",
    ]
    assert (phase / "rank-1/selected-tests").read_text().splitlines() == [
        "tests/test_z.py::test_last",
        "isolated/two_rank/test_p.py::test_2",
        "isolated/two_rank/test_p.py::test_1",
    ]
    assert (phase / "rank-2/selected-tests").read_text() == ""

    # A rank directory missing all selected-tests.* files must fail closed.
    (phase / "rank-2/selected-tests.main").unlink()
    (phase / "rank-2/selected-tests").unlink()
    missing = _run_runner_functions(
        runner,
        tmp_path,
        f'UNIT_TESTMON_CACHE_DIR="{tmp_path}"',
        "UNIT_TEST_PACK=0 NUM_NODES=1 UNIT_LAUNCH=0",
        "NODE_DEVICES=(0 1 2) NODE_GPUS=3",
        "UNIT_PROFILES=(delayed blockwise pairs)",
        *stub_launch,
        _functions(runner, "profile_spec", "run_profiled_command"),
        "run_profiled_command prod select false tests/unit_tests/testmon_selector.py",
    )
    assert missing.returncode == 1
    assert "Missing Testmon selections" in missing.stderr


@pytest.mark.parametrize("single_rank_selected", (True, False))
def test_one_gpu_shards_get_only_the_selected_single_rank_tests(
    project, cache, single_rank_selected
):
    # Each test prints its name and world size; test_wide[1] to [3] exist only at four ranks.
    report = "    print(f'\\nran {request.node.name} at {os.environ[\"WORLD_SIZE\"]}')\n"
    (project / "tests/test_one.py").write_text(
        "import os\nimport pytest\n\n@pytest.mark.single_rank\ndef test_one(request):\n" + report
    )
    if not single_rank_selected:
        # With test_one in the baseline, Testmon selects only the new test_wide.
        baseline = _invoke(project, cache, "baseline")
        assert baseline.returncode == 0, baseline.stdout + baseline.stderr
    (project / "tests/test_wide.py").write_text(
        "import os\nimport pytest\n\n"
        "@pytest.mark.parametrize('rank', range(int(os.environ['WORLD_SIZE'])))\n"
        "def test_wide(request, rank):\n" + report
    )
    selection = _invoke(project, cache, "select")
    assert selection.returncode == 0, selection.stdout + selection.stderr
    # Rank 0's selection, made at four ranks, stands in for the merge of all four.
    phase = cache / ".testmon-work/prod"
    (phase / "rank-0/selected-tests").rename(phase / "selected-tests")

    runner = _source("tests/unit_tests/run_ci_test.sh")
    result = subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail"],
        input="\n".join(
            (
                "PLATFORM=h100 IGNORE_ARGS=() MARKER_ARG='not flaky'",
                "DISTRIBUTED_ARGS=(--nproc_per_node 4)",
                SELECTED_RUN_STATE,
                # A single one-GPU shard ahead of the full-width launch.
                "declare -A UNIT_SINGLE_RANK=()",
                "PACK_SINGLE_RANK=true NODE_DEVICES=(0) NODE_GPUS=1 LOG_DIR=logs",
                # In place of uv and torchrun: the launch's coverage/pytest command, run once
                # with the launch's world size.
                "uv() {",
                "    local world",
                '    while [[ "$1 $2" != "-m coverage" ]]; do',
                '        [[ "$1" != --nproc_per_node ]] || world="$2"',
                "        shift",
                "    done",
                '    WORLD_SIZE="$world" "$TEST_PYTHON" "$@"',
                "}",
                _functions(runner, "run_selected_phase", "run_sharded", *SELECTED_RUN_FUNCTIONS),
                "run_selected_phase prod",
            )
        ),
        cwd=project,
        env={
            **os.environ,
            "TEST_PYTHON": sys.executable,
            "PYTHONPATH": str(project),
            "PYTHONDONTWRITEBYTECODE": "1",
            "UNIT_TESTMON_CACHE_DIR": str(cache),
        },
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # The shard takes test_one alone (pytest fails on an id that one rank does not collect), and
    # does not start for a selection without single_rank tests (it would collect the whole tree).
    expected = [f"ran test_wide[{rank}] at 4" for rank in range(4)]
    if single_rank_selected:
        expected.insert(0, "ran test_one at 1")
    assert [line for line in result.stdout.splitlines() if line.startswith("ran ")] == expected


@pytest.mark.parametrize("problem", ("missing", "corrupt", "schema", "runtime"))
def test_invalid_baseline_falls_back_before_private_copy(project, cache, problem):
    database = cache / "prod/.testmondata"
    if problem == "missing":
        database.unlink()
    elif problem == "corrupt":
        database.write_bytes(b"not a sqlite database")
    elif problem == "schema":
        with sqlite3.connect(database) as connection:
            connection.execute("PRAGMA user_version = 999")
        connection.close()
    else:
        metadata_path = cache / "prod/metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["runtime"]["python"] = "0.0.0"
        metadata_path.write_text(json.dumps(metadata))
    before = _snapshot(cache / "prod")
    runner = _source("tests/unit_tests/run_ci_test.sh")
    script = "\n".join(
        (
            "set -euo pipefail",
            'BUCKET="$PROJECT/tests"',
            "IGNORE_ARGS=()",
            "MARKER_ARG='not flaky'",
            "UNIT_TEST_REPEAT=1",
            'run_full_tests() { echo FULL_BUCKET; }',
            'write_testmon_summary() { printf "%s\\n" "$1"; }',
            "merge_rank_selections() { return 0; }",
            'run_testmon_phase() { RANK=0 WORLD_SIZE=1 "$TEST_PYTHON" "$WRAPPER" '
            '--mode "$1" --phase "$2" --cache-dir "$UNIT_TESTMON_CACHE_DIR" '
            '-- -q -c "$PROJECT/pytest.ini" "$PROJECT/tests"; }',
            "run_enforced_tests() {" + _function(runner, "run_enforced_tests") + "\n}",
            "run_enforced_tests",
        )
    )
    result = subprocess.run(
        ["bash"],
        input=script,
        cwd=project,
        env={
            **os.environ,
            "PROJECT": str(project),
            "PYTHONPATH": str(project),
            "TEST_PYTHON": sys.executable,
            "WRAPPER": str(WRAPPER_PATH),
            "UNIT_TESTMON_CACHE_DIR": str(cache),
        },
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "full fallback: Testmon selection failed" in result.stdout
    assert result.stdout.count("FULL_BUCKET") == 1
    assert "Testmon wrapper (select/prod):" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (cache / ".testmon-work").exists()
    assert _snapshot(cache / "prod") == before


def test_empty_phase_does_not_launch_pytest(tmp_path):
    phase = tmp_path / ".testmon-work/prod"
    phase.mkdir(parents=True)
    (phase / "selected-tests").write_text("")
    runner = _source("tests/unit_tests/run_ci_test.sh")
    result = subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail"],
        input="\n".join(
            (
                "DISTRIBUTED_ARGS=()",
                "uv() { echo UNEXPECTED_EXECUTION; return 99; }",
                "run_selected_phase() {" + _function(runner, "run_selected_phase") + "\n}",
                "run_selected_phase prod",
            )
        ),
        env={**os.environ, "UNIT_TESTMON_CACHE_DIR": str(tmp_path)},
        text=True,
        capture_output=True,
        check=True,
    )
    assert "Testmon selected no prod tests." in result.stdout
    assert "UNEXPECTED_EXECUTION" not in result.stdout


def _run_runner_functions(runner, cwd, *lines):
    environment = {key: value for key, value in os.environ.items() if key != "UNIT_TEST_PROFILES"}
    return subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail"],
        input="\n".join(("ISOLATED_DIR=tests/unit_tests/inference/isolated", *lines)),
        cwd=cwd,
        env=environment,
        text=True,
        capture_output=True,
        timeout=30,
    )


@pytest.mark.parametrize("has_isolated_dir", (True, False))
def test_inference_profiles_run_only_in_suites_that_have_them(tmp_path, has_isolated_dir):
    # The legacy suite is an older release's tests, from before the isolated directory.
    if has_isolated_dir:
        (tmp_path / "tests/unit_tests/inference/isolated").mkdir(parents=True)
    runner = _source("tests/unit_tests/run_ci_test.sh")
    result = _run_runner_functions(
        runner,
        tmp_path,
        "BUCKET='tests/unit_tests/inference/**/*.py' PLATFORM=h100 GPUS_PER_NODE=8",
        "UNIT_PROFILES=() MAIN_ARGS=()",
        "uv() { return 1; }",  # No NIXL.
        _functions(runner, "profile_spec", "set_unit_profiles"),
        "set_unit_profiles",
        'echo "profiles=${UNIT_PROFILES[*]} main_args=${MAIN_ARGS[*]}"',
    )
    assert result.returncode == 0, result.stdout + result.stderr
    expected = (
        "profiles=delayed blockwise transfer pairs "
        "main_args=--ignore=tests/unit_tests/inference/isolated"
        if has_isolated_dir
        else "profiles= main_args="
    )
    assert result.stdout.splitlines()[-1] == expected


@pytest.mark.parametrize("pack", (1, 0))
def test_profile_launches_follow_the_packing_switch(tmp_path, pack):
    runner = _source("tests/unit_tests/run_ci_test.sh")
    result = _run_runner_functions(
        runner,
        tmp_path,
        f"UNIT_TEST_PACK={pack} NUM_NODES=1 UNIT_LAUNCH=0",
        "NODE_DEVICES=(0 1 2 3 4 5 6 7) NODE_GPUS=8",
        "UNIT_PROFILES=(delayed blockwise pairs)",
        'launch_profile() { echo "$3 devices=$4 shard=$7"; }',
        _functions(runner, "profile_spec", "run_profiled_command"),
        "run_profiled_command prod full false tests/unit_tests/testmon_selector.py",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if pack:
        # Concurrent one-GPU FP8 processes, then the two-rank pairs as four disjoint shards.
        expected = ["delayed devices=0 shard=", "blockwise devices=1 shard="] + [
            f"pairs devices={2 * shard},{2 * shard + 1} shard={shard}/4" for shard in range(4)
        ]
    else:
        expected = ["delayed devices= shard=", "blockwise devices= shard=", "pairs devices= shard="]
    assert sorted(result.stdout.splitlines()) == sorted(expected)


def test_selected_test_failure_does_not_run_full_bucket(tmp_path):
    runner = _source("tests/unit_tests/run_ci_test.sh")
    result = subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail"],
        input="\n".join(
            (
                "BUCKET=tests/unit_tests/example",
                "IGNORE_ARGS=()",
                "MARKER_ARG='not flaky'",
                "UNIT_TEST_REPEAT=1",
                "run_testmon_phase() { return 0; }",
                'merge_rank_selections() { mkdir -p "$UNIT_TESTMON_CACHE_DIR/.testmon-work/$1"; '
                'echo tests/unit_tests/test_example.py > "$UNIT_TESTMON_CACHE_DIR/.testmon-work/$1/selected-tests"; }',
                'apply_mandatory_tests() { : > "$UNIT_TESTMON_CACHE_DIR/.testmon-work/$1/mandatory-tests"; }',
                "run_selected_phase() { return 1; }",
                "run_full_tests() { echo UNEXPECTED_FULL_BUCKET; }",
                "run_enforced_tests() {" + _function(runner, "run_enforced_tests") + "\n}",
                "run_enforced_tests",
            )
        ),
        env={**os.environ, "UNIT_TESTMON_CACHE_DIR": str(tmp_path)},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1
    assert "UNEXPECTED_FULL_BUCKET" not in result.stdout


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, "true"),
        ({"UNIT_TESTMON_REQUESTED": "false"}, "false"),
        ({"UNIT_TEST_DIR": "tests/unit_tests/bridge"}, "false"),
        ({"EVENT_NAME": "merge_group"}, "false"),
        ({"REF": "refs/heads/main"}, "false"),
        ({"LABELS_VALID": "false"}, "false"),
        ({"HAS_RUN_TESTS": "true"}, "false"),
        ({"HAS_RUN_FUNCTIONAL": "true"}, "false"),
        ({"FORCE_RUN_ALL": "true"}, "false"),
        ({"HAS_LTS": "true"}, "false"),
    ],
)
def test_pr_label_gate(overrides, expected):
    workflow = _source(".github/workflows/cicd-main.yml")
    start = workflow.index("          UNIT_TESTMON_ELIGIBLE=false")
    end = workflow.index('\n\n          echo "merge_queue_jobs=', start)
    gate = textwrap.dedent(workflow[start:end])
    environment = {
        **os.environ,
        "LABELS_VALID": "true",
        "UNIT_TESTMON_REQUESTED": "true",
        "MERGE_QUEUE_JOBS": "false",
        "UNIT_TEST_DIR": "",
        "IS_CI_WORKLOAD": "false",
        "IS_MERGE_GROUP": "false",
        "EVENT_NAME": "push",
        "REF": "refs/heads/pull-request/123",
        "HAS_RUN_TESTS": "false",
        "HAS_RUN_FUNCTIONAL": "false",
        "FORCE_RUN_ALL": "false",
        "HAS_LTS": "false",
        **overrides,
    }
    result = subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail"],
        input=gate + '\nprintf "%s\\n" "$UNIT_TESTMON_ELIGIBLE"\n',
        text=True,
        capture_output=True,
        check=True,
        env=environment,
    )
    assert result.stdout.strip() == expected


def test_mode_is_passed_as_container_environment():
    launcher = _source("tests/test_utils/python_scripts/launch_nemo_run_workload.py")
    h100_recipe = _source("tests/test_utils/recipes/h100/unit-tests.yaml")
    gb200_recipe = _source("tests/test_utils/recipes/gb200/unit-tests.yaml")

    assert '"UNIT_TESTMON_MODE": unit_testmon_mode' in launcher
    assert '["full", "enforce", "preselected", "baseline"]' in launcher
    assert "{unit_testmon_mode}" not in h100_recipe + gb200_recipe


@pytest.fixture
def cpu_baseline(project, tmp_path):
    pytest.importorskip("yaml")
    cache_module = sys.modules["testmon_cache"]
    directory = project / "tests/unit_tests/example"
    directory.mkdir(parents=True)
    for path in (project / "tests").glob("test_*.py"):
        path.rename(directory / path.name)
    (directory / "test_app.py").write_text(
        "# Unicode source: input → output\n"
        + (directory / "test_app.py").read_text()
        + "\nimport pytest\n\n@pytest.mark.experimental\n"
        "def test_experimental():\n    assert active(2) == 3\n"
    )
    (project / "pytest.ini").write_text("[pytest]\nmarkers = experimental: experimental test\n")
    bucket, platform = "tests/unit_tests/example/**/*.py", "dgx_h100"
    for filename in cache_module.COMPATIBILITY_FILES:
        path = project / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n")
    recipe = project / cache_module.PLATFORMS[platform]["recipe"]
    recipe.parent.mkdir(parents=True)
    recipe.write_text(json.dumps({"products": [{"test_case": [bucket]}]}))
    (project / "tests/unit_tests/testmon_mandatory_tests.yaml").write_text(
        "mappings:\n  - source_dirs: [unobserved]\n    test_buckets:\n"
        f"      {platform}: [tests/unit_tests/example/test_other.py]\n"
    )
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    subprocess.run(["git", "-C", str(project), "add", "."], check=True)
    cache_dir = tmp_path / "cpu-cache"
    for phase in cache_module.PHASES:
        marker = "not experimental" if phase == "prod" else "experimental"
        result = _invoke(project, cache_dir, "baseline", phase, pytest_args=("-m", marker))
        assert result.returncode == 0, result.stdout + result.stderr
    identity = cache_module.cache_identity(project, bucket, platform)
    cache_module.finalize(cache_dir, identity, "a" * 40, "123-1")
    pr_files = project / "pr-files"
    pr_files.mkdir()
    (pr_files / "changed-files").write_text("")
    (pr_files / "metadata.json").write_text(
        json.dumps({"tested_sha": "b" * 40, "changed_paths": 0})
    )
    return {
        "root": project,
        "cache_dir": cache_dir,
        "bucket": bucket,
        "recipe_platform": platform,
        "source_sha": "b" * 40,
        "matched_key": identity["cache_prefix"] + "123-1",
        "pr_files_dir": pr_files,
    }


@pytest.mark.parametrize(
    ("change", "mode", "selected"),
    [
        ("unchanged", "selected", []),
        ("dependency", "selected", ["test_app.py"]),
        ("unused-dependency", "selected", []),
        ("new-test", "selected", ["test_app.py", "test_new.py"]),
        ("mandatory", "selected", ["test_other.py"]),
        ("missing-cache", "full", []),
        ("explicit-file", "selected", []),
        ("cpu-runner", "selected", []),
    ],
)
def test_cpu_selection(cpu_baseline, change, mode, selected):
    arguments = cpu_baseline
    project, directory = arguments["root"], arguments["cache_dir"]
    if change == "unchanged":
        manifest = directory / "manifest.json"
        data = json.loads(manifest.read_text())
        data["image_id"] = "sha256:" + "c" * 64
        manifest.write_text(json.dumps(data))
        for phase in ("prod", "experimental"):
            metadata = directory / phase / "metadata.json"
            data = json.loads(metadata.read_text())
            data["runtime"].update(python="0.0.0", implementation="DifferentPython")
            metadata.write_text(json.dumps(data))
    elif change == "dependency":
        # Selection must not execute this now-failing test.
        (project / "app.py").write_text("def active(value):\n    return value + 2\n")
    elif change == "unused-dependency":
        dependency = project / "app.py"
        dependency.write_text(dependency.read_text().replace("value - 1", "value - 2"))
        subprocess.run(["git", "-C", str(project), "add", "app.py"], check=True)
    elif change == "new-test":
        (project / "tests/unit_tests/example/test_new.py").write_text(
            "def test_new():\n    assert False\n"
        )
        existing = project / "tests/unit_tests/example/test_app.py"
        existing.write_text(existing.read_text() + "\ndef test_added():\n    assert False\n")
    elif change == "mandatory":
        (arguments["pr_files_dir"] / "changed-files").write_text("unobserved/source.py\n")
        (arguments["pr_files_dir"] / "metadata.json").write_text(
            json.dumps({"tested_sha": arguments["source_sha"], "changed_paths": 1})
        )
    elif change == "missing-cache":
        arguments["cache_dir"] = directory.with_name("missing-cache")
    elif change in {"explicit-file", "cpu-runner"}:
        arguments["bucket"] = "tests/unit_tests/example/test_app.py"
        cache_module = sys.modules["testmon_cache"]
        identity = cache_module.cache_identity(
            project,
            arguments["bucket"],
            arguments["recipe_platform"],
            runner="cpu" if change == "cpu-runner" else "",
        )
        cache_module.finalize(directory, identity, "a" * 40, "123-1")
        arguments["matched_key"] = identity["cache_prefix"] + "123-1"
    before = {phase: _snapshot(directory / phase) for phase in ("prod", "experimental")}
    common = [
        "--cache-dir",
        str(arguments["cache_dir"]),
        "--bucket",
        arguments["bucket"],
        "--platform",
        arguments["recipe_platform"],
        "--source-sha",
        arguments["source_sha"],
    ]
    runner_args = ["--runner", "cpu"] if change == "cpu-runner" else []
    plan_path = project / "plan.json"
    result = subprocess.run(
        [
            sys.executable,
            str(WRAPPER_PATH),
            "select",
            *common,
            *runner_args,
            "--matched-key",
            arguments["matched_key"],
            "--pr-files-dir",
            str(arguments["pr_files_dir"]),
            "--output",
            str(plan_path),
        ],
        cwd=project,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    plan = json.loads(plan_path.read_text())
    assert plan["mode"] == mode, plan["reason"]
    assert f"mode={mode}\n" in result.stdout
    assert f"has_tests={str(mode != 'selected' or bool(selected)).lower()}\n" in result.stdout
    if mode == "selected":
        selected = [f"tests/unit_tests/example/{filename}" for filename in selected]
        assert plan["phases"] == {phase: selected for phase in before}
        assert plan["mandatory_files"] == (selected if change == "mandatory" else [])
        prepare = [sys.executable, str(WRAPPER_PATH), "prepare", *common, "--plan", str(plan_path)]
        if change == "cpu-runner":
            assert plan["runner"] == "cpu"
            # A default GPU launch cannot consume a plan selected from the CPU cache.
            rejected = subprocess.run(
                prepare, cwd=project, text=True, capture_output=True, timeout=30
            )
            assert rejected.returncode == 2 and "does not match" in rejected.stderr
        result = subprocess.run(
            [*prepare, *runner_args], cwd=project, text=True, capture_output=True, timeout=30
        )
        assert result.returncode == 0, result.stdout + result.stderr
        for phase in before:
            output = directory / ".testmon-work" / phase
            assert (output / "selected-tests").read_text().splitlines() == selected
            assert (output / "mandatory-tests").read_text().splitlines() == plan["mandatory_files"]
    else:
        assert plan["phases"] == {} and plan["reason"]
    assert {phase: _snapshot(directory / phase) for phase in before} == before


@pytest.mark.parametrize(
    ("validation_status", "selected_runs"), [(0, 2), (1, 0)], ids=["valid-plan", "invalid-plan"]
)
def test_cpu_plan_execution(tmp_path, validation_status, selected_runs):
    cache = tmp_path / "cache"
    for phase, content in (
        ("prod", "tests/unit_tests/test_example.py::test_one\n"),
        ("experimental", ""),
    ):
        directory = cache / ".testmon-work" / phase
        directory.mkdir(parents=True)
        (directory / "selected-tests").write_text(content)
        (directory / "mandatory-tests").write_text("")
    (tmp_path / ".coverage.unit_tests").touch()
    runner = _source("tests/unit_tests/run_ci_test.sh")
    functions = _functions(
        runner,
        "run_selected_phase",
        "write_testmon_summary",
        "run_enforced_tests",
        *SELECTED_RUN_FUNCTIONS,
    )
    script = "\n".join(
        (
            "set -euo pipefail",
            "DISTRIBUTED_ARGS=() IGNORE_ARGS=()",
            SELECTED_RUN_STATE,
            "MARKER_ARG='not flaky_in_dev'",
            "UNIT_TEST_REPEAT=2 NUM_NODES=1 GPUS_PER_NODE=8 PLATFORM=h100",
            "BUCKET=tests/unit_tests/test_example.py",
            "git() { echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa; }",
            'run_full_tests() { echo full >> "$EVENTS"; }',
            "run_testmon_phase() { echo 'unexpected GPU selection' >&2; return 99; }",
            "coverage() { return 0; }",
            "uv() {",
            '  if [[ "$*" == *"testmon_selector.py prepare"* ]]; then return "$VALIDATION_STATUS"; fi',
            '  echo "$*" >> "$EVENTS"',
            "}",
            functions,
            "run_enforced_tests",
        )
    )
    events = tmp_path / "events"
    events.touch()
    result = subprocess.run(
        ["bash"],
        input=script,
        cwd=tmp_path,
        env={
            **os.environ,
            "UNIT_TESTMON_MODE": "preselected",
            "UNIT_TESTMON_CACHE_DIR": str(cache),
            "EVENTS": str(events),
            "VALIDATION_STATUS": str(validation_status),
        },
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == validation_status, result.stdout + result.stderr
    executed = events.read_text().splitlines()
    assert "full" not in executed
    assert sum("torch.distributed.run" in event for event in executed) == selected_runs
    assert len(executed) == selected_runs
    assert all("test_example.py::test_one" in event for event in executed)
    assert "unexpected GPU selection" not in result.stderr
