# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Record Testmon baselines, select tests, and prepare CPU selection plans."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from importlib.metadata import distributions
from pathlib import Path

PHASES = ("prod", "experimental")


class _SelectionOutput:
    def __init__(self, output: Path):
        self.output = output
        self._collection_order: dict[str, int] = {}

    def pytest_collection_modifyitems(self, items) -> None:
        # Runs before TestmonSelect.pytest_collection_modifyitems (trylast), which
        # reorders selected items by avg_durations.
        for index, item in enumerate(items):
            self._collection_order.setdefault(item.nodeid, index)

    def pytest_collection_finish(self, session) -> None:
        ordered_items = sorted(
            session.items,
            key=lambda item: self._collection_order.get(item.nodeid, len(self._collection_order)),
        )
        # " single_rank" after a node id tells run_ci_test.sh which selected tests have that
        # marker: its one-GPU shards get those ids only. " ranks=N" gives a large test's ranks
        # (its marker's, one by default) for the unit-tests-large scope, which collects with
        # this plugin through the unit tests' conftest. Testmon never selects a large test.
        selected_tests = {}
        for item in ordered_items:
            nodeid = item.nodeid
            if item.get_closest_marker("single_rank"):
                nodeid += " single_rank"
            if large := item.get_closest_marker("large"):
                nodeid += f" ranks={large.kwargs.get('ranks', 1)}"
            selected_tests[nodeid] = None
        self.output.write_text("".join(f"{nodeid}\n" for nodeid in selected_tests))


def _database(cache_dir: Path, phase: str) -> Path:
    return cache_dir.resolve() / phase / ".testmondata"


def _clear_database_files(database: Path) -> None:
    database.parent.mkdir(parents=True, exist_ok=True)
    for path in database.parent.glob(f"{database.name}*"):
        if path.is_file():
            path.unlink()


def _copy_database(cache_dir: Path, phase: str, rank: int) -> Path:
    source = _database(cache_dir, phase)
    if not source.is_file():
        raise RuntimeError(f"missing Testmon baseline: {source}")

    destination = cache_dir.resolve() / ".testmon-work" / phase / f"rank-{rank}" / source.name
    _clear_database_files(destination)
    for path in source.parent.glob(f"{source.name}*"):
        if path.is_file():
            shutil.copyfile(path, destination.parent / path.name)
    return destination


def _without_testmon_options(pytest_args: list[str]) -> list[str]:
    """Drop --testmon-env (a profile's Testmon environment) for a rank that runs without it."""
    kept, skip = [], False
    for arg in pytest_args:
        if skip:
            skip = False
        elif arg == "--testmon-env":
            skip = True
        elif not arg.startswith("--testmon-env="):
            kept.append(arg)
    return kept


def _testmon_dependency_override() -> str:
    from testmon_cache import is_tracked_package

    installed_packages = {
        name for distribution in distributions() if (name := distribution.metadata["Name"])
    }
    ignored_packages = sorted(name for name in installed_packages if not is_tracked_package(name))
    return f"testmon_ignore_dependencies={' '.join(ignored_packages)}"


def _run(args: argparse.Namespace) -> int:
    # Spawned workers reload this script after its directory leaves sys.path.
    from testmon_cache import record_phase, validate_phase

    try:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
    except (KeyError, ValueError) as error:
        raise RuntimeError("the Testmon wrapper must be launched by torchrun") from error
    if rank < 0 or world_size < 1 or rank >= world_size:
        raise RuntimeError("invalid torchrun rank or world size")

    pytest_args = list(args.pytest_args)
    if pytest_args[:1] == ["--"]:
        pytest_args.pop(0)
    if not pytest_args:
        raise RuntimeError("pytest arguments are required after --")

    selection_plugin = None
    if args.mode == "baseline":
        # pytest-cov combines its own files at exit; separate ranks so they never race.
        os.environ["COVERAGE_FILE"] = f".coverage.unit_tests.rank{rank}"
        if args.append and any(arg == "--cov" or arg.startswith("--cov=") for arg in pytest_args):
            # pytest-cov erases that file when a session starts; keep the earlier launches' lines.
            pytest_args.append("--cov-append")
        if rank == 0:
            database = _database(args.cache_dir, args.phase)
            if args.append:
                validate_phase(args.cache_dir, args.phase)
            else:
                _clear_database_files(database)
            (database.parent / "metadata.json").unlink(missing_ok=True)
            os.environ["TESTMON_DATAFILE"] = str(database)
            pytest_args.extend(
                ("-o", _testmon_dependency_override(), "--testmon", "--testmon-noselect")
            )
        else:
            os.environ.pop("TESTMON_DATAFILE", None)
            # Other ranks run without Testmon, so they must not receive its options.
            pytest_args = _without_testmon_options(pytest_args)
            pytest_args.extend(("-p", "no:testmon", "-p", "no:pytest-testmon"))
    else:
        validate_phase(args.cache_dir, args.phase)
        database = _copy_database(args.cache_dir, args.phase, rank)
        selection_file = database.parent / "selected-tests"
        selection_file.unlink(missing_ok=True)
        selection_plugin = _SelectionOutput(selection_file)
        pytest_args.extend(
            (
                "-o",
                _testmon_dependency_override(),
                "--collect-only",
                "--testmon",
                "--testmon-nocollect",
                "--testmon-forceselect",
            )
        )
        os.environ["TESTMON_DATAFILE"] = str(database)

    # Avoid importing modules from tests/unit_tests in place of dependencies.
    script_dir = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry or Path.cwd()).resolve() != script_dir]
    sys.path.insert(0, str(script_dir.parents[1]))

    import pytest

    plugins = [selection_plugin] if selection_plugin else []
    result = int(pytest.main(pytest_args, plugins=plugins))
    if args.mode == "baseline" and rank == 0 and result in (0, 5):
        record_phase(args.cache_dir, args.phase)
    return 0 if result == 5 else result


def _run_plan(argv: list[str]) -> int:
    """Write a CPU selection or full-run decision and prepare it for execution."""
    from testmon_plan import prepare, select

    parser = argparse.ArgumentParser(description="Select tests on CPU or prepare a saved plan.")
    commands = parser.add_subparsers(dest="command", required=True)
    select_parser = commands.add_parser("select")
    select_parser.add_argument("--matched-key", required=True)
    select_parser.add_argument("--pr-files-dir", type=Path, required=True)
    select_parser.add_argument("--output", type=Path, required=True)
    select_parser.add_argument("--target-branch", default="main")
    # Commit of the trusted producer run that published an artifact baseline.
    select_parser.add_argument("--baseline-source-sha")
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--plan", type=Path, required=True)
    for child in (select_parser, prepare_parser):
        child.add_argument("--cache-dir", type=Path, required=True)
        child.add_argument("--bucket", required=True)
        child.add_argument("--shard", default="", help="Bucket shard <k>/<N>, if any")
        child.add_argument("--platform", required=True)
        child.add_argument("--source-sha", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        try:
            prepare(
                json.loads(args.plan.read_text()),
                args.cache_dir,
                args.bucket,
                args.platform,
                args.source_sha,
                shard=args.shard,
            )
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            print(f"Unit Testmon plan unavailable: {error}", file=sys.stderr)
            return 2
        return 0
    plan = select(
        Path.cwd(),
        args.cache_dir,
        args.bucket,
        args.platform,
        args.source_sha,
        args.matched_key,
        args.pr_files_dir,
        args.target_branch,
        args.baseline_source_sha,
        shard=args.shard,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")
    has_tests = plan["mode"] != "selected" or any(plan["phases"].values())
    print(f"mode={plan['mode']}")
    print(f"has_tests={str(has_tests).lower()}")
    print(f"Unit Testmon CPU selection: {plan['reason']}", file=sys.stderr)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="CPU commands: select --help, prepare --help. Distributed modes: --mode baseline|select.",
    )
    parser.add_argument("--mode", choices=("baseline", "select"), required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument(
        "--append",
        action="store_true",
        help=(
            "Record another baseline environment, keeping the completed phase database and each "
            "rank's coverage."
        ),
    )
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("select", "prepare"):
        return _run_plan(argv)
    parser = _parser()
    args = parser.parse_args(argv)
    if args.append and args.mode != "baseline":
        parser.error("--append requires --mode baseline")
    try:
        return _run(args)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Testmon wrapper ({args.mode}/{args.phase}): {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
