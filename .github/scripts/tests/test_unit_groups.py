import configparser
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".github/scripts"))
SPEC = importlib.util.spec_from_file_location(
    "run_unit_groups", ROOT / ".github/scripts/run_unit_groups.py"
)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)
MATRIX_SPEC = importlib.util.spec_from_file_location(
    "generate_matrix", ROOT / ".github/scripts/ci/generate_matrix.py"
)
MATRIX = importlib.util.module_from_spec(MATRIX_SPEC)
MATRIX_SPEC.loader.exec_module(MATRIX)


class UnitGroupTests(unittest.TestCase):
    evidence_command = (
        'mkdir -p "$CI_JUNIT_DIRECTORY"\n'
        "for ((rank=0; rank<${CI_NPROC_PER_NODE:-1}; rank++)); do\n"
        '"$TEST_PYTHON_BIN" -m pytest -c /dev/null -p no:cacheprovider '
        '"$GITHUB_WORKSPACE/test_success.py" '
        '--junitxml="$CI_JUNIT_DIRECTORY/normal-$rank.xml" > /dev/null\n'
        "done\n"
    )

    def record_evidence(self, env):
        evidence = {
            "schema_version": 1,
            "reports": {
                "normal-0.xml": {"tests": 1, "passed": 1, "skipped": 0, "errors": 0, "failures": 0}
            },
        }
        path = (
            self.root / ".retry-logs" / f"unit-fake-device-{env['CI_TEST_GROUP']}" / "result.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"status": "PASS", "evidence": evidence}))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "test_success.py").write_text("def test_success():\n    assert 1 + 1 == 2\n")
        script = self.root / "tests/test_utils/runners/run_ci_unit_tests.sh"
        script.parent.mkdir(parents=True)
        script.write_text(
            'mkdir -p "$CI_COVERAGE_DIRECTORY"\n'
            'printf "%s:%s:%s\\n" "$CI_TEST_GROUP" "${GROUP_ONLY:-unset}" '
            '"$CI_TEST_PATH" >> "$GITHUB_WORKSPACE/calls"\n'
            'printf "{\\"group\\":\\"%s\\"}" "$CI_TEST_GROUP" > '
            '"$CI_COVERAGE_DIRECTORY/coverage-fake-device-$CI_TEST_GROUP.json"\n'
            'if [ "$CI_TEST_GROUP" = failed ]; then exit 7; fi\n' + self.evidence_command
        )
        (self.root / "setup.sh").write_text(
            'test "$CI_TEST_SUITE" = unit_group\n'
            'if [ "$CI_TEST_GROUP" = failed ]; then export GROUP_ONLY=local; fi\n'
            'echo "GROUP_ONLY=leaked" >> "$GITHUB_ENV"\n'
            'echo "/leaked/path" >> "$GITHUB_PATH"\n'
        )
        self.env = {
            **os.environ,
            "GITHUB_WORKSPACE": str(self.root),
            "TEST_PYTHON_BIN": sys.executable,
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "GITHUB_ENV": str(self.root / "env"),
            "GITHUB_PATH": str(self.root / "path"),
            "GITHUB_STEP_SUMMARY": str(self.root / "summary"),
            "CI_PLATFORM": "fake",
            "CI_DEVICE": "device",
            "CI_SETUP_SCRIPT": "setup.sh",
            "CI_UNIT_RESUME": "true",
            "GITHUB_RUN_ID": "123",
            "GITHUB_SHA": "abc123",
            "GITHUB_RUN_ATTEMPT": "1",
        }

    def run_groups(self, groups, **environment):
        return subprocess.run(
            [sys.executable, str(ROOT / ".github/scripts/run_unit_groups.py")],
            env={**self.env, "CI_TEST_GROUPS": json.dumps(groups), **environment},
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_failure_continues_without_environment_or_report_leaks(self):
        result = self.run_groups(
            [{"name": "failed", "path": "tests/a tests/b"}, {"name": "passed", "path": "tests/c"}]
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(
            (self.root / "calls").read_text().splitlines(),
            ["failed:local:tests/a tests/b", "passed:unset:tests/c"],
        )
        reports = self.root / "coverage-report"
        for name in ("failed", "passed"):
            self.assertEqual(
                json.loads((reports / f"coverage-fake-device-{name}.json").read_text()),
                {"group": name},
            )
        attestation = json.loads((reports / "unit-results.json").read_text())
        self.assertEqual(
            {
                "platform": attestation["platform"],
                "device": attestation["device"],
                "expected_groups": attestation["expected_groups"],
                "executed_groups": attestation["executed_groups"],
                "missing_groups": attestation["missing_groups"],
                "unexpected_groups": attestation["unexpected_groups"],
                "status": attestation["status"],
                "groups": [
                    {k: v for k, v in item.items() if k != "evidence"}
                    for item in attestation["groups"]
                ],
            },
            {
                "platform": "fake",
                "device": "device",
                "expected_groups": ["failed", "passed"],
                "executed_groups": ["failed", "passed"],
                "missing_groups": [],
                "unexpected_groups": [],
                "status": "failed",
                "groups": [{"name": "failed", "exit_code": 7}, {"name": "passed", "exit_code": 0}],
            },
        )
        self.assertIn("| failed | FAIL | 7 | Executed |", (self.root / "summary").read_text())
        self.assertIn("::error::FAIL: Unit group failed", result.stdout)
        self.assertIn("::endgroup::\nPASS: Unit tests: passed (Executed)", result.stdout)
        self.assertIn("| passed | PASS | 0 | Executed |", (self.root / "summary").read_text())
        self.assertFalse((self.root / "env").exists())
        self.assertFalse((self.root / "path").exists())

    def test_success(self):
        result = self.run_groups([{"name": "passed", "path": "tests/a"}])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS: Unit tests: passed (Executed)", result.stdout)

    def test_plan_attestation_records_identity_and_success(self):
        result = self.run_groups(
            [{"name": "passed", "path": "tests/a"}],
            CI_EXPECTED_UNIT_GROUPS='["passed"]',
            CI_PLAN_HASH="sha256:abc",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        attestation = json.loads((self.root / "coverage-report/unit-results.json").read_text())
        self.assertEqual(
            {
                key: attestation[key]
                for key in (
                    "plan_hash",
                    "platform",
                    "device",
                    "expected_groups",
                    "executed_groups",
                    "missing_groups",
                    "unexpected_groups",
                    "status",
                )
            },
            {
                "plan_hash": "sha256:abc",
                "platform": "fake",
                "device": "device",
                "expected_groups": ["passed"],
                "executed_groups": ["passed"],
                "missing_groups": [],
                "unexpected_groups": [],
                "status": "passed",
            },
        )
        self.assertIn("Plan attestation: passed", (self.root / "summary").read_text())

    def test_plan_attestation_requires_a_hash_for_expected_groups(self):
        result = self.run_groups(
            [{"name": "passed", "path": "tests/a"}], CI_EXPECTED_UNIT_GROUPS='["passed"]'
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CI_PLAN_HASH is required", result.stderr)
        self.assertFalse((self.root / "coverage-report/unit-results.json").exists())

    def test_plan_attestation_rejects_expected_group_mismatch(self):
        result = self.run_groups(
            [{"name": "passed", "path": "tests/a"}],
            CI_EXPECTED_UNIT_GROUPS='["other"]',
            CI_PLAN_HASH="sha256:abc",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Expected unit groups do not match", result.stderr)
        self.assertFalse((self.root / "coverage-report/unit-results.json").exists())

    def test_pytest_worker_runs_coverage_in_process(self):
        environment = {
            "CI_COVERAGE_DIRECTORY": str(self.root / "coverage"),
            "CI_JUNIT_DIRECTORY": str(self.root / "junit"),
            "CI_JUNIT_PHASE": "normal",
            "RANK": "3",
        }
        arguments = ["run_unit_groups.py", "pytest-worker", "pytest", "-q"]
        with (
            mock.patch.dict(os.environ, environment, clear=False),
            mock.patch.object(sys, "argv", arguments),
            mock.patch("coverage.cmdline.main", return_value=7) as coverage_main,
            self.assertRaises(SystemExit) as raised,
        ):
            RUNNER.pytest_worker()
        self.assertEqual(raised.exception.code, 7)
        coverage_main.assert_called_once_with(
            [
                "run",
                f"--rcfile={self.root}/coverage/.coveragerc",
                "pytest",
                "-q",
                f"--junitxml={self.root}/junit/normal-3.xml",
            ]
        )

    def test_timeout_status_is_not_reported_as_pass(self):
        groups = [{"name": "slow", "path": "a"}, {"name": "passed", "path": "b"}]
        self.record_evidence({"CI_TEST_GROUP": "passed"})
        with (
            mock.patch.dict(os.environ, {**self.env, "CI_TEST_GROUPS": json.dumps(groups)}),
            mock.patch.object(RUNNER, "run_group", side_effect=[124, 0]),
            mock.patch("builtins.print") as output,
        ):
            self.assertEqual(RUNNER.main(), 1)
        messages = [call.args[0] for call in output.call_args_list]
        self.assertIn("::error::TIMEOUT: Unit group slow failed with exit code 124", messages)
        self.assertFalse(any(message.startswith("PASS: Unit tests: slow") for message in messages))
        summary = (self.root / "summary").read_text()
        self.assertIn("| slow | TIMEOUT | 124 | Executed |", summary)
        self.assertIn("| passed | PASS | 0 | Executed |", summary)

    def test_missing_evidence_cannot_be_reported_as_flaky_pass(self) -> None:
        self.record_evidence({"CI_TEST_GROUP": "passed"})
        result = self.root / ".retry-logs/unit-fake-device-passed/result.json"
        result.write_text(json.dumps({"status": "FLAKY_PASS"}))
        groups = [{"name": "passed", "path": "a"}]
        with (
            mock.patch.dict(os.environ, {**self.env, "CI_TEST_GROUPS": json.dumps(groups)}),
            mock.patch.object(RUNNER, "run_group", return_value=0),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(RUNNER.main(), 1)
        summary = (self.root / "summary").read_text()
        self.assertIn("| passed | FAIL | 1 | Executed |", summary)
        self.assertNotIn("FLAKY_PASS", summary)

    def test_reruns_skip_successes_and_eventually_succeed(self):
        groups = [{"name": "failed", "path": "a"}, {"name": "passed", "path": "b"}]
        for attempt in (1, 2):
            self.env["GITHUB_RUN_ATTEMPT"] = str(attempt)
            result = self.run_groups(groups)
            self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(
            (self.root / "calls").read_text().splitlines(),
            ["failed:local:a", "passed:unset:b", "failed:local:a"],
        )
        self.assertIn("Previously passed", result.stdout)
        self.assertIn("PASS: Unit tests: passed (Previously passed)", result.stdout)
        self.assertIn(
            "| passed | PASS | 0 | Previously passed |", (self.root / "summary").read_text()
        )
        # Simulate the transient failure disappearing without changing the test selection.
        (self.root / "tests/test_utils/runners/run_ci_unit_tests.sh").write_text(
            'echo "$CI_TEST_GROUP" >> "$GITHUB_WORKSPACE/calls"\n' + self.evidence_command
        )
        self.env["GITHUB_RUN_ATTEMPT"] = "3"
        self.assertEqual(self.run_groups(groups).returncode, 0)
        reports = self.root / "coverage-report"
        self.assertFalse((reports / "coverage-fake-device-failed.json").exists())
        self.assertTrue((reports / "coverage-fake-device-passed.json").exists())
        attestation = json.loads((reports / "unit-results.json").read_text())
        self.assertEqual(
            [{k: v for k, v in item.items() if k != "evidence"} for item in attestation["groups"]],
            [
                {"name": "failed", "exit_code": 0},
                {"name": "passed", "exit_code": 0, "reused": True},
            ],
        )
        self.assertEqual(attestation["expected_groups"], ["failed", "passed"])
        self.assertEqual(attestation["executed_groups"], ["failed", "passed"])
        self.assertEqual(attestation["status"], "passed")
        self.env["GITHUB_RUN_ATTEMPT"] = "4"
        self.assertEqual(self.run_groups(groups).returncode, 0)
        self.assertEqual((self.root / "calls").read_text().splitlines()[-1], "failed")
        self.assertEqual(len((self.root / "calls").read_text().splitlines()), 4)

    def test_missing_corrupt_or_unrelated_checkpoints_run_all_groups(self):
        groups = [{"name": "passed", "path": "a"}]
        self.assertEqual(self.run_groups(groups).returncode, 0)
        state = self.root / ".unit-checkpoint/state.json"
        original = state.read_text()
        for changes, content in (
            ({}, None),
            ({}, "invalid JSON"),
            ({}, "[]"),
            ({}, original.replace('"exit_code": 0', '"exit_code": false')),
            ({}, original.replace('"schema_version": 1', '"schema_version": 0')),
            ({"GITHUB_RUN_ID": "456"}, original),
            ({"GITHUB_SHA": "other"}, original),
            ({"CI_PLATFORM": "other"}, original),
            ({"CI_DEVICE": "other"}, original),
            ({"CI_NPROC_PER_NODE": "4"}, original),
            ({"CI_PYTEST_EXTRA_ARGS": '["-x"]'}, original),
            ({"GITHUB_RUN_ATTEMPT": "1"}, original),
            ({"CI_UNIT_RESUME": "false"}, original),
            ({}, original.replace('"attempt": 1', '"attempt": 3')),
        ):
            with self.subTest(changes=changes, content=content):
                if content is None:
                    state.unlink(missing_ok=True)
                else:
                    state.write_text(content)
                (self.root / "calls").unlink()
                with mock.patch.dict(self.env, {"GITHUB_RUN_ATTEMPT": "2", **changes}):
                    result = self.run_groups(groups)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual((self.root / "calls").read_text(), "passed:unset:a\n")

    def test_changed_group_selection_does_not_reuse_results(self):
        self.assertEqual(self.run_groups([{"name": "passed", "path": "a"}]).returncode, 0)
        self.env["GITHUB_RUN_ATTEMPT"] = "2"
        self.assertEqual(self.run_groups([{"name": "passed", "path": "b"}]).returncode, 0)
        self.assertEqual((self.root / "calls").read_text(), "passed:unset:a\npassed:unset:b\n")

    def test_interrupted_rerun_keeps_later_successes_and_runs_unfinished_groups(self):
        groups = [{"name": name, "path": name} for name in ("failed", "passed", "unfinished")]
        environment = {**self.env, "CI_TEST_GROUPS": json.dumps(groups)}
        self.record_evidence({"CI_TEST_GROUP": "passed"})
        for attempt, outcomes in ((1, [7, 0, KeyboardInterrupt()]), (2, [KeyboardInterrupt()])):
            with (
                mock.patch.dict(os.environ, {**environment, "GITHUB_RUN_ATTEMPT": str(attempt)}),
                mock.patch.object(RUNNER, "run_group", side_effect=outcomes),
                mock.patch("builtins.print") as output,
            ):
                with self.assertRaises(KeyboardInterrupt):
                    RUNNER.main()
            messages = [call.args[0] for call in output.call_args_list]
            self.assertEqual(
                sum(message.startswith("::group::") for message in messages),
                messages.count("::endgroup::"),
            )
            interrupted = "unfinished" if attempt == 1 else "failed"
            self.assertIn(f"::warning::INCOMPLETE: Unit tests: {interrupted}", messages)
            self.assertIn(
                f"| {interrupted} | INCOMPLETE | - | Interrupted |",
                (self.root / "summary").read_text(),
            )
            state = json.loads((self.root / ".unit-checkpoint/state.json").read_text())
            self.assertEqual(state["results"]["passed"]["exit_code"], 0)
            self.assertNotIn("unfinished", state["results"])
        self.env["GITHUB_RUN_ATTEMPT"] = "3"
        result = self.run_groups(groups)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(
            (self.root / "calls").read_text().splitlines(),
            ["failed:local:failed", "unfinished:unset:unfinished"],
        )

    def test_rerun_coverage_keeps_successes_and_replaces_failed_data(self):
        source = self.root / "megatron/core/example.py"
        source.parent.mkdir(parents=True)
        source.write_text(
            "import sys\nif sys.argv[1] == 'passed':\n    value = 1\n"
            "elif sys.argv[1] == 'failed':\n    value = 2\nelse:\n    value = 3\n"
        )
        groups = [{"name": name, "path": name} for name in ("failed", "passed")]
        environment = {
            **self.env,
            "CI_TEST_GROUPS": json.dumps(groups),
            "CI_PYTHON_BIN": sys.executable,
        }

        def run_group(env, timeout=3600):
            directory = Path(env["CI_COVERAGE_DIRECTORY"])
            directory.mkdir()
            config = directory / ".coveragerc"
            config.write_text(f"[run]\nparallel = true\ndata_file = {directory}/.coverage\n")
            name = env["CI_TEST_GROUP"] if env["GITHUB_RUN_ATTEMPT"] == "1" else "retry"
            subprocess.run(
                [sys.executable, "-m", "coverage", "run", f"--rcfile={config}", str(source), name],
                check=True,
                capture_output=True,
                timeout=10,
            )
            self.record_evidence(env)
            return 7 if name == "failed" else 0

        for attempt, expected in ((1, 1), (2, 0)):
            with (
                mock.patch.dict(os.environ, {**environment, "GITHUB_RUN_ATTEMPT": str(attempt)}),
                mock.patch.object(RUNNER, "run_group", side_effect=run_group) as run,
            ):
                self.assertEqual(RUNNER.main(), expected)
                self.assertEqual(run.call_count, 2 if attempt == 1 else 1)
        report = json.loads(
            (self.root / "coverage-report/coverage-fake-device-all.json").read_text()
        )
        lines = next(iter(report["files"].values()))["executed_lines"]
        self.assertIn(3, lines)
        self.assertIn(7, lines)
        self.assertNotIn(5, lines)

    def test_empty_invalid_and_duplicate_groups_fail_before_running(self):
        for groups in (
            [],
            [{"name": "../bad", "path": "tests/a"}],
            [{"name": "same", "path": "a"}, {"name": "same", "path": "b"}],
            [{"name": "empty", "path": ""}],
        ):
            with self.subTest(groups=groups):
                self.assertNotEqual(self.run_groups(groups).returncode, 0)
                self.assertFalse((self.root / "calls").exists())

    def test_hook_failure_is_a_group_failure_and_next_group_still_runs(self):
        (self.root / "setup.sh").write_text('if [ "$CI_TEST_GROUP" = failed ]; then exit 9; fi\n')
        result = self.run_groups([{"name": "failed", "path": "a"}, {"name": "passed", "path": "b"}])
        self.assertEqual(result.returncode, 1)
        self.assertEqual((self.root / "calls").read_text(), "passed:unset:b\n")
        self.assertIn("exit code 9", result.stdout)

    def test_real_platform_hooks_keep_group_settings_local(self):
        script = self.root / "tests/test_utils/runners/run_ci_unit_tests.sh"
        script.write_text(
            'printf "%s|%s|%s|%s\\n" "$CI_TEST_GROUP" "${MASTER_PORT:-}" '
            '"${MCCL_P2P_DISABLE:-}" "${PYTHONPATH:-}" >> "$GITHUB_WORKSPACE/hooks"\n'
            + self.evidence_command
        )
        for platform, groups in (
            ("musa", ["models", "core"]),
            ("ascend", ["models", "core"]),
            ("metax", ["data", "core"]),
        ):
            with self.subTest(platform=platform):
                setup = (ROOT / f".github/scripts/set_env_{platform}.sh").read_text()
                setup = setup.replace(
                    'source "$SCRIPT_DIR/set_env_common.sh"',
                    f'source "{ROOT}/.github/scripts/set_env_common.sh"',
                ).replace("/tmp/megatron-ci-stubs", str(self.root / "stubs"))
                (self.root / "setup.sh").write_text("python3() { :; }\n" + setup)
                result = self.run_groups([{"name": name, "path": "tests/a"} for name in groups])
                self.assertEqual(result.returncode, 0, result.stderr)
                rows = (self.root / "hooks").read_text().splitlines()[-2:]
                first, second = [row.split("|") for row in rows]
                if platform in ("musa", "ascend"):
                    self.assertIn(str(self.root / "stubs"), first[3])
                    self.assertNotIn(str(self.root / "stubs"), second[3])
                if platform == "musa":
                    self.assertEqual((first[1], second[1]), ("29601", "29600"))
                if platform == "metax":
                    self.assertEqual((first[2], second[2]), ("1", ""))

    def test_real_runner_rc_file_ignores_interpreter_startup_output(self):
        # Vendor images (e.g. Enflame TE-FL) print a banner to stdout at interpreter
        # startup; the generated coverage rc file must still parse.
        python = self.root / "python"
        python.write_text(
            "#!/usr/bin/env bash\n"
            'if [ "${1:-}" = -m ]; then exit 0; fi\n'
            "echo 'CUDA vendor backend skipped (CUDA build was disabled at build time)'\n"
            f'exec "{sys.executable}" "$@"\n'
        )
        python.chmod(0o755)
        coverage = self.root / "coverage"
        result = subprocess.run(
            ["bash", str(ROOT / "tests/test_utils/runners/run_ci_unit_tests.sh")],
            env={
                **self.env,
                "CI_PYTHON_BIN": str(python),
                "CI_PYTEST_BIN": str(python),
                "CI_TEST_GROUP": "core",
                "CI_TEST_PATH": "test_success.py",
                "CI_NPROC_PER_NODE": "1",
                "CI_IGNORED_TESTS": "[]",
                "CI_PYTEST_EXTRA_ARGS": '["-q"]',
                "CI_COVERAGE_DIRECTORY": str(coverage),
                "CI_COVERAGE_OMIT": json.dumps(["megatron/plugin/Ascend/"]),
            },
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        parser = configparser.ConfigParser()
        parser.read_string((coverage / ".coveragerc").read_text())
        self.assertEqual(
            parser.get("report", "omit").split(), [str(self.root / "megatron/plugin/Ascend/*")]
        )
        self.assertIn("@triton", parser.get("report", "exclude_also"))

    def test_real_runner_drops_paths_covered_by_directory_ignores(self):
        # Ignore entries are directories matched with containment and
        # trailing-slash normalization, mirroring
        # unit_group_routing.entry_covers: a slashless or parent entry removes
        # the same paths, and a fully covered group fails loudly instead of
        # letting pytest collect unrelated tests.
        cases = (
            ('["tests/unit_tests"]', "tests/unit_tests/inference/"),
            ('["tests/unit_tests/inference"]', "tests/unit_tests/inference/"),
            ('["tests/unit_tests/inference/"]', "tests/unit_tests/inference"),
        )
        for ignored, test_path in cases:
            with self.subTest(ignored=ignored, test_path=test_path):
                result = subprocess.run(
                    ["bash", str(ROOT / "tests/test_utils/runners/run_ci_unit_tests.sh")],
                    env={
                        **self.env,
                        "CI_PYTHON_BIN": sys.executable,
                        "CI_TEST_GROUP": "inference",
                        "CI_TEST_PATH": test_path,
                        "CI_NPROC_PER_NODE": "1",
                        "CI_IGNORED_TESTS": ignored,
                        "CI_PYTEST_EXTRA_ARGS": '["-q"]',
                    },
                    cwd=self.root,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("No tests selected", result.stdout + result.stderr)

    def test_transient_retry_keeps_only_final_coverage_and_reports_flakiness(self):
        script = self.root / "tests/test_utils/runners/run_ci_unit_tests.sh"
        script.write_text(
            'mkdir -p "$CI_COVERAGE_DIRECTORY"\n'
            'if [ ! -f "$GITHUB_WORKSPACE/first-failed" ]; then\n'
            '  touch "$GITHUB_WORKSPACE/first-failed"\n'
            '  echo partial > "$CI_COVERAGE_DIRECTORY/partial"\n'
            '  mkdir -p "$CI_JUNIT_DIRECTORY"\n'
            '  echo \'<testsuite><testcase><failure message="ReadTimeout"/></testcase></testsuite>\' > "$CI_JUNIT_DIRECTORY/normal-0.xml"\n'
            "  echo ReadTimeout; exit 1\n"
            "fi\n"
            'test ! -e "$CI_COVERAGE_DIRECTORY/partial"\n'
            'echo final > "$CI_COVERAGE_DIRECTORY/final"\n' + self.evidence_command
        )
        self.env["CI_TEST_RETRIES"] = "1"
        result = self.run_groups([{"name": "flaky", "path": "a"}])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("FLAKY_PASS", (self.root / "summary").read_text())
        self.assertTrue(
            json.loads((self.root / "coverage-report/unit-results.json").read_text())["groups"][0][
                "flaky"
            ]
        )
        self.assertTrue(
            (self.root / ".retry-logs/unit-fake-device-flaky/attempt-1-outputs/partial").exists()
        )
        self.assertFalse((self.root / ".unit-checkpoint/flaky/partial").exists())
        self.env["GITHUB_RUN_ATTEMPT"] = "2"
        rerun = self.run_groups([{"name": "flaky", "path": "a"}])
        self.assertEqual(rerun.returncode, 0, rerun.stderr)
        saved = json.loads((self.root / "coverage-report/unit-results.json").read_text())["groups"][
            0
        ]
        self.assertTrue(saved["flaky"])
        self.assertTrue(saved["reused"])

    def test_timeout_kills_the_group_and_returns_failure(self):
        (self.root / "setup.sh").write_text('echo $$ > "$GITHUB_WORKSPACE/pid"\nsleep 30\n')
        env = {**self.env, "CI_SETUP_SCRIPT": str(self.root / "setup.sh"), "CI_TEST_GROUP": "slow"}
        self.assertEqual(RUNNER.run_group(env, timeout=0.3), 124)
        pid = int((self.root / "pid").read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_process_group_cleanup_also_runs_after_success_and_interruption(self):
        for outcome in (0, KeyboardInterrupt()):
            process = mock.Mock(pid=12345)
            process.wait.side_effect = [outcome, 0]
            with (
                mock.patch.object(RUNNER.subprocess, "Popen", return_value=process),
                mock.patch.object(RUNNER.os, "killpg") as kill,
                mock.patch.object(RUNNER.threading, "Thread"),
            ):
                if isinstance(outcome, BaseException):
                    with self.assertRaises(KeyboardInterrupt):
                        RUNNER.run_group({**self.env, "CI_TEST_GROUP": "cleanup"})
                else:
                    self.assertEqual(RUNNER.run_group({**self.env, "CI_TEST_GROUP": "cleanup"}), 0)
                kill.assert_called_once_with(12345, signal.SIGKILL)

    def test_combined_coverage_includes_normal_and_partial_group_data(self):
        groups = [self.root / "first", self.root / "second"]
        for directory in groups:
            directory.mkdir()
            (directory / ".coveragerc").write_text("[run]\nparallel = true\n")
        (groups[0] / ".coverage").touch()
        (groups[1] / ".coverage.rank1").touch()
        output = self.root / "coverage-all.json"
        with mock.patch.object(RUNNER.subprocess, "run") as run:
            RUNNER.combine_coverage(groups, output, {"CI_PYTHON_BIN": "/custom/python"})
        self.assertEqual(run.call_count, 2)
        combine = run.call_args_list[0].args[0]
        self.assertEqual(combine[0], "/custom/python")
        self.assertIn(str(groups[0] / ".coverage"), combine)
        self.assertIn(str(groups[1] / ".coverage.rank1"), combine)
        self.assertNotIn(str(groups[0] / ".coveragerc"), combine)
        self.assertIn(str(output), run.call_args_list[1].args[0])

    def test_reporting_failure_does_not_override_test_result(self):
        (self.root / ".coverage").touch()
        (self.root / ".coveragerc").touch()
        with mock.patch.object(RUNNER.subprocess, "run", side_effect=OSError("unavailable")):
            RUNNER.combine_coverage([self.root], self.root / "all.json", {})

    def test_real_coverage_combines_completed_and_interrupted_groups(self):
        source = self.root / "megatron/core/example.py"
        source.parent.mkdir(parents=True)
        source.write_text(
            "import sys\nif sys.argv[1] == 'first':\n    value = 1\nelse:\n    value = 2\n"
        )
        directories = [self.root / "first", self.root / "second"]
        for directory in directories:
            directory.mkdir()
            config = directory / ".coveragerc"
            config.write_text(f"[run]\nparallel = true\ndata_file = {directory}/.coverage\n")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "coverage",
                    "run",
                    f"--rcfile={config}",
                    str(source),
                    directory.name,
                ],
                check=True,
                capture_output=True,
                timeout=10,
            )
        # The first group finished reporting; the second left raw rank data.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "coverage",
                "combine",
                f"--rcfile={directories[0] / '.coveragerc'}",
                str(directories[0]),
            ],
            check=True,
            capture_output=True,
            timeout=10,
        )
        output = self.root / "combined.json"
        RUNNER.combine_coverage(directories, output, {**self.env, "CI_PYTHON_BIN": sys.executable})
        report = json.loads(output.read_text())
        measured = next(iter(report["files"].values()))
        self.assertEqual(measured["executed_lines"], [1, 2, 3, 5])
        self.assertTrue((directories[0] / ".coverage").exists())
        self.assertTrue(list(directories[1].glob(".coverage.*")))


class UnitWorkflowTests(unittest.TestCase):
    def test_all_configured_platforms_use_shared_group_runner(self):
        common = yaml.safe_load((ROOT / ".github/workflows/all_tests_common.yml").read_text())
        pipeline = yaml.safe_load((ROOT / ".github/workflows/_platform_pipeline.yml").read_text())
        self.assertEqual(
            pipeline["jobs"]["test"]["uses"], "./.github/workflows/all_tests_common.yml"
        )
        self.assertTrue(pipeline[True]["workflow_call"]["inputs"]["run_unit_tests"]["default"])
        unit = common["jobs"]["unit_tests"]
        self.assertEqual(unit["uses"], "./.github/workflows/unit_tests_common.yml")
        self.assertEqual(
            unit["with"]["test_groups"], "${{ needs.checkout_and_config.outputs.unit_test_groups }}"
        )
        self.assertEqual(list(unit["strategy"]["matrix"]), ["device"])
        platforms = []
        for path in sorted((ROOT / ".github/configs").glob("*.yml")):
            if path.stem in MATRIX._NON_PLATFORM_STEMS:
                continue
            with self.subTest(platform=path.stem):
                platforms.append(path.stem)
                config = yaml.safe_load(path.read_text())
                unit = config["test_matrix"]["unit"]
                # Scope lives in the catalog; a platform only opts out.
                self.assertNotIn("groups", unit)
                resolved = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / ".github/scripts/ci/resolve_unit_groups.py"),
                        "--platform-config",
                        str(path),
                    ],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(resolved.returncode, 0, resolved.stderr)
                groups = json.loads(resolved.stdout)
                self.assertGreater(len(groups), 1)
                names = [group["name"] for group in groups]
                self.assertEqual(len(names), len(set(names)))
                for group in groups:
                    self.assertRegex(group["name"], r"^[A-Za-z0-9_-]+$")
                    self.assertTrue(group["path"].strip())
                workflow = yaml.safe_load(
                    (ROOT / f".github/workflows/all_tests_{path.stem}.yml").read_text()
                )
                job = workflow["jobs"]["run_tests"]
                self.assertEqual(job["uses"], "./.github/workflows/_platform_pipeline.yml")
                self.assertEqual(job["with"]["platform"], path.stem)
                self.assertTrue(job["with"].get("run_unit_tests", True))
                self.assertIn("  unit_group)", (ROOT / config["setup_script"]).read_text())
        self.assertTrue(platforms)

    def test_functional_cases_and_goldens_exist(self):
        """The functional matrix must point at prepared cases and goldens."""
        for path in sorted((ROOT / ".github/configs").glob("*.yml")):
            if path.stem in MATRIX._NON_PLATFORM_STEMS:
                continue
            config = yaml.safe_load(path.read_text())
            for entry in config["test_matrix"]["functional"]["train"]:
                case = (
                    ROOT / "tests/functional_tests/test_cases" / entry["model"] / entry["test_case"]
                )
                golden = (
                    case
                    / f"golden_values_{entry['golden_environment']}_{entry['golden_platform']}.json"
                )
                with self.subTest(platform=path.stem, case=entry["test_case"]):
                    self.assertTrue(case.is_dir(), f"missing case directory: {case}")
                    self.assertTrue((case / "model_config.yaml").is_file())
                    self.assertTrue(golden.is_file(), f"missing golden values: {golden}")

    def test_one_job_prepares_once_and_calls_existing_group_runner(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/unit_tests_common.yml").read_text())
        self.assertEqual(list(workflow["jobs"]), ["unit_test"])
        job = workflow["jobs"]["unit_test"]
        self.assertNotIn("strategy", job)
        steps = {step["name"]: step for step in job["steps"]}
        self.assertEqual(steps["Setup platform environment"]["env"]["CI_TEST_GROUP"], "__all__")
        runner = steps["Run unit test groups sequentially"]
        self.assertEqual(runner["env"]["CI_TEST_GROUPS"], "${{ inputs.test_groups }}")
        for name in ("Install configured runtime packages", "Install TE-FL wheel"):
            self.assertIn(name, steps)
        for step in job["steps"]:
            if step.get("uses") == "actions/checkout@v4":
                self.assertEqual(step["with"]["fetch-depth"], 1)
            if step.get("uses") == "actions/download-artifact@v4":
                self.assertEqual(step["with"]["name"], "${{ inputs.te_fl_artifact }}")
                self.assertEqual(step["with"]["path"], "te-fl-wheel")
        for name in ("Upload Coverage Report", "Upload Coverage Report to FlagCICD"):
            self.assertIn("!cancelled()", steps[name]["if"])
        self.assertIn(
            "CI_COVERAGE_DIRECTORY",
            (ROOT / "tests/test_utils/runners/run_ci_unit_tests.sh").read_text(),
        )

    def test_checkpoint_cache_is_scoped_to_run_and_saved_even_on_failure(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/unit_tests_common.yml").read_text())
        steps = {step["name"]: step for step in workflow["jobs"]["unit_test"]["steps"]}
        restore = steps["Restore previous unit results"]
        save = steps["Save unit results for reruns"]
        self.assertEqual(restore["if"], "github.run_attempt > 1")
        self.assertEqual(restore["uses"], "actions/cache/restore@v4")
        self.assertEqual(save["uses"], "actions/cache/save@v4")
        self.assertEqual(restore["with"]["key"], save["with"]["key"])
        self.assertEqual(restore["with"]["path"], ".unit-checkpoint")
        for key in ("github.run_id", "github.sha", "inputs.platform", "inputs.device"):
            self.assertIn(key, restore["with"]["restore-keys"])
        self.assertIn("github.run_attempt", save["with"]["key"])
        self.assertIn("always()", save["if"])
        self.assertIn("steps.unit_test.outcome != 'skipped'", save["if"])
        self.assertTrue(save["continue-on-error"])
        self.assertTrue(restore["continue-on-error"])
        resume = steps["Run unit test groups sequentially"]["env"]["CI_UNIT_RESUME"]
        self.assertIn("steps.unit_results_cache.outcome == 'success'", resume)
        self.assertIn("steps.unit_results_cache.outputs.cache-matched-key != ''", resume)
        self.assertEqual(restore["timeout-minutes"], 5)
        self.assertEqual(save["timeout-minutes"], 5)
        self.assertTrue(steps["Upload Coverage Report"]["with"]["overwrite"])

    def test_plan_identity_is_forwarded_and_attested(self):
        ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
        outputs = ci["jobs"]["generate-matrix"]["outputs"]
        for field in ("plan_hash", "plan_status", "expected_unit_groups"):
            with self.subTest(field=field):
                self.assertIn(field, outputs)
        matrix_steps = {
            step["name"]: step for step in ci["jobs"]["generate-matrix"]["steps"] if "name" in step
        }
        self.assertEqual(matrix_steps["Upload unit test plan"]["if"], "always()")
        platform_job = ci["jobs"]["platform-pipeline"]
        self.assertEqual(
            platform_job["with"]["expected_unit_groups"], "${{ toJson(matrix.groups) }}"
        )
        self.assertEqual(
            platform_job["with"]["plan_hash"], "${{ needs.generate-matrix.outputs.plan_hash }}"
        )

        pipeline = yaml.safe_load((ROOT / ".github/workflows/_platform_pipeline.yml").read_text())
        pipeline_inputs = pipeline[True]["workflow_call"]["inputs"]
        self.assertIn("plan_hash", pipeline_inputs)
        self.assertIn("expected_unit_groups", pipeline_inputs)
        self.assertEqual(pipeline["jobs"]["test"]["with"]["plan_hash"], "${{ inputs.plan_hash }}")
        self.assertEqual(
            pipeline["jobs"]["test"]["with"]["expected_unit_groups"],
            "${{ inputs.expected_unit_groups }}",
        )

        common = yaml.safe_load((ROOT / ".github/workflows/all_tests_common.yml").read_text())
        self.assertIn("plan_hash", common[True]["workflow_call"]["inputs"])
        self.assertIn("expected_unit_groups", common[True]["workflow_call"]["inputs"])
        unit_with = common["jobs"]["unit_tests"]["with"]
        self.assertEqual(unit_with["plan_hash"], "${{ inputs.plan_hash }}")
        self.assertEqual(unit_with["expected_unit_groups"], "${{ inputs.expected_unit_groups }}")

        unit = yaml.safe_load((ROOT / ".github/workflows/unit_tests_common.yml").read_text())
        unit_inputs = unit[True]["workflow_call"]["inputs"]
        self.assertEqual(unit_inputs["plan_hash"]["default"], "")
        self.assertEqual(unit_inputs["expected_unit_groups"]["default"], "[]")
        steps = {step["name"]: step for step in unit["jobs"]["unit_test"]["steps"]}
        runner = steps["Run unit test groups sequentially"]
        self.assertEqual(runner["env"]["CI_PLAN_HASH"], "${{ inputs.plan_hash }}")
        self.assertEqual(
            runner["env"]["CI_EXPECTED_UNIT_GROUPS"], "${{ inputs.expected_unit_groups }}"
        )
        attestation = steps["Verify unit plan attestation"]
        self.assertIn("always()", attestation["if"])
        self.assertEqual(attestation["env"]["PLAN_HASH"], "${{ inputs.plan_hash }}")
        self.assertEqual(
            attestation["env"]["EXPECTED_UNIT_GROUPS"], "${{ inputs.expected_unit_groups }}"
        )

        complete = {step["name"]: step for step in ci["jobs"]["ci-complete"]["steps"]}
        self.assertEqual(
            complete["Download unit execution attestations"]["with"]["pattern"], "coverage-*"
        )
        self.assertIn("Verify unit plan across platforms", complete)

    def test_all_platforms_have_install_free_group_hooks(self):
        for name in (
            "cuda",
            "musa",
            "ascend",
            "enflame",
            "hygon",
            "kunlunxin",
            "metax",
            "ppu",
            "iluvatar",
        ):
            script = (ROOT / f".github/scripts/set_env_{name}.sh").read_text()
            hook = script.split("  unit_group)\n", 1)[1].split("    ;;", 1)[0]
            self.assertNotIn("pip", hook)
            self.assertNotIn("setup_unit_environment", hook)
        musa = (ROOT / ".github/scripts/set_env_musa.sh").read_text()
        self.assertIn('${CI_TEST_GROUP:-}" = __all__', musa)


if __name__ == "__main__":
    unittest.main()
