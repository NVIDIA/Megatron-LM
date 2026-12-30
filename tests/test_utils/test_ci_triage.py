# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from click.testing import CliRunner

from tests.test_utils.python_scripts import generate_jet_trigger_job, linear_ci, recipe_parser


def _mock_llm_reporting(monkeypatch):
    summarize = Mock(
        side_effect=lambda failures, _prompt: [
            linear_ci._fallback_summary(failure) for failure in failures
        ]
    )

    def group_failures(failures):
        grouped = {}
        for failure in failures:
            grouped.setdefault((failure["category"], failure["summary"]), []).append(
                failure["test_name"]
            )
        return (
            [
                {"label": f"test-bucket-{index}", "rationale": summary, "tests": tests}
                for index, ((_, summary), tests) in enumerate(grouped.items(), 1)
            ],
            None,
        )

    subcategorize = Mock(side_effect=group_failures)
    digest = Mock(return_value="LLM pipeline digest")
    monkeypatch.setattr(linear_ci.summarizer, "_summarize_failures", summarize)
    monkeypatch.setattr(linear_ci.summarizer, "_subcategorize", subcategorize)
    monkeypatch.setattr(linear_ci.summarizer, "_digest", digest)
    return summarize, subcategorize, digest


@pytest.fixture
def notify_module(monkeypatch):
    pytest.importorskip("cerno.slack_notification")
    monkeypatch.setenv("GITLAB_ENDPOINT", "ci.example.com")
    from tests.test_utils.python_scripts import notify

    return notify


def test_build_test_script_preserves_workload_exit_code():
    script = generate_jet_trigger_job.build_test_script("python workload.py")

    assert "set +e" in script
    assert "set -o pipefail" in script
    assert "python workload.py 2>&1 | tee jet_workload.log" in script
    assert "exit_code=${PIPESTATUS[0]}" in script
    assert "set -e" in script
    assert "extract-errors jet_workload.log" in script
    assert "--output error_report.json" in script
    assert 'exit "$exit_code"' in script


@pytest.mark.parametrize("enable_error_extraction", [False, True])
def test_error_extraction_is_opt_in_for_generated_jobs(
    monkeypatch, tmp_path, enable_error_extraction
):
    workload = recipe_parser.dotdict(
        type="basic",
        spec=recipe_parser.dotdict(model="gpt", environment="dev", test_case="triage-test"),
    )
    monkeypatch.setattr(
        generate_jet_trigger_job.recipe_parser, "load_workloads", lambda **_kwargs: [workload]
    )
    output_path = tmp_path / "pipeline.yml"
    args = [
        "--scope",
        "mr",
        "--environment",
        "dev",
        "--n-repeat",
        "1",
        "--time-limit",
        "60",
        "--test-cases",
        "all",
        "--platform",
        "dgx_h100",
        "--cluster",
        "ghci",
        "--output-path",
        str(output_path),
        "--container-image",
        "utility",
        "--container-tag",
        "test",
        "--dependent-job",
        "functional:configure",
        "--record-checkpoints",
        "false",
        "--slurm-account",
        "mcore",
        "--no-enable-warmup",
    ]
    if enable_error_extraction:
        args.append("--enable-error-extraction")

    result = CliRunner().invoke(generate_jet_trigger_job.main, args)

    assert result.exit_code == 0, result.output
    job = yaml.safe_load(output_path.read_text())["triage-test"]
    if enable_error_extraction:
        assert "extract-errors jet_workload.log" in job["script"][0]
        assert job["artifacts"]["paths"] == ["results/", "jet_workload.log", "error_report.json"]
    else:
        assert "extract-errors" not in job["script"][0]
        assert job["artifacts"]["paths"] == ["results/"]


@pytest.mark.parametrize("scope", ["mr", "mr-slim", "nightly"])
def test_gb300_child_pipeline_matches_gb200_without_blocking(scope, tmp_path):
    root = Path(__file__).resolve().parents[2]
    pipeline = yaml.safe_load((root / ".gitlab-ci.yml").read_text())
    functional = yaml.safe_load((root / ".gitlab/stages/04.functional-tests.yml").read_text())
    cluster = pipeline["variables"]["CLUSTER_GB300"]["value"]
    bridge = functional["functional:run_dev_dgx_gb300"]
    assert bridge["allow_failure"] is True
    assert bridge["trigger"]["strategy"] is None
    assert cluster == "dgxgb300_oci-jhb"

    inventories = {}
    for platform in ("dgx_gb200", "dgx_gb300"):
        workloads = recipe_parser.load_workloads(
            container_tag="test", environment="dev", platform=platform, scope=scope
        )
        inventories[platform] = sorted(
            (item.spec["model"], item.spec["test_case"], item.spec["nodes"], item.spec["gpus"])
            for item in workloads
            if item.type != "build"
        )
        if platform == "dgx_gb300" and scope in ("mr", "mr-slim"):
            functional_workloads = [
                item
                for item in workloads
                if item.type != "build" and "golden_platform" in item.spec
            ]
            assert len(functional_workloads) == (19 if scope == "mr" else 2)
            assert all(item.spec["golden_platform"] == "dgx_gb300" for item in functional_workloads)
    assert inventories["dgx_gb300"]
    assert inventories["dgx_gb300"] == inventories["dgx_gb200"]

    # Exercise the actual configure step, including its scope guard and generator.
    (tmp_path / "tests").symlink_to(root / "tests", target_is_directory=True)
    steps = functional["functional:configure"]["script"]
    arguments = next(step for step in steps if "\nARGS=(" in step)
    generation = next(step for step in steps if "--platform dgx_gb300" in step)
    environment = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "BUILD": "yes",
        "FUNCTIONAL_TEST": "yes",
        "FUNCTIONAL_TEST_SCOPE": scope,
        "FUNCTIONAL_TEST_REPEAT": "1",
        "FUNCTIONAL_TEST_TIME_LIMIT": "2700",
        "FUNCTIONAL_TEST_CASES": "all",
        "UTILITY_IMAGE": "utility",
        "CI_PIPELINE_ID": "test",
        "RECORD_CHECKPOINTS": "false",
        "CI_SLURM_ACCOUNT": "mcore",
        "CLUSTER_GB300": cluster,
    }
    result = subprocess.run(
        ["bash", "-e", "-u", "-o", "pipefail"],
        input=arguments + generation,
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # GitLab encloses regexes in slashes; bash uses the same expression without them.
    rule = re.sub(r"/([^/]+)/", r"\1", bridge["rules"][1]["if"])
    subprocess.run(["bash", "-c", f"[[ {rule} ]]"], env=environment, check=True)
    generated = yaml.safe_load((tmp_path / "functional-test-job-dev-GB300.yaml").read_text())
    jobs = {
        name: job for name, job in generated.items() if isinstance(job, dict) and "script" in job
    }
    assert set(jobs) == {case for _, case, _, _ in inventories["dgx_gb300"]}
    for job in jobs.values():
        assert job["timeout"] == "24 hours"
        assert f"--cluster {cluster}" in job["script"][0]
        assert "--platform dgx_gb300" in job["script"][0]
        assert f"--scope {scope}" in job["script"][0]


def test_cerno_hard_cutover_contract():
    pipeline = yaml.safe_load(Path(".gitlab-ci.yml").read_text())
    config = yaml.safe_load(Path(".gitlab/cerno.yml").read_text())
    triage = Path(".gitlab/stages/06.triage.yml").read_text()
    dockerfile = Path("docker/Dockerfile.linting").read_text()
    build_script = Path(".gitlab/scripts/build.sh").read_text()

    assert pipeline["variables"]["CERNO_CONFIG"] == ".gitlab/cerno.yml"
    assert not config.get("report_artifacts")
    assert not config.get("error_extraction", {}).get("resolution_configs")
    assert triage.count("cerno-linear") == 3
    assert triage.count("cerno-notify") == 2
    assert triage.count('--config "${CERNO_CONFIG}"') == 4
    assert '"cerno @ git+${CI_SERVER_URL}/dl/nemo/cerno.git@${CERNO_COMMIT}"' in dockerfile
    assert "id=CERNO_TOKEN" in dockerfile
    assert "/run/secrets/CERNO_TOKEN" in dockerfile
    assert "--secret id=CERNO_TOKEN,env=PAT" in build_script


def test_linear_write_resolves_assignee_from_cerno_config_or_oncall():
    triage = yaml.safe_load(Path(".gitlab/stages/06.triage.yml").read_text())
    script = "\n".join(triage["triage:linear_write"]["script"])

    resolver, writer = script.split("cerno-linear write")
    assert "resolve_oncall_assignee.py" in resolver
    assert '--config "${CERNO_CONFIG}"' in resolver
    assert "--schedule-file .github/oncall_schedule.json" in script
    assert '--assignee "${LINEAR_ASSIGNEE}"' in writer


def test_notification_rules_use_expected_pipeline_sources():
    unit = yaml.safe_load(Path(".gitlab/stages/02.test.yml").read_text())
    functional = yaml.safe_load(Path(".gitlab/stages/04.functional-tests.yml").read_text())
    triage = yaml.safe_load(Path(".gitlab/stages/06.triage.yml").read_text())

    unit_conditions = [
        rule["if"] for rule in unit["test:unit_tests_notify"]["rules"] if "if" in rule
    ]
    assert unit_conditions == [
        '$CI_PIPELINE_SOURCE == "schedule" && '
        '($CI_COMMIT_BRANCH == "ci-unit-test-extended" || '
        '$CI_COMMIT_BRANCH ==  "ci-dev-unit-test-extended")'
    ]

    assert "functional:smoke_notify" not in functional
    assert functional["functional:x_notify"]["rules"][0]["if"] == (
        '($CI_PIPELINE_SOURCE == "schedule" || $CI_COMMIT_BRANCH == "main") && '
        '$FUNCTIONAL_TEST == "yes"'
    )

    triage_jobs = (".linear_reconcile_rules", "triage:linear_write", "triage:slack_linear_followup")
    for job_name in triage_jobs:
        condition = triage[job_name]["rules"][0]["if"]
        assert '$FUNCTIONAL_TEST == "yes"' in condition
        assert '$CI_PIPELINE_SOURCE == "schedule"' in condition
        assert '$CI_COMMIT_BRANCH == "main"' in condition


def test_all_generated_test_types_enable_error_extraction():
    unit = Path(".gitlab/stages/02.test.yml").read_text()
    integration = Path(".gitlab/stages/03.integration-tests.yml").read_text()
    functional = Path(".gitlab/stages/04.functional-tests.yml").read_text()

    assert unit.count('"--enable-error-extraction"') >= 1
    assert integration.count('"--enable-error-extraction"') >= 1
    assert functional.count('"--enable-error-extraction"') >= 2


def test_functional_notifications_are_parent_aggregate_only():
    launcher = Path("tests/test_utils/python_scripts/launch_jet_workload.py").read_text()
    functional = yaml.safe_load(Path(".gitlab/stages/04.functional-tests.yml").read_text())
    notify_script = "\n".join(functional["functional:x_notify"]["script"])

    assert "send_slack_alert" not in launcher
    assert "notify.py" not in launcher
    assert notify_script.count("python tests/test_utils/python_scripts/notify.py") == 1
    assert "--check-for functional-tests" in notify_script
    assert "--pipeline-context $CONTEXT" in notify_script


def test_get_pipeline_jobs_uses_triage_collector(monkeypatch, notify_module):
    notify = notify_module
    bridges = [
        SimpleNamespace(
            name="functional:run_dev_dgx_h100", attributes={"downstream_pipeline": {"id": 101}}
        ),
        SimpleNamespace(
            name="functional:smoke-gb200", attributes={"downstream_pipeline": {"id": 102}}
        ),
    ]
    root_pipeline = Mock()
    root_pipeline.bridges.list.return_value = bridges
    project = Mock()
    project.pipelines.get.return_value = root_pipeline
    handle = Mock()
    handle.projects.get.return_value = project
    monkeypatch.setattr(notify, "get_gitlab_handle", lambda: handle)
    collector = Mock(
        side_effect=[
            [{"status": "failed", "gpu": "Unknown"}],
            [{"status": "failed", "gpu": "Unknown"}],
        ]
    )
    monkeypatch.setattr(notify.notification, "get_jobs_from_pipeline", collector)

    assert notify.get_pipeline_jobs(123, notify.JOB_PREFIXES["functional-tests"]) == [
        ("functional:run_dev_dgx_h100", 101, [{"status": "failed", "gpu": "H100"}]),
        ("functional:smoke-gb200", 102, [{"status": "failed", "gpu": "GB200"}]),
    ]
    assert collector.call_args_list == [((project, 101),), ((project, 102),)]


@pytest.mark.parametrize(
    "status", ["created", "pending", "running", "success", "failed", "canceled", "skipped"]
)
def test_gb300_notification_only_reports_completed_child(
    monkeypatch, notify_module, caplog, status
):
    notify = notify_module
    child_url = "https://ci.example.com/ADLR/megatron-lm/-/pipelines/103"
    root_pipeline = Mock()
    root_pipeline.bridges.list.return_value = [
        SimpleNamespace(
            name="functional:run_dev_dgx_gb300",
            attributes={"downstream_pipeline": {"id": 103, "status": status, "web_url": child_url}},
        )
    ]
    project = Mock()
    project.pipelines.get.return_value = root_pipeline
    collector = Mock(return_value=[{"status": status, "gpu": "Unknown", "allow_failure": False}])
    monkeypatch.setattr(notify.notification, "get_jobs_from_pipeline", collector)

    jobs = notify.get_pipeline_jobs(123, notify.JOB_PREFIXES["functional-tests"], project=project)

    if status in {"created", "pending", "running"}:
        assert jobs == []
        collector.assert_not_called()
        assert child_url in caplog.text
        assert status in caplog.text
    else:
        assert jobs == [
            (
                "functional:run_dev_dgx_gb300",
                103,
                [{"status": status, "gpu": "GB300", "allow_failure": False}],
            )
        ]
        collector.assert_called_once_with(project, 103)


def test_build_linear_reports_groups_matching_failures(monkeypatch):
    summarize, subcategorize, digest = _mock_llm_reporting(monkeypatch)
    pipeline_jobs = [
        (
            "functional:run_dev_dgx_h100",
            101,
            [
                {
                    "config_name": "gpt_pass",
                    "id": 1,
                    "status": "success",
                    "allow_failure": False,
                    "error_type": None,
                },
                {
                    "config_name": "gpt_fail_a",
                    "id": 2,
                    "status": "failed",
                    "allow_failure": False,
                    "error_type": "CUDA OOM",
                },
            ],
        ),
        (
            "functional:run_lts_dgx_h100",
            102,
            [
                {
                    "config_name": "gpt_fail_b",
                    "id": 3,
                    "status": "failed",
                    "allow_failure": True,
                    "error_type": None,
                }
            ],
        ),
        (
            "functional:smoke-gb200",
            103,
            [
                {
                    "config_name": "gpt_smoke_fail",
                    "id": 4,
                    "status": "failed",
                    "allow_failure": False,
                    "error_type": "CUDA OOM",
                }
            ],
        ),
    ]
    reports = {
        2: {
            "exit_code_training": 1,
            "category": "CUDA OOM",
            "error_subtype": "torch.OutOfMemoryError",
            "excerpt": "CUDA out of memory",
        },
        3: {
            "exit_code_training": 1,
            "category": "CUDA OOM",
            "error_subtype": "torch.OutOfMemoryError",
            "excerpt": "CUDA out of memory",
        },
        4: {
            "exit_code_training": 1,
            "category": "CUDA OOM",
            "error_subtype": "torch.OutOfMemoryError",
            "excerpt": "CUDA out of memory",
        },
    }

    summaries, buckets = linear_ci.build_pipeline_reports(
        123, "nightly", pipeline_jobs, reports.get, "https://ci.example.com/ADLR/megatron-lm"
    )

    stats = summaries["modules"][linear_ci.LINEAR_MODULE]
    assert stats == {"passed": 1, "failed": 3, "passed_tests": ["gpt_pass@dev-dgx-h100"]}
    assert len(buckets["buckets"]) == 1
    bucket = buckets["buckets"][0]
    assert bucket["module"] == linear_ci.LINEAR_MODULE
    assert bucket["category"] == "CUDA OOM"
    assert bucket["rationale"] == "CUDA OOM: torch.OutOfMemoryError"
    assert bucket["tests"] == [
        {
            "name": "gpt_fail_a@dev-dgx-h100",
            "job_url": "https://ci.example.com/ADLR/megatron-lm/-/jobs/2",
        },
        {
            "name": "gpt_fail_b@lts-dgx-h100",
            "job_url": "https://ci.example.com/ADLR/megatron-lm/-/jobs/3",
        },
        {
            "name": "gpt_smoke_fail@smoke-gb200",
            "job_url": "https://ci.example.com/ADLR/megatron-lm/-/jobs/4",
        },
    ]
    summarize.assert_called_once()
    subcategorize.assert_called_once()
    digest.assert_called_once()


def _failure_reports(*cases):
    jobs = {}
    reports = {}
    for job_id, (recipe, gpu, report) in enumerate(cases, 1):
        jobs.setdefault(gpu, []).append({"config_name": recipe, "id": job_id, "status": "failed"})
        reports[job_id] = report
    return linear_ci.build_pipeline_reports(
        123,
        "nightly",
        [(f"functional:run_dev_dgx_{gpu}", 101, group) for gpu, group in jobs.items()],
        reports.get,
        "https://ci.example.com",
    )


def test_explicit_checks_group_by_family_variant_and_failed_metrics(monkeypatch):
    _mock_llm_reporting(monkeypatch)
    loss = {"error_subtype": "AssertionError: The following metrics failed: lm loss"}
    both = {
        "category": "Python Error",
        "excerpt": (
            "APPROXIMATE test for metric mem-allocated-bytes: PASSED\n"
            "FAILED test_regular_pipeline - AssertionError: The following metrics failed: "
            "lm loss, num-zeros, num-zeros"
        ),
    }
    reverse = {"error_subtype": "AssertionError: The following metrics failed: num-zeros, lm loss"}
    logprobs = {
        "error_type": "Python Error",
        "error_subtype": "-1.11444 vs -13.61868",
        "excerpt": (
            '    f"Logprobs length mismatch: {length}"\n'
            "E    AssertionError: Logprobs differ at index 63: -1.11444 vs -13.61868"
        ),
    }
    token = {"error_subtype": "AssertionError: Token mismatch:"}
    summaries, report = _failure_reports(
        ("bert_mcore_tp1", "h100", both),
        ("bert_mcore_tp2", "h100", reverse),
        ("bert_mcore_tp1", "gb200", both),
        ("gpt3_mcore_tp1", "h100", both),
        ("gpt3_mcore_tp2", "h100", loss),
        ("gpt_dynamic_inference_tp1", "h100", logprobs),
        ("gpt_dynamic_inference_tp2", "h100", token),
    )
    buckets = report["buckets"]
    assert len({bucket["label"] for bucket in buckets}) == len(buckets) == 6
    assert summaries["modules"][linear_ci.LINEAR_MODULE]["failed"] == 7
    grouped = next(bucket for bucket in buckets if len(bucket["tests"]) == 2)
    assert grouped["category"] == "Golden Value Mismatch"
    assert (
        grouped["rationale"]
        == "bert_mcore on dev-dgx-h100: Golden comparison failed for lm loss, num-zeros"
    )
    assert {t["name"] for t in grouped["tests"]} == {
        "bert_mcore_tp1@dev-dgx-h100",
        "bert_mcore_tp2@dev-dgx-h100",
    }
    inference = [b for b in buckets if b["category"] == "Inference Mismatch"]
    assert {b["rationale"].split(": ")[-1] for b in inference} == {
        "Logprob values differ",
        "Token IDs differ",
    }


def test_resume_and_two_sided_timing_checks_are_not_golden_loss_regressions(monkeypatch):
    _mock_llm_reporting(monkeypatch)
    assertion = "AssertionError: The following metrics failed: lm loss"
    resume = {
        "error_subtype": assertion,
        "excerpt": f"FAILED test_resume.py::test_resume_checkpoint_pipeline - {assertion}",
    }
    timing = {
        "error_subtype": "AssertionError: Iteration time 0.8 s not within 15% of golden value ~1 s."
    }
    _, report = _failure_reports(
        ("gpt3_mcore_tp1", "h100", {"error_subtype": assertion}),
        ("gpt3_mcore_tp2", "h100", resume),
        ("gpt_grpo_tp4", "h100", timing),
    )
    assert {b["category"] for b in report["buckets"]} == {
        "Golden Value Mismatch",
        "Checkpoint Resume Mismatch",
        "Performance Mismatch",
    }


def test_perf_buckets_distinguish_baseline_refresh_from_regression(monkeypatch):
    _mock_llm_reporting(monkeypatch)
    faster = {
        "category": "Golden Value Regression",
        "excerpt": (
            "FAIL throughput_tok_per_sec  measured= 82  baseline= 68  delta=+21%  ceiling= 81 "
            "(improvement too large — refresh baseline)\nREGRESSION: outside tolerance\n"
            + "NCCL WARN\n" * 200
        ),
    }
    slower = {
        "category": "Golden Value Regression",
        "excerpt": (
            "PASS p99_latency_ms measured= 5  baseline= 5  delta=+0%  ceiling= 6\n"
            "FAIL throughput_tok_per_sec measured= 83  baseline= 100  delta=-17%  floor= 90\n"
            "FAIL tpot_ms_per_tok measured= 24  baseline= 20  delta=+20%  ceiling= 22"
        ),
    }
    _, report = _failure_reports(
        ("gpt_16b_perf", "gb200", faster),
        ("hybrid_2b_perf", "gb200", faster),
        ("hybrid_2b_perf", "h100", slower),
    )
    assert sorted(b["category"] for b in report["buckets"]) == [
        "Golden Value Improvement",
        "Golden Value Improvement",
        "Performance Regression",
    ]
    improvement = next(b for b in report["buckets"] if b["category"] == "Golden Value Improvement")
    assert "improvement too large" in improvement["sample_excerpt"]
    assert "NCCL WARN" not in improvement["sample_excerpt"]
    regression = next(b for b in report["buckets"] if b["category"] == "Performance Regression")
    assert "throughput_tok_per_sec below floor" in regression["rationale"]
    assert "tpot_ms_per_tok above ceiling" in regression["rationale"]
    assert "p99" not in regression["rationale"]


def test_configured_assertion_does_not_override_unrelated_errors(monkeypatch, tmp_path):
    _mock_llm_reporting(monkeypatch)
    config = tmp_path / "custom.yml"
    config.write_text(
        "modules:\n  megatron_lm:\n    failure_bucketing:\n      assertions:\n"
        "        Output Mismatch:\n          'Different output:': Output differs\n"
    )
    monkeypatch.setenv("CERNO_CONFIG", str(config))
    assertion = {"excerpt": "AssertionError: Different output: 113 vs 314"}
    oom = {**assertion, "category": "CUDA OOM", "error_subtype": "torch.OutOfMemoryError"}
    _, report = _failure_reports(("a", "h100", assertion), ("b", "h100", oom))
    assert {b["category"]: b["tests"][0]["job_url"] for b in report["buckets"]} == {
        "Output Mismatch": "https://ci.example.com/-/jobs/1",
        "CUDA OOM": "https://ci.example.com/-/jobs/2",
    }

    # Partial bucketing must still prevent reconciliation from closing live issues.
    monkeypatch.setattr(linear_ci.summarizer, "_subcategorize", lambda _: (None, "formatter"))
    _, report = _failure_reports(("a", "h100", assertion), ("b", "h100", oom))
    assert report["bucketing_failed"] and not report["buckets"]


def test_allow_failure_without_report_is_not_counted_as_passed(monkeypatch):
    _mock_llm_reporting(monkeypatch)
    pipeline_jobs = [
        (
            "functional:run_dev_dgx_h100",
            101,
            [
                {
                    "config_name": "ambiguous",
                    "id": 4,
                    "status": "success",
                    "allow_failure": True,
                    "error_type": None,
                }
            ],
        )
    ]

    summaries, buckets = linear_ci.build_pipeline_reports(
        123,
        "nightly",
        pipeline_jobs,
        lambda _job_id: None,
        "https://ci.example.com/ADLR/megatron-lm",
    )

    stats = summaries["modules"][linear_ci.LINEAR_MODULE]
    assert stats["passed_tests"] == []
    assert stats["failed"] == 0
    assert buckets["buckets"] == []


def test_failed_job_without_report_still_creates_a_safe_bucket(monkeypatch):
    _mock_llm_reporting(monkeypatch)
    pipeline_jobs = [
        (
            "functional:run_dev_dgx_h100",
            101,
            [
                {
                    "config_name": "missing_report",
                    "id": 5,
                    "status": "failed",
                    "allow_failure": False,
                    "error_type": None,
                }
            ],
        )
    ]

    summaries, buckets = linear_ci.build_pipeline_reports(
        123,
        "nightly",
        pipeline_jobs,
        lambda _job_id: None,
        "https://ci.example.com/ADLR/megatron-lm",
    )

    assert summaries["modules"][linear_ci.LINEAR_MODULE]["failed"] == 1
    assert buckets["buckets"][0]["tests"][0]["name"] == "missing_report@dev-dgx-h100"
    assert "No structured error report" in buckets["buckets"][0]["rationale"]


def test_triage_config_selects_megatron_and_enables_write_actions():
    linear_status = pytest.importorskip("cerno.linear.linear_status")
    linear_write = pytest.importorskip("cerno.linear.linear_write")
    config = Path(".gitlab/cerno.yml")

    [(module, settings)] = linear_status.modules_for_regex("^megatron-lm$", config)
    assert module == linear_ci.LINEAR_MODULE
    assert settings["team_key"] == "MCORE"
    assert linear_status.project_name(settings) == "MCore CI Testing"
    assert settings["channel_id_env"] == "MCORE_SLACK_CHANNEL_ID"
    assert settings["reconcile_proposal"]
    assert linear_write.write_gates(config) == {
        linear_ci.LINEAR_MODULE: {"open": True, "modify": True, "close": True}
    }
    assert linear_write.issue_statuses(config) == {linear_ci.LINEAR_MODULE: "Need triage"}


def test_slack_followup_uses_upstream_detailed_and_execution_summaries():
    triage = yaml.safe_load(Path(".gitlab/stages/06.triage.yml").read_text())
    execution_summary, detailed_summary = triage["triage:slack_linear_followup"]["script"]
    script = f"{execution_summary}\n{detailed_summary}"

    assert "--pipeline-summary slack_notification.json" in execution_summary
    assert "--linear-plan linear_action_plan_post.json" in execution_summary
    assert "--slack-channel-id" in execution_summary
    assert "--module megatron_lm" in detailed_summary
    assert "--only-followup" in detailed_summary
    assert '--thread-ts "${THREAD_TIMESTAMP}"' in detailed_summary
    assert "--failure-buckets failure_buckets.json" in detailed_summary
    assert "--linear-report linear_status_report.json" in detailed_summary
    assert "--action-plan linear_action_plan_post.json" in detailed_summary
    assert "--slack-channel-id" not in detailed_summary
    assert 'if [[ -z "${THREAD_TIMESTAMP}" ]]' in script


@pytest.mark.parametrize("pipeline_context", ["mr", "nightly", "weekly", "release"])
def test_notification_delegates_to_cerno(monkeypatch, notify_module, pipeline_context):
    notify = notify_module
    project = Mock()
    pipeline_jobs = [("functional:run_dev_dgx_h100", 101, [{"status": "failed"}])]
    collector = Mock(return_value=pipeline_jobs)
    sender = Mock()

    monkeypatch.setattr(notify, "WEBHOOK_URL", "https://slack.invalid/webhook")
    monkeypatch.setattr(notify, "SLACK_BOT_TOKEN", "")
    monkeypatch.setattr(notify, "SLACK_CHANNEL_ID", "")
    monkeypatch.setattr(notify, "PROJECT_URL", "https://ci.example.com/ADLR/megatron-lm")
    monkeypatch.setattr(notify, "get_project", lambda: project)
    monkeypatch.setattr(notify, "get_pipeline_jobs", collector)
    monkeypatch.setattr(notify.notification, "send_slack_notification", sender)

    result = CliRunner().invoke(
        notify.main,
        [
            "--pipeline-id",
            "123",
            "--check-for",
            "functional-tests",
            "--pipeline-context",
            pipeline_context,
            "--pipeline-created-at",
            "2026-07-12T00:00:00Z",
        ],
    )

    assert result.exit_code == 0, result.output
    sender.assert_called_once_with(
        "megatron-lm",
        pipeline_context,
        pipeline_jobs,
        None,
        webhook_url="https://slack.invalid/webhook",
        slack_bot_token=None,
        slack_channel_id=None,
        config=notify.CERNO_CONFIG,
    )
    collector.assert_called_once_with(123, notify.JOB_PREFIXES["functional-tests"], project=project)


@pytest.mark.parametrize("has_failure", [False, True])
def test_smoke_notification_is_failure_only_and_aggregate(monkeypatch, notify_module, has_failure):
    notify = notify_module
    project = Mock()
    pipeline_jobs = [
        ("functional:smoke-h100", 101, [{"status": "success"}]),
        ("functional:smoke-gb200", 102, [{"status": "failed" if has_failure else "success"}]),
    ]
    collector = Mock(return_value=pipeline_jobs)
    sender = Mock()

    monkeypatch.setattr(notify, "WEBHOOK_URL", "https://slack.invalid/webhook")
    monkeypatch.setattr(notify, "SLACK_BOT_TOKEN", "")
    monkeypatch.setattr(notify, "SLACK_CHANNEL_ID", "")
    monkeypatch.setattr(notify, "get_project", lambda: project)
    monkeypatch.setattr(notify, "get_pipeline_jobs", collector)
    monkeypatch.setattr(notify.notification, "send_slack_notification", sender)

    result = CliRunner().invoke(
        notify.main,
        [
            "--pipeline-id",
            "123",
            "--check-for",
            "smoke-tests",
            "--pipeline-context",
            "smoke-nightly",
            "--pipeline-created-at",
            "2026-07-12T00:00:00Z",
        ],
    )

    assert result.exit_code == 0, result.output
    collector.assert_called_once_with(123, notify.JOB_PREFIXES["smoke-tests"], project=project)
    if has_failure:
        sender.assert_called_once()
        assert sender.call_args.args[2] == pipeline_jobs
    else:
        sender.assert_not_called()


def test_notification_records_bot_thread_context(monkeypatch, tmp_path, notify_module):
    notify = notify_module
    pipeline_jobs = [("functional:run_dev_dgx_h100", 101, [{"status": "failed"}])]
    sender = Mock(return_value="1712345678.000100")
    slack_output = tmp_path / "slack_notification.json"

    monkeypatch.setattr(notify, "WEBHOOK_URL", "")
    monkeypatch.setattr(notify, "SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setattr(notify, "SLACK_CHANNEL_ID", "C0123456789")
    monkeypatch.setattr(notify, "get_project", Mock())
    monkeypatch.setattr(notify, "get_pipeline_jobs", lambda *_args, **_kwargs: pipeline_jobs)
    monkeypatch.setattr(notify.notification, "send_slack_notification", sender)

    result = CliRunner().invoke(
        notify.main,
        [
            "--pipeline-id",
            "123",
            "--check-for",
            "functional-tests",
            "--pipeline-context",
            "mr",
            "--pipeline-created-at",
            "2026-07-12T00:00:00Z",
            "--slack-output",
            str(slack_output),
        ],
    )

    assert result.exit_code == 0, result.output
    sender.assert_called_once_with(
        "megatron-lm",
        "mr",
        pipeline_jobs,
        None,
        webhook_url=None,
        slack_bot_token="xoxb-test",
        slack_channel_id="C0123456789",
        config=notify.CERNO_CONFIG,
    )
    assert json.loads(slack_output.read_text()) == {
        "channel_id": "C0123456789",
        "thread_timestamp": "1712345678.000100",
    }


def test_notification_writes_linear_inputs_without_webhook(monkeypatch, tmp_path, notify_module):
    notify = notify_module
    project = Mock()
    pipeline_jobs = [("functional:run_dev_dgx_h100", 101, [])]
    collector = Mock(return_value=pipeline_jobs)
    writer = Mock()

    monkeypatch.setattr(notify, "WEBHOOK_URL", "")
    monkeypatch.setattr(notify, "SLACK_BOT_TOKEN", "")
    monkeypatch.setattr(notify, "SLACK_CHANNEL_ID", "")
    monkeypatch.setattr(notify, "get_project", lambda: project)
    monkeypatch.setattr(notify, "get_pipeline_jobs", collector)
    monkeypatch.setattr(notify.linear_ci, "write_pipeline_reports", writer)
    summaries = tmp_path / "pipeline_summaries.json"
    buckets = tmp_path / "failure_buckets.json"

    result = CliRunner().invoke(
        notify.main,
        [
            "--pipeline-id",
            "123",
            "--check-for",
            "functional-tests",
            "--pipeline-context",
            "nightly",
            "--pipeline-created-at",
            "2026-07-12T00:00:00Z",
            "--summary-output",
            str(summaries),
            "--failure-buckets-output",
            str(buckets),
        ],
    )

    assert result.exit_code == 0, result.output
    collector.assert_called_once_with(123, notify.JOB_PREFIXES["functional-tests"], project=project)
    writer.assert_called_once_with(
        123, "nightly", pipeline_jobs, project, notify.PROJECT_URL, summaries, buckets
    )
