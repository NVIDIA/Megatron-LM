# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pathlib
from typing import Optional

import click
import yaml

from tests.test_utils.python_scripts import recipe_parser

BASE_PATH = pathlib.Path(__file__).parent.resolve()
TRIAGE_LOG_PATH = "jet_workload.log"
TRIAGE_REPORT_PATH = "error_report.json"

# Models whose functional tests are no longer qualified on this branch. Their recipes,
# including the release and weekly ones imported from the internal recipes repository,
# are skipped when a run selects all test cases. Naming a test case still runs it.
RETIRED_MODELS = frozenset({"bert", "t5"})


def drop_retired_models(workloads: list, test_cases: str) -> list:
    """Remove retired-model workloads from a run that selects all test cases."""
    if test_cases != "all":
        return workloads
    return [workload for workload in workloads if workload["spec"]["model"] not in RETIRED_MODELS]


def build_test_script(command: str) -> str:
    """Wrap a workload command with non-blocking error extraction."""
    return "\n".join(
        [
            "set +e",
            "set -o pipefail",
            f"{command} 2>&1 | tee {TRIAGE_LOG_PATH}",
            'exit_code=${PIPESTATUS[0]}',
            "set -e",
            (
                f"extract-errors {TRIAGE_LOG_PATH} --output {TRIAGE_REPORT_PATH} "
                '--exit-code "$exit_code" || true'
            ),
            'exit "$exit_code"',
        ]
    )


@click.command()
@click.option("--scope", required=True, type=str, help="Test scope")
@click.option("--environment", required=True, type=str, help="LTS or dev features")
@click.option("--n-repeat", required=False, default=1, type=int)
@click.option("--time-limit", required=False, default=1, type=int)
@click.option(
    "--test-cases", required=True, type=str, help="Comma-separated list of test_cases, or 'all'"
)
@click.option("--platform", required=True, type=str, help="Platform to select")
@click.option("--cluster", required=True, type=str, help="Cluster to run on")
@click.option("--partition", required=False, type=str, help="Slurm partition to use", default=None)
@click.option("--output-path", required=True, type=str, help="Path to write GitLab job to")
@click.option("--container-image", required=True, type=str, help="LTS Container image to use")
@click.option("--container-tag", required=True, type=str, help="Container tag to use")
@click.option(
    "--dependent-job",
    required=True,
    type=str,
    help="Name of job that created the downstream pipeline",
)
@click.option("--record-checkpoints", required=False, type=str, help="Values are 'true' or 'false'")
@click.option("--slurm-account", required=True, type=str, help="Slurm account to use")
@click.option("--tag", required=False, type=str, help="Tag (only relevant for unit tests)")
@click.option(
    "--run-name", required=False, type=str, help="Run name (only relevant for release tests)"
)
@click.option(
    "--wandb-experiment",
    required=False,
    type=str,
    help="Wandb experiment (only relevant for release tests)",
)
@click.option(
    "--enable-lightweight-mode",
    is_flag=True,
    show_default=True,
    required=False,
    type=bool,
    default=False,
    help="Run 2-step smoke tests instead of full training",
)
@click.option(
    "--enable-warmup/--no-enable-warmup",
    required=False,
    is_flag=True,
    default=True,
    type=bool,
    help="Run one job as dependency to others as to warm up cache",
)
@click.option(
    "--cadence",
    required=False,
    type=str,
    default=None,
    help=(
        "Trigger cadence to filter tests by (pr|nightly|mergegroup). "
        "Empty/unset disables the cadence filter."
    ),
)
@click.option(
    "--enable-error-extraction/--no-enable-error-extraction",
    default=False,
    help="Extract a structured error report from GitLab child-job output.",
)
def main(
    scope: str,
    environment: str,
    n_repeat: int,
    time_limit: int,
    test_cases: str,
    platform: Optional[str],
    cluster: Optional[str],
    partition: Optional[str],
    output_path: str,
    container_image: str,
    container_tag: str,
    dependent_job: str,
    record_checkpoints: str,
    slurm_account: str,
    tag: Optional[str] = None,
    run_name: Optional[str] = None,
    wandb_experiment: Optional[str] = None,
    enable_lightweight_mode: bool = False,
    enable_warmup: Optional[bool] = None,
    cadence: Optional[str] = None,
    enable_error_extraction: bool = False,
) -> None:
    # Treat empty string as "no cadence filter" so callers can wire shell
    # variables in directly without conditional flag emission.
    cadence_arg = cadence or None
    job_timeout = "24 hours" if platform == "dgx_gb300" else "7 days"

    list_of_test_cases = [
        test_case
        for test_case in recipe_parser.load_workloads(
            scope=scope,
            container_tag=container_tag,
            environment=environment,
            test_cases=test_cases,
            platform=platform,
            tag=tag,
            cadence=cadence_arg,
            time_limit=time_limit,
        )
        if test_case.type != "build"
    ]
    list_of_test_cases = drop_retired_models(list_of_test_cases, test_cases)

    tags = [
        "arch/amd64",
        "env/prod",
        "origin/jet-fleet",
        "owner/jet-core",
        "purpose/jet-client",
        "team/megatron",
    ]

    if not list_of_test_cases:
        gitlab_pipeline = {
            "stages": ["empty-pipeline-placeholder"],
            "workflow": {
                "rules": [
                    {"if": '$CI_PIPELINE_SOURCE == "parent_pipeline" || $CI_MERGE_REQUEST_ID'},
                    {"when": "never"},
                ]
            },
            "default": {"interruptible": True},
            "empty-pipeline-placeholder-job": {
                "stage": "empty-pipeline-placeholder",
                "image": f"{container_image}:{container_tag}",
                "tags": tags,
                "timeout": job_timeout,
                "needs": [{"pipeline": '$PARENT_PIPELINE_ID', "job": dependent_job}],
                "script": ["sleep 1"],
                "artifacts": {"paths": ["results/"], "when": "always"},
                "retry": {
                    "max": 2,
                    "when": [
                        "unknown_failure",
                        "stuck_or_timeout_failure",
                        "runner_system_failure",
                    ],
                },
            },
        }

    else:
        list_of_test_cases = sorted(list_of_test_cases, key=lambda x: x["spec"]["model"])

        gitlab_pipeline = {
            "stages": sorted(
                list(set([test_case["spec"]["model"] for test_case in list_of_test_cases]))
            ),
            "workflow": {
                "rules": [
                    {
                        "if": '($CI_PIPELINE_SOURCE == "parent_pipeline" || $CI_MERGE_REQUEST_ID) && $CI_COMMIT_BRANCH == "main"',
                        "auto_cancel": {"on_new_commit": "interruptible"},
                    },
                    {"if": '$CI_PIPELINE_SOURCE == "parent_pipeline" || $CI_MERGE_REQUEST_ID'},
                    {"when": "never"},
                ],
                "auto_cancel": {"on_new_commit": "interruptible"},
            },
            "default": {
                "interruptible": True,
                "retry": {"max": 2, "when": "runner_system_failure"},
            },
        }

        warmup_job = ""

        for test_idx, test_case in enumerate(list_of_test_cases):
            job_tags = list(tags)
            # JHB has no cluster-tagged submission runner; JET selects its GPU runner.
            if cluster != "dgxgb300_oci-jhb":
                job_tags.append(f"cluster/{recipe_parser.resolve_cluster_config(cluster)}")

            script = [
                "export PYTHONPATH=$(pwd); "
                "python tests/test_utils/python_scripts/launch_jet_workload.py",
                f"--model {test_case['spec']['model']}",
                f"--environment {test_case['spec']['environment']}",
                f"--n-repeat {n_repeat}",
                f"--time-limit {test_case['spec'].get('time_limit', time_limit)}",
                f"--scope {scope}",
                f"--test-case '{test_case['spec']['test_case']}'",
                f"--container-tag {container_tag}",
                f"--cluster {cluster}",
                f"--platform {platform}",
                f"--record-checkpoints {record_checkpoints}",
                f"--account {slurm_account}",
            ]

            if partition is not None:
                script.append(f"--partition {partition}")

            if tag is not None:
                script.append(f"--tag {tag}")

            if enable_lightweight_mode is True:
                script.append("--enable-lightweight-mode")

            if run_name is not None and wandb_experiment is not None:
                script.append(f"--run-name {run_name}")
                script.append(
                    f"--wandb-experiment {wandb_experiment}-{test_case['spec']['model']}-{test_case['spec']['test_case']}"
                )

            needs = [{"pipeline": '$PARENT_PIPELINE_ID', "job": dependent_job}]

            if enable_warmup:
                if test_idx == 0:
                    warmup_job = test_case['spec']['test_case']
                elif warmup_job != "":
                    needs.append({"job": warmup_job})

            test_script = " ".join(script)
            artifact_paths = ["results/"]
            if enable_error_extraction:
                test_script = build_test_script(test_script)
                artifact_paths.extend([TRIAGE_LOG_PATH, TRIAGE_REPORT_PATH])

            gitlab_pipeline[test_case['spec']['test_case']] = {
                "stage": f"{test_case['spec']['model']}",
                "image": f"{container_image}:{container_tag}",
                "tags": job_tags,
                "timeout": job_timeout,
                "needs": needs,
                "script": [test_script],
                "artifacts": {"paths": artifact_paths, "when": "always"},
                "allow_failure": test_case["spec"].get("allow_failure", False)
                or test_case["spec"]["model"] == "gpt-nemo",
                "retry": {
                    "max": 2,
                    "when": [
                        "unknown_failure",
                        "stuck_or_timeout_failure",
                        "runner_system_failure",
                    ],
                },
            }

    with open(output_path, 'w') as outfile:
        yaml.dump(gitlab_pipeline, outfile, default_flow_style=False)


if __name__ == "__main__":
    main()
