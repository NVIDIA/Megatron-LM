# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exercise the scheduled sync without publishing refs or sending Slack messages."""

import subprocess
from pathlib import Path

import pytest
import yaml

PUBLISH = Path(__file__).resolve().parents[2] / ".gitlab/stages/05.publish.yml"


@pytest.mark.parametrize("failure", ["", "ls-remote", "fetch", "checkout", "push"])
def test_sync_job(failure, tmp_path):
    """Continue after a partial sync while making failures eligible for retries."""
    config = yaml.safe_load(PUBLISH.read_text())
    sync = config["publish:sync_branches"]
    alert = config["triage:sync_branches"]
    assert sync["retry"]["max"] == 2
    assert alert["rules"] == [{"if": sync["rules"][0]["if"], "when": "on_failure"}]
    assert alert["needs"] == [{"job": "publish:sync_branches", "artifacts": False}]

    # Stub git for the whole script, including the remote setup and forced pushes.
    stub = """
    git() {
        if [[ "$1" == "$FAIL" && "$*" != *dev* && "$*" != *core_r1* ]]; then
            return 1
        fi
        case "$1" in
            ls-remote) printf 'abc\\trefs/heads/core_r1\\n' ;;
            push) echo "$4" >> pushed ;;
        esac
    }
    """
    result = subprocess.run(
        ["bash", "-c", stub + "\n".join(sync["script"])], cwd=tmp_path, env={"FAIL": failure}
    )
    assert (result.returncode != 0) == bool(failure)
    pushed = tmp_path / "pushed"
    if failure == "push":
        assert not pushed.exists()
        return
    expected = ["HEAD:refs/heads/dev"]
    if failure not in ("fetch", "checkout"):
        expected.insert(0, "HEAD:refs/heads/main")
    if failure != "ls-remote":
        expected.append("HEAD:refs/heads/core_r1")
    assert pushed.read_text().splitlines() == expected


def test_sync_alert_command():
    """Check the arguments after YAML folding, shell expansion and quoting."""
    command = yaml.safe_load(PUBLISH.read_text())["triage:sync_branches"]["script"][0]
    output = subprocess.check_output(
        ["bash", "-c", 'python() { printf "%s\\n" "$@"; }\n' + command],
        env={
            "MCORE_SYNC_ALERT_CHANNEL_ID": "C123",
            "CI_PIPELINE_URL": "https://gitlab.example/pipelines/12",
        },
        text=True,
    )
    script, channel_flag, channel, message_flag, message, dedup_flag = output.splitlines()
    assert script == "tests/test_utils/python_scripts/notify_slack.py"
    assert (channel_flag, channel) == ("--channel", "C123")
    assert message_flag == "--message"
    assert "GitHub to GitLab sync failed" in message
    assert "<https://gitlab.example/pipelines/12|Check the sync pipeline>" in message
    assert dedup_flag == "--deduplicate-scheduled-failures"
