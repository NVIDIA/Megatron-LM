# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exercise the scheduled sync without publishing refs or sending Slack messages."""

import io
import json
import subprocess
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from tests.test_utils.python_scripts import notify_branch_sync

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


@pytest.fixture
def transport(monkeypatch):
    """Record requests with synthetic credentials and no network access."""
    for key, value in {
        "CI_API_V4_URL": "https://gitlab.example/api/v4",
        "CI_PROJECT_ID": "1",
        "CI_COMMIT_BRANCH": "ci-sync-branches",
        "CI_PIPELINE_ID": "12",
        "CI_PIPELINE_URL": "https://gitlab.example/pipelines/12",
        "CI_JOB_NAME": "triage:sync_branches",
        "PAT": "read-token",
        "MCORE_SLACK_BOT_TOKEN": "slack-token",
        "MCORE_SYNC_ALERT_CHANNEL_ID": "C123",
    }.items():
        monkeypatch.setenv(key, value)
    mock = Mock()
    monkeypatch.setattr(notify_branch_sync, "urlopen", mock)
    return mock


def _response(data):
    return io.BytesIO(json.dumps(data).encode())


@pytest.mark.parametrize("previous", ["success", "failed", "skipped", None])
def test_repeat_failure(transport, previous):
    """Suppress repeats only after a successful notification job."""
    jobs = [{"name": "triage:sync_branches", "status": previous}] if previous else []
    transport.side_effect = [
        _response([{"id": 11, "status": "failed"}]),
        _response(jobs),
        _response({"ok": True}),
    ]
    notify_branch_sync.main()
    assert transport.call_count == (2 if previous == "success" else 3)


@pytest.mark.parametrize(
    "history", [[], [{"id": 11, "status": "success"}], TimeoutError(), IncompleteRead(b"")]
)
def test_first_failure_recovery_or_unavailable_history(transport, history):
    """A new outage or broken GitLab API must still result in a Slack request."""
    transport.side_effect = [
        history if isinstance(history, Exception) else _response(history),
        _response({"ok": True}),
    ]
    notify_branch_sync.main()
    lookup, alert = [call.args[0] for call in transport.call_args_list]
    assert lookup.get_header("Private-token") == "read-token"
    assert "ref=ci-sync-branches" in lookup.full_url
    assert "source=schedule" in lookup.full_url
    assert alert.full_url == "https://slack.com/api/chat.postMessage"
    assert alert.get_header("Authorization") == "Bearer slack-token"
    payload = json.loads(alert.data)
    assert payload["channel"] == "C123"
    assert "https://gitlab.example/pipelines/12" in payload["text"]
    assert b"read-token" not in alert.data and b"slack-token" not in alert.data


def test_slack_rejection_fails_job(transport):
    """Slack reports permission errors in the response even on HTTP 200."""
    transport.side_effect = [_response([]), _response({"ok": False, "error": "not_in_channel"})]
    with pytest.raises(RuntimeError, match="not_in_channel"):
        notify_branch_sync.main()
