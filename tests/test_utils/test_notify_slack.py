# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Test Slack delivery and optional GitLab failure deduplication without network access."""

import io
import json
from http.client import IncompleteRead
from unittest.mock import Mock

import pytest

from tests.test_utils.python_scripts import notify_slack

MESSAGE = "Build finished!\n<https://example.com/results|View results>"
ARGS = ["--channel", "C456", "--message", MESSAGE]
SCHEDULED_ARGS = ARGS + ["--deduplicate-scheduled-failures"]


@pytest.fixture
def transport(monkeypatch):
    """Record requests with synthetic credentials and no network access."""
    for key, value in {
        "CI_API_V4_URL": "https://gitlab.example/api/v4",
        "CI_PROJECT_ID": "1",
        "CI_COMMIT_BRANCH": "nightly",
        "CI_PIPELINE_ID": "12",
        "CI_JOB_NAME": "notify:nightly",
        "PAT": "read-token",
        "MCORE_SLACK_BOT_TOKEN": "slack-token",
    }.items():
        monkeypatch.setenv(key, value)
    mock = Mock()
    monkeypatch.setattr(notify_slack, "urlopen", mock)
    return mock


def _response(data):
    return io.BytesIO(json.dumps(data).encode())


@pytest.mark.parametrize("previous", ["success", "failed", "skipped", None])
def test_repeat_failure(transport, previous):
    """Suppress repeats only after a successful notification job."""
    jobs = [{"name": "notify:nightly", "status": previous}] if previous else []
    transport.side_effect = [
        _response([{"id": 11, "status": "failed"}]),
        _response(jobs),
        _response({"ok": True}),
    ]
    notify_slack.main(SCHEDULED_ARGS)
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
    notify_slack.main(SCHEDULED_ARGS)
    lookup, alert = [call.args[0] for call in transport.call_args_list]
    assert lookup.get_header("Private-token") == "read-token"
    assert "ref=nightly" in lookup.full_url
    assert "source=schedule" in lookup.full_url
    assert alert.full_url == "https://slack.com/api/chat.postMessage"
    assert alert.get_header("Authorization") == "Bearer slack-token"
    payload = json.loads(alert.data)
    assert payload["channel"] == "C456"
    assert payload["text"] == MESSAGE
    assert b"read-token" not in alert.data and b"slack-token" not in alert.data


def test_slack_rejection_fails_job(transport):
    """Slack reports permission errors in the response even on HTTP 200."""
    transport.return_value = _response({"ok": False, "error": "not_in_channel"})
    with pytest.raises(RuntimeError, match="not_in_channel"):
        notify_slack.main(ARGS)


def test_plain_message_without_gitlab(monkeypatch):
    """Normal messages need only the bot token and the two CLI arguments."""
    monkeypatch.setenv("ALERTMANAGER_TOKEN", "fallback-token")
    monkeypatch.delenv("MCORE_SLACK_BOT_TOKEN", raising=False)
    mock = Mock(return_value=_response({"ok": True}))
    monkeypatch.setattr(notify_slack, "urlopen", mock)
    notify_slack.main(ARGS)
    mock.assert_called_once()
    request = mock.call_args.args[0]
    assert request.full_url == "https://slack.com/api/chat.postMessage"
    assert request.get_header("Authorization") == "Bearer fallback-token"
    assert json.loads(request.data) == {"channel": "C456", "text": MESSAGE, "unfurl_links": False}


@pytest.mark.parametrize(
    "args", [[], ["--channel", "C1"], ["--message", "hi"], ["--channel", " ", "--message", "hi"]]
)
def test_invalid_arguments_do_not_send(transport, args):
    with pytest.raises(SystemExit) as exc:
        notify_slack.main(args)
    assert exc.value.code == 2
    transport.assert_not_called()
