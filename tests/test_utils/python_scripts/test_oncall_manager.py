# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
ONCALL_MANAGER_PATH = REPO_ROOT / ".github" / "scripts" / "oncall_manager.py"


class FakeResponse:
    def __init__(self, status_code, json_data=None, text="", links=None):
        self.status_code = status_code
        self._json_data = json_data
        self.text = text
        self.links = links or {}

    def json(self):
        return self._json_data

    def raise_for_status(self):
        assert self.status_code < 400, self.text


class FakeAssignmentRequests:
    def __init__(self, item_data, ready_event_id="ready-1", assigned=True):
        self.item_data = {
            "state": "open",
            "draft": False,
            "base": {"ref": "main"},
            "assignees": [],
            **item_data,
        }
        self.ready_event_id = ready_event_id
        self.assigned = assigned
        self.posts = []

    def get(self, url, headers=None, timeout=None):
        return FakeResponse(200, self.item_data)

    def post(self, url, headers=None, json=None, timeout=None):
        if url.endswith("/graphql"):
            pr = {
                "state": "OPEN",
                "isDraft": False,
                "baseRefName": "main",
                "timelineItems": {"nodes": [{"id": self.ready_event_id}]},
            }
            return FakeResponse(200, {"data": {"repository": {"pullRequest": pr}}})
        self.posts.append({"url": url, "headers": headers, "json": json})
        if url.endswith("/assignees"):
            assignees = self.item_data["assignees"][:]
            if self.assigned:
                assignees.extend({"login": login} for login in json["assignees"])
            return FakeResponse(201, {"assignees": assignees})
        return FakeResponse(201)


@pytest.fixture
def oncall_manager(monkeypatch):
    slack_module = types.ModuleType("slack_sdk")
    slack_module.WebClient = object

    slack_errors_module = types.ModuleType("slack_sdk.errors")
    slack_errors_module.SlackApiError = Exception
    requests_module = types.ModuleType("requests")

    monkeypatch.setitem(sys.modules, "requests", requests_module)
    monkeypatch.setitem(sys.modules, "slack_sdk", slack_module)
    monkeypatch.setitem(sys.modules, "slack_sdk.errors", slack_errors_module)
    monkeypatch.setenv("GITHUB_REPOSITORY", "NVIDIA/Megatron-LM")
    monkeypatch.setenv("GH_TOKEN", "token")
    monkeypatch.setenv("ASSIGNMENT_TOKEN", "assignment-token")
    monkeypatch.syspath_prepend(str(ONCALL_MANAGER_PATH.parent))

    spec = importlib.util.spec_from_file_location("oncall_manager", ONCALL_MANAGER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "get_issue_assignment_events", lambda url, headers: [])
    return module


@pytest.mark.parametrize(
    "pr_data",
    [
        {"draft": True},
        {"state": "closed"},
        {"base": {"ref": "dev"}},
        {
            "user": {"login": "maintainer"},
            "requested_reviewers": [{"login": "alice"}],
            "requested_teams": [],
        },
        {
            "user": {"login": "maintainer"},
            "requested_reviewers": [],
            "requested_teams": [{"slug": "mcore"}],
        },
    ],
)
def test_pr_skips_oncall_when_ineligible(oncall_manager, monkeypatch, pr_data):
    fake_requests = FakeAssignmentRequests(pr_data)
    monkeypatch.setattr(oncall_manager, "requests", fake_requests)

    oncall_manager.assign_item(123, pr_action="ready_for_review", ready_event_id="ready-1")

    assert fake_requests.posts == []


def test_ready_non_community_pr_requests_team_when_no_reviewers(oncall_manager, monkeypatch):
    fake_requests = FakeAssignmentRequests({})
    monkeypatch.setattr(oncall_manager, "requests", fake_requests)

    oncall_manager.assign_item(123, pr_action="ready_for_review", ready_event_id="ready-1")

    assert fake_requests.posts == [
        {
            "url": "https://api.github.com/repos/NVIDIA/Megatron-LM/pulls/123/requested_reviewers",
            "headers": {"Authorization": "token token", "Accept": "application/vnd.github.v3+json"},
            "json": {"team_reviewers": ["mcore-oncall"]},
        }
    ]


@pytest.mark.parametrize("pr_action", [None, "ready_for_review", "labeled"])
def test_community_request_adds_human_alongside_existing_assignees(
    oncall_manager, monkeypatch, pr_action
):
    fake_requests = FakeAssignmentRequests(
        {
            "labels": [{"name": "community-request"}],
            "assignees": [{"login": "existing-owner"}],
            "requested_reviewers": [{"login": "reviewer"}],
        }
    )
    monkeypatch.setattr(oncall_manager, "requests", fake_requests)
    monkeypatch.setattr(
        oncall_manager, "get_team_members", lambda org, team: {"svcnvidia-nemo-ci", "alice"}
    )

    oncall_manager.assign_item(123, pr_action=pr_action, ready_event_id="ready-1")

    assert len(fake_requests.posts) == 1
    assignment = fake_requests.posts[0]
    assert (
        assignment["url"] == "https://api.github.com/repos/NVIDIA/Megatron-LM/issues/123/assignees"
    )
    assert assignment["headers"]["Authorization"] == "Bearer assignment-token"
    assert assignment["json"] == {"assignees": ["alice"]}


@pytest.mark.parametrize("ready_id", [None, "stale-ready"])
def test_community_pr_requires_current_accepted_transition(oncall_manager, monkeypatch, ready_id):
    fake_requests = FakeAssignmentRequests({"labels": [{"name": "community-request"}]})
    monkeypatch.setattr(oncall_manager, "requests", fake_requests)
    monkeypatch.setattr(oncall_manager, "get_team_members", lambda org, team: {"alice"})

    oncall_manager.assign_item(123, pr_action="labeled", ready_event_id=ready_id)

    assert fake_requests.posts == []


@pytest.mark.parametrize(
    "item", [{}, {"state": "closed", "labels": [{"name": "community-request"}]}]
)
def test_issue_requires_live_open_state_and_label(oncall_manager, monkeypatch, item):
    fake_requests = FakeAssignmentRequests(item)
    monkeypatch.setattr(oncall_manager, "requests", fake_requests)

    oncall_manager.assign_item(123)

    assert fake_requests.posts == []


def test_rerun_does_not_reassign_after_rotation_or_handoff(oncall_manager, monkeypatch):
    fake_requests = FakeAssignmentRequests(
        {"labels": [{"name": "community-request"}], "assignees": [{"login": "new-owner"}]}
    )
    monkeypatch.setattr(oncall_manager, "requests", fake_requests)
    monkeypatch.setattr(
        oncall_manager,
        "get_issue_assignment_events",
        lambda url, headers: [{"event": "assigned", "assigner": {"login": "github-actions[bot]"}}],
    )

    oncall_manager.assign_item(123)

    assert fake_requests.posts == []


def test_get_active_oncall_retries_during_rotation(oncall_manager, monkeypatch):
    roster = iter([{"alice", "bob", "svcnvidia-nemo-ci"}, {"bob", "svcnvidia-nemo-ci"}])
    monkeypatch.setattr(oncall_manager, "get_team_members", lambda org, team: next(roster))
    monkeypatch.setattr(oncall_manager.time, "sleep", lambda delay: None)

    assert oncall_manager.get_active_oncall("NVIDIA") == "bob"


@pytest.mark.parametrize("members", [{"svcnvidia-nemo-ci"}, {"alice", "bob", "svcnvidia-nemo-ci"}])
def test_get_active_oncall_requires_unique_human(oncall_manager, monkeypatch, members):
    monkeypatch.setattr(oncall_manager, "get_team_members", lambda org, team: members)
    monkeypatch.setattr(oncall_manager.time, "sleep", lambda delay: None)

    with pytest.raises(RuntimeError, match="Expected one on-call engineer"):
        oncall_manager.get_active_oncall("NVIDIA")


def test_github_ignored_assignment_fails(oncall_manager, monkeypatch):
    fake_requests = FakeAssignmentRequests(
        {"labels": [{"name": "community-request"}]}, assigned=False
    )
    monkeypatch.setattr(oncall_manager, "requests", fake_requests)
    monkeypatch.setattr(oncall_manager, "get_team_members", lambda org, team: {"alice"})

    with pytest.raises(RuntimeError, match="GitHub did not assign alice"):
        oncall_manager.assign_item(123)


def test_assignment_provenance_uses_latest_event_for_the_live_owner(monkeypatch, oncall_manager):
    import github_issue_assignment

    issue_url = "https://api.github.com/repos/NVIDIA/Megatron-LM/issues/123"
    auto_assignment = {
        "event": "assigned",
        "assignee": {"id": 42},
        "assigner": {"login": "github-actions[bot]"},
        "actor": {"login": "alice"},
        "created_at": "2026-12-09T20:00:00Z",
        "id": 1000,
    }
    manual_assignment = {**auto_assignment, "assigner": {"login": "maintainer"}, "id": 1002}
    first_page = FakeResponse(
        200, [auto_assignment], links={"next": {"url": f"{issue_url}/events?page=2"}}
    )
    responses = {
        issue_url: FakeResponse(
            200, {"state": "open", "assignees": [{"id": 42, "login": "alice"}]}
        ),
        f"{issue_url}/events?per_page=100": first_page,
        f"{issue_url}/events?page=2": FakeResponse(200, []),
    }
    monkeypatch.setattr(
        github_issue_assignment,
        "requests",
        types.SimpleNamespace(get=lambda url, headers, timeout: responses[url]),
    )

    assert github_issue_assignment.get_assignment_snapshot(issue_url, {}) == "oncall:alice:1000"
    responses[f"{issue_url}/events?page=2"] = FakeResponse(200, [manual_assignment])
    assert github_issue_assignment.get_assignment_snapshot(issue_url, {}) == "blocked"


def test_get_headers_rejects_invalid_token(oncall_manager, monkeypatch, capsys):
    monkeypatch.setenv("GH_TOKEN", "not a token\nwith newline")

    with pytest.raises(SystemExit) as error:
        oncall_manager.get_headers()

    assert error.value.code == 1
    assert "GH_TOKEN or GITHUB_TOKEN is invalid" in capsys.readouterr().out


def test_get_rotation_order_uses_alphabetical_rotation_team(oncall_manager, monkeypatch):
    monkeypatch.setattr(
        oncall_manager,
        "get_team_members",
        lambda org, team_slug: {"charlie", "Alice", "bob", "svcnvidia-nemo-ci"},
    )

    assert oncall_manager.get_rotation_order("NVIDIA") == ["Alice", "bob", "charlie"]


def test_ensure_schedule_filled_uses_rotation_team_order(oncall_manager, monkeypatch):
    schedule = [{"user": "bob", "date": "2026-01-07"}]
    rotation_order = ["Alice", "bob", "charlie"]
    monkeypatch.setattr(oncall_manager, "TARGET_WEEKS", 5)
    monkeypatch.setattr(
        oncall_manager,
        "get_team_members",
        lambda *_args, **_kwargs: pytest.fail("team members should not determine oncall order"),
    )

    oncall_manager.ensure_schedule_filled(schedule, rotation_order)

    assert [entry["user"] for entry in schedule] == ["bob", "charlie", "Alice", "bob", "charlie"]
    assert [entry["date"] for entry in schedule[-4:]] == [
        "2026-01-14",
        "2026-01-21",
        "2026-01-28",
        "2026-02-04",
    ]


def test_validate_schedule_users_in_rotation_team_accepts_all_users(
    oncall_manager, monkeypatch, capsys
):
    schedule = [
        {"user": "charlie", "date": "2026-01-07"},
        {"user": "alice", "date": "2026-01-14"},
        {"user": "bob", "date": "2026-01-21"},
        {"user": "alice", "date": "2026-01-28"},
    ]
    monkeypatch.setattr(
        oncall_manager,
        "get_team_members",
        lambda org, team_slug: {"alice", "bob", "charlie", "dana"},
    )

    rotation_order = ["alice", "bob", "charlie", "dana"]

    oncall_manager.validate_schedule_users_in_rotation_team(schedule, rotation_order)

    assert "Validated 3 scheduled user(s) in mcore-oncall-rotation" in capsys.readouterr().out


def test_validate_schedule_users_in_rotation_team_rejects_missing_user(
    oncall_manager, monkeypatch, capsys
):
    schedule = [{"user": "charlie", "date": "2026-01-07"}, {"user": "alice", "date": "2026-01-14"}]
    with pytest.raises(SystemExit) as error:
        oncall_manager.validate_schedule_users_in_rotation_team(schedule, ["alice"])

    assert error.value.code == 1
    assert "charlie" in capsys.readouterr().out


def test_rotate_schedule_keeps_popped_user_in_rotation_order(oncall_manager, monkeypatch):
    schedule = [
        {"user": "charlie", "date": "2026-01-07"},
        {"user": "alice", "date": "2026-01-14"},
        {"user": "bob", "date": "2026-01-21"},
    ]
    saved_schedule = []
    real_datetime = oncall_manager.datetime

    class FakeDateTime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return real_datetime(2026, 1, 14, tzinfo=tz)

    monkeypatch.setattr(oncall_manager, "TARGET_WEEKS", 3)
    monkeypatch.setattr(oncall_manager, "datetime", FakeDateTime)
    monkeypatch.setattr(
        oncall_manager, "load_schedule", lambda: [entry.copy() for entry in schedule]
    )
    monkeypatch.setattr(
        oncall_manager, "save_schedule", lambda new_schedule: saved_schedule.extend(new_schedule)
    )
    monkeypatch.setattr(
        oncall_manager, "get_team_members", lambda org, team_slug: {"alice", "bob", "charlie"}
    )
    monkeypatch.setattr(oncall_manager, "update_active_oncall_team", lambda *_args, **_kwargs: None)

    oncall_manager.rotate_schedule("NVIDIA")

    assert [entry["user"] for entry in saved_schedule] == ["alice", "bob", "charlie"]
    assert saved_schedule[-1]["date"] == "2026-01-28"
