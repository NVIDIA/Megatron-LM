# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Identify assignments made by the community on-call workflow."""

import requests

AUTOMATION_LOGIN = "github-actions[bot]"


def get_issue_assignment_events(issue_url, headers):
    """Yield assignment changes from every page of the issue events API."""
    url = f"{issue_url}/events?per_page=100"
    while url:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        for event in response.json():
            if event["event"] in {"assigned", "unassigned"}:
                yield event
        url = response.links.get("next", {}).get("url")


def get_latest_assignment_event(issue_url, user_id, headers):
    return max(
        (
            event
            for event in get_issue_assignment_events(issue_url, headers)
            if (event.get("assignee") or {}).get("id") == user_id
        ),
        key=lambda event: (event["created_at"], event["id"]),
        default=None,
    )


def is_automatic_assignment(event):
    # This workflow uses the Actions token to assign. Claude and maintainer writes
    # have separate identities. The event actor can be the assignee, so use assigner.
    return bool(
        event
        and event["event"] == "assigned"
        and (event.get("assigner") or {}).get("login") == AUTOMATION_LOGIN
    )


def get_assignment_snapshot(issue_url, headers):
    """Return the current ownership that an authorized Claude command can act on."""
    response = requests.get(issue_url, headers=headers, timeout=30)
    response.raise_for_status()
    issue = response.json()
    if "pull_request" in issue:
        return "blocked"

    assignees = issue["assignees"]
    if not assignees:
        return "unassigned"
    if len(assignees) != 1 or issue["state"] != "open":
        return "blocked"

    assignee = assignees[0]
    event = get_latest_assignment_event(issue_url, assignee["id"], headers)
    if is_automatic_assignment(event):
        return f'oncall:{assignee["login"]}:{event["id"]}'
    return "blocked"
