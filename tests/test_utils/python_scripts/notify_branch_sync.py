# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Alert Slack when a scheduled GitHub-to-GitLab branch sync fails."""

import json
import os
from http.client import HTTPException
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def _gitlab(path: str) -> list[dict]:
    # The credential used to push the mirror may itself have expired.
    url = f"{os.environ['CI_API_V4_URL']}/projects/{os.environ['CI_PROJECT_ID']}/{path}"
    request = Request(url, headers={"PRIVATE-TOKEN": os.environ["PAT"]})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def _already_reported() -> bool:
    """A successful alert job carries the notification forward until a sync succeeds."""
    params = urlencode(
        {"ref": os.environ["CI_COMMIT_BRANCH"], "source": "schedule", "scope": "finished"}
    )
    current = int(os.environ["CI_PIPELINE_ID"])
    for pipeline in _gitlab(f"pipelines?{params}"):
        if pipeline["id"] >= current:
            continue
        if pipeline["status"] != "failed":
            return False
        jobs = _gitlab(f"pipelines/{pipeline['id']}/jobs")
        return any(
            job["name"] == os.environ["CI_JOB_NAME"] and job["status"] == "success" for job in jobs
        )
    return False


def main() -> None:
    """Retry undelivered alerts on the next failure, even if GitLab history is unavailable."""
    try:
        if _already_reported():
            print("The current branch sync failure was already reported.")
            return
    except (OSError, HTTPException, ValueError, KeyError) as error:
        print(f"Cannot check previous notifications ({type(error).__name__}). Sending an alert.")

    token = os.environ.get("MCORE_SLACK_BOT_TOKEN") or os.environ["ALERTMANAGER_TOKEN"]
    payload = {
        "channel": os.environ["MCORE_SYNC_ALERT_CHANNEL_ID"],
        "text": (
            ":warning: Megatron-LM GitHub to GitLab sync failed after retries. "
            "GitLab branches may be stale. "
            f"<{os.environ['CI_PIPELINE_URL']}|Check the sync pipeline> and verify the "
            "GitLab push token if authentication failed."
        ),
        "unfurl_links": False,
    }
    request = Request(
        "https://slack.com/api/chat.postMessage",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=15) as response:
        result = json.load(response)
    if not result.get("ok"):
        raise RuntimeError(f"Slack rejected the branch sync alert ({result.get('error')})")


if __name__ == "__main__":
    main()
