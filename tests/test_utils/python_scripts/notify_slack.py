# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Send a message to a Slack channel using MCORE_SLACK_BOT_TOKEN or ALERTMANAGER_TOKEN."""

import argparse
import json
import os
from http.client import HTTPException
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def _gitlab(path: str) -> list[dict]:
    url = f"{os.environ['CI_API_V4_URL']}/projects/{os.environ['CI_PROJECT_ID']}/{path}"
    request = Request(url, headers={"PRIVATE-TOKEN": os.environ["PAT"]})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def _already_reported() -> bool:
    """A successful alert job carries the notification forward until the schedule succeeds."""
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


def send_message(channel: str, message: str) -> None:
    """Post a message using the configured Slack bot."""
    token = os.environ.get("MCORE_SLACK_BOT_TOKEN") or os.environ.get("ALERTMANAGER_TOKEN")
    if not token:
        raise RuntimeError("Set MCORE_SLACK_BOT_TOKEN or ALERTMANAGER_TOKEN")
    payload = {"channel": channel, "text": message, "unfurl_links": False}
    request = Request(
        "https://slack.com/api/chat.postMessage",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=15) as response:
        result = json.load(response)
    if not result.get("ok"):
        raise RuntimeError(f"Slack rejected the message ({result.get('error')})")


def main(argv: list[str] | None = None) -> None:
    """Parse command-line arguments and send the requested notification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", required=True, help="Slack channel ID")
    parser.add_argument("--message", required=True, help="Message text, including Slack formatting")
    parser.add_argument(
        "--deduplicate-scheduled-failures",
        action="store_true",
        help="Suppress repeated failures of the same scheduled GitLab job until recovery.",
    )
    args = parser.parse_args(argv)
    if not args.channel.strip() or not args.message.strip():
        parser.error("--channel and --message must both be nonempty")

    if args.deduplicate_scheduled_failures:
        try:
            if _already_reported():
                print("The current failure was already reported.")
                return
        except (OSError, HTTPException, ValueError, KeyError) as error:
            print(
                f"Cannot check previous notifications ({type(error).__name__}). Sending an alert."
            )

    send_message(args.channel, args.message)


if __name__ == "__main__":
    main()
