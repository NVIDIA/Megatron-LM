{/*
   Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Oncall Overview

The oncall's primary responsibility is:

1. Helping community contributors and users
2. Helping the CI team resolve regressions from nightly or weekly runs

## Community Issues

**Goal: triage, assign, and ensure assignees respond in a timely manner.**

Automation adds the active on-call engineer as an assignee when an open issue
receives the `community-request` label. Existing assignees stay assigned.

Check for new requests 3–4 times per working day. Also check for issues that
have exceeded the maintainer response SLA. [Community requests](https://github.com/NVIDIA/Megatron-LM/issues?q=is%3Aissue%20state%3Aopen%20label%3Acommunity-request) · [Waiting on maintainers](https://github.com/NVIDIA/Megatron-LM/issues?q=is%3Aissue%20state%3Aopen%20label%3Awaiting-on-maintainers%20sort%3Aupdated-desc)

Maintainers can use `/claude assign` on an unassigned issue or hand off an issue
whose sole assignee was added by the on-call automation. The command sends the
new owner a Slack DM with context.

- Comment `/claude assign @gh-username` to choose the new owner.
- Comment `/claude assign` to have Claude identify the new owner.

## PR Responsibilities

**Goal: maintain our high-quality bar, launch CI, get approvals, and merge PRs.**

For PRs targeting `main`, automation adds the active on-call engineer as an assignee
once the PR has the `community-request` label and passes the **Ready for review** gate.

### PR Checklist

- Should the PR remain a single PR?
  - Each PR should have at most 1 expert reviewer, although there will be some outlier cases
- Does this PR have proper testing coverage?
  - If new logic is added, is the new logic tested?
- Should the PR add documentation for any new features?
- Does the PR conform to our style guidelines?
  - Code structure
  - Cleanliness
  - Comments
  - File structure

### Launch CI

Community contributors are unable to launch CI. If there is a basic merge conflict or lint errror, 
it is acceptable to fix it and re-launch CI (to reduce iteration time).

### Approvals and Merging

You may have to reach out to reviewers to help get approvals. Once the PR is fully-approved, 
please merge the PR! Community contributors are unable to do so.

## CI Regressions

**Goal: resolve nightly and weekly CI errors.**

Nightly and weekly CI tests do occasionally fail, typically due to a large divergence in loss, 
iteration time, or memory usage. Even improvements will cause CI to fail!

### Steps

1. Monitor CI Slack channel (#megatron-core-pipeline-alerts-main)
2. Work with CI to find root cause
3. Resolve
  - If it's a low-hanging fruit, try to fix immediately
  - If it's a severe blocker, revert and inform author
  - If not, we reach out to the author

### Tips

- Leverage the CI Dashboard
  - Find link in #megatron-core-pipeline-alerts-main channel description
  - You will need to join the `nemo-fw-eng` DL
- Setup the GitLab MCP server with Codex

### GitLab non-test failure alerts

Scheduled root pipelines run `health:non_test_failures` in `.post`, even after
earlier failures. It reports failed jobs in every stage except `test`,
`integration_tests`, and `functional_tests`. Build jobs named `test:*` are included
because selection uses their stage. Failed non-test trigger jobs are included;
test child pipelines are not traversed.

The observer uses the latest job attempts, including `allow_failure` jobs.
Successful retries, absent stages, skipped, canceled, and unstarted manual jobs
do not alert. Cerno consolidates failures into one Slack message with pipeline
and job links, sent to channel `C074W9J7S0N` with group `S06GU680R3N` mentioned.
Routing is configured in [`.gitlab/cerno-health.yml`](../../.gitlab/cerno-health.yml),
independently of test summaries and Linear reconciliation. No DMs are enabled.

The job installs pinned Cerno in an independent Python image. It has no `needs`
or artifact dependencies, so it can run when the pipeline's utility image fails
to build. `PAT` authenticates the Cerno install, `PROJECT_ACCESS_TOKEN_MCORE`
provides read access to pipeline metadata, and `ALERTMANAGER_TOKEN` must have
access to the Slack channel. Secret values remain in CI variables.

Inspect the job's `pipeline_health.json` artifact for failures and delivery
receipts. API and delivery errors produce a nonzero observer exit; the observer
has `allow_failure: true` and does not change the pipeline gate. A completely
canceled or stuck pipeline, or an observer that cannot start, needs an external
watchdog. Retrying the observer sends another snapshot of current failures.

To preview a pipeline without sending Slack messages, use the same Cerno revision
as [the observer](../../.gitlab/stages/07.health.yml) and set `RO_API_TOKEN` to a
read-capable GitLab token:

```bash
python tests/test_utils/python_scripts/notify_ci_failures.py \
  --pipeline-id <pipeline-id> --config .gitlab/cerno-health.yml --dry-run
```
