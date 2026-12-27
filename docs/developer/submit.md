[license]: <> "
   Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
"

# How to Submit a PR

All PRs start as **draft**. If you open a non-draft PR, it will be automatically converted to 
draft.

## Run CI and Autobot reviews

CI does not run on your fork. It runs on `pull-request/<number>`, a copy of your PR's head
that copy-pr-bot keeps in this repository. You control it with two PR comments. Each takes the
PR's current head commit, as a full SHA or a commit URL:

| Comment | What it does |
| --- | --- |
| `/ci <sha>` | Starts CI on `<sha>`. |
| `/review <sha>` | Autobot reviews `<sha>`. `/review-approve <sha>` also asks for an approval verdict (see Step 1). |

Post each command on one line, as its own top-level PR comment:

```text
/ci 0123456789abcdef0123456789abcdef01234567
```

```text
/review-approve 0123456789abcdef0123456789abcdef01234567
```

- Both commands copy the head to `pull-request/<number>` first when it isn't there yet. You
  never need `/ok to test`: Autobot posts it for you and hides it once the copy is done.
- Without `/ci <sha>`, the costly jobs don't run, even when copy-pr-bot copies a ready PR on
  its own. Its run waits at `cicd-wait-for-ci-command` until someone posts `/ci <sha>`.
- Every new commit needs a new `/ci <sha>`. Re-running a workflow needs no new comment while
  that commit is still the PR head.
- Both commands need write access to the repository and membership in `NVIDIA/mcore-engineers`.
  Otherwise, ask a maintainer to post `/ci <sha>` for you.
- `/ci help` and `/review help` list all options.

## Step 1: Mark PR as "Ready for Review"

1. If you're outside `mcore-engineers`, your PR is automatically exempt from Autobot approval.
   Click **Ready for review** when you want engineering feedback.
2. If you're a team member, work on your draft and request Autobot approval in a PR comment.
   Use `/review-approve <sha>` for a findings-only follow-up or `/review-approve <sha> reset=true`
   for a full review. Drafts aren't copied to `pull-request/<number>` automatically, so pass the
   head SHA and Autobot copies it first.
   Address the findings and request another review. Once Autobot approves the current commit,
   click **Ready for review**. To use the exemption, apply the `skip-bot-approval` label before clicking.
   Without approval or the label, automation will return a member's PR to draft.
3. On a successful transition, the review groups for your changed files will review the PR.

:warning: Only mark as ready once all merge-conflicts are resolved and the CI is passing.
Final Review might get declined if these requirements are not fulfilled.

## Step 2: Final Review (`megatron/core` only)

For PRs that change `megatron/core`, once all expert reviewers have approved, the `Final Review` 
label is applied **automatically** and final reviewers are expected to review. This is intended to 
be a more lightweight review to ensure the repository's standard is upheld.

For PRs outside `megatron/core`, this step is skipped.

## Step 3: Approved

Once all required reviewers have approved, the `Approved` label is applied **automatically**. The 
PR is now ready to merge.

## Step 4: Merge

Any member of [mcore-engineers](https://github.com/orgs/NVIDIA/teams/mcore-engineers) will be able 
to merge your PR.

## FAQ

### Why is my CI run waiting at `cicd-wait-for-ci-command`?

The run is waiting for `/ci <sha>`. Post it with the commit the run tests. If the PR has
newer commits, post it with the current head instead; that starts a run on the new commit.

### How does an expert review group get assigned?

The mapping from directory or file to GitHub team is set in 
[.github/CODEOWNERS](https://github.com/NVIDIA/Megatron-LM/blob/main/.github/CODEOWNERS).

### What is the difference between expert reviewers and final reviewers?

Final review groups are [core-nemo](https://github.com/orgs/NVIDIA/teams/core-nemo) and 
[core-adlr](https://github.com/orgs/NVIDIA/teams/core-adlr). All other groups are considered 
expert groups.

### What should I do if my PR is not getting reviewed?

#### Internal Contributors

1. Mention review groups (e.g. @mcore-hybrid-model) in the #megatron-core-developments Slack 
channel
2. DM a maintainer of the review group asking for a review
3. Schedule a meeting with a maintainer to go review the PR together
4. DM the [mcore-oncall](https://github.com/orgs/NVIDIA/teams/mcore-oncall) in Slack.

Any other questions? Reach out to the 
[mcore-oncall](https://github.com/orgs/NVIDIA/teams/mcore-oncall)!

#### External Contributors

Mention the [mcore-oncall](https://github.com/orgs/NVIDIA/teams/mcore-oncall) in your PR or issue. 
The oncall's main priority is helping external contributors and users!
