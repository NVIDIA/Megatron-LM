- [ ] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?
<!-- Add a one line overview of what this PR aims to accomplish. -->

:warning: For major changes (either in lines of code or in its impact), please make sure to first share a design doc with the team. If you're unsure what's the best way to do so, contact `@NVIDIA/mcore-oncall`.

## Issue tracking

For PRs from open-source community contributors:

- **New features**: a linked issue is **required**. Please open a [feature request](https://github.com/NVIDIA/Megatron-LM/issues/new?template=feature_request.md) and reference it here before submitting the PR.
- **Small updates (bug fixes, minor improvements)**: a linked issue is **recommended** and will accelerate the PR review process.

Linked issue: <!-- e.g. Fixes #1234 / Related to #1234 -->

## Code provenance

You should always make a best effort to avoid copying code from other
 repositories. In exceptional cases in which this is unavoidable and you copied
 or adapted code from an external source, provide the following details and
 copy to the file header:

- Source URL, revision, and original file(s):
- Files in this PR containing the copied or adapted code:
- Applicable license(s):
- Required copyright notices and attribution, and where they are retained or added:

## Contribution process

### Pre-checks

- [ ] I have added relevant unit tests
- [ ] I have added relevant functional tests
- [ ] If this PR adds or changes a GPU kernel (Triton, `jit_fuser`/`torch.compile`, CUDA extension, TE or external-library dispatch, or a scatter/index accumulation), I have added or updated its bit-exact determinism test and registered it in `tests/unit_tests/determinism/kernels/manifest.py` ([guide](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/developer/determinism/testing.md))
- [ ] I have added proper typing to my code [Typing guidelines](https://docs.python.org/3/library/typing.html)
- [ ] I have added relevant documentation
- [ ] I have run the [autoformatter.sh](https://github.com/NVIDIA/Megatron-LM/blob/main/tools/autoformat.sh) on my PR

### Code review

Feel free to message or comment `@NVIDIA/mcore-oncall` to help accelerate your merge into main. The less complex your PR is, the faster it will be approved and merged!

All PRs start as **draft**. If you open a non-draft PR, it will be automatically converted to draft.

To start CI, comment `/ci <sha>` with the PR's current head commit; every new commit needs a new
`/ci <sha>`. You never need `/ok to test`. If you don't have write access, ask a maintainer to
post `/ci <sha>` for you. See [How to Submit a PR](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/developer/submit.md).

#### Step 1: Mark PR as "Ready for Review"

1. If you're outside `mcore-engineers`, you're automatically exempt from Autobot approval.
   Click **Ready for review** when you want engineering feedback.
2. If you're a team member, request Autobot approval in draft with `/review-approve <sha>`
   (findings-only follow-up) or `/review-approve <sha> reset=true` (full review).
   Mark the PR ready once Autobot approves the latest commit or you have added
   the `skip-bot-approval` label. Without either, automation will return your PR to draft.
3. Review groups are requested based on your changes.
   - Some PRs may jump straight to step 2. This is determined by `.github/CODEOWNERS`.

:warning: Only mark as ready once merge-conflicts are resolved and the CI is passing.
Final Review might get declined if these requirements are not fulfilled.

#### Step 2: Final Review

For PRs that change `megatron/core`, once all expert reviewers have approved, the `Final Review` label is applied **automatically** and final reviewers are assigned.

For PRs outside `megatron/core`, this step is skipped.

#### Step 3: Approved

Once all required reviewers have approved, the `Approved` label is applied **automatically**.

### Merge

Any member of [mcore-engineers](https://github.com/orgs/NVIDIA/teams/mcore-engineers) will be able to merge your PR.
