# Repository Guidelines

## Skills

The `skills/` directory contains structured guides for common tasks (running
tests, building containers, managing dependencies, submitting SLURM jobs, etc.).
**Always read the relevant `SKILL.md` before starting any task it covers —
skills are mandatory context, not optional background reading.**

**Workflow — mandatory order for every task:**
1. **Pull information first.** Read the commit, PR, error log, file, or
   whatever artifact the task is about. Do not reason about it yet.
2. **Select and invoke the skill.** Based on what you just read, identify
   the relevant skill and invoke it before forming any answer or plan.
3. **Answer or implement.** Only after the skill is loaded, use its context
   to reason, diagnose, or write code.

Never skip or reorder these steps. Do not wait for the user to name the right
skill keyword — infer it from the artifact you read.

## Contributing

### Git Worktrees

- Create new Git worktrees under the primary checkout's `.worktrees/<name>/`
  directory, which is already gitignored, unless the user requests another location.

### Pull Requests

- All PRs must be created as **drafts**. Use `gh pr create --draft` or the GitHub UI draft option.
- Never push branches directly to `https://github.com/NVIDIA/Megatron-LM`. You must push your branch to a personal fork (e.g. `https://github.com/<your-username>/Megatron-LM`), then open a PR from the fork's branch against `NVIDIA/Megatron-LM`.
- When rebasing, cherry-picking or committing, sign the commits with both `-s` and `-S`: `-s` adds the required
  `Signed-off-by` trailer, and `-S` signs the commit so copy-pr-bot can verify it and copy
  it to `pull-request/<PR number>`, where CI runs.
- To start CI, comment `/ci <full-sha>` on the PR with its current head
  (`git rev-parse HEAD`). Every new commit needs a new `/ci`. Without it, costly
  jobs wait at `cicd-wait-for-ci-command`, even for an automatically copied ready PR.
  PRs whose head is in `svcnemo-autobot/Megatron-LM` need no `/ci`: Autobot
  releases the gate itself and ignores a `/ci` from that account.
- To request an Autobot review, comment `/review <full-sha>`, or
  `/review-approve <full-sha>` for an approval verdict. Pass the SHA: drafts aren't
  copied to `pull-request/<PR number>` automatically.
- Both commands copy the head to `pull-request/<PR number>` first when needed. Don't
  post `/ok to test`; it only copies the head and starts no costly CI. See
  [docs/developer/submit.md](./docs/developer/submit.md).
- Authors in `NVIDIA/mcore-engineers` should sign using their NVIDIA emails so they
  are automatically added to the right user groups on the internal Slack
  workspace.
- Before merging any PR, check for open PRs whose GitHub base/diffbase is
  `pull-request/<this PR number>`. Retarget every such dependent PR to `main`
  before merging; otherwise GitHub may close it and discard review discussion
  or approvals.
- Read [docs/developer/contribute.md](./docs/developer/contribute.md) for the full contribution policy, including code style, commit message conventions, and issue guidelines.

### Code Provenance

- Best effort to avoid copying code from other repositories. Implement changes
  independently.
- If copying code is necessary, add the source URL, revision, and license to
 all headers of files that contain such code. In addition, ensure the
 "Code provenance" section is filled in within the PR description.
- Preserve all required license and copyright notices and attribution for any
  external code in the proposed changes.

### Code Quality

- After editing imports in any Python files, always run `uv run isort` on those files to fix import order before committing.
- Do not bypass Testmon cache identity/restoration or force full execution for individual test buckets.

### Megatron Core Process Groups

- In `megatron/core` production code, avoid adding new direct reads of global
  process groups from `parallel_state` (for example,
  `parallel_state.get_tensor_model_parallel_group()` or directly imported
  `get_*_group()` helpers). Prefer accepting a `ProcessGroupCollection` or an
  explicit `torch.distributed.ProcessGroup` from the caller and passing that
  through.
- Allowed compatibility points include `megatron/core/parallel_state.py`,
  `megatron/core/process_groups_config.py`, initialization/bootstrap code that
  materializes a `ProcessGroupCollection` from MPU globals, tests, docs, and
  migration fallbacks with an explicit comment.
- This guidance targets Megatron Core library code. Do not apply it to
  `megatron/training` or other training-loop code unless the PR explicitly
  opts into that migration.
- In reviews, flag new direct `parallel_state.get_*_group()` usage in
  `megatron/core` unless it is one of the compatibility points above. This is
  advisory guidance, not a CI gate.
