{/*
   Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Contributing to Megatron-LM

This document outlines the processes and policies for issues and pull requests by non-NVIDIA contributors to the Megatron-LM GitHub repository.

Everyone is welcome to contribute. The project recently migrated from an internal repository to doing all development directly on GitHub.

When contributing, it is important to ensure that changes are in line with the project direction. Small bug fixes are always welcome. **If proposing large architectural changes or changes for stylistic reasons, open an issue first for discussion.**

## Issue Policy

File any bugs you find, keeping the following in mind:

- If filing a bug, that is, you have found something that does not work as expected, use the `BUG` template.
- If you've found a regression in speed or accuracy, use the `REGRESSION` template.
- If you are requesting a new feature or modification of an existing feature, use the `ENHANCEMENT` template.
- If opening an issue to ask a question, you do not need a template, but make your question as clear and concise as possible.
- One issue per bug. Putting multiple things in the same issue makes both discussion and completion unnecessarily complicated.
- Reproducible bugs get the fastest attention from the development team.
- Use proper spelling, grammar, and punctuation.
- Write in an authoritative and technical tone.

## Code Submission Policy

### Do

- Follow the [repository style guide](https://github.com/NVIDIA/Megatron-LM/blob/main/style-guide.md). The guide is newly introduced; older code may not conform and can remain as-is if unmodified.
- Run the configured formatting and lint checks using [tools/autoformat.sh](https://github.com/NVIDIA/Megatron-LM/blob/main/tools/autoformat.sh).
- Use the docstring style and format [the documentation generator is configured for](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/conf.py): [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) with [MyST format](https://mystmd.org/).
- Split your changes into separate, atomic commits, that is, a commit per feature or fix.
- Make sure your commits are rebased on the `main` branch.
- Write the commit message subject line in the imperative mood ("Change the default argument for X", not "Changed the default argument for X").
- Write your commit messages in proper English, with care and punctuation.
- Check the spelling of your code, comments, and commit messages.
- Put new operation implementations and kernel backends under `megatron/core/ops`, following
  [the operations guide](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/ops/README.md) (how to add an operation, how to add
  a backend kernel to an existing one).

### Don't

- Submit code that's incompatible with the project license.
- Touch anything outside the stated scope of the PR. This includes formatting changes to code not relevant to the PR.
- Iterate excessively on your design across multiple commits.
- Include commented-out code.
- Attempt large architectural changes without first opening an issue to discuss.

### Process groups in `megatron/core`

`megatron.core.parallel_state` holds the process groups for a single, global parallel grid. Its
functions that read those groups are deprecated; Megatron-Core is moving to explicit passing via
`ProcessGroupCollection`.

- **New features must not call** `parallel_state.get_*_group()`, `get_*_rank()`, or
  `get_*_world_size()` in `megatron/core`. Accept a `ProcessGroupCollection` or an explicit
  `torch.distributed.ProcessGroup` from the caller and pass it through.
- **Do not introduce global-state fallbacks for new features.** A `None` default that reads
  `parallel_state` can select a different model's grid or fail if the globals are uninitialized.
- **`ProcessGroupCollection.use_mpu_process_groups()` is not a migration target.** It reads the
  same global state. In `megatron/core`, a new call is a global read that CI checks as below.
  Bootstrap code outside Megatron Core calls it in a `global_process_group_fallback()` block, or
  in a `warnings.catch_warnings()` block whose body calls
  `warnings.simplefilter("ignore", ParallelStateDeprecationWarning)` (or the matching
  `warnings.filterwarnings()`) after a statement that is only a call of
  `warnings.warn(..., ParallelStateDeprecationWarning)` or `warn_global_process_group_fallback()`,
  before the `with` in the block that holds it or in a block that contains that block, of the same
  function (of the module for module-level code); see
  [The CI check](parallel-state-deprecation.md#the-ci-check) for the details. A compatibility
  fallback goes through `resolve_process_groups()`, which warns the caller that omitted its groups.
- **Bug fixes may leave existing calls alone.** Process-group plumbing changes belong in their own
  PR.
- **CI checks new reads.** The "Process group usage check" job fails on a use of the global grid
  that its checker counts in `megatron/core` (a deprecated `parallel_state` function, setters
  included, `use_mpu_process_groups()` or `get_registered_process_groups()`), outside
  `parallel_state.py` and `process_groups_config.py`, unless it is a call of a guarded helper
  such as `resolve_process_groups()`, it sits in a `with global_process_group_fallback(...)`
  block (not in a function or lambda defined there), or a statement that is only a call of
  `warn_global_process_group_fallback()` comes before it, in its block or in a block that
  contains that block, of the same function (of the module for module-level code). A
  `resolve_gtp_remat_group(..., owner=None)` call does not warn, so it needs such a block or
  warning like any other read. In that code, a
  use of a private `parallel_state` attribute, other than the memory-buffer alias
  `_set_global_memory_buffer()`, fails it even inside a fallback block or after a fallback warning.
  Take the memory buffer from `megatron.core.utils`: the unit tests reject its aliases from
  `parallel_state` even in a fallback. Its allowlist ratchet, which lists every global read a PR
  adds in `megatron/core`, is still report-only, so reviewers act on that list. See
  [The CI check](parallel-state-deprecation.md#the-ci-check).

Full guidance, including the deprecated functions, the migration steps and reviewer notes:
[parallel-state-deprecation.md](parallel-state-deprecation.md).

## Signing Your Work

- We require that all contributors "sign-off" on their commits. This certifies that the contribution is your original work, or you have rights to submit it under the same license, or a compatible license.

  - Any contribution which contains commits that are not Signed-Off will not be accepted.

- To sign off on a commit you simply use the `--signoff` (or `-s`) option when committing your changes:

  ```bash
  git commit -s -m "Add cool feature."
  ```

  This will append the following to your commit message:

  ```
  Signed-off-by: Your Name <your@email.com>
  ```

- Full text of the DCO:

  ```
  Developer Certificate of Origin
  Version 1.1

  Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

  Everyone is permitted to copy and distribute verbatim copies of this
  license document, but changing it is not allowed.


  Developer's Certificate of Origin 1.1

  By making a contribution to this project, I certify that:

  (a) The contribution was created in whole or in part by me and I
      have the right to submit it under the open source license
      indicated in the file; or

  (b) The contribution is based upon previous work that, to the best
      of my knowledge, is covered under an appropriate open source
      license and I have the right under that license to submit that
      work with modifications, whether created in whole or in part
      by me, under the same open source license (unless I am
      permitted to submit under a different license), as indicated
      in the file; or

  (c) The contribution was provided directly to me by some other
      person who certified (a), (b) or (c) and I have not modified
      it.

  (d) I understand and agree that this project and the contribution
      are public and that a record of the contribution (including all
      personal information I submit with it, including my sign-off) is
      maintained indefinitely and may be redistributed consistent with
      this project or the open source license(s) involved.
  ```

## Issue and Pull Request Q&A

### Response Time for Issues and PRs

You should receive a response within two business days.

### Getting Help

Use `@NVIDIA/mcore-oncall`.

### Escalating Unresponsive Issues or PRs

After two business days, tag `@NVIDIA/mcore-oncall`.

### Stale Issue and PR Policy

A bot marks untouched PRs as "stale" after 60 days.

A long backlog of issues and PRs dates back years, and triage works backwards through it. Older issues that may still be relevant receive a request to re-test with the latest code. Without a response, the issue may be closed. To request reopening, respond with a comment.

Thank you.
