# Light review

A quick pass for things that are cheap to spot and expensive to miss. Keep it
concise and actionable — the value of this depth is that an author gets it back
in minutes, so a long list of maybes defeats the point.

Prerequisite: the mandatory workflow in `../SKILL.md` (diff → domain skills →
this file → applicable style guidance → review).

## Focus ONLY on

- Critical bugs or logic errors
- Typos in code, comments, or strings
- Missing or insufficient test coverage for changed code
  - Follow the [focused coverage guidance](../../mcore-testing/SKILL.md#choose-focused-behavioral-coverage):
    inspect existing tests and request only the coverage needed to protect
    changed behavior, with representative cases and proportional compute
    costs
  - Apply the [unit-test scope rules](../../mcore-testing/SKILL.md#test-behavior-not-configuration-snapshots)
    before requesting tests: do not request configuration snapshots,
    functional-script unit tests, per-config load-only tests, default-value
    assertions, or tests of built-in Pydantic behavior
  - If the PR adds a new feature or significant functionality without
    corresponding tests, suggest adding tests
  - If the PR fixes a bug that was not caught by an existing unit test, suggest
    adding a focused regression test where practical to prevent recurrence
- Outdated or inaccurate documentation affected by the changes
- Clear violations of [style-guide.md](../../../style-guide.md) in changed
  Python code that configured linters/formatters do not enforce
- New direct global process group access in `megatron/core` production code
  - Flag added calls to `parallel_state.get_*_group()` or directly imported
    `get_*_group()` helpers unless they are in `parallel_state.py`,
    `process_groups_config.py`, initialization/bootstrap code that materializes
    a `ProcessGroupCollection`, tests, docs, or an explicitly documented
    migration fallback
  - Prefer passing a `ProcessGroupCollection` or explicit
    `torch.distributed.ProcessGroup` from the caller
- Quantization that silently skips custom recipes in `megatron/core`
  production code
  - Flag new code that decides whether or how to quantize from `config.fp8` or
    `config.fp4` alone, or opens its own Transformer Engine autocast with a
    recipe it builds for FP8 or FP4 only: a `--custom-recipe` run then
    executes that path in BF16 without an error
  - Expect contexts from `quantization.context.get_quantization_context` (or
    `get_quantization_disabled_context`), recipes from
    `extensions.te_quantization.get_te_quantization_recipe`, and
    `quantization.utils.is_quantization_enabled` for "is quantization on";
    ruff (`TID251`) already rejects direct imports of the FP8/FP4 helpers
  - A feature that cannot support custom recipes must reject
    `custom_recipe` in `TransformerConfig` validation instead
- GPU kernel changes without a determinism test
  - If the PR adds or changes a GPU kernel (Triton kernel,
    `jit_fuser`/`torch.compile` function, CUDA extension, Transformer Engine
    or external-library dispatch, or a scatter/index accumulation), check that
    a bit-exact determinism test under
    `tests/unit_tests/determinism/kernels/` is added or updated and that the
    kernel is registered in `tests/unit_tests/determinism/kernels/manifest.py`
    (see `docs/developer/determinism/testing.md`)

## Do NOT comment on

- Subjective style preferences or issues already covered by configured linters/formatters
- Minor naming suggestions
- Architectural opinions or refactoring ideas unrelated to style-guide.md
- Performance unless there is a clear, measurable issue

These are the strict-review categories. Raising them here turns a fast sanity
check into a design debate the author did not ask for; if they want that, they
will run `/review mode=strict`.

## Completion

It is perfectly acceptable to have nothing to comment on. If so, approve:

```bash
gh pr review $PR_NUMBER --repo $REPO --approve --body "LGTM"
```
