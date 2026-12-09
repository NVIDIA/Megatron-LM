# MFSDP v2 test placement

- Read the test files' module docstrings to choose a focused destination by the
  behavior being tested. Extend an existing test or parametrization when it
  covers the same behavior.
- Use `test_fully_shard.py` only as a last resort when no focused file fits.

# MFSDP v2 test guidance

## Test observable behavior, not implementation

- Drive the public API (`fully_shard`, the optimizer, the training loop) and
  assert on what a user can observe. Examples:
  - Per-step losses and final weights compared against a non-sharded or
    otherwise-equivalent baseline:
    `test_gradient_accumulation.py::test_grad_comm_dtype_losses_match_baseline`.
  - Peak memory (`torch.cuda.max_memory_allocated`):
    `test_memory.py::test_fully_shard_reduces_peak_training_memory`.
  - A profiler trace showing that communication overlaps compute (helpers in
    `profiler_utils.py`): `test_overlap.py::test_overlaps_communication_and_compute`.
- Do not call or assert on internals: no `_underscore` names, no internal
  buffers, streams, hooks, or call order. A refactor that keeps behavior must
  not break a test.
- Avoid mocks, patches, and spies. Prefer real modules, real process groups,
  and real tensors. To force a schedule (e.g. a slow reduce-scatter), perturb the
  real system, such as launching a sleep kernel on the stream, instead of
  replacing a function. Use one only when there is no observable alternative, and
  keep it narrow.
- Prefer an end-to-end comparison (sharded vs. baseline losses over a few
  steps) over many narrow assertions about intermediate state.

## Keep tests DAMP, not DRY

Follow https://testing.googleblog.com/2019/12/testing-on-toilet-tests-too-dry-make.html.
A reader should understand a test without chasing helpers.

- Put setup, action, and expected result in the test body. Share only
  mechanical plumbing (model construction, the training loop in
  `training_utils.py`), never the assertions or the scenario.
- Do not hide the scenario behind a helper with many flags or a large
  `parametrize` matrix. A parameter should change one visible thing and address
  a distinct failure mode.
- A little duplication between tests is fine; each test should read as a
  self-contained specification.

## Keep tests small and independent

- One behavior per test, named for the behavior (`test_peak_memory_is_below_X`),
  not for the function it exercises.
- Use the smallest model, world size, and step count that reproduce the behavior.
  GPU budget is limited.
- Pick representative cases and boundaries, not the full cross product of
  dtypes, mesh shapes, and flags. Extend an existing test when it covers the
  same behavior.
- Expected values must be independent of the code under test (a baseline run, a
  closed-form number, a documented bound). Never recompute the expectation with
  the production logic.
