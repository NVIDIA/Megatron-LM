# Megatron-LM Tests

## Running a unit-test suite on CPU

Set `runner: cpu` alongside `test_case` on a product in the
[H100 unit-test recipe](test_utils/recipes/h100/unit-tests.yaml). Omit the field to
keep the platform's GPU runner. The workflow chooses the host label according to the
cloud and contributor's permissions. Ephemeral PRs stay on their ephemeral runners.

A CPU product runs the same CI image with no GPU access, one torchrun rank and no
GPU packing. It keeps the normal markers, coverage and Testmon selection. CPU
baselines have separate cache keys. The file must collect and run without CUDA
and must exercise the same behavior at a world size of one. Check the test IDs,
skips and outcomes before moving a suite. Keep GPU and distributed tests on their
existing runners.

List explicit files together in one CPU product's `test_case` to run them in one
job with a shared Testmon baseline, as in the two preprocessing tests. Each
parent directory bucket automatically excludes the listed files. Use separate
products to run the files in parallel.

## A2A Overlap Test Isolation

The two-chunk schedule tests in `unit_tests/a2a_overlap/test_schedule_chunk_1f1b.py`
reuse one parallel topology per class (and per TP size for padding-mask tests).
This bounds communicator and HybridEP initialization across the parameter matrix.
MCore's `destroy_model_parallel()` clears NCCL group references without unregistering those
groups from PyTorch, so each topology scope explicitly destroys the groups it
creates. The fixture preserves the default group and pre-existing groups,
and finalizes NCCL EP before destroying its borrowed communicator. Cached flex buffers
are also released before their groups. A per-case fixture collects model/plan cycles
after the test helpers return and releases the NCCL EP context and zero-copy buffers.
NCCL EP caches the dispatch alignment process-wide, so BF16 and FP8 cases must not
reuse that context even when their parallel topology matches. Topology teardown
checks that no new registered groups remain. This keeps
communication memory bounded across the full dispatcher, precision, MTP, and
recompute matrix.

## Updating Functional Test Golden Values

When adding new functional tests, it may be necessary to update the golden values used to verify if the test is
passing as expected.

1. Add the new functional test case with the scope set to `mr-github`
2. Open a PR with the new test. Ensure the label `Run functional tests` is added
3. Run the PR CI tests
4. Run the script to download golden values from a Github CI run
    a. Ensure click, requests, and python-gitlab are installed in your environment
    b. Ensure a Github access token is set as an environment variable `GITHUB_TOKEN`
    c. Run the script `python tests/test_utils/python_scripts/download_golden_values.py --source github --pipeline-id <github-workflow-run-id>`
    d. Optionally pass in `--only-failing` to only download golden values for failing tests only
    e. Ensure you are only checking-in golden values for tests are you updating

### Golden-value precision

New training golden files preserve the full scalar precision available in TensorBoard and mark each metric with
`"value_precision": "full"`. Deterministic checks compare these values without rounding. Approximate checks round
both the golden and actual values to five decimal places before applying their configured tolerances.

Existing golden files do not need to be regenerated. A metric without `value_precision` is treated as a legacy
five-decimal golden, so deterministic checks retain their previous behavior until that golden is deliberately
regenerated.

The Github CI infra may not be appropriate for Perf tests. Perf tests may be more appropriate for nightly jobs on other infra.
