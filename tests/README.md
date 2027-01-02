# Megatron-LM Tests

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

## ModelOpt AutoQuant QAD restore

The H100 CI fixture test restores a tiny AutoQuant checkpoint, makes one
distillation update with the native training API, and checks the saved
quantizer state and decoder weights. To enable the lane, promote a successful
ModelOpt native Megatron-LM workflow's `autoquant-fixture` directory to
`model/modelopt_tiny_autoquant_qad/v1` in the CI test-data mount, then set
`ENABLE_MODELOPT_QAD_RESTORE` to `true` in the repository variables. The fixture
must include both the AutoQuant student and the floating-point teacher, their
tokenizer assets, and the `SHA256SUMS` manifest from the producing run.

Run the same check locally with one GPU.

```bash
python -m torch.distributed.run --standalone --nproc-per-node=1 \
  -m tests.functional_tests.test_cases.gpt.gpt_tiny_modelopt_autoquant_qad.run_qad \
  --fixture /path/to/autoquant-fixture --output /path/to/new-qad-output
```
