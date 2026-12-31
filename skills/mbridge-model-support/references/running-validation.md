# Running Phase 1 validation

Run these commands from the repository root inside the configured GPU container.
Use an existing local HF checkpoint and the Megatron checkpoint produced in
step 2. Stage weights under the applicable storage policy first; these scripts
do not download weights or create proxies. Use a new output directory per run.

## Step 3: reference logits

Prepare `tokens.json` containing `{"input_ids": [[...]]}` with one nonempty,
unpadded token sequence from the model's tokenizer. Select enough tokens to
exercise the relevant attention windows. Both captures read the same file.

```bash
SCRIPTS=skills/mbridge-model-support/scripts

# Run once, then wait for successful completion before distributed capture.
uv run python "$SCRIPTS/validate_logits.py" reference \
  --hf-path "$HF_CHECKPOINT" --source-revision "$HF_REVISION" \
  --tokens "$TOKENS_JSON" --output "$RUN_DIR/hf.pt" --device-map auto

# Example: one eight-GPU node. Choose a valid layout for this model.
uv run python -m torch.distributed.run --standalone --nproc-per-node=8 \
  "$SCRIPTS/validate_logits.py" megatron \
  --hf-path "$HF_CHECKPOINT" --source-revision "$HF_REVISION" \
  --tokens "$TOKENS_JSON" --output "$RUN_DIR/megatron" \
  --tp 2 --pp 2 --cp 2 --ep 2 --etp 1

# Run once after every Megatron process exits successfully. Nonzero means failure.
uv run python "$SCRIPTS/validate_logits.py" compare \
  --reference "$RUN_DIR/hf.pt" --megatron "$RUN_DIR/megatron" --threshold 0.01
```

For multi-node execution, replace the `--standalone` launcher with the site's
single distributed worker group, as described in the
[Slurm skill](../../mcore-run-on-slurm/SKILL.md). Capture HF first; do not leave
other nodes waiting in a rendezvous while HF loads a large model. The output
directory must be visible to every rank. HF `--device-map auto` can spread the
reference across GPUs in one process; it does not distribute HF across nodes.
Size that reference allocation separately.

The Megatron command imports the same HF weights through AutoBridge. It supports
BF16, TP/EP, non-interleaved PP, static zigzag CP, and optional `--mfsdp-v2`.
Dense `WORLD_SIZE` must be divisible by `TP * PP * CP`; the expert layout must also
fit the allocation. Sequence length must be divisible by `2 * CP` and, with sequence
parallelism, by `CP * TP`. Both captures disable dropout/use evaluation mode.
Use explicit `--trust-remote-code` only when the model requires trusted custom
code. `--text-only` selects Bridge language-only extraction; the default HF
loader needs an independently reloadable causal language model.

The default forward accepts token IDs, positions starting at zero, and a causal
mask. Padded batches, multimodal inputs, dynamic/contiguous CP, VPP, and MTP need
additional validation support. A trusted, importable validation module passed
as `--adapter package.module` may define any of:

- `configure_model(config, args)`: adjust the Bridge config before finalization.
- `hf_logits(model, tokens)`: return `[1, sequence, vocabulary]` logits, for
  example by supplying explicit reference masks required by that model.
- `megatron_logits(stage, tokens, positions)`: forward one pipeline stage;
  gather TP vocabulary on the final stage, preserving the default output shape.

Keep adapters limited to input/config differences; record every replacement of
model computation. Ordinary comparison does not include HF routing replay or
backward checks. Add those model-specific diagnostics following
[numerical validation](numerical-validation.md); do not report a replay result
as ordinary routing.

`comparison.json` records relative L2, max absolute error, cosine similarity,
top-token agreement, threshold, pass/fail, arguments, and installed package
versions. It also reports `worst_token.relative_l2` and its original zero-based
position so isolated errors at window or CP boundaries are visible. Inspect those
positions alongside the existing 1% global gate. Tokens with a zero reference
norm and nonzero error are listed separately. Versions come from distribution metadata; also retain the container
revision and runtime logs.
Comparison trims padded vocabulary, verifies identical token IDs and exactly-once
CP coverage, and uses chunked FP64 reductions without rounding either source.
Keep separate conversion/weight-coverage evidence from step 2. Record the source
revision explicitly when staged weights do not carry Git metadata.

## Step 4: basic training

Use the early, unoptimized recipe from the validation workspace or the device-specific
recipe included with the model. It returns a
`PretrainConfigContainer` with model, tokenizer, BSHD data, optimizer, scheduler,
parallel layout, and `cfg.forward_step` set. An ordinary text recipe can select
`megatron.training.forward_steps.llm_step:forward_step`. Configure sequence length
in both model and data. The runner uses the existing native recipe entrypoint;
it does not invent training data or create a proxy.

Choose loss bounds from the actual model/data before launch. Estimate the full
saved checkpoint size, including optimizer state, and check the storage policy.
`CHECKPOINT_BUDGET_GB` is that estimate in decimal GB; the runner requires twice
that amount free for the final save. It is a free-space check, not a storage
quota or a computed model-size estimate.

```bash
SCRIPTS=skills/mbridge-model-support/scripts

uv run python -m torch.distributed.run --standalone --nproc-per-node=8 \
  "$SCRIPTS/verify_training.py" run \
  --recipe "$RECIPE_MODULE:$RECIPE_FACTORY" \
  --checkpoint "$MEGATRON_CHECKPOINT" --output "$RUN_DIR/training" \
  --steps 20 --global-batch-size "$GLOBAL_BATCH_SIZE" \
  --checkpoint-budget-gb "$CHECKPOINT_BUDGET_GB" \
  --initial-loss-min "$LOSS_MIN" --initial-loss-max "$LOSS_MAX" \
  --max-loss-ratio 1.2 \
  scheduler.lr_decay_iters=20

# Run once, only after all node launchers succeed.
uv run python "$SCRIPTS/verify_training.py" check --output "$RUN_DIR/training"
```

Trailing native `KEY=VALUE` overrides can select the tested topology, sequence
length, optimizer, and other recipe settings. The runner enforces checkpoint
loading, a fresh optimizer/iteration counter, the requested step/global batch
count, per-step logging, and a synchronous final distributed checkpoint save.
Run both commands in the training environment with TensorBoard installed. The
checker reads the per-step `grad-norm` scalar because native stdout rounds
gradient norms to three decimals.
The runner disables validation iterations and batch-size ramp-up for this short check.
Preserve the resolved native config in the rank logs. Keep ordinary routing and
arithmetic; no diagnostic adapter is installed during training.

`check` requires completion records from every rank, all expected optimizer
iterations, finite positive loss and gradient norms, no skipped/NaN iterations,
expected consumed samples, checkpoint-load/save messages, the final iteration
tracker, metadata, and nonempty shards. It checks the chosen initial-loss range
and maximum loss relative to the first step, and writes
`training-verification.json`. It verifies the save artifacts; a fresh-process
checkpoint reload remains a separate step-2 check. Logs and results distinguish
proxy evidence from real-model evidence using the supplied paths and recipe.

Keep the proxy generator and adapter source in a validation workspace outside
the model-support PR. Put its directory on `PYTHONPATH` for every launched
process that imports a local adapter or recipe. Store generated configs,
checkpoints, tokenizers, and data on the approved artifact storage.
