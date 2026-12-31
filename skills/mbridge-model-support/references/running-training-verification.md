# Phase 2 verification commands

Use the same staged HF checkpoint, input construction, seed, and runtime in each
comparison. Create a proxy in the validation workspace for large models. These scripts do
not download weights, create proxies, choose cluster resources, or tune tolerances.

## CP and packed layouts

The bundled `scripts/verify_layouts.py` isolates CP with TP=PP=EP=1. It captures
logits, globally normalized masked loss, every trainable gradient, and one diagnostic
AdamW update. It sums CP gradients explicitly; this does not validate native DDP or
the production optimizer. It disables dropout, MoE load-balancing loss, and router
Z-loss so separate BSHD forwards and one packed forward optimize the same masked
token loss. Run native training separately with the recipe's auxiliary losses.

From the repository root, set `HF_PATH` to the staged checkpoint and `RESULTS` to a
fresh output directory on the training cluster:

```bash
DRIVER=skills/mbridge-model-support/scripts/verify_layouts.py
for layout in bshd thd; do
  for cp in 1 4; do
    torchrun --standalone --nproc-per-node="$cp" "$DRIVER" capture \
      --hf-path "$HF_PATH" --layout "$layout" --cp "$cp" \
      --lengths 192 320 --output "$RESULTS/$layout-cp$cp"
  done
done
python "$DRIVER" compare --baseline "$RESULTS/bshd-cp1" \
  --candidate "$RESULTS/bshd-cp4" --output "$RESULTS/cp-bshd.json"
python "$DRIVER" compare --baseline "$RESULTS/thd-cp1" \
  --candidate "$RESULTS/thd-cp4" --output "$RESULTS/cp-thd.json"
python "$DRIVER" compare --baseline "$RESULTS/bshd-cp1" \
  --candidate "$RESULTS/thd-cp1" --output "$RESULTS/layout-cp1.json"
python "$DRIVER" compare --baseline "$RESULTS/bshd-cp4" \
  --candidate "$RESULTS/thd-cp4" --output "$RESULTS/layout-cp4.json"
torchrun --standalone --nproc-per-node=4 "$DRIVER" capture \
  --hf-path "$HF_PATH" --layout thd --cp 4 --lengths 192 320 \
  --perturb-first --output "$RESULTS/thd-cp4-perturbed"
python "$DRIVER" compare --baseline "$RESULTS/thd-cp4" \
  --candidate "$RESULTS/thd-cp4-perturbed" --isolation \
  --output "$RESULTS/isolation.json"
```

Add `--trust-remote-code` and `--text-only` only when required by the selected
model. Choose lengths that cross model-specific windows and partition boundaries;
they must divide by `2*CP`. Current inputs use two independent causal examples,
right padding, prompt masking, and static per-sequence zigzag partitioning. BSHD
runs the examples separately; THD packs them into one singleton-batch forward.
This is not a test of arbitrary padded batched masks or dynamic CP.

The comparator reports bitwise equality and numerical differences without choosing
acceptance thresholds. Under `logits.worst_token` it reports the largest per-token
relative L2 and the zero-based position in the original pack, excluding padding
and, for isolation, the perturbed first example. Inspect per-parameter gradients, not just a global norm.
The isolation comparison concerns later-example logits: its whole-pack loss and
gradients may change because the first example changed.

For model-specific diagnostics, put the validation workspace on `PYTHONPATH` on
every rank and pass `--adapter module.path`. In addition to
`configure_model(cfg, args)`, an adapter may provide
`layout_diagnostics(model, args, full_cpu_tokens)`, returning an object with
`before_forward(global_positions)` and `finish()` methods. The latter returns
serializable tensor records. `--diagnostics-input PATH` is reserved for that
adapter. Keep diagnostic intervention separate from ordinary production runs.

For MoE backward diagnosis, fixing expert IDs can distinguish route changes from
kernel or layout errors. **Recompute mixture weights from the current router
logits while preserving their gradient.** Replacing probabilities with detached
HF outputs removes router gradients and cannot validate backward correctness.
Capture native and used IDs, verify every layer/token, and compare an unmodified
baseline with a fixed-ID baseline as well as between layouts.

## Native training and resume

Use `scripts/verify_resume.py run` with a trusted native recipe factory. It
preserves the recipe's initialization/resume policy and records per-rank batch
hashes, native YAML configuration, full-precision callback metrics, scheduler progress, durable checkpoint
events, and successful process completion. Its forward wrapper delegates model
computation and loss to the recipe's existing forward step. Batch records cover
`tokens`, `labels`, `loss_mask`, `position_ids`, and `cu_seqlens` during native
training steps only; validation and test forwards do not consume training
microbatch indices. Include an evaluation boundary in resume verification when
the recipe enables evaluation. For vision-language
or other additional inputs, extend local diagnostic recording to include media and
external-loader state; text-field hashes alone cannot establish those identities.
The current optimizer checks use native FusedAdam group step counters. An
optimizer with a different state layout needs an explicit recording/checking
extension; missing group counters do not establish optimizer restoration.

Configure separate output/checkpoint directories for each arm through the recipe.
The uninterrupted and interrupted arms must start from the same weights and RNG.
The resumed arm must load the interrupted arm's native checkpoint with optimizer
and RNG loading enabled and `finetune=False`. A local or published recipe factory may select
these paths through environment variables; document the actual controls.

```bash
DRIVER=skills/mbridge-model-support/scripts/verify_resume.py
# Save distributed optimizer state per parameter in all three arms.
OPTIM_FORMAT=checkpoint.dist_ckpt_optim_fully_reshardable=true
# Set recipe-specific initial weights, data and output paths for the control arm.
torchrun <distributed-arguments> "$DRIVER" run --recipe "$RECIPE" \
  --output "$CONTROL/records" train.train_iters=8 scheduler.lr_decay_iters=8 scheduler.lr_warmup_iters=1 \
  "$OPTIM_FORMAT" checkpoint.save_interval=8
# Set a separate output path; keep the same initial weights and schedule.
torchrun <distributed-arguments> "$DRIVER" run --recipe "$RECIPE" \
  --output "$INTERRUPTED/records" train.train_iters=8 scheduler.lr_decay_iters=8 scheduler.lr_warmup_iters=1 \
  "$OPTIM_FORMAT" checkpoint.save_interval=8 train.exit_interval=4
# Set normal resume from the interrupted checkpoint and a fresh output path.
torchrun <distributed-arguments> "$DRIVER" run --recipe "$RECIPE" \
  --output "$RESUMED/records" --expected-start-step 4 \
  train.train_iters=8 scheduler.lr_decay_iters=8 scheduler.lr_warmup_iters=1 "$OPTIM_FORMAT" checkpoint.save_interval=8
python "$DRIVER" compare --control "$CONTROL/records" \
  --resumed "$RESUMED/records" --resume-step 4 --final-step 8 \
  --output "$RESUMED/comparison.json"
```

For a native `torch_dist` proxy, also pass `--compare-checkpoint-tensors` to
`compare`. It reads one logical tensor at a time from each final checkpoint on
CPU, checks names, shapes and dtypes, and reports unequal model and optimizer
tensors by name and maximum absolute difference. Budget RAM for the largest
reconstructed tensor in both checkpoints and its FP64 comparison. The mode
expects named optimizer tensors and covers tensor entries only. The default
`dp_reshardable` distributed optimizer format can include uninitialized padding
between parameters. For either tensor comparison mode, use the per-parameter
format shown above from the first save and budget for its gather during save. Use the native
loader to check additional optimizer state serialized as objects, RNG, and
other recipe-specific state. For a large checkpoint, compare distributed shards
by logical key and offset on the training cluster.

After confirming repeatability of two uninterrupted controls, use
`--require-exact` for deterministic proxy resume. It enables the tensor check
and exits with a failure if continuation metrics or final tensor contents differ.
Keep the numerical comparison for workloads with measured nondeterminism.

These short horizons exercise save/resume; adapt them and the warmup consistently
to the workload. Compare the first resumed step and several following steps.
The comparator requires matching batch identities, scheduler progress, learning
rates and sample counters, and reports loss/gradient-norm differences for numerical
review. Also inspect startup/load logs and checkpoint contents: matching metrics
alone does not prove every optimizer or model tensor was restored correctly.

Keep rank logs and source/runtime records. A process that saved captures but hung
at shutdown has not completed the run. Diagnose communicator finalization
separately from model computation, and document any runtime-specific setting.
