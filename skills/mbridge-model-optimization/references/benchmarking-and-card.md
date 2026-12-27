# Benchmark and prepare the verification card

## Run experiments directly on Slurm

Read the [Slurm guide](../../mcore-run-on-slurm/SKILL.md) and site rules.
Inspect available hardware, existing allocations, account, partition, container
and mounts. Count every GPU allocated to this work, including idle ranks and
overlapping proxy or conversion jobs. Serialize jobs with Slurm dependencies
when they could exceed the cap. Keep each attempt's outputs and checkpoints
separate. Use a fresh directory for each new start.

- Resolve the factory and dotted overrides with the shared [recipe runner](../../../examples/bridge/recipes/run_recipe.py).
  Its `--dry-run` checks config validation only. Confirm the finalized settings,
  loaded checkpoint, data path, process groups and kernels in the running job.
  Launch one Slurm task per node with the guide's distributed rendezvous and
  `uv run --no-sync python -m torch.distributed.run` inside the prepared runtime.
  Pass the runner `--recipe module:function` and record the exact overrides.
- Use online W&B for every experiment. Set `WANDB_MODE=online`,
  `logger.wandb_project`, a unique `logger.wandb_exp_name` and a permitted
  `logger.wandb_save_dir`. Inherit `WANDB_API_KEY` through secure environment
  propagation. Keep secrets out of command lines, logs, configs and metadata.
  After `srun` starts each task, unset `SLURM_BROKER_TOKEN` in the training
  child **before** launching workers. Preserve scheduler credentials for Slurm.
  Confirm the remote run and final synced step. Resolve missing auth or access
  before benchmarking. Do not silently switch to offline logging.
- Set `logger.log_interval=1` and `logger.log_throughput=True`. Save the job ID,
  W&B run URL, commit and local changes, image and library versions, seeds,
  topology, data fingerprint, checkpoint origin and launch settings per run.
  Check scheduler accounting, rank exits and the earliest worker failure.
  Retain failed attempts with their cause and the reason for a retry.

## Qualify a result

Run each full recipe for **at least 20 consecutive optimizer updates**. For SFT,
use `checkpoint.pretrained_checkpoint` to load the imported `fsdp_dtensor`
checkpoint at iteration zero with a fresh optimizer. Clear inherited
`checkpoint.load` paths. Reserve `checkpoint.load` for actual resume tests.
For both workloads verify finite losses and gradient norms, nonzero intended
updates, the expected frozen parameters and a clean distributed exit. Reject
skipped or NaN steps. Define stability bounds before launch. A short run
establishes execution and throughput only.

Use ordinary routing in recipes and proxy correctness checks. A MoE benchmark
may add `model.transformer.moe_router_force_load_balancing=true` **only as a
launch override**. Record it in the command, measured features, summary and PR.
Compare like routing policies. Keep learned-routing performance, full optimizer
resume, convergence and Phase 2 completion unverified without their own evidence.

### Compute sustained performance

1. Inspect [training FLOP accounting](../../../megatron/training/training.py)
   and the model's estimator. For packed text check that the statistics from
   `consume_seqlen_stats_in_iteration` reach `num_floating_point_operations`
   once per logical batch, without counting CP replicas. For independent
   sequences of unpadded lengths L, use Σ L for token work and Σ L² for
   full attention. Exclude padding and cross-example attention. Include prompt
   compute even where loss is masked. Account separately for sliding windows,
   stateful blocks, active experts, media and custom operators. If coverage is
   wrong, fix or verify the estimate before claiming a model TFLOP/s result.
2. Use one record per optimizer update. Take the **last ten** consecutive
   steps (11–20 for 20 updates). Compute each step's model FLOPs divided by
   elapsed seconds, GPU count and 10¹², or use the validated per-step logged
   rate. Take the arithmetic mean of these ten rates and separately the mean
   of the ten times in ms. Include slow steps. Do not substitute the peak,
   a reciprocal mean time, proxy rates or averages of overlapping log windows.
3. Report variability, peak allocated and reserved memory on the worst rank,
   and nonpadding and supervised tokens/s over the same window (sum of counts
   divided by sum of seconds). Identify global versus per-GPU rates. Record
   row count, conversation count, longest example, physical width, total
   nonpadding and supervised tokens, and fill = nonpadding / allocated slots.
   Label full-run and window counts separately. Investigate persistent warm-up
   or a single outlier deciding the winner before claiming an improvement.

## Write the card and PR description

Place `card.yaml` beside the model's `recipes/`. Use the [worked example](ergo-reference.md)
for structure. Populate the following from saved evidence.

- `title`, `summary`, `model` (HF ID and revision, architecture, minimum
  Transformers version), and `verification_environment` (container, actual
  dependency versions and tested commits). State the verified scope up front.
- Under `items.pretrain.<device>` and `items.sft_long_context.<device>` include
  `status`, `precision`, `enabled_features`, reproducible `command`, `metrics`
  and `expected_result`. Include topology, batches, lengths, data selection,
  initialization, packing and benchmark overrides. Replace private paths with
  documented inputs. Preserve the exact numeric fields `initial_loss`,
  `final_loss`, `last_10_steps_step_time_ms_avg` and
  `last_10_steps_model_tflops_per_gpu_avg` for each verified run.
- Mirror item statuses in `verification_index.training.<device>`, grouped by
  status. Track import and export by device under `verification_index.model_level`
  and corresponding `items` entries. Use `verified`, `unverified`, `unsupported`
  or `not_applicable`. Omit empty sections and null fields. Never substitute
  results from another workload or claim untested conversion commands passed.
- Parse the YAML. Cross-check index, factory names, overrides and numbers against
  logs and W&B. Revalidate the final recipe after moving tuned defaults into it.
  If behavior changed, remeasure. Keep experimental overrides out of defaults.

Draft a local PR description with the model scope, selected settings, baseline
and candidate comparisons, bottleneck evidence, reproduction inputs, validation
results and limitations. Keep private links in the internal run record. Report
both workload outcomes and remaining blockers. Publish only when requested.
