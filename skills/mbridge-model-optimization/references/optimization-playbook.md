# Choose a recipe and spend the tuning budget

## Build a feasible baseline

Start with the closest working recipe on the target hardware. Read its resolved
config, including [common defaults](../../../megatron/bridge/models/common/recipes/common.py).
Reuse the shared builders and keep two zero-argument factories in the model's
`recipes/<device>/<model_name>.py`. Verify the effective settings after all
overrides. A template may enable a different optimizer, data source or layout.

- Use BF16 Megatron FSDP v2 throughout. Set `ddp.use_megatron_fsdp=True`,
  `ddp.megatron_fsdp_version=2`, `ddp.data_parallel_sharding_strategy="optim_grads_params"`
  and `checkpoint.ckpt_format="fsdp_dtensor"`. Let MFSDP own optimizer shards
  and parameter gathers. Set `optimizer.use_distributed_optimizer=False` and
  `optimizer.overlap_param_gather=False`. Use FP32 main gradients and BF16
  gradient communication where validated. Check meta-device initialization
  and reset hooks for custom layers.
- Check the [container's MFSDP restrictions](../../../megatron/training/config/container.py).
  Use static CP. For grouped experts keep `moe_single_grouped_weight` and
  `moe_single_grouped_bias` false. Grouped GEMMs can still use per-expert
  parameters. Check the selected dispatcher, TE version and fusion requirements.
- Fix TP, PP and expert TP at 1 and disable sequence parallelism. For a world
  of W GPUs, dense DP = W / CP. Choose integer DP and an integer accumulation
  count = GBS / (DP × microbatch size). With offline packing, GBS counts rows.
  Start long-context runs at microbatch size 1. For MoE, EP must divide W and
  the routed expert count of every relevant layer. Expert DP = W / EP. EP
  does not multiply the dense world size. Use EP=1 for dense models.
- Choose the smallest CP that fits the target length. Check the per-layer
  backend, head dimensions, window, masks, precision and backward support.
  Ulysses (`cp_comm_type="a2a"`) normally needs both query and KV heads divisible
  by CP. With four KV heads prefer CP4 over CP8 for pure all-to-all. Consider
  ring (`"p2p"`) or `"all_gather"` if compatible. For hybrid models verify
  state exchange, position resets and packed boundaries in every layer type.
- Estimate per-rank bytes for dense and local expert weights, main parameters,
  gradients and moments using their actual shard groups. Add activations,
  materialized layers, prefetch, communication buffers, logits and workspace.
  Check the worst rank after optimizer state allocation and again on subsequent
  steps. An OOM on update two can invalidate a seemingly good first step.
  If no legal layout fits, report the limiting tensor or allocation and stop
  that workload. Keep the parallelism and GPU limits intact.

## Test the hypothesis cheaply

Build a seeded, explicitly initialized shallow proxy. Prefer one node. Retain
the real head dimensions, attention pattern, representative block cycle, expert
top-k and dispatch, activation, vocabulary constraints and media paths. Shrink
width or experts only where the test remains representative. Keep the target
sequence length for performance comparisons. A shorter diagnostic can isolate
a bug. It cannot predict long-context memory or throughput.

Run the [Phase 2 comparisons](../../mbridge-model-support/references/phase-2-training-verification.md)
with fixed inputs. Start with CP1 and CP4 where legal, then test the chosen
layout. Compare packed THD against independent BSHD examples. If THD is
unsupported, record why and qualify only a verified separate-example layout
when the workload permits it. A failed isolation check blocks that layout.
Never replace a required packed run with a different workload.

Check the limits of the [diagnostic tools](../../mbridge-model-support/references/running-training-verification.md).
Their layout capture uses a diagnostic optimizer. For native proxy resume,
keep `fsdp_dtensor` and use the native loader to compare named logical weights,
optimizer moments, counters and RNG with the control. The `torch_dist` tensor
comparison alone cannot establish MFSDP v2 continuity.

Then time the baseline. Include both forward and backward.
Compare max-rank timers and memory with the median. Use a short separate trace
if timings cannot distinguish compute from exposed communication or input wait.
Choose one row below from the evidence. Change one factor at a time where possible.

| Observed bottleneck | First targeted comparison |
| --- | --- |
| Loader stalls or idle GPUs before forward | Time batch retrieval separately. For offline packs, try smaller Parquet row groups (roughly a million tokens each as a starting point) or tune loader workers. Verify identical batches. |
| Activation peak or expensive recompute | With spare memory, replace full recompute with selective recompute of supported modules. Under pressure, try uniform full recompute over a small number of complete blocks. Count Hybrid layers per block. |
| CP communication dominates | Reduce CP if memory allows, or compare one supported communication mode at fixed CP. Preserve the logical batch when DP changes. |
| FSDP gathers overlap poorly or inflate the peak | Inspect outstanding gathers and unit boundaries. Adjust prefetch or communication unit size and remeasure peak memory and exposed time. |
| MoE all-to-all, small GEMMs or rank skew | Check tokens per expert and per rank. Try one adjacent legal EP or a supported grouped GEMM and flex dispatcher combination. Check MFSDP compatibility with grouped parameter storage. |
| Kernel launches or unfused pointwise work | Try supported TE fusions. Verify activation, bias, normalization and routing-weight order against unfused outputs and gradients. |

## Promote one candidate per workload

Keep input order, tokens, optimizer, precision, routing policy, world size and
measurement window comparable. Record any unavoidable changes. Rank valid
candidates by [sustained model TFLOP/s/GPU](benchmarking-and-card.md), checking
useful tokens/s, variance and memory headroom. Prefer the simpler baseline if
the gain is within run noise. Stop after the baseline and one or two targeted
alternatives per workload. Skip an alternative when evidence already suffices.

Promote the best supported configuration to the full architecture. Recheck
sharding, dispatch and memory at scale. Retry only for a specific failure or
a measured bottleneck that changes the decision. Avoid a Cartesian sweep or
an open-ended kernel project. Use lower precision or CUDA graphs only when
requested and qualify their numerical behavior separately.
