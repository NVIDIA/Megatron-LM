# GLM-5.4 text training on GB300 GPUs

[Setup and launch](README.md) · [43 measured commands](measurements.csv) · [1M stage data](pp4_stages.csv) · [Load across nine EPCO configurations](pp4_balance.csv)

**At GBS8, PP1 with four replicas was faster than the measured PP4 runs.** PP1 reached 715.83 useful TFLOP/s/GPU at 1M with 17 retained R2 blocks. For more memory headroom, 16 retained blocks gave 713.99 against a same-allocation 700.30 control. The highest PP4 result was 625.67. The two schedules have different dense sharding, graph mode and activation policies.

## Matched backend comparisons on 256 GB300 GPUs

Each row ran MoK and then EPCO on the same placement. Other rows used separate allocations. All values are per GPU. The last three numeric columns give MoK and EPCO in that order.

| Context | GBS | Document CP | Schedule | Run | Median useful TF | Pooled useful TF | Peak device GiB |
|---|---:|---:|---|---:|---:|---:|---:|
| 4K | 2,048 | 1 | PP4 Balance | 1017596 | 916.26 / 894.65 | 911.52 / 887.16 | 248.75 / 256.25 |
| 4K | 2,048 | 1 | PP1 GTP8 | 1017597 | 900.65 / 832.14 | 893.60 / 834.03 | 242.16 / 249.00 |
| 128K | 64 | 32 | PP4 Margin | 1018600 | 894.60 / 916.69 | 892.57 / 911.36 | 262.93 / 269.18 |
| 128K | 64 | 32 | PP1 GTP8 | 1017599 | 821.53 / 862.18 | 816.74 / 845.85 | 266.61 / 273.93 |
| 1M | 8 | 64 | PP4 GTP1 | 1107227 | 541.13 / 625.29 | 540.63 / 624.08 | 244.33 / 272.54 |
| 1M | 8 | 64 | PP1 GTP32 | 1113147 | 684.37 / 699.97 | 682.23 / 696.02 | 224.87 / 234.42 |

PP counts physical pipeline stages. DP counts replicas. EPCO is the Transformer Engine fused MoE backend. The dynamic CP pool can contain more than one document, so the table gives each document's CP degree. At 1M, one CP64 group holds one document at a time and there are four 64-GPU domains. PP1 assigns the domains to replicas. PP4 assigns them to stages.

The two schedules run the same 26 + 28 × 2 + 24 trunk visits, with a trained indexer and seven shared MTP visits. The released gate evaluates a biased scalar projection after parameter-free RMS normalization. These experiments use mock THD input and forced expert balancing. The indexer uses MXFP8 selection, BF16 weight projection output and no Hadamard rotation. Latent RMSNorm epsilon is 1e-6. These are throughput recipes. They do not certify convergence or reference-model parity.

Each measurement includes all 20 updates from 13 through 32, including GC and slow steps. Compute useful rates from valid-token forward and backward work. Exclude padding and replay from the numerator and include the whole optimizer update in the denominator. Median TF is the median of the individual rates. Pooled TF is total work over total time. U33 profiles are separate. The measured runs used the experiment snapshots from which these implementations were integrated. The launcher reproduces their model options without the instrumentation that collected the original counters.

## Scaling the global batch at 1M

[Commands and memory](batch_scaling.csv) · [All timed updates](batch_steps.csv) · [PP4 stage data](batch_stages.csv) · [PP4 schedule model](batch_bubble.csv)

Loop GTP (PP1, GTP32, EPCO, 16 retained R2 blocks) used the same 256 GPUs for all three arms in run 1134058. The order was 8, 32, 16. Each replica runs a forward and a backward before moving on to the next microbatch. The maximum number of unfinished microbatches was one per replica at every batch size.

| GBS | MB per replica | Median s | Useful TF/GPU | Pooled TF/GPU | Valid tokens/s/GPU | Device GiB | Pinned GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 2 | 25.65025 | 703.78 | 701.18 | 1,237.57 | 273.97 | 31.92 |
| 16 | 4 | 48.83985 | 739.23 | 736.50 | 1,299.92 | 273.76 | 31.92 |
| 32 | 8 | 96.53215 | 748.02 | 746.05 | 1,315.38 | 273.85 | 31.92 |

Relative to GBS8, the median increased 5.04% and 6.29% at GBS16 and GBS32. Both larger batches used less time per sample in all 20 matching update positions. Each update processes more tokens, so this measures throughput under different optimizer batch sizes. We scale useful work with GBS. No pipeline bubble is present in this schedule.

In the separate U33 profiles the four sampled ranks averaged 0.727, 0.725 and 0.732 seconds in the longest FP32 gradient AllReduce. The interval from the first optimizer kernel through the last update kernel was about 0.65 seconds at each GBS. These costs occur once per update. The total device span after the final backward kernel averaged 1.868, 1.524 and 1.530 seconds respectively. The intervals overlap and should not be added. Each of the twelve traces independently verified sequential forward and backward order.

Ring PP4 used two allocations with the same 21-visit layout as 1127107. The GBS8 controls reached 623.60 and 625.92 TF. The original GBS16 and GBS32 arms both failed at U4 graph capture on stages 2 and 3. Those arms have no timed result or U33 report. Each additional microbatch increased end-of-update allocation on S2 and S3 by approximately 1,849 and 2,489 MiB. The original split MTP implementation attached KV and selection data to cached packed input metadata. The new implementation gives each MTP invocation and its checkpoint closures a private view while retaining the CP layout tables. The two original controls in the CSV predate this lifetime change.

### Ring PP4 after the split MTP fix

Both arms of 1135616 used the same allocation and retained 21 of 106 trunk visits. Each link contains a W&B mirror of the original training log. These commands had been sealed before native tracking was added. All 33 logged updates were checked against stdout. U33 is excluded from throughput.

| GBS | Median s | Median useful TF/GPU | Pooled TF/GPU | Device GiB | Peak in-flight IDs | U33 bubble s | Bubble % | Bubble ms/MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [8](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm54-pp4-1m-epco-g8-live21-mtpscope-1135616-b8) | 30.14080 | 598.92 | 598.87 | 271.71 | 8 | 4.585 | 15.55 | 573.1 |
| [16](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm54-pp4-1m-epco-g8-live21-mtpscope-1135616-b16) | 57.02605 | 633.12 | 632.07 | 274.06 | 8 | 5.564 | 9.91 | 347.7 |

Doubling the batch improved median throughput by 5.71%. Absolute bubble time grew with the longer step, while bubble per microbatch fell 39.3%. Here bubble is the elapsed schedule window through the final stage entering gradient synchronization minus mean stage task service. The peak number of simultaneous logical visits on S0–S3 stayed 19/17/15/13. The peak number of retained decoder applications stayed 24/20/20/16. The pinned activation peak stayed 47.88 GiB per rank.

The original S2 and S3 end-of-update allocations grew by about 1,849 and 2,489 MiB per additional microbatch. Both slopes fell to about 57 MiB. At GBS16 the observed reduction was 28 and 38 GiB respectively. S0 became the limiting stage. The GBS8 control here was slower than the two earlier controls. Its U33 trace includes long dispatch and CP reduction events on S1. Placement also changed. The cross-allocation comparison cannot isolate a performance effect of the fix.

### Ring PP4 at GBS32

With 21 retained trunk visits, the [GBS8 control](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm54-pp4-1m-epco-g8-live21-mtpscope-1135618-b8) in run 1135618 measured 620.20 TF. The [GBS32 arm](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm54-pp4-1m-epco-g8-live21-mtpscope-1135618-b32) failed on S0 at U4. Backward had completed. The optimizer needed another 192 or 384 MiB for a Muon Newton–Schulz update. This failure was on a different stage from the two original MTP allocation failures. The two W&B histories for 1135618 are training-log mirrors.

Run 1148600 retained one fewer R2 block on S0, moving from 21 to 20 retained visits and from 85 to 86 full replays. Both arms used the same 256 GPUs, GTP8, CP64, EP64, MoE offload, selective LayerNorm and MLA recomputation, backward KV prefetch and native W&B. All 33 updates per arm were checked against the uploaded history. The throughput window remains U13–32.

| GBS | Median s | Median useful TF/GPU | Pooled TF/GPU | Device GiB | Peak in-flight IDs | U33 bubble s | Bubble % | Bubble ms/MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [8](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm54-1m-pp4-gtp8-live20-s0r2x1-epco-gbs8-1148600-2ad8bbfd7a30) | 29.07250 | 620.93 | 619.28 | 261.76 | 8 | 4.024 | 14.13 | 503.0 |
| [32](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm54-1m-pp4-gtp8-live20-s0r2x1-epco-gbs32-1148600-f34090e3017b) | 106.30830 | **679.23** | 678.94 | 269.56 | 8 | 6.171 | 5.87 | 192.8 |

Median throughput increased **9.39%** and the PP4 gap to the separately measured Loop GTP runs narrowed from **11.77% to 9.20%**. The earlier GBS16 arm used a different retention policy and allocation. Compare each larger batch with its own control. The maximum allocated memory rose from 191.82 to 196.53 GiB. Pinned storage peaked at 39.90 GiB per rank at both sizes. All four stages reached eight distinct outstanding microbatch IDs. Peak concurrent visits stayed at 19/17/15/13, with 20/20/20/16 retained block applications.

In the U33 traces, the time above the busiest stage stayed nearly constant at 2.900 and 2.925 s. The average bubble per microbatch fell 61.7%. S2 service per microbatch was 3.197 and 3.194 s. S2 accounted for 90.7% of the critical path at GBS32. It had 2.298 s of exposed SendRecv, of which 2.043 s was estimated to precede peer readiness. The previous GBS8 trace predicted 105.797 s for GBS32. The unprofiled median was 0.511 s slower. These trace estimates use one CP lane on each stage and do not represent all GPUs.

## Capacity and time at 1M with GBS8

| Run | Schedule and backend | Retained / 106 | Full replays | Median TF | Median s | Peak device GiB |
|---|---|---:|---:|---:|---:|---:|
| 1122553 | PP1 EPCO control | 0 | 106 | 700.30 | 25.77770 | 234.42 |
| 1122553 | PP1 EPCO, live R2 | 16 | 90 | 713.99 | 25.28330 | 273.98 |
| 1126338 | PP1 EPCO, live R2 | 17 | 89 | 715.83 | 25.21835 | 276.52 |
| 1127107 | PP4 EPCO, highest throughput | 21 | 85 | 625.67 | 28.85240 | 271.25 |
| 1130497 | PP4 EPCO, most retained | 24 | 82 | 624.69 | 28.89770 | 272.55 |
| 1118561 | PP4 MoK, 131,072-row macrobatch | 12 | 94 | 602.90 | 29.94210 | 259.88 |
| 1128142 | PP4 MoK, most retained | 49 | 57 | 560.37 | 32.21455 | 276.51 |

The R2 variants combine activation offload, local KV storage and one-ahead CP prefetch. Retaining 16 blocks improved the matched median by 1.96% with 3.57 GiB of nominal headroom. The 17-block run used a different allocation and had 1.03 GiB left. The 0.26% difference between these results is smaller than the variation across steps. An 18-block trial passed five updates, then ran out of memory on update 13 in the longer run.

PP4 uses the Margin split, three physical chunks per stage and four logical traversals. The two core passes share parameters. Multiple forward activations can remain live until their backwards run. Full replays count the original trunk visits per microbatch and exclude gate and draft replay. Retaining a visit can still entail selective norm and query projection recomputation. Across the measured cuts, PP4 with EPCO retained up to 24 visits. The 25-visit cut failed on stages 0–2 at capture. PP4 with MoK retained 49 visits. A 50-visit cut failed on stage 3, which had the same retention count as in the 49-visit trial. These are feasibility observations for the tested allocations.

Full replay count alone does not explain the PP4 slowdown. At the best PP4 EPCO point the model replayed four fewer trunk visits per microbatch than at the highest PP1 point. Reducing PP4 replay even further with MoK did not yield a faster end-to-end configuration. The distribution of the work and time spent waiting for other stages matter.

## Pipeline exposure

For 1127107, these are measured seconds on ranks 0, 64, 128 and 192 in the U33 graph. S0–S3 are stages of **one PP4 run**. The last column estimates how much of the exposed time elapsed before a matching primary endpoint began work on its peer.

| Stage | Work outside P2P before gradient sync | SendRecv sum | SendRecv union | SendRecv exposed | GPU idle | Estimated early wait |
|---|---:|---:|---:|---:|---:|---:|
| S0 | 23.784 | 10.300 | 8.837 | 4.397 | 0.042 | 3.963 |
| S1 | 24.629 | 6.333 | 5.060 | 3.074 | 0.063 | 2.854 |
| S2 | 25.187 | 6.858 | 5.655 | 2.180 | 0.101 | 1.994 |
| S3 | 23.165 | 20.079 | 12.488 | 3.655 | 0.053 | 3.041 |

The sum counts overlapping streams repeatedly. Union counts each instant once. Exposed means SendRecv was running without any other recorded GPU operation, including copies. It includes waits and protocol work. It cannot be summed across concurrent stages or converted directly to a speedup. [The SQLite tool](pp_exposure.py) reproduces these per-device intervals. The gradient synchronization tail begins at the first of the independently verified final DDP reductions.

The peer estimate additionally pairs forward and backward endpoints by traversal and microbatch, fits constant clock offsets subject to paired kernel overlap and excludes auxiliary traffic. It counts only intervals in which all active primary endpoints are early. On S2 the feasible range is 1.951–2.047 s, including 1.994 s at the fitted alignment. The S2 exposure was about 1.079 s during fill, 0.141 s during steady operation and 0.961 s during drain. This suggests that the steady-state wire transfer itself accounts for little of the observed exposure.

S2 is 0.996 s above the four-stage average and 2.022 s above S3 before gradient synchronization. It has the greatest non-P2P workload in eight of nine EPCO traces. A dependency model puts the most critical-path task service on S2 in all nine. The 5+2 MTP split places five draft visits there. Study shifting work from S2 toward S3, subject to activation headroom and draft transfer costs. The observations cannot establish a unique slowest rank across 256 GPUs.

## Isolated comparisons

- **MoK macrobatch (1118561).** With the PP4 GTP4 3/3/4/2 layout, changing 16,384 to 131,072 rows improved the median from 538.14 to 602.90 (+12.03%). It raised peak device usage by 19.53 GiB. The main backward kernel fell from 23.87 to 11.83 ms per invocation. The outer checkpoint count stayed fixed. Expert routing padding can still require a partial extra macrobatch.
- **EPCO reservation (1118589).** At PP1 GTP32, reserving 0/8/16/32 SMs gave 701.75/695.41/693.12/686.96 TF with a common 234.42 GiB peak. Transport retained 32 CTAs in each direction, while reservation also changed reduction and GEMM launch geometry. The GTP overlap with EPCO averaged about 18 ms at both endpoints. The EPCO kernel union grew by 590 ms, close to the 554 ms change in median step time.
- **Selective checkpoints (1113107).** At PP4 GTP8 with 16 retained visits and MoK, selective recomputation reduced peak usage from 260.35 to 234.84 GiB and changed median throughput from 533.53 to 538.73 TF. Adding local KV prefetch reduced the peak to 220.10 GiB and throughput to 531.85 TF.
- **EPCO KV prefetch (1113632).** With the same live counts, the median went from 624.08 to 623.97 TF while the peak fell from 264.98 to 251.23 GiB. In both KV experiments the original differentiable gather still owns the single dKV reduction.

## 128K Ring PP7 on 224 GB300 GPUs

[1143281 on W&B](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm54-pp7-128k-epco-1143281-t2) · [All updates](pp7_128k_updates.csv) · [Stage measurements](pp7_128k_stages.csv) · [Launch](README.md#128k-ring-pp7)

With 64 samples per update, Ring PP7 reached **782.37 useful TFLOP/s/GPU** (779.09 pooled), 22.62395 s median, 22.71935 s mean and 359,200 valid tokens/s across the allocation (357,692 pooled). The step-time CV was 1.46%. The 20 timed updates include GC. U33 was profiled separately. The 256-GPU PP4 reference, 1018600, measured 916.69 TF and a 16.89530 s median. These schedules differ in GPU count, expert ownership, topology, checkpointing and draft placement.

The initial nonuniform core partition with MTP 3+4 and LayerNorm recomputation failed at U4 during CUDA graph capture. Seventy-seven ranks reported memory allocation errors on stages 1, 2 and 3. The [first run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm54-pp7-128k-epco-1140843-t1) logged three completed updates to stdout. Two reached W&B before the crash. The successful run changed both placement and selective recomputation. It cannot isolate the effect of either change.

**No whole-block replay was needed.** The final layout uses four core blocks on every stage, coda 4/3/4/4/6/3/0 and MTP 6+1, with selective LayerNorm and MLA query recomputation. The seven lane-zero traces contain 7,232 DSA forwards and 7,232 backwards, matching 64 × (106 trunk + 7 MTP). Direct query RoPE runs twice per forward and its gradient once. The traces show 7,040 EPCO calls in each direction. The backend checks that the EP group is bootstrapped with dropping disabled. No overflow or fallback was observed. This run did not record every routing histogram.

| Stage | Rank | Peak MB IDs | Peak open visits | Device GiB | Service s | Exposed P2P s | Early s | Critical share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 | 0 | 16 | 37 | 230.09 | 15.304 | 7.063 | 6.928 | 0.82% |
| S1 | 32 | 16 | 35 | 254.08 | 15.674 | 6.079 | 5.759 | 0.74% |
| S2 | 64 | 16 | 33 | 262.51 | 16.765 | 4.640 | 4.388 | 0.95% |
| S3 | 96 | 16 | 31 | 252.62 | 16.721 | 5.100 | 3.713 | 0.58% |
| S4 | 128 | 16 | 29 | 246.07 | 18.527 | 3.076 | 1.843 | 1.10% |
| S5 | 160 | 16 | 27 | 237.23 | 21.016 | 0.572 | 0.460 | 67.79% |
| S6 | 192 | 16 | 25 | 228.36 | 21.148 | 0.761 | 0.685 | 27.78% |

In the U33 model, 3,584 tasks and 3,456 matched primary messages span 21.679 s before final gradient synchronization. Mean task service was 17.879 s. Estimated bubble was **3.800 s (17.53%)**, including 3.268 s of maximum stage service above the mean and another 0.531 s above the busiest stage. The same calculation on 1018600 gave 5.64%. The per-stage service estimates include work and gaps inside a task. P2P exposure is an interval measurement and can overlap the service estimate. They should not be summed.

S5 and S6 accounted for 95.57% of the observed critical path. S0 had the most exposed SendRecv time. Approximately 6.93 of its 7.06 s occurred before the matching peer had entered its primary operation. The slow end of the pipeline explains the long waits better than a bandwidth estimate based on the S0 kernel durations. The projected median was 22.431 s, within 0.193 s of the measurement. The model placed too much critical work on S5 and too little on S6. Maximum allocated, reserved and total device memory were 178.39, 248.71 and 262.51 GiB respectively. They need not peak on the same GPU.

## Validation and limitations

The 256-GPU measurements came from the corresponding experiment snapshots. During integration we checked the rendered training arguments against 51 archived commands, recomputed the 43 time series in the table from complete logs and exercised 32 configurations through the Megatron argument parser and validation functions.

Smaller runs exercised the native training code. A 32-GPU PP1 test completed five MoK updates with graph replay and three eager EPCO updates. A 16-GPU PP4 test completed five EPCO updates and a separate four-stage profile, including graph capture and replay. These tests used reduced parallel degrees. They check integration and do not independently reproduce 256-GPU throughput.

The 1M EPCO path saves the dispatch handle and offsets with the activation rows for non-reentrant checkpoint replay. With unchanged expert counts, dispatch may still reorder tokens within each expert. Reusing the original handle for reordered activations can silently corrupt the backward pass. A fixed-input GPU comparison checked both activations and gradients.

The scheduler recorded 1113147 as failed when an early postprocessor treated the name of a zero-valued NaN counter as an error. All six execution steps completed and a corrected check passed on the original logs. Mixed-capacity runs 1122553 and 1128142 also finished their reported arms successfully before or after a separate arm ran out of memory. The measurements table includes only complete runs that passed the training and profile checks.
