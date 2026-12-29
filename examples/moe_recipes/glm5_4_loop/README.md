# GB300 training performance for GLM-5.2 and a two-pass GLM-5.4-style Loop

For the GLM-5.4 text model with the released loop gates, start with the
[PP1 and Ring PP4 results](release/RESULTS.md) and [launch instructions](release/README.md).
The comparisons below document the earlier model and measurement windows.

This tracker compares a reproduction of the trained-indexer GLM-5.2 benchmark from
[PR #6944](https://github.com/NVIDIA/Megatron-LM/pull/6944) with a two-pass Loop
variant built on that model. “GLM-5.4-style” describes the loop and cache-sharing
design used in these experiments. Both benchmarks use the GLM-5.2 model dimensions
and train randomly initialized weights on mock data.

The integrated checkout includes the Loop implementation, performance changes and
the benchmark recipes. [Run a measured recipe](RUNNING.md) ·
[Model and parameter counts](#model-architecture-and-parameter-counts) ·
[Recomputation by run](#activation-recomputation-in-the-measured-muon-runs)

## Pipeline and data parallelism

The following runs use distributed Muon, MXFP8, Mixture-of-Kittens (MoK), TP1,
microbatch size 1, a trained indexer, seven multi-token prediction (MTP) depths,
mock packed data and forced expert load balancing. DP rows use PP1. The CP column
shows the configured group size and the size used by each document. The linked
W&B runs record the individual optimizer updates. Rates use the timing windows shown.
Loop trunk replay counts are ordered prelude / first core / second core / coda.
MTP replay counts show how many of the seven draft bodies and draft TV projections
run again during backward.

| Context | Model | Layout | GB300 GPUs | GBS | CP config / document | EP | Updates | s/step | Valid tok/s/GPU | Effective TFLOP/s/GPU | Trunk replay | MTP replay (body / projection) | W&B |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 4K | GLM-5.2 | PP4 | 256 | 2,048 | 64 / 1 | 64 | 13–32 | 12.428 | 2,555 | **890.08** | Selective RMSNorm | 0 / 0 | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm52-origin-256-4k-trained-469854) |
| 4K | Loop | PP7/VPP4 | 224 | 2,048 | 16 / 1 | 32 | 13–32 | 31.811 | 1,141 | **516.12** | 26/28/0/24 + LayerNorm | 0 / 0 | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/pp7-4k-ep32-dp2-g2048-muon-r1-470806) |
| 4K | Loop | DP | 256 | 2,048 | 16 / 1 | 64 | 13–32 | 29.199 | 1,087 | **492.00** | 26/28/28/24 | 7 / 7 | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/dp16-4k-256g-ep64-g2048-muon-l32-r1-470813) |
| 128K | GLM-5.2 | PP4 | 256 | 64 | 64 / 32 | 64 | 13–32 | 14.449 | 2,197 | **830.10** | Selective RMSNorm | 0 / 0 | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm52-origin-256-128k-trained-469854) |
| 128K | Loop | PP7/VPP4 | 224 | 64 | 16 / 16 | 32 | 5–12 | 32.598 | 1,113 | **542.99** | 26/28/28/24 | 7 / 7 | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/pp7-shifted-128k-ep32-dp2-g64-nsys-u13-r1-479849) |
| 128K | Loop | DP | 256 | 64 | 16 / 16 | 64 | 9–16 | 24.520 | 1,295 | **631.64** | 26/28/2/24 | 0 / 0 | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/gf-128k-g1-tail26-time-497932) |
| 1M | GLM-5.2 | PP4/VPP2 | 256 | 8 | 64 / 64 | 64 | 13–32 | 23.282 | 1,363 | **625.08** | 78/78 blocks | 7 / 0 | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm52-origin-256-1m-trained-469854) |
| 1M | Loop | PP7/VPP4 | 224 | 8 | 32 / 32 | 32 | 13–32 | 48.618 | 746 | **424.35** | 26/28/28/24 | 7 / 0 | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/pp7-1m-224-cp32-ep32-g8-tv-live-470808) |
| 1M | Loop | DP | 256 | 8 | 64 / 64 | 64 | 9–16 | 31.068 | 1,022 | **581.05** | 26/28/28/24 | 4 / 7 | [run](https://forge.coreweave.com/wandb/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/gf-1m-g1-head3-time-j500782-500782) |

At 4K, Loop PP7 processes 1,141 valid tokens/s/GPU and Loop DP processes 1,087.
Across the full allocation, DP finishes the same batch sooner (29.199 vs 31.811 s).
At 128K and 1M, Loop DP leads PP7 on both per-GPU throughput and step time.
These comparisons match GBS at each context length and use 224 GPUs for Loop PP7
and 256 for native PP4 and Loop DP.

<details>
<summary>GLM-5.2 DP reference on 256 GB300s</summary>

| Context | Model | Layout | GB300 GPUs | GBS | CP config / document | EP | Updates | s/step | Valid tok/s/GPU | Effective TFLOP/s/GPU | W&B |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4K | GLM-5.2 | DP | 256 | 2,048 | 64 / 1 | 64 | 13–32 | 15.023 | 2,114 | **736.34** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm52-pp1-cg-g1-256-4k-trained-482877) |
| 128K | GLM-5.2 | DP | 256 | 64 | 64 / 32 | 64 | 13–32 | 16.862 | 1,883 | **711.30** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm52-pp1-cg-g1-256-128k-trained-482877) |
| 1M | GLM-5.2 | DP | 256 | 8 | 64 / 64 | 64 | 13–32 | 21.292 | 1,491 | **683.49** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm52-pp1-kernel-256-1m-trained-483008) |

At 4K and 128K, DP uses full-iteration CUDA graphs and single-layer
recomputation (Megatron revision `75174a6145`). At 1M, DP uses eager execution,
chunked optimizer offload, bounded indexer scratch and chunked MTP vocabulary
projections (revision `cf631582ab`).

</details>

<details>
<summary>Loop PP4/VPP4 reference on 256 GB300s</summary>

| Context | Model | Layout | GB300 GPUs | GBS | CP config / document | EP | Updates | s/step | Valid tok/s/GPU | Effective TFLOP/s/GPU | W&B |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 128K | Loop | PP4/VPP4 | 256 | 64 | 64 / 32 | 64 | 5–12 | 27.429 | 1,157 | **564.66** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/pp4-core7777-128k-256g-cp64-doc32-ep64-dp1-g64-u13-r1-482487) |
| 1M | Loop | PP4/VPP4 | 256 | 8 | 64 / 64 | 64 | 13–32 | 41.510 | 765 | **434.89** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/pp4-vpp4-1m-cp64-ep64-g8-tv-live-r1-472770) |

At 128K, each physical rank handles seven core blocks per visit (revision
`5b89803625`). Timing ends before the update-13 profile. At 1M, PP4 retains MTP
output-head activations (revision `4b8d2371f5`).

</details>

## Model architecture and parameter counts

| Component | Trained-indexer GLM-5.2 | Two-pass GLM-5.4-style Loop |
|---|---|---|
| Unique parameters, including embeddings and MTP | 753,329,921,024 | 753,329,945,600 |
| Physical trunk | 78 attention/FFN blocks | Same 78 blocks split into prelude 1–26, shared core 27–54 and coda 55–78 |
| Trunk execution per sample | Blocks 1–78 once, 78 visits | Prelude → core → core → coda, 106 visits. Each core visit has its own learned residual gate. |
| Attention and indexer execution, including MTP | 85 attention calls, 22 fresh top-k selections | 113 attention calls, 22 fresh top-k selections. Core visit two reads visit one's sparse KV and indices and adds its own document-local 128-token KV window. |
| Seven-depth MTP | One physical draft block runs seven times. Depth one supplies latent KV and top-k to depths two through seven. | Same repeated draft block, sharing policy and detached output heads |

Both models use hidden size 6,144, 64 attention heads, vocabulary 154,880 and
separate input and output embedding matrices. MLA uses query/KV projection ranks
2,048/512, a 192-dimensional non-rotary plus 64-dimensional rotary query/key,
and a 256-dimensional value per head. The trained DSA indexer has 32 heads of
width 128 and selects up to 2,048 keys. Trunk blocks 1, 2, 3 and every fourth
block from 7 to 75 compute top-k. The first MTP depth supplies the 22nd selector.

The first three trunk blocks use dense SwiGLU FFNs of width 12,288. Each of
the other 75 and the single physical draft block has 256 routed experts
(top-8 per token) and one shared expert, with intermediate size 2,048.
The routed bank therefore has `76 × 256 × 3 × 6,144 × 2,048 = 734,439,407,616`
parameters. At TP1/PP1/EP64 the native and Loop runs respectively log
30,366,129,152 and 30,366,153,728 parameters on one rank. Adding the remaining
63/64 of the routed bank once gives the two unique totals above. Both totals
count the input embedding and the untied LM head once each. The extra 24,576
Loop parameters are the two gates, each with a 6,144-element RMSNorm scale and
a bias-free 6,144-to-1 projection. Each gate interpolates the incoming state and
that visit's core output with a learned per-token sigmoid weight.
[Native EP64 run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm52-pp1-cg-g1-256-4k-trained-482877) ·
[Loop EP64 run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/dp16-4k-256g-ep64-g2048-muon-l32-r1-470813)

The Muon runs use a constant learning rate of 1e-5, momentum 0.95, five
Newton–Schulz iterations, unit-RMS scaling with multiplier 0.2, weight decay
0.1, gradient clipping at 1.0 and zero attention/hidden dropout. The sparse
indexer loss coefficient is 0.01. The seven-depth draft objective uses
end-to-end total variation (TV) loss with weight 0.1.

## Useful FLOPs per valid token

| Context | Valid positions/document | Valid tokens/update | Native useful GFLOP/valid token | Loop useful GFLOP/valid token |
|---|---:|---:|---:|---:|
| 4K | 3,969 | 8,128,512 | 348.394 | 452.447 |
| 128K | 126,977 | 8,126,528 | 377.832 | 487.893 |
| 1M | 1,015,809 | 8,126,472 | 458.444 | 568.675 |

The runtime counts include the appended end-of-document prediction. Effective
TFLOP/s/GPU divides each model's useful forward and backward FLOPs by summed
optimizer-step wall time and physical GPU count. The numerator credits the
native model's one core visit and the Loop model's two required visits. Both
counts include attention, indexer training, experts, MTP and vocabulary
projections. Padding, activation replay, optimizer math and communication
contribute to elapsed time and earn zero useful FLOPs. Valid tokens/s/GPU
is the complementary measure of training data processed.

## Activation recomputation in the measured Muon runs

A trunk block contains one attention sublayer and one FFN sublayer. Loop trunk
counts below are replayed **block visits** in prelude / first core / second
core / coda order. Loop group widths count consecutive **hybrid sublayers** within
a local visit. Native GLM-5.2 uses the GPT decoder. MTP columns count the seven draft depths. Native CE computes the
main LM projection once. Linear CE recomputes that projection in backward.

| Context and recipe | Trunk block visits replayed | Checkpoint grouping or selective modules | Residual gate replay | MTP bodies replayed | Draft TV projections replayed | Main LM CE |
|---|---|---|---|---|---|---|
| [4K native PP4](https://github.com/NVIDIA/Megatron-LM/blob/79aef04012e67efa5de9161df0e5f9592bbb390d/examples/moe_recipes/glm5_2/gb300/mxfp8_THD4K_256GPU_TP1PP4EP64CP64_full_cg_mok.yaml) | 0 full blocks | Selective RMSNorm | — | 0 full bodies | 0 | Native |
| [4K Loop PP7](gb300/pp7_4k.yaml) | 26/28/0/24 | `CCnC` on each rank, width 4, plus selective LayerNorm | No | 0 full bodies | 0 | Native |
| [4K Loop DP](gb300/dp_4k.yaml) | 26/28/28/24 | Uniform, widths 8/4/4/4 | Yes | 1–7 | 1–7 | Linear |
| [128K native PP4](https://github.com/NVIDIA/Megatron-LM/blob/79aef04012e67efa5de9161df0e5f9592bbb390d/examples/moe_recipes/glm5_2/gb300/mxfp8_THD128K_256GPU_TP1PP4EP64CP64_full_cg_mok.yaml) | 0 full blocks | Selective RMSNorm | — | 0 full bodies | 0 | Native |
| [128K Loop PP7](gb300/pp7_128k.yaml) | 26/28/28/24 | `CCCC` on each rank, uniform widths 8/4/4/4 | Yes | 1–7 | 1–7 | Linear |
| [128K Loop DP](gb300/dp_128k.yaml) | 26/28/2/24 (80 total) | Uniform widths 4/4/4/4. Replay blocks 1–2 of the second core visit. | No | 0 | 0 | Linear |
| [1M native PP4/VPP2](https://github.com/NVIDIA/Megatron-LM/blob/79aef04012e67efa5de9161df0e5f9592bbb390d/examples/moe_recipes/glm5_2/gb300/mxfp8_THD1M_256GPU_TP1PP4EP64CP64_full_cg_mok.yaml) | 78 | Full uniform, `recompute_num_layers=1` (one GPT decoder block per group) | — | 1–7 | 0 | Native |
| [1M Loop PP7](gb300/pp7_1m.yaml) | 26/28/28/24 | `CCCC` on each rank, uniform widths 8/4/4/4 | Yes | 1–7 | 0 | Linear |
| [1M Loop DP](gb300/dp_1m.yaml) | 26/28/28/24 | Uniform, widths 8/4/4/4 | No | 1–4 | 1–7 | Linear |

In the PP7 plans, `C` checkpoints a visit and `n` keeps its activations.
The native 1M run, both long-context Loop PP7 runs and all three Loop DP runs
reuse the first forward's top-k inside activation replay. Those five Loop runs also
checkpoint the MoK forward context. The 4K Loop PP7 run leaves checkpoint
top-k reuse and MoK context checkpointing off. Recurrent sparse-KV and top-k sharing is enabled
in every Loop row. Draft TV projection replay and main LM projection replay
are separate decisions. The 1M PP7 run, for example, keeps all seven draft
outputs and recomputes the main LM projection.

### Native PP4 memory and checkpoint scope

The native 4K and 128K logs from job 469854 record `recompute_granularity=selective`,
`recompute_modules=['layernorm']` and an unset `recompute_method`. Both complete
32 updates without checkpointing a whole trunk or draft block. The selected modules
are standalone RMSNorms before attention and before MoE. The dense FFN's input
norm is fused with FC1. Operator-internal work is accounted for separately.
For example, the trained MXFP8 DSA indexer recomputes scores for already selected
keys for its auxiliary loss. The native 128K update-13 profile contains these
score kernels and preserves the forward top-k selection.
[Native model and layout](../glm5_2/README.md#workloads) ·
[Indexer loss implementation](https://github.com/NVIDIA/Megatron-LM/blob/75174a6145962d13d2f9d00339926487ac097791/megatron/core/transformer/experimental_attention_variant/dsa_cudnn_kernels.py#L1944-L1987) ·
[128K profile run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm52-tracker-256-128k-trained-nsys-u13-472187)

| Context | CP per document | Padded positions per rank per microbatch | Peak allocated / reserved (GiB) |
|---|---:|---:|---:|
| 4K | 1 | 4,096 | 213.98 / 218.25 |
| 128K | 32 | 4,096 | 233.95 / 245.88 |
| 1M | 64 | 16,384 | 159.26 / 178.76 |

Memory values are cumulative PyTorch peaks reported after update 32, maximized
across all 256 ranks. At 128K, PP0–PP3 own 22/24/24/8 trunk blocks, with all
seven MTP depths on PP3. Their allocated peaks were 233.95/211.22/170.77/93.56 GiB.
The recipe disables optimizer CPU offload and fine-grained activation offload.
The 224-GPU Loop PP7 row uses CP16 and processes 8,192 padded positions locally.
With all four visits checkpointed its observed peak allocation was 87.22 GiB.
That measurement leaves the minimum replay needed on this topology open.
[Native PP4 timing run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm52-origin-256-128k-trained-469854) ·
[Loop PP7 run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/pp7-shifted-128k-ep32-dp2-g64-nsys-u13-r1-479849)

## Recipe details and follow-up measurements

- **Native GLM-5.2.** PP4 uses full-iteration CUDA graphs and selective LayerNorm
  recomputation at 4K and 128K. At 1M it uses two virtual stages and uniform
  single-layer recomputation.
  [Native benchmark recipes](https://github.com/NVIDIA/Megatron-LM/blob/75174a6145962d13d2f9d00339926487ac097791/examples/moe_recipes/glm5_2/README.md)
- **Loop PP7/VPP4.** All three lengths keep each core block on the same physical
  rank for both visits so the second visit can reuse its sparse KV and top-k indices.
  At 128K, shifting work from the last pipeline stage to earlier stages raised
  effective TFLOP/s/GPU from 435.35 to 542.99 (+24.7%) over updates 5–12.
  Update 13 was reserved for Nsight. All 13 updates and seven stage captures
  completed before the job hung during process-group teardown and was stopped.
  [128K original layout](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/pp7-128k-ep32-dp2-g64-muon-nsys-u13-r1-472002) ·
  [128K tuned layout](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/pp7-shifted-128k-ep32-dp2-g64-nsys-u13-r1-479849)
- **Loop DP.** The 128K Muon row replays 26/28/2/24 trunk blocks in prelude,
  core visit one, core visit two and coda order. At 1M, the Muon row replays
  26/28/28/24 trunk blocks, MTP bodies 1–4 and seven MTP vocabulary projections.
  It offloads 75% of eligible optimizer state. Earlier 32-update runs reached
  607.84 at 128K and 579.82 at 1M on the same GPU counts and batches.
  [128K earlier DP](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/dp16-128k-256g-ep64-g64-muon-l32-r1-470813) ·
  [1M earlier DP](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/dp4-1m-256g-ep64-g8-muon-h75-l32-r2-470813)

### 128K distributed AdamW and ZeRO-3

All three rows use 256 GPUs, CP16, EP64, GBS64 and the same number of valid tokens.
Counts give outer trunk replay per example, in prelude / core one / core two / coda
order. The timing window is updates 9–16. The peak is the maximum PyTorch allocation
across all ranks over the run.

| Wrapper | Trunk replay | MTP body / vocabulary projection replay | s/step | Valid tok/s/GPU | Effective TFLOP/s/GPU | Peak allocated (GiB/GPU) | W&B |
|---|---|---|---:|---:|---:|---:|---|
| Distributed AdamW DDP | 26/28/28/24 | 0 / 4 | 24.192 | 1,312 | **640.21** | 252.53 | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/z3mok-128k-ddp-fix-sel-t4body0-498032) |
| ZeRO-3 | 26/28/28/24 | 0 / 4 | 32.462 | 978 | **477.11** | 116.04 | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/z3mok-128k-fsdp-fix-sel-t4body0-498032) |
| ZeRO-3 | 26/0/0/24 | 0 / 0 | 27.022 | 1,175 | **573.15** | 253.94 | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/z3mok-128k-fsdp-fix-sel-edge-498052) |

The first two rows share an allocation and replay policy. ZeRO-3 reaches 573.15
with activations retained for both core visits and all MTP vocabulary projections.
DDP with that same 50-block replay policy
exhausted memory during the first forward on physical block 29. A CP32/DP8 comparison
against the 640.21 DDP row is pending. [DDP 50-block capacity run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/z3mok-128k-ddp-fix-sel-edge-498052)

## Validation

On the combined implementation, a GB300 job passed 87 tests for replay selection,
shared-KV gradients, PP7 layer placement and head transport, MoK/FSDP configuration
and packed document alignment (job 538575). It skipped one CPU/Gloo-only case.
A separate GB300 job passed all three native DSA forward/backward comparisons,
covering baseline, sparse-KV/top-k reuse, and reuse with per-visit checkpoint
grouping (538567). The original shifted layout also passed a seven-rank loss/gradient
check (479850). The original ZeRO-3 parity run compared 191 parameters per rank
against DDP over two optimizer updates on eight ranks (497960).
[Gradient validation](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm-selector-storage-20261201)

## Integration stack and measured revisions

The stack extends the GLM-5.2 implementation and GB300 recipes from
[PR #6944](https://github.com/NVIDIA/Megatron-LM/pull/6944). Its head at
`79aef04012` is an ancestor of this code. The original W&B timings come
from the measured revisions listed below. The combined checkout packages the
paths used by those experiments and the recipes that select them.

| Area | Changes included in this checkout |
|---|---|
| Two-pass model and fixed ring | The shared core, first-visit sparse KV and index selection, recurrent local window, packed CP support and native MoK activation checkpointing are in the [Loop integration](https://github.com/jingqiny-99/Megatron-LM/tree/9e360b3cb88e02588a3678fc3fe384d581c12c03/megatron/core/transformer/loop). |
| Long-context memory | Grouped per-visit replay, optimizer offload storage, compact expert gradients, and opt-in host staging of draft teacher logits or selected DSA scores. [Loop stack](../../../megatron/core/transformer/loop/hybrid_stack.py) · [Optimizer](../../../megatron/core/optimizer/cpu_offloading) |
| 128K PP7 | Shifted trunk placement, penultimate-stage MTP and the two-stage output path move work earlier in the pipeline. [Layout](../../../megatron/core/transformer/loop/ring_pp.py) · [Head transport](../../../megatron/core/transformer/loop/shifted_heads_p2p.py) |
| Loop DP | Per-visit block selection and separate MTP body, draft TV projection and gate checkpoint policies. Repeated MTP checkpoints preserve selected scores and release replay KV after consumption. [Replay policy](../../../megatron/core/transformer/loop/recompute_plan.py) · [MTP](../../../megatron/core/transformer/multi_token_prediction.py) |
| 128K ZeRO-3 | Native MXFP8 MoK parameter ownership and backward gathers under Megatron-FSDP. Static CP and dynamic CP share the same packed-document padding for the paired AdamW measurements. [FSDP adapter](../../../megatron/core/distributed/fsdp/mcore_adapter_v1.py) · [MoK runtime](../../../megatron/core/transformer/moe/megakernel/mok/runtime.py) |

| Measurement | Measured Megatron revision |
|---|---|
| GLM-5.2 PP4 | `75174a6145` |
| Loop 4K and 1M PP7, 4K DP, earlier 128K DP | `4b8d2371f5` |
| Loop 128K tuned PP7 | `672306c1b0` |
| Loop 128K Muon DP | `cf1e757662` |
| Loop 1M tuned Muon DP | `21bb3002ad` |
| Loop 128K AdamW and ZeRO-3 | `5055ee0d5a` |
| Loop earlier 1M DP | [`41009cbb1e`](https://github.com/jingqiny-99/Megatron-LM/commit/41009cbb1e2fb140f7b660e0ecda0d863c540084) |
