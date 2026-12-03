# GB300 training performance for GLM-5.2 and a two-pass GLM-5.4-style Loop

This tracker compares a reproduction of the trained-indexer GLM-5.2 benchmark from
[PR #6944](https://github.com/NVIDIA/Megatron-LM/pull/6944) with a two-pass Loop
variant built on that model. “GLM-5.4-style” describes the loop and cache-sharing
design used in these experiments. Both benchmarks use the GLM-5.2 model dimensions
and train randomly initialized weights on mock data.

## Pipeline and data parallelism

The following runs use distributed Muon, MXFP8, Mixture-of-Kittens (MoK), TP1,
microbatch size 1, a trained indexer, seven multi-token prediction (MTP) depths,
mock packed data and forced expert load balancing. DP rows use PP1. The CP column
shows the configured group size and the size used by each document. The linked
W&B runs record the individual optimizer updates. Rates use the timing windows shown.

| Context | Model | Layout | GB300 GPUs | GBS | CP config / document | EP | Updates | s/step | Valid tok/s/GPU | Effective TFLOP/s/GPU | W&B |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4K | GLM-5.2 | PP4 | 256 | 2,048 | 64 / 1 | 64 | 13–32 | 12.428 | 2,555 | **890.08** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm52-origin-256-4k-trained-469854) |
| 4K | Loop | PP7/VPP4 | 224 | 2,048 | 16 / 1 | 32 | 13–32 | 31.811 | 1,141 | **516.12** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/pp7-4k-ep32-dp2-g2048-muon-r1-470806) |
| 4K | Loop | DP | 256 | 2,048 | 16 / 1 | 64 | 13–32 | 29.199 | 1,087 | **492.00** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/dp16-4k-256g-ep64-g2048-muon-l32-r1-470813) |
| 128K | GLM-5.2 | PP4 | 256 | 64 | 64 / 32 | 64 | 13–32 | 14.449 | 2,197 | **830.10** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm52-origin-256-128k-trained-469854) |
| 128K | Loop | PP7/VPP4 | 224 | 64 | 16 / 16 | 32 | 5–12 | 32.598 | 1,113 | **542.99** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/pp7-shifted-128k-ep32-dp2-g64-nsys-u13-r1-479849) |
| 128K | Loop | DP | 256 | 64 | 16 / 16 | 64 | 9–16 | 24.520 | 1,295 | **631.64** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/gf-128k-g1-tail26-time-497932) |
| 1M | GLM-5.2 | PP4/VPP2 | 256 | 8 | 64 / 64 | 64 | 13–32 | 23.282 | 1,363 | **625.08** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/glm52-origin-256-1m-trained-469854) |
| 1M | Loop | PP7/VPP4 | 224 | 8 | 32 / 32 | 32 | 13–32 | 48.618 | 746 | **424.35** | [run](https://wandb.ai/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/pp7-1m-224-cp32-ep32-g8-tv-live-470808) |
| 1M | Loop | DP | 256 | 8 | 64 / 64 | 64 | 9–16 | 31.068 | 1,022 | **581.05** | [run](https://forge.coreweave.com/wandb/megatron-core-moe-dev/jingqiny-glm54-loop-gb300/runs/gf-1m-g1-head3-time-j500782-500782) |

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

## Model and FLOPs accounting

The native trunk has 78 blocks. Loop runs blocks 1–26 once, 27–54 twice with
shared weights, and 55–78 once, for 106 trunk block visits per example.
The second core visit reuses the first visit's sparse KV and selected top-k indices
and computes its own sliding-window KV. Including MTP, the native and Loop
models execute 85 and 113 attention blocks respectively. Both execute 22 index
selectors per example.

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

## Source revisions

The [public Loop integration branch](https://github.com/jingqiny-99/Megatron-LM/tree/9e360b3cb88e02588a3678fc3fe384d581c12c03)
documents the starting implementation. The experiments used multiple integration
builds. Several measured revisions are available only in the benchmark workspace.

| Measurement | Measured Megatron revision |
|---|---|
| GLM-5.2 PP4 | `75174a6145` |
| Loop 4K and 1M PP7, 4K DP, earlier 128K DP | `4b8d2371f5` |
| Loop 128K tuned PP7 | `672306c1b0` |
| Loop 128K Muon DP | `cf1e757662` |
| Loop 1M tuned Muon DP | `21bb3002ad` |
| Loop 128K AdamW and ZeRO-3 | `5055ee0d5a` |
| Loop earlier 1M DP | [`41009cbb1e`](https://github.com/jingqiny-99/Megatron-LM/commit/41009cbb1e2fb140f7b660e0ecda0d863c540084) |
