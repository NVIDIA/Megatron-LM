# Megatron Core MoE

Megatron Core MoE is a production-ready stack for training large-scale Mixture-of-Experts models, built on the Megatron Core framework. It provides foundational architecture, performance optimizations, and best practices that guide MoE development across the industry.

## What's New
For the latest features and architectures, please refer to the [MCore dev roadmap](https://github.com/NVIDIA/Megatron-LM/issues/1729).

### 🔥 [MCore dev] (2026/01)
- 🚀 Pipeline-aware fine-grained activation offloading
- 🚀 Qwen3-Next model support
- 🚀 DeepSeek-V3.2 model support
- 🚀 Muon and Layer-wise distributed optimizer
- 🚀 CUDA Graph support with fine-grained scopes

### 🔥 [MCore v0.15] (2025/11)
- 🚀 Add HybridEP backend to Flex Dispatcher(GB200, B200, H100 supported)
- 🚀 Support FSDP with EP for MoE models

### 🔥 [MCore v0.14] (2025/09)
- 🚀 Batch-level overlapping to hide EP-A2A communication (--overlap-moe-expert-parallel-comm --delay-wgrad-compute)
- 🚀 FP8 support for Fine-grained Recomputations
- Router fusion kernels for MoE models (--moe-router-fusion)
- Context Parallelism (CP) support for MTP and MLA

### 🔥 [MCore v0.13] (2025/07)
- Support bf16 dtype for optimizer states to use precision-aware optimizer in TransformerEngine (--use-precision-aware-optimizer)
- Flexible Asymmetric Virtual Pipeline Parallelism with Custom Pipeline Layout (--pipeline-model-parallel-layout)
- Add Hybrid Shard Data-Parallel support for MoE models (--num-distributed-optimizer-instances)
- Fine-grained recomputation to reduce activation memory. (--recompute-modules with --recompute-granularity selective)
- Memory efficient token permutation by moving the probs multiplication from unpermutation to activation function of GroupedMLP.

### 🔥 [MCore v0.12] (2025/05)
- Support DeepSeek's DeepEP for efficient token dispatching (--moe-token-dispatcher-type flex --moe-enable-deepep)
- Support Multi-Token Prediction (MTP) (--mtp-num-layers 1)
- CUDA Graph support for dropless MoE models with attention only capture (--te-rng-track --external-cuda-graph --cuda-graph-scope attn)

## Overview of MCore MoE Supported Features and Architectures

### Model Support
- ✅ **DeepSeek**
  - ✅ DeepSeek-V2
  - ✅ DeepSeek-V3, including MTP
- ✅ **Qwen**
  - ✅ Qwen2-57B-A14B
  - ✅ Qwen3-30B-A3B
  - ✅ Qwen3-235B-A22B
- ✅ **Mixtral**
  - ✅ Mixtral-8x7B
  - ✅ Mixtral-8x22B

### Core MoE Functionality
- ✅ Token dropless MoE (dMoE) - Advanced routing without token dropping
- ✅ Top-K Router with flexible K selection
- ✅ Load balancing losses for expert utilization optimization

### Advanced Parallelism
- ✅ Expert Parallel (EP) with 3D parallelism integration
- ✅ Full parallelism combo: EP + DP + TP + PP + SP support
- ✅ Context Parallel (CP) for long sequence MoE training
- ✅ Parallel Folding Heterogeneous Parallelism Mappings for Efficient Large-Scale MoE Model Training
- ✅ Distributed Optimizer for MoE (ZeRO-1 equivalent)

### Performance Optimizations
- ✅ Memory Efficient token permutation
- ✅ Fine-grained Recomputations (mla, moe, mlp, moe_act, norm)
- ✅ MLA TP Support for Mixture of Linear Attention
- ✅ GroupedGEMM and GA Fusion
- ✅ DP/PP/TP Communication Overlapping
- ✅ Overlapped Shared Expert execution
- ✅ Router Fusion optimizations
- ✅ Token (un)permutation Fusion kernels
- ✅ cuDNN fused Attention integration

### Hardware & Precision Support
- ✅ DeepEP support for H100 and B200
- ✅ GroupedGEMM including FP8/MXFP8 support
- ✅ FP8 weights with BF16 optimizer states
- ✅ FP8 training full support

### Developer Experience
- ✅ MoE Model Zoo with pre-training best practices
- ✅ Distributed Checkpointing for MoE models
- ✅ Upcycling Support for model scaling
- ✅ MCore2HF Converter for ecosystem compatibility
- ✅ Layer-wise logging for detailed monitoring
- ✅ Runtime Upcycling capabilities

## Quick Start Guide

### Basic MoE Training in Megatron-LM

To train a top-2 MoE model with 8 experts and auxiliary loss, add the following arguments to your megatron training script:

```bash
## Set MoE hidden size
--num-experts 8
--moe-shared-expert-intermediate-size 2048
## Set router config
--moe-router-load-balancing-type aux_loss
--moe-router-topk 2
--moe-aux-loss-coeff 1e-2
## Set token dispatcher
--moe-token-dispatcher-type alltoall
```

Detailed documentation for each feature is available in the [Feature Documentation](#feature-documentation) section.

### Global-batch quantile balancing in logit space

Use `--moe-router-qb-bias-space logit` with `quantile_balancing`,
`--moe-router-quantile-balancing-estimation-scope global_batch`, sigmoid scores,
and `--moe-aux-loss-coeff 0`. The default bias space remains `score`.

Logit mode selects the top-k experts using `logits + expert_bias`. Contribution
weights still come from the original `sigmoid(logits)`, normalized over the
selected experts when k > 1 and multiplied by the configured scaling factor.
Bias changes selection only. This avoids compressing low sigmoid scores into
very few histogram bins, but does not increase their contribution weights.

For each token, the histogram records `cutoff - logits`, where `cutoff` is the
(k+1)-th largest biased logit. Histograms are pooled over all microbatches and
participating ranks before the usual k/E quantile update. Repeated calls to a
shared router accumulate into the same histogram. No forward-pass collective
is added; the per-router logit range is reduced at the global-batch boundary.

Histogram bounds start at [-16, 16], configurable with
`--moe-router-qb-logit-initial-bound`. The next bounds are
`[min(bias) - 1.1 * span, max(bias) + 1.1 * span]`, where `span` is the largest
within-token logit range observed across the global batch (floored at 1e-3).
Common token-wide logit shifts do not widen the range. Samples outside the
current bounds enter the edge bins; an abrupt range increase can affect one
update before the next batch uses wider bounds. Nonfinite observed logits
preserve the previous bias and bounds.

The unfused implementation works without new dependencies. `--moe-router-fusion`
requires a Transformer Engine router exposing `qb_bias_space`; older versions
raise an actionable error. The score-only Triton inference router is bypassed
for logit mode. Group-limited routing and micro-batch QB are not supported in
logit mode.

Logit checkpoints use `logit_expert_bias` and `logit_qb_bin_bounds`. Loading bias
from the other space is rejected, including Core loads with `strict=False`.
Score-space checkpoints keep their existing keys and defaults. Switching an
existing model requires separately recalibrating bias on representative inputs;
there is no universal elementwise conversion preserving the selected experts.

### Use the pre-defined config to train the popular MoE models
We have provided some pre-defined config to train the popular MoE models in the [Megatron-MoE-Model-Zoo](https://github.com/yanring/Megatron-MoE-ModelZoo/tree/main) repository. You can use them as a reference to configure your training script. Currently we have added the config for Mixtral 8x7B, Mixtral 8x22B, DeepSeek-V3, Qwen3-30B-A3B, Qwen3-235B-A22B.

### Default backends and SequentialMLP deprecation

The training token dispatcher defaults to `alltoall` when expert TP × EP = 1 and to
`flex` with the NCCL-EP backend (`ncclep`) when expert TP × EP > 1.
`moe_grouped_gemm=True` selects grouped experts on the Transformer Engine backend. Existing
`--moe-grouped-gemm` launch arguments remain valid. The two defaults are independent, so each
can be changed on its own. Other choices include:

- `--moe-token-dispatcher-type alltoall` or `allgather`, with or without grouped experts.
- `--no-moe-grouped-gemm` (also spelled `--disable-moe-grouped-gemm`), which selects
  `SequentialMLP`. Python callers can set `moe_grouped_gemm=False`.

For non-packed inputs, NCCL-EP sizes its buffers from the first microbatch's tokens per rank,
so a later, larger microbatch (for example a larger `--eval-micro-batch-size`) raises an error;
use `--moe-token-dispatcher-type alltoall` for such jobs.

`SequentialMLP` is deprecated. Constructing it emits a `FutureWarning` once on the primary rank.
It remains available for local-backend, checkpoint, and per-expert post-training workflows.
The local backend still selects `SequentialMLP` even with `moe_grouped_gemm=True`; migrate to
the Transformer Engine backend to use `TEGroupedMLP`. Grouped experts require `add_bias_linear=False` or
`bias_dropout_fusion=False` when using linear biases.

With `--use-checkpoint-args`, an explicitly saved `moe_grouped_gemm` setting is still restored;
changing the default does not convert a SequentialMLP checkpoint's weight or optimizer layout.
The dispatcher remains a runtime choice: pass `--moe-token-dispatcher-type alltoall` explicitly
to retain it when resuming. Inference-specific dispatchers and optional GroupedTensor, fused MLP,
and single-grouped-weight settings retain their existing defaults.

`--moe-token-dispatcher-type flex` without `--moe-flex-dispatcher-backend` uses the NCCL-EP
backend (`ncclep`), which needs a Transformer Engine build with NCCL EP. The DeepEP v1 backend
(`deepep`, also selected by the deprecated `--moe-enable-deepep`) is deprecated: it still runs,
emits a `FutureWarning` once on the primary rank, and will be removed in a future release.
Pass `--moe-flex-dispatcher-backend deepep` to keep using it until then.

### General Performance Tips
#### Training arguments
The following flags are general performance flags that can help to achieve higher performance on almost all workloads. Check if you have enabled all of them in your training script.

```bash
## Enable the flex token dispatcher (NCCL-EP is its default backend)
--moe-token-dispatcher-type flex
--moe-flex-dispatcher-backend ncclep
## Enable GroupedGEMM
--moe-grouped-gemm
## Enable fusion kernels
--moe-router-fusion
--moe-permute-fusion
--cross-entropy-loss-fusion
--cross-entropy-fusion-impl native

## Communication optimization
--use-distributed-optimizer
--overlap-param-gather
--overlap-grad-reduce
--tp-comm-overlap

## Enable manual gc to prevent python jitter
--manual-gc: true
--manual-gc-interval: 10
```
#### Environment variables

Below are some environment variables that can be useful.
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True # Enable expandable segments to prevent memory fragmentation
export NCCL_NVLS_ENABLE=0 # Disable NVLS to prevent memory overhead
```
#### Dependencies
- Use the latest version of [TransformerEngine](https://github.com/NVIDIA/TransformerEngine).
- Use the latest [NGC PyTorch Docker Image](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch)

## Best Practices to achieve high performance on MoE training

Distributed training involves complex trade-offs between **communication**, **memory**, and **computation**, making it challenging to find an optimal parallelism configuration. This section provides a systematic workflow to help you identify the best parallel mapping for your model and hardware.

### Step 1: Find the feasible parallel mapping under the memory capacity of the GPU
To find the best parallel mapping, we need to first know the feasible parallel mapping for the model under the memory capacity of the GPU.
The consumption of memory consists of three parts:
- Activation memory
- Weight and gradient memory
- Optimizer states memory
Different parallel strategies will shard these tensor memory in different ways.

| Parallel Strategy | Peak Activation Memory          | Weight Memory  | Optimizer states                  | Communication (Per-Layer) |
|:-----------------:|:-------------------------------:|:--------------:|:---------------------------------:|:-------------------------:|
| TP                | 1/N (with SP on)                | 1/N            | 1/N                               |        High               |
| EP                | ~1 (varies with EP balancing)   | 1/N in MoELayer| 1/N                               |       Medium              |
| PP                | 1 (>1 with virtual pipeline)    | 1/N            | 1/N                               |       Medium              |
| CP                | 1/N                             | 1              | 1/N (with distributed optimizer)  |       Medium              |
| DP                | 1                               | 1              | 1/N (with distributed optimizer)  |        Low                |

We provide the argument of `--fake-init-process-group` to emulate distributed training on one GPU. This is useful to find the feasible parallel mapping under the memory capacity of the GPU. See https://github.com/NVIDIA/Megatron-LM/pull/2254 for detailed usage.

### Step 2: Select Optimal Parallelism Strategy

The optimal parallelism configuration varies based on **model architecture**, **sequence length**, and **hardware platform**. Below are general guidelines to help you achieve high throughput.

#### Guideline 1: Minimize Model Parallelism, Maximize Data Parallelism

| Aspect | Recommendation |
|--------|----------------|
| **Goal** | Keep TP/EP/PP as small as possible while avoiding OOM |
| **Why** | Model parallelism introduces communication overhead that hurts performance |
| **How** | Use distributed optimizer (`--use-distributed-optimizer`) to shard optimizer states across DP ranks, freeing memory for larger DP size |

#### Guideline 2: Keep EP and TP Communication Within NVLink Domain

| Aspect | Recommendation |
|--------|----------------|
| **Goal** | Ensure EP×TP fits within a single node (typically 8 GPUs) |
| **Why** | EP and TP are communication-intensive; NVLink provides much higher bandwidth than cross-node interconnects |
| **Scaling** | When scaling beyond one node, prefer PP over expanding TP/EP across nodes |

**Note:**
For very large MoE models like DeepSeek-V3, the EP communication may exceed the NVLink bandwidth. In this case, consider using 1F1B A2A Overlap to overlap the EP communication.

#### Guideline 3: Use Pipeline Parallelism (PP) for Multi-Node Scaling

| Aspect | Recommendation |
|--------|----------------|
| **Goal** | Use PP to distribute layers across nodes while keeping EP×TP within NVLink |
| **VPP** | Enable Virtual Pipeline Parallelism to reduce pipeline bubbles when `PP ≥ 2` |
| **Config** | Set `--num-layers-per-virtual-pipeline-stage` to control VPP size |

**VPP Size Tuning:**
- Valid values: all divisors of `num_layers / PP_size`
- Example: `num_layers=24, PP=4` → valid VPP sizes: `{1, 2, 3, 6}`
- Trade-off: Larger VPP = fewer bubbles but more P2P communications
- Recommendation: A middle value often gives the best balance

#### Guideline 4: Prefer EP over TP for Expert Layers

| EP Advantages | Details |
|---------------|---------|
| **Better GEMM efficiency** | Larger local matrix sizes improve GPU utilization |
| **Lower communication** | EP has less communication overhead than TP for MoE layers |
| **Simpler computation graph** | Easier to overlap communication with computation |
| **Token permutation** | When `EP = num_experts`, local token permutation is eliminated |

**Example:** For Mixtral 8x7B, `EP8×TP1` outperforms `EP4×TP2`.

#### Guideline 5: Enable Context Parallelism (CP) for Long Sequences

| Aspect | Recommendation |
|--------|----------------|
| **When to use** | Sequence length ≥ 8K tokens |
| **Key factor** | CP efficiency depends on overlapping communication with computation |
| **Config** | Set `--context-parallel-size` to partition sequences across GPUs |

### Step 3: Enable Performance Features Based on Profiling Bottlenecks

After establishing a working parallel configuration, profile your training to identify bottlenecks and apply targeted optimizations.

#### Memory Bottleneck

**Symptom**: Forced to use full recomputation or excessively large parallelism degrees to avoid OOM.

**Solutions**:
| Optimization | Overhead | Config | Reference |
|--------------|----------|--------|---------|
| Selective Recomputation | Low | `--recompute-granularity selective --recompute-modules ...` | [Fine-grained Recomputation](#fine-grained-recomputation) |
| Activation Offloading | Medium | `--fine-grained-activation-offloading --offload-modules ...` | [Fine-grained Activation Offloading](#fine-grained-activation-offloading) |
| Optimizer Offloading | Medium | `--optimizer-cpu-offload` | --- |

#### Communication Bottleneck

**Symptom**: Profiling shows significant time spent in collective operations.

**Solutions**: Identify which communication is the bottleneck and enable corresponding overlap:
| Communication Type | Overlap Config |
|--------------------|----------------|
| DP gradient reduce | `--overlap-grad-reduce` |
| DP param gather    | `--overlap-param-gather` |
| TP communication   | `--tp-comm-overlap` |
| EP All-to-All      | `--overlap-moe-expert-parallel-comm --delay-wgrad-compute` |
| PP send/recv       | Enable VPP with `--num-layers-per-virtual-pipeline-stage` |

#### CPU Overhead Bottleneck

**Symptom**: Nsight Systems timeline shows gaps between GPU kernels where CPU cannot launch kernels fast enough.

**Solutions**:
| Optimization | Config |
|--------------|--------|
| Disable Python GC | `--manual-gc --manual-gc-interval 100` |
| Enable CUDA Graphs | `--cuda-graph-impl transformer_engine --cuda-graph-modules attn moe_router moe_preprocess` |
| Reduce kernel launches | Decrease TP size or increase micro-batch size |

#### Computation Bottleneck

**Symptom**: GPU utilization is low despite no communication or CPU bottlenecks.

**Solutions**:
| Optimization | Config |
|--------------|--------|
| Enable kernel fusions | `--moe-router-fusion --moe-grouped-gemm --moe-permute-fusion` |
| Use FP8 precision | `--fp8-format e4m3 --fp8-recipe blockwise` |


## Feature Documentation

### Router and Load Balancing

Routers determine which expert(s) handle each token. A lightweight MLP scores every token and applies `softmax` or `sigmoid` to compute routing probabilities. The router then selects the top-K experts for each token.

> **Note**: The router logits is better to remain in **FP32** or **FP64** rather than BF16 by --moe-router-dtype fp32. At high expert counts, FP32 precision yields better accuracy because output hidden states of experts are multiplied by router scores and accumulated to get the final output.

#### Router Types

| Router Types | Description | Config |
|-------------|-------------|----------|
| **Top-K Router** | Standard routing with configurable K, uses softmax for probability computation | --moe-router-topk 8 |
| **Group Top-K Router** | Selects top-K expert groups, then routes experts in selected groups | --moe-router-num-groups 8 --moe-router-group-topk 4 |
| **Router score function** | Score function to calculate the probs from output logits of router | --moe-router-score-function softmax/sigmoid |

#### Load Balancing Strategies

| Strategy | Description | Config |
|----------|-------------|--------|
| **aux_loss** | Auxiliary loss for balancing expert usage on a micro-batch | `--moe-router-load-balancing-type aux_loss` |
| **seq_aux_loss** | Sequence-level auxiliary loss for balancing expert usage on each sequence| `--moe-router-load-balancing-type seq_aux_loss` |
| **global_aux_loss** | Global auxiliary loss for balancing expert usage on a global batch across all ranks | `--moe-router-load-balancing-type global_aux_loss` |
| **sinkhorn** | Optimal transport formulation for balancing expert usage | `--moe-router-load-balancing-type sinkhorn` |
| **quantile_balancing** | Exact micro-batch or Kimi K3 global-batch histogram quantile bias updates | `--moe-router-load-balancing-type quantile_balancing --moe-router-score-function sigmoid --moe-aux-loss-coeff 0` |
| **aux loss free** | Dynamic bias-based load balancing strategy without auxiliary loss | `--moe-router-enable-expert-bias --moe-router-bias-update-rate 1e-3`|
| **none** | No load balancing | `--moe-router-load-balancing-type none` |

### Token Dispatching

After routing, tokens are **dispatched** to the GPU hosting the assigned expert. After expert computation, tokens are sent back and **combined** to restore the original sequence.

| Dispatcher | Description | Best For | Config |
|------------|-------------|----------|--------|
| **alltoall** | NCCL-based All-to-All communication for token exchange | Standard EP > 1 setups | `--moe-token-dispatcher-type alltoall` |
| **FlexDispatcher with NCCL-EP backend** (default for expert TP × EP > 1) | NCCL Expert Parallelism through Transformer Engine's `transformer_engine.pytorch.ep`; dispatch permutes tokens into an expert-major receive buffer and exchanges them in one step; supports MNNVL | Dropless EP training | `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend ncclep` |
| **FlexDispatcher with [DeepEP](https://github.com/deepseek-ai/DeepEP) backend** (deprecated) | Removes redundant tokens during cross-node communication, fuses intra/inter-node communication into single kernel. Deprecated in favor of NCCL-EP | Existing DeepEP v1 setups | `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep` |
| **FlexDispatcher with [DeepEP v2](https://github.com/deepseek-ai/DeepEP) backend** | Uses the NCCL Gin-based `ElasticBuffer` dispatch/combine API | Expert parallelism with a DeepEP v2 container | `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepepv2` |
| **FlexDispatcher with [HybridEP](https://github.com/deepseek-ai/DeepEP/tree/hybrid-ep) backend** | NVIDIA's optimized dispatcher using TMA and IBGDA, fewer SMs, native MNNVL support | GB200 NVL72, Multi-Node NVLink | `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend hybridep` |
| **HybridEP with virtual-expert load balancing** | Balances overloaded experts with runtime virtual-expert slots and asynchronously transfers only selected weights/gradients | Fixed-shape NVLink HybridEP training | `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend hybridep --moe-virtual-expert-load-balance` |
| **allgather** | Gathers all tokens to each GPU, no inter-GPU token movement | TP-only setups, small EP, large Top-K | `--moe-token-dispatcher-type allgather` |

#### Virtual-expert load balancing

Enable with `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend hybridep
--moe-virtual-expert-load-balance`. MoonEP balances overloaded experts by temporarily copying
selected experts to other EP ranks. The planner uses the algorithm from
[MoonshotAI/MoonEP](https://github.com/MoonshotAI/MoonEP); the integration here combines custom
Triton kernels, a virtual-expert dispatcher, and Transformer Engine's grouped expert computation.

- **Dispatcher:** Flex selects `_VirtualExpertHybridEPManager` in
  [token_dispatcher.py](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/token_dispatcher.py), which extends the existing HybridEP manager with
  `VirtualExpertLoadBalancer`. It accepts the router's `[tokens, topk]` expert IDs and
  probabilities, starts planning and weight prefetch, then supplies remapped runtime expert
  IDs to HybridEP. HybridEP handles token dispatch and combine using a fixed receive capacity
  calculated to cover the balanced workload and padding.
- **Triton kernels:** [virtual_expert_triton.py](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/ops/virtual_expert_triton.py) implements planning,
  selected-weight prefetch, and replica-gradient reduction. The planner combines histogram
  construction, cross-rank histogram exchange, placement, and route remapping in one cooperative
  kernel launch. Separate transport kernels push selected weights into peer virtual slots and
  read replica gradients back into their owners' native gradients through NCCL symmetric memory.
  These kernels move expert weights and gradients; token movement remains with HybridEP.
- **Expert buffers:** [virtual_expert_load_balancer.py](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/virtual_expert_load_balancer.py) binds
  native weights and temporary virtual slots into the FC1/FC2 runtime weight lists consumed by
  TE's grouped GEMMs. Compatible layers share persistent weight and gradient arenas, reusing
  replica storage across layers. Non-GTP native gradients accumulate directly into DDP buffers;
  GTP natives use stable wgrad buffers acquired through TE's `DistributedWeight` interface.
- **Execution and backward:** Autograd hooks coordinate planning, weight prefetch, and gradient
  reduction on separate CUDA streams, with events establishing dependencies on expert compute.
  Each forward retains its placement for backward, which refreshes replica weights before the
  expert GEMMs. FC2 replica-gradient reduction can start as soon as its wgrad is ready, followed
  by FC1. At the MoE input-backward boundary, compute waits for both replica reductions before
  handing gradients to DDP or expert GTP.

The router's logical expert selections and probabilities are preserved; remapping changes where
the selected experts execute. Replica gradients return to the original parameters, which retain
optimizer and checkpoint ownership. Replicas have no separate optimizer state.

Requirements and limits:

- Triton 3.5 or newer is required for launch-scoped descriptor allocation.
- Use EP sizes 2–64, up to 8,192 experts evenly divided across EP ranks, top-k from 1 to
  min(32, number of experts), and expert tensor parallel size 1.
- All layers must share one EP topology. Local token counts must be equal across EP ranks and
  remain fixed after each layer's first forward.
- Use per-expert parameters with grouped-tensor GEMM, fused gradient accumulation, FP32 router
  probabilities, and BF16 or native MXFP8 weights. The op fuser is optional. MXFP8 additionally
  requires `--fp8-param --fp8-param-gather --reuse-grad-buf-for-mxfp8-param-ag` with the
  `mxfp8` recipe and `e4m3` format.
- Use regular DDP or the distributed optimizer with eagerly allocated expert `main_grad` buffers.
  Megatron-FSDP v1/v2 and lazy gradient allocation are unsupported. Expert GTP is supported.
- Leave `moe_expert_rank_capacity_factor` unset and disable `moe_paged_stash`. MoonEP selects
  static-capacity HybridEP transport and calculates its own dropless budget, including padding.
  Token dropping and expert capacity limits are unsupported.
- Use `moe_hybridep_routing_map_mode='indices'` (the default) and a HybridEP build supporting
  `topk_idx`. MoonEP routers return selected expert IDs and probabilities directly. If TE
  cannot emit expert IDs, routing uses the unfused implementation.
- Sinkhorn routing and DeepSeek-style expert bias (`--moe-router-enable-expert-bias`) are
  unsupported. For CUDA graphs, use the whole-layer `moe` scope rather than `moe_router` or
  `moe_preprocess`. Full/whole-MoE recomputation is unsupported. FC1 CPU offload currently
  requires a separate HybridEP/TE capacity-buffer fix; MoE activation and fused-MLP offload
  have test coverage.

Supported routing includes FP32 sigmoid scores, router fusion, hash routing, `seq_aux_loss`, and quantile
balancing with its own bias update. For `micro_batch` quantile balancing, set
`--moe-router-load-balancing-type quantile_balancing --moe-aux-loss-coeff 0`, omit
`--moe-router-enable-expert-bias` and `--moe-router-fusion`, and disable
`--moe-router-force-load-balancing`. Quantile balancing requires token-count × top-k divisible
by the expert count and does not support padding masks or group-limited routing.

Virtual-expert gradients use FP32 storage and transport by default. With `--grad-reduce-in-bf16`,
native and replica partial gradients are stored in BF16, added locally in FP32, then downcast once.
BF16 partial storage can lose small cancellation residuals and increase optimizer-update differences;
later FP32 addition cannot recover those residuals. To retain FP32 accumulation in subsequent
reductions, enable `--ddp-reduce-scatter-with-fp32-accumulation` and, with expert GTP,
`--gtp-remat-reduce-scatter-with-fp32-accumulation`.

MoonEP's peer handshakes and cooperative-grid barriers time out after approximately 100 seconds
of polling, including when `TRITON_DEBUG=0`. A timeout aborts the kernel and surfaces as an
asynchronous CUDA launch failure; restart the affected processes. Other ranks still waiting in
these barriers time out independently. This does not cover unrelated collectives or stalled
GPU instructions.

Training parity and supported offload/recompute cases are covered in
`tests/unit_tests/transformer/moe/test_virtual_experts.py`. Planner correctness and CUDA graph
replay are covered in `tests/unit_tests/determinism/kernels/test_moe_kernels.py`; checkpoint
loading and initialization parity are covered by
`test_te_grouped_linear_virtual_expert_checkpoint` in the neighboring `test_te_wrappers.py`.

#### DeepEP v2 settings and uneven inputs

These settings apply to `--moe-flex-dispatcher-backend deepepv2`. Their defaults keep the
backend's existing behaviour.

| Argument | Default | Effect |
|----------|---------|--------|
| `--moe-deepepv2-num-max-tokens-per-rank N` | unset | One token bound for every rank, passed to the buffer and to every dispatch. A rank with more than `N` tokens raises an error before it enters the dispatch; if only some ranks exceed `N`, the other ranks wait in the collective until a timeout or the launcher stops the job. |
| `--moe-deepepv2-pad-uneven-dispatch-inputs` | off | Uses the largest token count in the dispatcher group as the bound: one MAX all-reduce and a host sync per dispatch. Not together with a fixed bound. |
| `--moe-deepepv2-model-sets-num-max-tokens-per-rank` | off | The model sets the bound with `MoEFlexTokenDispatcher.set_deepepv2_num_max_tokens_per_rank` before the dispatches it covers, the same on every rank. A dispatch before a bound is set, or with more tokens than it, raises an error. Megatron's own training loop does not set the bound, so this is for model code that calls the setter. Not together with the two options above. |
| `--moe-deepepv2-num-allocated-qps N` | `0` | RDMA queue pairs for the buffer. `0` lets DeepEP choose. |
| `--no-moe-deepepv2-allow-hybrid-mode` | hybrid mode allowed | Requests DeepEP's direct mode. |
| `--no-moe-deepepv2-deterministic` | deterministic | Lets DeepEP use its non-deterministic algorithms. |

DeepEP v2 needs the same `num_max_tokens_per_rank` on every rank, and building its buffer is a
collective. By default each rank passes its local token count. The first build raises an error if
the counts differ, but counts that diverge later are not detected and can hang. Whenever counts can
differ across ranks, for example with packed THD inputs, either set a fixed bound that covers every
rank (no per-step cost, but the buffer is sized for `N` tokens) or turn on padding (one sync per
dispatch; the buffer grows to the largest count seen, and each growth rebuilds it on every rank).
A model that knows its token counts before the forward pass, as a packed batch does, can instead
agree on their maximum once per pass and set it on every flex dispatcher: one all-reduce per pass
instead of one per dispatch. Sequence packing requires one of the three.

On AWS EFA:

- **QP count.** The automatic count depends on the DeepEP build. Upstream DeepEP allocates 65 or
  129 QPs in hybrid mode and 17 in direct mode. The
  [amazon-contributing/DeepEP](https://github.com/amazon-contributing/DeepEP) fork resolves the
  hybrid-mode count from NCCL's GIN resources and clamps an explicit count. If the automatic count
  does not work on your EFA setup, set `--moe-deepepv2-num-allocated-qps`.
- **NCCL.** One reported EFA setup used `NCCL_GIN_TYPE=5` and `NCCL_SYM_GIN_KERNELS_ENABLE=0`
  ([awslabs/awsome-distributed-ai#1265](https://github.com/awslabs/awsome-distributed-ai/pull/1265)).
  These settings have not been checked with other NCCL versions.
- **HybridEP.** HybridEP also uses the `deep_ep` Python module, so replacing it with DeepEP v2 can
  make the `hybridep` backend unavailable.

### Upcycling
Use `--moe-use-upcycling` to enable upcycling, which loads the dense model from the `--load` directory, converts it to an MoE model at runtime, and starts training. The converted model is saved to the `--save` path before training begins. Upcycling is built on distributed checkpointing, supporting parallel modes different from existing dense checkpoints, such as arbitrary expert parallelism during upcycling.

In addition to the default upcycling strategy, we also support granular upcycling strategy which is a more state-of-the-art upcycling strategy from [our recent research work](https://arxiv.org/abs/2410.07524). For the default upcycling strategy, we duplicate the existing MLP to multiple experts, with each expert starting from a copy of the MLP. For the granular upcycling strategy, we use `--moe-upcycling-granularity` to specify how many times smaller is the expert hidden size compared with the original dense FFN hidden size. For using granular upcycling strategy, please set `--moe-upcycling-granularity` as a positive integer. If this param is set to 1, it means using the default upcycling strategy.

Note: The MoE model structure is defined through script arguments. All MoE-related arguments (such as `--num-experts`) can be customized; however, other model structure arguments must be consistent with those of the dense model. For granular upcycling strategy, the moe's FFN hidden size should be set as dense FFN hidden size divided by `--moe-upcycling-granularity`.

## Training Optimizations
MoE training faces three fundamental performance bottlenecks: **Memory Wall**, **Communication Wall**, and **Compute Efficiency Wall**. The following optimizations address each of these challenges.

### MoE Parallel Folding
**The Problem with Traditional Approaches:**
- Prior MoE frameworks constrain **EP ≤ DP** (Expert Parallelism must be a sub-group of Data Parallelism), which severely limits scalability.
- Applying the same TP/CP to both attention and MoE is suboptimal:
  - High TP benefits attention but hurts MoE (small per-expert dims make TP overhead prohibitive)
  - High CP benefits long-context attention but is unnecessary for MoE (tokens processed independently)

**MoE Parallel Folding** is Megatron Core's solution that **decouples attention and MoE parallelism**:

| Parallelism Group | Attention Layers | MoE Layers |
|-------------------|------------------|------------|
| **Dimensions** | TP × CP × DP × PP | ETP × EP × EDP × PP |

#### Key Benefits

1. **Breaks the EP ≤ DP Constraint**
   - Traditional: TP=4, CP=2, DP=8, PP=4 → max EP=8
   - With Folding: Same attention config, but MoE uses ETP=1, EP=64, EDP=1 → 8× more expert parallelism

2. **Reduces Minimum GPU Requirements**
   - Traditional CP=8, EP=8 requires at least 64 GPUs
   - With Folding: CP and EP are folded together, only 8 GPUs needed

3. **Enables Independent Optimization**
   - Use high TP for attention (memory efficiency)
   - Use ETP=1 for MoE (better GEMM efficiency, less communication)

4. **Keeps High-Bandwidth Communication in NVLink Domain**
   - Both CP and EP communication can remain within NVLink domain

> **Reference**: [MoE Parallel Folding: Heterogeneous Parallelism Mappings for Efficient Large-Scale MoE Model Training](https://arxiv.org/abs/2504.14960)

### Memory Optimization

Memory optimization is critical for large-scale MoE training, as MoE models maintain all expert parameters even though only a subset is activated per token.

| Optimization | Description | Config |
|--------------|-------------|--------|
| **Fine-grained Recomputation** | Selectively recomputes specific modules (e.g., `mla_up_proj`, `layernorm`, `moe_act`) instead of full layers | `--recompute-granularity selective --recompute-modules mla_up_proj layernorm moe_act` |
| **Fine-grained Activation Offloading** | Offloads activations to CPU memory, overlapping D2H/H2D transfers with computation | See `docs/user-guide/features/fine_grained_activation_offloading.md` |
| **Precision-aware Optimizer** | Stores optimizer states (exp_avg, exp_avg_sq) in BF16 instead of FP32, reducing optimizer memory by 50% | `--use-precision-aware-optimizer --exp-avg-dtype bf16 --exp-avg-sq-dtype bf16` |
| **Optimizer Offloading** | Offloads optimizer states to CPU memory. | `--optimizer-cpu-offload` |

#### Fine-grained Recomputation
A new output-discarding checkpointing method is also supported. This method discards the output memory of certain submodules during the forward pass and recomputes them during the backward pass, which can save memory compared to standard checkpointing. This can be enabled for specific submodules using the `--recompute-granularity selective --recompute-modules [submodule1, submodule2, ...]` argument. The supported submodules are:

* `moe_act`: Recompute the GroupedMLP activation function.
* `layernorm`: Recompute the input_layernorm and pre_mlp_layernorm (when they are not `IdentityOp`).
* `mla_up_proj`: Recompute the MLA up projection and RoPE applying parts.
* `core_attn`: Recompute the core attention submodule (uses standard checkpointing rather than output-discarding).
* `mlp`: Recompute the dense MLP submodule (uses standard checkpointing rather than output-discarding) which is useful for hybrid-models like DeepSeek-V3.
* `moe`: Recompute the MoE layer submodule (uses standard checkpointing rather than output-discarding).

#### Fine-grained Activation Offloading

Unlike recomputation (which trades compute for memory), offloading trades **GPU-CPU bandwidth for memory**: activations are transferred to CPU during forward pass and retrieved during backward pass. The key is hiding transfer latency behind computation using asynchronous D2H/H2D transfers.

**Key Features:**
- **Module-level granularity**: Target specific modules rather than entire layers
- **Computation-offloading overlap**: Asynchronous transfers via independent CUDA streams
- **Compatible with PP/VPP**: Works with pipeline parallelism and fine-grained recomputation

**Usage**
```bash
--fine-grained-activation-offloading
--offload-modules expert_fc1 moe_act # Choices: attn_norm, qkv_linear, core_attn, attn_proj, mlp_norm, expert_fc1, moe_act, fused_group_mlp
```

For more details, see `docs/user-guide/features/fine_grained_activation_offloading.md`

### Communication Optimization

Distributed training introduces communication overhead from various parallelism strategies. Megatron Core supports overlapping communication with computation to hide latency and improve throughput.

#### Data Parallel (DP) Communication Overlap

With distributed optimizer, DP introduces **reduce-scatter** (gradients) and **all-gather** (parameters) communications, chunked by Transformer layer granularity.

| Optimization | Description | Config |
|--------------|-------------|--------|
| **Gradient Reduce Overlap** | Overlaps gradient reduce-scatter with backward computation | `--overlap-grad-reduce` |
| **Param Gather Overlap** | Overlaps parameter all-gather with forward computation | `--overlap-param-gather` |
| **BF16 Gradient Reduce** | Reduces gradients in BF16 instead of FP32 for better performance | `--grad-reduce-in-fp32 false` (via mixed precision config) |
| **FP8 Param Gather** | Conducts parameter all-gather in FP8, reducing overhead by 50% | `--fp8-param-gather` |

#### Tensor Parallel (TP) Communication Overlap

TP with sequence parallelism introduces activation all-gather and reduce-scatter operations. Communications are overlapped in **bulk** (no dependency) or **pipelined** (with dependency) fashion.

| Optimization | Description | Config |
|--------------|-------------|--------|
| **TP Comm Overlap** | Enables bulk and pipelined TP communication overlap | `--tp-comm-overlap` |

> **Requirements**: `tensor_model_parallel_size >= 2` and `--sequence-parallel`

#### Pipeline Parallel (PP) Communication Overlap

PP introduces P2P activation sends/receives between pipeline stages. Overlap is automatic in the 1F1B pipelining phase when VPP is enabled.

| Optimization | Description | Config |
|--------------|-------------|--------|
| **P2P Comm Overlap** | Overlaps PP P2P communications with non-dependent computations | `--overlap-p2p-comm` (auto-enabled with VPP) |
| **VPP for Better Overlap** | Increases overlap opportunities by reducing layers per virtual stage | `--num-layers-per-virtual-pipeline-stage` |

#### Expert Parallel (EP) Communication Overlap

EP All-to-All can consume 30-40% of training time without optimization. These features hide or reduce EP communication overhead.

| Optimization | Description | Config |
|--------------|-------------|--------|
| **EP A2A Overlap** | Overlaps All-to-All with computation by merging FWD-BWD passes of adjacent microbatches | `--overlap-moe-expert-parallel-comm --delay-wgrad-compute` |
| **Shared Expert Overlap** | Runs shared expert computation concurrently with EP token transfer | `--moe-shared-expert-overlap` |

> **Requirements for EP A2A Overlap**: `expert_model_parallel_size > 1`, CUDA_DEVICE_MAX_CONNECTIONS > 1.

> **Full activation recompute with EP A2A Overlap**: `--recompute-granularity full` is supported and is applied per layer segment, so `--recompute-method` and `--recompute-num-layers` carry exactly the same meaning as without `--overlap-moe-expert-parallel-comm`. Both flags are required. This overlap recompute path requires `--cuda-graph-impl none`; CUDA Graph execution, including `full_iteration`, is not supported.

##### Waiting for the Backward PP Receive on the Communication Stream

With PP/VPP and `--overlap-moe-expert-parallel-comm`, the backward pipeline receive is waited for on the EP communication stream instead of the computation stream, so the paired forward layer's pre-dispatch computation does not wait for a late gradient. Results are bitwise identical to waiting on the computation stream. See [Combined 1F1B: Expert-Parallel All-to-All Overlap](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/moe_a2a_overlap.md#backward-pipeline-receive-wait) for the behavior, a diagram, limitations and profiling.

### Compute Optimization

Fine-grained MoE produces many small operations that can underutilize GPU resources. These optimizations reduce kernel launch overhead and improve GPU utilization.

| Optimization | Description | Config |
|--------------|-------------|--------|
| **Grouped GEMM** | Batches multiple expert GEMM operations into a single kernel call, improving GPU utilization | `--moe-grouped-gemm` |
| **Router Fusion** | Fuses router projection, top-k selection, softmax, and auxiliary loss into fewer kernels | `--moe-router-fusion` |
| **Permute Fusion** | Fuses token permutation/unpermutation operations into optimized single kernels | `--moe-permute-fusion` |
| **FP8 Training** | Uses FP8 Tensor Core operations for faster GEMMs on Hopper/Blackwell GPUs | `--fp8 --fp8-recipe blockwise` |


### FP8 Training

FP8 training provides benefits across all three performance walls:

| Wall | FP8 Benefit | Impact |
|------|-------------|--------|
| **Memory** | 50% activation reduction | Stores linear layer inputs in FP8 instead of BF16 |
| **Memory** | Eliminate BF16 weight copies | Native FP8 casts directly from FP32 to FP8 |
| **Communication** | 50% EP dispatch volume | Dispatches tokens in FP8 instead of BF16 |
| **Communication** | 50% parameter all-gather | With FP8 primary weights (except MXFP8) |
| **Compute** | Faster Tensor Core GEMMs | FP8 ops on Hopper/Blackwell are faster than BF16 |

#### FP8 Recipes

| Recipe | Scaling Granularity | Format | Platform | Use Case |
|--------|---------------------|--------|----------|----------|
| **Per-tensor** | Whole tensor | E4M3/E5M2 hybrid | Hopper, Blackwell | Conservative, initial experimentation |
| **Blockwise** | 1×128 (activations), 128×128 (weights) | E4M3 | Hopper | **Production-proven** (DeepSeek-V3, Minimax-M2) |
| **MXFP8** | 1×32 | E4M3 + E8M0 scaling | Blackwell, Rubin | Requires MXFP8 support in Transformer Engine |

> **Recommendation**: Use **blockwise FP8** on Hopper for production training. It has been validated at scale on DeepSeek-V3 class models.

#### MoE-Specific FP8 Optimizations

| Optimization | Description | Config |
|--------------|-------------|--------|
| **Routing Map Padding** | Pads routing map (not tokens) to align M dimension to 16/32, avoiding per-tensor padding overhead | `--moe-router-padding-for-fp8` |
| **FP8 Primary Weights** | Casts FP32 master weights directly to FP8, eliminating BF16 intermediate copy | `--fp8-param-gather` (Need additional `--reuse-grad-buf-for-mxfp8-param-ag` for MXFP8) |


#### Example Configuration

```bash
# Blockwise FP8 on Hopper (recommended for production)
--fp8-format e4m3
--fp8-recipe blockwise
--fp8-param-gather
--moe-router-padding-for-fp8

# MXFP8 on Blackwell and Rubin
--fp8-format e4m3
--fp8-recipe mxfp8
--moe-router-padding-for-fp8
--fp8-param-gather 
--reuse-grad-buf-for-mxfp8-param-ag
```

> **Note**: For blockwise and MXFP8 recipes with current scaling, training loss curves show negligible difference compared to BF16 baselines.

### MoE Megakernel Backends

#### Transformer Engine fused MoE op with NCCL EP

Select `moe_megakernel_backend="te"` to execute routed experts through `TEFusedMoEOp`,
a TE `Sequential` that computes
`MoeDispatch -> GroupedLinear -> scaled activation -> GroupedLinear -> MoeCombine`.
MCore retains routing, expert parameters, optimizer state, DDP hooks, and checkpoint keys.
The backend passes the same NCCL EP `EpBuffer` to dispatch and combine, and allocates a
new buffer for each forward so pending microbatches retain their own backward routing state.
Token counts and dispatched routing probabilities stay inside the MegaMoE op through TE channels.
This path uses NCCL EP communication and TE grouped MLP operations; it does not require
cuDNN MegaMoE or selection of a whole-MoE fused kernel.

The expert activation must be expressible by the installed TE basic operation. The
scaled operation multiplies its output by the router probability before FC2.

| Expert activation | TE operation | MCore settings |
| --- | --- | --- |
| SwiGLU | `ScaledSwiGLU` | Gated `silu` |
| Clamped SwiGLU | `ScaledClampedQGeGLU` | Gated `silu` with `activation_func_clamp_value` |
| Quick-GeGLU | `ScaledClampedQGeGLU` | Gated `quick_gelu` with `glu_linear_offset` and optional `activation_func_clamp_value` |
| SiTU-GLU | `ScaledSiTUGLU` | Gated `silu` with both `activation_func_tanh_clamp_scale` and `activation_func_tanh_clamp_scale_linear` |
| Squared ReLU | `ScaledSReLU` | Non-gated `squared_relu` |
| Tanh Squared ReLU | `ScaledTanhSReLU` | Non-gated `squared_relu` with `activation_func_tanh_clamp_scale` |

Only Quick-GeGLU accepts a nonzero linear offset. Omitting its clamp leaves both
branches unclamped. SiTU-GLU requires a positive scale for each branch. Leave
`use_grouped_gemm_for_shared_expert` disabled for SiTU-GLU because that separate
shared expert path only implements SwiGLU. MCore raises an error if the requested
routed expert operation is missing.

TE selects the fusion plan for the activation, precision, layout and hardware.
Only `FusedMoE` overlaps expert computation with EP communication. TE can also
run separate dispatch and combine around a fused grouped MLP or individual
operations. A compatible TE update can enable overlap for more activations
without changing the MCore configuration. Kernel execution errors propagate.

Set `NVTE_MOE_OVERLAP=1` before constructing the model. The backend checks this setting
at initialization. Overlap also requires a compatible TE build, registered EP GEMM kernels
and supported shapes on Blackwell (SM100/SM103) or Rubin (SM107). Check that TE selected
`FusedMoE` when measuring overlap.

Enable `--moe-single-grouped-weight`. The router must return matching
`[num_tokens, topk]` weights and int64 expert IDs. MCore converts weights to FP32
and masks padded routes before dispatch. Router fusion is optional and independent
of EP overlap. A fused router must support `topk_indices`.

| Router | TE MoE requirements |
| --- | --- |
| Top-k, group-limited top-k or hash | Compact routes. Hash layers use their own expert table. |
| Micro-batch quantile balancing | Disable router fusion, group-limited routing and replay. |
| Global-batch quantile balancing | Use the unfused router or a TE router with histogram support. Logit-space fusion also requires logit bias support. Hash layers skip the bias update. |
| Routing replay | Use eager mode and disable router fusion and quantile balancing. |
| Sinkhorn, per-expert token dropping or virtual expert balancing | Unsupported. |

Each layer reuses one TE Sequential across microbatches, in-place optimizer updates
and train/eval transitions. It rebuilds the sequence if the effective quantization
recipe changes, either grouped weight is replaced, or the EP context is reset.
Keep parameter devices and dtypes fixed while the EP context is active. Each forward
still binds a separate EP buffer for its backward pass. TE owns the fusion plans
and the quantized weight buffers.

```bash
--moe-megakernel-backend te \
--bf16 --swiglu --disable-bias-linear \
--expert-model-parallel-size 2 --expert-tensor-parallel-size 1 \
--moe-router-dtype fp32 --moe-router-fusion --moe-grouped-gemm --moe-single-grouped-weight \
--moe-megakernel-backend-config '{"max_tokens_per_rank": 4096}'
```

Use Transformer Engine 2.21.0 or newer, providing `EpConfig`, `EpBuffer`, `MoeDispatch`, `MoeCombine`, and
operation-fuser channels, built with NCCL EP support. `use_transformer_engine_op_fuser`
is not required; `moe_token_dispatcher_type` and `moe_flex_dispatcher_backend` do not
choose this backend's transport. Expert TP must be one and EP must be at least two.
For attention TP greater than one, enable `--sequence-parallel` and explicitly set
`--expert-tensor-parallel-size 1` because expert TP defaults to attention TP.

For MXFP8, add `--fp8-format e4m3 --fp8-recipe mxfp8`. The TE megakernel automatically
sets `--moe-dispatch-fwd-dtype` and `--moe-combine-bwd-dtype` to `mxfp8` and warns
when it changes the BF16 defaults. You can omit both flags. If you specify them,
use the same dtype for both. MXFP8 requires a hidden size divisible by 512.
For native MXFP8 parameters, also use `--use-distributed-optimizer --fp8-param-gather`.

At runtime, dispatch forward and combine backward follow each layer's effective
expert GEMM recipe. Dispatch backward and combine forward always use BF16.

| Effective expert precision | Dispatch forward and combine backward |
| --- | --- |
| BF16 | BF16 |
| MXFP8 E4M3 | MXFP8 |
| NVFP4 or other recipes | Unsupported |

For example, an MXFP8 backbone can use BF16 communication in the first and last
layers or in MTP. Apply the same precision override to expert FC1 and FC2. A change
in the effective recipe, including during evaluation, updates communication for
that layer only. BF16 compute requires BF16 expert weights. With FP8 parameter
gathering, use `--te-precision-config-file` to keep MTP weights and compute in BF16.

Without a rank capacity factor, NCCL EP sizes receive tensors from actual token counts.
`moe_expert_rank_capacity_factor` selects a fixed receive allocation, rounded to the
grouped-MLP token alignment. It must include expert padding and the worst expected routing
imbalance: overflow fails instead of silently dropping tokens. Zero-copy
communication, delayed wgrad, native communication overlap, latent MoE,
GTP weight rematerialization, and layer-level `--cpu-offloading-num-layers` are not supported
by this adapter.
Optional shared experts execute through their native MCore module and are added after combine.
The token bound defaults to the first forward's maximum token count across EP ranks,
rounded up to a multiple of 64; later layers share that bound.
Set `max_tokens_per_rank` explicitly for variable-length workloads and consistently across layers.

Warm up each layer at its effective precision before CUDA graph capture. A BF16 warmup
does not prepare the MXFP8 dispatch buffers. Dynamic receive sizing synchronizes with the host,
so use `--moe-expert-rank-capacity-factor` whenever the graph includes the experts.

| CUDA graph scope | Receive capacity |
| --- | --- |
| TE attention only, or `moe_router` with optional `moe_preprocess` | Dynamic or fixed. Dispatch, experts, combine and shared experts run outside the graph. |
| TE whole layer (empty scope) or `moe` | Fixed |
| `local` (empty scope only) or `full_iteration` | Fixed |

For example, `--cuda-graph-impl transformer_engine --cuda-graph-modules attn moe_router moe_preprocess`
captures attention, routing and fixed-shape route preparation. The graph returns hidden
states, probabilities and expert IDs to the eager expert backend.

For whole-layer `local` capture, omit `--cuda-graph-modules` even if you previously
specified `attn`. Use `transformer_engine` for partial capture.

| Activation recomputation | Supported execution |
| --- | --- |
| Selective `moe` | Eager, TE attention only, TE whole MoE or whole layer, and full iteration. Existing dropout and input jitter constraints apply. |
| Selective `moe_act` | Unsupported. TE manages expert activation intermediates internally. |
| Full (`uniform` or `block`) | Eager and full iteration, with fine-grained activation offloading disabled. |

A graph ending at `moe_router` or `moe_preprocess` splits the MoE checkpoint region.
To recompute the entire MoE and capture attention, use
`--cuda-graph-impl transformer_engine --cuda-graph-modules attn`
with `--recompute-granularity selective --recompute-modules moe`.

With fixed receive capacity, `--moe-paged-stash` packs marked expert activations into
the existing paged CUDA pool. Set `--moe-paged-stash-buffer-size-factor-cpu` above
zero to spill to pinned host memory when CUDA pages are exhausted; reloading uses
the existing paged-stash pipeline schedule. This host-spill path is separate from
layer-level CPU offloading and fine-grained expert activation offloading, which must not
claim the same tensors. NCCL EP supplies the active row count after dispatch.
BF16 expert activations require TE's `FusedMoE` for paged stashing. On TE 2.22,
standalone BF16 GroupedMLP leaves those activations resident on the GPU, while
MXFP8 GroupedMLP marks its activations for stashing.
For `full_iteration`, use a positive `--cuda-graph-warmup-steps` to sample the stash schedule before capture.
On stash exhaustion, the runner retries without stashing and rebuilds the EP context.
The TE backend retains its fixed receive budget during that retry; receive-capacity
overflow still fails rather than silently dropping tokens.

For host activation offloading, set `NVTE_CPU_OFFLOAD_V1=1` before importing TE
and use `--fine-grained-activation-offloading`
with `--offload-modules fused_moe_op`. The TE MegaMoE backend wraps its complete
dispatch/expert-compute/combine operation in the existing fine-grained offload manager,
which copies eligible saved activations to pinned host storage and reloads them for backward.
This request is independent of TE's internal fusion choices.
`fused_group_mlp`, `expert_fc1`, and `moe_act` remain specific to existing grouped-MLP
paths and are not accepted for TE MegaMoE expert offloading.
`--use-transformer-engine-op-fuser` is not required for this backend.
Routing and optional shared experts remain outside this offload group. Do not combine
expert activation offloading with `--moe-paged-stash` or selective MoE recomputation.
Selective MoE recomputation can still be used with offloading outside the MoE,
such as `core_attn`. Full recomputation excludes all fine-grained offloading for
this backend. Paged stashing remains available with full recomputation. When
using per-layer graphs, keep the offloaded experts outside the graph.
CUDA graphs with fine-grained offloading require positive `--cuda-graph-warmup-steps`.
For `full_iteration`, also set `--fine-grained-offloading-max-inflight-offloads`
to a nonnegative integer.

The distributed numerical suite compares the MegaMoE op with native all-to-all plus TE grouped
MLP, including two outstanding forwards before backward, masked routes, empty experts,
input/router/weight gradients, main-gradient accumulation, and checkpoint reload:

```bash
python -m torch.distributed.run --standalone --nproc-per-node 4 -m pytest -q \
  tests/unit_tests/transformer/moe/test_te_fused_moe_op.py \
  tests/unit_tests/transformer/moe/test_te_moe_routing.py
```

#### MOK

A megakernel backend replaces the native post-router dispatch, expert-compute, and combine path.
MOK uses the global precision and does not support `--te-precision-config-file`.
Select MOK for a SwiGLU model with the following YAML configuration:

```yaml
bf16: true
add_bias_linear: false
moe_grouped_gemm: true
moe_ffn_hidden_size: 3072
gradient_accumulation_fusion: true
moe_shared_expert_intermediate_size: 3072
moe_megakernel_backend: mok
moe_megakernel_backend_config:
  fwd_num_comm_sms: 40
  bwd_num_comm_sms: 28
```

The equivalent backend-specific CLI value is a JSON object:

```bash
--moe-megakernel-backend mok --moe-megakernel-backend-config '{"fwd_num_comm_sms": 40, "bwd_num_comm_sms": 28}'
```

MOK is an optional dependency, imported only when the backend is selected. The ARM64 development
image already installs the supported
[MCore integration snapshot](https://github.com/QiZhangNV/mixture-of-kittens/tree/7a8cfb7fdd96a1cfba506caf4756c6c86073399a)
through `docker/common/install_mok.sh`. Use that image or its installation helper to retain the
supported dependency and Blackwell build targets. The AMD64 image skips MOK because its H100
target is unsupported.

| Area | Current MOK support |
|------|---------------------|
| GPU architecture | NVIDIA Blackwell SM100/SM103; upstream integration validated on GB300 |
| Routed precision | BF16, or MXFP8 with `fp8_param=True` and native TE rowwise/columnwise payloads and scales |
| Router precision | `moe_router_dtype=None` or `"fp32"`; FP64 routing/weighted averaging is unsupported |
| Shared experts | Required; BF16; same intermediate size as routed experts; optional BF16 sigmoid output gate via `moe_shared_expert_gate` |
| Activation | SwiGLU, without a linear offset or tanh clamp |
| Routed weight layout | Per-expert non-single weights, or single-grouped weights with `moe_use_grouped_tensor=True` and Transformer Engine 2.14+ |
| Parallelism | TP=1, expert TP=1, EP in {1, 4, 8, 16, 32, 64}; each EP group must fit within one NVLink domain supporting PyTorch symmetric memory and multicast |
| Shapes | Hidden and expert intermediate sizes divisible by 256; at least 512 local tokens per rank, divisible by 256; identical token, hidden, and top-k shapes across EP ranks |
| Recomputation | Whole-MoE activation recompute |
| CUDA Graph | Full-iteration capture; per-layer Transformer Engine capture with the `moe` scope or whole-layer capture (empty `cuda_graph_modules`), whose graph contains the router and the megakernel (Transformer Engine 2.19 or later and `pipeline_model_parallel_size=1`; not with `moe` in `recompute_modules`). The capture requires a `padding_mask` model input in at least one eager warm-up step (`cuda_graph_warmup_steps` > 0; an all-False mask is enough) and raises an error without one, because the capture warm-up would route every token to the same experts and can exceed MOK's schedule capacity (a device-side trap). Runs whose batches carry no `padding_mask` must keep the MoE layer out of the graph (for example `cuda_graph_modules=[attn]`). Only `moe_router_force_load_balancing` (benchmark-only random routing) is exempt |
| Checkpointing | Save/resume with unchanged backend, weight layout, and parallel configuration |

Wgrad GEMMs accumulate in FP32. The destination `main_grad` dtype selects the reduction-store
precision: FP32 retains FP32 contributions, while BF16 rounds each contribution before adding it
to the BF16 gradient buffer. This is independent of the BF16 shared-expert weight dtype.
The pinned MOK entrypoint requires shared and routed expert main-grad buffers to use the same dtype.
The optional shared output gate aliases the native shared-expert parameter and accumulates into
its FP32 or BF16 `main_grad`. It supports Qwen3.5's gated shared-expert MoE without changing native
parameter ownership or checkpoint keys; the GDN and attention layers retain their existing paths.

With `reuse_grad_buf_for_mxfp8_param_ag`, MCore completes parameter all-gather, requantizes into
native TE storage, and clears the staging buffer before MOK runs. Single-grouped MXFP8 parameters
require this mode in the current MCore buffer implementation. MOK aliases the native payloads
and refreshes its converted scale buffers once per optimizer iteration. The adapter requires
both native weight layouts; TE's `post_all_gather_processing` is not an MXFP8 capability check.

Per-layer whole-layer capture (empty `cuda_graph_modules`) is distinct from
`cuda_graph_impl=full_iteration`. Per-layer MOK replay goes through a Transformer Engine graph that
contains the megakernel: the `moe` scope, or whole-layer capture, whose graph also contains the
rest of the layer. The layer refreshes MOK's weight views eagerly before each replay. The `moe`
scope was validated only without pipeline parallelism, where each microbatch's backward runs before
the next microbatch replays the layer's graph, so both require `pipeline_model_parallel_size=1`.
Pipeline schedules keep several microbatches in flight, and per-layer MOK replay has not been
validated there. Transformer Engine's capture warm-up runs the layer on static inputs whose
all-ones hidden states route every token to the same experts. The layer's static `padding_mask`
input marks every token as padding, so the warm-up routes none, and each replay copies the batch's
mask into it. The layer reserves that input only if a `padding_mask` reached it during the eager
warm-up steps (`cuda_graph_warmup_steps` > 0). Otherwise the capture raises an error before the
warm-up, unless `moe_router_force_load_balancing` (benchmark-only random routing) is set, so a run
whose batches carry no `padding_mask` must keep the MoE layer out of the graph, for example with
`cuda_graph_modules=[attn]`. Graphs that end between the router and MOK are not supported: capture
the whole MoE layer, or leave it out of the graph.

The current backend requires grouped experts and fused gradient accumulation. It does not support
linear biases, applying router probabilities to expert inputs, MCore EP 1F1B overlap or delayed
wgrad, native shared-expert overlap, shared-expert-only
recompute, latent MoE, GTP weight rematerialization, shortcut MoE, inference-optimized layers,
the `moe_router` and `moe_preprocess` CUDA Graph scopes, MCore expert-input
capacity padding, FC1 GLU-interleaved weights, or checkpoint conversion between physical weight
layouts.


### GLU Checkpoint Layout

For cuDNN grouped GEMM with canonical `[all gate | all up]` weights, enable
`--moe-grouped-gemm --use-te-op-fuser` and leave both GLU interleave sizes unset.
This requires matching Transformer Engine and cuDNN frontend versions that expose
the `gate_then_up` grouped-GLU capability. BF16, MXFP8, and NVFP4 compute are
supported. NVFP4 scale formats follow the selected recipe; UE5M3 requires
support from the installed backend and GPU.
The frontend maps the canonical weight layout inside the kernel, so
model parameters, FP32 master weights, and optimizer moments need no GLU permutation.
The existing expert-token alignment requirements still apply.

GTP and Megatron FSDP use **separate per-expert parameters**: leave
`moe_single_grouped_weight=False` and `moe_single_grouped_bias=False`. Packed single
grouped weights are a separate TE/cuDNN capability and are not supported by these
MCore sharding paths. Routed experts, grouped shared experts, and dense grouped
MLPs default to canonical layout and retain an explicit interleave32 option.
Dense grouped MLPs use `--mlp-glu-interleave-size`; their TP>1 path retains its
existing implementation. Both singleton grouped paths resolve the logical weight
dimensions after TP and before GTP weight sharding.

Grouped shared and dense adapters honor the configured BF16, MXFP8, or NVFP4
compute recipe and matching FC1/FC2 per-module precision overrides. They reuse
the existing model parameters; choosing a compute recipe does not change parameter
storage precision.

Canonical layout retains the existing precision restrictions of each distributed
backend; Megatron FSDP V2 does not support FP4. Canonical checkpoints use the
ordinary model/optimizer sharding mechanisms. These changes do not add general
checkpoint-topology conversion or automatic conversion of existing interleaved
optimizer checkpoints, or infer the layout of older dense checkpoints written
with an implicit interleave32 layout.

`--moe-mlp-glu-interleave-size 32` makes routed expert activations interpret FC1
channels as alternating blocks of 32 gate and 32 up channels. Native Megatron-LM
converts contiguous checkpoint FC1 weights and biases into that runtime layout
before loading the model and initializing FP32 master weights. Both indexed
per-expert weights and single grouped weights are supported. Shared experts use
their separate `--moe-shared-expert-glu-interleave-size` setting when
`--use-grouped-gemm-for-shared-expert` is enabled. Dense grouped MLPs at TP=1
use `--mlp-glu-interleave-size 32` to select the same runtime layout.

GLU interleaving is unsupported with FP32 model parameters and is rejected during
configuration validation. BF16 and FP16 model parameters remain supported,
including when the optimizer uses FP32 master weights.

GLU interleaving also requires GTP weight sharding to be disabled for the affected
FC1: routed experts require `expert_gtp_weight_remat_size=1`, and grouped shared
experts and dense MLPs require `gtp_weight_remat_size=1`. Configuration validation rejects these
combinations even when optimizer state is not loaded. GTP on other modules and
ordinary TP/ETP remain allowed.

For `torch` and `torch_dist` checkpoints, model weights are saved in contiguous
`[all gate | all up]` layout. Optimizer master weights and moments retain their
runtime layout, described by the existing saved configuration. GLU conversion
does not add checkpoint fields or layout metadata. Full optimizer resume
requires the same interleave sizes and the same ETP size for routed experts
(TP size for shared experts). To change those settings, load model weights with
`--finetune` or `--no-load-optim` and initialize a new optimizer. This also applies
when enabling interleaving on a checkpoint saved with a contiguous optimizer.

Model weights are always interpreted as contiguous, regardless of the interleave
settings in the saved configuration. Legacy checkpoints with interleaved model
weights must be converted to contiguous layout before loading; their source
layout is not detected automatically. In-place FSDP loading and
`torch_dcp` / `fsdp_dtensor` formats are not supported by this conversion.

### CUDA Graph
CUDA Graph functionality can be enabled through the `--cuda-graph-impl` option. There are three implementations:

1. `--cuda-graph-impl=local`: Captures per-layer cuda graphs using the MCore-internal cuda graph manager.
2. `--cuda-graph-impl=transformer_engine`: Captures per-layer cuda graphs using the TE `make_graphed_callables()` interface.
3. `--cuda-graph-impl=full_iteration`: Captures the whole training/evaluation forward-backward iteration as a single cuda graph.

For inference, CUDA graph scope is controlled separately with
`--inference-cuda-graph-scope=layer|block` together with
`--cuda-graph-impl=local`.

To use `--cuda-graph-impl=transformer_engine`, the user should call related methods `TECudaGraphHelper.create_cudagraphs()` and `TECudaGraphHelper.cuda_graph_set_manual_hooks()` in the training script. Please refer to the usage in `megatron/training/training.py`.

For MoE models, certain configurations may prevent CUDA Graph capture of MoE layers. Specifically, when `--moe-expert-capacity-factor` and `--moe-pad-expert-input-to-capacity` are not set, the resulting dynamic shapes make MoE layers uncapturable. In such cases, you can still leverage CUDA Graphs for the attention layers (operations in `TransformerLayer._forward_attention()`) by setting `--cuda-graph-modules=attn`, while leaving the MoE layers (operations in `TransformerLayer._forward_mlp()`) unmodified. See the argument description for more usage of `--cuda-graph-modules`.

## MoE Arguments Reference
### Core Arguments
| Argument | Description | Default |
|----------|-------------|---------|
| --num-experts | Number of Experts in MoE | None |
| --expert-model-parallel-size | Degree of expert model parallelism | 1 |
| --moe-ffn-hidden-size | MoE FFN hidden size | FFN hidden size of the dense model |
| --expert-tensor-parallel-size | Expert layer tensor parallelism | Same as TP(Recommended to set to 1 for fine-grained MoE models) |
| --moe-layer-freq | MoE layer frequency pattern | 1 |

### Router Arguments
| Argument | Description | Default |
|----------|-------------|---------|
| --moe-router-load-balancing-type | Load balancing: aux_loss, seq_aux_loss, global_aux_loss, sinkhorn, quantile_balancing, none | aux_loss |
| --moe-router-quantile-balancing-estimation-scope | Quantile population: micro_batch or global_batch | micro_batch |
| --moe-router-qb-num-bins | Uniform histogram bins per expert for global-batch quantile balancing | 1000 |
| --moe-router-qb-bias-space | Global-batch QB selection and histogram space: score or logit | score |
| --moe-router-qb-logit-initial-bound | Initial symmetric histogram bound for logit-space QB | 16.0 |
| --moe-router-topk | Number of experts per token | 2 |
| --moe-router-score-function | Score function: softmax, sigmoid | softmax |
| --moe-router-pre-softmax | Softmax before top-k | False |
| --moe-router-num-groups | Groups for group-limited routing | None |
| --moe-router-group-topk | Selected groups in group-limited routing | None |
| --moe-router-enable-expert-bias | Dynamic per-expert bias | False |
| --moe-router-bias-update-rate | Bias update rate | 1e-3 |
| --moe-router-fusion | Enable router fusion | False |
| --moe-router-dtype | Router precision: fp32, fp64 | None |
| --moe-router-padding-for-fp8 | Pad for FP8 alignment | False |

### Loss and Regularization
| Argument | Description | Default |
|----------|-------------|---------|
| --moe-aux-loss-coeff | Auxiliary loss coefficient | 0.0 |
| --moe-z-loss-coeff | Z-loss coefficient | None |
| --moe-input-jitter-eps | Input jitter epsilon | None |

### Token Dispatching
| Argument | Description | Default |
|----------|-------------|---------|
| --moe-token-dispatcher-type | Dispatcher: allgather, alltoall, flex | alltoall for expert TP × EP = 1, otherwise flex (ncclep backend) |
| --moe-enable-deepep | Enable DeepEP (with flex) | False |
| --moe-expert-capacity-factor | Capacity factor | None |
| --moe-pad-expert-input-to-capacity | Pad to capacity | False |
| --moe-token-drop-policy | Drop policy: probs, position | probs |
| --moe-permute-fusion | Fuse permutation ops | False |

### Performance Optimization
| Argument | Description | Default |
|----------|-------------|---------|
| --moe-grouped-gemm | Use GroupedGEMM; disable with --no-moe-grouped-gemm | True |
| --overlap-moe-expert-parallel-comm | Batch-level EP overlap | False |
| --delay-wgrad-compute | Split dgrad/wgrad compute | False |
| --moe-shared-expert-intermediate-size | Shared expert FFN size | None |
| --moe-shared-expert-overlap | Overlap shared expert | False |

### Memory and Checkpointing
| Argument | Description | Default |
|----------|-------------|---------|
| --moe-layer-recompute | Recompute MoE layer | False |
| --moe-use-upcycling | Enable upcycling | False |
| --moe-upcycling-granularity | Upcycling granularity | 1 |

### Miscellaneous
| Argument | Description | Default |
|----------|-------------|---------|
| --moe-per-layer-logging | Per-layer logging | False |
| --moe-router-force-load-balancing | Force load balancing (experimental) | False |

## Examples
```bash
#!/bin/bash

# Runs Mixtral 8x7B model on 32 H100/A100 GPUs

export CUDA_DEVICE_MAX_CONNECTIONS=1

GPUS_PER_NODE=8
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-"29500"}
NNODES=${NNODES:-"4"}
NODE_RANK=${RANK:-"0"}
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

CHECKPOINT_PATH=$1
TOKENIZER_MODEL=$2
DATA_PATH=$3

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE
    --nnodes $NNODES
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)

MODEL_ARGS=(
    --disable-bias-linear
    --seq-length 4096
    --max-position-embeddings 32768
    --num-layers 32
    --hidden-size 4096
    --ffn-hidden-size 14336
    --num-attention-heads 32
    --init-method-std 0.01
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --normalization RMSNorm
    --position-embedding-type rope
    --swiglu
    --untie-embeddings-and-output-weights
    --group-query-attention
    --num-query-groups 8
    --no-masked-softmax-fusion
    --no-position-embedding
)

MOE_ARGS=(
    --num-experts 8
    --expert-model-parallel-size 8
    --moe-router-load-balancing-type aux_loss
    --moe-router-topk 2
    --moe-aux-loss-coeff 1e-2
    --moe-grouped-gemm
    --moe-permute-fusion
    --moe-token-dispatcher-type alltoall
)

DATA_ARGS=(
    --tokenizer-type Llama2Tokenizer
    --tokenizer-model ${TOKENIZER_MODEL}
    --data-path $DATA_PATH
    --split 99990,8,2
)

TRAINING_ARGS=(
    --micro-batch-size 1
    --global-batch-size 128
    --lr 1e-4
    --train-iters 500000
    --lr-decay-iters 320000
    --lr-decay-style cosine
    --min-lr 1.0e-5
    --weight-decay 0.1
    --lr-warmup-iters 500
    --clip-grad 1.0
    --bf16
    --overlap-grad-reduce
    --overlap-param-gather
)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 4
    --num-layers-per-virtual-pipeline-stage 8
    --sequence-parallel
    --use-distributed-optimizer
)

LOGGING_ARGS=(
    --log-interval 1
    --save-interval 10000
    --eval-interval 1000
    --eval-iters 10
    --save $CHECKPOINT_PATH
    --load $CHECKPOINT_PATH
    --tensorboard-dir "${CHECKPOINT_PATH}/tensorboard"
    --ckpt-format torch_dist
    --auto-detect-ckpt-format
)

torchrun ${DISTRIBUTED_ARGS[@]} pretrain_gpt.py \
    ${MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${LOGGING_ARGS[@]}
```

</details>

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](https://github.com/NVIDIA/Megatron-LM/blob/main/CONTRIBUTING.md) for guidelines.

## Support

- GitHub Issues: [Report bugs or request features](https://github.com/NVIDIA/Megatron-LM/issues)
- Documentation: [Full documentation](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)
- Performance: [Latest MoE training performance summary](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-summary.html)


## Citation

If you use Megatron Core MoE in your research, please cite:

```bibtex

@article{megatron-lm,
  title={Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism},
  author={Shoeybi, Mohammad and Patwary, Mostofa and Puri, Raul and LeGresley, Patrick and Casper, Jared and Catanzaro, Bryan},
  journal={arXiv preprint arXiv:1909.08053},
  year={2019}
}

@article{moe-parallel-folding,
    title={MoE Parallel Folding: Heterogeneous Parallelism Mappings for Efficient Large-Scale MoE Model Training with Megatron Core}, 
    author={Liu, Dennis and Yan, Zijie and Yao, Xin and Liu, Tong and Korthikanti, Vijay and Wu, Evan and Fan, Shiqing and Deng, Gao and Bai, Hongxiao and Chang, Jianbin and Aithal, Ashwath and Andersch, Michael and Shoeybi, Mohammad and Yao, Jiajie and Zhou, Chandler and Wu, David and Li, Xipeng and Yang, June},
    year={2025},
    journal={arXiv preprint arXiv:2504.14960},
}
```
