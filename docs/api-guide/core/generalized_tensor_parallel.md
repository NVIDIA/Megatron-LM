# Generalized Tensor Parallelism (GTP)

> 📄 **Tech Report Available!** Read the GTP technical report on arXiv: [*Generalized Tensor Parallelism: Powering Trillion-Parameter LLM Training at 10+ EFLOP/s*](https://arxiv.org/abs/2611.32057) (`arXiv:2611.32057`).

> 📦 **Requires TransformerEngine >= 2.19** (GTP support is merged into TE main). On an older TE, GTP is disabled at import (`HAVE_GTP = False`) and enabling it raises an `ImportError` — please install TransformerEngine >= 2.19.

**Generalized Tensor Parallelism (GTP)** is a lightweight, high-performance, memory-efficient distributed-training strategy implemented jointly in Megatron-LM and TransformerEngine. It **shards weight tensors across a GTP process group and reconstructs them on demand via asynchronous all-gather**, so larger models fit in the same memory without sacrificing throughput — the communication is overlapped with computation rather than added to it.

GTP splits the weight-parallel domain into two orthogonal sub-axes — **`GTP = TP × GTP_remat`** — so every rank stores `1/(TP × GTP_remat)` of each linear weight, its gradient and its optimizer state; the distributed optimizer further splits the optimizer state across the weight's replicas.

> **Terminology.** In the [tech report](https://arxiv.org/abs/2611.32057), `TP × GTP_remat` is the *GTP degree* `p = t × r`, `GTP_remat` is the *re-materialization degree* `r`, the ranks sharing one TP partition form a *weight group*, and EGTP_remat is the *EGTP degree* `r_e`.

**GTP_remat applies ZeRO-3 / FSDP parameter sharding within a weight group**, and obeys the same contract: shard the weight (plus grad), all-gather it just before it is needed, use it, free it, reduce-scatter the gradient on the way back. The weight group is `GTP_remat` of the ranks that would otherwise hold identical TP partitions; `GTP_remat` = all of them gives FSDP, 1 gives plain TP + DP, and values in between give HSDP. What distinguishes it from the familiar ZeRO-3 / FSDP implementations is *how it composes with TP* and *how finely* it materializes:

- **It sits on top of TP.** The `TP` slice stays sharded through the GEMM, and only the `GTP_remat` slice is rebuilt, so GTP_remat composes with TP instead of replacing it. The weight group can be placed inside an NVLink domain, while the once-per-step replica synchronization crosses slower links.
- **It materializes one weight per GEMM, not a module.** Each `GTPShardedParam` gathers, computes and frees on its own schedule, which is what makes the per-weight prefetch chain (§3.4) and the low-precision gather (§1.3) possible — see the FSDP contrast in §1.1.

| slice | stored | at GEMM time |
|---|---|---|
| **`TP`** | `1/TP` of the weight, permanently | **stays sharded** — ordinary tensor parallelism; the output is TP-sharded |
| **`GTP_remat`** | `1/GTP_remat` of the TP slice, permanently | **rematerialized**: all-gathered across the `GTP_remat` group just before the GEMM, so the GEMM sees the full TP slice; freed afterwards, and the wgrad is reduce-scattered back on the way out |

Each all-gather is issued one consume ahead (one MoE block ahead for routed experts) and each wgrad reduce-scatter is finalized lazily via a per-chain bounded FIFO queue (up to `GTP_CONFIG.wgrad_finalize_depth` steps later on non-grouped dense chains, or one step later on grouped MoE and partial-CG chains; §3.8), so both can overlap neighbouring compute in forward *and* backward. Note the two cuts do not always fall on the same axis of the weight (§1.4).

**Turning it on.** The `GTP_remat` degree is `gtp_weight_remat_size`, derived from `--tensor-parallel-num-weight-shards` (= `tensor_model_parallel_size × gtp_weight_remat_size`). At **`gtp_weight_remat_size = 1` GTP is inactive and the path is byte-identical to plain TP + DP**, so it is safe to leave in the code path. It composes orthogonally with TP / SP / EP / DDP / CUDA Graphs.

**Scope of this document**: a high-level summary of GTP_remat — design intent, public CLI surface, and Megatron-LM ↔ TransformerEngine integration touchpoints. For the full design, analysis and evaluation, see the GTP tech report ([arXiv:2611.32057](https://arxiv.org/abs/2611.32057); citation in [§5](#5-citation)).

**Source** (all under `megatron/core/tensor_parallel/`):

| Module | Contents |
|---|---|
| `generalized_tensor_parallelism.py` | Sharding, prefetch chains and gather buffers, RS buffer cache, DDP and checkpoint hooks |
| `gtp_api.py` | Public surface and `HAVE_GTP` gate |
| `gtp_placements.py` | Placement descriptors (`row_shard`, `whole_matrix`) and whole-matrix expert storage / packing (§3.8) |
| `gtp_cuda_graphs.py` | Per-capture communication tracking and graph wgrad rings |
| `gtp_parallel_layout.py` | Weight / token views for batch and sequence partitioning (§2.8) |
| `gtp_symmetric_memory.py` | NCCL symmetric-memory pools (§2.7) |
| `gtp_wgrad_accumulation.py`, `gtp_eager_wgrad.py` | `output_layer` wgrad accumulation window and eager wgrad rings (§3.5, §3.6) |
| `gtp_ckpt_util.py` | Checkpoint helpers |

Low-precision tensor primitives (FP8 / MXFP8 / NVFP4) stay in TransformerEngine.

**Outline:**

- [Generalized Tensor Parallelism (GTP)](#generalized-tensor-parallelism-gtp)
  - [1. Features](#1-features)
    - [1.1 Fine-grained, per-weight materialization \& gradient reduction](#11-fine-grained-per-weight-materialization--gradient-reduction)
    - [1.2 CUDA graph compatibility](#12-cuda-graph-compatibility)
    - [1.3 Low-precision gather (native FP8 / NVFP4 param)](#13-low-precision-gather-native-fp8--nvfp4-param)
      - [Per-microbatch schedule](#per-microbatch-schedule)
      - [Communication volume breakdown](#communication-volume-breakdown)
      - [GTP + NVFP4 (native NVFP4 param)](#gtp--nvfp4-native-nvfp4-param)
    - [1.4 Composability with TP / SP / EP / DDP](#14-composability-with-tp--sp--ep--ddp)
    - [1.5 Opt-in, minimally invasive integration](#15-opt-in-minimally-invasive-integration)
    - [1.6 Optimizer-agnostic (Adam + Muon)](#16-optimizer-agnostic-adam--muon)
    - [1.7 Scaling](#17-scaling)
    - [1.8 Native distributed checkpointing (DCP)](#18-native-distributed-checkpointing-dcp)
  - [2. Usage](#2-usage)
    - [2.1 Knob summary](#21-knob-summary)
    - [2.2 Required flags](#22-required-flags)
    - [2.3 High-priority streams (Blackwell and later)](#23-high-priority-streams-blackwell-and-later)
    - [2.4 Minimal end-to-end example](#24-minimal-end-to-end-example)
    - [2.5 Tuning knobs](#25-tuning-knobs)
    - [2.6 FP32-accumulation wgrad reduce-scatter (optional)](#26-fp32-accumulation-wgrad-reduce-scatter-optional)
    - [2.7 NCCL symmetric-memory GTP communication (optional)](#27-nccl-symmetric-memory-gtp-communication-optional)
    - [2.8 Batch and sequence partitioning within GTP_remat](#28-batch-and-sequence-partitioning-within-gtp_remat)
  - [3. Implementation details](#3-implementation-details)
    - [3.1 GTP\_remat architecture (Mcore ↔ TE integration)](#31-gtp_remat-architecture-mcore--te-integration)
      - [What the flags do under the hood](#what-the-flags-do-under-the-hood)
      - [Class hierarchy: which linears shard](#class-hierarchy-which-linears-shard)
      - [Buffer / memory management](#buffer--memory-management)
      - [Overlap design summary](#overlap-design-summary)
        - [wgrad-before-dgrad schedule  *(deferred to a follow-up MR)*](#wgrad-before-dgrad-schedule--deferred-to-a-follow-up-mr)
        - [Recompute-forward prefetch chain  *(GTP\_remat + activation recompute)*](#recompute-forward-prefetch-chain--gtp_remat--activation-recompute)
    - [3.2 DDP buckets with (E)GTP\_remat](#32-ddp-buckets-with-egtp_remat)
      - [Ordering invariants](#ordering-invariants)
      - [Why this design works](#why-this-design-works)
      - [Bucketing and gradient scaling](#bucketing-and-gradient-scaling)
    - [3.3 Distributed checkpointing (DCP)](#33-distributed-checkpointing-dcp)
    - [3.4 Prefetch-chain construction and its design assumptions](#34-prefetch-chain-construction-and-its-design-assumptions)
      - [Explicit chain registration](#explicit-chain-registration)
      - [Grouped-expert chains (one-block-ahead)](#grouped-expert-chains-one-block-ahead)
    - [3.5 GTP\_remat + Multi-Token Prediction (MTP)](#35-gtp_remat--multi-token-prediction-mtp)
      - [What MTP does to the chain](#what-mtp-does-to-the-chain)
      - [How the chain supports it](#how-the-chain-supports-it)
      - [Configuration traps](#configuration-traps)
    - [3.6 CUDA graph integration](#36-cuda-graph-integration)
      - [Direct GTP-stream collective dispatch](#direct-gtp-stream-collective-dispatch)
      - [Cross-graph backward reduce-scatter overlap](#cross-graph-backward-reduce-scatter-overlap)
    - [3.7 Per-parameter alignment padding](#37-per-parameter-alignment-padding)
      - [Where padding lands](#where-padding-lands)
      - [Why pad this way](#why-pad-this-way)
      - [Trade-off](#trade-off)
    - [3.8 Bounded FIFO wgrad reduce-scatter queue \& symmetric send-buffer recycling](#38-bounded-fifo-wgrad-reduce-scatter-queue--symmetric-send-buffer-recycling)
    - [3.9 Whole-matrix expert placement](#39-whole-matrix-expert-placement)
  - [4. Testing](#4-testing)
  - [5. Citation](#5-citation)

---

## 1. Features

### 1.1 Fine-grained, per-weight materialization & gradient reduction

Each weight is sharded 1/N across a GTP_remat group along `out_features`, stored as a `GTPShardedParam` subclass of `nn.Parameter`. Materialization and gradient reduction are both **per-weight, per-call** — not per-model or per-module:

- **Prefetch chains for AG**: weights are grouped into chains (§3.4). Each use of a weight — forward, backward (dgrad) or activation-recompute forward — is a position in its chain's schedule, and the use issues the gathers of the uses `depth` gathers ahead (default 1): during fwd, layer *i*'s AG overlaps with layer *i−1*'s GEMM; during bwd, with layer *i+1*'s dgrad. Recompute uses are part of the same chain, with gather buffers of their own (§3.1 *Recompute uses*). One GEMM of runway covers a gather that stays inside the NVLink domain, but **not one that leaves it** — the case for MoE routed-expert weights, which also dominate the bytes gathered per block; those get their own *one-block-ahead* chains — see §3.4 *Grouped-expert chains*.
- **Gather buffers**: a chain gathers into gather buffers of its own. A weight gets a fixed buffer per layout on its first use, so its gathered storage never moves; each buffer remembers the gather it holds, and a use whose buffer does not hold its weight gathers on demand. A schedule therefore only decides *when* gathers are issued, never whether a read is correct.
- **Deferred RS finalize for wgrad**: `wgrad_reduce_scatter` on param *i* launches an **async** reduce-scatter (handle stashed in `_wgrad_rs_handle`), pushes it onto its chain's FIFO in-flight queue (`_INFLIGHT_WGRAD_RS[chain_id]`), and returns `None` to autograd — the wgrad is NOT finalized into `main_grad` yet. Finalization is **deferred up to `depth` steps** (`_max_inflight_wgrad_rs()`: `GTP_CONFIG.wgrad_finalize_depth` (default `4`) on non-grouped dense chains in eager mode and `full_iteration` CUDA graphs; `GTP_CONFIG.grouped_wgrad_finalize_depth` (default `1`) on eager grouped MoE chains; pinned to `1` on partial per-layer and graphed grouped chains; §3.8): once a newer RS pushes the queue past `depth`, the oldest entry is popped, waited, accumulated into `main_grad`, and signalled to DDP's `register_grad_ready` hook. It drains earlier when a new RS targets the same weight. A per-backward autograd callback (`_schedule_drain_at_backward_end`) drains any remaining queued entries at the end of each backward pass (including nested/overlapping backwards), while the chain head uses a synchronous RS and the end-of-backward fence collects any residual entries. Under `--gtp-remat-nccl-ub`, event-guarded symmetric send-buffer recycling (`_recycle_inflight_symm_wgrad_buf`) keeps dense HBM flat across depths (§3.8).
- **Cold start only**: a chain's first weight in each pass, and every weight's very first use, gathers on demand; from the second fence on, an eager chain's plan prefetches even its first gathers at the start of the iteration.

Contrast with FSDP: FSDP implementations gather through module hooks (typically per Transformer block), so a module's first GEMM waits for all of its gathers, and a hook cannot reach inside a fused operator (a fused MoE layer's FC1 also waits for FC2's weights). GTP_remat works at individual-GEMM granularity, gathers the quantized shard directly, with per-chain gather buffers and a bounded-FIFO deferred RS finalizer.

> **FSDP can't shrink into GTP_remat because FSDP's overlap is bucket-grained by design** — bucket granularity exists *to avoid* paying NCCL launch latency on tiny params (LayerNorm γ/β, biases, Mamba `dt_bias`/`D`/`A_log`) and *to avoid* the per-weight scheduling state that GTP_remat relies on (per-param prefetch chain, gather buffers, stream choreography). Removing buckets doesn't make FSDP faster; it makes FSDP into GTP_remat, with all the engineering that entails — selective wrapping (only large GEMM weights), per-weight prefetch chain, per-weight gather buffers, and explicit AG/RS stream choreography on a side stream so external drains have something meaningful to wait on.

### 1.2 CUDA graph compatibility

CG compatibility is designed-in from day one, not retrofitted. The entire sync / buffer / chain architecture is shaped around making **captured fwd/bwd replays produce identical bit-for-bit behavior** — without the usual capture-vs-eager pitfalls that force other weight-sharding schemes to either disable CG or require special handling.

- **Chains never cross the capture axis** (`GTPChain.GRAPHED` / `GTPChain.UNGRAPHED`, plus the separate grouped-expert FC1 and FC2 chains of §3.4). A use only prefetches uses of its own chain, so a captured traversal never reaches into eager Python and vice-versa.
- **`torch.cuda.Event(external=True)`** for each gather buffer's `ready_event` and the `rs_event` — the events survive CG capture boundaries and can be waited on from replay-time streams.
- **Fixed gather storage**: a weight's gather buffer is assigned on its first use and never moves, so replays read the same buffer address as capture. Captured reduce-scatter tickets in `GTPWeightCache` keep their buffer exclusively for the same reason.
- **Captures bake in their own prefetches**: on a graphed chain a prefetch is always issued (never skipped because a warmup pass left the buffer holding the weight), and a use reads a prefetched gather only if the use before it in the chain's order issued it — never the chain head's. Warmup passes run eagerly between captures and can rewrite what a buffer holds (a BF16 weight's forward and backward uses share one), so the runner restores the graphed chains' buffer state around them (`preserve_graphed_gather_state`).
- **Allocate-in-pool at creation** (`set_cuda_graph_mempool` + `cuda_graph_pool_allocation`): GRAPHED-chain AG/RS buffers and quantized weight storage are allocated **directly into the CG memory pool** at first creation (during warmup, before capture), so no CUDA allocations happen inside the captured graph and no post-hoc reallocation/clone is needed. UNGRAPHED buffers stay in regular allocator memory.
- **Order learned during warmup**: a chain's first-use order and gather buffers are recorded on the first (eager warmup) pass, so their Python side effects never execute for the first time inside a captured graph.
- **DDP hook manual triggering**: `register_grad_accum_hook` stores the DDP hook on the param; `_CudagraphReplayNode.backward` calls it manually after replay (since `AccumulateGrad` hooks are silenced by replay). This is also how the `assert self.grad_reduce_handle is not None` failure from partial-CG + overlap-grad-reduce is resolved.
- **Warmup is side-effect-free on `main_grad`**: GTP_remat accumulates wgrad into `main_grad` *inside* the backward (the fusion path returns wgrads as graph outputs instead). Graph capture only *records* ops; it never runs them. But `create_fwd_graph` runs an **eager** warmup fwd+bwd before capturing. That warmup backward executes GTP_remat's `main_grad.add_`. Its deferred cascade adds a reduce-scatter still in flight from another module (the prior backward's wgrad) into that module's `main_grad`. And `create_cudagraphs()` runs *after* `finalize_model_grads`. So this overwrites the finalized (reduced + per-token-scaled) grads and spikes the step's grad norm. **Fix**: `create_fwd_graph` snapshots the grads its warmup touches — own params + every weight with an in-flight reduce-scatter (`inflight_wgrad_reduce_scatter_weights`) — via `_backup_grads_before_capture`, then restores them after capture. The bwd graph has no warmup, so it needs none. Bounded to one module's grads.
- **Graph-owned two-stage backward drain**: Stage 1 joins only the all-gather streams used by the current graph and records `bwd_completion_event`, allowing the next backward graph to start. Stage 2 drains that graph's reduce-scatters, accumulates the result into `main_grad`, and releases its persistent wgrad-ring slots. See [§3.6](#cross-graph-backward-reduce-scatter-overlap).
- **Per-capture stream tracking**: `track_gtp_capture_comms()` records the params and AG/RS streams each capture actually uses, so a graph joins and drains only its own side streams.

### 1.3 Low-precision gather (native FP8 / NVFP4 param)

Wire bandwidth scales with the **quantized** size, not BF16 size — GTP_remat composes with low-precision training rather than fighting it. The shard is stored as a native **MXFP8**, native **NVFP4**, or **BF16** weight, gathered with the following mechanics:

- **Native MXFP8 param — `mxfp8` + `--fp8-param-gather` (always paired, see §2.1).** The shard **is** a native `MXFP8Tensor` (§3.1); the optimizer writes FP32 master → FP8 once per step (off the forward critical path), and the forward **all-gathers the FP8 shard directly** — no per-microbatch quantize, no cast. The rowwise (fwd) / columnwise (bwd) view comes from a *separate* gather-quantizer copy (`_gtp_gather_quantizer`), leaving the param's own quantizer for the optimizer's write path.
- **Native NVFP4 param — `--fp4-param-gather` (required).** Same shape as MXFP8: the shard **is** a native `NVFP4Tensor`, all-gathered as packed 4-bit (`kFloat4E2M1`) and optimizer-maintained, no per-microbatch quantize. See the *GTP + NVFP4* subsection below.
- **BF16 (no FP8/NVFP4 params).** The BF16 shard is all-gathered as-is.
- **Coalesced NCCL**: `grouped_gather_along_first_dim` uses `torch.distributed._coalescing_manager` to batch E experts' AGs into a single NCCL op.
- **Padding**: shards are allocated **already padded** so each rank's dim0 stays `pad_for_alignment`-divisible (MXFP8: 32). Column-parallel pads the per-TP slice (`out_features / tp_size`) to a multiple of `pad_for_alignment × gtp_remat_size` so it survives TE's TP split aligned; row-parallel / Megatron-local pad the TP-local tensor directly (§3.1). Padding lands contiguous at the tail, so stripping is one trailing slice (`tensor[:-pad_length]`). For how that tail maps onto individual per-rank shards, and why `num_zeros` accounting has to account for it, see §3.7.

#### Per-microbatch schedule

```
Steady-state fwd (MXFP8 native FP8 param / BF16):
    default: ──GEMM(W_0)───────────────────GEMM(W_1)───────────────────GEMM(W_2)──...
    ag_str:                       [AG_issue W_1]            [AG_issue W_2]
                              (no per-microbatch quantize: the FP8 shard is
                               maintained by the optimizer; BF16 gathers as-is)

Steady-state bwd (MXFP8 / BF16):
    default: ──bwd GEMMs(W_i)──...
    ag_str:               [AG_issue W_{i-1}]
                          (columnwise view of the same FP8 shard; no quant)
```

For the native-FP8 (MXFP8), native-NVFP4, and BF16 paths the forward all-gather is a **single** NCCL op per weight dispatched directly on GTP's dedicated high-priority `ag_stream` (`async_op=False` inside `with torch.cuda.stream(ag_stream)`), with no per-microbatch quantize or GTP_remat-group amax on the critical path (the standard DP-group FP8 amax allreduce in `reduce_and_update_fp8_tensors` is unchanged by GTP_remat). Because the NCCL kernel executes directly on `ag_stream` (overlapping with compute-stream GEMMs) and records the gather buffer's `ready_event` immediately after issue, consumers order via a single `compute_stream.wait_event(ready_event)` with no c10d `ncclStream` bounce or second wait-time synchronization across eager, partial-CG, and full-iteration CUDA graphs.

#### Communication volume breakdown

Per-microbatch per-weight comm budget (assuming bf16 wgrad reduce-scatter):

| Format | Block | Data B/elem | Scale_inv B/elem | Per-elem | Fwd AR(amax)                   | Fwd AG | Bwd AG | Wgrad RS (bf16) | Total B/elem | vs BF16        |
|--------|-------|-------------|------------------|----------|--------------------------------|--------|--------|-----------------|--------------|----------------|
| BF16   | n/a   | 2.0000      | —                | 2.0000   | —                              | 2.0000 | 2.0000 | 2.0000          | 6.0000       | 1.00× (baseline) |
| MXFP8  | 32    | 1.0000      | 1/32 = 0.0313    | 1.0313   | — (microscale, no global amax) | 1.0313 | 1.0313 | 2.0000          | 4.0626       | 0.68× (–32%)   |
| NVFP4  | 16    | 0.5000      | 1/16 = 0.0625    | 0.5625   | — (scale set at opt-step quantize) | 0.5625 | 0.5625 | 2.0000          | 3.1250       | 0.52× (–48%)   |

How to read the columns:
- `Per-elem` = `Data B/elem + Scale_inv B/elem` — wire cost of one quantized weight buffer (data + scale_inv together).
- `Fwd AG` and `Bwd AG` each carry the quantized buffer once, so they equal `Per-elem`. Bwd all-gathers the same FP8 shard (columnwise view) — no re-quantize, no AR(amax).
- `Wgrad RS (bf16)` = 2.0 B/elem — gradient is reduce-scattered in bf16 regardless of weight precision.
- `Fwd AR(amax)` — none per microbatch for either native format: MXFP8 is microscale-only, and native NVFP4 carries its block scales in the gathered buffer with the per-tensor scale set at the optimizer-step quantize (not per forward).
- `Total B/elem` = `Fwd AG + Bwd AG + Wgrad RS` — there is no per-microbatch amax AR to add.

Gathering the pre-quantized weight attacks AG only: the AG portion shrinks ~72% from BF16 → NVFP4, but RS is untouched, so the wgrad RS becomes the dominant comm path in NVFP4 (~64% of the budget at bf16 RS, ~78% at fp32 RS).

#### GTP + NVFP4 (native NVFP4 param)

NVFP4 GTP_remat keeps each shard as a native `NVFP4Tensor` and all-gathers it as packed 4-bit (`kFloat4E2M1`) — the native-param path, mirroring native MXFP8: the distributed optimizer writes the NVFP4 shard directly once per step and the forward all-gathers it with no per-microbatch quantize.

- **`--fp4-param-gather` is mandatory.** Without it NVFP4 GTP falls back to a BF16 all-gather that trips TE's scaling-mode assert (`DELAYED` vs `NVFP4`); `validate_args` enforces it and raises early.
- **Mixed-precision models (per-layer quant config).** A model may assign recipes per layer — e.g. NVFP4 default, MXFP8 for `mixer.out_proj`, BF16 for attention (`linear_qkv`/`linear_proj`) and latent MLPs. NVFP4 params gather natively as above. MXFP8-recipe layers whose params are stored in BF16 are all-gathered in **BF16** and quantized by the layer's **own MXFP8 recipe** inside TE (not the global recipe). BF16-recipe layers gather BF16 unchanged.

### 1.4 Composability with TP / SP / EP / DDP

- **TP** (intra-layer): orthogonal axis — GTP_remat shards `out_features` regardless of TP's parallel mode (column or row). 2D grid naturally formed via `tp_group × gtp_remat_group`.

> ⚠️ **The two cuts are not always on the same axis.** `GTP_remat` **always** slices `out_features` (dim 0) of the TP-local weight — independent of TP's `partition_dim`:
>
> | linear | TP cuts | `GTP_remat` cuts | |
> |---|---|---|---|
> | **column-parallel** (`linear_qkv`, `linear_fc1`) | `out_features` | `out_features` | same axis → `out_features/(TP × GTP_remat)` |
> | **row-parallel** (`linear_proj`, `linear_fc2`) | `in_features` | `out_features` | **perpendicular** → `in_features/TP` × `out_features/GTP_remat` |
> | **duplicated** (`fc1_latent_proj`, `fc2_latent_proj`) | none (weight replicated across TP) | `out_features` | GTP_remat only → `out_features/GTP_remat`; full output reconstructed via AG. Requires `--gtp-remat-opt-in-modules moe_latent_proj`. |

- **SP** (sequence-parallel): transparent — GTP_remat operates at weight dim, SP at sequence dim.
- **EP** (MoE): `GroupedLinear` with GTP_remat → each routed expert sharded across `EXPERT_GTP_WEIGHT_REMAT_GROUP`, independent of EP. MoE AllToAll (HybridEP, within an NVLink domain) runs independently of the EGTP_remat AG/RS, whose groups span NVLink domains.
- **DDP**: GTP_remat bypasses autograd's grad accumulator (async RS returns `None`; `_wait_reduce_scatter(finalize_grad=True)` accumulates directly into `main_grad`). DDP registers its grad-ready hook on GTP_remat params via `register_grad_accum_hook` (not autograd's `AccumulateGrad`); GTP_remat invokes it after the `main_grad` add (eager path) and from `_CudagraphReplayNode.backward` (captured path), i.e. **after** the wgrad lands in `main_grad`, so a bucket's DDP reduce-scatter runs strictly after every GTP_remat param's `{RS → main_grad add}` — never over a stale `main_grad` — and DDP↔GTP_remat NIC deadlock at IB scale is avoided. See §3.2.

### 1.5 Opt-in, minimally invasive integration

- **TE is GTP-agnostic.** Mcore builds the plain TE linear with an already-sharded `out_features` and attaches a `GTPShardedParam` *after* construction; TE dispatches through its generic **`DistributedWeight` protocol** (gates on `is_distributed_weight`) and takes no GTP argument, so there is no framework-level refactor and callers never thread a group (§3.1).
- **Opt-in by linear *class*; sharding stays per-*weight*.** Which linears participate is decided per TE class at construction — no `gtp_remat_group` is threaded through upper-level modules. Small tensors (LayerNorm γ/β, biases, Mamba SSM params, MoE router) always stay full; MoE latent-proj MLPs default to full but can be opted in via `--gtp-remat-opt-in-modules moe_latent_proj` when the projection size is large enough. See §3.1 [Class hierarchy](#class-hierarchy-which-linears-shard) for the full per-class breakdown.
- **Off is a byte-for-byte no-op.** When the resolved group is `None`/size-1, `_gtp_pre_init` leaves `out_features` unsharded and `_gtp_attach_post_init` short-circuits (as does `wrap_module_params_gtp` for Megatron-local linears); when `gtp_weight_remat_size == 1` the `layers.py` GTP_remat path is skipped entirely.
- **Chain setup is one call.** `classify_gtp_remat_chains(model, ...)`, called by `training.py` after the DDP wrap, resets chain state, registers the default chains, tags params with their names (for readable schedule tables) and sets every `GTPShardedParam`'s `chain_id` from `cuda_graph_modules` (§3.4).
- **Knobs.** `GTPRematConfig` fields, set via `update_gtp_config` (§2.5).

### 1.6 Optimizer-agnostic (Adam + Muon)

GTP_remat runs under both the standard **Adam** `DistributedOptimizer` and **Muon** (the `LayerWiseDistributedOptimizer`), DCP save/load included:

- **Adam** shards optimizer state over the gtp_remat/egtp_remat-excluded replicate group, like any GTP_remat run (§3.2).
- **Muon** keeps matrix params *whole* (Newton–Schulz needs the full 2D weight). A GTP_remat-replicated whole param (e.g. MoE router, latent-proj MLPs by default) then lands on one checkpoint key shared by all GTP_remat peers, so the LayerWise optimizer folds `gtp_rank` into its `replica_id` — exactly one peer writes (the optimizer-state analog of the model-side fold in §3.3).
- **Split-QKV is layout-invariant.** Muon orthogonalizes a fused `linear_qkv` weight as separate **q**, **k** and **v** blocks, and *whether* it does must not depend on the parallel layout. Splitting and not splitting are **two different update rules**, not small perturbations of one: q is typically far larger than k and v, so orthogonalizing the fused matrix lets q dominate the spectrum the k and v rows are scaled by. Newton–Schulz is a nonlinear iteration, so the gap compounds over steps rather than averaging out — the same weight would train differently at TP1 than under GTP_remat.
  - **Decide on the across-shards row count** — `local × gtp_remat_size − pad` — **never on this rank's shard.** GTP_remat row-shards dim 0, so a shard-local divisibility test flips to `False` the moment the GTP_remat degree stops dividing the query-group count: the split then vanishes on every GTP_remat rank while TP1, holding all the rows, keeps it.
  - **Split *after* the all-gather**, never before — a row shard cuts q/k/v mid-boundary. The split is therefore reachable on the **`duplicated`** Newton–Schulz mode only (`--muon-tp-mode`, default `duplicated`).
  - **`auto` is pinned to `duplicated`** whenever a split is requested, since its shape-based cost model has no notion of `qkv_split_shapes` and could otherwise drop the split on some shapes and keep it on others.
  - **`blockwise` and `distributed`, chosen explicitly, fall back** to whole-matrix Newton–Schulz and **warn once**, since neither keeps a q/k/v boundary. `duplicated`, the default, is the path that gets the split.
- **`--muon-tp-mode layer_sharded`** assigns each 2D weight one Newton–Schulz home rank in the GTP_remat × TP domain and moves shards there and back with all-to-all: the same math as `duplicated`, without redundant Newton–Schulz. It requires the layer-wise distributed optimizer and `--muon-no-split-qkv`.
- **Communication-free Muon step for routed experts (`--gtp-storage-placement=whole_matrix`):** eliminates the optimizer-step matrix gather/scatter entirely for MoE routed experts by storing complete EP-local expert matrices on owning EGTP ranks instead of row-sharding every expert. Each owner holds its complete weights, reduced gradients, FP32 masters, and momentum locally so Newton–Schulz runs with zero communication and lower peak reserved memory, while forward/backward collective volume and numerics match `row_shard`. See [§3.9 Whole-matrix expert placement](#39-whole-matrix-expert-placement).
- **Native-FP8 optimizer-state matching (Muon path).** The save-side dequantize (§3.3) hands DCP a *fresh* BF16 tensor, which breaks the id-based optimizer-param → model-`ShardedTensor` match for every native-FP8 GTP_remat weight. The dequantized copy carries a `_gtp_dequant_src` backlink to the live FP8 param, and `_backfill_gtp_sharded_param_map` reuses the model's **own** entry (backlink first, tagged-name second) — preserving its full offsets (expert axes included) and `replica_id`. Only truly-unmatched params (the SSM `in_proj` weights, saved through split factories) take the per-shard rebuild, which refuses expert-parallel params rather than emit EP-colliding shards.

Neither path adds a GTP_remat-specific checkpoint format or call site.

### 1.7 Scaling

Effective per-GPU weight size = `W / (TP × GTP_remat)`. Example: TP=4 + GTP_remat=8 stores 1/32 of each weight per GPU; with NVFP4 the stored shard and each all-gather are also ~3.6× smaller than BF16 (§1.3).

**Weak scaling.** GTP_remat fixes the shard width and grows the job by adding data-parallel replicas (DP = #GPUs / (TP × GTP_remat) with PP = CP = 1), so per-GPU compute stays constant while only the DP gradient reduction widens with scale.

The best GTP_remat size is model- and cluster-dependent — driven by weight sizes, per-GPU memory headroom, and which collectives can be kept on fast links — so there is no single recommended value. The example below runs on **GB300 NVL72** (72-GPU NVLink domains) and uses **GTP64/EGTP8/EP64**, which places communication as:

- **NVLink-local:** the dense-layer GTP_remat weight all-gather + wgrad reduce-scatter, **and** the `EP64` all-to-all dispatch/combine — all inside one 72-GPU NVLink domain.
- **Inter-domain:** the DP gradient reduction **plus** the `EGTP8` expert-weight all-gather / wgrad reduce-scatter, whose shards span NVLink domains.

On a 2T-parameter internal MoE model (Internal-2T; 8K sequences, PP1, MBS1, Muon, eager execution, no forced load balancing), scaling out by adding DP replicas with GTP64/EGTP8/EP64 fixed gives ([tech report](https://arxiv.org/abs/2611.32057), §5.3):

| GPUs | Global batch (sequences) | TFLOP/s per GPU | Aggregate (EFLOP/s) | Weak-scaling efficiency |
|---|---|---|---|---|
| 4,096 | 4,096 | 1,079 | 4.42 | – |
| 8,192 | 8,192 | 1,084 | 8.88 | 100.5% |
| 12,288 | 12,288 | 1,060 | 13.03 | 98.2% |

> **Takeaway:** near-flat weak scaling — **98.2% efficiency from 4,096 → 12,288 GPUs**, reaching **13.0 model EFLOP/s**.

### 1.8 Native distributed checkpointing (DCP)

**GTP_remat + DCP is straightforward:**
- Reuses the existing checkpoint stack rather than adding a parallel one. GTP_remat-sharded weights *and* distributed-optimizer state save/load through the standard PyTorch / Mcore `torch_dist` sharded checkpoint, with **no GTP_remat-specific format or call path** and a tiny code footprint (one new helper + one helper made GTP_remat-aware).
- Checkpoints **reshard freely** across different `(TP, GTP_remat, EGTP_remat, DP, PP)` topologies — including a different GTP_remat/EGTP_remat size — with no offline conversion.

See [§3.3 Distributed checkpointing (DCP)](#33-distributed-checkpointing-dcp) for details.

---

## 2. Usage

Dense and expert weight-shard flags configure GTP_remat independently. An optional
sequence-shard flag controls sequence partitioning within dense weight groups.
Process-group construction, parameter slicing, prefetch chain wiring, and optimizer
routing are handled automatically from these settings.

### 2.1 Knob summary

The table below covers every GTP-related CLI flag and Python knob. "Required" means GTP either silently breaks or `arguments.py` asserts without it; "Recommended" means it should almost always be set in a real training run; "Optional" means it is off by default and tunable.

| Flag / knob | Kind | When to set | Default | Details |
|---|---|---|---|---|
| `--tensor-parallel-num-weight-shards` | **Required** | Always, to activate dense GTP | — | Total TP×GTP_remat shards per dense weight; GTP_remat degree = value ÷ TP. Must be ≥ TP and divisible by it. [§2.2](#22-required-flags) |
| `--expert-tensor-parallel-num-weight-shards` | **Required** | MoE models (to shard routed-expert weights) | — | Total ETP×EGTP_remat shards per expert weight; EGTP_remat degree = value ÷ ETP. Independent of dense axis. [§2.2](#22-required-flags) |
| `--gtp-storage-placement` | **Optional** | MoE routed experts with EGTP_remat (e.g. communication-free Muon) | `row_shard` | GTP weight storage placement (`row_shard` or `whole_matrix`; currently applies to routed-expert grouped weights). `whole_matrix` stores complete EP-local expert matrices on owning EGTP ranks so Muon updates run locally without matrix exchange. Supports BF16 and native MXFP8 (`TP=ETP=PP=CP=1`, eager). [§3.9](#39-whole-matrix-expert-placement) |
| `--tensor-parallel-num-sequence-shards` | **Optional** | Split sequences within dense GTP groups | TP with SP, otherwise 1 | Includes TP/SP. Within each GTP_remat group, ranks are partitioned into batch-shard groups. Each group processes an independent microbatch, with its ranks handling different sequence partitions. [§2.8](#28-batch-and-sequence-partitioning-within-gtp_remat) |
| `--gtp-remat-reduce-scatter-with-fp32-accumulation` | **Optional** | BF16 wgrads **and** GTP_remat axis ≥ 4 | off | Replaces the ring RS with an all-to-all + local FP32 sum to eliminate per-hop rounding error. Auto-bypassed at axis size ≤ 2. [§2.6](#26-fp32-accumulation-wgrad-reduce-scatter-optional) |
| `--gtp-remat-nccl-ub [ag] [rs]` | **Optional** | For enabling symmetric-memory NCCL kernels on supported systems | off | Enables symmetric memory registration on the dense gtp_remat group. Takes a subset of `{ag, rs}`: `ag` covers the weight all-gather buffers (except the NVFP4 backward gather), `rs` the wgrad reduce-scatter send buffers; bare flag enables both. `rs` takes precedence over fp32-accum on its group; incompatible with `--disable-symmetric-registration`. [§2.7](#27-nccl-symmetric-memory-gtp-communication-optional) |
| `--gtp-expert-remat-nccl-ub [ag] [rs]` | **Optional** | For enabling symmetric-memory NCCL kernels on supported systems | off | Like `--gtp-remat-nccl-ub` but for the routed-expert egtp_remat group. [§2.7](#27-nccl-symmetric-memory-gtp-communication-optional) |
| `--gtp-remat-opt-in-modules` | **Optional** | MoE models with large `--moe-latent-size` | `[]` | Space-separated list of module tokens to opt in to GTP_remat sharding. Currently supported: `moe_latent_proj` (shards `fc1_latent_proj` / `fc2_latent_proj`; only beneficial when the latent size is large enough to amortize the all-gather). [§1.5](#15-opt-in-minimally-invasive-integration) |
| `--fp8-param-gather` | **Required** | GTP + `--fp8-recipe mxfp8` | off | Gathers native MXFP8 shard directly; without it the grad-buffer reuse path is unavailable and `arguments.py` asserts. The MXFP8 all-gather then reuses the grad buffer automatically (MXFP8 cannot map into the contiguous param buffer). [§1.3](#13-low-precision-gather-native-fp8--nvfp4-param) |
| `--fp4-param-gather` | **Required** | GTP + `--fp4-format` | off | Gathers native NVFP4 shard directly; without it NVFP4 weights fall back to a BF16 gather that fails the backward GEMM. [§1.3 → GTP + NVFP4](#gtp--nvfp4-native-nvfp4-param) |
| `--high-priority-stream-groups ep gtp_remat expt_gtp_remat tp` | **Automatic** (GTP groups) | Blackwell (GB200/GB300) and later | — | `arguments.py` adds `gtp_remat` (and `expt_gtp_remat` when EGTP_remat > 1) on Blackwell and later; `ep` / `tp` remain your choice. With CUDA graphs, `CUDA_GRAPHS_USE_NODE_PRIORITY=1` is required (asserted). [§2.3](#23-high-priority-streams-blackwell-and-later) |

**Python-only tuning knobs** (via `update_gtp_config`; rarely need changing):

| Knob | Default | Purpose |
|---|---|---|
| `pad_for_alignment` | auto (16 NVFP4, 32 MXFP8, 16 other FP8, 1 BF16) | Shard alignment; set from the training recipe by `configure_gtp_remat_from_recipe`. BF16 has no tile-size requirement, so it pads only to `gtp_remat_size` — the minimum needed for equal-sized AG/RS shards. |
| `weight_prefetch` | `True` | Disable only to debug: every use then gathers on demand, with no prefetch and no reuse of an earlier gather. |
| `check_param_states` | `False` | Debug only: compare every read of a prefetched or held gather with a fresh synchronous gather of the weight's shards, and raise on a mismatch. Host-synchronizing; skipped during CUDA-graph capture. |
| `prefetch_depth` | `1` | Gathers in flight ahead of the weight in use, for the default dense chains. Each extra level can cost one more gather buffer per weight shape. |
| `expert_prefetch_depth` | `1` | Same, for the routed-expert FC1/FC2 chains, counted in MoE blocks. |
| `async_reduction` | `True` | Async wgrad reduce-scatter; disable for easier debugging. |
| `calculate_per_token_loss` | `False` | Must mirror `config.calculate_per_token_loss` (SUM vs MEAN RS). |
| `graph_wgrad_ring_size` | `2` | Persistent wgrad ring slots per scheduling domain (§3.6). Increase if capture rejects same-key writers. |
| `eager_wgrad_ring_size` | `2` | Persistent eager wgrad slots per scheduling/shape domain. Increase to delay buffer reuse at the cost of memory; set before the first backward. |

### 2.2 Required flags

```bash
# Total number of shards each dense weight (attention, mamba, MLP linears) is split into along
# out_features, across the tensor-parallel + GTP_remat axes. Must be >= --tensor-model-parallel-size and
# divisible by it. The GTP_remat degree is derived as num_weight_shards / tensor_model_parallel_size
# (e.g. TP=1 + num_weight_shards=2 -> GTP_remat=2; TP=2 + num_weight_shards=8 -> GTP_remat=4).
--tensor-parallel-num-weight-shards <num_weight_shards>

# Total number of shards each MoE routed-expert weight is split into along out_features, across the
# expert-tensor-parallel + expert-GTP_remat axes. Must be >= --expert-tensor-parallel-size and divisible
# by it. The expert-GTP_remat degree is derived as num_weight_shards / expert_tensor_parallel_size.
# Independent from --tensor-parallel-num-weight-shards; can be left unset for non-MoE models.
--expert-tensor-parallel-num-weight-shards <num_weight_shards>
```

> The (dense / expert) GTP_remat degree is exposed **only** through
> `--tensor-parallel-num-weight-shards` / `--expert-tensor-parallel-num-weight-shards`. The internal
> `gtp_weight_remat_size` / `expert_gtp_weight_remat_size` config fields are derived from them and
> have no CLI flag.

**Low precision (MXFP8).** GTP_remat + `--fp8-recipe mxfp8` **requires** `--fp8-param-gather`
(`arguments.py` asserts this) — the weight is a native FP8 param, and since MXFP8 cannot map into
the contiguous param buffer (`replace_raw_data` unsupported) the all-gather reuses the grad buffer,
which `arguments.py` enables automatically. Mechanism: §1.3, §3.1.

**Low precision (NVFP4).** GTP_remat + `--fp4-format` **requires** `--fp4-param-gather`
(`arguments.py` asserts this) — without it NVFP4 weights fall back to a BF16 gather that fails the
backward GEMM. Mechanism and mixed-recipe (MXFP8-override) handling: §1.3 → *GTP + NVFP4*.

**Other constraints** (checked at startup):

- `--ddp-average-in-collective` must be off (the default; §3.2).
- `--ckpt-format` must be `torch` or `torch_dist`. The distributed-optimizer fully-reshardable mem-efficient checkpoint mode is unsupported.
- `num_distributed_optimizer_instances` must be 1 (§3.2).
- `NCCL_PROTO=Simple` triggers a performance warning; GTP prefers `LL128` or `LL`.

### 2.3 High-priority streams (Blackwell and later)

On Blackwell (GB200 / GB300) and later, GTP_remat comm streams need high SM priority to overlap AG/RS with compute. `arguments.py` adds `gtp_remat`, and `expt_gtp_remat` when EGTP_remat > 1, to `--high-priority-stream-groups` automatically; add other groups explicitly, e.g.:

```bash
--high-priority-stream-groups ep gtp_remat expt_gtp_remat tp
```

With CUDA graphs, export `CUDA_GRAPHS_USE_NODE_PRIORITY=1` so captured graphs keep the stream priority; `arguments.py` asserts it.

### 2.4 Minimal end-to-end example

```bash
# 4 ranks, TP=2 + GTP_remat=2 across out_features, BF16 weights.
# TP=2 + num-weight-shards=4 -> GTP_remat = 4 / 2 = 2.
torchrun --nproc-per-node 4 pretrain_gpt.py \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 1 \
    --tensor-parallel-num-weight-shards 4 \
    --expert-tensor-parallel-num-weight-shards 1 \
    --high-priority-stream-groups ep gtp_remat expt_gtp_remat \
    --bf16 \
    --num-layers 12 --hidden-size 1024 --num-attention-heads 16 \
    --seq-length 1024 --max-position-embeddings 1024 \
    --micro-batch-size 1 --global-batch-size 4 \
    --train-iters 10 \
    --use-mcore-models \
    --transformer-impl transformer_engine \
    --tokenizer-type NullTokenizer --vocab-size 32000 \
    --data-path <data> --split 99,1,0
```

At iter-0 you'll see one rank-0 log line confirming the active config:

```
> GTP_remat enabled. GTPRematConfig(pad_for_alignment=1, weight_prefetch=True,
  check_param_states=False, prefetch_depth=1, expert_prefetch_depth=1, async_reduction=True,
  calculate_per_token_loss=False,
  reduce_scatter_with_fp32_accumulation=False, graph_wgrad_ring_size=2,
  eager_wgrad_ring_size=2)
```

(`pad_for_alignment=1` here because this example is BF16 with no quantization-tile
requirement — see the table above.)

### 2.5 Tuning knobs

Set via `from megatron.core.tensor_parallel.generalized_tensor_parallelism import GTP_CONFIG, update_gtp_config`:

```python
update_gtp_config(
    pad_for_alignment=1,          # NVFP4: 16, MXFP8: 32, BF16: 1 (min for AG/RS); auto-set from the recipe
    weight_prefetch=True,         # Disable to debug: every use gathers on demand
    check_param_states=False,     # Debug: verify every gather a use reads (slow)
    prefetch_depth=1,             # Gathers in flight ahead, default dense chains
    expert_prefetch_depth=1,      # Same, routed-expert chains (in MoE blocks)
    async_reduction=True,         # Whether to perform GTP_remat gradient reduction asynchronously
    calculate_per_token_loss=False,  # Mirror config.calculate_per_token_loss (SUM vs MEAN RS)
    reduce_scatter_with_fp32_accumulation=False,  # wgrad RS: BF16 all-to-all + FP32 sum (§2.6)
    graph_wgrad_ring_size=2,      # Persistent wgrad slots per graph scheduling domain
    eager_wgrad_ring_size=2,      # Persistent eager wgrad slots; independent of gather buffers
)
```

Before model construction, `training.py` calls `configure_gtp_remat_from_recipe`, which sets `pad_for_alignment` from the quantization recipe (`1`, the minimum for equal-sized AG/RS shards, when no tile size applies), mirrors `calculate_per_token_loss` and `--gtp-remat-reduce-scatter-with-fp32-accumulation`. The other knobs are usually left at defaults.

GTP backward reduce-scatter overlap across local CUDA-graph boundaries is enabled automatically. The ownership and ordering protocol is described in [§3.6](#cross-graph-backward-reduce-scatter-overlap).

> **CUDA-graph warmup under GTP_remat.** When CUDA graphs are enabled and dense GTP_remat is active, GTP_remat forces a minimum of **2** per-graph warmup steps regardless of `--cuda-graph-warmup-steps` (e.g. a user-set `0` is bumped to `2`): the first warmup learns the chains' order and the second exercises the prefetch path before capture.

### 2.6 FP32-accumulation wgrad reduce-scatter (optional)

```bash
--gtp-remat-reduce-scatter-with-fp32-accumulation      # default: off
```

**A ring reduce-scatter rounds the partial sum at every one of its `N-1` hops, so BF16 gradient error compounds with the axis size (≈`√N` for gradient-like data, worse when contributions share a sign). This flag replaces it with an all-to-all plus one local FP32 sum, eliminating that accumulation error for the same bytes on the wire.**

| | |
|---|---|
| **Use when** | wgrads are BF16 (the default) **and** the gtp_remat axis is ≥ 4 |
| **Skip when** | `--accumulate-allreduce-grads-in-fp32` is set, which already makes the wire and the accumulation FP32; or the axis is ≤ 2, where it is auto-bypassed |
| **Gain** | the `N-1` intermediate roundings disappear; the output stays FP32 until accumulation into `main_grad`, which rounds once when `main_grad` is BF16 |
| **Cost** | one unsharded-wgrad-sized scratch buffer and one FP32 output shard per in-flight reduce-scatter, plus a local FP32 sum at `wait()` time |

Implemented in `megatron/core/distributed/reduce_scatter_with_fp32_accumulation.py`. This is the
gtp_remat-axis analogue of `--ddp-reduce-scatter-with-fp32-accumulation` and **independent of
it** — a different collective over a different process group, so enable either, both, or neither.

**Behaviour notes**

- **The mean stays a pre-scale.** Both paths apply `1/gtp_remat` to the wgrad before the
  collective (§3.2 table); under `calculate_per_token_loss` the axis SUMs and no factor
  applies either way.
- **Auto-bypass at axis size ≤ 2.** The gate reads the per-chain group, so each axis decides
  independently: a `GTP_remat=8 × EGTP_remat=2` run gets FP32 accumulation on the dense weights
  and the plain reduce-scatter on the experts. A group with a registered symmetric pool (§2.7)
  also bypasses — the pool takes precedence.
- **Scratch lifetime.** The buffer comes from GTP's wgrad pool rather than a fresh `empty_like`,
  and is returned only once the handle is waited — it is the *input* to the deferred FP32 sum.
- **Batched (grouped / routed-expert) path.** The all-to-alls share one `ncclGroupStart/End` via
  `_coalescing_manager`, but the manager cannot serve as the handle: it waits only the NCCL work
  it collects, while each fp32-accum handle still owes a local FP32 sum. The sums are deferred
  behind it in one composite handle — which is why the all-to-alls are issued with
  `async_op=True`: for this primitive that flag defers the sum, it does not merely return a
  handle. (DDP's own flag sidesteps all this by asserting a single bucket.)

### 2.7 NCCL symmetric-memory GTP communication (optional)

```bash
--gtp-remat-nccl-ub [ag] [rs]         # dense gtp_remat group           default: off
--gtp-expert-remat-nccl-ub [ag] [rs]  # routed-expert egtp_remat group  default: off
```

**Allocates GTP communication buffers from an NCCL-window-registered memory pool on the gtp_remat / egtp_remat group, so NCCL runs the collectives as single symmetric device kernels — NVLS multimem within an NVLink domain, rail kernels when the group spans domains — instead of rings.** Each flag takes a subset of `{ag, rs}`; a bare flag enables both.

- **`rs`** registers the wgrad reduce-scatter send buffers. Only the send side needs
  registration; the sharded output lands in the ordinary `main_grad`.
- **`ag`** registers the weight all-gather on both sides: the input (the pre-sharded weight
  storage; under the distributed optimizer, the DDP param buffer the optimizer re-homes params
  into) and the output (the gathered-weight cache buffers). Inputs DDP does not re-home, such
  as frozen weights, are moved into the pool by `move_gtp_weights_to_symm_pool(model)`, which
  `training.py` calls after the DDP wrap.

| | |
|---|---|
| **Use when** | Systems with NCCL symmetric memory support |
| **Skip when** | `--disable-symmetric-registration` is set (asserted incompatible) |
| **Gain** | in-switch reduction: fewer SMs and lower latency per reduce-scatter |
| **Cost** | a persistent registered pool of unsharded-wgrad-sized buffers per group, plus a one-time registration warmup; deregistered at shutdown |

**Behaviour notes**

- **Zero-copy producers.** Wgrads are written straight into the registered buffer — TE modules
  via the `DistributedWeight.grad_buffer` protocol, Megatron-native linears via an `out=` matmul
  (when the wgrad dtype matches `main_grad`). The untied embedding's wgrad is materialized by
  `F.embedding`'s own backward and pays one copy into the buffer.
- **The pool never shrinks**, so it is permanently sized by the *peak* number of send buffers live
  at once. A weight with several backwards per iteration (MTP's repeated block) can reach its next
  wgrad while its previous send is still in flight, which would raise that peak for good — every
  buffer the pool holds is live at the peak, whatever its size. Instead `get_wgrad_tensor` waits
  out its own reduce-scatter and reuses the buffer, giving up one overlap to avoid a permanent
  allocation. The wait is skipped under CUDA-graph capture, where the branch would bake into the
  graph.
- **FP32-accumulation interplay.** A pool registered with `rs` takes precedence over §2.6 on its group:
  NVLS symmetric reduce-scatters accumulate in fp32 in-switch (NCCL's `multimem.ld_reduce` uses
  `.acc::f32` for bf16), so the group keeps the symmetric reduce-scatter and the fp32-accum
  all-to-all applies only to axes without a pool. E.g. `--gtp-remat-nccl-ub` + §2.6 gives a
  symmetric dense-GTP reduce-scatter and the fp32-accum all-to-all on the EGTP axis.
- **Independent of `--use-nccl-ub`.** That flag registers DP-group (DDP bucket) buffers; these
  flags cover the gtp_remat axes only.
- **NVFP4 backward all-gather is not symmetric yet.** TE gathers NVFP4 columnwise (backward)
  data into its own temporary buffers before reordering it, so that gather runs outside the
  pool. The NVFP4 forward gather and the BF16/MXFP8 gathers use the pool.
- **Pool allocator.** The GTP pools use a VMM allocator when available, falling back to
  `ncclMemAlloc`. Under `ag`, the DDP param buffer uses the same allocator choice when
  `--use-nccl-ub` is off; with `--use-nccl-ub` it keeps DDP's own NCCL pool, which is then
  registered on both the DP and the GTP groups. The VMM allocator implements [NCCL's
  memory-allocator requirements](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html#memory-allocator)
  minimally: unlike `ncclMemAlloc`, memory is mapped only on the allocation's device.
  `ncclMemAlloc` additionally maps every allocation on all P2P-visible peer GPUs, and those
  persistent peer mappings slow CPU-side kernel launching for the whole step (measured −6%
  end-to-end at 256 GPUs; the VMM allocator recovers it). Window registration accepts this
  memory and runs the same symmetric kernels.

### 2.8 Batch and sequence partitioning within GTP_remat

`--tensor-parallel-num-sequence-shards S` splits sequences within the dense weight
group. Enabling GTP sequence sharding with TP > 1 requires `--sequence-parallel`;
`S` includes TP and must be a multiple of TP and divide the weight-shard count.
Leaving it unset preserves existing TP/SP behavior. `--context-parallel-size`
adds sequence partitions across weight replicas.

For example, on 128 GPUs with PP=1:

```bash
--tensor-model-parallel-size 1 \
--tensor-parallel-num-weight-shards 64 \
--tensor-parallel-num-sequence-shards 64 \
--context-parallel-size 2
```

This gives DP=1, with weights sharded across GTP_remat groups of 64 ranks and each
sequence partitioned across 128 ranks. The batch dimension is unpartitioned
(`batch_parallel_size=1`), so all 128 ranks process different sequence partitions
of the same microbatch.

This example assumes each NVLink domain can accommodate a 64-rank weight-sharding
group. Use rank ordering with TP as the innermost axis and PP as the outermost axis,
and place each weight-sharding group entirely within one NVLink domain.

GTP sequence sharding requires Megatron DDP and `--ckpt-format torch_dist`;
dynamic CP and FSDP are unsupported. The `dp_balanced` sequence-packing scheduler
is supported without `--context-parallel-size` on top of the sequence shards, or
with it when the sequence shards span the whole GTP_remat group, as in the example
above. Otherwise raise `--tensor-parallel-num-sequence-shards` first.

---

## 3. Implementation details

### 3.1 GTP_remat architecture (Mcore ↔ TE integration)

![GTP_remat / Mcore-TE integration architecture](../../images/generalized_tensor_parallel/0712_gtp_te_protocol_redesign.png)

**Ownership.** TE owns the linear primitives (`Linear` / `LayerNormLinear` / `LayerNormMLP` / `GroupedLinear`), the low-precision tensor types (FP8 / MXFP8 / NVFP4), and a generic **`DistributedWeight` protocol** (`transformer_engine/pytorch/distributed_weight.py`). Megatron owns **all** GTP_remat logic — sharding, the prefetch chains and gather buffers, the RS buffer cache, and DDP integration. **TE never names GTP.**

**The bridge** — three touch points, nothing more:

- **Construction.** Mcore pre-shards `out_features` (`_gtp_pre_init`) so plain TE builds *this rank's shard* directly; GTP is attached *after* build (`_gtp_attach_post_init`). TE takes no GTP argument.
- **Runtime.** TE's fwd/bwd gate on `is_distributed_weight(weight)` and call the generic list-shaped dispatchers (`materialize_weight_for_forward` / `materialize_weight_for_backward`, `finalize_weight_grads`). `GTPShardedParam` implements the protocol (`materialize_group_for_forward`/`_backward`, `finalize_group_grads`, `grad_buffer`); the concrete collectives (`all_gather_and_prefetch`, `wgrad_reduce_scatter`) live only in Megatron. A plain tensor is a no-op.
- **Streams.** AG/RS NCCL ops run on GTP side streams; per-weight events and drain calls (`wait_async_comms`, the gradient fence) order TE's GEMMs against them.

**One init path, all precisions.** Since `out_features` is pre-sharded, TE builds the shard directly — native `MXFP8Tensor` (`--fp8-param-gather`), native `NVFP4Tensor` (`--fp4-param-gather`), or BF16 — **with no full weight ever materialized**. `attach_gtp_to_presharded_module` then turns it into a `GTPShardedParam`: a native quantized shard is reclassed in place to `GTP_<QuantTensorClass>` (stays buffer-resident on the quantized dist-opt path); a BF16 shard is re-registered (no slice — already shard-sized). The optimizer maintains the shard end-to-end, gathered each forward with **no per-microbatch re-quantize** (§1.3).

> **Per-GTP-rank init.** Each rank draws its *own* shard, so GTP weights need *distinct* random values per GTP_remat peer (else the gather would be `gtp_remat_size` identical blocks). `model_parallel_cuda_manual_seed` adds `gtp-remat-rng` / `egtp-remat-rng` trackers (offset per peer) that `_gtp_pre_init` routes init through; replicated params keep the shared trackers. Added only when the axis is active, so non-GTP runs keep a byte-identical tracker set.

> **Megatron-local linears** (`ColumnParallelLinear` etc. in `tensor_parallel/layers.py`) still build the full weight and slice post-init via `wrap_module_params_gtp` — unchanged.

#### What the flags do under the hood

The `--*-num-weight-shards` flags flow through five stages, from process groups to the prefetch chain:

1. **Process groups.** With GTP sequence sharding, `GTPParallelLayout` gives the same ranks two views:

   - **Weights:** TP × GTP_remat shards each weight; configured CP × DP replicates those shards.
   - **Tokens:** configured CP × `gtp_remat_num_sequence_shards` splits sequences; the remaining GTP_remat ranks × DP process different samples.

   `gtp_remat_num_sequence_shards` excludes TP/SP. Validation multiplies CLI CP by this
   count to obtain runtime `context_parallel_size`; direct Python callers supply
   that combined size. Bootstrap constructs the groups from these views; without
   GTP sequence sharding, it uses the existing independent-axis layout. The expert
   grid remains ETP × EP × EGTP_remat × PP × expert-DP.

   The GTP_remat axis splits into sequence and batch partitions:

   ```text
   GTP_remat_size = gtp_remat_num_sequence_shards × gtp_remat_num_batch_shards
   batch_parallel_size = DP × gtp_remat_num_batch_shards
   num_microbatches = global_batch_size / (micro_batch_size × batch_parallel_size)
   ```

   Here `gtp_remat_num_batch_shards` is the derived batch extent, not a separate
   flag. By default, `gtp_remat_num_sequence_shards=1`, so all GTP_remat ranks
   distribute independent samples. Global and micro batch sizes come from the CLI;
   the microbatch calculator uses `batch_parallel_size` to derive `num_microbatches`.

2. **Per-class sharding.** `extensions/transformer_engine.py` decides *per linear class* whether to shard, so **no `gtp_remat_group` is threaded through the module APIs** (attention, Mamba, MLP, embedding, MTP). Dense wrappers resolve the group via `utils.get_gtp_weight_remat_group(...)`; `TEGroupedLinear` uses `pg_collection.expt_gtp_remat`. Group `None`/size-1 → left full; otherwise `_gtp_pre_init` pre-shards `out_features` and `_gtp_attach_post_init` makes the shard a **`GTPShardedParam`** (the `DistributedWeight` implementer; native FP8/NVFP4 by reclass, BF16 by re-register). Base `te.Linear` (MoE latent projections) receives a group only when `--gtp-remat-opt-in-modules moe_latent_proj` is set; otherwise it stays full → see [Class hierarchy](#class-hierarchy-which-linears-shard).

3. **Gradients (DDP).** GTP_remat shards are ordinary DDP params in the usual dense/expert buffers, reduced over the **replicate** group. The gtp_remat axis is completed separately: **GTP shards by their reduce-scatter, replicated params by an all-reduce** in `finalize_model_grads` (mean-vs-sum per `calculate_per_token_loss`) → see §3.2.

4. **Optimizer.** State is sharded over the same replicate group; **global-norm clipping** reduces over the dist-opt grad-stats group spanning the full world (incl. gtp_remat/egtp_remat), counting replicated params **once per axis** to avoid over-counting.

5. **Prefetch chains.** `classify_gtp_remat_chains(model, ...)` runs once after the DDP wrap and assigns each `GTPShardedParam` to a chain, split into graphed and eager parts from `cuda_graph_modules` → see [§3.4 Prefetch-chain construction](#34-prefetch-chain-construction-and-its-design-assumptions).

#### Class hierarchy: which linears shard

The figure visualizes the per-class split from the list above: green = resolves a GTP_remat group and shards, red = base `TELinear` (MoE latent projections, full by default; opt-in via `--gtp-remat-opt-in-modules moe_latent_proj`). Dashed arrows are *builds* (module → leaf); solid arrows are *inherits* (leaf → TE primitive).

![GTP_remat class hierarchy — which TE linear classes shard](../../images/generalized_tensor_parallel/0628_gtp_remat_class_hierarchy.png)

#### Buffer / memory management

Two distinct pools with explicit lifecycle rules:

- **Gather buffers** (AG output buffers, per chain) — a weight gets one buffer per layout on its first use: one class per gathered shape, dtype and layout (BF16 serves forward and backward from one buffer; quantized layouts differ by direction; recompute uses have their own). Same-class weights share a buffer **unless their first uses are at most `depth` apart** — with a deeper prefetch those are live at once, so the later one takes another buffer, at most `depth + 1` per class. At depth 1 this is one buffer per class except for adjacent same-shape weights (embedding + output_layer alone in the `UNGRAPHED` chain under CG, consecutive grouped-expert blocks, consecutive recompute uses). Buffers are allocated by the buffer's first gather; addresses stay fixed for CG replay.
- **`GTPWeightCache`** (RS output buffers) — ticket-based, keyed on the scheduling domain, `(shape, dtype, expert_idx)`. Tickets are persistent; an eager ticket returns its buffer to the pool when released, a captured one keeps it.
- **`_wgrad_buf_pool`** (wgrad-GEMM output recycling) — holds the **full, unsharded** wgrad-GEMM output buffer (shape `_unsharded_shape`, dtype `main_grad.dtype` — fp32 when `grad_reduce_in_fp32`, else bf16). The TE backward writes the wgrad into it via `main_grad_func = weight.grad_buffer` (a `DistributedWeight` protocol method backed by `get_wgrad_tensor`; it is a *scratch*, distinct from the sharded `param.main_grad`); the protocol's `finalize_group_grads` (backed by `wgrad_reduce_scatter`) then reduce-scatters it down to the shard and the buffer is returned here. This is a full-weight-shaped fp32/bf16 transient — one of the larger per-weight buffers — and is **precision-independent** (wgrad is always computed in high precision), so it is identical in BF16 vs MXFP8 runs. Buffers are tagged `_from_gtp_wgrad_pool=True` at `_wgrad_pool_get`; `_wgrad_pool_put` no-ops on foreign buffers (fresh allocs from Megatron `layers.py` or aten F.embedding bwd) → caching allocator handles those, so the pool never accumulates untagged buffers.

#### Overlap design summary

```
fwd:  AG(W_{i+1}) ∥ GEMM(W_i)                              ∥ CG replay of captured layers
bwd:  AG(W_{i-1}) ∥ dgrad(W_i) → wgrad(W_i) ∥ RS(wgrad_i)  ∥ [finalize wgrad_{i+1} + DDP hook]
```

Every use of a weight follows one rule — *issue the gathers of the uses `depth` gathers ahead*:

| # | use | prefetch at depth 1 (overlap) | AG layout |
|---|-----|-------------------------------|-----------|
| 1 | fwd, weight `i` | weight i+1 ‖ `GEMM_i` | rowwise |
| 2 | bwd dgrad, weight `i` | weight i−1 ‖ `Dgrad_i` | columnwise |
| 3 | recompute fwd, weight `i` | next recompute use ‖ `recompute_GEMM_i` | rowwise, recompute buffers |
| 1b | fwd (MoE), expert weight `i` | same role in MoE block i+1 ‖ *whole block i* | rowwise |

Row 1b is row 1 on a *homogeneous* chain: routed-expert `fc1`/`fc2` chains hold one role each, so the next use is the next MoE block and the runway is a full block rather than one GEMM (§3.4 *Grouped-expert chains*).

Recompute uses (row 3) exist only when activation recompute is on. They run *during* backward, so they gather into buffers of their own, never the forward ones a backward prefetch may still be writing. See *Recompute uses* below.

**Two schedules.** Before an eager chain's plan exists, and always on a graphed chain, the chain prefetches in *first-use order*: per kind, the weights in the order of their first use; the use at position p issues position p + depth. From the first gradient fence on, an eager chain records the uses of one iteration, repeats included (MTP, microbatches, recompute); the second fence builds them into a *plan* (`_build_plan`) that issues each gather `depth` gathers ahead, but never before the last read of its buffer, and skips uses whose buffer still holds their weight. Graphed chains keep first-use order: a capture replays per microbatch in any order, so it cannot follow a recorded iteration.

At bwd step *i* the step is launching *RS of wgrad_i* while finalizing the oldest entry once the chain's FIFO exceeds `_max_inflight_wgrad_rs()` (`wgrad_{i+depth}` in bwd order — `GTP_CONFIG.wgrad_finalize_depth` (default `4`) on non-grouped dense chains in eager and `full_iteration` CUDA graphs, `GTP_CONFIG.grouped_wgrad_finalize_depth` (default `1`) on eager grouped MoE chains, and `1` on partial/graphed-grouped CG chains; §3.8). That bounded deferral lets each RS overlap multiple downstream dgrad/wgrad GEMMs instead of stalling backward whenever a collective outlasts a single GEMM.

Beyond the cold start and enforced serialization points (CG/eager drains, finalize-grads barrier), communication is exposed only when a gather or reduce-scatter outlasts the compute it overlaps.

##### wgrad-before-dgrad schedule  *(deferred to a follow-up MR)*

Current behavior: backward always runs dgrad GEMM, then wgrad GEMM, then issues the GTP_remat wgrad RS — the RS overlaps with the *next* layer's bwd GEMMs (the deferred finalize above).

A future MR will add an opt-in wgrad-before-dgrad schedule on `_Linear` / `_LayerNormLinear` so the GTP_remat wgrad RS NCCL overlaps with the dgrad GEMM of the **same** layer (best for the GTP_remat + no-TP case).

##### Recompute uses  *(GTP_remat + activation recompute)*

When a GTP_remat-sharded module is in `--recompute-modules` (e.g. `shared_experts`), its forward is **re-run during backward** to regenerate activations. That recompute-forward must all-gather each weight **rowwise** again, concurrently with the **columnwise** dgrad gathers of the same chain. A forward use inside an activation-recompute phase is therefore a use of its own kind (`recompute`), with gather buffers of its own: a recompute buffer never holds a forward gather a backward prefetch may still be writing, and recompute buffers are assigned by the recompute uses' own first-use order, so consecutive recompute uses never share one. Sharing one would let the one-ahead prefetch overwrite the weight still being read: silent wrong activations, then NaN.

Recompute uses are **observed**, not configured: the first backward orders the weights actually re-gathered while `in_activation_recompute_phase()` is true. Each recompute use prefetches the next one, so every recompute gather **except the first** overlaps preceding recompute / dgrad / wgrad compute; once an eager chain is planned, the first is prefetched too, by the backward use before it:

```
recompute-fwd of shared_experts  (per layer: GEMM fc1 → SReLU → GEMM fc2, then dgrad+wgrad)

  Before (on-demand):
    default: AG(fc1)─GEMM fc1─SReLU─AG(fc2)─GEMM fc2─dgrad─wgrad─...   every AG exposed
  After (recompute chain):
    default:         GEMM fc1─SReLU─GEMM fc2─dgrad─wgrad─GEMM fc1'─... back-to-back
    ag_str:  AG(fc1)        [AG fc2]        [AG fc1' (next layer)]     only AG(fc1) exposed
```

`AG(fc2)` is issued at `fc1`'s consume (overlaps GEMM fc1 + SReLU); `AG(fc1')` for the next layer is issued at `fc2`'s consume, so it overlaps the **whole** layer's `dgrad + wgrad` window. The cross-layer link is what hides every region head except the very first.

Under **CUDA graphs** the recompute-forward is captured like any other use: the recompute gathers record their buffers' ready events, which the captured consumers wait on.

> **When *not* to recompute a GTP_remat weight.** Recompute on a GTP_remat-sharded weight adds this extra rowwise gather. For MLP-like blocks at short context (`SeqLen ≤ 2 × HiddenSize`), GTP_remat-sharding the weight saves *more* memory than recomputing its activations, so the better trade is to keep such modules GTP_remat-sharded and **out** of `--recompute-modules` (offload their activations if needed) — avoiding the third gather entirely. Recompute only modules that genuinely need both.

### 3.2 DDP buckets with (E)GTP_remat

![DDP + (E)GTP_remat interaction with the distributed optimizer](../../images/generalized_tensor_parallel/0611_ddp_egtp_orthogonal_bucketing.png)

GTP_remat weights use the existing DDP buffers and optimizer paths. DDP reduces over
weight replicas, while GTP_remat completes reductions across weight shards. This also
applies when those ranks process sequence partitions. The integration has four parts:

1. **finalize all-reduce** (`_allreduce_replicated_grads_over_gtp_remat_group`) — completes the gtp_remat axis for *replicated* (non-GTP_remat) params (SUM under `calculate_per_token_loss`, AVG otherwise; see §3.2 table); a no-op when GTP_remat is inactive.
2. **`is_gtp_weight_remat` / `allreduce` tags** propagated onto the optimizer's master shards — consumed only by the grad-norm dedup filter.
3. **grad-ready hook routing** (`DistributedDataParallel.__init__`) — for a GTP_remat param, DDP registers its backward post-hook via GTP_remat's `register_grad_accum_hook` instead of autograd's `AccumulateGrad`. GTP_remat fires it from `_handle_megatron_grad_accum` **after** the per-param `{wgrad RS → main_grad add}`. This enforces the invariant below; a no-op (plain autograd path) when GTP_remat is inactive.
4. **expert-buffer prescale correction** (`expert_gradient_scaling_factor`, `DistributedDataParallel.__init__`) — only applies when `calculate_per_token_loss=False` (the SUM/`÷total_global_tokens` path needs no such correction; see §3.2 table). On that path, expert params can't recover the DDP pre-scale's `1/gtp_remat` shrinkage via the finalize AVG above (ranks within one gtp_remat group hold *different* experts, so averaging their grads would be wrong); they instead recover only `expert_gtp_remat`'s worth via the analogous EGTP-remat finalize, so the prescale folds in an `egtp_remat/gtp_remat` correction to make up the rest. `1.0` — a no-op — when `gtp_remat == egtp_remat` or GTP_remat is inactive.

#### Ordering invariants

> **Ordering invariant (gradients).** A bucket's DDP gradient reduction (the reduce-scatter / all-to-all + local fp32 accumulation) runs **strictly after every GTP_remat param in that bucket has finished `{GTP_remat wgrad RS → main_grad add}`**. `register_grad_ready` only fires the bucket collective once *all* its params are ready, and for GTP_remat params "ready" is signalled by GTP_remat after the add — never by autograd's `AccumulateGrad`, which (because the wgrad RS is async and its `main_grad` accumulation is deferred to a later backward node) can fire **before** the add and would make the bucket reduce read a stale/empty `main_grad` (notably under `reduce_scatter_with_fp32_accumulation`).

**Parameter publication under `--overlap-param-gather`.** DDP publishes a bucket group *lazily*: its parameter all-gather (and post-gather quantize, `_post_param_sync`) is drained from the forward pre-hook of a module owning one of that bucket's parameters. GTP_remat consumes weights *ahead* of that module (§3.4), so when the consumed weight and the prefetch target sit in different bucket groups, the target may not be published yet. GTP_remat therefore asks for it first, at the top of `_gather_into`:

```text
time -------------------------------------------------------------------------->
compute      pre-hook(fc0) -> GEMM(w0) -> [stall] -------> pre-hook(fc1): no-op
                                | ensure_params_ready(w1)
                                v
DDP AG       +---------------- AG(bucket B1) --->| quantize
GTP ag_strm                                      +-- AG(w1) reads FRESH --> GEMM(w1)
```

The request goes through a **backend-agnostic** hook:

- **Contract** (`megatron/core/utils.py`): a backend attaches a zero-argument callable under `PARAM_READY_CALLBACK_ATTR`; a consumer reading `param.data` outside the owning module's pre-hook calls `ensure_params_ready(params)` first. Unmarked params no-op, so the contract is open to FSDP or any other backend.
- **Neither side names the other**: DDP registers one `_BucketParamReadyCallback` per bucket group (weakly held), knowing nothing of GTP_remat; GTP_remat calls `ensure_params_ready`, knowing nothing of DDP.
- **Forward only**: backward re-reads what forward published, and recompute runs *inside* backward, where publishing could gather into the buffer that aliases grads under the MXFP8 grad-buffer all-gather.
- **Cost**: publishing early can *start* an undispatched gather and chain-dispatch the next bucket, draining it about one block earlier than the pre-hook would — so that bucket loses some gather/compute overlap. Negligible when the gather was already dispatched early, as `--align-param-gather` and `--overlap-param-gather-with-optimizer-step` do.
- **Not covered — CUDA-graph capture**: no collective may be issued during capture, so the callback no-ops and the captured gather carries no dependency on DDP's. A consumer that captures its reads must publish before launching.

#### Why this design works

Everything else — bucketing, the reduce-scatter/all-reduce schedule and its overlap, master-state sharding, grad clipping, the checkpoint format — is unchanged and unaware of GTP_remat.

- **Free reuse of a mature stack.** GTP_remat inherits DDP's bucketing + comm/compute overlap, the distributed optimizer's fp32-master + Adam-moment sharding, grad-norm/clip, and the existing checkpoint format — no parallel re-implementation to write or maintain (contrast FSDP, which replaces all of these).
- **Orthogonal composability.** Because GTP_remat is a rank-grid sub-axis cut along `out_features` (dim 0, whichever axis TP used), it composes with TP/EP/CP/PP and the DistOpt the same way TP does — no special nesting logic.
- **Zero-cost when off.** With GTP_remat disabled the gtp_remat axis is size-1 and the hooks become no-ops, so non-GTP_remat runs hit byte-identical behavior — GTP_remat can be toggled without forking the DDP/optimizer code paths.
- **Small, auditable surface.** These four hooks are the whole integration contract, which is what makes the correctness argument below tractable.

#### Bucketing and gradient scaling

DDP groups parameters into **two buffers** by `is_expert_parallel` (MoE tag) — a dense buffer and an expert buffer. GTP_remat/EGTP_remat shards are **merged into** these buffers like ordinary params (no separate GTP_remat/EGTP_remat buckets): they reduce over the replicate group (the default `intra_dp_cp_group` / `intra_expt_dp_group`).

The DP collective only covers the replicate axis; the gtp_remat axis is completed separately, and **how both axes are scaled depends on the loss normalization** (`config.calculate_per_token_loss`). In all cases each gtp_remat contribution is summed exactly once:

| | `calculate_per_token_loss=False` (default) | `calculate_per_token_loss=True` |
|---|---|---|
| DDP pre-scale, dense buffer (`gradient_scaling_factor`) | `1/replicate` (= `1/dp_cp_group.size()`) | `1.0` (no pre-scale) |
| DDP pre-scale, expert buffer (`expert_gradient_scaling_factor`) | `1/replicate × (egtp_remat/gtp_remat)` | `1.0` (no pre-scale) |
| gtp_remat reduce-scatter (sharded weights) | **MEAN** (pre-scale wgrad by `1/gtp_remat`) | **SUM** (plain reduce-scatter) |
| finalize over gtp_remat (replicated params) | **AVG** all-reduce | **SUM** all-reduce |
| final normalization | net grad = full `(replicate × gtp_remat)` **mean** | grads summed over all axes, then `÷ total_global_tokens` in `finalize_model_grads` |

- **Default (mean) path** decouples gradient scaling from the gtp_remat degree: the DP `1/replicate` mean × the reduce-scatter `1/gtp_remat` mean (sharded weights) — or × the finalize AVG (replicated params) — equals the exact full mean, independent of the gtp_remat axis size.
- **Expert buffer needs an extra `egtp_remat/gtp_remat` correction** because the finalize step it gets is EGTP-remat's AVG, not GTP_remat's — a gtp_remat group's ranks hold *different* experts, so an AVG across the full gtp_remat axis (mixing different experts' grads) would be wrong; only EGTP_remat peers hold the *same* expert's replica. That AVG only recovers `1/egtp_remat` of the `1/gtp_remat` the dense-buffer pre-scale assumed, so the expert pre-scale folds in `egtp_remat/gtp_remat` to make up the gap — a no-op (`=1.0`) whenever `gtp_remat == egtp_remat`, including the common case of GTP_remat off.
- **`--gtp-remat-reduce-scatter-with-fp32-accumulation` swaps the collective, not the scaling**
  — this table applies unchanged (§2.6).
- **Per-token-loss path** must SUM over gtp_remat (like the DP axis): `total_global_tokens` already counts the gtp_remat peers' distinct tokens, so the single `÷ total_global_tokens` does all normalization. A `1/gtp_remat` mean here would shrink every gtp_remat gradient by `1/gtp_remat` (grad-norm mismatch + divergence), so the reduce-scatter mean and finalize AVG are both gated on `not calculate_per_token_loss`.

> **`average_in_collective` must be off (the default).** The default-path scaling is a *pre-scale* applied before a SUM collective. `average_in_collective=True` instead uses NCCL AVG over the collective's own (replicate) group, which interacts incorrectly with the gtp_remat completion. Asserted via `ProcessGroupCollection.is_gtp_remat_active` in both `arguments.py` (training) and `DistributedDataParallel.__init__` (direct megatron-core users). (Independently, `calculate_per_token_loss` already forbids `average_in_collective`.)

**Buffer caching.** The per-buffer lists are concatenated once at init into a single flat view for fast iteration in the grad-reduction hot path.

> **Single distopt instance with GTP_remat.** GTP_remat currently requires `num_distributed_optimizer_instances == 1` (asserted in `parallel_state.py`): partial-distopt sharding of the data domain would need gtp_remat-aware sizing. The dist-opt grad-stats group is therefore the full world.

### 3.3 Distributed checkpointing (DCP)

![GTP_remat + DCP save/load reshard for a TP2×GTP2 weight](../../images/generalized_tensor_parallel/0612_gtp_dcp_tp2gtp2_save_load.png)

GTP_remat supports **PyTorch / Mcore sharded distributed checkpointing** (`--ckpt-format torch_dist`, the `megatron.core.dist_checkpointing` `ShardedTensor` / `ShardedObject` format) for **both model weights and distributed-optimizer state**. Checkpoints are **fully resharding-capable**: a checkpoint saved at one `(TP, GTP_remat, EGTP_remat, DP, PP)` topology can be loaded at a *different* one — including a different GTP_remat/EGTP_remat size — without an offline conversion step.

Consistent with §3.2, GTP_remat stays *loosely coupled* to the checkpoint stack: there is **no GTP_remat-specific checkpoint format or call path**. The shared `make_sharded_tensors_for_checkpoint` helper became GTP_remat-aware and **delegates internally** to a GTP_remat variant only when the `state_dict` actually contains a `GTPShardedParam` (a no-op otherwise), so call sites are unchanged and non-GTP_remat runs are byte-identical.

**Save-side call workflow.** The diagram traces a save from `model.sharded_state_dict()` to the final `ShardedTensor` / `ShardedObject` entries. GTP_remat touches only two helpers:

- `make_sharded_tensors_for_checkpoint_with_gtp_remat` (new, `generalized_tensor_parallelism.py`) sets `replica_id` for tensors that GTP_remat replicates.
- `make_tp_sharded_tensor_for_checkpoint` (`core/utils.py`) adds the GTP_remat offsets for sharded weights.

![GTP_remat + DCP checkpoint-save call workflow](../../images/generalized_tensor_parallel/0613_gtp_dcp_save_call_workflow.png)

**How a GTP_remat weight is described to DCP.** GTP_remat always shards `out_features` (axis 0). The helper layers that GTP_remat split onto the existing TP offsets in the `ShardedTensor`, so the global tensor DCP sees is the *full, unsharded* weight:

| Weight kind | TP axis | Emitted axis-0 offset | Other axis |
|-------------|---------|------------------------|------------|
| Column-parallel (qkv, fc1) | 0 (same as GTP_remat) | composite `(tp_rank·gtp_remat + gtp_rank, tp·gtp_remat)` | — |
| Row-parallel (proj, fc2) | 1 | GTP_remat-only `(gtp_rank, gtp_remat)` | TP offset on axis 1 |
| No TP (GTP_remat-only) | – | `(gtp_rank, gtp_remat)` | — |

Because the offsets reconstruct the global shape, the checkpoint is independent of the save-time grid. On load, DCP reads each rank's `[offset : offset+local]` slice from that global and re-tiles it onto the new grid — e.g. `TP1×GTP2`, `TP2×GTP4`, or a DP change.

**replica_id.** GTP_remat peers hold *distinct* shards (not replicas), so they're disambiguated by their offsets; `replica_id`'s DP coordinate is the GTP_remat-*excluded* replicate rank (one elected writer per shard, per replicate group). **Replicated** tensors that live alongside GTP_remat weights (LayerNorm γ/β, biases, `_extra_state` objects) would otherwise collide across GTP_remat peers, so the helper folds `gtp_rank` into their `replica_id` — exactly one peer is then elected DCP writer per key.

**`_extra_state`.** This is TransformerEngine's per-module **FP8 calibration state** — for delayed-scaling recipes it holds the `recipe`, the forward/backward `scale` tensors and `amax_history` buffers, plus picklable `extra_fp8_variables`; for BF16 (non-FP8) runs it is an empty tensor. Because it is a pickled byte blob rather than a tensor with a meaningful shape, it is emitted as a `ShardedObject` (via `make_sharded_object_for_checkpoint`), not a `ShardedTensor`. Its amax/scale statistics are *per-tensor globals* for the **full** weight (amax is reduced across the FP8 group), so every GTP_remat peer carries an identical copy — which is exactly why it takes the replicated path above, with `gtp_rank` folded into its `replica_id`.

**Alignment padding & cross-topology reshard.** When `_gtp_slice_one_param` pads `out_features` to a multiple of `gtp_remat_size · pad_for_alignment`, the saved global describes the *padded* shape. At load, `grant_shape_mismatch_for_gtp_padding` compares each tensor's on-disk shape with the expected one and sets `allow_shape_mismatch` only when the difference is valid GTP padding. A different padded size (new topology, or a non-GTP load of a GTP checkpoint) then loads: the unpadded data overlaps and the tail pad rows are zeros (§3.7 covers how that padding is laid out per rank).

> Note: the SSM `in_proj` weights — Mamba's (`mamba_mixer.py`, split `[z|x|B|C|dt]`) and gated-delta-product's (`gated_delta_product.py`, split householder-major into `z|V*|K*|Q|b*|a`) — are a special case: they are saved as split chunks whose boundaries do not line up with the GTP_remat slice boundaries, under the pad-stripped TP-local global shapes a non-GTP_remat run uses, so they need no `allow_shape_mismatch` and the checkpoint matches a non-GTP_remat run byte-for-byte.
>
> - **Gated-delta-product** saves, on each GTP_remat rank, the piece of every chunk that the rank's own rows cover, as views of its shard at their offsets within the chunk (uneven shards, which DCP stores as-is); pad rows are not saved, and the load-side merge rebuilds the padded shard. No rank materializes the full tensor.
> - **Mamba** still **all-gathers its GTP_remat shards** back to the TP-local size and strips the pad before splitting, so every GTP_remat rank briefly holds the full `in_proj` weight of every layer while a save is staged.
>
> On **load**, GDP rebuilds only the local shard and zero-fills its padding. Mamba concatenates the
> TP-local chunks, re-pads, then slices by GTP_remat rank. With `gtp_remat_size == 1`, neither path
> needs GTP padding or slicing.
>
> **GDP padding-only ranks:** a zero-element `LocalNonpersistentObject` preserves the factory key
> and device through load preprocessing. The merge function restores a zero-filled shard. **Padding
> and the placeholder are never saved.**
>
> ```text
> Example (TP=1): unsharded in_proj.weight = [61,760 rows, 10,240 columns]
> 64 GTP ranks (0-63), sharded along rows; alignment = 32 rows per shard
> Rows per shard = ceil(61,760 / (64 * 32)) * 32 = 992
> Padded shape: [63,488, 10,240] --> each rank: [992, 10,240]
>
> SAVE (tail ranks shown; ranks 0-61 contain only real rows)
>   Rank 62: [256 real | 736 pad] --> save only 256 real rows
>   Rank 63: [      992 pad    ] --> local placeholder --> discarded; no rows saved
>
> LOAD
>   Rank 62: checkpoint chunks --> copy 256 real rows + zero-fill 736 pad rows
>   Rank 63: load-side factory --> [local placeholder] --> preserve key/device
>                                                              |
>                                                              v
>                                                  merge: allocate local shard
>                                                       [992 zero rows]
>
>   The load-side factory creates the placeholder locally; it is not read from disk.
> ```

**Optimizer state.** The distributed optimizer's master/moment `ShardedObject`s are keyed by `dp_group_idx`. Under GTP_remat/EGTP_remat each peer owns a *different* master shard (the optimizer shards over the gtp_remat/egtp_remat-**excluded** replicate group), so the index is taken from the gtp_remat/egtp_remat-**merged** model-parallel group (`mp_group` for dense, `expt_tp_pp_with_egtp_remat_group` for expert) — giving every peer a distinct key while replicate-group ranks remain true replicas under that key.

**Pre-save forced param-sync.** Before a save (and around any `disable_forward_pre_hook(param_sync=True)`, e.g. pre-eval), the training loop force-syncs DDP params. `force_param_sync` / `disable_forward_pre_hook` first call `optimizer.prepare_model_params_for_param_sync()`, which copies the FP32 masters into the DDP param buffer, so the sync's `_post_param_sync` copy-back re-quantizes each native-FP8 weight — GTP_remat shards included — from up-to-date masters instead of stale grad scratch under the MXFP8 grad-buffer all-gather. The copy-back therefore writes the correct MXFP8 shard, so the forced sync leaves GTP_remat's self-gathered weight intact and does not perturb the next iteration's loss — no GTP-specific preservation is needed.

### 3.4 Prefetch-chain construction and its design assumptions

The prefetch chains (§3.1) have **configured membership but observed order**: which weights share a chain is decided at build, the order of their uses is learned at runtime and kept in process-global state (`_PREFETCH_CHAINS`). That imposes assumptions on the weights that every feature combined with GTP_remat must be checked against.

**Construction (three steps).**

1. **Classification (once, after the DDP wrap).** `classify_gtp_remat_chains(model, ...)` registers the default chains (see *Explicit chain registration*), then `classify_gtp_chains` walks `named_parameters()` and, for each `GTPShardedParam`, sets `chain_id` from its registered chain and the active `cuda_graph_modules` (`_classify_param_chain`). Membership is fixed from here on; re-classifying a param that already had a use on one chain into another is rejected.

   Routed grouped experts are the exception: their `fc1`/`fc2` weights get their own homogeneous chains for a deeper prefetch — see [Grouped-expert chains](#grouped-expert-chains-one-block-ahead) below.

2. **First-use order (lazily, on the first pass).** The first time a weight is used for a kind (forward, backward, recompute), it is appended to its chain's order for that kind and gets its gather buffer. The order therefore **encodes the execution order of the first step**; graphed chains, and eager chains until their plan is built, prefetch along it every step after.

3. **Plan (eager chains, from the second fence).** From the first gradient fence on (`wait_for_gtp_grad_reduction_on_current_stream()`, called by `finalize_model_grads`), ungraphed chains record every use of a step, repeats included; the second fence builds the plan, and every later use reuses a gather still held in its buffer. The fence forgets every held gather, so **shards may change only after the fence**. A loop that never calls it keeps first-use order and gathers at every use. A use the plan does not expect (an evaluation forward, a changed order) falls off the plan: it gathers on demand and prefetches nothing until the plan's first use restarts it.

**Why this needs careful consideration.** The chains hold the weights alive for the life of the process (until `reset_gtp_state()`) and **assume the first steps are representative of every step**. A wrong prediction never reads a wrong weight — each buffer knows the gather it holds, and a use whose weight is not there gathers on demand — but it costs overlap, and some breaks remain unsafe:

| Assumption | What breaks it | Symptom |
|---|---|---|
| **Stable object identity** — chains and buffers key on fixed Python objects | Replacing a weight object at runtime (re-wrapping, checkpoint load that rebinds `.data`, optimizer param swap, resharding) | The new object starts a new position; the old one is kept alive |
| **Deterministic, fixed order** — the recorded order is replayed every step | Data-dependent control flow: conditional layers, early exit, MoE routing that skips experts, reordered visitation | Off-plan uses gather on demand: lost overlap, not wrong data |
| **Fixed, single membership** — `chain_id` and graphed-vs-eager decided once | A weight whose CG scope or dense/expert context changes between steps | Unrepresentable |
| **Shards change only after the fence** — a buffer's held gather is trusted until the fence | Changing a shard between uses of one iteration (outside the optimizer step) | A later use may read the gather of the old values |
| **Build-once, run-forever lifetime** | Building/tearing down GTP models in-process (successive UTs, model re-init, multi-model drivers) | Leaks all GTP params/buffers unless `reset_gtp_state()` runs before the rebuild |
| **The prefetched weight is already updated** — the chain gathers a weight before the module that owns it runs | DDP's `overlap_param_gather`: `_make_forward_pre_hook` waits `finish_param_sync` only for the module about to execute | Handled: a forward gather first waits for (and if needed dispatches) DDP's param all-gather of the weights it reads (§3.2). Wider with prefetch depth |

**Mitigations.**

- `reset_gtp_state()` drops every chain (orders, buffers, plans) before an in-process rebuild (call it once before `classify_gtp_chains`).
- `GTP_CONFIG.weight_prefetch = False` turns every use into an on-demand gather, with no prefetch and no reuse.
- `GTP_CONFIG.check_param_states = True` compares every gather a use reads with a fresh gather of the weight's current shards and raises on a mismatch.

**Rule of thumb:** any change that creates/replaces params at runtime, makes forward order data-dependent, runs GTP_remat concurrently, or builds multiple GTP models per process must be checked against the table above.

#### Explicit chain registration

**One API selects which GTP-sharded weights prefetch one another, and how far ahead:**
`register_prefetch_chain(name, weights, depth=1)`.

![GTP prefetch-chain registration overview](../../images/generalized_tensor_parallel/gtp_prefetch_chain_api.png)

**Production defaults require no user calls.** After DDP wrapping,
`classify_gtp_remat_chains` registers dense, grouped-expert FC1, and grouped-expert FC2
chains per process group and model chunk, preserving explicit overrides and skipping
replicated weights. Both Mamba projections stay in their chunk's dense chain.
Virtual pipeline chunks execute forward and backward independently; separate default
chains prevent one chunk's gather from overwriting another chunk's live weight buffer.

For a custom chain, register after parameter wrapping and before classification/warmup:

```python
from megatron.core.tensor_parallel.gtp_api import (
    classify_gtp_remat_chains,
    is_gtp_param,
    register_prefetch_chain,
)

# attention_candidates is supplied by the model integration; skip unsharded weights.
register_prefetch_chain("attention", [w for w in attention_candidates if is_gtp_param(w)])
classify_gtp_remat_chains(model, cuda_graph_impl="full_iteration")
```

- **Membership and order:** warmup learns the order of uses; registration order does not
  set prefetch order. Recompute-forward can visit a subset in a different order, within
  the same registered chain boundaries.
- **Depth:** how many gathers the chain keeps in flight ahead of the use being consumed.
  A deeper prefetch gives each gather more compute to hide behind, at the cost of up to
  `depth` more gather buffers per weight shape. Every member of a chain has its depth; the
  defaults come from `GTP_CONFIG.prefetch_depth` and `GTP_CONFIG.expert_prefetch_depth`.
- **Grouped experts:** pass `weight0` to include the entire local-expert projection.
  Coalescing is preserved. Empty selections are valid; conflicting assignments,
  replicated weights, mixed dense/grouped weights, mixed process groups and mixed depths are rejected.
- **Runtime mapping:** classification splits captured/eager scopes. Chains can share
  communication streams but maintain separate temporary weight buffers; more chains
  can increase memory use. Built-in and registered chains use one metadata table for
  grouped/captured queries; runtime behavior does not infer these properties from chain names.

Use the same registration on every participating rank. The API requires existing
GTP operator integration; it does not enable sharding or add support to new operators.

#### Grouped-expert chains (one-block-ahead)

*Problem.* A chain gives every all-gather exactly **one consume-step of runway** — layer *i*'s AG hides behind layer *i−1*'s GEMM — which suffices only while the transfer stays inside the NVLink domain. Routed-expert weights fail that test twice over: by **volume**, a block gathers `2 × num_experts / EP` expert weights — NCCL-coalesced into just **two** all-gathers, one for FC1 and one for FC2 — so those two transfers carry most of the block's bytes; by **distance**, `EGTP_remat` is the group that leaves the NVLink domain. The expert transfer therefore stays partly exposed in **every** MoE block, and the exposure grows as expert count rises and per-GEMM time falls.

*Design.* In eager and CUDA-graph modes, `linear_fc1` and `linear_fc2` each get their own homogeneous chain instead of sharing the general chain. Standard initialization assigns `GTP_registered_default_expert_fc1_{graphed,ungraphed}` / `GTP_registered_default_expert_fc2_{graphed,ungraphed}`; explicit registrations or default-name collisions can change the logical-name component. The low-level unregistered classifier retains `GTP_remat_grouped_fc1_{graphed,ungraphed}` / `GTP_remat_grouped_fc2_{graphed,ungraphed}`. A homogeneous chain orders the **same weight role of consecutive MoE blocks**, so the next use is a whole block ahead rather than one GEMM ahead. The roles stay in *separate* chains deliberately: merging them would order `layer_N.fc1 → layer_N.fc2 → layer_{N+1}.fc1 → …`, so `fc1` would prefetch the **same block's** `fc2` — one GEMM of runway again — and only `fc2` would reach across the block boundary. When one block of compute does not cover the transfer (EGTP outside NVLink at large scale), `expert_prefetch_depth = 2` issues each gather two blocks ahead, so long blocks lend their slack to short ones.

*Result.* The win is **resource overlap**, not faster compute and not a faster network:

- **Runway** — an expert gather now hides behind the entire preceding **MoE block** instead of a single GEMM.
- **Utilization** — the interconnect works under the dense window where it used to idle, and the GPU no longer stalls waiting on the gather: both are busy at once.
- **Cost** — one extra buffer set per weight role and depth level (see *double buffering* below). No extra collectives, no change to the math.
- **Bound** — same transfers, same GEMMs, only a different schedule, so the recovered time is exactly the transfer that used to sit on the critical path.

The figure below puts both schedules on one time axis, aligned at *block start* (**top:** shared chain, **bottom:** separate grouped-expert FC1 and FC2 chains). **Shaded bands** mark which resource is idle — red where one side waits, green where both are busy; **dashed arrows** trace each gather from the GEMM that launches it to the GEMM that consumes it; the **arrow at the right** is the recovered time, equal to the two hatched `STALL` bars above it.

![GTP grouped-expert AG prefetch — one-step-ahead vs one-block-ahead](../../images/generalized_tensor_parallel/0725_gtp_grouped_oneblock_prefetch.png)

Three consequences:
- **One shared stream.** `_stream_key` collapses the fc1/fc2 role, so both chains resolve to a single AG stream and their all-gathers serialize instead of splitting interconnect bandwidth. The capture-axis suffix is preserved, so eager and captured ops still never share a stream.
- **Double buffering** — what makes the deeper prefetch *safe*:
  - one-block-ahead makes block *N* and block *N+1* weights **live at the same time** — same shape, two tensors in flight;
  - buffer assignment gives same-class weights whose first uses are at most `depth` apart different buffers, so consecutive blocks alternate between **depth + 1** buffers (two at depth 1);
  - sharing one buffer would **overwrite the weight the running GEMM is still reading** — a silent-correctness bug, not a crash;
  - the rule is the same for every chain; grouped chains are same-class throughout, so they always alternate, while dense chains pay a second buffer only where two same-shape weights are adjacent (see *Buffer / memory management*).
- **CUDA-graph integration.** The supplement to #6057 preserves the role split in full-iteration and local graphs:
  - graph boundaries drain **all captured chains**, while leaving eager chains outside the capture;
  - the runner registers the shared grouped AG/RS streams and routes gradient-ready hooks to each parameter's actual RS stream;
  - captured RS outputs retain exclusive ownership, and local-graph wgrad rings keep FC1/FC2 storage separate even when their shapes match;
  - forward uses prefetch the same role in the next block; backward uses follow the reverse order. The chain heads still gather on demand. The available overlap depends on computation and communication duration; it is not a guarantee that all communication is hidden.

### 3.5 GTP_remat + Multi-Token Prediction (MTP)

**The one thing to know:** MTP consumes `embedding` and `output_layer` **`1 + mtp_num_layers` times per forward**, not once. Everything below follows from that.

#### What MTP does to the chain

Two independent violations of the *one consume per weight per step* assumption in §3.4:

- **Shared weights.** Each MTP layer re-embeds its shifted input with the main `embedding`, and every prediction head (main + one per depth) runs the main `output_layer`.
- **A replayed layer.** With `--mtp-use-repeated-layer` a *single* MTP layer object is built and applied `mtp_num_layers` times (`MultiTokenPredictionBlock.forward` indexes `self.layers[0]` every iteration), so its weights — grouped experts included — are consumed once per depth.

**First-use order has one position per weight, but the model has several uses.** A weight enters the order on its *first* use, so a re-used weight is not added again. An L6 + 2-depth chain orders `embedding → decoder.0..5 → mtp.0.eh_proj → mtp.0 attn/shared-experts → mtp.1 … → output_layer`, with MTP's routed experts on the grouped `fc1`/`fc2` chains — 19 positions, but 36 uses.

**Both directions follow uses, not positions.** `embedding` and `output_layer` each contribute `mtp_num_layers` extra uses; under `--mtp-use-repeated-layer` every weight of the replayed layer does too. A weight is therefore reached far from its first-use position, and anything that assumed "one visit per weight, in order" fails.

#### How the chain supports it

MTP is absorbed by three rules:

- **Every use needs a current gathered weight, not necessarily its own all-gather.** A use reads its buffer only if the buffer holds its weight: before the first fence, an unread prefetch issued for it; on eager chains past the first fence, any gather of the weight still there, whichever gather put it there (residency). Any other use gathers on demand. The fence forgets every held gather before the optimizer changes any shard. Uses between the first and second fence, repeats included, are recorded, and the second fence builds them into the chain's plan, so the repeated uses are prefetched too — or not gathered at all when their buffer still holds the weight. A loop that never calls the fence never enables residency.

- **Per-consume gradients accumulate.** Every consume produces its own wgrad and its own reduce-scatter, and the weight's `main_grad` ends up holding their sum — which is its true gradient. A weight keeps only one reduce-scatter in flight at a time, so an outstanding one is completed and accumulated before the next begins.

  **`output_layer` is the exception**: eligible linear uses accumulate before the collective,
  producing **one reduce-scatter per accumulation window**. The non-pipeline schedule calls
  `finalize_gtp_forward_counts(model)` after its last forward and before its last backward.
  `WgradAccumulationWindow` tracks outstanding uses: each counted forward adds one,
  and each backward removes one. Closing the forward window allows reduction when
  that count reaches zero, including repeated MTP heads, with compute left to overlap.
  That reduce-scatter is collected at the fence (or drained by this weight's next one), not by
  the chain's next reduce-scatter, so the rest of backward hides it.
  Counts never depend on the global microbatch calculator or a previous iteration.
  Grad-disabled or unexpected forwards select an explicit `FENCE_ONLY` state until
  finalization resets the window; counters never double as fallback flags.

  Custom loops can call the same API, or omit it and flush at the final GTP fence. Both
  paths require `finalize_model_grads` (or the equivalent GTP fence before DDP finalization
  and optimizer use). The fallback, also used by the combined MoE schedule, loses backward
  overlap. Disconnected forwards, recomputation, and grad-disabled uses can select this
  fallback. The early path requires at most one backward per counted forward; further
  forwards or backwards after an early reduction raise an error.

  Pipeline-parallel and CUDA-graphed weights retain per-consume reduction. TE-backed weights
  never reach this accumulation hook.

- **The deferred finalize follows issue order, not the chain.** Each reduce-scatter is pushed onto its chain's FIFO queue (`_INFLIGHT_WGRAD_RS[chain_id]`) and finalized in FIFO order once the queue exceeds `_max_inflight_wgrad_rs()` (§3.8), rather than looked up through `next_w`. This remains valid even when MTP causes backward to stop following forward chain order.

The first rule applies with or without `async_reduction`, and so does output-layer accumulation. Deferred finalization applies only when that option is on; with it off, each issued reduce-scatter completes inline.

> Both hazards are **silent**. A stale gather keeps the loss finite and merely wrong, and a dropped reduce-scatter trains on an incomplete gradient — neither raises. Each buffer's held gather is what rules out the first: a use reads a buffer only when it holds the use's weight. To verify that in a run, turn on `check_param_states`.

Each chain logs its schedule once as a table (`[GTP plan: <chain>]` for eager chains when the plan is built, `[GTP first-use order: <chain>]` for graphed chains at the first fence): every use with its kind, layer, gathered format and shape, gather buffer, and where its gather is issued (`@p` by the use at position p, `start`, `held` for no gather, `demand` for on demand).

#### Configuration traps

- **One `/` segment per depth, all identical.** `MEM*EM/*E/*E` = 6-layer decoder + 2 MTP depths. `MEM*EM/*E*E` = *one* depth whose MTP layer is 4 layers deep — a different model.
- **The pattern silently overrides `--mtp-num-layers`** to the number of `/`-separated segments (`arguments.py`, warning `"conflicts with MTP depth count"`). If a run appears to execute fewer MTP layers than requested, this is almost always why — **trust the arg dump, not the flag**.
- `--mtp-use-repeated-layer` is generated from the `TransformerConfig` dataclass, so it never appears as a literal string in `arguments.py`. At `mtp_num_layers=1` it is a no-op: the loop runs once either way and the parameter set is identical.


### 3.6 CUDA graph integration

GTP supports both **full-iteration CUDA graphs** and **local/partial CUDA graphs**. The common integration keeps graph and eager chains separate, learns each chain's order during warmup, tracks the side streams each capture uses, and preserves stable addresses for captured communication buffers. Full-iteration capture has no boundary between individual layer graphs. Local capture divides the model into independently replayed graph runners, so communication at a runner boundary requires an explicit completion protocol. The sections below describe the unified direct-stream collective dispatch used across all modes and the local-graph ownership rules required for cross-graph backward overlap.

#### Direct GTP-stream collective dispatch

Repeated GTP-to-NCCL stream handoffs add unnecessary synchronization and can
create dense dependencies during CUDA graph capture. Both weight all-gathers
and ordinary gradient reduce-scatters always dispatch directly (`async_op=False`)
on GTP's high-priority communication streams (`ag_stream` and `rs_stream`, or on
the caller stream for synchronous calls) across eager, partial-capture, and
full-iteration modes, recording their completion events (the gather buffer's
`ready_event`, `rs_event`, and wgrad ring-slot readiness) immediately after issue
with no asynchronous NCCL `Work` handle. No additional configuration is required.

![All-gather completion with private NCCL dispatch versus direct GTP-stream dispatch](../../images/generalized_tensor_parallel/gtp_full_iteration_collective_dispatch.png)

Compute waits on the gather buffer's `ready_event` / `rs_event` in every mode, preserving compute
overlap without bouncing through c10d's private per-group NCCL stream.

Prefetch, completion events, and asynchronous gradient finalization are
preserved across all execution modes. Deferred FP32-sum reduce-scatter retains
its asynchronous `Work` lifecycle. Initial validation used PyTorch
`2.13.0a0+9186a08b2c`, CUDA 13.3 and NCCL 2.31.2.

#### Cross-graph backward reduce-scatter overlap

*Problem.* A local backward graph may launch GTP all-gathers and wgrad reduce-scatters on side streams. The conservative completion boundary drains both kinds of communication before releasing the next graph. This is correct, but it serializes the current graph's RS tail with otherwise independent compute in the next graph. Releasing the next graph earlier introduces two ownership requirements: each graph must drain only its own communication, and an RS input must remain alive until NCCL has stopped reading it even if another graph has started.

*Without cross-graph overlap.* The conservative backward schedule drains communication in two stages:

```text
Stage 1: graph-owned AG handles -> wait graph-owned AG streams
Stage 2: graph-owned RS handles -> finalize main_grad -> wait graph-owned RS streams
```

`bwd_completion_event` is recorded after Stage 2. The next graph therefore starts after the current graph's AG, RS, and `main_grad` finalization have completed. Because the RS input lifetime cannot extend into the next graph, no persistent cross-graph wgrad ring is required.

```text
time -------------------------------------------------------------------------------->

runner i       wgrad GEMM -> launch RS_i -> Stage 1: drain AG -> Stage 2: wait RS_i
RS stream                    +---------------- RS_i -----------------> add main_grad_i
runner i stream                                                        -> completion_i
main stream                                                             wait completion_i
                                                                         -> runner i-1
```

*Design.* Cross-graph overlap keeps the same two drain stages but moves `bwd_completion_event` between them. Stage 1 establishes that the graph's all-gathers are complete, which is sufficient to release the next graph. Stage 2 remains ordered after the event and drains RS before finalizing `main_grad`. This creates a compute window for the RS tail without changing the collective or gradient math.

*With cross-graph overlap.* The main stream may launch the next backward graph while the current graph's RS and `main_grad` finalization continue. Fixed-address ring slots and replay-time events protect each RS input for the longer lifetime.

```text
time ------------------------------------------------------------------------------------>

runner i       wait ready[S0] -> wgrad_i writes S0 -> Stage 1 -> completion_i
RS stream                                      +------ RS_i(S0) ------> ready[S0] -> add_i
main stream                                                     +-> launch runner i-1
runner i-1                                                         wait ready[S1]
                                                                   wgrad_i-1 writes S1
RS stream                                                          +--- RS_i-1(S1) ---> ready[S1]
main stream                                                                        +-> runner i-2
runner i-2                                                                            wait ready[S0]

                  S0 and S1 are allocated before capture, outside the shared graph pool.
```

The two modes differ only in release timing and the storage required to make early release safe:

| Property | Without cross-graph overlap | With cross-graph overlap |
|---|---|---|
| `bwd_completion_event` | After Stage 2 | Between Stage 1 and Stage 2 |
| RS overlap with the next graph | No | Yes |
| Persistent wgrad ring | Not required | Required |
| Additional persistent memory | None for the ring | Bounded by `graph_wgrad_ring_size` |

*Implementation.* Cross-graph overlap is implemented by the following cooperating mechanisms:

1. **Capture-local communication ownership.** `track_gtp_capture_comms()` creates one `GTPCaptureCommState` per backward capture. `register_capture_comm()` records the exact params, AG streams, and RS streams touched by that graph. Both drain stages pass `capture_comms.params` to `wait_async_comms()`, so a graph drains only communication it owns.
2. **Two-stage completion protocol.** Stage 1 joins graph-owned AG streams before recording `bwd_completion_event` (all-gathers need no host drain: their consumers wait on the gather slots' completion events). Stage 2 drains graph-owned RS handles, accumulates reduced wgrads into `main_grad`, and joins the RS streams.
3. **Persistent wgrad-ring allocation.** `initialize_graph_wgrad_rings()` runs after DDP creates `main_grad` and before graph capture. `allocate_graph_wgrad_rings()` allocates fixed-address tensors outside the shared graph pool. Slots are keyed by communication domain, unsharded shape, padded shape, dtype, and expert index. The default ring size is two.
4. **Actual RS-input ownership.** `_prepare_wgrad_reduce_scatter_inputs()` registers the ring slot selected as the actual NCCL input. If one graph maps multiple parameters to the same slot, capture fails with a request to increase `graph_wgrad_ring_size`.
5. **Replay fencing.** Before replay writes a slot, the graph runner waits for its `ready_event`. The RS stream publishes that event only after NCCL has stopped reading the slot. Different slots may remain live concurrently; reuse of an occupied slot waits.
6. **Final gradient fence.** `wait_for_gtp_grad_reduction_on_current_stream()` joins GTP side streams and graph-runner streams before DDP or the optimizer consumes `main_grad`.

*Result and cost.* The ring owns the padded RS input. The wgrad GEMM writes the logical prefix, the alignment tail remains zero (§3.7 covers why that permanent zero has to be excluded from `num_zeros`), and a non-ring producer is copied into the logical view before reduce-scatter. The bounded memory cost is up to `graph_wgrad_ring_size` full unsharded wgrad buffers for each matching scheduling/shape domain, rather than one buffer per layer. The default ring size of two is sufficient when each graph has one same-key writer: one slot may remain an in-flight RS input while the next graph writes the other, and reuse waits on the older slot's `ready_event`. A larger ring is needed only when one graph contains multiple same-key writers whose reduce-scatter inputs can be live together. Capture rejects unsafe same-slot reuse instead of silently aliasing it.

The feature applies only to **local/partial CUDA graphs** and is enabled automatically. Full-iteration CUDA graphs do not use this feature because their backward execution has no local graph boundary.

Eager callers that request persistent wgrad storage use a separate ring controlled by
`eager_wgrad_ring_size` (default 2, minimum 1). On the first persistent-buffer request
in a domain, all matching registered parameters are bound to fixed slots in registration
order using the shared allocator and the same round-robin rule as CUDA graphs. Domains keep
communication, shape, dtype, and expert index separate; grouped FC1 and FC2 have separate
rings. Each domain allocates the smaller of the configured depth and its writer count.
Before reuse, the previous owner finalizes any pending reduction and the compute stream
waits on the slot's completion event. A deeper ring delays reuse and may improve overlap,
at the cost of additional unsharded gradient buffers. It does not change gather-buffer
double buffering, and a repeated backward for the same parameter still reuses its bound
slot. Configure the depth before the first backward; `reset_gtp_state()` clears both the
slots and their assignments.

### 3.7 Per-parameter alignment padding

Low-precision tiling formats need each rank's local shard aligned to their tile size (MXFP8: 32, NVFP4: 16) — plain equal-sized AG/RS shards only need `dim0` divisible by `gtp_remat_size`, which padding is not required for (`_gtp_slice_one_param` skips it and just asserts that divisibility when `pad_for_alignment == 0`). BF16 has no tile-size requirement, so `configure_gtp_remat_from_recipe` sets `pad_for_alignment=1` for it — `dim0` still isn't guaranteed divisible by `gtp_remat_size` on its own, so padding stays on, just bounded to `gtp_remat_size - 1` rows instead of a 16/32-row tile margin. A weight's real `dim0` is rarely already a multiple of `pad_for_alignment × gtp_remat_size`, so `_gtp_slice_one_param` pads the *logical* tensor up to the next multiple before slicing it evenly across `gtp_remat_group` (§1.3) — the padding lands as a contiguous suffix of that padded buffer. It is real, allocated storage, but the wgrad GEMM only ever writes the logical prefix (§3.6), so it stays exact `0.0` for the life of the run: a permanent structural zero, not a value that merely happens to be zero.

#### Where padding lands

```text
alignment = pad_for_alignment × gtp_remat_size
pad_length = amount needed to round dim0 up to a multiple of alignment
shard_size = (dim0 + pad_length) / gtp_remat_size   -- same for every rank
```

**Case A — padding fits in the tail shard (the common case).**

```text
dim0 = 48, gtp_remat_size = 2, pad_for_alignment = 16
  -> alignment = 32, pad_length = 16, shard_size = 32 rows

row:        0                          32                        48          63
            |---------- rank 0 ----------|---------- rank 1 ----------------|
            |<-------------- real (48 rows) -------------->|<-- pad (16) -->|

rank 0 (32 rows):  [ real real real real ................ real ]        pad rows = 0
rank 1 (32 rows):  [ real ............ real | pad pad .......... pad ]  pad rows = 16  <- tail rank
```

**Case B — small `dim0` makes padding spill backward from the tail rank into lower-numbered ranks' shards too.**

```text
dim0 = 1, gtp_remat_size = 4, pad_for_alignment = 16
  -> alignment = 64, pad_length = 63, shard_size = 16 rows

row:  0  1                                                                    63
      |---rank 0---|------ rank 1 ------|------ rank 2 ------|------ rank 3 ------|
      |r|<------------------------- pad (63 rows) -------------------------------->|

rank 0 (16 rows):  [ real | pad pad pad ........ pad ]              pad rows = 15
rank 1 (16 rows):  [ pad pad pad ...................... pad ]       pad rows = 16  (fully padding)
rank 2 (16 rows):  [ pad pad pad ...................... pad ]       pad rows = 16  (fully padding)
rank 3 (16 rows):  [ pad pad pad ...................... pad ]       pad rows = 16  <- tail rank
```

Case A is what §1.3's "tail slice" framing describes for the reassembled tensor — true per-shard too, whenever `pad_length` is smaller than one shard's own row count. Case B is why any per-rank consumer of this layout (e.g. `gtp_local_pad_zero_count` in `tensor_parallel/layers.py`) has to compute padding from each rank's **row offset in the unsharded padded buffer**, rather than assuming only the tail rank ever holds it.

#### Why pad this way

- **Uniform shard sizes without runtime coordination.** `pad_length` is a pure function of `dim0`, `pad_for_alignment`, and `gtp_remat_size` — computed once, locally, at shard-construction time. No cross-rank negotiation is needed to agree on a shard size before the first AG/RS.
- **Equal-sized AG/RS shards fall out for free.** For MXFP8/NVFP4, `pad_for_alignment` is set to the precision format's tile size, so the same pass that satisfies tiling also leaves every rank with an equal-sized shard. For BF16, `pad_for_alignment=1` rounds `dim0` up to the next multiple of `gtp_remat_size` directly — no tile size to satisfy, so padding is only the minimum AG/RS itself requires.
- **A contiguous tail keeps stripping (and resharding) cheap.** Padding is always appended as a suffix *before* slicing, never interleaved with real data, so recovering the logical tensor is a single trailing slice (`tensor[:-pad_length]`) — simple enough to stay correct even when a checkpoint reload changes `gtp_remat_size` and thus the padded size (§3.3's `allow_shape_mismatch`).
- **A predictable invariant other systems can build on.** "Padding is always an exact structural zero, never written" is safe for any consumer that needs to distinguish real elements from padding — DCP's cross-topology reshard tolerance (§3.3) and the wgrad-ring's fixed-address buffers (§3.6) both lean on it, and it's what lets `count_zeros_fp32` exclude these permanent zeros from `num_zeros` instead of miscounting them as converged-to-zero gradients.

#### Trade-off

- **Wasted memory and bandwidth.** Every padded row is allocated in the weight, gradient, and optimizer-state buffers, and travels over the wire on every gather/reduce-scatter — pure overhead, `pad_length / (dim0 + pad_length)` of the padded tensor.
- **Negligible in the common case, severe in the small-`dim0` one.** That fraction is ~0 when `dim0 ≫ pad_for_alignment × gtp_remat_size`, but Case B's `dim0 = 1` weight pads to 64 rows — **98% (63/64) padding**, with 3 of its 4 per-rank shards pure padding and contributing nothing.
- **No automatic mitigation.** Choosing `gtp_remat_size` to divide (or nearly divide) a weight's real `dim0` avoids this, but GTP does not warn when it doesn't — it's on the caller to notice.
- **A bookkeeping tax on every raw-buffer consumer.** Checkpointing, `num_zeros`, and the wgrad ring all have to explicitly account for padding rather than assume a shard's buffer is fully real.

### 3.8 Bounded FIFO wgrad reduce-scatter queue & symmetric send-buffer recycling

![GTP bounded FIFO wgrad reduce-scatter overlap](../../images/generalized_tensor_parallel/1228_gtp_wgrad_rs_fifo_overlap.png)

To avoid stalling backward when a wgrad reduce-scatter outlasts a single GEMM, GTP_remat queues in-flight collectives per chain in `_INFLIGHT_WGRAD_RS[chain_id]` and pops the oldest entry (`main_grad.add_` + DDP `register_grad_ready`) only when the queue exceeds `_max_inflight_wgrad_rs()`:

| Chain type | Knob (default) | Behavior |
|---|---|---|
| **Non-grouped dense** (eager & `full_iteration` CG) | `GTP_CONFIG.wgrad_finalize_depth` (`4`) | Overlaps multiple downstream GEMMs with near-zero extra HBM via buffer recycling |
| **Grouped MoE** (`egtp_fc1` / `egtp_fc2`, eager) | `GTP_CONFIG.grouped_wgrad_finalize_depth` (`1`) | Opt-in `> 1` via `update_gtp_config(...)` when spare HBM is available |
| **Partial per-layer CG & graphed grouped chains** | Pinned to `1` | Preserves lag-1 ring slot contracts |

![Why dense chains default to depth 4 with buffer recycling while grouped MoE chains default to depth 1](../../images/generalized_tensor_parallel/1228_gtp_wgrad_dense_vs_moe_recycling.png)

**Key mechanisms:**
- **Send-buffer recycling (`_recycle_inflight_symm_wgrad_buf`):** Under `--gtp-remat-nccl-ub`, heterogeneous dense weights (`fc2 → fc1 → proj → qkv`) reuse an older matching in-flight send buffer (`_wgrad_input_bufs`) guarded by its `rs_event` **without draining `_INFLIGHT_WGRAD_RS`** (stopping if a larger unrecycled RS precedes it), keeping dense HBM overhead near zero across depths. Grouped MoE chains have uniform consecutive shapes, so they default to `depth = 1` (actual throughput gains and HBM overhead are workload-dependent).
- **Per-backward scoped drain (`_schedule_drain_at_backward_end`):** Registers a callback on the active autograd `GraphTask` so each backward (including nested/overlapping backwards) drains its own chains before returning to DDP.
- **Batched routed accumulation:** Multi-weight routed leaders finalize shards via `torch._foreach_add_`.

### 3.9 Whole-matrix expert placement

Currently, `whole_matrix` applies only to routed-expert grouped weights across EGTP ranks; dense GTP weights remain row-sharded.

By default (`--gtp-storage-placement=row_shard`), `EGTP_remat` shards every routed expert's `FC1` and `FC2` matrices along rows across the EGTP group. Setting **`--gtp-storage-placement=whole_matrix`** instead partitions along the **expert axis**: as illustrated below for 8 EP-local experts (`E0`–`E7`) across `EGTP_remat = 4`, each rank stores complete `FC1` and `FC2` matrices for its owned experts (Rank 0 owns `E0`–`E1`, Rank 1 owns `E2`–`E3`, etc., giving 4 complete matrices per rank instead of 16 quarter-matrix row shards) and keeps empty zero-row local shards for non-owned experts.

![Routed-expert ownership across EGTP ranks: row_shard versus whole_matrix](../../images/generalized_tensor_parallel/gtp_whole_matrix_ownership.png)

**Why use `whole_matrix`:**
- **Communication-free Muon updates:** Matrix-level optimizers such as Muon (Newton-Schulz orthogonalization) operate on full 2D matrices during `optimizer.step()`. With `row_shard`, Muon must gather row shards before orthogonalization and scatter the updated shards back every step, adding two matrix exchanges and large temporary buffers. With `whole_matrix`, each owning rank already holds the complete weight, reduced gradient, FP32 master, and momentum locally — eliminating optimizer-time matrix communication and reducing peak reserved memory.
- **Unchanged weight footprint and fwd/bwd collectives:** Persistent weight bytes per rank, forward/backward collective count (one packed AG and one stacked RS per prefetch group), wire volume, and step-for-step numerics match `row_shard`.

As shown in the architecture diagram below, both `RowShardPlacement` (`row_shard`, default) and `WholeMatrixPlacement` (`whole_matrix`, opt-in) plug into the same GTP scheduler, `GTPPlacement` contract (`all_gather` / `reduce_scatter` in `gtp_placements.py`), completion/scratch lifecycle, and DDP hooks — only ownership and collective packing differ.

![Shared GTP scheduling and transport contract, placement-specific ownership and packing, and orthogonal storage representation](../../images/generalized_tensor_parallel/gtp_placements.png)

- **Orthogonal storage formats:** Supports **BF16** and **native MXFP8** (`--fp8-recipe mxfp8 --fp8-param-gather`) through the same placement API. Initialization redistributes dense weights with one all-to-all (preserving `row_shard` RNG order), leaving empty zero-row local shards on non-owners that are excluded from optimizer groups; MXFP8 transports native data, block scales, and rowwise/columnwise orientations.
- **Checkpoints:** Distributed checkpoints convert bidirectionally between `row_shard` and `whole_matrix` (model and optimizer state) with no offline conversion.
- **Current limitations:** Requires `num_moe_experts % (EP * EGTP) == 0` (`EGTP=1` is a no-op), `TP=ETP=PP=CP=1`, eager execution (no CUDA graphs), bias-free TE grouped experts, and BF16 or native MXFP8 (`--fp8-recipe mxfp8 --fp8-param-gather`).

## 4. Testing

**Whenever you add or change a GTP_remat/EGTP_remat feature, run the GTP_remat unit-test suite below as a sanity check before opening a PR.** These tests exercise the full TE↔Mcore path (weight gather/RS, DDP, distributed optimizer, finalize, grad-norm) and catch silent-correctness regressions that don't surface as crashes.

```bash
# 4 GPUs. GTP_remat requires TransformerEngine >= 2.19. -m "not flaky_in_dev" matches CI's
# dev filter and excludes test_gtp_partial_cg.py's flake under shared-process load
# (suspected but unconfirmed cuBLASLt algorithm-selection sensitivity).
torchrun --nproc-per-node 4 -m pytest tests/unit_tests/generalized_tensor_parallel/ -v -m "not flaky_in_dev"
```

Run the sequence-sharding tests on both 4 and 8 GPUs to cover all layouts:

```bash
for ranks in 4 8; do
    uv run python -m torch.distributed.run --nproc-per-node "$ranks" -m pytest -q \
        tests/unit_tests/test_gtp_parallel_layout.py \
        tests/unit_tests/generalized_tensor_parallel/test_gtp_cp_overlap.py
done
```

The fp32-accumulation primitive itself is covered outside this suite, by `tests/unit_tests/distributed/test_reduce_scatter_with_fp32_accumulation.py`, which does not require GTP_remat.

The parameter-readiness contract itself (§3.2) is likewise covered outside this suite, by `tests/unit_tests/distributed/test_param_readiness.py` — CPU-only, no GPU or GTP_remat required. It pins the branches the 4-GPU test does not exercise: `align_param_gather`, pre-hooks removed mid-sequence, and a collected DDP or bucket group.

The `num_zeros` padding correction (§3.7) has two more layers of coverage outside this suite, both CPU-only: `tests/unit_tests/tensor_parallel/test_layers.py::TestGtpLocalPadZeroCount` unit-tests `gtp_local_pad_zero_count`'s row-offset math directly (no padding, tail-only, DP-fragment overlap variants, and the small-`dim0` spillover case), and `tests/unit_tests/optimizer/test_clip_grads.py::TestCountZerosFp32GtpPadding` checks `count_zeros_fp32`'s subtraction with and without an explicit `.gtp_pad_zeros` stamp.

The suite targets ≥ 4 GPUs and TransformerEngine >= 2.19.

A green suite run (skips for unmet hardware/config are acceptable) is the minimum bar for any
GTP_remat change.

## 5. Citation

If you use GTP in your research or project, use the following citation:

```bibtex
@article{fan2026gtp,
  title={Generalized Tensor Parallelism: Powering Trillion-Parameter LLM Training at 10+ EFLOP/s},
  author={Fan, Shiqing and Narayanan, Deepak and Zhang, Jimmy and Duan, Jiangfei and Singhania, Prajwal and Zhang, Haoran and Wang, Wanying and Monk, Philip and Chen, Xuwen and Zhao, Liangyu and Casper, Jared and Yang, Jun and Shoeybi, Mohammad and Catanzaro, Bryan and Korthikanti, Vijay Anand},
  journal={arXiv preprint arXiv:2611.32057},
  year={2026}
}
```
