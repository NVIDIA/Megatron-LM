{/*
   Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software or related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# CUDA Graph

CUDA Graphs reduce kernel-launch overhead by recording GPU operations once and replaying the recording on subsequent iterations. Megatron-LM provides three CUDA graph implementations controlled by `--cuda-graph-impl`.

For implementation background and design details, see NVIDIA's
[Transformer Engine and Megatron-LM CUDA Graph Support](https://docs.nvidia.com/dl-cuda-graph/latest/torch-cuda-graph/te-megatron-cuda-graphs.html).
That article is a useful conceptual reference, but some examples there still use older flags such as
`--enable-cuda-graph` or `--cuda-graph-scope full_iteration`; in this repository, prefer
`--cuda-graph-impl local|transformer_engine|full_iteration` as documented below.

## Overview

CUDA graph behavior is set by three orthogonal flags:

| Flag | Values | Purpose |
|---|---|---|
| `--cuda-graph-impl` | `none` / `local` / `transformer_engine` / `full_iteration` | Which capture backend or strategy to use |
| `--cuda-graph-modules` | `attn` / `mlp` / `moe` / `moe_router` / `moe_preprocess` / `mamba` | Per-layer **training** capture coverage; multi-valued and only meaningful for `local` and `transformer_engine` |
| `--inference-cuda-graph-scope` | `none` / `layer` / `block` | Granularity of CUDA graphs during **inference**; only `local` supports non-`none` values |

Supported combinations:

| `--cuda-graph-impl` | Backend | Training capture | Inference capture |
|---|---|---|---|
| `none` | — | off | off |
| `local` | MCore `CudaGraphManager` | per-layer, controlled by `--cuda-graph-modules` | `layer` (default) or `block`, controlled by `--inference-cuda-graph-scope` |
| `transformer_engine` | TE `make_graphed_callables()` | per-layer, controlled by `--cuda-graph-modules` | not supported (`none` only) |
| `full_iteration` | MCore `FullCudaGraphWrapper` | one graph per training iteration; `--cuda-graph-modules` must be empty | not supported (`none` only) |

---

## CUDA Graph — Local Implementation (`--cuda-graph-impl local`)

Uses MCore's built-in `CudaGraphManager`. During training, this is a per-layer mode:
leaving `--cuda-graph-modules` unset captures the whole Transformer layer, while specifying
modules restricts capture to selected sub-regions. During inference, `local` can instead attach
graphs at either the layer boundary or the enclosing block boundary, as controlled by
`--inference-cuda-graph-scope`.

Operationally, this path is tightly integrated into MCore training and inference:

- graphable modules create and own their `CudaGraphManager` instances automatically
- the existing training schedules drive warmup/capture/replay automatically
- users select the mode through config flags only; there is no separate helper API to
  wire into a custom training loop or a separate need to handle static input buffers

### Usage

```bash
--cuda-graph-impl local
```

### `--cuda-graph-modules` options

| Module | What is captured |
|---|---|
| *(empty / not set)* | Entire Transformer layer (default) |
| `attn` | `TransformerLayer._forward_attention()` |
| `mlp` | `TransformerLayer._forward_mlp()` for dense layers |
| `moe` | `TransformerLayer._forward_mlp()` for MoE layers (drop-and-pad only) |
| `moe_router` | MoE router + shared experts (if not EP-comm-overlapped) |
| `moe_preprocess` | `MoELayer.preprocess()` — must be paired with `moe_router` |
| `mamba` | Mamba SSM layer |

**Example — MoE model, capture attention and router:**
```bash
--cuda-graph-impl local \
# Optionally restrict captured modules (default: capture whole layer, but not working for MoE dynamic shapes)
--cuda-graph-modules attn moe_router moe_preprocess
```

---

## CUDA Graph — Transformer Engine Implementation (`--cuda-graph-impl transformer_engine`)

Uses Transformer Engine's `make_graphed_callables()` path. In Megatron-LM's CLI, this has the
same training granularity as `local`: leaving `--cuda-graph-modules` unset captures the whole
Transformer layer, while specifying modules restricts capture to selected sub-regions. The main difference from
`local` is the backend implementation and feature compatibility. Unlike `local`, this path does
not support inference CUDA graphs.

Compared to `local`, this path exposes a more general and self-contained API via TE's
`make_graphed_callables()`, giving users greater flexibility and control over how CUDA graphs are
wired into custom training loops. The trade-off is that it requires more manual setup:

- the training loop must instantiate `TECudaGraphHelper`
- the training loop must call helper methods such as `create_cudagraphs()` and
  `cuda_graph_set_manual_hooks()` at the correct points

Megatron-LM's stock training loop already wires these calls in `megatron/training/training.py`,
but custom training scripts must do the same work themselves.

For scheduler-produced THD batches, use `--use-varlen-dataset`,
`--sequence-packing-scheduler dp_balanced`, `--cuda-graph-modules attn`,
`--pad-packed-seq-alignment max`, and an explicit `--cuda-graph-thd-max-packed-sequences`. The metadata capacity includes one
reserved dummy document for token padding. `--max-seqlen-per-dp-cp-rank` sets the
fixed local token capacity; the source global batch size and micro-batch size 1
must stay fixed. PP/VPP automatically keeps graph inputs alive until their
corresponding backward even when packing reduces the number of microbatches.
Source-batch ramp-up is unsupported: `--step-batch-size-schedule`
is rejected for this path, and the deprecated `--rampup-batch-size` is ignored by
the microbatch calculator. Increasing the source batch would require recapturing
the graphs with a new capacity. Dynamic CP, EP communication overlap, delayed
wgrad, and paged stash are outside this path. GDN layers stay eager with these batches
because they read the packed sequence offsets on the host. For mHC models, scheduler-packed THD
graphs additionally require the mHC attention graph split described under mHC
training; these packing options do not enable mHC capture by themselves.

### Usage

```bash
--cuda-graph-impl transformer_engine \
--cuda-graph-modules attn moe_router moe_preprocess
```

The same training `--cuda-graph-modules` options apply as for `local`, and the default is likewise
whole-layer training capture when the flag is omitted.

### Hybrid models: one graph per mixer and feed-forward pair

`HybridModel` runs each block as two layers: a mixer (attention, GDN, and similar) without a
feed-forward branch, followed by an MoE or MLP layer without an attention branch. With per-layer
graphs, every block therefore launches two forward and two backward graphs.
`--cuda-graph-pair-hybrid-layers` captures each mixer together with the MoE or MLP layer that
follows it as one graph, which halves the graph launches per block:

```bash
--cuda-graph-impl transformer_engine \
--cuda-graph-modules attn moe_router moe_preprocess \
--cuda-graph-pair-hybrid-layers
```

- The pair's graph runs the same operations as the two per-layer graphs. The mixer launches it,
  and the MoE or MLP layer then runs only its work outside the graph, such as the MoE token
  dispatch, experts and combine. With `--fp32-residual-connection`, the pair rounds the mixer's
  FP32 output to the BF16 graph input of the MoE or MLP layer, as the per-layer graphs do.
- The pair is not part of the model, so parameter names and checkpoints do not change.
- A layer keeps its own graph when it cannot be paired: Mamba layers, layers whose neighbor is not
  graphed, pairs split by a pipeline stage boundary, hash-routed MoE layers, and pairs whose two
  layers differ in their FP8/FP4 first/last-layer BF16 setting.
- An MoE layer whose graph contains the MoE megakernel (`--moe-megakernel-backend`) keeps its own
  graph, with a warning: the megakernel's weight views are refreshed eagerly right before that
  graph replays.
- A layer whose own config in a `hybrid_layer_config_list` sets a `cuda_graph_impl` other than
  `transformer_engine` is not paired and runs as it does with per-layer graphs; its neighbor keeps
  its own graph.
- Pairing also enables graphs for eligible layers inside Hybrid MTP blocks. With mHC, these
  layers already use individual wrapper graphs. Hybrid MTP blocks stay eager, with a warning:
  - with `--mtp-use-repeated-layer` and several MTP depths;
  - with `--keep-mtp-in-bf16` in FP8 or FP4 training;
  - when the MTP layer configs of a `hybrid_layer_config_list` select another FP8 or FP4 recipe
    than the model (format, recipe, recipe options or amax reduction group), since one capture
    uses the model's recipe for all layers;
  - with `--fp32-residual-connection`, because the BF16 graph inputs would round the FP32
    residual stream that the eager MTP layers keep.
- The MoE layers of Hybrid MTP blocks also stay eager, with a warning, and the mixers before them
  keep their own graphs, when an MoE layer's own config sets up a graph scope that pairing does
  not capture:
  - `--mlp-chunks-for-training` greater than 1 with `moe_router`;
  - `moe` or whole-layer capture with `--moe-token-dispatcher-type allgather`;
  - `moe` or whole-layer capture with neither drop-and-pad MoE (`--moe-expert-capacity-factor`
    with `--moe-pad-expert-input-to-capacity`) nor `--moe-virtual-expert-load-balance`, which the
    `moe` scope requires for decoder layers too.
- Pairing is skipped, with a warning, with `--overlap-moe-expert-parallel-comm`,
  `--delay-wgrad-compute`, `--fine-grained-activation-offloading`, `--sequence-packing-scheduler`,
  `--enable-mhc-connections` or `--context-parallel-size` greater than 1.
- Wide residual streams (`--wide-residual`) do not support Transformer Engine CUDA graphs:
  configuration validation rejects that combination, with or without pairing.
- The flag has no effect with other `--cuda-graph-impl` values.

### Megatron FSDP v2 partial capture

Use explicit partial capture scopes with Megatron FSDP v2:

```bash
--use-megatron-fsdp \
--megatron-fsdp-version 2 \
--ckpt-format fsdp_dtensor \
--no-gradient-accumulation-fusion \
--bf16 \
--cuda-graph-impl transformer_engine \
--cuda-graph-modules attn moe_router moe_preprocess
```

The integration requires TE >= 2.10 (explicit graph reset), fixed shapes,
and TP=PP=1. Supported regions are
attention, dense MLP, MoE router, and MoE preprocess; preprocess requires router capture.
Dynamic dispatch, routed-expert computation, and combine remain eager. Weights may be
BF16 or MXFP8 (`--fp8-recipe mxfp8`), and context parallelism, selective recomputation,
mHC, MTP and sequence-packing
scheduling compose with capture. FP4, other FP8 recipes, full recomputation, activation
offloading, delayed weight gradients, symmetric-memory buffers, and the separate MoE
expert-overlap schedule are outside this integration. Hybrid layer pairing is also
unsupported for FSDP v2.

Capture temporarily suspends the captured units' FSDP execution hooks. Replay restores
the ordinary module call so the existing hooks gather parameters, release completed
weights, and reduce accumulated gradients outside the graph. This preserves the existing
FSDP prefetch and reduction streams: a successor's all-gather can overlap the current
unit's graph, and completed gradient reductions can overlap independent backward compute.
Actual overlap and step-time improvements depend on the workload and require GPU traces
and separate timing measurements. This path does not enable dispatch/combine all-to-all
overlap with graph computation.

Captured graphs read gathered weights, both MXFP8 planes included, at fixed device
addresses. Captured units therefore share their gathered-weight storage in two slots,
alternating in execution order, until graph deletion: a unit gathers into its slot only
after the previous occupant released it, so the gather is ordered after that unit's
compute, and a prefetch into an occupied slot is skipped and repeated on demand. One unit's
gather can still overlap the previous unit's graph. This costs the gathered weights of the
two largest captured units on every rank, in addition to the configured training-state
shards. TE's padded MXFP8 scale copies stay per unit and are refreshed in place. Reshard
still clears readiness: the next unshard refreshes current weights in the same allocation
before compute waits on its new readiness event.

An FSDP unit nested in the captured part of a layer, such as an input norm that has its own
unit for mHC recomputation, runs only inside the graph, so the layer gathers its weights
before replay and FSDP prefetch skips it. GPT's unit is a whole TransformerLayer, including
its eager MLP weights; HybridModel uses its existing separate attention and MLP/MoE layers.
Routed-expert units outside capture retain their ordinary storage lifecycle. The integration
adds no second parameter store.

Delete graphs with `TECudaGraphHelper.delete_cuda_graphs()` before releasing retained
weight storage. Recapture uses a new helper for the existing model and optimizer, after
deletion. Capture is serialized; nested capture or recapture over live graphs is rejected.
Failed capture restores MCore-owned FSDP hooks, capture state and RNG contents. A secondary
cleanup failure is attached to the original exception and requires process restart; buffers
are not released if graph reset fails. Fatal CUDA or NCCL failures also require restart.

Normal training works with unmodified TE 2.20.2. Its warmup exceptions can leave temporary
hooks: same-process retry for that boundary requires the separate
[TE cleanup fix](https://github.com/NVIDIA/TransformerEngine/pull/3862). MCore does not own or
remove those TE hooks.

#### Focused validation and prerequisites

The focused suite checks MoE training parity, communication stream policies, graph
deletion and recapture, and MCore capture failure recovery:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m pytest -q --experimental \
  tests/unit_tests/distributed/mfsdp_v2/test_mcore_partial_cuda_graph.py
```

Training across evaluation and native SwiGLU checkpoint restore rely on the separate
fixes in [#9372](https://github.com/NVIDIA/Megatron-LM/pull/9372) and
[#9374](https://github.com/NVIDIA/Megatron-LM/pull/9374), respectively. The
[recorded composition tests](https://github.com/WEIXILIN0307/Megatron-LM/tree/db2c35aa762f7956aecffe43a7b896dd2a8737d3/mfsdp-v2-core-split-20261112/review-20261115)
pin the revisions that were used to validate those paths.

Use four ranks to also exercise EP=2 with expert-DP=2. These tests use small real
GPT/Hybrid MoE modules and synthetic tokens; real-text timing/trace evidence is linked
from [RFC #9113](https://github.com/NVIDIA/Megatron-LM/issues/9113). The existing MFSDP v2
unit-test recipe discovers this file; a stock-trainer functional recipe and its CI golden
values remain pending.

---

## Full-Iteration Training CUDA Graph (`--cuda-graph-impl full_iteration`)

Captures the entire training iteration (excluding optimizer) as a single CUDA graph. The same
wrapper is also used for training-loop validation/eval in forward-only mode. This provides the
largest training/validation latency reduction.

With an eager optimizer, full-iteration training captures model-to-optimizer gradient conversion
in the forward/backward graph's memory pool. The distributed optimizer and the layer-wise
mixed-precision optimizer can reuse completed forward/backward scratch for FP32 gradients.
Replay order must remain forward/backward, gradient conversion, then optimizer update.
The converted values are valid until the next forward/backward replay; gradient addresses must
remain stable. Resetting the training graph also invalidates the conversion graph.

This conversion graph is disabled with `--optimizer-cuda-graph`, which captures the optimizer
step itself. CPU-offloaded and Megatron-FSDP optimizer paths are unchanged, as is the distributed
precision-aware optimizer path that already aliases model gradients.

This implementation does not create inference CUDA graphs. For inference, use
`--cuda-graph-impl local --inference-cuda-graph-scope layer|block`.

### Requirements

- Loss and gradient checks remain enabled. Values passed to the rerun state machine during
  capture are snapshotted at their validation sites. Host-side checks run after each replay,
  before the training loop decides whether to rerun or update the optimizer.
- `--cuda-graph-modules` must be omitted (or left empty): per-module selection has no meaning
  when the entire iteration is captured as a single graph.

### Example

```bash
--cuda-graph-impl full_iteration
```

---

## Common Configuration Examples

### mHC training

`--enable-mhc-connections` supports Transformer Engine training graphs and
full-iteration graphs with fixed sequence lengths and microbatch shapes. The
existing mHC parameter names, checkpoint keys, fused-kernel selection, and
residual-stream contraction are shared with eager training.

For `HybridModel`, the graph boundary is the mHC wrapper. Capture includes its
stream aggregation and mixing, and static inputs have width
`hidden_size * mhc_num_residual_streams`. Hybrid MTP stacks participate in TE
capture through their individual wrapped layers. A custom GPT layer specification
using `HyperConnectionTransformerLayer` follows the same TE protocol. With TE graphs,
custom Hybrid layer types (a layer config's `layer_type`) run eagerly under mHC,
because TE capture of the wrapper would bypass their `forward`.

| Training path | mHC capture coverage |
|---|---|
| TE, dense Hybrid layers | Attention, dense MLP, GDN, and Mamba, selected by the applicable module scopes |
| TE, MoE | Router and optional preprocessing; expert dispatch and computation continue eagerly |
| Full iteration | Forward, backward, and gradient synchronization; optimizer steps remain outside the graph |

For a Hybrid attention/MoE model, including a Hybrid MTP pattern, use:

```bash
--enable-mhc-connections \
--cuda-graph-impl transformer_engine \
--cuda-graph-modules attn moe_router moe_preprocess
```

The partial MoE graph returns the mHC residual and mixing tensors alongside the
router tensors. This preserves the backward path from the eager expert output
through the captured mHC prefix. Whole-layer and whole-MoE TE capture are not
supported for mHC MoE models. Hybrid partial MoE capture requires separate attention and
MoE layers, as provided by the standard Hybrid layer specs. TE graphs require independent
MTP depths (`mtp_use_repeated_layer=False`); this restriction is specific to TE graphs.
Except under the attention graph split described below, TE mHC capture/replay also
requires `padding_mask=None`: the mHC graph boundaries do not yet carry the MoE token
padding mask into a captured router. The split captures no router, and its eager MLP
receives the padding mask.

Full-iteration MoE capture requires fixed-capacity, padded expert inputs. The
eager reference must use the same capacity and padding settings, since capacity
changes can change token routing:

```bash
--enable-mhc-connections \
--cuda-graph-impl full_iteration \
--moe-token-dispatcher-type alltoall \
--moe-expert-capacity-factor 1.0 \
--moe-pad-expert-input-to-capacity
```

Selective mHC recompute releases the outputs of the mHC aggregate and
bias-dropout-add after the forward pass and rebuilds them eagerly in the backward
pass. The graph modes above capture those operations, so they reject selective mHC
recompute. To combine it with Transformer Engine graphs, capture only the input
layernorm and self-attention of each mHC attention sublayer:

```bash
--enable-mhc-connections \
--recompute-granularity selective \
--recompute-modules mhc \
--cuda-graph-impl transformer_engine \
--cuda-graph-modules attn \
--mhc-recompute-attn-cuda-graph-split
```

Each mHC attention sublayer computes its aggregate eagerly, replays its graph, and
applies its mHC bias-dropout-add eagerly. TE copies the aggregate into the graph's
static input and keeps that copy for the captured backward, so the aggregate is not
checkpointed and no checkpoint output shares memory with the graph. The bias-dropout-add
and the MLP sublayer are recomputed as in eager training; `mla_up_proj` may also be
recomputed. The split applies to GPT layers built from `HyperConnectionTransformerLayer`
and to Hybrid wrappers around attention or GDN mixers. Hybrid MLP, MoE, and Mamba
wrappers run eagerly. Under a graph-safe RNG tracker, which CUDA graphs use, a rebuilt
checkpoint restores copies of the forward generator states, so a recomputed
bias-dropout-add applies its forward dropout mask.

The split also accepts scheduler-packed THD batches with the packing options described
above: its attention graph takes the fixed-capacity sequence offsets, while the eager
mHC operations and MLP receive the batch's packed metadata. GDN wrappers then run
eagerly, as for any GDN layer with these batches.

Activation offloading and expert-parallel communication overlap are rejected for
these mHC graph modes. Packed THD input outside the attention graph split,
dynamic context parallelism, and inference capture are outside this training
support. The existing pipeline-parallel and MTP placement requirements still
apply. Nonzero dropout requires the graph-safe RNG implementation used by the
selected backend; it is not subject to a blanket mHC dropout restriction.

When combined with PP/VPP support, full-iteration dropout can expose a native
allocator capture error in NGC PyTorch 26.08 (`4fdf77b940`). Lazy RNG state
initialization can query device-wide allocator events while another stream is
capturing. This configuration requires a PyTorch allocator capture-safety fix;
the MCore graph support does not repair that dependency error.

The full-iteration loader returns a fresh batch dictionary for each consumer
while retaining the captured tensor storage. This allows pipeline stages to
discard unused batch fields without corrupting subsequent refills. Batched P2P
communication retains its eager synchronization fence and omits that device-wide
fence only while the CUDA stream is being captured.

The mHC functional regression recipes enable `--deterministic-mode` and set
`NVTE_ALLOW_NONDETERMINISTIC_ALGO=0` to request exact golden verification, including
the number of zero gradients. A passing repeat is still required to establish
reproducibility. Both recipes use fused mHC.

### Dense Model Training

All three implementations work for dense models:

```bash
# Per-layer (local)
--cuda-graph-impl local
# equivalent: --cuda-graph-impl local --cuda-graph-modules attn mlp

# Per-layer (TE)
--cuda-graph-impl transformer_engine
# equivalent: --cuda-graph-impl transformer_engine --cuda-graph-modules attn mlp

# Full-iteration
--cuda-graph-impl full_iteration
```

### MoE Model Training

MoE expert dispatch involves dynamic shapes and cannot be captured. `--cuda-graph-modules` is used
to capture only the static parts (attention, router, preprocess) while leaving expert compute in
eager mode. Example using `transformer_engine` (`local` works the same way):

```bash
--cuda-graph-impl transformer_engine \
--cuda-graph-modules attn moe_router moe_preprocess
```

With paged stash (currently available only on `dev`; see
`docs/user-guide/features/paged_stash.md` on the `dev` branch), expert dispatch shapes become
static (pre-sized via `--moe-expert-rank-capacity-factor`), which allows full-iteration CUDA
graphs to be used on MoE models as well:

```bash
--cuda-graph-impl full_iteration \
--moe-flex-dispatcher-backend hybridep \
--use-transformer-engine-op-fuser \
--moe-expert-rank-capacity-factor <float> \
--moe-paged-stash
```

---

## Additional Notes

- `--cuda-graph-warmup-steps` (default: 3) controls how many warmup steps run before CUDA graph
  capture. Setting it to 0 is not recommended: some operations rely on the first few iterations
  for lazy initialization or autotuning, and capturing too early may produce incorrect or
  suboptimal graphs.
- Inference CUDA graphs (serving or RL rollout) currently require
  `--cuda-graph-impl local`. Use `--inference-cuda-graph-scope layer|block` with
  `local`; all other implementations must set `--inference-cuda-graph-scope none`,
  meaning inference runs in eager mode.
- Background reference: [Transformer Engine and Megatron-LM CUDA Graph Support](https://docs.nvidia.com/dl-cuda-graph/latest/torch-cuda-graph/te-megatron-cuda-graphs.html),
  which also covers PyTorch CUDA Graph best practices and lessons learned.

---

## Migration Guide

Legacy configurations (including `--enable-cuda-graph`, `--external-cuda-graph`, the renamed
`--cuda-graph-scope` flag (now `--cuda-graph-modules`), and deprecated module values such as
`full_iteration` and `full_iteration_inference`) are still accepted and automatically migrated
at runtime, but we encourage updating your configs to the new forms:

| Old command | New command |
|---|---|
| `--enable-cuda-graph` | `--cuda-graph-impl local` |
| `--external-cuda-graph` | `--cuda-graph-impl transformer_engine` |
| `--cuda-graph-scope <modules>` | `--cuda-graph-modules <modules>` |
| `--cuda-graph-impl local --cuda-graph-scope full_iteration` | `--cuda-graph-impl full_iteration` |
| `--cuda-graph-impl local --cuda-graph-scope full_iteration_inference` | `--cuda-graph-impl local --inference-cuda-graph-scope block` |
| `--cuda-graph-impl local --cuda-graph-scope attn moe_router moe_preprocess full_iteration_inference` | `--cuda-graph-impl local --cuda-graph-modules attn moe_router moe_preprocess --inference-cuda-graph-scope block` |
